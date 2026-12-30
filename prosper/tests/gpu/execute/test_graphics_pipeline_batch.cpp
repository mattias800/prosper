// Missing graphics pipelines of one pass are compiled together after the draws are set up
// (gpu/execute/graphics_pipeline_batch_vk.hpp). The copied description must not depend on the
// draw's own state any more, and every draw must end up with the pipeline it asked for.
#include "fixtures/render_runner.h"
#include "gpu/execute/graphics_pipeline_batch_vk.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/state/render_state.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

using prosper::gpu::OwnedGraphicsPipelineInfo;

namespace {

// Everything a pipeline description points at, on the heap so that a test can overwrite it.
struct Source {
    std::string name = "main";
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32};
    VkPipelineShaderStageCreateInfo stages[2]{};
    VkPipelineVertexInputStateCreateInfo vertex{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    VkViewport viewport{1, 2, 3, 4, 0, 1};
    VkRect2D scissor{{5, 6}, {7, 8}};
    VkPipelineViewportStateCreateInfo viewports{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    VkPipelineRasterizationStateCreateInfo raster{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    VkPipelineMultisampleStateCreateInfo samples{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    VkPipelineDepthStencilStateCreateInfo depth{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState attachments[2]{};
    VkPipelineColorBlendStateCreateInfo blend{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkDynamicState dynamic_states[2]{VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_CULL_MODE};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};

    Source() {
        for (auto& stage : stages) {
            stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            stage.pName = name.c_str();
        }
        stages[1].pNext = &size;
        viewports.viewportCount = viewports.scissorCount = 1;
        viewports.pViewports = &viewport;
        viewports.pScissors = &scissor;
        raster.lineWidth = 9;
        samples.rasterizationSamples = VK_SAMPLE_COUNT_4_BIT;
        depth.maxDepthBounds = 0.5f;
        attachments[1].colorWriteMask = 5;
        blend.attachmentCount = 2;
        blend.pAttachments = attachments;
        dynamic.dynamicStateCount = 2;
        dynamic.pDynamicStates = dynamic_states;
        info.stageCount = 2;
        info.pStages = stages;
        info.pVertexInputState = &vertex;
        info.pInputAssemblyState = &assembly;
        info.pViewportState = &viewports;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &samples;
        info.pDepthStencilState = &depth;
        info.pColorBlendState = &blend;
        info.pDynamicState = &dynamic;
    }
};

TEST(OwnedGraphicsPipelineInfo, SurvivesItsSource) {
    auto source = std::make_unique<Source>();
    OwnedGraphicsPipelineInfo owned;
    ASSERT_TRUE(owned.copy_from(source->info));
    const auto* const first = reinterpret_cast<const char*>(source.get());
    const VkGraphicsPipelineCreateInfo& info = owned.info();
    const auto outside = [&](const void* pointer) {
        const auto* p = static_cast<const char*>(pointer);
        return p && (p < first || p >= first + sizeof(Source));
    };
    for (const void* pointer : std::initializer_list<const void*>{
             info.pStages, info.pStages[0].pName, info.pStages[1].pNext, info.pVertexInputState,
             info.pInputAssemblyState, info.pViewportState, info.pViewportState->pViewports,
             info.pViewportState->pScissors, info.pRasterizationState, info.pMultisampleState,
             info.pDepthStencilState, info.pColorBlendState, info.pColorBlendState->pAttachments,
             info.pDynamicState, info.pDynamicState->pDynamicStates})
        EXPECT_TRUE(outside(pointer));
    source.reset();
    EXPECT_STREQ(info.pStages[1].pName, "main");
    EXPECT_EQ(info.pStages[0].pNext, nullptr);
    EXPECT_EQ(static_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(
                  info.pStages[1].pNext)
                  ->requiredSubgroupSize,
              32u);
    EXPECT_EQ(info.pViewportState->pViewports->height, 4);
    EXPECT_EQ(info.pViewportState->pScissors->extent.width, 7u);
    EXPECT_EQ(info.pRasterizationState->lineWidth, 9);
    EXPECT_EQ(info.pMultisampleState->rasterizationSamples, VK_SAMPLE_COUNT_4_BIT);
    EXPECT_EQ(info.pDepthStencilState->maxDepthBounds, 0.5f);
    EXPECT_EQ(info.pColorBlendState->pAttachments[1].colorWriteMask, 5u);
    EXPECT_EQ(info.pDynamicState->pDynamicStates[1], VK_DYNAMIC_STATE_CULL_MODE);
}

TEST(OwnedGraphicsPipelineInfo, MissingStateStaysMissing) {
    Source source;   // a mesh pipeline has no vertex input, a pass without depth no depth state
    source.info.pVertexInputState = nullptr;
    source.info.pInputAssemblyState = nullptr;
    source.info.pDepthStencilState = nullptr;
    OwnedGraphicsPipelineInfo owned;
    ASSERT_TRUE(owned.copy_from(source.info));
    EXPECT_EQ(owned.info().pVertexInputState, nullptr);
    EXPECT_EQ(owned.info().pInputAssemblyState, nullptr);
    EXPECT_EQ(owned.info().pDepthStencilState, nullptr);
}

TEST(OwnedGraphicsPipelineInfo, RefusesWhatItDoesNotCopy) {
    const auto refused = [](auto change) {
        Source source;
        change(source);
        OwnedGraphicsPipelineInfo owned;
        return !owned.copy_from(source.info);
    };
    const VkBaseInStructure extra{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    const VkSpecializationInfo constants{};
    const VkPipelineTessellationStateCreateInfo tessellation{};
    const VkSampleMask mask = 1;
    EXPECT_FALSE(refused([](Source&) {}));
    EXPECT_TRUE(refused([&](Source& s) { s.info.pNext = &extra; }));
    EXPECT_TRUE(refused([&](Source& s) { s.raster.pNext = &extra; }));
    EXPECT_TRUE(refused([&](Source& s) { s.blend.pNext = &extra; }));
    EXPECT_TRUE(refused([&](Source& s) { s.stages[0].pNext = &extra; }));
    EXPECT_TRUE(refused([&](Source& s) { s.size.pNext = const_cast<VkBaseInStructure*>(&extra); }));
    EXPECT_TRUE(refused([&](Source& s) { s.stages[1].pSpecializationInfo = &constants; }));
    EXPECT_TRUE(refused([](Source& s) {
        s.name = "other";
        s.stages[0].pName = s.name.c_str();
    }));
    EXPECT_TRUE(refused([&](Source& s) { s.info.pTessellationState = &tessellation; }));
    EXPECT_TRUE(refused([&](Source& s) { s.samples.pSampleMask = &mask; }));
    EXPECT_TRUE(refused([](Source& s) { s.vertex.vertexBindingDescriptionCount = 1; }));
    EXPECT_TRUE(refused([](Source& s) { s.dynamic.dynamicStateCount = 33; }));
}

// Six draws in one pass, each into its own column, need three pipelines that differ only in which
// channels they write. A column's colour therefore names the pipeline its draw ran with.
TEST(GraphicsPipelineBatch, EveryDrawGetsThePipelineItAskedFor) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    constexpr uint32_t kWidth = 60, kHeight = 8, kColumns = 6;
    constexpr uint32_t kRed = 1, kGreen = 2, kBlue = 4;
#include "../tools/boot_trace/refvs.inc"
    const std::vector<uint32_t> vertex(std::begin(kRefVs), std::end(kRefVs));
    // v0 = 1.0, v1 = 0.5, v2 = 0.0, v3 = 1.0; exp mrt0 v0 v1 v2 v3
    const uint32_t program[] = {0x7E0002F2u, 0x7E0202F0u, 0x7E040280u, 0x7E0602F2u,
                                0xF800180Fu, 0x03020100u, 0xBF810000u};
    const std::vector<uint32_t> fragment =
        prosper::gpu::recompile_fragment(program, std::size(program), nullptr);
    ASSERT_FALSE(fragment.empty());

    const uint32_t masks[kColumns] = {kRed, kGreen, kRed, kRed | kBlue, kGreen, kRed};
    prosper::gpu::ResolvedPipelineState states[kColumns]{};
    std::vector<prosper::test::BackendDraw> draws(kColumns);
    for (uint32_t i = 0; i < kColumns; ++i) {
        states[i].topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        states[i].color_write_mask = masks[i];
        states[i].has_viewport = true;
        states[i].viewport_x = static_cast<float>(i * kWidth / kColumns);
        states[i].viewport_w = static_cast<float>(kWidth / kColumns);
        states[i].viewport_h = static_cast<float>(kHeight);
        states[i].max_depth = 1;
        draws[i].vs = vertex;
        draws[i].fs = fragment;
        draws[i].ps = &states[i];
        draws[i].vcount = 3;
    }
    const auto check = [&](const std::vector<uint8_t>& pixels) {
        ASSERT_EQ(pixels.size(), size_t{kWidth} * kHeight * 4);
        for (uint32_t i = 0; i < kColumns; ++i) {
            const uint8_t* pixel =
                &pixels[(size_t{kHeight / 2} * kWidth + i * kWidth / kColumns + 5) * 4];
            // The target starts out blue: a draw that may not write a channel leaves it alone.
            EXPECT_EQ(pixel[0], masks[i] & kRed ? 255 : 0) << "column " << i;
            EXPECT_NEAR(pixel[1], masks[i] & kGreen ? 128 : 0, 1) << "column " << i;
            EXPECT_EQ(pixel[2], masks[i] & kBlue ? 0 : 255) << "column " << i;
        }
    };
    check(prosper::test::render_draws_rgba(draws, kWidth, kHeight));
    const auto first = prosper::test::backend_pipeline_cache_stats();
    EXPECT_EQ(first.references, kColumns);
    const size_t limit = prosper::test::persistent_pipeline_cache_limit();
    if (limit >= 3) {
        EXPECT_EQ(first.misses, 3u);
        EXPECT_EQ(first.hits, 3u);
    }
    // Were a description refused, everything would still be right, and slow again.
    EXPECT_EQ(first.batched, std::getenv("PROSPER_ONE_PIPELINE_AT_A_TIME") ? 0u : first.misses);
    // With room for one pipeline (a second ctest entry) the others belong to their first draw.
    EXPECT_EQ(first.entries, std::min<size_t>(limit, 3));
    check(prosper::test::render_draws_rgba(draws, kWidth, kHeight));
    if (limit >= 3) { EXPECT_EQ(prosper::test::backend_pipeline_cache_stats().hits, kColumns); }
}

}   // namespace
