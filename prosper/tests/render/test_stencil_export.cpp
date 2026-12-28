// A pixel shader that exports a stencil value (MRTZ, second channel) decides the reference of the
// stencil test for its pixel, and so what REPLACE writes. Demon's Souls marks materials this way.
#include "fixtures/render_runner.h"
#include "fixtures/spirv_triangle.h"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/state/fragment_export_state.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <vector>

namespace {
using prosper::gpu::FragmentExportFormats;
using prosper::gpu::ResolvedPipelineState;
using prosper::gpu::StencilExport;
using prosper::test::BackendDraw;
using prosper::test::FrameResource;

constexpr uint32_t kSize = 64;
constexpr uint32_t kExported = 0x9935u;   // test value 0x35, op value 0x99

std::vector<uint32_t> exporter(StencilExport use) {
    // v_mov_b32 v0, 0x9935 / exp mrtz off, v0, off, off done vm / s_endpgm
    const uint32_t code[] = {0x7e0002ffu, kExported, 0xf8001882u, 0x00000000u, 0xbf810000u};
    FragmentExportFormats formats;
    formats.stencil = use;
    return prosper::gpu::recompile_fragment(code, std::size(code), nullptr, nullptr, UINT32_MAX,
                                            nullptr, false, {}, {}, {}, {}, formats);
}

// Marks the stencil plane with `marker`, then draws colour where it equals `reference`.
size_t lit_where_equal(const std::vector<uint32_t>& marker, uint32_t reference) {
    prosper::test::persistent_ds_cache().clear();
    std::array<ResolvedPipelineState, 2> state{};
    std::vector<BackendDraw> draws(2);
    for (size_t at = 0; at < draws.size(); ++at) {
        auto& ps = state[at];
        ps.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        ps.stencil_read_base = ps.stencil_write_base = 0x7200000000;
        ps.stencil_enable = true;
        const bool marks = at == 0;
        ps.color_write_mask = marks ? 0u : 0xfu;
        for (uint32_t face = 0; face < 2; ++face) {
            ps.stencil_compare_op[face] = marks ? VK_COMPARE_OP_ALWAYS : VK_COMPARE_OP_EQUAL;
            ps.stencil_pass_op[face] = marks ? VK_STENCIL_OP_REPLACE : VK_STENCIL_OP_KEEP;
            ps.stencil_ref[face] = ps.stencil_op_val[face] = marks ? 0x11u : reference;
        }
        draws[at].vs.assign(std::begin(kTriVertSpv), std::end(kTriVertSpv));
        if (marks)
            draws[at].fs = marker;
        else
            draws[at].fs.assign(std::begin(kTriFragSpv), std::end(kTriFragSpv));
        draws[at].vcount = 3;
        draws[at].ps = &ps;
        for (uint32_t set = 0; set < 2; ++set)
            for (const uint32_t binding : {2u, 3u}) {
                FrameResource buffer;
                buffer.set = set;
                buffer.binding = binding;
                draws[at].R.push_back(std::move(buffer));
            }
    }
    constexpr std::array<float, 4> kBlack{0.0f, 0.0f, 0.0f, 1.0f};
    const auto pixels =
        prosper::test::render_draws_rgba(draws, kSize, kSize, nullptr, kBlack.data(), true, nullptr,
                                         nullptr, nullptr, nullptr, nullptr, true, nullptr, true);
    size_t count = 0;
    for (size_t at = 0; at + 4 <= pixels.size(); at += 4)
        count += pixels[at] || pixels[at + 1] || pixels[at + 2] ? 1u : 0u;
    return count;
}

ResolvedPipelineState exporting_draw(uint32_t raw_front, uint32_t raw_back, bool test, bool op) {
    ResolvedPipelineState ps;
    ps.stencil_enable = true;
    ps.stencil_test_val_export_enable = test;
    ps.stencil_op_val_export_enable = op;
    ps.raw_stencil_op[0][1] = raw_front;
    ps.raw_stencil_op[1][1] = raw_back;
    return ps;
}
}   // namespace

TEST(StencilExport, TheExportedByteIsWhatReplaceWrites) {
    if (!prosper::test::render_vk_ctx().shader_stencil_export_enabled)
        GTEST_SKIP() << "the device has no VK_EXT_shader_stencil_export";
    const auto test_value = exporter(StencilExport::TestValue);
    const auto op_value = exporter(StencilExport::OpValue);
    ASSERT_FALSE(test_value.empty());
    ASSERT_FALSE(op_value.empty());
    EXPECT_GT(lit_where_equal(test_value, 0x35u), 0u);
    EXPECT_EQ(lit_where_equal(test_value, 0x99u), 0u);
    EXPECT_EQ(lit_where_equal(test_value, 0x11u), 0u);
    EXPECT_GT(lit_where_equal(op_value, 0x99u), 0u);
    EXPECT_EQ(lit_where_equal(op_value, 0x35u), 0u);
}

TEST(StencilExport, AnUnusedValueLeavesTheDrawsOwnReference) {
    const auto unused = exporter(StencilExport::Unused);
    ASSERT_FALSE(unused.empty());
    EXPECT_GT(lit_where_equal(unused, 0x11u), 0u);
    EXPECT_EQ(lit_where_equal(unused, 0x35u), 0u);
}

TEST(StencilExport, WithoutTheDeviceFeatureTheProgramIsRefused) {
    EXPECT_TRUE(exporter(StencilExport::Refused).empty());
}

TEST(StencilExport, TheDrawStateSaysWhichValueCounts) {
    constexpr uint32_t kOnes = 2, kReplaceTest = 3, kReplaceOp = 4;
    // Creating the renderer's device publishes its answer, so that has to come first.
    (void)prosper::test::render_vk_ctx();
    prosper::gpu::publish_stencil_export_support(true);
    const auto use = [](const ResolvedPipelineState& ps) {
        return prosper::gpu::fragment_export_formats(ps).stencil;
    };
    EXPECT_EQ(use(ResolvedPipelineState{}), StencilExport::Refused);
    EXPECT_EQ(use(exporting_draw(kReplaceTest, kReplaceTest, true, false)),
              StencilExport::TestValue);
    EXPECT_EQ(use(exporting_draw(0, 0, true, true)), StencilExport::TestValue);
    EXPECT_EQ(use(exporting_draw(kReplaceOp, kReplaceOp, true, true)), StencilExport::OpValue);
    // REPLACE_OP writes the register's value when only the test value is exported.
    EXPECT_EQ(use(exporting_draw(kReplaceOp, kReplaceOp, true, false)), StencilExport::Unused);
    EXPECT_EQ(use(exporting_draw(kOnes, kOnes, true, true)), StencilExport::Unused);
    // One shader value cannot stand for two different references.
    EXPECT_EQ(use(exporting_draw(kReplaceOp, kReplaceTest, true, true)), StencilExport::Refused);
    auto off = exporting_draw(kReplaceTest, kReplaceTest, true, false);
    off.stencil_enable = false;
    EXPECT_EQ(use(off), StencilExport::Unused);

    prosper::gpu::publish_stencil_export_support(false);
    EXPECT_EQ(use(exporting_draw(kReplaceTest, kReplaceTest, true, false)), StencilExport::Refused);
    prosper::gpu::publish_stencil_export_support(
        prosper::test::render_vk_ctx().shader_stencil_export_enabled);
}
