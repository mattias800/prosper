// A compute pass samples, as a one-layer 2D array, the image an earlier pass of the submit stored.
// The renderer copies it on the GPU: Unity reads every screen texture through such a view, and
// Syberia's depth pyramid went through guest memory 17,000 times in one run. A draw that samples such
// a view binds the image itself (21 GB of guest-memory reads in the same run).
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "fixtures/render_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_renderer.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <memory>
#include <vector>

using namespace prosper::gpu;

namespace {

constexpr uint32_t kWidth = 64, kHeight = 4;

struct Shape {
    DataFormat format;
    uint32_t components, bytes, stored;   // `stored`: the texel 0.5 leaves in the first component
};

ComputeItem item_of(const std::vector<uint32_t>& code, std::vector<ShaderResource> resources,
                    uint32_t index) {
    ComputeShaderConfig config;
    config.user_sgprs.resize(16);
    config.local_x = kWidth;
    config.local_y = config.local_z = 1;
    for (const auto& r : resources)
        config.native_storage_format_support |=
            native_storage_format_support_bit(r.format, r.num_components);
    ShaderResourceTable table;
    table.resources = std::move(resources);
    ComputeItem item;
    item.spirv = recompile_compute(code.data(), code.size(), &table, config);
    EXPECT_FALSE(item.spirv.empty());
    item.user_sgprs = config.user_sgprs;
    item.resources = std::make_shared<ShaderResourceTable>(table);
    item.code_addr = 0x30490000ull + uint64_t{index} * 0x100u;
    item.dispatch_index = index;
    item.command_order = uint64_t{index} * 10u;
    item.launch.threads_x = item.launch.local_x = kWidth;
    item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    return item;
}

class ComputeArrayViewHandoff : public testing::TestWithParam<Shape> {};

TEST_P(ComputeArrayViewHandoff, AOneLayerViewIsFilledOnTheGpu) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    const Shape shape = GetParam();
    std::vector<uint8_t> memory(size_t{256} * 4 * kHeight, 0);
    ShaderResource stored{};
    stored.cls = ResourceClass::StorageImage;
    stored.binding = 5;
    stored.sgpr_base = 8;
    stored.img_dim = 5;
    stored.format = shape.format;
    stored.num_components = shape.components;
    stored.width = kWidth;
    stored.height = kHeight;
    stored.depth = 1;
    stored.gpu_addr = reinterpret_cast<uint64_t>(memory.data());
    stored.linear_row_pitch_bytes = 256 * ((kWidth * shape.bytes + 255) / 256);
    stored.size = stored.linear_row_pitch_bytes * kHeight;
    for (uint32_t c = 0; c < 4; ++c) stored.swizzle[c] = 4u + c;
    ShaderResource sampled = stored;
    sampled.cls = ResourceClass::Texture;
    std::vector<uint32_t> read(kWidth, 0xdeadbeefu);
    ShaderResource output{};
    output.cls = ResourceClass::ConstantBuffer;
    output.binding = 2;
    output.sgpr_base = 0;
    output.format = DataFormat::Uint32;
    output.num_components = 1;
    output.stride = 4;
    output.gpu_addr = reinterpret_cast<uint64_t>(read.data());
    output.size = kWidth * 4;

    // v4 = x, v5 = row, v6 = layer 0; image_store v0 at v[4:6], s[8:15] 2d_array
    std::vector<uint32_t> writer{0x7e080300u, 0x7e0002f0u, 0x7e0202f0u, 0x7e0c0280u};
    for (uint32_t row = 0; row < kHeight; ++row)
        writer.insert(writer.end(), {0x7e0a0280u + row, 0xf0200128u, 0x00020004u});
    writer.push_back(0xbf810000u);
    // image_load v8 at v[4:6], s[8:15] 2d_array; buffer_store_dword v8, v4 idxen, s[0:3]
    const std::vector<uint32_t> reader{0x7e080300u, 0x7e0a0280u, 0x7e0c0280u,
                                       0xf0000128u, 0x00020804u, 0xbf8c3f70u,
                                       0xe0702000u, 0x80000804u, 0xbf810000u};
    const std::vector<ComputeItem> items{item_of(writer, {stored}, 1),
                                         item_of(reader, {output, sampled}, 2)};
    std::vector<SubmitOperation> operations;
    operations.reserve(items.size());
    for (const auto& item : items)
        operations.push_back(
            {SubmitOperationKind::Dispatch, item.dispatch_index, item.command_order});
    const auto before = prosper::frontend::live_compute_storage_transfer_seeds();
    const auto result = execute_ordered_items(
        operations, {}, items,
        [](const std::vector<DrawItem>&, uint32_t, uint32_t) { return RenderedFrame{}; },
        [](const std::vector<ComputeItem>& batch) {
            return prosper::frontend::execute_live_compute_items(batch);
        },
        1, 1);
    EXPECT_TRUE(result.compute_executed);
    EXPECT_EQ(prosper::frontend::live_compute_storage_transfer_seeds(), before + 1);
    EXPECT_EQ(read, std::vector<uint32_t>(kWidth, 0x3f000000u));
    uint32_t first = 0;
    memcpy(&first, memory.data(), shape.bytes);
    EXPECT_EQ(first, shape.stored);
}

TEST(ComputeArrayViewDraw, ADrawBindsTheImageComputeStored) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    prosper::frontend::register_live_renderer("", false);
    static std::vector<uint8_t> memory(size_t{256} * kHeight, 0), colour(size_t{64} * 1024, 0);
    ShaderResource stored{};
    stored.cls = ResourceClass::StorageImage;
    stored.binding = 5;
    stored.sgpr_base = 8;
    stored.img_dim = 5;
    stored.format = DataFormat::Float32;
    stored.num_components = 1;
    stored.width = kWidth;
    stored.height = kHeight;
    stored.depth = 1;
    stored.declared_mip_levels = 1;
    stored.gpu_addr = reinterpret_cast<uint64_t>(memory.data());
    stored.linear_row_pitch_bytes = 256;
    stored.size = 256 * kHeight;
    for (uint32_t c = 0; c < 4; ++c) stored.swizzle[c] = 4u + c;
    // v4 = x, v5 = row, v6 = layer 0; image_store 0.5 at v[4:6], s[8:15] 2d_array
    std::vector<uint32_t> writer{0x7e080300u, 0x7e0002f0u, 0x7e0c0280u};
    for (uint32_t row = 0; row < kHeight; ++row)
        writer.insert(writer.end(), {0x7e0a0280u + row, 0xf0200128u, 0x00020004u});
    writer.push_back(0xbf810000u);
    const ComputeItem dispatch = item_of(writer, {stored}, 1);

    auto table = std::make_shared<ShaderResourceTable>();
    table->resources = {stored};
    table->resources[0].cls = ResourceClass::Texture;
    table->resources[0].binding = 4;
    // A full-screen triangle; the pixel shader loads its own texel of layer 0 and exports it.
    const uint32_t vs[] = {
        0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
        0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
        0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u,
    };
    const uint32_t ps[] = {
        0x7e080f00u, 0x7e0a0f01u, 0x7e0c0280u,   // v4 = u32(x), v5 = u32(y), v6 = 0
        0xf0000128u, 0x00020804u, 0xbf8c3f70u,   // image_load v8, v[4:6], s[8:15] 2d_array
        0xf800000fu, 0x08080808u, 0xbf810000u,
    };
    DrawItem draw;
    draw.vs = recompile_vertex(vs, std::size(vs));
    const PixelSystemInputMapping positions{0x300u, 0x300u};   // v0, v1 = pixel position
    draw.fs = recompile_fragment(ps, std::size(ps), table.get(), &positions);
    ASSERT_FALSE(draw.vs.empty() || draw.fs.empty());
    draw.prt = table;
    draw.vertex_count = 3;
    draw.draw_index = 2;
    draw.command_order = 20;
    draw.ps.topology = 3;
    draw.ps.color_write_mask = 15;
    draw.ps.color0_format = VK_FORMAT_R8G8B8A8_UNORM;
    draw.color0_base = reinterpret_cast<uint64_t>(colour.data());
    draw.color0_width = kWidth;
    draw.color0_height = kHeight;

    const std::vector<SubmitOperation> operations{
        {SubmitOperationKind::Dispatch, dispatch.dispatch_index, dispatch.command_order},
        {SubmitOperationKind::Draw, draw.draw_index, draw.command_order}};
    const auto accepted = [] {
        return prosper::frontend::live_compute_image_borrow_census().renderer_accepted;
    };
    const auto before = accepted();
    std::vector<uint8_t> pixels;
    execute_ordered_items(
        operations, {draw}, {dispatch},
        [&](const std::vector<DrawItem>& draws, uint32_t width, uint32_t height) {
            RenderedFrame frame = render_submit_items(draws, width, height);
            if (frame.storage) pixels = *frame.storage;
            return frame;
        },
        [](const std::vector<ComputeItem>& batch) {
            return prosper::frontend::execute_live_compute_items(batch);
        },
        kWidth, kHeight);
    EXPECT_EQ(accepted(), before + 1) << "the draw read guest memory instead";
    ASSERT_EQ(pixels.size(), size_t{kWidth} * kHeight * 4);
    for (size_t i = 0; i < pixels.size(); ++i) ASSERT_NEAR(pixels[i], 127.5, 1) << i;
}

INSTANTIATE_TEST_SUITE_P(Formats, ComputeArrayViewHandoff,
                         testing::Values(Shape{DataFormat::Float32, 1, 4, 0x3f000000u},
                                         Shape{DataFormat::Float16, 1, 2, 0x3800u}));

}   // namespace
