// A compute pass samples, as a one-layer 2D array, the image an earlier pass of the submit stored.
// The renderer copies it on the GPU: Unity reads every screen texture through such a view, and
// Syberia's depth pyramid went through guest memory 17,000 times in one run. A draw that samples such
// a view binds the image itself (21 GB of guest-memory reads in the same run).
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "fixtures/render_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "fixtures/deferred_result_mapping.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_renderer.hpp"
#include "shared/live/storage_dcc_plane.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <memory>
#include <optional>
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

// The dispatch stores `layers` layers of an array and the next one samples the last of them.
// `stored_dim` is the T#'s dimension in the first dispatch: 5 for an array, 3 for a cube.
void stored_array_is_filled_on_the_gpu(const Shape& shape, uint32_t layers,
                                       uint32_t stored_dim = 5) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    std::vector<uint8_t> memory(size_t{256} * 4 * kHeight * layers, 0);
    ShaderResource stored{};
    stored.cls = ResourceClass::StorageImage;
    stored.binding = 5;
    stored.sgpr_base = 8;
    stored.img_dim = 5;
    stored.format = shape.format;
    stored.num_components = shape.components;
    stored.width = kWidth;
    stored.height = kHeight;
    stored.depth = layers;
    stored.gpu_addr = reinterpret_cast<uint64_t>(memory.data());
    // Rows of 256 bytes for one layer; an array here has none of that padding.
    const uint32_t row =
        layers == 1 ? 256 * ((kWidth * shape.bytes + 255) / 256) : kWidth * shape.bytes;
    stored.linear_row_pitch_bytes = layers == 1 ? row : 0;
    stored.size = row * kHeight * layers;
    for (uint32_t c = 0; c < 4; ++c) stored.swizzle[c] = 4u + c;
    ShaderResource sampled = stored;
    sampled.cls = ResourceClass::Texture;
    stored.img_dim = stored_dim;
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

    // v4 = x, v5 = row, v6 = layer; image_store v0 at v[4:6], s[8:15] 2d_array
    std::vector<uint32_t> writer{0x7e080300u, 0x7e0002f0u, 0x7e0202f0u};
    for (uint32_t layer = 0; layer < layers; ++layer) {
        writer.push_back(0x7e0c0280u + layer);
        for (uint32_t row = 0; row < kHeight; ++row)
            writer.insert(writer.end(), {0x7e0a0280u + row, 0xf0200128u, 0x00020004u});
    }
    writer.push_back(0xbf810000u);
    // image_load v8 at v[4:6], s[8:15] 2d_array; buffer_store_dword v8, v4 idxen, s[0:3]
    const std::vector<uint32_t> reader{0x7e080300u, 0x7e0a0280u, 0x7e0c0280u + layers - 1,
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
    memcpy(&first, memory.data() + size_t{stored.size} / layers * (layers - 1), shape.bytes);
    EXPECT_EQ(first, shape.stored);
}

TEST_P(ComputeArrayViewHandoff, AOneLayerViewIsFilledOnTheGpu) {
    stored_array_is_filled_on_the_gpu(GetParam(), 1);
}
TEST_P(ComputeArrayViewHandoff, AnArrayStoredWholeIsFilledOnTheGpu) {
    stored_array_is_filled_on_the_gpu(GetParam(), 3);
}
// A cube is six layers in memory. Before, a dispatch that stored one was not run (#3742).
TEST_P(ComputeArrayViewHandoff, ACubeStoredAsAnArrayPublishesEveryFace) {
    stored_array_is_filled_on_the_gpu(GetParam(), 6, 3);
}

// A dispatch that stores a cube marks the compression metadata of all six faces uncompressed.
TEST(ComputeLayeredHandoff, EveryLayerOfAnArrayHasItsCompressionMetadata) {
    const auto plane_of = [](uint32_t img_dim, uint32_t depth, std::vector<uint8_t>& codes) {
        ShaderResource r{};
        r.cls = ResourceClass::StorageImage;
        r.img_dim = img_dim;
        r.format = DataFormat::Unorm8;
        r.num_components = 4;
        r.width = r.height = 256;
        r.depth = depth;
        r.tile_mode = 27;
        r.compression_enabled = true;
        r.metadata_addr = 0x1000;
        r.dcc_metadata_host_data = codes.data();
        r.dcc_metadata_host_data_size = codes.size();
        prosper::frontend::StorageDccPlane plane;
        EXPECT_EQ(prosper::frontend::resolve_storage_dcc_plane(r, plane), nullptr);
        return plane.bytes;
    };
    std::vector<uint8_t> codes(65536);
    const size_t one = plane_of(1, 1, codes);
    ASSERT_GT(one, 0u);
    EXPECT_EQ(plane_of(5, 6, codes), one * 6);
    EXPECT_EQ(plane_of(5, 6, codes), plane_of(3, 6, codes));
    // A capture holds one layer's metadata for an array. It still replays.
    std::vector<uint8_t> captured(one);
    EXPECT_EQ(plane_of(5, 6, captured), one);
}

// Astro Bot fills layer 0 of a two-layer array through a one-layer view every frame and then samples
// the whole array. Layer 1 stays in guest memory, so it must follow the guest when that changes.
TEST(ComputeLayeredHandoff, AStoredLayerIsCopiedAndTheOtherStaysWithTheGuest) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    constexpr uint64_t kLayer = uint64_t{256} * 1024;   // whole pages: a write watch works on pages
    const prosper::test::GuestFaultHandler faults;
    ASSERT_TRUE(faults.ok());
    prosper::register_builtin_hle();
    const auto allocate = prosper::Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"));
    const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"));
    ASSERT_TRUE(allocate && map);
    uint64_t physical = 0, guest = 0;
    ASSERT_EQ(
        allocate(0, 0x200000000ull, kLayer * 2, 0x10000, 0, reinterpret_cast<uint64_t>(&physical)),
        0);
    ASSERT_EQ(map(reinterpret_cast<uint64_t>(&guest), kLayer * 2, 2, 0, physical, 0x10000), 0);
    if (!prosper::host::GuestWriteWatch::create(guest, kLayer))
        GTEST_SKIP() << "page-protection write watches are unavailable here";
    ShaderResource array{};
    array.cls = ResourceClass::Texture;
    array.binding = 5;
    array.sgpr_base = 8;
    array.img_dim = 5;
    array.format = DataFormat::Float32;
    array.num_components = 1;
    array.width = kWidth;
    array.height = static_cast<uint32_t>(kLayer / 256);
    array.depth = 2;
    array.gpu_addr = guest;
    array.linear_row_pitch_bytes = 256;
    array.layer_stride_bytes = static_cast<uint32_t>(kLayer);
    array.size = static_cast<uint32_t>(kLayer * 2);
    for (uint32_t c = 0; c < 4; ++c) array.swizzle[c] = 4u + c;
    ShaderResource layer = array;
    layer.cls = ResourceClass::StorageImage;
    layer.depth = 1;
    layer.layer_stride_bytes = 0;
    layer.size = static_cast<uint32_t>(kLayer);
    std::vector<uint32_t> read(size_t{kWidth} * 2, 0);
    ShaderResource output{};
    output.cls = ResourceClass::ConstantBuffer;
    output.binding = 2;
    output.sgpr_base = 0;
    output.format = DataFormat::Uint32;
    output.num_components = 1;
    output.stride = 4;
    output.gpu_addr = reinterpret_cast<uint64_t>(read.data());
    output.size = kWidth * 8;

    // Row 0 of layer 0 into the first half of the buffer, row 0 of layer 1 into the second.
    const std::vector<uint32_t> reader{
        0x7e080300u, 0x7e0a0280u, 0x7e0c0280u, 0xf0000128u, 0x00020804u, 0x7e0c0281u, 0xf0000128u,
        0x00020904u, 0xbf8c3f70u, 0xe0702000u, 0x80000804u, 0xe0702100u, 0x80000904u, 0xbf810000u};
    const auto guest_fills_layer_one = [&](float value) {
        prosper::host::guest_write_watch_notify_host_write(guest + kLayer, kLayer);
        std::fill_n(reinterpret_cast<float*>(guest + kLayer), kLayer / 4, value);
        prosper::host::guest_write_watch_notify_host_write_done(guest + kLayer, kLayer);
    };
    // One submit: store the inline constant `source` in layer 0, then read both layers. Returns how
    // many images were filled by a copy on the GPU. With `cpu_write`, the guest writes that value to
    // layer 1 while the submit runs and the submit then samples the array again.
    const auto frame = [&](uint32_t source, float stored, float other,
                           std::optional<float> cpu_write = std::nullopt) {
        const std::vector<uint32_t> writer{0x7e080300u, 0x7e000200u + source, 0x7e0a0280u,
                                           0x7e0c0280u, 0xf0200128u,          0x00020004u,
                                           0xbf810000u};
        std::vector<ComputeItem> items{item_of(writer, {layer}, 1),
                                       item_of(reader, {output, array}, 2)};
        if (cpu_write) items.push_back(item_of(reader, {output, array}, 3));
        std::vector<SubmitOperation> operations;
        operations.reserve(items.size());
        for (const auto& item : items)
            operations.push_back(
                {SubmitOperationKind::Dispatch, item.dispatch_index, item.command_order});
        const auto before = prosper::frontend::live_compute_storage_transfer_seeds();
        execute_ordered_items(
            operations, {}, items,
            [](const std::vector<DrawItem>&, uint32_t, uint32_t) { return RenderedFrame{}; },
            [&](const std::vector<ComputeItem>& batch) {
                for (const ComputeItem& item : batch) {
                    if (item.dispatch_index == 3) guest_fills_layer_one(*cpu_write);
                    if (!prosper::frontend::execute_live_compute_items({item})) return false;
                }
                return true;
            },
            1, 1);
        std::vector<uint32_t> expected(kWidth, std::bit_cast<uint32_t>(stored));
        expected.resize(size_t{kWidth} * 2, std::bit_cast<uint32_t>(other));
        if (!cpu_write) EXPECT_EQ(read, expected);
        return prosper::frontend::live_compute_storage_transfer_seeds() - before;
    };
    constexpr uint32_t kHalf = 0xf0, kOne = 0xf2;
    guest_fills_layer_one(0.25f);
    frame(kHalf, 0.5f, 0.25f);   // no array image yet
    frame(kOne, 1.0f, 0.25f);   // filled from memory; layer 1 is watched from here on
    EXPECT_EQ(frame(kHalf, 0.5f, 0.25f), 1u);
    EXPECT_EQ(frame(kOne, 1.0f, 0.25f), 1u);
    guest_fills_layer_one(8.0f);
    EXPECT_EQ(frame(kHalf, 0.5f, 8.0f), 0u) << "layer 1 changed: the array is read from memory";
    guest_fills_layer_one(8.0f);
    EXPECT_EQ(frame(kHalf, 0.5f, 8.0f), 0u) << "written again, so memory is compared";
    EXPECT_EQ(frame(kOne, 1.0f, 8.0f), 1u);
    // A write that races a submit may miss that submit, but not the next one.
    frame(kHalf, 0.5f, 8.0f, 16.0f);
    frame(kOne, 1.0f, 16.0f);
    EXPECT_EQ(frame(kHalf, 0.5f, 16.0f), 1u);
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
