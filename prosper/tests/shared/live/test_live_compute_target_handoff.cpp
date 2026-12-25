// A compute store into part of a render target takes the target's other texels from the renderer's
// image, and hands its result back to it, on the GPU: in every format both sides hold alike.
#include "fixtures/render_runner.h"
#include <gtest/gtest.h>
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_renderer.hpp"
#include <cstring>
#include <memory>
#include <vector>

using namespace prosper::gpu;

namespace {
constexpr uint32_t kWidth = 256, kWritten = 64;

struct Format {
    const char* name;
    DataFormat view;
    uint32_t components, bytes;
    VkFormat target;
    // A texel of the draw's colour (1, 0.5, 0, 1), and one of the store's (0, 1, 0, 0).
    std::vector<uint8_t> drawn, stored;
};

template <typename T>
std::vector<uint8_t> texel(std::initializer_list<T> channels) {
    std::vector<uint8_t> bytes(channels.size() * sizeof(T));
    std::memcpy(bytes.data(), channels.begin(), bytes.size());
    return bytes;
}

std::vector<Format> formats() {
    return {
        {"Unorm16x2", DataFormat::Unorm16, 2, 4, VK_FORMAT_R16G16_UNORM,
         texel<uint16_t>({0xffff, 0x8000}), texel<uint16_t>({0, 0xffff})},
        {"Float32x2", DataFormat::Float32, 2, 8, VK_FORMAT_R32G32_SFLOAT,
         texel<float>({1.0f, 0.5f}), texel<float>({0.0f, 1.0f})},
        {"Float32x4", DataFormat::Float32, 4, 16, VK_FORMAT_R32G32B32A32_SFLOAT,
         texel<float>({1.0f, 0.5f, 0.0f, 1.0f}), texel<float>({0.0f, 1.0f, 0.0f, 0.0f})},
        {"Float16x4", DataFormat::Float16, 4, 8, VK_FORMAT_R16G16B16A16_SFLOAT,
         texel<uint16_t>({0x3c00, 0x3800, 0, 0x3c00}), texel<uint16_t>({0, 0x3c00, 0, 0})},
    };
}

DrawItem full_screen_draw(uint64_t color, VkFormat format) {
    const uint32_t vs[]{0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
                        0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
                        0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u};
    const uint32_t fs[]{0x7E0002F2u, 0x7E0202F0u, 0x7E040280u, 0x7E0602F2u,
                        0xF800180Fu, 0x03020100u, 0xBF810000u};
    DrawItem draw;
    draw.vs = recompile_vertex(vs, std::size(vs));
    draw.fs = recompile_fragment(fs, std::size(fs));
    draw.vertex_count = 3;
    draw.ps.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    draw.ps.color_write_mask = 0xf;
    draw.color0_base = color;
    draw.color0_width = kWidth;
    draw.color0_height = 1;
    draw.color_targets[0] = {color, kWidth, 1};
    draw.ps.color_targets[0].format = format;
    draw.ps.color_targets[0].write_mask = 0xf;
    return draw;
}

// Stores (0, 1, 0, 0) to the first texels of the target.
ComputeItem partial_store(uint64_t color, const Format& format, std::vector<uint32_t>& scratch) {
    ShaderResourceTable table;
    ShaderResource buffer{};
    buffer.cls = ResourceClass::ConstantBuffer;
    buffer.binding = 2;
    buffer.format = DataFormat::Uint32;
    buffer.num_components = 1;
    buffer.stride = 4;
    buffer.size = 16;
    buffer.gpu_addr = reinterpret_cast<uint64_t>(scratch.data());
    ShaderResource image{};
    image.cls = ResourceClass::StorageImage;
    image.binding = 5;
    image.sgpr_base = 8;
    image.img_dim = 1;
    image.width = kWidth;
    image.height = image.depth = 1;
    image.format = format.view;
    image.num_components = format.components;
    image.gpu_addr = color;
    image.size = kWidth * format.bytes;
    for (uint32_t c = 0; c < 4; ++c) image.swizzle[c] = 4 + c;
    table.resources = {buffer, image};
    const uint32_t code[] = {0x7e080300u, 0x7e0a0280u,   // v4 = thread x, v5 = 0
                             0x7e000280u, 0x7e0202f2u, 0x7e040280u, 0x7e060280u,
                             0x7da808c0u,   // v_cmpx_gt_u32: EXEC = 64 > v4
                             0xf0200f08u, 0x00020004u, 0xbf810000u};
    ComputeShaderConfig config;
    config.user_sgprs.resize(24);
    config.local_x = kWidth;
    config.local_y = config.local_z = 1;
    config.native_storage_format_support =
        native_storage_format_support_bit(format.view, format.components);
    ComputeItem item;
    item.spirv = recompile_compute(code, std::size(code), &table, config);
    item.resources = std::make_shared<ShaderResourceTable>(table);
    item.user_sgprs = config.user_sgprs;
    item.code_addr = 0x4808;
    item.launch.threads_x = item.launch.local_x = kWidth;
    item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    return item;
}

class TargetHandoff : public testing::TestWithParam<Format> {};

TEST_P(TargetHandoff, APartialStoreStaysOnTheGpu) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    const Format& format = GetParam();
    prosper::frontend::register_live_renderer(".", false);
    alignas(256) static uint8_t memory[kWidth * 16];
    std::memset(memory, 0xc7, sizeof(memory));
    const auto color = reinterpret_cast<uint64_t>(memory);
    (void)render_submit_items({full_screen_draw(color, format.target)}, kWidth, 1);

    std::vector<uint32_t> scratch(4);
    const ComputeItem store = partial_store(color, format, scratch);
    ASSERT_FALSE(store.spirv.empty());
    std::vector<uint8_t> expected(size_t{kWidth} * format.bytes);
    for (uint32_t x = 0; x < kWidth; ++x)
        std::memcpy(expected.data() + size_t{x} * format.bytes,
                    (x < kWritten ? format.stored : format.drawn).data(), format.bytes);

    // Twice: the second store starts from the image the first one handed back.
    for (int round = 0; round < 2; ++round) {
        const auto before = prosper::frontend::live_compute_rtt_destination_mirror_counters();
        ASSERT_TRUE(prosper::frontend::execute_live_compute_items({store}));
        const auto after = prosper::frontend::live_compute_rtt_destination_mirror_counters();
        EXPECT_EQ(after.raw_source_seed_recorded, before.raw_source_seed_recorded + 1) << round;
        EXPECT_EQ(after.published, before.published + 1) << round;
        EXPECT_EQ(std::vector<uint8_t>(memory, memory + expected.size()), expected) << round;
        std::vector<uint8_t> held;
        std::string error;
        prosper::test::BackendPersistentResourceGuard guard;
        ASSERT_TRUE(prosper::test::readback_persistent_color_target(color, kWidth, 1, format.target,
                                                                    held, error))
            << error;
        EXPECT_EQ(held, expected) << round;
    }
}

INSTANTIATE_TEST_SUITE_P(Formats, TargetHandoff, testing::ValuesIn(formats()),
                         [](const auto& info) { return std::string(info.param.name); });
}   // namespace
