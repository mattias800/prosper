// A compute program that reads a rendered image through a 2D-array view. With one layer the view
// shows the plain image at that address, so the renderer's pixels are its content; with two, the
// second layer is nobody's render target and guest memory answers for both.
#include "fixtures/render_runner.h"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/submit_renderer/plain_storage_image.hpp"

#include <gtest/gtest.h>

#include <iterator>
#include <memory>
#include <vector>

using namespace prosper::gpu;

namespace {

constexpr uint32_t kWidth = 64;

ShaderResource image(uint32_t binding, uint32_t dim, uint32_t layers,
                     std::vector<uint8_t>& memory) {
    ShaderResource r{};
    r.cls = binding == 4 ? ResourceClass::Texture : ResourceClass::StorageImage;
    r.binding = binding;
    r.sgpr_base = binding == 4 ? 0 : 8;
    r.img_dim = dim;
    r.width = kWidth;
    r.height = 1;
    r.depth = layers;
    r.format = DataFormat::Uint8;
    r.num_components = 4;
    r.gpu_addr = reinterpret_cast<uint64_t>(memory.data());
    r.size = kWidth * 4 * layers;
    for (uint32_t c = 0; c < 4; ++c) r.swizzle[c] = 4 + c;
    return r;
}

// Copies layer 0 of the array at `guest` while the renderer holds `rendered` at the same address.
std::vector<uint8_t> copy_through_array_view(uint32_t layers, std::vector<uint8_t>& guest,
                                             const std::vector<uint8_t>& rendered) {
    const uint64_t address = reinterpret_cast<uint64_t>(guest.data());
    set_live_target_query([=](uint64_t addr) { return addr == address; });
    set_live_target_reader(
        [&, address](uint64_t addr, LiveTargetSnapshot& snapshot, const LiveTargetWanted&) {
            if (addr != address) return false;
            snapshot.width = kWidth;
            snapshot.height = 1;
            snapshot.format = LiveTargetPixelFormat::Rgba8Unorm;
            snapshot.pixels = std::make_shared<std::vector<uint8_t>>(rendered);
            return true;
        });
    std::vector<uint32_t> indices(kWidth), dummy(4, 0);
    for (uint32_t i = 0; i < kWidth; ++i) indices[i] = i;
    std::vector<uint8_t> output(size_t{kWidth} * 4, 0xee);
    ShaderResourceTable table;
    for (uint32_t binding = 0; binding < 4; ++binding) {
        ShaderResource buffer{};
        buffer.cls = ResourceClass::ConstantBuffer;
        buffer.binding = binding;
        buffer.gpu_addr = reinterpret_cast<uint64_t>(binding ? dummy.data() : indices.data());
        buffer.size = binding ? 16 : kWidth * 4;
        table.resources.push_back(buffer);
    }
    table.resources.push_back(image(4, 5, layers, guest));
    table.resources.push_back(image(5, 1, 1, output));
    // v4 = x, v5 = 0, v6 = 0; image_load v[0:3], v[4:6], s[0:7] 2d_array; image_store v[0:3] at
    // v[4:5], s[8:15] 2d
    const uint32_t code[] = {0x7e080300u, 0x7e0a0280u, 0x7e0c0280u, 0xf0000f28u, 0x00000004u,
                             0xbf8c3f70u, 0xf0200f08u, 0x00020004u, 0xbf810000u};
    ComputeItem item;
    item.spirv = recompile_valu(code, std::size(code), 1, 0, &table);
    EXPECT_FALSE(item.spirv.empty());
    item.resources = std::make_shared<ShaderResourceTable>(table);
    item.launch.threads_x = kWidth;
    item.launch.local_x = 64;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    item.code_addr = 0x5672;
    EXPECT_TRUE(prosper::frontend::execute_live_compute_items({item}));
    set_live_target_query({});
    set_live_target_reader({});
    return output;
}

TEST(ComputeArrayViewOfRender, OneLayerShowsTheRenderedImageAndTwoShowMemory) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    std::vector<uint8_t> rendered(size_t{kWidth} * 4), guest(size_t{kWidth} * 8, 0x21);
    for (size_t i = 0; i < rendered.size(); ++i) rendered[i] = static_cast<uint8_t>(i * 7 + 3);
    EXPECT_EQ(copy_through_array_view(1, guest, rendered), rendered);
    EXPECT_EQ(copy_through_array_view(2, guest, rendered),
              std::vector<uint8_t>(size_t{kWidth} * 4, 0x21));
}

TEST(PlainStorageImage, OnlyWhatOneLayerOfMemoryHolds) {
    using prosper::frontend::submit_renderer::plain_storage_image;
    std::vector<uint8_t> memory(size_t{kWidth} * 8);
    SpirvDescriptorBinding declared{};
    declared.image_dim = 1;
    declared.image_arrayed = true;
    ShaderResource plain;
    ASSERT_TRUE(plain_storage_image(image(5, 5, 1, memory), declared, plain));
    EXPECT_EQ(plain.img_dim, 1u);
    EXPECT_FALSE(plain_storage_image(image(5, 5, 2, memory), declared, plain));
    EXPECT_FALSE(plain_storage_image(image(4, 5, 1, memory), declared, plain)) << "not a UAV";
    declared.image_arrayed = false;
    EXPECT_FALSE(plain_storage_image(image(5, 1, 1, memory), declared, plain)) << "plain already";

    // R11G11B10 written as words: only where the shader declares the words.
    ShaderResource packed = image(5, 1, 1, memory);
    packed.format = DataFormat::Float10_11_11;
    packed.num_components = 3;
    EXPECT_FALSE(plain_storage_image(packed, declared, plain));
    declared.image_numeric_class = SpirvImageNumericClass::Uint;
    declared.storage_image_format = kSpirvImageFormatR32ui;
    ASSERT_TRUE(plain_storage_image(packed, declared, plain));
    EXPECT_EQ(plain.format, DataFormat::Uint32);
    EXPECT_EQ(plain.num_components, 1u);
}
}   // namespace
