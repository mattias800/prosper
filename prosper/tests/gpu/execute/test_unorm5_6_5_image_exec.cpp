// Image format 133 (5_6_5_UNORM) through the real compute backend: a texture has Vulkan's own format,
// a storage image goes through the raw RGBA32_UINT form. The format was unmapped, and every dispatch
// that read RE Engine's full-screen image of it was skipped.
#include "fixtures/compute_row_copy.hpp"
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/folded_target_bits.hpp"
#include "shared/live/live_compute.hpp"

#include <vulkan/vulkan.h>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::test::row_copy;
namespace live = prosper::frontend;

namespace {
constexpr DataFormat kPacked = DataFormat::Unorm5_6_5;
constexpr size_t kTexels = size_t{kWidth} * kHeight;

// Red in the low bits. Each field takes all its values, and never the same one in two fields.
constexpr std::array<uint32_t, 3> fields(uint32_t i) {
    return {i & 31u, (i * 5 + 3) & 63u, (i * 3 + 17) & 31u};
}
std::vector<uint8_t> packed_image() {
    std::vector<uint8_t> out(kTexels * 2);
    for (uint32_t i = 0; i < kTexels; ++i) {
        const auto f = fields(i);
        const auto word = static_cast<uint16_t>(f[0] | f[1] << 5 | f[2] << 11);
        std::memcpy(out.data() + size_t{i} * 2, &word, sizeof(word));
    }
    return out;
}
std::vector<uint8_t> tiled_bytes(const std::vector<uint8_t>& linear, uint32_t tile) {
    std::vector<uint8_t> out(tiled_surface_bytes(kWidth, kHeight, tile, 0, 2));
    tile_surface(out.data(), linear.data(), kWidth, kHeight, tile, 0, 2);
    return out;
}

class Unorm565Image : public testing::TestWithParam<uint32_t> {
protected:
    void SetUp() override {
        live::execute_live_compute_items({});
        const auto device = live::live_compute_storage_image_device();
        ASSERT_TRUE(device.initialized) << "production Vulkan initialization failed";
        if (!device.features.storage_image_capable())
            GTEST_SKIP() << "device cannot execute the production storage-image contract";
    }
    static ShaderResource packed(uint32_t binding, std::vector<uint8_t>& guest) {
        ShaderResource r = image(binding, kPacked, 3, guest);
        r.tile_mode = GetParam();
        r.swizzle[3] = 1;   // the constant one, as in the games' descriptors
        return r;
    }
    static std::vector<uint8_t> guest_image() {
        return GetParam() ? tiled_bytes(packed_image(), GetParam()) : packed_image();
    }
};
}   // namespace

TEST_P(Unorm565Image, AShaderReadsNormalizedFields) {
    std::vector<uint8_t> source = guest_image();
    std::vector<uint8_t> output(kTexels * 16, 0);
    ASSERT_TRUE(copy_row_zero(packed(4, source), image(5, DataFormat::Float32, 4, output)));
    for (uint32_t x = 0; x < kWidth; ++x) {
        std::array<float, 4> read{};
        std::memcpy(read.data(), output.data() + size_t{x} * 16, 16);
        const auto f = fields(x);
        ASSERT_NEAR(read[0], static_cast<float>(f[0]) / 31.0f, 1e-6f) << "x=" << x;
        ASSERT_NEAR(read[1], static_cast<float>(f[1]) / 63.0f, 1e-6f) << "x=" << x;
        ASSERT_NEAR(read[2], static_cast<float>(f[2]) / 31.0f, 1e-6f) << "x=" << x;
        ASSERT_EQ(read[3], 1.0f) << "x=" << x;
    }
}

// Row 0 is copied into an image that holds other texels; the second row keeps them.
TEST_P(Unorm565Image, AStoreWritesTheSameFields) {
    std::vector<uint8_t> source = guest_image();
    const std::vector<uint8_t> held = pattern(kTexels * 2, 9);
    std::vector<uint8_t> target = GetParam() ? tiled_bytes(held, GetParam()) : held;
    ASSERT_TRUE(copy_row_zero(packed(4, source), packed(5, target)));
    std::vector<uint8_t> expected = held;
    const std::vector<uint8_t> row = packed_image();
    std::memcpy(expected.data(), row.data(), size_t{kWidth} * 2);
    EXPECT_EQ(target, GetParam() ? tiled_bytes(expected, GetParam()) : expected);
}

INSTANTIATE_TEST_SUITE_P(Layouts, Unorm565Image, testing::Values(0u, 27u));

TEST(Unorm565Format, TheDescriptorFormatIsKnown) {
    Gen5ImageFormatInfo info;
    ASSERT_TRUE(gen5_image_format(133, &info));
    EXPECT_EQ(info.format, kPacked);
    EXPECT_EQ(info.num_components, 3u);
    EXPECT_EQ(info.bytes_per_block, 2u);
    EXPECT_EQ(packed_image_texel_bytes(kPacked), 2u);
}

// A render target of this format is kept as RGBA8. Eight bits hold every step of five and six.
TEST(Unorm565Format, AFoldedTargetGivesTheGuestsHalfwordsBack) {
    const std::vector<uint8_t> guest = packed_image();
    auto rgba8 = std::make_shared<std::vector<uint8_t>>(kTexels * 4);
    for (size_t i = 0; i < kTexels; ++i) {
        uint16_t word = 0;
        std::memcpy(&word, guest.data() + i * 2, sizeof(word));
        unorm5_6_5_to_rgba8(word, rgba8->data() + i * 4);
    }
    LiveTargetSnapshot snapshot;
    snapshot.width = kWidth;
    snapshot.height = kHeight;
    snapshot.pixels = rgba8;
    snapshot.guest_format = VK_FORMAT_B5G6R5_UNORM_PACK16;
    ASSERT_EQ(live::restore_folded_target_bits(snapshot, kPacked, 3, false),
              live::FoldedTarget::Restored);
    EXPECT_EQ(*snapshot.pixels, guest);
}
