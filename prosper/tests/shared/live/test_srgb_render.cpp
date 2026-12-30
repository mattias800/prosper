// sRGB textures and colour targets (#263). The guest's memory holds encoded bytes; the hardware
// decodes a texture whose T# format is sRGB when a shader reads it, and encodes a target whose
// NUMBER_TYPE is SRGB when a shader writes it, blending in linear light. 128 is linear one half as a
// plain byte, 188 the same light encoded.
#include "fixtures/render_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "shared/live/live_renderer.hpp"

#include <array>
#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <memory>
#include <vector>

using namespace prosper::gpu;

namespace {
constexpr uint32_t kSize = 64;
constexpr uint64_t kTargetA = 0x74300000, kTargetB = 0x74400000;

DrawItem draw(const std::vector<uint32_t>& ps, uint64_t target, VkFormat format,
              const ShaderResource* texture = nullptr) {
    static const uint32_t vs[] = {
        0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
        0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
        0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u,
    };
    auto table = std::make_shared<ShaderResourceTable>();
    if (texture) table->resources.push_back(*texture);
    DrawItem item;
    item.vs = recompile_vertex(vs, std::size(vs));
    const PixelSystemInputMapping positions{0x300u, 0x300u};
    item.fs = recompile_fragment(ps.data(), ps.size(), table.get(), &positions);
    item.prt = table;
    item.vertex_count = 3;
    item.ps.topology = 3;
    item.ps.color_write_mask = 15;
    item.ps.color0_format = item.ps.color_targets[0].format = static_cast<uint32_t>(format);
    item.color0_base = target;
    item.color0_width = item.color0_height = kSize;
    return item;
}

std::vector<uint32_t> constant(float rgb, float alpha) {
    return {0x7e0002ffu, std::bit_cast<uint32_t>(rgb),
            0x7e0202ffu, std::bit_cast<uint32_t>(alpha),
            0xf800000fu, 0x01000000u,
            0xbf810000u};
}

// image_sample v[0:3], (x / kSize, y / kSize), dim 2D
std::vector<uint32_t> copy_texture() {
    return {0x100000ffu, std::bit_cast<uint32_t>(1.0f / kSize),
            0x100202ffu, std::bit_cast<uint32_t>(1.0f / kSize),
            0xf0800f08u, 0x00820000u,
            0xf800000fu, 0x03020100u,
            0xbf810000u};
}

ShaderResource texture(uint64_t address, bool srgb) {
    ShaderResource r{};
    r.cls = ResourceClass::Texture;
    r.format = DataFormat::Unorm8;
    r.num_components = 4;
    r.binding = 4;
    r.sgpr_base = 8;
    r.img_dim = 1;
    r.width = r.height = kSize;
    r.depth = 1;
    r.srgb = srgb;
    r.gpu_addr = address;
    r.size = kSize * kSize * 4;
    return r;
}

class SrgbRender : public ::testing::Test {
protected:
    static void SetUpTestSuite() { prosper::frontend::register_live_renderer(".", false); }
};

void expect_all(const std::vector<uint8_t>& image, int rgb, int alpha) {
    ASSERT_EQ(image.size(), size_t{kSize} * kSize * 4);
    for (size_t i = 0; i < image.size(); ++i)
        ASSERT_NEAR(image[i], i % 4 == 3 ? alpha : rgb, 1) << "byte " << i;
}
}   // namespace

TEST_F(SrgbRender, ATargetEncodesWhatTheShaderWrites) {
    expect_all(render_submit_items({draw(constant(0.5f, 0.5f), kTargetA, VK_FORMAT_R8G8B8A8_SRGB)},
                                   kSize, kSize),
               188, 128);
    expect_all(render_submit_items({draw(constant(0.5f, 0.5f), kTargetB, VK_FORMAT_R8G8B8A8_UNORM)},
                                   kSize, kSize),
               128, 128);
}

TEST_F(SrgbRender, ATargetBlendsInLinearLight) {
    const DrawItem black = draw(constant(0.0f, 1.0f), kTargetA, VK_FORMAT_R8G8B8A8_SRGB);
    DrawItem half = draw(constant(1.0f, 0.5f), kTargetA, VK_FORMAT_R8G8B8A8_SRGB);
    half.ps.blend_enable = true;
    half.ps.src_color_blend_factor = VK_BLEND_FACTOR_SRC_ALPHA;
    half.ps.dst_color_blend_factor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    half.ps.src_alpha_blend_factor = VK_BLEND_FACTOR_ZERO;
    half.ps.dst_alpha_blend_factor = VK_BLEND_FACTOR_ONE;
    expect_all(render_submit_items({black, half}, kSize, kSize), 188, 255);
}

// The last draw covers the first, so the image is what its own format makes of one half.
TEST_F(SrgbRender, DrawsOfBothKindsOnOneTargetKeepTheirOwn) {
    const DrawItem encoded = draw(constant(0.5f, 0.5f), kTargetA, VK_FORMAT_R8G8B8A8_SRGB);
    const DrawItem plain = draw(constant(0.5f, 0.5f), kTargetA, VK_FORMAT_R8G8B8A8_UNORM);
    expect_all(render_submit_items({encoded, plain}, kSize, kSize), 128, 128);
    expect_all(render_submit_items({plain, encoded}, kSize, kSize), 188, 128);
}

// The memory is the same whichever way it was written: a later pass may read a plain target as an
// sRGB texture, and the reverse.
TEST_F(SrgbRender, ATextureOfATargetDecodesByItsOwnFormat) {
    struct Case {
        VkFormat written;
        bool read_srgb;
        int expected;
    };
    for (const Case& c :
         {Case{VK_FORMAT_R8G8B8A8_UNORM, true, 55}, Case{VK_FORMAT_R8G8B8A8_SRGB, true, 128},
          Case{VK_FORMAT_R8G8B8A8_SRGB, false, 188}, Case{VK_FORMAT_R8G8B8A8_UNORM, false, 128}}) {
        SCOPED_TRACE(c.expected);
        const ShaderResource read = texture(kTargetA, c.read_srgb);
        expect_all(
            render_submit_items({draw(constant(0.5f, 0.5f), kTargetA, c.written),
                                 draw(copy_texture(), kTargetB, VK_FORMAT_R8G8B8A8_UNORM, &read)},
                                kSize, kSize),
            c.expected, 128);
    }
}

TEST_F(SrgbRender, EveryByteSurvivesATextureToTargetCopy) {
    std::vector<uint8_t> guest(size_t{kSize} * kSize * 4);
    for (size_t i = 0; i < guest.size(); ++i)
        guest[i] = static_cast<uint8_t>(i % 4 == 3 ? i / 7 : i / 4);
    ShaderResource read = texture(0x900000, true);
    read.host_data = guest.data();
    read.host_data_size = guest.size();
    const auto copy = render_submit_items(
        {draw(copy_texture(), kTargetB, VK_FORMAT_R8G8B8A8_SRGB, &read)}, kSize, kSize);
    ASSERT_EQ(copy.size(), guest.size());
    for (size_t i = 0; i < copy.size(); ++i) ASSERT_NEAR(copy[i], guest[i], 1) << i;
}

TEST(SrgbSampler, TheSamplerCanForceOrSkipTheDecode) {
    ShaderResource r = texture(0x1000, false);
    const uint32_t force[4] = {1u << 20}, skip[4] = {1u << 31}, plain[4] = {};
    apply_sampler_descriptor(r, force);
    EXPECT_TRUE(r.srgb);
    apply_sampler_descriptor(r, plain);
    EXPECT_TRUE(r.srgb) << "a plain sampler keeps what the texture says";
    apply_sampler_descriptor(r, skip);
    EXPECT_FALSE(r.srgb);
    r.format = DataFormat::Float16;
    apply_sampler_descriptor(r, force);
    EXPECT_FALSE(r.srgb) << "only 8-bit and block-compressed colours have an sRGB form";
}

// The planes of a film: one channel, which the descriptor puts in alpha alone.
TEST(SrgbSampler, ForcingTheDecodeLeavesAlphaAsItIs) {
    const uint32_t force[4] = {1u << 20};
    const auto forced = [&](std::array<uint32_t, 4> swizzle) {
        ShaderResource r;
        r.format = DataFormat::Unorm8;
        std::copy(swizzle.begin(), swizzle.end(), r.swizzle);
        apply_sampler_descriptor(r, force);
        return r.srgb;
    };
    EXPECT_FALSE(forced({0, 0, 0, 4}));
    EXPECT_FALSE(forced({1, 1, 1, 4}));
    EXPECT_FALSE(forced({7, 7, 7, 7}));
    EXPECT_TRUE(forced({4, 0, 0, 1}));
    EXPECT_TRUE(forced({4, 5, 6, 7}));
}

TEST(SrgbSampler, AUseStartsFromItsOwnTexture) {
    const uint32_t skip[4] = {1u << 31}, plain[4] = {};
    for (const bool srgb : {true, false}) {
        ShaderResource r = texture(0x1000, srgb);
        apply_sampler_descriptor(r, skip);   // the metadata's sampler
        ASSERT_TRUE(attach_image_use(r, 0x10, plain, srgb));
        EXPECT_EQ(r.srgb, srgb);
        ASSERT_TRUE(attach_image_use(r, 0x10, skip, srgb));
        EXPECT_FALSE(r.srgb);
        ASSERT_TRUE(attach_image_use(r, 0x10, nullptr, srgb));
        EXPECT_EQ(r.srgb, srgb) << "a load has no sampler that could skip the decode";
    }
}
