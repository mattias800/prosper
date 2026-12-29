// A pixel shader that samples an unsigned integer texture must receive the guest's integers. The
// renderer uploaded every such texture as RGBA8 UNORM: the module declares an unsigned image, so it
// compiled and ran, and each channel held the bits of a float.
//
// Drives the real live renderer. One draw returns one byte of each of the four 32-bit channels as a
// colour, and four draws rebuild every channel of every texel.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "shared/live/live_renderer.hpp"
#include "shared/live/submit_renderer/integer_sampled_upload.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kSize = 16;
constexpr size_t kTexels = size_t{kSize} * kSize;
using Texel = std::array<uint32_t, 4>;

// Guest memory: the renderer does not read a host heap address.
struct GuestMapping {
    uint64_t base = 0;
    size_t bytes = 0x100000;
    GuestMapping() {
        prosper::register_builtin_hle();
        if (auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapNamedFlexibleMemory")))
            map(reinterpret_cast<uint64_t>(&base), bytes, 2, 0,
                reinterpret_cast<uint64_t>("graphics-uint-textures"), 0);
    }
    GuestMapping(const GuestMapping&) = delete;
    GuestMapping& operator=(const GuestMapping&) = delete;
    ~GuestMapping() {
        if (!base) return;
        if (auto unmap = prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap")))
            unmap(base, bytes, 0, 0, 0, 0);
    }
};

struct UintFormat {
    const char* name;
    DataFormat format;
    uint32_t components;
    std::array<uint32_t, 4> bits;   // per channel; 0 when the format has no such channel
    friend void PrintTo(const UintFormat& f, std::ostream* out) { *out << f.name; }
};

constexpr UintFormat kFormats[] = {
    {"R8", DataFormat::Uint8, 1, {8, 0, 0, 0}},
    {"RG8", DataFormat::Uint8, 2, {8, 8, 0, 0}},
    {"RGBA8", DataFormat::Uint8, 4, {8, 8, 8, 8}},
    {"R16", DataFormat::Uint16, 1, {16, 0, 0, 0}},
    {"RG16", DataFormat::Uint16, 2, {16, 16, 0, 0}},
    {"RGBA16", DataFormat::Uint16, 4, {16, 16, 16, 16}},
    {"R32", DataFormat::Uint32, 1, {32, 0, 0, 0}},
    {"RG32", DataFormat::Uint32, 2, {32, 32, 0, 0}},
    {"RGBA32", DataFormat::Uint32, 4, {32, 32, 32, 32}},
    {"RGB10A2", DataFormat::Uint2_10_10_10, 4, {10, 10, 10, 2}},
    {"R11G11B10", DataFormat::Uint10_11_11, 3, {11, 11, 10, 0}},
};

uint32_t texel_bytes(const UintFormat& f) {
    return (f.bits[0] + f.bits[1] + f.bits[2] + f.bits[3]) / 8;
}

// Different in every channel and texel, with bits set across the whole field.
Texel stored(const UintFormat& f, uint32_t i) {
    Texel t{};
    for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t bits = f.bits[c];
        if (bits) t[c] = (0x9e3779b9u * (i * 4 + c + 1)) >> (32 - bits);
    }
    return t;
}
// Hardware returns 0 for an absent colour channel and integer 1 for absent alpha.
Texel expected(const UintFormat& f, uint32_t i) {
    Texel t = stored(f, i);
    if (!f.bits[3]) t[3] = 1;
    return t;
}

std::vector<uint8_t> linear_texels(const UintFormat& f) {
    const uint32_t bpt = texel_bytes(f);
    std::vector<uint8_t> out(kTexels * bpt);
    for (uint32_t i = 0; i < kTexels; ++i) {
        const Texel t = stored(f, i);
        uint32_t bit = 0;
        for (uint32_t c = 0; c < 4; ++c)
            for (uint32_t b = 0; b < f.bits[c]; ++b, ++bit)
                if (t[c] >> b & 1u)
                    out[size_t{i} * bpt + bit / 8] |= static_cast<uint8_t>(1u << bit % 8);
    }
    return out;
}

// The texture as the guest stores it: tiled, or linear with rows aligned to 256 bytes.
std::vector<uint8_t> guest_texels(const UintFormat& f, uint32_t tile) {
    const auto linear = linear_texels(f);
    const uint32_t bpt = texel_bytes(f);
    if (tile) {
        std::vector<uint8_t> out(tiled_surface_bytes(kSize, kSize, tile, 0, bpt));
        tile_surface(out.data(), linear.data(), kSize, kSize, tile, 0, bpt);
        return out;
    }
    const size_t row = size_t{kSize} * bpt, pitch = linear_sampled_row_pitch(kSize, bpt);
    std::vector<uint8_t> out(pitch * kSize, 0xa5);
    for (uint32_t y = 0; y < kSize; ++y)
        std::copy_n(linear.begin() + std::ptrdiff_t(y * row), row,
                    out.begin() + std::ptrdiff_t(y * pitch));
    return out;
}

// The texture's descriptor, with its bytes written at the start of `memory`.
ShaderResource texture(const UintFormat& f, TileMode mode, const GuestMapping& memory) {
    const auto tile = static_cast<uint32_t>(mode);
    const auto guest = guest_texels(f, tile);
    std::memcpy(reinterpret_cast<void*>(memory.base), guest.data(), guest.size());
    ShaderResource r{};
    r.cls = ResourceClass::Texture;
    r.binding = 4;
    r.sgpr_base = 8;
    r.img_dim = 1;
    r.width = r.height = kSize;
    r.depth = 1;
    r.declared_mip_levels = 1;
    r.tile_mode = tile;
    r.format = f.format;
    r.num_components = f.components;
    r.gpu_addr = memory.base;
    r.size = static_cast<uint32_t>(guest.size());
    for (uint32_t c = 0; c < 4; ++c) r.swizzle[c] = f.bits[c] ? 4 + c : (c == 3 ? 1 : 0);
    return r;
}

constexpr uint32_t vop1(uint32_t op, uint32_t vdst, uint32_t src) {
    return 0x7e000000u | vdst << 17 | op << 9 | src;
}

// Reads the texel under each pixel, by integer coordinate or by sampling its centre, and exports
// byte `byte` of every channel as byte / 255.
std::vector<uint32_t> byte_shader(uint32_t byte, bool sample) {
    std::vector<uint32_t> code;
    for (uint32_t v = 0; v < 2; ++v) {
        if (sample)
            code.insert(code.end(), {0x100000ffu | v << 17 | v << 9,
                                     std::bit_cast<uint32_t>(1.0f / static_cast<float>(kSize))});
        else
            code.push_back(vop1(7, v, 256 + v));   // v_cvt_u32_f32
    }
    if (sample)
        code.insert(code.end(), {0xf0800f08u, 0x00820000u});   // image_sample v[0:3], s[8:15]
    else
        code.insert(code.end(), {0xf0000f08u, 0x00020000u});   // image_load v[0:3], s[8:15]
    for (uint32_t c = 0; c < 4; ++c) {
        code.push_back(vop1(0x11 + byte, c, 256 + c));   // v_cvt_f32_ubyte<byte>
        code.insert(code.end(),
                    {0x100000ffu | c << 17 | c << 9, std::bit_cast<uint32_t>(1.0f / 255.0f)});
    }
    code.insert(code.end(), {0xf800000fu, 0x03020100u, 0xbf810000u});
    return code;
}

// The four 32-bit channels each pixel received, or an empty vector when a draw did not run.
std::vector<Texel> graphics_reads(const ShaderResource& source, bool sample) {
    constexpr uint32_t vs[] = {0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
                               0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
                               0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u};
    auto table = std::make_shared<ShaderResourceTable>();
    table->resources.push_back(source);
    const PixelSystemInputMapping positions{0x300u, 0x300u};
    prosper::frontend::register_live_renderer(".", false);
    std::vector<Texel> texels(kTexels);
    for (uint32_t byte = 0; byte < 4; ++byte) {
        const auto ps = byte_shader(byte, sample);
        DrawItem draw;
        draw.vs = recompile_vertex(vs, std::size(vs));
        draw.fs = recompile_fragment(ps.data(), ps.size(), table.get(), &positions);
        if (draw.fs.empty()) return {};
        draw.prt = table;
        draw.vertex_count = 3;
        draw.ps.topology = 3;
        draw.ps.color_write_mask = 15;
        draw.color0_base = 0x72000000;
        draw.color0_width = draw.color0_height = kSize;
        const std::vector<uint8_t> image = render_submit_items({draw}, kSize, kSize);
        if (image.size() != kTexels * 4) return {};
        for (size_t i = 0; i < kTexels; ++i)
            for (size_t c = 0; c < 4; ++c)
                texels[i][c] |= static_cast<uint32_t>(image[i * 4 + c]) << byte * 8;
    }
    return texels;
}

void expect_guest_integers(const UintFormat& f, const std::vector<Texel>& read) {
    ASSERT_EQ(read.size(), kTexels) << "the draw did not run";
    for (uint32_t i = 0; i < kTexels; ++i)
        ASSERT_EQ(read[i], expected(f, i)) << f.name << " at " << i % kSize << "," << i / kSize;
}

class GraphicsUintTextures : public testing::TestWithParam<UintFormat> {
protected:
    void SetUp() override { ASSERT_NE(guest_.base, 0u); }
    GuestMapping guest_;
};

TEST_P(GraphicsUintTextures, ALoadReturnsTheGuestIntegers) {
    for (const TileMode tile : {TileMode::Linear, TileMode::Sw4KbS, TileMode::Sw64KbRX}) {
        SCOPED_TRACE(static_cast<uint32_t>(tile));
        expect_guest_integers(GetParam(), graphics_reads(texture(GetParam(), tile, guest_), false));
    }
}

// An unsigned image has no linear filter, whatever the guest's sampler asks for.
TEST_P(GraphicsUintTextures, ASampleReturnsTheGuestIntegers) {
    ShaderResource source = texture(GetParam(), TileMode::Sw64KbRX, guest_);
    for (const uint32_t filter : {0u, 1u}) {
        source.mag_filter = source.min_filter = source.mip_filter = filter;
        expect_guest_integers(GetParam(), graphics_reads(source, true));
    }
}

// The guest drew into a 16-bit UNORM target and then stored to it from compute through an integer
// view: the renderer still holds the UNORM image, and guest memory has the same bytes.
TEST(GraphicsUintTexturesOverATarget, AnIntegerReadOfAStored16BitUnormTargetReadsGuestMemory) {
    const GuestMapping guest;
    ASSERT_NE(guest.base, 0u);
    const UintFormat& f = kFormats[6];   // R32
    const ShaderResource source = texture(f, TileMode::Sw64KbRX, guest);
    prosper::frontend::register_live_renderer(".", false);
    for (const bool memory_current : {false, true}) {   // a dropped draw keeps the old picture
        notify_live_render_target_image_written(
            {.gpu_addr = guest.base,
             .width = kSize,
             .height = kSize,
             .format = LiveTargetPixelFormat::Rg16Unorm,
             .linear_pixels = std::make_shared<const std::vector<uint8_t>>(linear_texels(f)),
             .guest_memory_current = memory_current});
        const auto read = graphics_reads(source, false);
        if (memory_current)
            expect_guest_integers(f, read);
        else
            for (const Texel& texel : read) EXPECT_EQ(texel, Texel{}) << "the draw is dropped";
    }
}

class ClearedUintTextures : public GraphicsUintTextures {};

// The metadata alone says what a cleared texture holds: "one" is a channel's maximum. With one or two
// channels the renderer does not trust metadata that no render target has claimed.
TEST_P(ClearedUintTextures, ReadZeroOrTheMaximum) {
    const UintFormat& f = GetParam();
    ShaderResource source = texture(f, TileMode::Sw64KbRX, guest_);
    source.compression_enabled = true;
    source.alpha_is_on_msb = true;
    source.metadata_addr = guest_.base + 0x80000;
    const auto metadata = static_cast<size_t>(
        gfx10_dcc_metadata_bytes(kSize, kSize, 1, source.tile_mode, texel_bytes(f), false));
    ASSERT_GT(metadata, 0u);
    for (const uint32_t code : {0x00u, 0x40u, 0x80u, 0xc0u}) {
        SCOPED_TRACE(code);
        std::memset(reinterpret_cast<void*>(source.metadata_addr), static_cast<int>(code),
                    metadata);
        const auto read = graphics_reads(source, false);
        ASSERT_EQ(read.size(), kTexels) << "the draw did not run";
        const auto held = [&](uint32_t c) {
            if (!f.bits[c]) return 1u;   // the absent alpha
            const bool one = (code & (c == 3 ? 0x40u : 0x80u)) != 0;
            return one ? 0xffffffffu >> (32 - f.bits[c]) : 0u;
        };
        for (const Texel& texel : read)
            ASSERT_EQ(texel, (Texel{held(0), held(1), held(2), held(3)}));
    }
}

// What the renderer holds decides whether an integer read can be right: the stencil plane is integers,
// a colour or the depth plane is not (Kena samples the stencil of its scene).
TEST(SampledClassMismatch, OnlyAnIntegerReadOfAColourOrDepthDropsTheDraw) {
    using prosper::frontend::submit_renderer::report_sampled_class_mismatch;
    ShaderResource stencil{};
    stencil.format = DataFormat::Uint8;
    stencil.num_components = 1;
    SpirvDescriptorBinding read{};
    read.kind = SpirvDescriptorKind::CombinedImageSampler;
    read.image_numeric_class = SpirvImageNumericClass::Uint;
    const auto drops = [&](VkFormat bound, VkImageAspectFlags plane) {
        return report_sampled_class_mismatch(stencil, read, bound, plane, 0x3135);
    };
    EXPECT_FALSE(drops(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_STENCIL_BIT));
    EXPECT_TRUE(drops(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_DEPTH_BIT));
    EXPECT_TRUE(drops(VK_FORMAT_R8G8B8A8_UNORM, 0));
    EXPECT_FALSE(drops(VK_FORMAT_R8_UINT, 0));
    read.image_numeric_class = SpirvImageNumericClass::Float;
    EXPECT_FALSE(drops(VK_FORMAT_R8G8B8A8_UNORM, 0));
}

INSTANTIATE_TEST_SUITE_P(ThreeOrMoreChannels, ClearedUintTextures,
                         testing::Values(kFormats[2], kFormats[5], kFormats[8], kFormats[9],
                                         kFormats[10]),
                         [](const auto& test) { return std::string(test.param.name); });
INSTANTIATE_TEST_SUITE_P(Formats, GraphicsUintTextures, testing::ValuesIn(kFormats),
                         [](const auto& test) { return std::string(test.param.name); });
// The renderer hands a draw a 5_6_5 texture (image format 133) as RGBA8, which holds every step of it.
TEST(GraphicsPackedTextures, AFiveSixFiveTextureIsSampledAsItsColours) {
    constexpr uint32_t vs[] = {0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
                               0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
                               0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u};
    // v[0:1] = the pixel; image_load v[0:3], s[8:15]; export.
    constexpr uint32_t ps[] = {vop1(7, 0, 256), vop1(7, 1, 257), 0xf0000f08u, 0x00020000u,
                               0xf800000fu,     0x03020100u,     0xbf810000u};
    const GuestMapping memory;
    ASSERT_NE(memory.base, 0u);
    const UintFormat words{"R16", DataFormat::Uint16, 1, {16, 0, 0, 0}};
    for (const TileMode mode : {TileMode::Linear, TileMode::Sw64KbRX}) {
        SCOPED_TRACE(static_cast<uint32_t>(mode));
        auto table = std::make_shared<ShaderResourceTable>();
        table->resources.push_back(texture(words, mode, memory));
        ShaderResource& r = table->resources[0];
        r.format = DataFormat::Unorm5_6_5;
        r.num_components = 3;
        for (uint32_t c = 0; c < 3; ++c) r.swizzle[c] = 4 + c;
        const PixelSystemInputMapping positions{0x300u, 0x300u};
        prosper::frontend::register_live_renderer(".", false);
        DrawItem draw;
        draw.vs = recompile_vertex(vs, std::size(vs));
        draw.fs = recompile_fragment(ps, std::size(ps), table.get(), &positions);
        ASSERT_FALSE(draw.fs.empty());
        draw.prt = table;
        draw.vertex_count = 3;
        draw.ps.topology = 3;
        draw.ps.color_write_mask = 15;
        draw.color0_base = 0x72000000;
        draw.color0_width = draw.color0_height = kSize;
        const std::vector<uint8_t> image = render_submit_items({draw}, kSize, kSize);
        ASSERT_EQ(image.size(), kTexels * 4);
        for (uint32_t i = 0; i < kTexels; ++i) {
            std::array<uint8_t, 4> want{}, got{};
            unorm5_6_5_to_rgba8(static_cast<uint16_t>(stored(words, i)[0]), want.data());
            std::memcpy(got.data(), image.data() + size_t{i} * 4, 4);
            ASSERT_EQ(got, want) << "texel " << i;
        }
    }
}

}   // namespace
