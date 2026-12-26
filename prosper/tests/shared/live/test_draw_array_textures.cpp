// A pixel shader that samples one layer of a 2D array gets that layer, whatever the texel format is.
// The Pathless keeps its terrain in arrays of RGBA8 and 16-bit textures; every draw got layer 0.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "shared/live/live_renderer.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <iterator>
#include <memory>
#include <ostream>
#include <span>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kSize = 4, kLayers = 3, kTarget = 8, kPitch = 256;
constexpr size_t kStride = size_t{kPitch} * kSize;

// Three texels, one per layer, and what an eighth of red and green is as eight bits.
struct Case {
    const char* name;
    DataFormat format;
    uint32_t channels, bytes;
    std::array<uint64_t, kLayers> texels;
    std::array<std::array<uint8_t, 2>, kLayers> wanted;
};
void PrintTo(const Case& c, std::ostream* out) {
    *out << c.name;
}

const Case kCases[] = {
    {"Unorm8x4",
     DataFormat::Unorm8,
     4,
     4,
     {0xffff0000u, 0xff0000ffu, 0xff00ffffu},
     {{{0, 0}, {32, 0}, {32, 32}}}},
    {"Unorm8x2",
     DataFormat::Unorm8,
     2,
     2,
     {0x0000u, 0x00ffu, 0xff00u},
     {{{0, 0}, {32, 0}, {0, 32}}}},
    {"Unorm16x1",
     DataFormat::Unorm16,
     1,
     2,
     {0x0000u, 0x8000u, 0xffffu},
     {{{0, 0}, {16, 0}, {32, 0}}}},
    {"Unorm16x2",
     DataFormat::Unorm16,
     2,
     4,
     {0u, 0x00008000u, 0x8000ffffu},
     {{{0, 0}, {16, 0}, {32, 16}}}},
    {"Unorm16x4",
     DataFormat::Unorm16,
     4,
     8,
     {0xffff000000000000ull, 0xffff000000008000ull, 0xffff00008000ffffull},
     {{{0, 0}, {16, 0}, {32, 16}}}},
    // 4.0 and 8.0: more than an eight-bit texel holds.
    {"Float16x4",
     DataFormat::Float16,
     4,
     8,
     {0x3c00000000003c00ull, 0x3c00000044000000ull, 0x3c00000048004400ull},
     {{{32, 0}, {0, 128}, {128, 255}}}},
    {"Float16x1",
     DataFormat::Float16,
     1,
     2,
     {0x0000u, 0x3c00u, 0x4400u},
     {{{0, 0}, {32, 0}, {128, 0}}}},
    {"Unorm2_10_10_10",
     DataFormat::Unorm2_10_10_10,
     4,
     4,
     {0xc0000000u, 0xc00003ffu, 0xc00ffc00u},
     {{{0, 0}, {32, 0}, {0, 32}}}},
    // Red and green have six bits below a five-bit exponent: 1.0 is 0x3c0, 4.0 is 0x440.
    {"Float10_11_11",
     DataFormat::Float10_11_11,
     3,
     4,
     {0u, 0x3c0u, 0x3c0u | (0x440u << 11)},
     {{{0, 0}, {32, 0}, {32, 128}}}},
};

constexpr std::array<uint32_t, 2> kLayered{0xf09c0f28u, 0x00820004u};   // image_sample_lz, 2D_ARRAY
constexpr std::array<uint32_t, 2> kWithoutLayer{0xf09c0f08u, 0x00820004u};   // image_sample_lz, 2D

class DrawArrayTextures : public ::testing::TestWithParam<Case> {
protected:
    static void SetUpTestSuite() { prosper::frontend::register_live_renderer(".", false); }

    // Red and green of the middle of `layer`, as `sample` reads it: v[4:6] is the coordinate, v7 is 0.
    std::array<uint8_t, 2> sampled(uint32_t layer, std::span<const uint32_t> sample) {
        const Case& c = GetParam();
        for (uint32_t l = 0; l < kLayers; ++l)
            for (uint32_t y = 0; y < kSize; ++y)
                for (uint32_t x = 0; x < kSize; ++x)
                    std::memcpy(guest_.data() + l * kStride + size_t{y} * kPitch +
                                    size_t{x} * c.bytes,
                                &c.texels[l], c.bytes);
        ShaderResource array{};
        array.cls = ResourceClass::Texture;
        array.binding = 4;
        array.sgpr_base = 8;
        array.img_dim = 5;
        array.width = array.height = kSize;
        array.depth = kLayers;
        array.format = c.format;
        array.num_components = c.channels;
        array.layer_stride_bytes = kStride;
        array.linear_row_pitch_bytes = kPitch;
        array.gpu_addr = 0x76000000;
        array.size = static_cast<uint32_t>(guest_.size());
        array.host_data = guest_.data();
        array.host_data_size = guest_.size();
        auto table = std::make_shared<ShaderResourceTable>();
        table->resources.push_back(array);
        const uint32_t eighth = std::bit_cast<uint32_t>(0.125f);
        std::vector<uint32_t> ps{0x7e0e0280u, 0x7e0802f0u, 0x7e0a02f0u, 0x7e0c02ffu,
                                 std::bit_cast<uint32_t>(static_cast<float>(layer))};
        ps.insert(ps.end(), sample.begin(), sample.end());
        const uint32_t scale_and_export[] = {0xbf8c3f70u, 0x100000ffu, eighth, 0x100202ffu,
                                             eighth,      0x100404ffu, eighth, 0xf800180fu,
                                             0x03020100u, 0xbf810000u};
        ps.insert(ps.end(), std::begin(scale_and_export), std::end(scale_and_export));
        static const uint32_t vs[] = {
            0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
            0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
            0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u,
        };
        DrawItem item;
        item.vs = recompile_vertex(vs, std::size(vs));
        item.fs = recompile_fragment(ps.data(), ps.size(), table.get());
        EXPECT_FALSE(item.fs.empty());
        item.prt = std::move(table);
        item.vertex_count = 3;
        item.ps.topology = 3;
        item.ps.color_write_mask = 15;
        item.color0_base = 0x77000000;
        item.color0_width = item.color0_height = kTarget;
        const auto pixels = render_submit_items({item}, kTarget, kTarget);
        EXPECT_EQ(pixels.size(), size_t{kTarget} * kTarget * 4u);
        return pixels.size() < 2 ? std::array<uint8_t, 2>{}
                                 : std::array<uint8_t, 2>{pixels[0], pixels[1]};
    }
    static void expect_near(const std::array<uint8_t, 2>& actual,
                            const std::array<uint8_t, 2>& wanted) {
        EXPECT_NEAR(actual[0], wanted[0], 1);
        EXPECT_NEAR(actual[1], wanted[1], 1);
    }

    std::array<uint8_t, kStride * kLayers> guest_{};
};
}   // namespace

TEST_P(DrawArrayTextures, EachLayerIsItsOwn) {
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
        SCOPED_TRACE(layer);
        expect_near(sampled(layer, kLayered), GetParam().wanted[layer]);
    }
}

// The same texture for an instruction without a layer, after a draw that used it as an array.
TEST_P(DrawArrayTextures, AnInstructionWithoutALayerReadsTheFirst) {
    (void)sampled(2, kLayered);
    (void)sampled(2, kWithoutLayer);
    expect_near(sampled(2, kWithoutLayer), GetParam().wanted[0]);
}

// Bias, offset and gradients come before the coordinate, and the layer is its last component.
TEST_P(DrawArrayTextures, EveryFormOfSampleHasTheLayer) {
    const std::vector<uint32_t> forms[] = {
        {0xf0940f2au, 0x00820007u, 0x00060504u},   // image_sample_b
        {0xf0dc0f2au, 0x00820007u, 0x00060504u},   // image_sample_lz_o
        {0xf0880f2cu, 0x00820007u, 0x04070707u, 0x00000605u},   // image_sample_d
        // image_gather4_lz of red into v[8:11] and of green into v[12:15]; the first texel of each
        {0xf11c0128u, 0x00820804u, 0xf11c0228u, 0x00820c04u, 0xbf8c3f70u, 0x7e000308u, 0x7e02030cu},
    };
    for (const auto& form : forms) {
        SCOPED_TRACE(form[0]);
        for (uint32_t layer = 1; layer < kLayers; ++layer)
            expect_near(sampled(layer, form), GetParam().wanted[layer]);
    }
}

INSTANTIATE_TEST_SUITE_P(Formats, DrawArrayTextures, ::testing::ValuesIn(kCases),
                         [](const auto& info) { return std::string(info.param.name); });
