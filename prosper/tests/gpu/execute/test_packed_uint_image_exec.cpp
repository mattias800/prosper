// Image format 54 (2_10_10_10_UINT) through the real compute backend. The Pathless copies such an
// image into a 2D array; the format was unmapped, so every dispatch was skipped. An image bound with
// the wrong component type compiles and returns garbage, so every texel here has four different
// channels and every guest word is compared.
#include "fixtures/compute_row_copy.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_compute_storage_codec.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::test::row_copy;
namespace live = prosper::frontend;

namespace {
constexpr uint32_t kLayers = 4;
constexpr DataFormat kPacked = DataFormat::Uint2_10_10_10;

constexpr uint32_t pack(uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
    return r | (g << 10) | (b << 20) | (a << 30);
}
// Four fields that differ from each other in every texel; alpha takes all four values.
constexpr std::array<uint32_t, 4> channels(uint32_t i) {
    return {(i * 3 + 1) & 1023u, 1023u - (i & 1023u), (i * 7 + 512) & 1023u, i & 3u};
}
std::vector<uint8_t> bytes_of(const std::vector<uint32_t>& words) {
    std::vector<uint8_t> out(words.size() * 4);
    std::memcpy(out.data(), words.data(), out.size());
    return out;
}
std::vector<uint32_t> packed_image() {
    std::vector<uint32_t> words(size_t{kWidth} * kHeight);
    for (uint32_t i = 0; i < words.size(); ++i) {
        const auto c = channels(i);
        words[i] = pack(c[0], c[1], c[2], c[3]);
    }
    return words;
}

// v4 = x, v5 = 0, v6 = 2 (the layer); image_load rgba 2D from s[0:7]; image_store rgba 2D_ARRAY.
constexpr uint32_t kCopyToLayerTwo[] = {0x7e080300u, 0x7e0a0280u, 0x7e0c0282u,
                                        0xf0000f08u, 0x00000004u, 0xbf8c3f70u,
                                        0xf0200f28u, 0x00020004u, 0xbf810000u};

ShaderResource array_image(std::vector<uint8_t>& guest, uint32_t tile = 0) {
    ShaderResource r = image(5, kPacked, 4, guest);
    r.img_dim = 5;
    r.depth = kLayers;
    r.tile_mode = tile;
    return r;
}

// The module's own statement of what it binds: format-54 storage is declared Rgb10a2ui on the
// native path and formatless on the other, and both images are unsigned.
void expect_unsigned(const ComputeItem& item, uint32_t storage_format) {
    const auto report = validate_spirv_descriptor_interface(item.spirv, item.resources.get(), 0,
                                                            SpirvShaderStage::Compute, false);
    ASSERT_TRUE(report.ok());
    uint32_t images = 0;
    for (const auto& descriptor : report.descriptors) {
        if (descriptor.kind != SpirvDescriptorKind::StorageImage &&
            descriptor.kind != SpirvDescriptorKind::CombinedImageSampler)
            continue;
        ++images;
        EXPECT_EQ(descriptor.image_numeric_class, SpirvImageNumericClass::Uint);
        if (descriptor.kind == SpirvDescriptorKind::StorageImage) {
            EXPECT_EQ(descriptor.storage_image_format, storage_format);
        }
    }
    EXPECT_GE(images, 1u);
}

class PackedUintImage : public testing::TestWithParam<bool> {
protected:
    void SetUp() override {
        live::execute_live_compute_items({});
        const auto device = live::live_compute_storage_image_device();
        ASSERT_TRUE(device.initialized) << "production Vulkan initialization failed";
        if (!device.features.storage_image_capable())
            GTEST_SKIP() << "device cannot execute the production storage-image contract";
    }
    static bool native() { return GetParam(); }
    static uint32_t declared() { return native() ? kSpirvImageFormatRgb10a2ui : 0u; }
};

void copies_into_one_layer(bool native, uint32_t declared, uint32_t tile) {
    const auto words = packed_image();
    std::vector<uint8_t> source = bytes_of(words);
    const size_t slice = tile ? tiled_surface_bytes(kWidth, kHeight, tile, 0, 4) : source.size();
    ASSERT_GT(slice, 0u);
    std::vector<uint8_t> target(slice * kLayers, 0), oracle(target);
    std::vector<uint32_t> held(words.size());
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
        for (uint32_t i = 0; i < held.size(); ++i)
            held[i] = pack(i & 1023u, layer * 100u, 1023u - (i & 1023u), 3u - layer);
        const auto place = [&](std::vector<uint8_t>& into) {
            const auto linear = bytes_of(held);
            if (tile)
                tile_surface(into.data() + layer * slice, linear.data(), kWidth, kHeight, tile, 0,
                             4);
            else
                std::copy(linear.begin(), linear.end(), into.begin() + layer * slice);
        };
        place(target);
        if (layer == 2) std::copy_n(words.begin(), kWidth, held.begin());
        place(oracle);
    }
    const ComputeItem item =
        row_item(kCopyToLayerTwo, image(4, kPacked, 4, source), array_image(target, tile), native);
    ASSERT_FALSE(item.spirv.empty());
    expect_unsigned(item, declared);
    ASSERT_TRUE(live::execute_live_compute_items({item}));
    EXPECT_EQ(target, oracle) << "row 0 of layer 2 is the source row; every other texel is kept";
}
}   // namespace

TEST_P(PackedUintImage, CopiesEveryFieldIntoOneLayerOfAnArray) {
    copies_into_one_layer(native(), declared(), 0);
}

TEST_P(PackedUintImage, CopiesIntoATiledArray) {
    copies_into_one_layer(native(), declared(), 27);
}

// The channels reach the shader as the integers in the fields: read them back at 32 bits each.
TEST_P(PackedUintImage, AShaderReadsTheRawFieldValues) {
    std::vector<uint8_t> source = bytes_of(packed_image());
    std::vector<uint8_t> output(size_t{kWidth} * kHeight * 16, 0);
    const ComputeItem item = row_item(kCopyRowZero, image(4, kPacked, 4, source),
                                      image(5, DataFormat::Uint32, 4, output), native());
    ASSERT_FALSE(item.spirv.empty());
    expect_unsigned(item, 0u);   // a 4 x 32-bit store has no native unsigned form
    ASSERT_TRUE(live::execute_live_compute_items({item}));
    for (uint32_t x = 0; x < kWidth; ++x) {
        std::array<uint32_t, 4> read{};
        std::memcpy(read.data(), output.data() + size_t{x} * 16, 16);
        ASSERT_EQ(read, channels(x)) << "x=" << x;
    }
}

// The storage image itself is read: row 0 is loaded through s[8:15] and stored to row 1.
TEST_P(PackedUintImage, AStorageImageLoadReturnsTheSameFields) {
    const auto words = packed_image();
    std::vector<uint8_t> unused = bytes_of(words), target = unused;
    // image_load rgba from s[8:15] at (x, 0); v5 = 1; image_store v[0:3] at (x, 1).
    const uint32_t code[] = {0x7e080300u, 0x7e0a0280u, 0xf0000f08u, 0x00020004u, 0xbf8c3f70u,
                             0x7e0a0281u, 0xf0200f08u, 0x00020004u, 0xbf810000u};
    const ComputeItem item =
        row_item(code, image(4, kPacked, 4, unused), image(5, kPacked, 4, target), native());
    ASSERT_FALSE(item.spirv.empty());
    expect_unsigned(item, declared());
    ASSERT_TRUE(live::execute_live_compute_items({item}));
    std::vector<uint32_t> expected = words;
    std::copy_n(words.begin(), kWidth, expected.begin() + kWidth);
    EXPECT_EQ(target, bytes_of(expected));
}

// Values wider than their field keep the low bits, like every other unsigned store here. Vulkan's
// own conversion may saturate instead, so the module masks each channel first.
TEST_P(PackedUintImage, AStoreKeepsTheLowBitsOfEachField) {
    std::vector<uint8_t> unused = bytes_of(packed_image()), target(unused.size(), 0);
    // v[0:3] = 0x12345678, 0xffffffff, 0x400, 6.
    const uint32_t code[] = {0x7e080300u, 0x7e0a0280u, 0x7e0002ffu, 0x12345678u,
                             0x7e0202ffu, 0xffffffffu, 0x7e0402ffu, 0x00000400u,
                             0x7e060286u, 0xf0200f08u, 0x00020004u, 0xbf810000u};
    const ComputeItem item =
        row_item(code, image(4, kPacked, 4, unused), image(5, kPacked, 4, target), native());
    ASSERT_FALSE(item.spirv.empty());
    ASSERT_TRUE(live::execute_live_compute_items({item}));
    std::vector<uint32_t> expected(size_t{kWidth} * kHeight, 0);
    std::fill_n(expected.begin(), kWidth, pack(0x278, 0x3ff, 0, 2));
    EXPECT_EQ(target, bytes_of(expected));
}

INSTANTIATE_TEST_SUITE_P(Paths, PackedUintImage, testing::Values(true, false),
                         [](const testing::TestParamInfo<bool>& info) {
                             return std::string(info.param ? "Native" : "RawFallback");
                         });

TEST(PackedUintCodec, RangeAndTexelAgreeWithTheBitLayout) {
    ASSERT_TRUE(live::storage_unpack_supported(kPacked) && live::storage_pack_supported(kPacked));
    const auto words = packed_image();
    const auto guest = bytes_of(words);
    std::vector<uint32_t> range(words.size() * 4);
    live::storage_unpack_range(guest.data(), 4, kPacked, 4, words.size(), range.data());
    for (uint32_t i = 0; i < words.size(); ++i) {
        std::array<uint32_t, 4> texel{}, from_range{};
        live::storage_unpack_texel(guest.data() + size_t{i} * 4, kPacked, 4, texel.data());
        std::copy_n(range.begin() + size_t{i} * 4, 4, from_range.begin());
        ASSERT_EQ(texel, channels(i));
        ASSERT_EQ(from_range, channels(i));
        // High bits of each channel must not reach a neighbouring field.
        range[size_t{i} * 4 + i % 4] |= i % 4 == 3 ? 0xfffffffcu : 0xfffffc00u;
        uint32_t packed = 0;
        live::storage_pack_texel(range.data() + size_t{i} * 4, kPacked, 4,
                                 reinterpret_cast<uint8_t*>(&packed));
        ASSERT_EQ(packed, words[i]);
    }
    std::vector<uint8_t> packed(guest.size());
    live::storage_pack_range(range.data(), kPacked, 4, words.size(), packed.data(), 4);
    EXPECT_EQ(packed, guest);
}

// A pixel shader's texture is uploaded as RGBA8 UNORM, so a module that declares integers would
// read garbage. Until the renderer can upload the format, the shader is refused by name.
TEST(PackedUintGraphics, APixelShaderTextureIsRefusedByName) {
    // v[4:5] = 0; image_load rgba from s[0:7]; exp mrt0 v[0:3] done vm.
    const uint32_t code[] = {0x7e080280u, 0x7e0a0280u, 0xf0000f08u, 0x00000004u,
                             0xf800180fu, 0x03020100u, 0xbf810000u};
    std::vector<uint8_t> guest(size_t{kWidth} * kHeight * 4);
    constexpr uint64_t program = 0x5400000100ull;
    for (const DataFormat format : {DataFormat::Unorm2_10_10_10, kPacked}) {
        ShaderResourceTable table;
        table.resources = {image(4, format, 4, guest)};
        const auto module =
            recompile_fragment(code, std::size(code), &table, nullptr, UINT32_MAX, nullptr, false,
                               {RecompileDiagnosticStage::Fragment, program});
        EXPECT_EQ(module.empty(), format == kPacked);
    }
    EXPECT_NE(last_terminal_reject_reason(program).find("graphics-packed-uint-texture"),
              std::string::npos)
        << last_terminal_reject_reason(program);
}
