// Image format 34 (10_11_11_UINT) through the real compute backend. Vulkan has no such format: a
// texture is widened to RGBA16_UINT and a storage image goes through the raw RGBA32_UINT form, so
// each direction has its own conversion. The format was unmapped, and every dispatch skipped.
#include "fixtures/compute_row_copy.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/live_compute.hpp"

#include <vulkan/vulkan.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::test::row_copy;
namespace live = prosper::frontend;

namespace {
constexpr DataFormat kPacked = DataFormat::Uint10_11_11;
constexpr size_t kTexels = size_t{kWidth} * kHeight;

constexpr uint32_t pack(uint32_t r, uint32_t g, uint32_t b) {
    return r | g << 11 | b << 22;
}
// Three fields that differ in every texel, with the top bit of each used.
constexpr std::array<uint32_t, 4> channels(uint32_t i) {
    return {(i * 13 + 1025) & 2047u, 2047u - (i & 2047u), (i * 7 + 513) & 1023u, 1u};
}
std::vector<uint8_t> bytes_of(const std::vector<uint32_t>& words) {
    std::vector<uint8_t> out(words.size() * 4);
    std::memcpy(out.data(), words.data(), out.size());
    return out;
}
std::vector<uint32_t> packed_image(uint32_t first = 0) {
    std::vector<uint32_t> words(kTexels);
    for (uint32_t i = 0; i < words.size(); ++i) {
        const auto c = channels(first + i);
        words[i] = pack(c[0], c[1], c[2]);
    }
    return words;
}
std::vector<uint8_t> stored(const std::vector<uint32_t>& words, uint32_t tile) {
    auto linear = bytes_of(words);
    if (!tile) return linear;
    std::vector<uint8_t> out(tiled_surface_bytes(kWidth, kHeight, tile, 0, 4));
    tile_surface(out.data(), linear.data(), kWidth, kHeight, tile, 0, 4);
    return out;
}
ShaderResource tiled(ShaderResource r, uint32_t tile) {
    r.tile_mode = tile;
    return r;
}

// What a shader reads from row 0 of `source`, four 32-bit channels per texel.
std::vector<std::array<uint32_t, 4>> read_row(const ShaderResource& source) {
    std::vector<uint8_t> output(kTexels * 16, 0xee);
    if (!copy_row_zero(source, image(5, DataFormat::Uint32, 4, output))) return {};
    std::vector<std::array<uint32_t, 4>> row(kWidth);
    std::memcpy(row.data(), output.data(), row.size() * 16);
    return row;
}
void expect_row(const std::vector<std::array<uint32_t, 4>>& row, uint32_t first) {
    ASSERT_EQ(row.size(), kWidth) << "the dispatch did not run";
    for (uint32_t x = 0; x < kWidth; ++x) ASSERT_EQ(row[x], channels(first + x)) << "x=" << x;
}

// While it lives, the renderer owns the image at `guest` and holds `pixels` there.
struct HeldTarget {
    HeldTarget(const std::vector<uint8_t>& guest, LiveTargetPixelFormat format,
               const std::vector<uint8_t>& pixels, VkFormat guest_format = VK_FORMAT_UNDEFINED) {
        const auto address = reinterpret_cast<uint64_t>(guest.data());
        set_live_target_query([address](uint64_t addr) { return addr == address; });
        set_live_target_reader(
            [=, held = std::make_shared<const std::vector<uint8_t>>(pixels)](
                uint64_t addr, LiveTargetSnapshot& snapshot, const LiveTargetWanted&) {
                if (addr != address) return false;
                snapshot.width = kWidth;
                snapshot.height = kHeight;
                snapshot.format = format;
                snapshot.guest_format = static_cast<uint32_t>(guest_format);
                snapshot.pixels = held;
                return true;
            });
    }
    HeldTarget(const HeldTarget&) = delete;
    HeldTarget& operator=(const HeldTarget&) = delete;
    ~HeldTarget() {
        set_live_target_reader({});
        set_live_target_query({});
    }
};

class Uint10_11_11Image : public testing::Test {
protected:
    void SetUp() override {
        live::execute_live_compute_items({});
        const auto device = live::live_compute_storage_image_device();
        ASSERT_TRUE(device.initialized) << "production Vulkan initialization failed";
        if (!device.features.storage_image_capable())
            GTEST_SKIP() << "device cannot execute the production storage-image contract";
    }
};
}   // namespace

TEST_F(Uint10_11_11Image, ATextureReadsTheThreeFieldsAndAlphaOne) {
    for (const uint32_t tile : {0u, 27u}) {
        SCOPED_TRACE(tile);
        std::vector<uint8_t> guest = stored(packed_image(), tile);
        expect_row(read_row(tiled(image(4, kPacked, 3, guest), tile)), 0);
    }
}

TEST_F(Uint10_11_11Image, AStoreReplacesOnlyTheTexelsItWrites) {
    for (const uint32_t tile : {0u, 27u}) {
        SCOPED_TRACE(tile);
        std::vector<uint8_t> source = stored(packed_image(), tile);
        std::vector<uint32_t> held = packed_image(5000);
        std::vector<uint8_t> target = stored(held, tile);
        ASSERT_TRUE(copy_row_zero(tiled(image(4, kPacked, 3, source), tile),
                                  tiled(image(5, kPacked, 3, target), tile)));
        const auto words = packed_image();
        std::copy_n(words.begin(), kWidth, held.begin());
        EXPECT_EQ(target, stored(held, tile));
    }
}

TEST_F(Uint10_11_11Image, AStorageImageLoadReturnsTheSameFields) {
    std::vector<uint8_t> unused = bytes_of(packed_image()), target = unused;
    // image_load rgba from s[8:15] at (x, 0); v3 (alpha, 1) is the row of the store.
    const uint32_t code[] = {0x7e080300u, 0x7e0a0280u, 0xf0000f08u, 0x00020004u, 0xbf8c3f70u,
                             0x7e0a0303u, 0xf0200f08u, 0x00020004u, 0xbf810000u};
    const ComputeItem item =
        row_item(code, image(4, kPacked, 3, unused), image(5, kPacked, 3, target));
    ASSERT_FALSE(item.spirv.empty());
    ASSERT_TRUE(live::execute_live_compute_items({item}));
    auto expected = packed_image();
    std::copy_n(expected.begin(), kWidth, expected.begin() + kWidth);
    EXPECT_EQ(target, bytes_of(expected));
}

// Bits above a field do not reach its neighbour.
TEST_F(Uint10_11_11Image, AStoreKeepsTheLowBitsOfEachField) {
    std::vector<uint8_t> unused = bytes_of(packed_image()), target(unused.size(), 0);
    // v[0:3] = 0x12345678, 0xfffff800, 0xfffffdff, 6.
    const uint32_t code[] = {0x7e080300u, 0x7e0a0280u, 0x7e0002ffu, 0x12345678u,
                             0x7e0202ffu, 0xfffff800u, 0x7e0402ffu, 0xfffffdffu,
                             0x7e060286u, 0xf0200f08u, 0x00020004u, 0xbf810000u};
    const ComputeItem item =
        row_item(code, image(4, kPacked, 3, unused), image(5, kPacked, 3, target));
    ASSERT_FALSE(item.spirv.empty());
    ASSERT_TRUE(live::execute_live_compute_items({item}));
    std::vector<uint32_t> expected(kTexels, 0);
    std::fill_n(expected.begin(), kWidth, pack(0x678, 0, 0x1ff));
    EXPECT_EQ(target, bytes_of(expected));
}

// The reason a program reads this format: the bits of an R11G11B10_FLOAT target. The renderer keeps
// such a target, and an unsigned one of the same size, in the guest's own words.
TEST_F(Uint10_11_11Image, ATextureReadsTheWordsOfARenderTarget) {
    std::vector<uint8_t> guest = bytes_of(packed_image(5000));
    for (const auto format : {LiveTargetPixelFormat::R11G11B10Float, LiveTargetPixelFormat::R32Uint,
                              LiveTargetPixelFormat::Rg16Float}) {
        SCOPED_TRACE(static_cast<uint32_t>(format));
        const HeldTarget held(guest, format, bytes_of(packed_image()));
        expect_row(read_row(image(4, kPacked, 3, guest)), 0);
    }
}

// The renderer folded this target into RGBA8: the words are rebuilt, never copied.
TEST_F(Uint10_11_11Image, ATextureOfAFoldedTargetReadsTheGuestsWord) {
    std::vector<uint8_t> guest(kTexels * 4), rgba8(kTexels * 4, 0);
    for (size_t t = 0; t < kTexels; ++t) rgba8[t * 4] = 255;   // red 65535, green 0
    const HeldTarget held(guest, LiveTargetPixelFormat::Rgba8Unorm, rgba8, VK_FORMAT_R16G16_UNORM);
    const auto row = read_row(image(4, kPacked, 3, guest));
    ASSERT_EQ(row.size(), kWidth);
    for (const auto& texel : row)
        ASSERT_EQ(texel, (std::array<uint32_t, 4>{0x7ff, 0xffffu >> 11, 0, 1}));
}

// A store over a target the renderer holds keeps the texels it does not write.
TEST_F(Uint10_11_11Image, AStoreOverARenderTargetKeepsItsOtherTexels) {
    std::vector<uint8_t> source = bytes_of(packed_image()), guest(kTexels * 4, 0);
    auto expected = packed_image(5000);
    const HeldTarget held(guest, LiveTargetPixelFormat::R32Uint, bytes_of(expected));
    ASSERT_TRUE(copy_row_zero(image(4, kPacked, 3, source), image(5, kPacked, 3, guest)));
    const auto words = packed_image();
    std::copy_n(words.begin(), kWidth, expected.begin());
    EXPECT_EQ(guest, bytes_of(expected));
}
