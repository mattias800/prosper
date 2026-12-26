// Block-compressed textures sampled by compute shaders through the real backend. The blocks are
// uploaded as they are and the device decodes them (shared/compute/native_bc_compute.hpp); the CPU
// decoder is the oracle, except for BC6H, whose range above 1.0 the decoder clamps.
#include "fixtures/compute_row_copy.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/texture/bc_decode.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/compute/native_bc_compute.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::test::row_copy;
namespace live = prosper::frontend;

namespace {
constexpr uint32_t kBcHeight = 10;   // not a multiple of four: the last block row is partial
constexpr uint32_t kLayers = 3, kLayer = 2, kRow = 9;

enum class Dim : uint32_t { Flat = 1, Volume = 2, Array = 5 };   // as in the T# and in MIMG

// v4 = x, v5 = kRow, v6 = kLayer; image_load rgba from s[0:7] of dimension `dim`; v5 = 0;
// image_store rgba 2D to s[8:15].
std::vector<uint32_t> load_row(Dim dim) {
    return {0x7e080300u, 0x7e0a0289u, 0x7e0c0282u, 0xf0000f00u | static_cast<uint32_t>(dim) << 3,
            0x00000004u, 0xbf8c3f70u, 0x7e0a0280u, 0xf0200f08u,
            0x00020004u, 0xbf810000u};
}

// Any BC1-BC5 block is valid. BC7 needs a mode bit among the first seven; BC6H's two-bit modes
// avoid its reserved values.
std::vector<uint8_t> blocks_of(DataFormat format, size_t count) {
    const uint32_t bytes = bc_block_bytes(format);
    std::vector<uint8_t> out(count * bytes);
    uint32_t state = 0x1234567u;
    for (uint8_t& byte : out) {
        state = state * 1664525u + 1013904223u;
        byte = static_cast<uint8_t>(state >> 24);
    }
    for (size_t i = 0; i < count; ++i) {
        if (format == DataFormat::Bc7) out[i * bytes] |= 0x40;
        if (format == DataFormat::Bc6 || format == DataFormat::Bc6Signed)
            out[i * bytes] &= static_cast<uint8_t>(~0x02u);
    }
    return out;
}

class ComputeNativeBc : public testing::TestWithParam<std::tuple<DataFormat, uint32_t, Dim>> {};
}   // namespace

TEST_P(ComputeNativeBc, AShaderReadsWhatTheBlocksEncode) {
    const auto [format, tile, dim] = GetParam();
    if (dim == Dim::Volume && !tile) GTEST_SKIP() << "a volume of blocks is always tiled";
    live::execute_live_compute_items({});
    const auto device = live::live_compute_storage_image_device();
    ASSERT_TRUE(device.initialized) << "production Vulkan initialization failed";
    if (!device.features.storage_image_capable())
        GTEST_SKIP() << "device cannot execute the production storage-image contract";

    const uint32_t bw = kWidth / 4, bh = (kBcHeight + 3) / 4, bytes = bc_block_bytes(format);
    const size_t linear_slice = size_t{bw} * bh * bytes;
    const size_t slice = tile ? tiled_elements_bytes(bw, bh, bytes, tile) : linear_slice;
    const uint32_t layers = dim == Dim::Flat ? 1 : kLayers;
    const size_t guest_bytes =
        dim == Dim::Volume ? tiled_volume_bytes(bw, bh, kLayers, tile, bytes) : slice * layers;
    std::vector<uint8_t> guest = blocks_of(format, guest_bytes / bytes);

    std::vector<uint8_t> linear(linear_slice);
    const uint8_t* read = guest.data() + (dim == Dim::Array ? kLayer * slice : 0);
    if (dim == Dim::Volume) {
        std::vector<uint8_t> all(linear_slice * kLayers);
        ASSERT_TRUE(
            detile_volume(all.data(), guest.data(), guest.size(), bw, bh, kLayers, tile, bytes));
        std::copy_n(all.data() + kLayer * linear_slice, linear_slice, linear.begin());
    } else if (tile)
        detile_elements(linear.data(), read, slice, bw, bh, bytes, tile);
    else
        std::copy_n(read, linear_slice, linear.begin());
    std::vector<uint8_t> decoded(size_t{kWidth} * kBcHeight * 4);
    ASSERT_TRUE(
        bc_decode_surface(decoded.data(), linear.data(), linear.size(), kWidth, kBcHeight, format));

    ShaderResource source = image(4, format, 4, guest);
    source.height = kBcHeight;
    source.tile_mode = tile;
    source.img_dim = static_cast<uint32_t>(dim);
    source.depth = layers;
    std::vector<uint8_t> output(size_t{kWidth} * kHeight * 16, 0);
    const ComputeItem item =
        row_item(load_row(dim), source, image(5, DataFormat::Float32, 4, output));
    ASSERT_FALSE(item.spirv.empty());
    ASSERT_TRUE(live::execute_live_compute_items({item}));

    // Endpoint interpolation of BC1-BC5 is implementation-defined within the format's precision.
    const float tolerance = format == DataFormat::Bc7 ? 1.01f / 255 : 4.0f / 255;
    uint32_t above_one = 0, negative = 0;
    for (uint32_t x = 0; x < kWidth; ++x) {
        std::array<float, 4> texel{};
        std::memcpy(texel.data(), output.data() + size_t{x} * 16, 16);
        const uint8_t* want = decoded.data() + (size_t{kRow} * kWidth + x) * 4;
        for (uint32_t c = 0; c < 4; ++c) {
            above_one += texel[c] > 1.0f;
            negative += texel[c] < 0.0f;
            ASSERT_NEAR(std::clamp(texel[c], 0.0f, 1.0f), float(want[c]) / 255, tolerance)
                << "x=" << x << " channel " << c;
        }
    }
    // Only the device's own decode keeps values above 1.0 and below 0.
    const bool is_signed = format == DataFormat::Bc4Snorm || format == DataFormat::Bc5Snorm ||
                           format == DataFormat::Bc6Signed;
    EXPECT_EQ(negative > 0, is_signed);
    if (format == DataFormat::Bc6 || format == DataFormat::Bc6Signed) {
        EXPECT_GT(above_one, 0u);
    } else {
        EXPECT_EQ(above_one, 0u);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Formats, ComputeNativeBc,
    testing::Combine(testing::Values(DataFormat::Bc1, DataFormat::Bc2, DataFormat::Bc3,
                                     DataFormat::Bc4, DataFormat::Bc5, DataFormat::Bc6,
                                     DataFormat::Bc7, DataFormat::Bc4Snorm, DataFormat::Bc5Snorm,
                                     DataFormat::Bc6Signed),
                     testing::Values(0u, 27u), testing::Values(Dim::Flat, Dim::Array, Dim::Volume)),
    [](const auto& info) {
        return "Format" + std::to_string(static_cast<uint32_t>(std::get<0>(info.param))) +
               (std::get<1>(info.param) ? "Tiled" : "Linear") +
               (std::get<2>(info.param) == Dim::Flat    ? ""
                : std::get<2>(info.param) == Dim::Array ? "Array"
                                                        : "Volume");
    });

// Colours of an sRGB texture reach the shader in linear light, alpha as it is stored (#263).
TEST(ComputeSrgbTexture, ColoursAreLinearAndAlphaIsNot) {
    live::execute_live_compute_items({});
    if (!live::live_compute_storage_image_device().features.storage_image_capable())
        GTEST_SKIP() << "device cannot execute the production storage-image contract";
    const auto to_linear = [](float c) {
        return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    for (const DataFormat format : {DataFormat::Unorm8, DataFormat::Bc7}) {
        SCOPED_TRACE(static_cast<uint32_t>(format));
        const bool blocks = format == DataFormat::Bc7;
        std::vector<uint8_t> guest;
        std::vector<uint8_t> stored(size_t{kWidth} * kBcHeight * 4);
        if (blocks) {
            guest = blocks_of(format, size_t{kWidth / 4} * ((kBcHeight + 3) / 4));
            ASSERT_TRUE(bc_decode_surface(stored.data(), guest.data(), guest.size(), kWidth,
                                          kBcHeight, format));
        } else {
            for (size_t i = 0; i < stored.size(); ++i) stored[i] = static_cast<uint8_t>(i * 37);
            guest = stored;
        }
        ShaderResource source = image(4, format, 4, guest);
        source.height = kBcHeight;
        source.srgb = true;
        std::vector<uint8_t> output(size_t{kWidth} * kHeight * 16, 0);
        const ComputeItem item =
            row_item(load_row(Dim::Flat), source, image(5, DataFormat::Float32, 4, output));
        ASSERT_FALSE(item.spirv.empty());
        ASSERT_TRUE(live::execute_live_compute_items({item}));
        for (uint32_t x = 0; x < kWidth; ++x) {
            std::array<float, 4> texel{};
            std::memcpy(texel.data(), output.data() + size_t{x} * 16, 16);
            const uint8_t* bytes = stored.data() + (size_t{kRow} * kWidth + x) * 4;
            for (uint32_t c = 0; c < 4; ++c) {
                const float want = static_cast<float>(bytes[c]) / 255.0f;
                ASSERT_NEAR(texel[c], c == 3 ? want : to_linear(want), blocks ? 0.01f : 0.002f)
                    << "x=" << x << " channel " << c;
            }
        }
    }
}

TEST(ComputeBcFormats, KeepsTheDecoderWhereBlocksCannotGo) {
    ShaderResource r{};
    r.cls = ResourceClass::Texture;
    r.format = DataFormat::Bc7;
    const live::ComputeBcFormats none;   // a device without BC
    EXPECT_EQ(none.sampled_format(r, false, false), VK_FORMAT_UNDEFINED);
    EXPECT_EQ(live::bc_vk_format(DataFormat::Bc6), VK_FORMAT_BC6H_UFLOAT_BLOCK);
    EXPECT_EQ(live::bc_vk_format(DataFormat::Unorm8), VK_FORMAT_UNDEFINED);
}
