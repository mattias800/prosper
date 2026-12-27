#include "shared/live/depth_cube_quantize.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

namespace {
using prosper::frontend::depth_bits_to_unorm16;

uint32_t converted(float depth) {
    return depth_bits_to_unorm16(std::bit_cast<uint32_t>(depth));
}

TEST(DepthCubeTexels, KnownDepths) {
    constexpr float kInfinity = std::numeric_limits<float>::infinity();
    EXPECT_EQ(converted(-kInfinity), 0u);
    EXPECT_EQ(converted(-0.25f), 0u);
    EXPECT_EQ(converted(-0.0f), 0u);
    EXPECT_EQ(converted(0.0f), 0u);
    EXPECT_EQ(converted(std::numeric_limits<float>::denorm_min()), 0u);
    EXPECT_EQ(converted(0.25f), 16384u);
    EXPECT_EQ(converted(0.5f), 32768u);
    EXPECT_EQ(converted(0.75f), 49151u);
    EXPECT_EQ(converted(std::nextafter(1.0f, 0.0f)), 65535u);
    EXPECT_EQ(converted(1.0f), 65535u);
    EXPECT_EQ(converted(1.25f), 65535u);
    EXPECT_EQ(converted(kInfinity), 65535u);
    EXPECT_EQ(converted(std::numeric_limits<float>::quiet_NaN()), 0u);
    EXPECT_EQ(converted(-std::numeric_limits<float>::quiet_NaN()), 0u);
}

TEST(DepthCubeTexels, EveryStoredValueComesBack) {
    for (uint32_t value = 0; value <= 65535u; ++value)
        ASSERT_EQ(converted(static_cast<float>(value) / 65535.0f), value);
}

TEST(DepthCubeTexels, RoundsToTheNearestValue) {
    uint32_t state = 0x7a92b16cu;
    for (int i = 0; i < 200000; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const float depth = std::bit_cast<float>(state);
        if (std::isnan(depth)) continue;
        const double exact = std::clamp(static_cast<double>(depth), 0.0, 1.0) * 65535.0;
        ASSERT_LE(std::abs(converted(depth) - exact), 0.50001) << depth;
    }
}

TEST(DepthCubeTexels, OnlyTheFirstChannelIsWritten) {
    const std::array<float, 2> depths{1.0f, 0.5f};
    std::array<uint8_t, 12> texels{};
    texels.fill(0x5a);
    prosper::frontend::depth_to_cube_texels(
        texels.data(), reinterpret_cast<const uint8_t*>(depths.data()), depths.size());
    EXPECT_EQ(texels, (std::array<uint8_t, 12>{0xff, 0xff, 0, 0, 0x00, 0x80, 0, 0, 0x5a, 0x5a, 0x5a,
                                               0x5a}));
    const std::array<uint8_t, 4> guest{0x34, 0x12, 0xff, 0xff};
    prosper::frontend::unorm16_to_cube_texels(texels.data(), guest.data(), 2);
    EXPECT_EQ(texels, (std::array<uint8_t, 12>{0x34, 0x12, 0, 0, 0xff, 0xff, 0, 0, 0x5a, 0x5a, 0x5a,
                                               0x5a}));
}
}  // namespace
