// Which bytes of a renderer-owned volume later writes took over (volume_superseded_ranges.hpp).
#include "shared/rtt/volume_superseded_ranges.hpp"

#include <gtest/gtest.h>

using prosper::frontend::VolumeSupersededRanges;

namespace {
constexpr uint64_t kBase = 0x10000, kBytes = 0x4000;
bool covered(const VolumeSupersededRanges& r, uint64_t query, uint64_t bytes) {
    return r.cover_shared(kBase, kBytes, query, bytes);
}
}   // namespace

TEST(VolumeSupersededRanges, NothingIsSupersededAtFirst) {
    const VolumeSupersededRanges r;
    EXPECT_FALSE(covered(r, kBase, 1));
    EXPECT_FALSE(covered(r, kBase + kBytes - 1, 1));
    EXPECT_TRUE(covered(r, kBase + kBytes, 0x1000)) << "it shares no byte with the volume";
    EXPECT_TRUE(covered(r, kBase - 0x1000, 0x1000));
}

TEST(VolumeSupersededRanges, OnlyTheWrittenBytesAre) {
    VolumeSupersededRanges r;
    r.add(kBase + 0x1000, 0x1000);
    EXPECT_TRUE(covered(r, kBase + 0x1000, 0x1000));
    EXPECT_TRUE(covered(r, kBase + 0x1800, 0x10));
    EXPECT_FALSE(covered(r, kBase + 0xfff, 0x1000)) << "one byte before";
    EXPECT_FALSE(covered(r, kBase + 0x1000, 0x1001)) << "one byte behind";
}

TEST(VolumeSupersededRanges, AQueryPastTheVolumeNeedsOnlyTheSharedPart) {
    VolumeSupersededRanges r;
    r.add(kBase + 0x3000, 0x5000);
    EXPECT_TRUE(covered(r, kBase + 0x3000, 0x8000));
    EXPECT_FALSE(covered(r, kBase + 0x2fff, 0x8000));
}

TEST(VolumeSupersededRanges, TouchingWritesJoinAndGapsStay) {
    VolumeSupersededRanges r;
    r.add(kBase + 0x2000, 0x1000);
    r.add(kBase, 0x1000);
    EXPECT_EQ(r.size(), 2u);
    EXPECT_FALSE(covered(r, kBase, 0x3000)) << "the gap is still the volume's";
    r.add(kBase + 0x1000, 0x1000);
    EXPECT_EQ(r.size(), 1u);
    EXPECT_TRUE(covered(r, kBase, 0x3000));
    r.add(kBase - 0x100, 0x8000);
    EXPECT_EQ(r.size(), 1u);
    EXPECT_TRUE(covered(r, kBase, kBytes));
}

TEST(VolumeSupersededRanges, EmptyAndOverflowingWrites) {
    VolumeSupersededRanges r;
    r.add(0, 0x1000);
    r.add(kBase, 0);
    EXPECT_EQ(r.size(), 0u);
    r.add(kBase, UINT64_MAX);
    EXPECT_TRUE(covered(r, kBase, kBytes));
}

TEST(VolumeSupersededRanges, ATargetSpeaksOnlyForItsOwnAddress) {
    VolumeSupersededRanges r;
    r.add_target(kBase + 0x1000);
    EXPECT_TRUE(r.holds_target(kBase + 0x1000));
    EXPECT_FALSE(r.holds_target(kBase + 0x1001));
    EXPECT_FALSE(covered(r, kBase + 0x1000, 1)) << "its size is not known";
    r.clear();
    EXPECT_FALSE(r.holds_target(kBase + 0x1000)) << "a new volume version is the newest again";
}
