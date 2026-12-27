// Which bytes of a renderer-owned volume later writes took over (volume_superseded_ranges.hpp).
#include "shared/rtt/volume_superseded_ranges.hpp"

#include <gtest/gtest.h>

#include <utility>
#include <vector>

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
    r.add_target(kBase + 0x1000, true);
    EXPECT_TRUE(r.holds_target(kBase + 0x1000));
    EXPECT_FALSE(r.holds_target(kBase + 0x1001));
    EXPECT_FALSE(covered(r, kBase + 0x1000, 1)) << "its size is not known";
    r.clear();
    EXPECT_FALSE(r.holds_target(kBase + 0x1000)) << "a new volume version is the newest again";
}

TEST(VolumeSupersededRanges, TheRemainderIsWhatNobodyTookOver) {
    using Parts = std::vector<std::pair<uint64_t, uint64_t>>;
    VolumeSupersededRanges r;
    EXPECT_EQ(r.remaining(kBase, kBytes), (Parts{{kBase, kBytes}}));
    r.add(kBase - 0x1000, 0x1800);   // over the start
    r.add(kBase + 0x2000, 0x1000);
    r.add(kBase + 2 * kBytes, 0x1000);   // elsewhere
    EXPECT_EQ(r.remaining(kBase, kBytes),
              (Parts{{kBase + 0x800, 0x1800}, {kBase + 0x3000, 0x1000}}));
    r.add(kBase, kBytes);
    EXPECT_EQ(r.remaining(kBase, kBytes), Parts{});
}

TEST(VolumeSupersededRanges, ATargetOfUnknownSizeIsRemembered) {
    VolumeSupersededRanges r;
    r.add_target(kBase, true);
    EXPECT_FALSE(r.has_unsized_target());
    r.add_target(kBase, false);
    EXPECT_TRUE(r.has_unsized_target());
    r.clear();
    EXPECT_FALSE(r.has_unsized_target());
}

TEST(VolumeSupersededRanges, APublicationLeavesABoundedTargetsWholeBoundAlone) {
    using Parts = std::vector<std::pair<uint64_t, uint64_t>>;
    VolumeSupersededRanges r;
    r.add_target(kBase + 0x1000, false, 0x1000);
    EXPECT_TRUE(r.has_unsized_target());
    EXPECT_FALSE(r.cover_shared(kBase, kBytes, kBase + 0x1000, 0x1000)) << "a reader needs proof";
    EXPECT_FALSE(r.for_publication().has_unsized_target());
    EXPECT_EQ(r.for_publication().remaining(kBase, kBytes),
              (Parts{{kBase, 0x1000}, {kBase + 0x2000, kBytes - 0x2000}}));
    r.add_target(kBase, false);
    EXPECT_TRUE(r.for_publication().has_unsized_target()) << "nothing bounds this one";
    r.clear();
    EXPECT_EQ(r.for_publication().remaining(kBase, kBytes), (Parts{{kBase, kBytes}}));
}
