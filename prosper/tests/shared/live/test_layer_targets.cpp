// Which of the drawn layers have bytes of a range.
#include "shared/live/layer_targets.hpp"

#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

using prosper::frontend::LayerTargets;

namespace {
using Bases = std::vector<uint64_t>;
Bases in(LayerTargets& targets, uint64_t begin, uint64_t bytes, uint64_t forget = 0) {
    Bases seen;
    targets.visit(begin, bytes, [&](uint64_t base) {
        seen.push_back(base);
        return base != forget;
    });
    return seen;
}
}   // namespace

TEST(LayerTargets, OnlyThoseWithBytesOfTheRangeAreSeenByAddress) {
    LayerTargets targets;
    EXPECT_TRUE(targets.empty());
    targets.insert(0x3000, {0x3000, 0x1000});
    targets.insert(0x1000, {0x1000, 0x1000});
    targets.insert(0x2100, {0x2000, 0x1000});   // a level in a tail: its block begins before it
    EXPECT_EQ(in(targets, 0x1fff, 2), (Bases{0x1000, 0x2100}));
    EXPECT_EQ(in(targets, 0x2000, 0x1000), (Bases{0x2100}));
    EXPECT_EQ(in(targets, 0x4000, 0x1000), Bases{});
    EXPECT_EQ(in(targets, 0, UINT64_MAX), (Bases{0x1000, 0x2100, 0x3000}));
    EXPECT_EQ(in(targets, 0x2fff, UINT64_MAX), (Bases{0x2100, 0x3000})) << "the end does not wrap";
}

TEST(LayerTargets, ALaterLayoutReplacesTheEarlierOne) {
    LayerTargets targets;
    targets.insert(0x1000, {0x1000, 0x1000});
    targets.insert(0x1000, {0x1000, 0x3000});
    EXPECT_EQ(in(targets, 0x3000, 1), (Bases{0x1000}));
    targets.insert(0x1000, {0x1000, 0});
    EXPECT_TRUE(targets.empty()) << "of no known size";
}

TEST(LayerTargets, TheOnesThatAreGoneAreForgotten) {
    LayerTargets targets;
    for (const uint64_t base : {0x1000, 0x2000, 0x3000}) targets.insert(base, {base, 0x1000});
    EXPECT_EQ(in(targets, 0x1000, 0x3000, 0x2000), (Bases{0x1000, 0x2000, 0x3000}));
    EXPECT_EQ(in(targets, 0x1000, 0x3000), (Bases{0x1000, 0x3000}));
    targets.erase(0x1000);
    targets.erase(0x2000);
    EXPECT_EQ(in(targets, 0x1000, 0x3000), (Bases{0x3000}));
}
