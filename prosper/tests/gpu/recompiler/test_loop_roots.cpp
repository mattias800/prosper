// test_loop_roots -- the marks' set of loop assumptions: a set like std::set, whose copies share their
// keys until one of them changes.
#include "gpu/recompiler/loop_roots.hpp"
#include <gtest/gtest.h>
#include <set>
#include <vector>

namespace prosper::gpu {
namespace {
std::vector<uint64_t> keys(const LoopRoots& roots) {
    return {roots.begin(), roots.end()};
}

TEST(LoopRoots, AChangeStaysOutOfTheCopies) {
    LoopRoots first{5, 1};
    LoopRoots second = first;
    EXPECT_EQ(first.begin(), second.begin()) << "one array";
    EXPECT_TRUE(second.insert(3).second);
    EXPECT_FALSE(second.insert(3).second);
    EXPECT_EQ(keys(first), (std::vector<uint64_t>{1, 5}));
    EXPECT_EQ(keys(second), (std::vector<uint64_t>{1, 3, 5}));
    LoopRoots third = second;
    EXPECT_EQ(third.erase(1), 1u);
    EXPECT_EQ(third.erase(1), 0u);
    EXPECT_EQ(keys(second), (std::vector<uint64_t>{1, 3, 5}));
    EXPECT_EQ(keys(third), (std::vector<uint64_t>{3, 5}));
    third.clear();
    EXPECT_TRUE(third.empty());
    EXPECT_EQ(second.size(), 3u);
}

TEST(LoopRoots, TheUnionTakesTheLargerSetsKeys) {
    const LoopRoots small{2}, large{1, 2, 3}, other{2, 9};
    LoopRoots roots;
    roots.insert(small);
    EXPECT_EQ(roots.begin(), small.begin());
    roots.insert(large);
    EXPECT_EQ(roots.begin(), large.begin());
    roots.insert(small);
    EXPECT_EQ(roots.begin(), large.begin());
    roots.insert(other);
    EXPECT_EQ(keys(roots), (std::vector<uint64_t>{1, 2, 3, 9}));
    EXPECT_EQ(keys(large), (std::vector<uint64_t>{1, 2, 3}));
    roots.insert(LoopRoots{});
    EXPECT_EQ(roots.size(), 4u);
}

TEST(LoopRoots, ErasingTheLastKeyLeavesAnEmptySet) {
    LoopRoots roots{7};
    roots.erase(7);
    EXPECT_TRUE(roots.empty());
    EXPECT_EQ(roots, LoopRoots{});
    roots = {7, 8};
    LoopRoots kept = roots;
    std::vector<uint64_t> asked;
    EXPECT_EQ(erase_if(roots,
                       [&](uint64_t key) {
                           asked.push_back(key);
                           return true;
                       }),
              2u);
    EXPECT_TRUE(roots.empty());
    EXPECT_EQ(asked, (std::vector<uint64_t>{7, 8})) << "each key once";
    EXPECT_EQ(erase_if(kept, [](uint64_t key) { return key == 7; }), 1u);
    EXPECT_EQ(keys(kept), (std::vector<uint64_t>{8}));
    EXPECT_FALSE(kept.contains(7));
}

TEST(LoopRoots, AgreesWithStdSet) {
    uint32_t random = 1;
    LoopRoots mine, mine_before;
    std::set<uint64_t> theirs, theirs_before;
    for (int step = 0; step < 4000; ++step) {
        random = random * 1664525u + 1013904223u;
        const uint64_t key = (random >> 8) % 24;
        switch ((random >> 16) % 6) {
            case 0:
            case 1: EXPECT_EQ(mine.insert(key).second, theirs.insert(key).second); break;
            case 2: EXPECT_EQ(mine.erase(key), theirs.erase(key)); break;
            case 3:
                mine_before = mine;
                theirs_before = theirs;
                break;
            case 4:
                mine.insert(mine_before);
                theirs.insert(theirs_before.begin(), theirs_before.end());
                break;
            default:
                erase_if(mine, [&](uint64_t k) { return k % 5 == key % 5; });
                std::erase_if(theirs, [&](uint64_t k) { return k % 5 == key % 5; });
        }
        ASSERT_EQ(keys(mine), std::vector<uint64_t>(theirs.begin(), theirs.end()));
        ASSERT_EQ(keys(mine_before),
                  std::vector<uint64_t>(theirs_before.begin(), theirs_before.end()));
        ASSERT_EQ(mine == mine_before, theirs == theirs_before);
        ASSERT_EQ(mine.contains(key), theirs.contains(key));
    }
}
}   // namespace
}   // namespace prosper::gpu
