// Whether a retained write may land in the bytes about to be read: whole areas at once, with the
// answer that comparing every write gives. On the real mapping table, where two addresses can be the
// same memory.
#include "gpu/pm4/retained_destinations.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "hle/memory/guest_memory_topology.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

using namespace prosper;
using gpu::RetainedDestinations;
using Range = RetainedDestinations::Range;

namespace {
constexpr uint64_t kPage = 0x10000;
constexpr uint64_t kSpan = 4 * kPage;

class RetainedDestinationsTest : public ::testing::Test {
protected:
    void SetUp() override {
        register_builtin_hle();
        const auto allocate = Hle::lookup(nid_hash("sceKernelAllocateDirectMemory"));
        ASSERT_TRUE(allocate);
        ASSERT_EQ(allocate(0, 0x200000000ull, 2 * kSpan, kSpan, 0,
                           reinterpret_cast<uint64_t>(&physical_)),
                  0u);
        writes_ = map(kSpan, physical_);
        alias_ = map(kPage, physical_ + kPage);   // the second page of it
        other_ = map(kSpan, physical_ + kSpan);
        ASSERT_TRUE(writes_ && alias_ && other_);
    }
    void TearDown() override {
        const auto unmap = Hle::lookup(nid_hash("sceKernelMunmap"));
        unmap(writes_, kSpan, 0, 0, 0, 0);
        unmap(alias_, kPage, 0, 0, 0, 0);
        unmap(other_, kSpan, 0, 0, 0, 0);
        Hle::lookup(nid_hash("sceKernelReleaseDirectMemory"))(physical_, 2 * kSpan, 0, 0, 0, 0);
    }
    static uint64_t map(uint64_t size, uint64_t offset) {
        uint64_t address = 0;
        const auto call = Hle::lookup(nid_hash("sceKernelMapDirectMemory"));
        const uint64_t failed =
            call(reinterpret_cast<uint64_t>(&address), size, 2, 0, offset, kPage);
        return failed ? 0 : address;
    }
    void follow() {
        index_.follow(list_, [](const Range& range) { return range; });
    }

    uint64_t physical_ = 0, writes_ = 0, alias_ = 0, other_ = 0;
    std::vector<Range> list_;
    RetainedDestinations index_;
};

TEST_F(RetainedDestinationsTest, PackedWritesAreOneAreaAndKeepTheirGaps) {
    for (uint64_t at = 0; at < 2 * kPage; at += 64) list_.push_back({writes_ + at, 8});
    follow();
    EXPECT_EQ(index_.areas(), 1u);
    EXPECT_FALSE(index_.may_overlap(other_, kSpan));
    EXPECT_TRUE(index_.may_overlap(writes_ + 640, 4));
    EXPECT_FALSE(index_.may_overlap(writes_ + 648, 56)) << "between two of them";
    EXPECT_TRUE(index_.may_overlap(alias_ + 128, 8)) << "the same memory at another address";
    EXPECT_FALSE(index_.may_overlap(alias_ + 136, 56));
    EXPECT_TRUE(index_.may_overlap(0x1000, 8)) << "nothing known about it";
}

TEST_F(RetainedDestinationsTest, ItSaysWhatComparingEveryWriteSays) {
    uint64_t random = 1;
    const auto next = [&](uint64_t below) {
        random = random * 6364136223846793005ull + 1442695040888963407ull;
        return (random >> 33) % below;
    };
    size_t overlaps = 0;
    for (int round = 0; round < 200; ++round) {
        for (int i = 0; i < 5; ++i)
            list_.push_back({(next(4) ? writes_ : other_) + 4 * next(kPage / 2), 4 + 4 * next(9)});
        follow();
        const uint64_t base = next(3) == 0 ? alias_ : next(2) ? writes_ : other_;
        const uint64_t address = base + 4 * next(kPage / 8), bytes = 4 + 4 * next(6);
        const bool one_by_one = std::any_of(list_.begin(), list_.end(), [&](const Range& write) {
            return guest_memory_topology_relation(address, bytes, write.begin, write.bytes) !=
                   GuestMemoryTopologyRelation::Disjoint;
        });
        ASSERT_EQ(index_.may_overlap(address, bytes), one_by_one) << "round " << round;
        overlaps += one_by_one;
    }
    EXPECT_GT(overlaps, 5u);
    EXPECT_LT(overlaps, 195u);
}

TEST_F(RetainedDestinationsTest, AnotherSubmitsListStartsOver) {
    list_ = {{writes_, 8}, {writes_ + 64, 8}};
    follow();
    list_ = {{other_, 8}, {other_ + 64, 8}, {0, 8}, {other_, 0}};
    follow();
    EXPECT_FALSE(index_.may_overlap(writes_, 8));
    EXPECT_TRUE(index_.may_overlap(other_ + 64, 8));
    list_.clear();
    follow();
    EXPECT_FALSE(index_.may_overlap(other_ + 64, 8));
}

TEST_F(RetainedDestinationsTest, AWriteThatNoAddressRangeHoldsIsNeverProvenApart) {
    list_ = {{UINT64_MAX - 3, 64}, {writes_, 8}};
    follow();
    EXPECT_TRUE(index_.may_overlap(other_, 8));
}
}   // namespace
