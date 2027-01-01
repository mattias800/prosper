// sceKernelMemoryPool*: what Commit maps is the pool's physical memory, so the GPU can use it where it
// is. Ninja Gaiden 4 keeps its heap there, and ordinary memory behind it cost a wait or a copy for
// every GPU buffer in it.
#include "hle/dispatch/dispatch.hpp"
#include "hle/memory/memory_pool.hpp"
#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/direct_memory_export.hpp"
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

namespace prosper {
namespace {
using Pieces = std::vector<MemoryPool::Piece>;

TEST(MemoryPool, TakesWhatFollowsTheNeighbourFirst) {
    MemoryPool pool;
    pool.expand(0x100000, 0x80000);
    EXPECT_EQ(pool.take(0x10000, 0), (Pieces{{0x100000, 0x10000}}));
    EXPECT_EQ(pool.take(0x10000, 0x140000), (Pieces{{0x140000, 0x10000}}));
    EXPECT_EQ(pool.take(0x10000, 0x140000), (Pieces{{0x110000, 0x10000}})) << "no longer free";
    EXPECT_EQ(pool.take(0x10000, 0x900000), (Pieces{{0x120000, 0x10000}})) << "not in the pool";
    EXPECT_EQ(pool.take(0x10000, 0x178000), (Pieces{{0x130000, 0x10000}})) << "would leave it";
}

TEST(MemoryPool, TakesPiecesOnlyWhenTheyAreEnough) {
    MemoryPool pool;
    pool.expand(0x100000, 0x20000);
    pool.expand(0x200000, 0x30000);
    EXPECT_TRUE(pool.take(0x60000, 0).empty());
    EXPECT_EQ(pool.take(0x28000, 0), (Pieces{{0x200000, 0x28000}})) << "one piece when there is one";
    EXPECT_EQ(pool.take(0x28000, 0), (Pieces{{0x100000, 0x20000}, {0x228000, 0x8000}}));
    EXPECT_TRUE(pool.take(0x4000, 0).empty());
    EXPECT_FALSE(pool.give_back(0x1f0000, 0x20000)) << "half of it is not the pool's";
    EXPECT_TRUE(pool.give_back(0x200000, 0x10000));
    EXPECT_TRUE(pool.give_back(0x210000, 0x20000));
    EXPECT_EQ(pool.take(0x30000, 0), (Pieces{{0x200000, 0x30000}})) << "joined again";
}

uint64_t call(const char* name, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0,
              uint64_t e = 0) {
    const auto function = Hle::lookup(nid_hash(name));
    EXPECT_NE(function, nullptr) << name;
    return function ? function(a, b, c, d, e, 0) : ~0ull;
}
volatile uint32_t& word(uint64_t at) { return *reinterpret_cast<volatile uint32_t*>(at); }

TEST(MemoryPoolCalls, CommittedMemoryIsDirectMemory) {
    register_builtin_hle();
    if (!host::direct_memory_export_available()) GTEST_SKIP() << "no shared direct memory here";
    constexpr uint64_t kGranule = 0x10000, kReserved = 8 * kGranule;
    uint64_t expanded = 0, base = 0;
    ASSERT_EQ(call("sceKernelMemoryPoolExpand", 0, ~0ull >> 1, 4 * kGranule, kGranule,
                   reinterpret_cast<uint64_t>(&expanded)), 0u);
    ASSERT_EQ(call("sceKernelMemoryPoolReserve", 0, kReserved, kReserved, 0,
                   reinterpret_cast<uint64_t>(&base)), 0u);
    const auto commit = [&](uint64_t at, uint64_t bytes) {
        return call("sceKernelMemoryPoolCommit", base + at, bytes, 0xc, 0x32, 0);
    };
    const auto physical = [&](uint64_t at, uint64_t bytes) {
        uint64_t phys = 0;
        return host::guest_range_in_direct_memory(base + at, bytes, phys) ? phys : 0;
    };
    ASSERT_EQ(commit(0, kGranule), 0u);
    ASSERT_EQ(commit(kGranule, kGranule), 0u);
    EXPECT_EQ(physical(0, 2 * kGranule), expanded) << "two commits, one physical run";
    const uint64_t mappings = host::direct_memory_mapping_serial();
    const size_t runs = host::direct_memory_runs().size();
    word(base) = 0x11111111;
    word(base + kGranule) = 0x22222222;

    // The first page goes back, and the next commit gets it, empty.
    ASSERT_EQ(call("sceKernelMemoryPoolDecommit", base, kGranule), 0u);
    EXPECT_EQ(physical(0, kGranule), 0u);
    EXPECT_EQ(word(base + kGranule), 0x22222222u);
    EXPECT_NE(host::direct_memory_mapping_serial(), mappings);
    EXPECT_EQ(host::direct_memory_runs().size(), runs);
    ASSERT_EQ(commit(4 * kGranule, kGranule), 0u);
    EXPECT_EQ(physical(4 * kGranule, kGranule), expanded);
    EXPECT_EQ(word(base + 4 * kGranule), 0u);

    // Unmapping returns it as well: the whole pool can be committed again.
    ASSERT_EQ(call("sceKernelMunmap", base + kGranule, kGranule), 0u);
    ASSERT_EQ(call("sceKernelMunmap", base + 4 * kGranule, kGranule), 0u);
    ASSERT_EQ(commit(2 * kGranule, 2 * kGranule), 0u);
    ASSERT_EQ(commit(6 * kGranule, 2 * kGranule), 0u);
    EXPECT_NE(physical(2 * kGranule, 2 * kGranule), 0u);
    EXPECT_NE(physical(6 * kGranule, 2 * kGranule), 0u);

    // Beyond what was expanded there is memory, but none the GPU reaches.
    ASSERT_EQ(commit(0, kGranule), 0u);
    EXPECT_EQ(physical(0, kGranule), 0u);
    word(base) = 3;
    EXPECT_EQ(word(base), 3u);
}
}   // namespace
}   // namespace prosper
