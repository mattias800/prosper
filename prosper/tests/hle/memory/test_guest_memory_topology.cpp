// A protection split changes tracking records, not the physical identity of a direct mapping.
// Drive the real HLE mapping table so an unrelated resource cannot become an unknown alias.
#include "hle/dispatch/dispatch.hpp"
#include <gtest/gtest.h>
#include "hle/dispatch/nid.hpp"
#include "hle/memory/guest_memory_topology.hpp"
#include <cstdint>
#include <cstdio>

using namespace prosper;

TEST(GuestMemoryTopology, Contract) {
    register_builtin_hle();
    const auto allocate = Hle::lookup(nid_hash("sceKernelAllocateDirectMemory"));
    const auto map = Hle::lookup(nid_hash("sceKernelMapDirectMemory"));
    const auto protect = Hle::lookup(nid_hash("sceKernelMprotect"));
    const auto unmap = Hle::lookup(nid_hash("sceKernelMunmap"));
    const auto release = Hle::lookup(nid_hash("sceKernelReleaseDirectMemory"));
    if (!allocate || !map || !protect || !unmap || !release) FAIL() << "legacy early exit";

    constexpr uint64_t page = 0x10000;
    constexpr uint64_t span = 4 * page;
    uint64_t physical = 0, split = 0, alias = 0, unrelated = 0;
    if (allocate(0, 0x200000000ull, 2 * span, span, 0,
                 reinterpret_cast<uint64_t>(&physical)) != 0 || !physical)
        FAIL() << "legacy early exit";
    const auto mapped = [&](uint64_t& address, uint64_t size, uint64_t offset) {
        return map(reinterpret_cast<uint64_t>(&address), size, 2, 0, offset, page) == 0 &&
               address != 0;
    };
    if (!mapped(split, span, physical) ||
        !mapped(alias, page, physical + page) ||
        !mapped(unrelated, span, physical + span)) {
        if (split) unmap(split, span, 0, 0, 0, 0);
        if (alias) unmap(alias, page, 0, 0, 0, 0);
        if (unrelated) unmap(unrelated, span, 0, 0, 0, 0);
        release(physical, 2 * span, 0, 0, 0, 0);
        FAIL() << "legacy early exit";
    }
    int failures = 0;
    const auto expect = [&](bool condition, const char* message) {
        if (!condition) {
            std::fprintf(stderr, "guest topology: %s\n", message);
            ++failures;
        }
    };
    expect(protect(split + page, page, 2, 0, 0, 0) == 0,
           "protection split succeeded");
    const auto relation = [](uint64_t a, uint64_t a_bytes,
                             uint64_t b, uint64_t b_bytes) {
        return guest_memory_topology_relation(a, a_bytes, b, b_bytes);
    };
    expect(relation(split, span, unrelated, span) ==
               GuestMemoryTopologyRelation::Disjoint,
           "fully mapped split range remains physically disjoint");
    expect(protect(unrelated + page, page, 2, 0, 0, 0) == 0 &&
           relation(split, span, unrelated, span) ==
               GuestMemoryTopologyRelation::Disjoint,
           "two fragmented but independent mappings remain disjoint");
    expect(relation(split, span, alias, page) ==
               GuestMemoryTopologyRelation::Overlap &&
           relation(alias, page, split, span) == GuestMemoryTopologyRelation::Overlap,
           "an alias of the second split segment overlaps in both operand orders");
    expect(relation(split, span, 0x1000, page) ==
               GuestMemoryTopologyRelation::Unknown,
           "untracked range remains unknown");
    expect(relation(split, span, unrelated + span - page, 2 * page) ==
               GuestMemoryTopologyRelation::Unknown,
           "range extending beyond its committed mapping remains unknown");
    expect(relation(split, span, UINT64_MAX - 3, page) ==
               GuestMemoryTopologyRelation::Unknown,
           "overflow remains unknown");
    unmap(split, span, 0, 0, 0, 0);
    unmap(alias, page, 0, 0, 0, 0);
    unmap(unrelated, span, 0, 0, 0, 0);
    release(physical, 2 * span, 0, 0, 0, 0);
    EXPECT_EQ(failures, 0);
}

// The answers come from a cache per thread, so every one of them is asked for twice.
TEST(GuestMemoryTopology, RemembersARangeUntilTheMappingsChange) {
    register_builtin_hle();
    const auto allocate = Hle::lookup(nid_hash("sceKernelAllocateDirectMemory"));
    const auto map = Hle::lookup(nid_hash("sceKernelMapDirectMemory"));
    const auto unmap = Hle::lookup(nid_hash("sceKernelMunmap"));
    const auto release = Hle::lookup(nid_hash("sceKernelReleaseDirectMemory"));
    ASSERT_TRUE(allocate && map && unmap && release);
    constexpr uint64_t page = 0x10000;
    uint64_t physical = 0;
    ASSERT_EQ(allocate(0, 0x200000000ull, 8 * page, page, 0, reinterpret_cast<uint64_t>(&physical)),
              0u);
    const auto mapped = [&](uint64_t address, uint64_t pages, uint64_t first_page) {
        constexpr uint64_t kReadWrite = 2, kFixed = 0x10;
        const uint64_t flags = address ? kFixed : 0u;
        EXPECT_EQ(map(reinterpret_cast<uint64_t>(&address), pages * page, kReadWrite, flags,
                      physical + first_page * page, page),
                  0u);
        return address;
    };
    const uint64_t a = mapped(0, 4, 0), b = mapped(0, 2, 4), alias = mapped(0, 1, 1);
    ASSERT_TRUE(a && b && alias);
    const auto twice = [&](uint64_t first, uint64_t first_pages, uint64_t second,
                           uint64_t second_pages) {
        const auto ask = [&] {
            return guest_memory_topology_relation(first, first_pages * page, second,
                                                  second_pages * page);
        };
        const auto answer = ask();
        EXPECT_EQ(ask(), answer);
        return answer;
    };
    using Relation = GuestMemoryTopologyRelation;
    EXPECT_EQ(twice(a, 4, b, 2), Relation::Disjoint);
    EXPECT_EQ(twice(a, 4, alias, 1), Relation::Overlap);
    EXPECT_EQ(twice(a + 2 * page, 2, alias, 1), Relation::Disjoint)
        << "the same start is not needed";
    EXPECT_EQ(twice(a, 1, alias, 1), Relation::Disjoint) << "a shorter range at a known address";

    // Page 0 of `b` now shows page 1 of the memory, page 1 of `b` still its own.
    EXPECT_EQ(mapped(b, 1, 1), b);
    EXPECT_EQ(twice(a, 4, b, 2), Relation::Overlap) << "two runs of physical memory in one range";
    EXPECT_EQ(twice(b + page, 1, alias, 1), Relation::Disjoint);
    EXPECT_EQ(twice(b, 1, alias, 1), Relation::Overlap);
    EXPECT_EQ(unmap(b, page, 0, 0, 0, 0), 0u);
    EXPECT_EQ(twice(a, 4, b, 2), Relation::Unknown) << "part of the range is gone";
    EXPECT_EQ(twice(a, 4, b + page, 1), Relation::Disjoint);

    unmap(a, 4 * page, 0, 0, 0, 0);
    unmap(b + page, page, 0, 0, 0, 0);
    unmap(alias, page, 0, 0, 0, 0);
    release(physical, 8 * page, 0, 0, 0, 0);
}
