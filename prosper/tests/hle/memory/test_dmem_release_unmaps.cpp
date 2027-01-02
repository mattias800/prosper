// sceKernelReleaseDirectMemory takes the addresses that map the released range with it.
//
// STAR WARS: Galactic Racer releases blocks it never unmaps. When the addresses stayed, the next
// owner of the memory shared it with them, and the title's allocator found foreign bytes in its own
// blocks in every start.
//
//   WholeViewGoes            the release leaves the address mapped
//   BothAliasesGo            only the first view of the range is unmapped
//   NeighboursKeepTheirData  a release in the middle of a view takes more than its own pages
//   NewOwnerIsAlone          the next allocation is still visible at the old address
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "hle/memory/direct_views.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using namespace prosper;

namespace {

constexpr uint64_t kPage = 0x10000;
constexpr uint64_t kPoolEnd = 0x200000000ull;

uint64_t call(const char* name, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0,
              uint64_t e = 0, uint64_t f = 0) {
    const HleFn function = Hle::lookup(nid_hash(name));
    if (!function) {
        ADD_FAILURE() << name << " is not registered";
        return ~0ull;
    }
    return function(a, b, c, d, e, f);
}

uint64_t allocate(uint64_t pages) {
    uint64_t phys = 0;
    EXPECT_EQ(call("sceKernelAllocateDirectMemory", 0, kPoolEnd, pages * kPage, kPage, 0,
                   reinterpret_cast<uintptr_t>(&phys)),
              0u);
    return phys;
}

uint64_t map(uint64_t phys, uint64_t pages) {
    uint64_t address = 0;
    EXPECT_EQ(call("sceKernelMapDirectMemory", reinterpret_cast<uintptr_t>(&address), pages * kPage,
                   3, 0, phys, kPage),
              0u);
    return address;
}

// What the guest itself asks: is anything mapped at this address?
bool mapped(uint64_t address) {
    uint8_t info[72] = {};
    return call("sceKernelVirtualQuery", address, 0, reinterpret_cast<uintptr_t>(info),
                sizeof(info)) == 0;
}

volatile uint8_t* at(uint64_t address) { return reinterpret_cast<volatile uint8_t*>(address); }

class DmemReleaseUnmaps : public ::testing::Test {
protected:
    void SetUp() override { register_builtin_hle(); }
};

TEST_F(DmemReleaseUnmaps, WholeViewGoes) {
    const uint64_t phys = allocate(2);
    const uint64_t address = map(phys, 2);
    *at(address) = 0x11;
    ASSERT_TRUE(mapped(address));
    EXPECT_EQ(call("sceKernelReleaseDirectMemory", phys, 2 * kPage), 0u);
    EXPECT_FALSE(mapped(address));
    EXPECT_FALSE(mapped(address + kPage));
}

TEST_F(DmemReleaseUnmaps, BothAliasesGo) {
    const uint64_t phys = allocate(1);
    const uint64_t first = map(phys, 1);
    const uint64_t second = map(phys, 1);
    ASSERT_NE(first, second);
    EXPECT_EQ(call("sceKernelReleaseDirectMemory", phys, kPage), 0u);
    EXPECT_FALSE(mapped(first));
    EXPECT_FALSE(mapped(second));
}

TEST_F(DmemReleaseUnmaps, NeighboursKeepTheirData) {
    const uint64_t phys = allocate(3);
    const uint64_t address = map(phys, 3);
    for (uint64_t page = 0; page < 3; ++page) *at(address + page * kPage) = 0x21 + page;
    EXPECT_EQ(call("sceKernelReleaseDirectMemory", phys + kPage, kPage), 0u);
    ASSERT_TRUE(mapped(address));
    EXPECT_FALSE(mapped(address + kPage));
    ASSERT_TRUE(mapped(address + 2 * kPage));
    EXPECT_EQ(*at(address), 0x21);
    EXPECT_EQ(*at(address + 2 * kPage), 0x23);
    EXPECT_EQ(call("sceKernelReleaseDirectMemory", phys, kPage), 0u);
    EXPECT_EQ(call("sceKernelReleaseDirectMemory", phys + 2 * kPage, kPage), 0u);
}

TEST_F(DmemReleaseUnmaps, NewOwnerIsAlone) {
    const uint64_t phys = allocate(1);
    const uint64_t old_address = map(phys, 1);
    EXPECT_EQ(call("sceKernelReleaseDirectMemory", phys, kPage), 0u);
    const uint64_t next = allocate(1);
    EXPECT_EQ(next, phys);   // the pool hands out the lowest free range, so this is the same memory
    const uint64_t address = map(next, 1);
    *at(address) = 0x5a;
    EXPECT_TRUE(mapped(address));
    EXPECT_TRUE(old_address == address || !mapped(old_address));
    EXPECT_EQ(call("sceKernelReleaseDirectMemory", next, kPage), 0u);
}

struct TestMapping {
    uint64_t base, size, offset;
    int prot;
    uint32_t query_flags;
    bool committed;
};

TEST(ViewsOfPhysical, ClipsToTheRangeAndSkipsWhatIsNotDirect) {
    const std::vector<TestMapping> mappings{
        {0x1000, 0x400, 0x8000, 3, 2, true},    // covers the range and more
        {0x2000, 0x100, 0x8180, 1, 2, true},    // overlaps the end
        {0x3000, 0x400, 0x8000, 3, 1, true},    // not direct
        {0x4000, 0x400, 0x8000, 3, 2, false},   // not committed
        {0x5000, 0x100, 0x8200, 3, 2, true},    // begins where the range ends
    };
    const auto views = views_of_physical(mappings, 0x8100, 0x100, 2);
    ASSERT_EQ(views.size(), 2u);
    EXPECT_EQ(views[0].base, 0x1100u);
    EXPECT_EQ(views[0].size, 0x100u);
    EXPECT_EQ(views[0].phys, 0x8100u);
    EXPECT_EQ(views[1].base, 0x2000u);
    EXPECT_EQ(views[1].size, 0x80u);
    EXPECT_EQ(views[1].phys, 0x8180u);
}

}  // namespace
