// test_mapping_class_win -- the Windows backend of mapping_class.hpp against hand-built memory.
//
// The census is only as good as the answer to "is this address private or a section view?", and a
// control drawn from the census's own input could only show the plumbing runs. So build one of each
// kind outside it. A swap or a collapse of MEM_PRIVATE / MEM_MAPPED fails here.
#include "host/platform/mapping_class.hpp"

#include <gtest/gtest.h>
#include <windows.h>

#include <cstdint>
#include <ios>

using prosper::host::address_span_at;
using prosper::host::address_span_by_pages;
using prosper::host::AddressSpan;
using prosper::host::classify_host_mapping;
using prosper::host::MappingClass;

TEST(MappingClassWin, ClassifiesPrivateMemoryAndSectionViewsApart) {
    void* priv = VirtualAlloc(nullptr, 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    ASSERT_NE(priv, nullptr);
    HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE | SEC_COMMIT, 0, 65536, nullptr);
    ASSERT_NE(section, nullptr);
    void* view = MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, 65536);
    ASSERT_NE(view, nullptr);

    EXPECT_EQ(classify_host_mapping(reinterpret_cast<uintptr_t>(priv)), MappingClass::Private);
    EXPECT_EQ(classify_host_mapping(reinterpret_cast<uintptr_t>(view)), MappingClass::MappedView);

    UnmapViewOfFile(view);
    CloseHandle(section);
    VirtualFree(priv, 0, MEM_RELEASE);
    // Freed memory is not committed host memory any more.
    EXPECT_EQ(classify_host_mapping(reinterpret_cast<uintptr_t>(priv)), MappingClass::Untracked);
}

TEST(MappingClassWin, ReservedButUncommittedMemoryIsNotPrivateCommitted) {
    // A reservation is MEM_PRIVATE to VirtualQuery; the classifier reports what the OS says rather than
    // guessing at commitment, which the census does not need.
    void* reserved = VirtualAlloc(nullptr, 65536, MEM_RESERVE, PAGE_NOACCESS);
    ASSERT_NE(reserved, nullptr);
    EXPECT_EQ(classify_host_mapping(reinterpret_cast<uintptr_t>(reserved)), MappingClass::Private);
    VirtualFree(reserved, 0, MEM_RELEASE);
}

TEST(MappingClassWin, FileBackedViewIsAMappedViewAndAnImageIsNot) {
    // Direct memory is a view of a FILE, which the OS flags differently from a pagefile-backed section.
    wchar_t dir[MAX_PATH], path[MAX_PATH];
    ASSERT_NE(GetTempPathW(MAX_PATH, dir), 0U);
    ASSERT_NE(GetTempFileNameW(dir, L"pmc", 0, path), 0U);
    HANDLE file = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    ASSERT_NE(file, INVALID_HANDLE_VALUE);
    HANDLE section = CreateFileMappingW(file, nullptr, PAGE_READWRITE, 0, 65536, nullptr);
    ASSERT_NE(section, nullptr);
    void* view = MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, 65536);
    ASSERT_NE(view, nullptr);

    // An address inside the view answers the same as its first byte.
    EXPECT_EQ(classify_host_mapping(reinterpret_cast<uintptr_t>(view)), MappingClass::MappedView);
    EXPECT_EQ(classify_host_mapping(reinterpret_cast<uintptr_t>(view) + 40000),
              MappingClass::MappedView);
    EXPECT_EQ(classify_host_mapping(reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr))),
              MappingClass::Other);

    UnmapViewOfFile(view);
    CloseHandle(section);
    CloseHandle(file);
}

namespace {
uint64_t page_walk_next(uint64_t address, bool& is_free) {
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(reinterpret_cast<const void*>(static_cast<uintptr_t>(address)), &mbi,
                      sizeof(mbi)))
        return 0;
    is_free = mbi.State == MEM_FREE;
    return reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
}
}   // namespace

TEST(MappingClassWin, AnOccupiedSpanCoversMixedPagesAndFreeSpaceIsReportedFree) {
    // Reserved, committed and re-protected pages inside one reservation: VirtualQuery sees several regions,
    // but none of it is free to a new allocation.
    auto* base = static_cast<uint8_t*>(VirtualAlloc(nullptr, 0x40000, MEM_RESERVE, PAGE_NOACCESS));
    ASSERT_NE(base, nullptr);
    ASSERT_NE(VirtualAlloc(base + 0x10000, 0x8000, MEM_COMMIT, PAGE_READWRITE), nullptr);
    ASSERT_NE(VirtualAlloc(base + 0x20000, 0x1000, MEM_COMMIT, PAGE_READONLY), nullptr);
    const uint64_t begin = reinterpret_cast<uintptr_t>(base);
    AddressSpan span;
    for (const uint64_t offset :
         {uint64_t{0}, uint64_t{0x10000}, uint64_t{0x17fff}, uint64_t{0x3ffff}}) {
        ASSERT_TRUE(address_span_at(begin + offset, span)) << offset;
        EXPECT_FALSE(span.free) << offset;
        EXPECT_EQ(span.begin, begin) << offset;
        EXPECT_EQ(span.end, begin + 0x40000) << offset;
    }
    ASSERT_TRUE(VirtualFree(base, 0, MEM_RELEASE));
    ASSERT_TRUE(address_span_at(begin, span));
    EXPECT_TRUE(span.free);
    EXPECT_GT(span.end, begin);
}

TEST(MappingClassWin, TheFallbackReportsAReservationAsOccupied) {
    // The path for a system without the region query. A reservation holds no committed page, but it is not free.
    auto* base = static_cast<uint8_t*>(VirtualAlloc(nullptr, 0x20000, MEM_RESERVE, PAGE_NOACCESS));
    ASSERT_NE(base, nullptr);
    ASSERT_NE(VirtualAlloc(base + 0x10000, 0x10000, MEM_COMMIT, PAGE_READWRITE), nullptr);
    const uint64_t begin = reinterpret_cast<uintptr_t>(base);
    AddressSpan span;
    ASSERT_TRUE(address_span_by_pages(begin, span));
    EXPECT_FALSE(span.free);
    EXPECT_EQ(span.begin, begin);
    EXPECT_EQ(span.end, begin + 0x10000);
    ASSERT_TRUE(address_span_by_pages(begin + 0x10000, span));
    EXPECT_FALSE(span.free);
    EXPECT_EQ(span.end, begin + 0x20000);
    ASSERT_TRUE(VirtualFree(base, 0, MEM_RELEASE));
    ASSERT_TRUE(address_span_by_pages(begin, span));
    EXPECT_TRUE(span.free);
}

TEST(MappingClassWin, SteppingBySpanFindsTheSameFreeSpaceAsWalkingPages) {
    // The free-space search relies on this: no free page lies inside a span it steps over, and nothing
    // occupied is reported free. Check it over every mapping in this process.
    uint64_t address = 0x10000;
    int occupied = 0;
    while (address < 0x7ffe00000000ULL) {
        bool is_free = false;
        const uint64_t next = page_walk_next(address, is_free);
        if (next <= address) break;
        AddressSpan span;
        ASSERT_TRUE(address_span_at(address, span)) << std::hex << address;
        ASSERT_EQ(span.free, is_free) << std::hex << address;
        ASSERT_GT(span.end, address) << std::hex << address;
        if (is_free) { ASSERT_EQ(span.end, next) << std::hex << address; }
        for (uint64_t inside = next; inside < span.end;) {
            bool inner_free = false;
            const uint64_t step = page_walk_next(inside, inner_free);
            ASSERT_GT(step, inside);
            ASSERT_FALSE(inner_free) << std::hex << inside << " inside " << address;
            inside = step;
        }
        occupied += is_free ? 0 : 1;
        address = span.end;
    }
    EXPECT_GT(occupied, 10);
}

TEST(MappingClassWin, ClassificationIsInformative) {
    // The census prints its class rows only where the classes distinguish something.
    EXPECT_TRUE(prosper::host::host_mapping_classification_informative());
}
