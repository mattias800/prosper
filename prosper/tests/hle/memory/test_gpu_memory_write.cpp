// The GPU writes direct memory whatever mappings it is made of and whatever the CPU may do there. A
// title maps its texture pool in small pieces, and prosper itself protects pages it watches.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/pm4/command_processor.hpp"
#include "gpu/pm4/pm4_decode.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "hle/memory/guest_memory_topology.hpp"
#include "host/memory/guest_write_watch.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
using namespace prosper;

constexpr uint64_t kPage = 0x10000;
constexpr uint64_t kPieces = 4;
constexpr uint64_t kSpan = kPieces * kPage;
constexpr uint64_t kReadOnly = 1, kReadWrite = 2, kFixed = 0x10;

uint64_t call(const char* name, uint64_t a0, uint64_t a1 = 0, uint64_t a2 = 0, uint64_t a3 = 0,
              uint64_t a4 = 0, uint64_t a5 = 0) {
    const auto handler = Hle::lookup(nid_hash(name));
    EXPECT_TRUE(handler) << name;
    return handler ? handler(a0, a1, a2, a3, a4, a5) : ~0ull;
}

// A type-3 packet behind a NOP, as prosper's AGC builders write it. `len` counts the header.
constexpr uint32_t packet_header(uint32_t len, uint32_t op, uint32_t r) {
    return 0xC0000000u | (((len - 2u) & 0x3fffu) << 16u) | ((op & 0xffu) << 8u) |
           ((r & (prosper::gpu::R_NUM - 1u)) << 2u);
}

template <typename T>
uint64_t address(T* pointer) {
    return reinterpret_cast<uint64_t>(pointer);
}

void dma(uint64_t to, uint64_t from, uint64_t count) {
    using namespace prosper::gpu;
    const auto low = [](uint64_t value) { return static_cast<uint32_t>(value); };
    const auto high = [](uint64_t value) { return static_cast<uint32_t>(value >> 32); };
    const std::array<uint32_t, 7> packet{packet_header(7, IT_NOP, R_DMA_DATA),
                                         low(to),
                                         high(to),
                                         low(from),
                                         high(from),
                                         low(count),
                                         0x10303};
    GpuState state;
    run_command_buffer(packet.data(), packet.size(), state);
    execute_nonrender_submit_work(state);
    prosper_gpu_drain_completion_writes();
}

// Two spans of direct memory. `target_` is made of four mappings. The CPU may only read the second,
// and the last one lies elsewhere in physical memory.
class GpuMemoryWrite : public ::testing::Test {
protected:
    void SetUp() override {
        register_builtin_hle();
        ASSERT_EQ(call("sceKernelAllocateDirectMemory", 0, 0x200000000ull, 2 * kSpan, kSpan, 0,
                       address(&physical_)),
                  0u);
        ASSERT_EQ(map(source_, physical_ + kSpan), 0u);
        ASSERT_EQ(map(target_, physical_), 0u);
        for (uint64_t i = 0; i < kSpan; ++i) bytes(source_)[i] = pattern(i);
        std::memset(bytes(target_), 0xee, kSpan);
        ASSERT_EQ(call("sceKernelMprotect", target_ + kPage, kPage, kReadOnly), 0u);
        ASSERT_EQ(call("sceKernelMprotect", target_ + 2 * kPage, kPage, kReadWrite), 0u);
        // The last piece lies elsewhere in physical memory.
        ASSERT_EQ(call("sceKernelAllocateDirectMemory", 0, 0x200000000ull, kPage, kPage, 0,
                       address(&other_physical_)),
                  0u);
        uint64_t last = target_ + 3 * kPage;
        ASSERT_EQ(call("sceKernelMunmap", last, kPage), 0u);
        ASSERT_EQ(call("sceKernelMapDirectMemory", address(&last), kPage, kReadWrite, kFixed,
                       other_physical_, kPage),
                  0u);
        ASSERT_EQ(last, target_ + 3 * kPage);
        std::memset(bytes(last), 0xee, kPage);
        ASSERT_TRUE(guest_memory_gpu_write_contiguous_supported(target_, 3 * kPage));
        ASSERT_FALSE(guest_memory_gpu_write_contiguous_supported(target_, kSpan));
    }
    void TearDown() override {
        for (const uint64_t view : {source_, target_})
            if (view) call("sceKernelMunmap", view, kSpan);
        call("sceKernelReleaseDirectMemory", physical_, 2 * kSpan);
        call("sceKernelReleaseDirectMemory", other_physical_, kPage);
    }
    static uint64_t map(uint64_t& view, uint64_t physical) {
        return call("sceKernelMapDirectMemory", address(&view), kSpan, kReadWrite, 0, physical,
                    kPage);
    }
    static uint8_t* bytes(uint64_t view) { return reinterpret_cast<uint8_t*>(view); }
    static uint8_t pattern(uint64_t i) { return static_cast<uint8_t>(i * 7 + (i >> 9)); }
    // The first byte of the target that is not `source_[i + shift]`, or `count`.
    uint64_t first_difference(uint64_t at, uint64_t count, uint64_t shift) const {
        for (uint64_t i = 0; i < count; ++i)
            if (bytes(target_)[at + i] != pattern(i + shift)) return i;
        return count;
    }

    uint64_t physical_ = 0, other_physical_ = 0, source_ = 0, target_ = 0;
};

TEST_F(GpuMemoryWrite, CrossesMappingsAndIgnoresCpuProtection) {
    constexpr uint64_t at = 0x40, count = kSpan - 0x100;
    EXPECT_TRUE(guest_memory_gpu_write_supported(target_ + at, count));
    ASSERT_TRUE(guest_memory_gpu_write(target_ + at, bytes(source_) + 0x20, count));
    EXPECT_EQ(first_difference(at, count, 0x20), count);
    EXPECT_EQ(bytes(target_)[at - 1], 0xee);
    EXPECT_EQ(bytes(target_)[at + count], 0xee);
}

TEST_F(GpuMemoryWrite, AHoleRefusesTheWholeWrite) {
    ASSERT_EQ(call("sceKernelMunmap", target_ + 2 * kPage, kPage), 0u);
    EXPECT_FALSE(guest_memory_gpu_write_supported(target_, kSpan));
    EXPECT_FALSE(guest_memory_gpu_write(target_, bytes(source_), kSpan));
    EXPECT_EQ(bytes(target_)[0], 0xee);
    EXPECT_EQ(bytes(target_)[kSpan - 1], 0xee);
}

// Moving a range up by half a page overwrites what the next piece has yet to read.
TEST_F(GpuMemoryWrite, AnOverlappingMoveKeepsItsBytes) {
    ASSERT_TRUE(guest_memory_gpu_write(target_, bytes(source_), kSpan));
    constexpr uint64_t shift = kPage / 2;
    ASSERT_TRUE(guest_memory_gpu_write(target_ + shift, bytes(target_), kSpan - shift));
    EXPECT_EQ(first_difference(shift, kSpan - shift, 0), kSpan - shift);
}

// Here it is the source that is in two places, and its first piece lies above what is written.
TEST_F(GpuMemoryWrite, AnOverlappingSourceInPiecesKeepsItsBytes) {
    uint64_t swapped = 0;
    ASSERT_EQ(map(swapped, physical_), 0u);
    uint64_t first = swapped, second = swapped + kPage;
    ASSERT_EQ(call("sceKernelMunmap", swapped, 2 * kPage), 0u);
    ASSERT_EQ(call("sceKernelMapDirectMemory", address(&first), kPage, kReadWrite, kFixed,
                   physical_ + kSpan + kPage, kPage),
              0u);
    ASSERT_EQ(call("sceKernelMapDirectMemory", address(&second), kPage, kReadWrite, kFixed,
                   physical_ + kSpan, kPage),
              0u);
    ASSERT_FALSE(guest_memory_gpu_write_contiguous_supported(swapped, 2 * kPage));
    ASSERT_TRUE(guest_memory_gpu_write(source_, bytes(swapped), 2 * kPage));
    uint64_t wrong = 0;
    for (uint64_t i = 0; i < 2 * kPage; ++i)
        wrong += bytes(source_)[i] != pattern(i < kPage ? i + kPage : i - kPage);
    EXPECT_EQ(wrong, 0u);
    call("sceKernelMunmap", swapped, kSpan);
}

TEST_F(GpuMemoryWrite, ADmaPacketMovesATexture) {
    dma(target_, source_, kSpan);
    EXPECT_EQ(first_difference(0, kSpan, 0), kSpan);
}

// prosper closes the pages of what it has cached, to see the next store. The operating system then
// calls them read-only, and flexible memory has no second way in: the copy used to be dropped.
// Nothing here takes a fault, so the watch needs no fault handler.
class GpuMemoryWriteWatched : public GpuMemoryWrite {
protected:
    void SetUp() override {
        host::guest_write_watch_set_fault_onstack(true);
        GpuMemoryWrite::SetUp();   // before a skip, because TearDown runs after one too
#if !defined(__linux__) && !defined(_WIN32)
        GTEST_SKIP() << "no write watch on this host";
#endif
    }
    void TearDown() override {
        GpuMemoryWrite::TearDown();
        host::guest_write_watch_set_fault_onstack(false);
    }
};

TEST_F(GpuMemoryWriteWatched, ADmaPacketReachesWatchedFlexibleMemory) {
    uint64_t flexible = 0;
    ASSERT_EQ(call("sceKernelMapNamedFlexibleMemory", address(&flexible), kPage, kReadWrite, 0,
                   address("dma target")),
              0u);
    {
        auto watch = host::GuestWriteWatch::create(flexible, kPage);
        ASSERT_TRUE(static_cast<bool>(watch));
        ASSERT_FALSE(gpu::guest_writable(flexible, 64));
        dma(flexible + 0x100, source_, 0x3000);
        uint64_t wrong = 0;
        for (uint64_t i = 0; i < 0x3000; ++i) wrong += bytes(flexible)[0x100 + i] != pattern(i);
        EXPECT_EQ(wrong, 0u);
        EXPECT_EQ(watch.query(), host::GuestWriteWatchQuery::Dirty);
    }
    call("sceKernelMunmap", flexible, kPage);
}

// Two views of one memory: which end to start from does not show in the addresses.
TEST_F(GpuMemoryWriteWatched, AnOverlappingDmaBetweenTwoViewsKeepsItsBytes) {
    std::array<uint64_t, 2> views{};
    for (uint64_t& view : views) ASSERT_EQ(map(view, physical_ + kSpan), 0u);
    std::sort(views.begin(), views.end());
    {
        auto watch = host::GuestWriteWatch::create(source_, kSpan);
        ASSERT_TRUE(static_cast<bool>(watch));
        dma(views[0] + 0x2040, views[1], kSpan / 2);
        uint64_t wrong = 0;
        for (uint64_t i = 0; i < kSpan / 2; ++i) wrong += bytes(source_)[0x2040 + i] != pattern(i);
        EXPECT_EQ(wrong, 0u);
        EXPECT_EQ(watch.query(), host::GuestWriteWatchQuery::Dirty);
    }
    for (const uint64_t view : views) call("sceKernelMunmap", view, kSpan);
}

}   // namespace
