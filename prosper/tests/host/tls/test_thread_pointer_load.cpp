// The guest's thread-pointer loads and their rewritten form (src/host/tls/thread_pointer_load.hpp).
// The matching and rewriting run on every host; the mapped-image cases need Windows, where the
// rewritten instruction is used.
#include "host/tls/thread_pointer_load.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#include "hle/dispatch/dispatch.hpp"
#include "host/image/exec_image.hpp"

#include <windows.h>

#include <atomic>
#include <string>
#include <thread>
#endif

namespace {

using Load = std::array<uint8_t, 9>;

// mov %fs:0, %rax
constexpr Load kLoad = {0x64, 0x48, 0x8b, 0x04, 0x25, 0, 0, 0, 0};

Load with(size_t index, uint8_t value) {
    Load bytes = kLoad;
    bytes[index] = value;
    return bytes;
}

TEST(ThreadPointerLoad, EveryDestinationRegisterIsRewrittenInPlace) {
    for (uint8_t reg = 0; reg < 16; ++reg) {
        Load bytes = kLoad;
        bytes[1] = static_cast<uint8_t>(0x48 | (reg & 8 ? 4 : 0));
        bytes[3] = static_cast<uint8_t>(0x04 | ((reg & 7) << 3));
        const Load before = bytes;
        ASSERT_EQ(prosper::rewrite_thread_pointer_loads(bytes.data(), bytes.size(), 0x14a8), 1u);
        const Load expected = {0x65, before[1], 0x8b, before[3], 0x25, 0xa8, 0x14, 0, 0};
        EXPECT_EQ(bytes, expected) << "register " << int(reg);
    }
}

TEST(ThreadPointerLoad, OtherAccessesAreLeftAlone) {
    const std::vector<Load> others = {
        with(0, 0x65),   // already %gs
        with(1, 0x40),   // a 32-bit load
        with(1, 0x4a),   // REX.X: %r12 is an index
        with(2, 0x89),   // a store
        with(3, 0x44),   // mod=01
        with(4, 0x24),   // %rsp is a base
        with(5, 0x28),   // the stack-guard canary at %fs:0x28
        with(8, 0x01),   // a displacement whose low bytes are zero
    };
    for (const Load& other : others) {
        Load bytes = other;
        EXPECT_EQ(prosper::rewrite_thread_pointer_loads(bytes.data(), bytes.size(), 0x1480), 0u);
        EXPECT_EQ(bytes, other);
    }
}

TEST(ThreadPointerLoad, PaddedAdjacentAndTruncatedLoads) {
    // Two bytes that look like the prefix, 0x66 padding, two adjacent loads, then one cut short.
    std::vector<uint8_t> code = {0x64, 0x64, 0x66, 0x66, 0x66};
    code.insert(code.end(), kLoad.begin(), kLoad.end());
    code.insert(code.end(), kLoad.begin(), kLoad.end());
    code.insert(code.end(), kLoad.begin(), kLoad.end() - 1);
    std::vector<uint8_t> expected = code;
    for (const size_t at : {size_t{5}, size_t{14}}) {
        expected[at] = 0x65;
        expected[at + 5] = 0x80;
        expected[at + 6] = 0x14;
    }
    EXPECT_EQ(prosper::rewrite_thread_pointer_loads(code.data(), code.size(), 0x1480), 2u);
    EXPECT_EQ(code, expected);
    EXPECT_EQ(prosper::rewrite_thread_pointer_loads(code.data(), 0, 0x1480), 0u);
}

#ifdef _WIN32

std::atomic<int> g_access_violations{0};

LONG CALLBACK count_access_violations(EXCEPTION_POINTERS* info) {
    if (info->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION) ++g_access_violations;
    return EXCEPTION_CONTINUE_SEARCH;
}

TEST(ThreadPointerLoad, AMappedImageReadsEachThreadsPointerWithoutAFault) {
    constexpr uint64_t kBase = 0x510000000ull;
    constexpr uint64_t kPage = 0x4000;
    prosper::LoadedImage image;
    image.base = kBase;
    image.max_vaddr = 2 * kPage;
    image.mem.assign(2 * kPage, 0xcc);
    for (const uint64_t at : {uint64_t{0}, kPage}) {
        std::copy(kLoad.begin(), kLoad.end(), image.mem.begin() + static_cast<ptrdiff_t>(at));
        image.mem[at + kLoad.size()] = 0xc3;   // ret
    }
    image.prot = {{0, kPage, true, false, true}, {kPage, kPage, true, true, false}};
    std::string error;
    ASSERT_TRUE(prosper::map_image(image, &error)) << error;

    EXPECT_EQ(*reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(kBase)), 0x65);
    const auto* data = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(kBase + kPage));
    EXPECT_TRUE(std::equal(kLoad.begin(), kLoad.end(), data)) << "a data segment was rewritten";

    prosper::TlsModuleDesc module{};
    module.memsz = 0x40;
    module.align = 0x10;
    prosper::guest_tls_set_templates(&module, 1);
    const auto load = reinterpret_cast<uint64_t (*)()>(static_cast<uintptr_t>(kBase));
    void* const handler = AddVectoredExceptionHandler(1, count_access_violations);
    ASSERT_NE(handler, nullptr);
    std::array<uint64_t, 4> expected{};
    std::array<uint64_t, 4> loaded{};
    std::vector<std::thread> threads;
    for (size_t i = 0; i < expected.size(); ++i)
        threads.emplace_back([&, i] {
            expected[i] = prosper::guest_tls_activate_thread();
            Sleep(20);   // Windows clears the user %fs base here
            loaded[i] = load();
        });
    for (std::thread& thread : threads) thread.join();
    RemoveVectoredExceptionHandler(handler);

    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NE(expected[i], 0u);
        EXPECT_EQ(loaded[i], expected[i]);
        for (size_t j = 0; j < i; ++j) EXPECT_NE(expected[i], expected[j]);
    }
    EXPECT_EQ(g_access_violations.load(), 0);
}

// #5643: the slot is taken before main, so libraries that load later cannot leave none for the guest.
TEST(ThreadPointerLoad, KeepsItsSlotWhenOtherLibrariesTakeAllTheRest) {
    std::vector<DWORD> taken;
    while (true) {
        const DWORD index = TlsAlloc();
        ASSERT_NE(index, TLS_OUT_OF_INDEXES);
        taken.push_back(index);
        if (index >= TLS_MINIMUM_AVAILABLE) break;   // none left in the TEB
    }
    EXPECT_NE(prosper::guest_tls_gs_displacement(), 0u);
    for (const DWORD index : taken) TlsFree(index);
}

#endif

}   // namespace
