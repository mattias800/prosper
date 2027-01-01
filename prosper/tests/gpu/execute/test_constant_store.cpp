// The programs that fill a buffer with one value, and what is known of memory the GPU still fills.
#include "gpu/execute/constant_store.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/memory/known_fills.hpp"
#include "host/memory/gpu_completion.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <gtest/gtest.h>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

// From Metal Gear Solid Delta and Silent Hill 2 (Unreal Engine 5).
constexpr auto kZero = std::to_array<uint32_t>(
    {0xd7460000u, 0x04010c04u, 0x7e020280u, 0xe0102000u, 0x80000100u, 0xbf810000u});
constexpr auto kFromBuffer =
    std::to_array<uint32_t>({0xd7460000u, 0x04010c08u, 0xf4201a82u, 0xfa000000u, 0xbf8cc07fu,
                             0x7e02026au, 0xe0102000u, 0x80000100u, 0xbf810000u});
constexpr auto kFourWords = std::to_array<uint32_t>(
    {0xd7460004u, 0x04010c08u, 0xf4280302u, 0xfa000000u, 0xbf8cc07fu, 0x7e00020cu, 0x7e02020du,
     0x7e04020eu, 0x7e06020fu, 0xe01c2000u, 0x80000004u, 0xbf810000u});
constexpr auto kFirstAndLimit =
    std::to_array<uint32_t>({0x8f6a8608u, 0xf42c0202u, 0xfa000010u, 0xbf8cc07fu, 0xd76d0000u,
                             0x0400d408u, 0x7da8000cu, 0xbf880006u, 0xf4201a82u, 0xfa000000u,
                             0xbf8cc07fu, 0x7e02026au, 0xe0102000u, 0x80000100u, 0xbf810000u});
constexpr auto kCopy = std::to_array<uint32_t>(
    {0xd7460008u, 0x04010e08u, 0x8f6a8708u, 0xd76d0009u, 0x0401806au, 0xe00c2000u, 0x80000008u,
     0xe00c2000u, 0x80000409u, 0xbf8c3f71u, 0xe01c2000u, 0x80010008u, 0xbf8c3f70u, 0xe01c2000u,
     0x80010409u, 0xbf810000u});

Words copy_of(std::span<const uint32_t> code) {
    return {code.begin(), code.end()};
}

std::optional<ConstantStore> classify(std::span<const uint32_t> code) {
    std::vector<Rdna2Inst> program;
    rdna2_walk(code.data(), code.size(), program);
    return constant_store(program);
}

class ConstantStores : public testing::Test {
protected:
    static uint64_t address(const void* p) { return reinterpret_cast<uintptr_t>(p); }
    static void put(Words& sgprs, const void* p, uint32_t stride, uint32_t records, uint32_t w3) {
        sgprs.push_back(static_cast<uint32_t>(address(p)));
        sgprs.push_back(static_cast<uint32_t>(address(p) >> 32) | stride << 16);
        sgprs.push_back(records);
        sgprs.push_back(w3);
    }
    std::optional<GuestFill> fill(std::span<const uint32_t> code, const Words& sgprs,
                                  uint32_t groups, uint32_t threads = 0) const {
        const auto store = classify(code);
        return store ? guest_fill(*store, sgprs, groups, threads) : std::nullopt;
    }
    static constexpr uint32_t kUint = 0x14204, kUint4 = 0x4bfac, kUnorm8 = 0x1204;
    alignas(64) std::array<uint32_t, 1024> target{};
    alignas(64) std::array<uint32_t, 16> constants{};
};

TEST_F(ConstantStores, AProgramWithAConstant) {
    Words sgprs;
    put(sgprs, target.data(), 4, 1024, kUint);
    const GuestFill all = fill(kZero, sgprs, 3).value_or(GuestFill{});
    EXPECT_EQ(all.address, address(target.data()));
    EXPECT_EQ(all.bytes, 3u * 64 * 4);
    EXPECT_EQ(all.word, 0u);
    EXPECT_EQ(fill(kZero, sgprs, 3, 130).value_or(GuestFill{}).bytes, 130u * 4)
        << "the last group is not full";
    EXPECT_EQ(fill(kZero, sgprs, 100).value_or(GuestFill{}).bytes, 4096u)
        << "stores behind the end are dropped";
}

TEST_F(ConstantStores, OnlyADescriptorThatKeepsTheBits) {
    Words sgprs;
    put(sgprs, target.data(), 4, 1024, kUnorm8);
    EXPECT_FALSE(fill(kZero, sgprs, 1));
    sgprs.clear();
    put(sgprs, target.data(), 8, 512, kUint);
    EXPECT_FALSE(fill(kZero, sgprs, 1)) << "every other dword keeps its value";
    sgprs.clear();
    put(sgprs, target.data(), 4, 1024, kUint | 1u << 23);
    EXPECT_FALSE(fill(kZero, sgprs, 1)) << "ADD_TID";
    sgprs.clear();
    put(sgprs, target.data(), 4, 1024, kUint);
    sgprs.push_back(0);
    EXPECT_FALSE(fill(kZero, sgprs, 1)) << "s4 is not the workgroup's number here";
}

TEST_F(ConstantStores, AValueFromAConstantBuffer) {
    constants = {0x40404040u, 0x40404040u, 0x40404040u, 0x40404040u};
    Words sgprs;
    put(sgprs, target.data(), 4, 1024, kUint);
    put(sgprs, constants.data(), 16, 1, 0x4dfac);
    EXPECT_EQ(fill(kFromBuffer, sgprs, 1).value_or(GuestFill{}).word, 0x40404040u);

    sgprs.clear();
    put(sgprs, target.data(), 16, 256, kUint4);
    put(sgprs, constants.data(), 16, 1, 0x4dfac);
    EXPECT_EQ(fill(kFourWords, sgprs, 1).value_or(GuestFill{}).bytes, 1024u);
    constants[2] = 1;
    EXPECT_FALSE(fill(kFourWords, sgprs, 1)) << "the words differ";
}

TEST_F(ConstantStores, APartOfTheBuffer) {
    constants = {7, 0, 0, 0, 100, 0, 0, 0, 150};   // value, first, limit
    Words sgprs;
    put(sgprs, target.data(), 4, 1024, kUint);
    put(sgprs, constants.data(), 16, 4, 0x4dfac);
    const auto some = fill(kFirstAndLimit, sgprs, 2);
    if (!some) FAIL() << "not recognised";
    EXPECT_EQ(some->address, address(&target[100]));
    EXPECT_EQ(some->bytes, 50u * 4);
    EXPECT_EQ(some->word, 7u);
    constants[8] = 90;
    EXPECT_FALSE(fill(kFirstAndLimit, sgprs, 2)) << "no thread stores";
}

TEST_F(ConstantStores, ProgramsThatDoSomethingElse) {
    EXPECT_FALSE(classify(kCopy));
    Words changed = copy_of(kZero);
    changed[1] = 0x04010e04u;   // workgroup << 7: every other 64 records
    EXPECT_FALSE(classify(changed));
    changed = copy_of(kZero);
    changed[2] = 0x7e020300u;   // v1 = v0: the thread's number
    EXPECT_FALSE(classify(changed));
    changed = copy_of(kZero);
    changed[3] = 0xe0102004u;   // an offset
    EXPECT_FALSE(classify(changed));
    changed = copy_of(kFirstAndLimit);
    changed[7] = 0xbf880005u;   // jumps to the store
    EXPECT_FALSE(classify(changed));
}

class KnownFills : public testing::Test {
protected:
    void SetUp() override {
        prosper::host::set_gpu_completion_word(&done);
        prosper::host::note_gpu_work_submitted(1);
        prosper::host::add_pending_gpu_write(at(0), 4096, 1);
        notify_guest_gpu_write(at(0), 4096);
        note_known_fill(at(0), 4096, 0x40404040u);
    }
    void TearDown() override {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): nothing else runs
        unsetenv("PROSPER_NO_KNOWN_FILLS");
        done = 9;
        prosper::host::drop_pending_gpu_writes(9);
        prosper::host::set_gpu_completion_word(nullptr);
    }
    static uint64_t at(size_t byte) { return reinterpret_cast<uintptr_t>(memory.data()) + byte; }
    alignas(4096) static inline std::array<uint8_t, 8192> memory{};
    std::atomic<uint32_t> done{0};
};

TEST_F(KnownFills, TheValueIsKnownUntilItIsInMemory) {
    EXPECT_EQ(known_fill(at(0), 4096), 0x40404040u);
    EXPECT_EQ(known_fill(at(1024), 256), 0x40404040u);
    EXPECT_FALSE(known_fill(at(1022), 256)) << "the value would be rotated";
    EXPECT_FALSE(known_fill(at(2048), 4096)) << "half of it is something else";
    const uint8_t* bytes = guest_bytes_after_gpu(at(0), 4096);   // hangs for 12 s if it waits
    ASSERT_NE(bytes, memory.data());
    EXPECT_EQ(bytes[0], 0x40);
    EXPECT_EQ(bytes[4095], 0x40);
    done = 1;
    EXPECT_FALSE(known_fill(at(0), 4096));
    EXPECT_EQ(guest_bytes_after_gpu(at(0), 4096), memory.data());
}

TEST_F(KnownFills, ALaterWriteEndsIt) {
    notify_guest_gpu_write(at(512), 16);
    EXPECT_FALSE(known_fill(at(0), 4096));
    EXPECT_TRUE(known_fill(at(0), 512));
    prosper::host::note_gpu_work_submitted(2);
    prosper::host::add_pending_gpu_write(at(0), 16,
                                         2);   // through another view: not announced here
    EXPECT_FALSE(known_fill(at(0), 512));
}

TEST_F(KnownFills, ItIsNotUsedWhenSwitchedOff) {
    EXPECT_TRUE(known_fill(at(0), 4096));
    // NOLINTNEXTLINE(concurrency-mt-unsafe): nothing else runs
    setenv("PROSPER_NO_KNOWN_FILLS", "1", 1);
    EXPECT_FALSE(known_fill(at(0), 4096));
}
}   // namespace
