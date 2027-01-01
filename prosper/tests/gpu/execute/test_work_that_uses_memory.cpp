// A CPU store waits for the submitted work that uses the same memory, and for nothing else.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/memory/in_place_use.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "host/memory/gpu_completion.hpp"

#include <atomic>
#include <chrono>
#include <gtest/gtest.h>
#include <thread>

namespace {
using namespace prosper::gpu;

constexpr uint64_t kBytes = 0x10000;
std::atomic<int> g_finished_everything{0};

class WorkThatUsesMemory : public testing::Test {
protected:
    void SetUp() override {
        prosper::register_builtin_hle();
        ASSERT_EQ(call("sceKernelAllocateDirectMemory", 0, 0x200000000ull, kBytes, 0x10000, 0,
                       reinterpret_cast<uint64_t>(&physical)),
                  0u);
        for (uint64_t& address : guest)
            ASSERT_EQ(call("sceKernelMapDirectMemory", reinterpret_cast<uint64_t>(&address), kBytes,
                           2, 0, physical, 0x10000),
                      0u);
        prosper::host::set_gpu_completion_word(&word);
        set_numbered_graphics_leaver([] {});
        set_deferred_graphics_retirer([] { ++g_finished_everything; });
        g_finished_everything = 0;
    }
    void TearDown() override {
        set_numbered_graphics_leaver(nullptr);
        set_deferred_graphics_retirer(nullptr);
        prosper::host::set_gpu_completion_word(nullptr);
        for (const uint64_t address : guest) call("sceKernelMunmap", address, kBytes, 0, 0, 0, 0);
        call("sceKernelReleaseDirectMemory", physical, kBytes, 0, 0, 0, 0);
    }
    static uint64_t call(const char* name, uint64_t a, uint64_t b, uint64_t c, uint64_t d,
                         uint64_t e, uint64_t f) {
        return prosper::Hle::lookup(prosper::nid_hash(name))(a, b, c, d, e, f);
    }
    // Work `number` uses 4 KiB at `offset`, and is submitted.
    void submit_use(uint64_t offset, uint32_t number) {
        in_place_use().note(direct_memory_behind(guest[0] + offset, 0x1000));
        prosper::host::note_gpu_work_submitted(number);
        settle_in_place_use();
    }
    void store(uint64_t address) const {
        retire_work_that_uses(address, 4, RetireReason::ComputeFill);
    }

    uint64_t physical = 0;
    uint64_t guest[2]{};   // the same memory at two addresses
    std::atomic<uint32_t> word{0};
};

TEST_F(WorkThatUsesMemory, OtherWorkIsNotWaitedFor) {
    submit_use(0x4000, 1);
    store(guest[0] + 0x8000);   // hangs for 12 s if it waits
    EXPECT_EQ(word, 0u);
    EXPECT_EQ(g_finished_everything, 0);
}

TEST_F(WorkThatUsesMemory, ItsOwnWorkIsWaitedForAtEveryAddress) {
    submit_use(0x4000, 1);
    submit_use(0x8000, 2);
    std::thread gpu([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        word = 1;
    });
    store(guest[1] + 0x4ffc);
    EXPECT_EQ(word, 1u) << "it did not wait";
    EXPECT_EQ(g_finished_everything, 0);
    gpu.join();
}

TEST_F(WorkThatUsesMemory, EverythingIsFinishedWhenTheUseHasNoNumber) {
    in_place_use().note(direct_memory_behind(guest[0], 0x1000));
    store(guest[0] + 0x8000);
    EXPECT_EQ(g_finished_everything, 0);
    store(guest[0]);
    EXPECT_EQ(g_finished_everything, 1);
}

TEST_F(WorkThatUsesMemory, EverythingIsFinishedForMemoryThatIsNotDirect) {
    static uint32_t ours = 0;
    store(reinterpret_cast<uintptr_t>(&ours));
    EXPECT_EQ(g_finished_everything, 1);
}

// Without completion numbers nothing says when a use is over.
TEST_F(WorkThatUsesMemory, EverythingIsFinishedWithoutNumbers) {
    set_numbered_graphics_leaver(nullptr);
    store(guest[0] + 0x8000);
    EXPECT_EQ(g_finished_everything, 1);
}

TEST_F(WorkThatUsesMemory, ACopyWaitsForWhatUsesItsDestinationOrWritesItsSource) {
    constexpr uint32_t kMemory = 0x10303;
    submit_use(0x4000, 1);
    retire_work_before_copy(guest[0] + 0x8000, guest[0] + 0xc000, 256, kMemory);
    retire_work_before_copy(guest[0] + 0x4000, guest[0] + 0xc000, 256,
                            kMemory);   // only read there
    EXPECT_EQ(word, 0u);

    std::thread gpu([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        word = 1;
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        word = 2;
    });
    retire_work_before_copy(guest[0] + 0x8000, guest[1] + 0x4000, 256, kMemory);
    EXPECT_EQ(word, 1u) << "the GPU still used the destination";
    prosper::host::note_gpu_work_submitted(2);
    ASSERT_TRUE(prosper::host::add_pending_gpu_write(guest[0] + 0x8000, 256, 2));
    retire_work_before_copy(guest[0] + 0x8000, guest[0] + 0xc000, 256, kMemory);
    EXPECT_EQ(word, 2u) << "the GPU had not written the source";
    EXPECT_EQ(g_finished_everything, 0);
    gpu.join();
    prosper::host::drop_pending_gpu_writes(2);
}

TEST_F(WorkThatUsesMemory, ACopyOfTheSharedMemoryWaitsForEverything) {
    retire_work_before_copy(0x20, guest[0], 16, 0x10103);
    retire_work_before_copy(guest[0], 0x20, 16, 0x10301);
    EXPECT_EQ(g_finished_everything, 2);
}
}   // namespace
