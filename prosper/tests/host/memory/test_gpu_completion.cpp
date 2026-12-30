// Results of dispatches that still run (gpu_completion.hpp): whoever reads one waits for it, and
// nobody else does. A word in ordinary memory stands in for the one the GPU writes.
#include "host/memory/gpu_completion.hpp"

#include "gpu/execute/gpu_execute.hpp"
#include "host/memory/deferred_guest_result.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(_WIN32)
#include "fixtures/deferred_result_mapping.hpp"

namespace {
using namespace prosper::host;
using namespace std::chrono_literals;
constexpr uint64_t kPage = 0x1000, kSize = 64 * kPage;

class GpuCompletion : public testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(mapping_.ok());
        set_gpu_completion_word(&word_);
    }
    void TearDown() override {
        word_ = UINT32_MAX;
        bring_all_guest_results_home();
        drop_pending_gpu_writes(UINT32_MAX);
        set_gpu_completion_word(nullptr);
    }
    uint64_t addr(uint64_t page) const {
        return reinterpret_cast<uint64_t>(mapping_.view(0)) + page * kPage;
    }
    // Pages 16..31 are the result of dispatch 5, which has not written it yet.
    std::shared_ptr<std::vector<uint8_t>> keep_a_running_result() {
        auto bytes = std::make_shared<std::vector<uint8_t>>(16 * kPage, uint8_t{1});
        EXPECT_NE(defer_guest_result({.addr = addr(16),
                                      .bytes = bytes->size(),
                                      .source = bytes->data(),
                                      .owner = bytes,
                                      .owner_bytes = bytes->size(),
                                      .ready = 5}),
                  0u);
        return bytes;
    }
    // Runs `read` while the dispatch finishes a little later, and says whether it waited for that.
    template <class Read>
    bool waits(std::vector<uint8_t>* result, Read&& read) {
        std::atomic<bool> finished{false};
        std::thread gpu([&] {
            std::this_thread::sleep_for(20ms);
            if (result) std::fill(result->begin(), result->end(), uint8_t{7});
            finished = true;
            word_ = 5;
        });
        read();
        const bool waited = finished;
        gpu.join();
        return waited;
    }

    std::atomic<uint32_t> word_{4};
    prosper::test::DeferredResultMapping mapping_{kSize};
};

TEST_F(GpuCompletion, AGuestReadOfARunningResultWaitsForItsBytes) {
    const auto result = keep_a_running_result();
    uint8_t seen = 0;
    EXPECT_TRUE(
        waits(result.get(), [&] { seen = *reinterpret_cast<volatile const uint8_t*>(addr(20)); }));
    EXPECT_EQ(seen, 7);
}

TEST_F(GpuCompletion, LookingAResultUpDoesNotWaitAndReadingItDoes) {
    const auto result = keep_a_running_result();
    GuestResultView view;
    ASSERT_TRUE(find_deferred_guest_result(addr(16), 16 * kPage, view));
    EXPECT_EQ(view.ready, 5u);
    EXPECT_TRUE(waits(result.get(), [&] { view.wait(); }));
    EXPECT_EQ(view.bytes[0], 7);
}

TEST_F(GpuCompletion, AnOldResultIsNotWaitedFor) {
    const auto result = keep_a_running_result();
    word_ = 5;
    EXPECT_EQ(*reinterpret_cast<volatile const uint8_t*>(addr(20)), 1);
}

TEST_F(GpuCompletion, ReadingMemoryThatADispatchWritesInPlaceWaits) {
    ASSERT_TRUE(add_pending_gpu_write(addr(8), 2 * kPage, 5));
    EXPECT_TRUE(
        waits(nullptr, [&] { EXPECT_TRUE(prosper::gpu::guest_readable(addr(9) + kPage - 4, 8)); }));
}

TEST_F(GpuCompletion, ItsNeighboursAreReadAtOnce) {
    ASSERT_TRUE(add_pending_gpu_write(addr(8), 2 * kPage, 5));
    EXPECT_FALSE(waits(nullptr, [&] {
        EXPECT_TRUE(prosper::gpu::guest_readable(addr(7), kPage));
        EXPECT_TRUE(prosper::gpu::guest_readable(addr(10), kPage));
    }));
}

TEST_F(GpuCompletion, AskingForTheGpuDoesNotWait) {
    ASSERT_TRUE(add_pending_gpu_write(addr(8), 2 * kPage, 5));
    EXPECT_FALSE(waits(nullptr, [&] {
        EXPECT_TRUE(prosper::gpu::guest_mapped_readable(addr(8), kPage));
        EXPECT_EQ(pending_gpu_write(addr(8), kPage), 5u);
        EXPECT_EQ(pending_gpu_write(addr(10), kPage), 0u);
    }));
    EXPECT_EQ(pending_gpu_write(addr(8), kPage), 0u) << "it is complete now";
}

TEST_F(GpuCompletion, OnlyFinishedWritesAreForgotten) {
    ASSERT_TRUE(add_pending_gpu_write(addr(1), kPage, 4));
    ASSERT_TRUE(add_pending_gpu_write(addr(2), kPage, 5));
    drop_pending_gpu_writes(4);
    EXPECT_EQ(pending_gpu_write(addr(1), kPage), 0u);
    EXPECT_EQ(pending_gpu_write(addr(2), kPage), 5u);
    EXPECT_TRUE(waits(nullptr, [&] { EXPECT_TRUE(prosper::gpu::guest_readable(addr(2), 4)); }));
    drop_pending_gpu_writes(5);
    EXPECT_EQ(g_pending_gpu_writes.load(), 0u) << "the list is empty again";
}

TEST_F(GpuCompletion, WhoeverWaitsForAHungGpuGoesOn) {
    ASSERT_TRUE(add_pending_gpu_write(addr(2), kPage, 5));
    note_gpu_work_submitted(7);
    set_gpu_completion_patience_for_test(30ms);
    EXPECT_TRUE(prosper::gpu::guest_readable(addr(2), 4)) << "returns although nobody writes 5";
    set_gpu_completion_patience_for_test(12s);
    EXPECT_TRUE(gpu_completion_reached(7)) << "nor for what is behind it";
    EXPECT_FALSE(gpu_completion_reached(8));
}

TEST(GpuCompletionWord, ItsLastNumberSurvivesTheLossOfTheGpu) {
    std::atomic<uint32_t> word{17};
    set_gpu_completion_word(&word);
    EXPECT_EQ(last_gpu_completion(), 17u);
    set_gpu_completion_word(nullptr);
    word = 18;
    EXPECT_EQ(last_gpu_completion(), 17u);
}

TEST_F(GpuCompletion, DestroyingWaitsForEverythingSubmitted) {
    note_gpu_work_submitted(5);
    EXPECT_TRUE(waits(nullptr, [] { wait_for_submitted_gpu_work(); }));
}

// Copied by the GPU ahead of a dispatch that works on the pages. The fixture plays the GPU: it
// writes the pages through the other view of the memory once they are open.
class HomeByGpu : public GpuCompletion {
protected:
    void SetUp() override {
        GpuCompletion::SetUp();
        ASSERT_NE(defer_guest_result({.addr = addr(16),
                                      .bytes = result_->size(),
                                      .source = result_->data(),
                                      .owner = result_,
                                      .owner_bytes = result_->size(),
                                      .gpu_handle = handle_}),
                  0u);
    }
    uint32_t take(uint64_t page, uint64_t pages, bool written) {
        copies_ = {};
        const GuestPagesInPlace range{addr(page), pages * kPage, written};
        const uint32_t count = plan_guest_results_home(range, copies_);
        EXPECT_TRUE(promise_guest_results_home({&range, 1}, std::span(copies_).first(count), 5));
        return count;
    }
    bool found(uint64_t page, uint64_t pages) const {
        GuestResultView view;
        return find_deferred_guest_result(addr(page), pages * kPage, view);
    }
    uint64_t handle_ = 77;
    std::shared_ptr<std::vector<uint8_t>> result_ =
        std::make_shared<std::vector<uint8_t>>(16 * kPage, uint8_t{1});
    std::array<GuestResultHomeCopy, 4> copies_;
};

TEST_F(HomeByGpu, ItIsToldWhatToCopyOnce) {
    ASSERT_EQ(take(10, 10, false), 1u);
    EXPECT_EQ(copies_[0].addr, addr(16));
    EXPECT_EQ(copies_[0].bytes, 4 * kPage);
    EXPECT_EQ(copies_[0].gpu_handle, 77u);
    EXPECT_EQ(copies_[0].gpu_offset, 0u);
    EXPECT_EQ(copies_[0].owner, result_);
    ASSERT_EQ(take(18, 6, false), 1u) << "only the part that is not there yet";
    EXPECT_EQ(copies_[0].addr, addr(20));
    EXPECT_EQ(copies_[0].bytes, 4 * kPage);
    EXPECT_EQ(copies_[0].gpu_offset, 4 * kPage);
}

TEST_F(HomeByGpu, AReaderWaitsForTheDispatchAndSeesTheMemory) {
    ASSERT_EQ(take(16, 4, true), 1u);
    uint8_t seen = 0;
    EXPECT_TRUE(
        waits(nullptr, [&] { seen = *reinterpret_cast<volatile const uint8_t*>(addr(17)); }));
    EXPECT_EQ(seen, 0) << "the kept bytes must not cover what the GPU wrote there";
    EXPECT_FALSE(
        waits(nullptr, [&] { seen = *reinterpret_cast<volatile const uint8_t*>(addr(25)); }));
    EXPECT_EQ(seen, 1) << "a page the GPU did not copy comes from the kept bytes";
}

TEST_F(HomeByGpu, AResultThatWasOnlyReadIsStillThatResult) {
    ASSERT_EQ(take(16, 16, false), 1u);
    EXPECT_TRUE(found(16, 16));
    EXPECT_EQ(take(16, 16, true), 0u) << "copied already";
    EXPECT_FALSE(found(16, 16)) << "changed by a dispatch since";
}

TEST_F(HomeByGpu, WhatDoesNotFitIsBroughtHome) {
    EXPECT_EQ(plan_guest_results_home({addr(16), 16 * kPage, true}, {}), 0u);
    EXPECT_FALSE(waits(
        nullptr, [&] { EXPECT_EQ(*reinterpret_cast<volatile const uint8_t*>(addr(17)), 1); }));
}

TEST_F(HomeByGpu, NobodyWaitsBeforeTheCopiesArePromised) {
    const GuestPagesInPlace range{addr(16), 16 * kPage, true};
    const uint32_t count = plan_guest_results_home(range, copies_);
    ASSERT_EQ(count, 1u);
    EXPECT_FALSE(waits(
        nullptr, [&] { EXPECT_EQ(*reinterpret_cast<volatile const uint8_t*>(addr(17)), 1); }));
    EXPECT_FALSE(promise_guest_results_home({&range, 1}, std::span(copies_).first(count), 5))
        << "the guest may have written to page 17 since, and the copy would undo that";
    EXPECT_EQ(plan_guest_results_home(range, copies_), 0u) << "the fault brought all 16 home";
}

TEST_F(HomeByGpu, AResultThatArrivesAfterThePlanMakesItOld) {
    const GuestPagesInPlace range{addr(16), 32 * kPage, false};
    const uint32_t count = plan_guest_results_home(range, copies_);
    ASSERT_NE(defer_guest_result({.addr = addr(32),
                                  .bytes = 16 * kPage,
                                  .source = result_->data(),
                                  .owner = result_,
                                  .owner_bytes = result_->size()}),
              0u);
    EXPECT_FALSE(promise_guest_results_home({&range, 1}, std::span(copies_).first(count), 5));
    EXPECT_FALSE(waits(nullptr, [&] {
        EXPECT_EQ(*reinterpret_cast<volatile const uint8_t*>(addr(17)), 1);
    })) << "nothing was promised";
}

TEST_F(HomeByGpu, AfterAFailedSubmitTheCpuKeepsThePromise) {
    ASSERT_EQ(take(16, 16, true), 1u);
    std::thread submit([&] {
        std::this_thread::sleep_for(20ms);
        put_guest_results_home(std::span(copies_).first(1));
        word_ = 5;
    });
    EXPECT_EQ(*reinterpret_cast<volatile const uint8_t*>(addr(17)), 1)
        << "a reader that waited meanwhile finds the kept bytes";
    submit.join();
}

TEST_F(HomeByGpu, MemoryIsNotReusedUnderACopy) {
    ASSERT_EQ(take(16, 16, true), 1u);
    EXPECT_TRUE(waits(nullptr, [&] { drop_deferred_guest_bytes(addr(16), 16 * kPage); }));
}

TEST_F(HomeByGpu, ANewResultInItsPlaceIsKeptAgain) {
    ASSERT_EQ(take(16, 16, true), 1u);
    const auto next = std::make_shared<std::vector<uint8_t>>(16 * kPage, uint8_t{9});
    ASSERT_NE(defer_guest_result({.addr = addr(16),
                                  .bytes = next->size(),
                                  .source = next->data(),
                                  .owner = next,
                                  .owner_bytes = next->size()}),
              0u);
    EXPECT_TRUE(found(16, 16));
    EXPECT_EQ(*reinterpret_cast<volatile const uint8_t*>(addr(17)), 9);
}

TEST_F(GpuCompletion, NobodyWaitsForALostDevice) {
    ASSERT_TRUE(add_pending_gpu_write(addr(2), kPage, 5));
    set_gpu_completion_word(nullptr);
    EXPECT_TRUE(prosper::gpu::guest_readable(addr(2), 4));
}

TEST_F(GpuCompletion, AFullListSaysSo) {
    uint32_t added = 0;
    while (added < 10000 && add_pending_gpu_write(addr(3), 4, 5)) ++added;
    EXPECT_GT(added, 16u);
    EXPECT_LT(added, 10000u);
}

}   // namespace
#endif
