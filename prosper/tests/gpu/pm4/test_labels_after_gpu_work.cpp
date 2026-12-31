// A queued completion write lands when the GPU has done the work before it, also while a later submit
// runs (#3948). The GPU is a word that the test counts up. No Vulkan.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/pm4/command_processor.hpp"
#include "gpu/pm4/pending_memory_queue.hpp"
#include "gpu/pm4/pending_write_snapshot.hpp"
#include "host/memory/gpu_completion.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <thread>
#include <utility>
#include <vector>

using namespace prosper;
using namespace prosper::gpu;

namespace {

uint32_t packet_header(uint32_t length, uint32_t reg) {
    return 0xC0000000u | (((length - 2u) & 0x3fffu) << 16u) | (IT_NOP << 8u) |
           ((reg & (R_NUM - 1u)) << 2u);
}

class LabelsAfterGpuWork : public testing::Test {
protected:
    void SetUp() override {
        prosper_gpu_drain_completion_writes();
        host::set_gpu_completion_word(&word_);
    }
    void TearDown() override {
        word_ = UINT32_MAX;
        prosper_gpu_drain_completion_writes();
        host::set_gpu_completion_word(nullptr);
    }
    void release(std::atomic<uint64_t>& label, uint64_t value) {
        const auto address = reinterpret_cast<uint64_t>(&label);
        const uint32_t packet[] = {packet_header(7, R_RELEASE_MEM),
                                   static_cast<uint32_t>(address),
                                   static_cast<uint32_t>(address >> 32),
                                   2,
                                   static_cast<uint32_t>(value),
                                   static_cast<uint32_t>(value >> 32),
                                   0x04};
        ASSERT_EQ(run_command_buffer(packet, std::size(packet), state_), 1u);
    }
    void write(void* target, std::vector<uint32_t> words) {
        const auto address = reinterpret_cast<uint64_t>(target);
        std::vector<uint32_t> packet{
            packet_header(static_cast<uint32_t>(words.size()) + 5u, R_WRITE_DATA), 0u,
            static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32u),
            static_cast<uint32_t>(words.size())};
        packet.insert(packet.end(), words.begin(), words.end());
        ASSERT_EQ(run_command_buffer(packet.data(), packet.size(), state_), 1u);
        prosper_gpu_drain_renderer_writes();
    }
    static bool becomes(const std::atomic<uint64_t>& label, uint64_t value) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (label != value && std::chrono::steady_clock::now() < until)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return label == value;
    }
    static void give_it_time() { std::this_thread::sleep_for(std::chrono::milliseconds(60)); }

    std::atomic<uint32_t> word_{0};
    GpuState state_;
};

TEST_F(LabelsAfterGpuWork, LandsWhenTheGpuGetsThere) {
    alignas(8) std::atomic<uint64_t> label{0};
    prosper_gpu_submit_scope_begin();
    release(label, 7);   // queued before the work of its submit is given to the GPU
    host::note_gpu_work_submitted(1);
    host::note_gpu_work_submitted(2);
    prosper_gpu_submit_scope_end();
    word_ = 1;
    give_it_time();
    EXPECT_EQ(label, 0u);
    word_ = 2;
    EXPECT_TRUE(becomes(label, 7));
}

TEST_F(LabelsAfterGpuWork, TheNextSubmitDoesNotWaitAndHidesOnlyItsOwn) {
    alignas(8) std::atomic<uint64_t> first{0}, second{0};
    prosper_gpu_submit_scope_begin();
    release(first, 1);
    host::note_gpu_work_submitted(1);
    prosper_gpu_submit_scope_end();

    prosper_gpu_submit_scope_begin();   // would hang here if it waited for the GPU
    release(second, 2);
    EXPECT_EQ(first, 0u);
    word_ = 1;
    EXPECT_TRUE(becomes(first, 1)) << "a label of finished work waits for a later submit";
    give_it_time();
    EXPECT_EQ(second, 0u) << "a submit's own label is visible before it has returned";
    prosper_gpu_submit_scope_end();
    EXPECT_TRUE(becomes(second, 2));
}

TEST_F(LabelsAfterGpuWork, TheDrainWaitsForWorkWithoutAnyLabel) {
    prosper_gpu_submit_scope_begin();
    host::note_gpu_work_submitted(1);
    prosper_gpu_submit_scope_end();
    std::atomic<bool> drained{false};
    std::thread event([&] {
        prosper_gpu_drain_completion_writes();
        drained = true;
    });
    give_it_time();
    EXPECT_FALSE(drained);
    word_ = 1;
    event.join();
    EXPECT_TRUE(drained);
}

TEST_F(LabelsAfterGpuWork, LabelsThatLandAreNoReasonToFinishAllGpuWork) {
    static std::atomic<int> finished;
    finished = 0;
    set_deferred_graphics_retirer([] { ++finished; });
    word_ = UINT32_MAX;   // every label may land at once, on the other thread
    alignas(8) std::atomic<uint64_t> label{0};
    for (uint64_t submit = 1; submit <= 300; ++submit) {
        prosper_gpu_submit_scope_begin();
        for (int i = 0; i < 20; ++i) release(label, submit);
        prosper_gpu_submit_scope_end();
        for (int i = 0; i < 50; ++i) prosper_gpu_drain_renderer_writes();   // there are none
    }
    EXPECT_EQ(finished, 0);
    prosper_gpu_drain_completion_writes();
    set_deferred_graphics_retirer(nullptr);
    EXPECT_EQ(label, 300u);
}

TEST_F(LabelsAfterGpuWork, OnlyAWriteThatLandsNowFinishesAllGpuWork) {
    static std::atomic<int> finished;
    finished = 0;
    set_deferred_graphics_retirer([] { ++finished; });
    alignas(8) std::atomic<uint64_t> label{5};
    alignas(8) uint32_t upload[4] = {1, 1, 1, 1};
    prosper_gpu_submit_scope_begin();
    release(label, 7);
    write(&label, {9, 0});   // stays behind the label
    write(&label, {8});
    EXPECT_EQ(finished, 0);
    alignas(8) std::atomic<uint64_t> next{5};
    {   // cleared and set by one command buffer, as Kena does it
        const auto at = reinterpret_cast<uint64_t>(&next);
        const auto low = static_cast<uint32_t>(at), high = static_cast<uint32_t>(at >> 32u);
        const uint32_t both[] = {packet_header(7, R_WRITE_DATA),  0,   low,  high, 2, 0, 0,
                                 packet_header(7, R_RELEASE_MEM), low, high, 2,    1, 0, 0x04};
        ASSERT_EQ(run_command_buffer(both, std::size(both), state_), 2u);
        prosper_gpu_drain_renderer_writes();
    }
    EXPECT_EQ(finished, 0);
    EXPECT_EQ(next, 5u);
    write(upload, {2, 3});
    EXPECT_EQ(finished, 1);
    EXPECT_EQ(upload[1], 3u);
    write(&label, {6});   // the label and what stands behind it are looked at once
    EXPECT_EQ(finished, 1);
    release(*reinterpret_cast<std::atomic<uint64_t>*>(&upload[2]), 4);
    write(&upload[1], {5, 5});   // half of it lies under a label
    EXPECT_EQ(finished, 2);
    EXPECT_EQ(upload[1], 5u);
    EXPECT_EQ(upload[2], 1u);
    EXPECT_EQ(label, 5u);
    prosper_gpu_submit_scope_end();
    prosper_gpu_drain_completion_writes();
    set_deferred_graphics_retirer(nullptr);
    EXPECT_EQ(label, 6u) << "in the order of the stream";
    EXPECT_EQ(next, 1u);
    EXPECT_EQ(upload[2], 5u);
    EXPECT_EQ(upload[3], 0u);
}

TEST_F(LabelsAfterGpuWork, WorkThatNeverRanDoesNotFinishWhatCameBeforeIt) {
    alignas(8) std::atomic<uint64_t> label{0};
    prosper_gpu_submit_scope_begin();
    release(label, 7);
    host::note_gpu_work_submitted(1);
    prosper_gpu_submit_scope_end();
    std::thread failed([&] { host::gpu_work_never_ran(word_, 2); });
    give_it_time();
    EXPECT_EQ(word_, 0u);
    EXPECT_EQ(label, 0u);
    word_ = 1;
    failed.join();
    EXPECT_EQ(word_, 2u);
    EXPECT_TRUE(becomes(label, 7));
}

PendingMemoryWrite queued(Pm4Command::Kind kind, uint64_t submit) {
    PendingMemoryWrite write;
    write.cmd.kind = kind;
    write.submit = submit;
    return write;
}

TEST(PendingFlip, LandsBehindItsOwnSubmitAndNotBehindLaterOnes) {
    using Kind = Pm4Command::Kind;
    PendingMemoryQueue queue;
    queue.push_back(queued(Kind::ReleaseMem, 1));
    queue.push_back(queued(Kind::Flip, 1));
    queue.push_back(queued(Kind::EventWrite, 1));   // the label behind the flip packet
    queue.push_back(queued(Kind::ReleaseMem, 2));
    queue.push_back(queued(Kind::Flip, 2));
    std::vector<std::pair<Kind, uint64_t>> order;
    while (!queue.empty()) {
        const Kind next = queue.front().cmd.kind;
        const auto write = queue.pop_front();
        EXPECT_EQ(write.cmd.kind, next);
        order.emplace_back(write.cmd.kind, write.submit);
    }
    const std::vector<std::pair<Kind, uint64_t>> expected{{Kind::ReleaseMem, 1},
                                                          {Kind::EventWrite, 1},
                                                          {Kind::Flip, 1},
                                                          {Kind::ReleaseMem, 2},
                                                          {Kind::Flip, 2}};
    EXPECT_EQ(order, expected);
}

}   // namespace
