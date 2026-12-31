#pragma once
// Which submitted GPU work uses which guest memory where it is (ADR 0033), so that a CPU store waits
// for that work and for nothing else. docs/gpu/DEFERRED_GUEST_RESULTS.md has who asks.
//
// Memory is marked when somebody binds it, and the work that does so is recorded and submitted later,
// under a number not known yet. Marks therefore carry an epoch. settle() ends the epoch at a point
// where nothing is recorded and not submitted: the newest number then covers all its marks.
#include "host/memory/direct_memory_export.hpp"

#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace prosper::gpu {

class InPlaceUse {
public:
    // The GPU will read or write these runs. Physical memory counts, not the address: it may be
    // mapped twice.
    void note(std::span<const host::DirectMemoryRun> runs);
    bool has_open_marks() const { return open_marks_.load(std::memory_order_relaxed); }
    // Everything noted so far is submitted, as work up to `submitted`.
    void settle(uint64_t submitted);

    // The newest work that uses any of these runs, 0 when none does any more. Empty when some use of
    // them is not settled.
    std::optional<uint64_t> newest(std::span<const host::DirectMemoryRun> runs);

    void set_epoch_for_test(uint32_t epoch);

private:
    static constexpr uint32_t kPageShift = 12;
    static constexpr uint64_t kLargeBytes = 4ull << 20;   // kept as a range, not by page
    static constexpr size_t kMostLarge = 256;
    struct Large {
        uint64_t phys, bytes;
        uint32_t epoch;
    };
    void note_large(uint64_t phys, uint64_t bytes);
    void start_over();

    std::mutex mutex_;
    std::atomic<bool> open_marks_{false};
    uint32_t epoch_ = 1;   // the open one; 0 marks nothing
    std::vector<uint32_t> pages_;   // the newest epoch that used each page
    std::vector<Large> large_;
    uint32_t all_ = 0;   // the newest epoch that may have used any memory
    uint32_t first_ = 1;   // the oldest settled epoch whose work may still run
    std::deque<uint64_t> numbers_;   // of the epochs first_ .. epoch_ - 1
};

InPlaceUse& in_place_use();

// The runs of physical memory behind [addr, addr+bytes); empty when part of it is something else.
std::vector<host::DirectMemoryRun> direct_memory_behind(uint64_t addr, uint64_t bytes);

}   // namespace prosper::gpu
