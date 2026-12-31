#include "host/memory/gpu_completion.hpp"
#include "host/platform/hidden_pages.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <thread>

namespace prosper::host {
namespace {

std::atomic<const std::atomic<uint32_t>*> g_word{nullptr};
std::atomic<uint64_t> g_submitted{0};
std::atomic<uint64_t> g_last_value{0};   // of the word that was taken away
std::atomic<uint64_t> g_given_up{0};   // nobody waits any more for this one and those before it

std::atomic<int64_t> g_patience_ns{12'000'000'000};

struct Waits {
    std::atomic<uint64_t> count{0}, nanoseconds{0};
};
std::array<Waits, static_cast<size_t>(GpuCompletionReader::kCount)> g_waits;

// Written by the submit thread, read by any. A reader that runs beside a change is not ordered
// against the dispatch at all, and gets what the console would give it: either bytes.
struct Range {
    std::atomic<uint64_t> begin{0}, end{0}, number{0};
};
std::array<Range, 256> g_ranges;

}   // namespace

std::atomic<uint32_t> g_pending_gpu_writes{0};

void set_gpu_completion_word(const std::atomic<uint32_t>* word) {
    g_submitted.store(0, std::memory_order_relaxed);   // a new word counts from the start
    g_given_up.store(0, std::memory_order_relaxed);
    if (const auto* before = g_word.load(std::memory_order_acquire))
        g_last_value.store(before->load(std::memory_order_acquire), std::memory_order_relaxed);
    g_word.store(word, std::memory_order_release);
}

uint64_t last_gpu_completion() {
    const auto* word = g_word.load(std::memory_order_acquire);
    return word ? word->load(std::memory_order_acquire)
                : g_last_value.load(std::memory_order_relaxed);
}

bool gpu_completion_reached(uint64_t number) {
    const auto* word = g_word.load(std::memory_order_acquire);
    return !number || !word || word->load(std::memory_order_acquire) >= number ||
           number <= g_given_up.load(std::memory_order_acquire);
}

void note_gpu_work_submitted(uint64_t number) {
    g_submitted.store(number, std::memory_order_release);
}
uint64_t submitted_gpu_work() {
    return g_submitted.load(std::memory_order_acquire);
}
void wait_for_submitted_gpu_work() {
    wait_for_gpu_completion(submitted_gpu_work(), GpuCompletionReader::Retire);
}

void note_gpu_completion_wait(GpuCompletionReader reader, uint64_t nanoseconds) {
    Waits& waits = g_waits[static_cast<size_t>(reader)];
    waits.count.fetch_add(1, std::memory_order_relaxed);
    waits.nanoseconds.fetch_add(nanoseconds, std::memory_order_relaxed);
}

void wait_for_gpu_completion(uint64_t number, GpuCompletionReader reader) {
    if (gpu_completion_reached(number)) return;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    bool announced = false;
    // Most dispatches take tens of microseconds; a sleep costs about fifty.
    while (!gpu_completion_reached(number)) {
        const auto waited = Clock::now() - start;
        if (waited > std::chrono::microseconds(50))
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        if (!announced && waited > std::chrono::seconds(2)) {
            announced = true;
            signal_safe_message(
                "[gpu-completion] waiting for more than 2 s for the GPU to finish its work\n");
        }
        // The thread that would notice a hung GPU may be this one, and a fault handler holds the
        // lock of the hidden pages, for which other threads wait 20 s (kFaultPatienceNs).
        if (waited > std::chrono::nanoseconds(g_patience_ns.load(std::memory_order_relaxed))) {
            // Nothing behind a dispatch that hangs will finish either.
            const uint64_t all = std::max(number, g_submitted.load(std::memory_order_acquire));
            uint64_t before = g_given_up.load(std::memory_order_relaxed);
            while (before < all && !g_given_up.compare_exchange_weak(before, all)) {}
            signal_safe_message("[gpu-completion] ERROR: the GPU did not finish in time; the "
                                "guest may now read memory that it had yet to write\n");
        }
    }
    note_gpu_completion_wait(
        reader,
        static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count()));
}

void gpu_work_never_ran(std::atomic<uint32_t>& word, uint32_t number) {
    wait_for_gpu_completion(uint64_t{number} - 1u, GpuCompletionReader::Retire);
    word.store(number, std::memory_order_release);
}

void give_up_on_gpu_completion() {
    g_given_up.store(UINT64_MAX, std::memory_order_release);
}

void set_gpu_completion_patience_for_test(std::chrono::nanoseconds patience) {
    g_patience_ns.store(patience.count(), std::memory_order_relaxed);
}

GpuCompletionWaits gpu_completion_waits(GpuCompletionReader reader) {
    const Waits& waits = g_waits[static_cast<size_t>(reader)];
    return {waits.count.load(std::memory_order_relaxed),
            waits.nanoseconds.load(std::memory_order_relaxed)};
}

bool add_pending_gpu_write(uint64_t addr, uint64_t bytes, uint64_t number) {
    if (!bytes || addr > UINT64_MAX - bytes) return false;
    const uint32_t count = g_pending_gpu_writes.load(std::memory_order_relaxed);
    uint32_t free = 0;
    while (free < count && g_ranges[free].number.load(std::memory_order_relaxed)) ++free;
    if (free == g_ranges.size()) return false;
    Range& range = g_ranges[free];
    range.begin.store(addr, std::memory_order_relaxed);
    range.end.store(addr + bytes, std::memory_order_relaxed);
    range.number.store(number, std::memory_order_release);
    if (free == count) g_pending_gpu_writes.store(count + 1, std::memory_order_release);
    return true;
}

void drop_pending_gpu_writes(uint64_t number) {
    // Entries stay where they are: a reader on another thread must not miss one that moves.
    uint32_t used = 0;
    const uint32_t count = g_pending_gpu_writes.load(std::memory_order_relaxed);
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t of = g_ranges[i].number.load(std::memory_order_relaxed);
        if (of > number)
            used = i + 1;
        else if (of)
            g_ranges[i].number.store(0, std::memory_order_relaxed);
    }
    g_pending_gpu_writes.store(used, std::memory_order_release);
}

uint64_t pending_gpu_write(uint64_t addr, uint64_t bytes) {
    const uint32_t count = g_pending_gpu_writes.load(std::memory_order_acquire);
    uint64_t newest = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const Range& range = g_ranges[i];
        const uint64_t number = range.number.load(std::memory_order_acquire);
        const uint64_t begin = range.begin.load(std::memory_order_relaxed);
        const uint64_t end = range.end.load(std::memory_order_relaxed);
        if (addr >= end || (addr < begin && begin - addr >= bytes)) continue;
        if (number > newest) newest = number;
    }
    return gpu_completion_reached(newest) ? 0 : newest;
}

void await_pending_gpu_writes_slow(uint64_t addr, uint64_t bytes) {
    if (const uint64_t newest = pending_gpu_write(addr, bytes))
        wait_for_gpu_completion(newest, GpuCompletionReader::GuestRead);
}

}   // namespace prosper::host
