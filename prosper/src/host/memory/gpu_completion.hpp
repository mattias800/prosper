#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

namespace prosper::host {

// How far the GPU has come with the dispatches that were submitted without waiting for them, for
// readers that must not call Vulkan: a page fault handler, a draw worker, an HLE thread.
//
// The last command of every dispatch writes its number into one word of host-visible memory, after
// a barrier that makes everything before it available to the host. The numbers grow with submission
// order on one queue, so a word that reached N says that dispatches 1..N are complete.
//
// The word and the ranges are changed by the submit thread only. Everything that waits here may run
// on any thread and in a signal handler: it reads memory and sleeps, takes no lock and allocates
// nothing.

// The word, or null when no dispatch is outstanding, or none will ever complete (device lost).
void set_gpu_completion_word(const std::atomic<uint32_t>* word);
bool gpu_completion_reached(uint64_t number);
// The newest number the GPU wrote, also after the word was taken away: a lost GPU's last sign.
uint64_t last_gpu_completion();

// The newest number that was given to the queue. If its submit fails, the caller completes the number
// itself (gpu_work_never_ran). The wait is for whoever destroys something that any dispatch may use.
void note_gpu_work_submitted(uint64_t number);
uint64_t submitted_gpu_work();
void wait_for_submitted_gpu_work();

// Who waited, for the summary: a wait that chaining did not save.
enum class GpuCompletionReader : uint8_t {
    GuestRead,   // prosper is about to read guest memory that a dispatch writes in place
    KeptResult,   // the bytes of a kept result, read by the CPU
    Home,   // a kept result goes home to guest memory
    Retire,   // an ordered operation whose effect the guest may see
    Label,   // a queued completion write, on the thread that lands it
    kCount
};
// Returns when the dispatch is complete, or when the word was taken away. Says so after 2 s and gives
// up after 12: a GPU that hangs must not hang the guest's threads as well.
void wait_for_gpu_completion(uint64_t number, GpuCompletionReader reader);
// `number` was taken, but its work was never given to the GPU. It counts as done after everything
// before it.
void gpu_work_never_ran(std::atomic<uint32_t>& word, uint32_t number);
// The queue is lost: nothing outstanding will complete, so nobody waits for it any more.
void give_up_on_gpu_completion();

struct GpuCompletionWaits {
    uint64_t count = 0, nanoseconds = 0;
};
void set_gpu_completion_patience_for_test(std::chrono::nanoseconds patience);
GpuCompletionWaits gpu_completion_waits(GpuCompletionReader reader);
void note_gpu_completion_wait(GpuCompletionReader reader, uint64_t nanoseconds);

// Guest memory that an outstanding dispatch writes in place. False: no room, the caller waits for
// the dispatch now.
bool add_pending_gpu_write(uint64_t addr, uint64_t bytes, uint64_t number);
// Every dispatch up to `number` is complete.
void drop_pending_gpu_writes(uint64_t number);
// The newest outstanding dispatch that writes in [addr, addr+bytes), 0 when there is none.
uint64_t pending_gpu_write(uint64_t addr, uint64_t bytes);
// Ahead of a read of [addr, addr+bytes) by prosper.
void await_pending_gpu_writes_slow(uint64_t addr, uint64_t bytes);
extern std::atomic<uint32_t> g_pending_gpu_writes;
inline void await_pending_gpu_writes(uint64_t addr, uint64_t bytes) {
    if (g_pending_gpu_writes.load(std::memory_order_acquire))
        await_pending_gpu_writes_slow(addr, bytes);
}

}   // namespace prosper::host
