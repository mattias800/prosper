// submit_scheduler.hpp -- which guest queue may run next.
//
// The PS5 runs its graphics queue and its async-compute queues side by side, and a title orders them
// with labels: one queue writes a label, another stops at a WAIT_REG_MEM until it reads the value.
// prosper runs one submit at a time, in the order the guest hands them over, so a wait is often
// reached before its writer was even submitted. This parks such a queue at the wait, runs the other
// queues, and takes the parked one up again as soon as its condition holds. A frame whose compute
// work belongs between two halves of a graphics submit is then executed in that order.
#pragma once
#include "gpu/pm4/command_processor.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <vector>

namespace prosper::gpu {

// PROSPER_NO_SUBMIT_PARKING=1 folds past an unsatisfied wait as before (guest-behaviour selector).
bool submit_parking_enabled();
// PROSPER_QUEUELOG=1: every packet that orders queues against each other, as it is folded, beside
// the scheduler's own park and resume lines. Shows who writes a label another queue waits for.
bool submit_queue_log_enabled();
void log_queue_packet(const Pm4Command& c);

// One guest submission, or what is left of it.
struct SubmitStream {
    uint64_t queue = 0;   // 0: graphics; anything else: that async-compute queue
    std::vector<CommandBuffer> rest;
    const char* entry = "";   // the driver entry point, for diagnostics
    bool explicit_lengths = true;
    bool started = false;   // a part of it has run
    bool rejected = false;   // a part of it could not be executed
    // Decided once, where its first draws run, and kept by every later part of it.
    std::optional<bool> sampled_in;   // PROSPER_RENDER_EVERY draws it
    std::optional<bool> publishes;   // PROSPER_PRESENT_EVERY shows its picture
    std::function<void()> held_picture;   // shows what an earlier part drew
};

class SubmitScheduler {
public:
    // Runs `stream.rest` until it ends or `pause` holds a wait. Called with the submit lock held.
    using RunPiece = std::function<void(SubmitStream& stream, WaitPause& pause)>;
    using WaitHolds = std::function<bool(const Pm4Command& wait)>;

    struct Limits {
        uint64_t idle_ms = 250;   // nothing at all ran for this long
        uint64_t parked_ms = 2000;   // this queue stood still although others ran
        int give_up_after = 3;   // this many timeouts in a row: do not park the queue ...
        uint64_t give_up_ms = 5000;   // ... for this long
    };

    SubmitScheduler(RunPiece run, WaitHolds holds)
        : SubmitScheduler(std::move(run), std::move(holds), Limits{}) {}
    SubmitScheduler(RunPiece run, WaitHolds holds, Limits limits)
        : run_(std::move(run)), holds_(std::move(holds)), limits_(limits) {}

    // Takes a submission, then runs everything that can run.
    void submit(SubmitStream stream, uint64_t now_ms);
    // Resumes what has become ready. Call it regularly while `parked()`: the CPU writes labels too.
    void poll(uint64_t now_ms);

    bool parked() const;
    uint64_t resumed() const { return resumed_; }
    uint64_t timeouts() const { return timeouts_; }

private:
    struct Queue {
        std::deque<SubmitStream> streams;   // in submission order; the first may be parked
        std::optional<Pm4Command> wait;   // what the first one stands at
        uint64_t parked_at_ms = 0;
        int timeouts_in_a_row = 0;
        uint64_t pass_until_ms = 0;   // its waits never came true; do not park it until then
    };
    bool run_queue(Queue& queue, uint64_t now_ms, bool pass_wait);
    void run_ready(uint64_t first, uint64_t now_ms);

    RunPiece run_;
    WaitHolds holds_;
    Limits limits_;
    std::map<uint64_t, Queue> queues_;
    uint64_t last_run_ms_ = 0;
    uint64_t resumed_ = 0;
    uint64_t timeouts_ = 0;
};

}   // namespace prosper::gpu
