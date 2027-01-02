// A guest thread that waits for no time at all, again and again.
//
// Wwise's audio thread computes the timeout of its event-flag wait as frames / 48000 * 250000 in whole
// numbers, which is 0 us. A wait that returns at once then makes it ask over a million times a second,
// with a whole host core and the audio lock kept busy. So once a thread has done that for a while, its
// empty waits last a moment: they still end early when what they wait for happens.
// CONFIDENCE: MED that the console does not return at once either; a wait may always last longer.
#pragma once

#include <chrono>
#include <cstdint>
#include <utility>

namespace prosper {
class EmptyWaitSpin {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr uint32_t kPauseUs = 100;
    static constexpr uint32_t kInARow = 64;
    // With more time than this between two waits, the thread does something else as well.
    static constexpr std::chrono::microseconds kGap{50};

    // How long a wait of `usec` for `what` that begins now lasts. One who looks at many things in turn
    // does not wait.
    uint32_t lasts(uint64_t what, uint32_t usec, Clock::time_point now) {
        if (usec || std::exchange(what_, what) != what || now - last_end_ > kGap) in_a_row_ = 0;
        return usec || in_a_row_ < kInARow ? usec : kPauseUs;
    }
    // True once: this is where the pauses begin.
    bool ended(bool timed_out, Clock::time_point now) {
        last_end_ = now;
        if (!timed_out) {
            in_a_row_ = 0;
            return false;
        }
        if (in_a_row_ < kInARow) ++in_a_row_;
        return in_a_row_ == kInARow && !std::exchange(told_, true);
    }

private:
    Clock::time_point last_end_{};
    uint64_t what_ = 0;
    uint32_t in_a_row_ = 0;
    bool told_ = false;
};
}   // namespace prosper
