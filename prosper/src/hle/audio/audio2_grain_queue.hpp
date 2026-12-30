// audio2_grain_queue.hpp: the grains of one AudioOut2 port between ContextAdvance and ContextPush.
//
// ContextAdvance ends the grain that the ports were given, and ContextPush hands the oldest ended
// grain to the device. Wwise does the two on different threads, and it ends as many grains as
// GetQueueLevel says are free, so an ended grain has to count and its samples have to wait.
#pragma once
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

namespace prosper {
// `Samples` is whatever a port keeps for a grain. Its memory goes round: `end` gives back the
// samples of a grain that was played.
template <class Samples>
class Audio2GrainQueue {
public:
    void end(uint64_t grain, Samples& samples) {
        ended_.push_back({grain, std::move(samples)});
        samples = Samples{};
        if (spare_.empty()) return;
        samples = std::move(spare_.back());
        spare_.pop_back();
    }
    // The samples that this port had for `grain`. False when it had none.
    bool take(uint64_t grain, Samples& samples) {
        while (!ended_.empty() && ended_.front().grain <= grain) {
            const bool found = ended_.front().grain == grain;
            if (found) std::swap(samples, ended_.front().samples);
            if (spare_.size() < 2) spare_.push_back(std::move(ended_.front().samples));
            ended_.pop_front();
            if (found) return true;
        }
        return false;
    }
    bool empty() const { return ended_.empty(); }

private:
    struct Ended {
        uint64_t grain;
        Samples samples;
    };
    std::deque<Ended> ended_;
    std::vector<Samples> spare_;
};

// How many grains of a context are ended and not yet pushed, and which one comes next.
struct Audio2EndedGrains {
    uint64_t next_ended = 0, next_pushed = 0;
    uint32_t count() const { return static_cast<uint32_t>(next_ended - next_pushed); }
    // `queued`: the grains that the device still has to play.
    bool room(uint32_t queued, uint32_t depth) const { return uint64_t{queued} + count() < depth; }
};
} // namespace prosper
