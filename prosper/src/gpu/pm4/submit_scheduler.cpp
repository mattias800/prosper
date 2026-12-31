// submit_scheduler.cpp -- see submit_scheduler.hpp.
#include "gpu/pm4/submit_scheduler.hpp"

#include "diagnostics/env_cache.hpp"
#include "diagnostics/perf/submit_stages.hpp"

#include <algorithm>
#include <cstdio>

namespace prosper::gpu {

// NOLINTBEGIN(concurrency-mt-unsafe): read once, nothing sets them.
bool submit_parking_enabled() {
    return !PROSPER_ENV_ON("PROSPER_NO_SUBMIT_PARKING");
}

bool submit_queue_log_enabled() {
    return PROSPER_ENV_ON("PROSPER_QUEUELOG");
}
// NOLINTEND(concurrency-mt-unsafe)

void log_queue_packet(const Pm4Command& c) {
    using K = Pm4Command::Kind;
    const auto line = [&](const char* what, uint64_t addr, uint64_t value, uint64_t extra) {
        std::fprintf(stderr, "[queue]   q=%u %s [0x%llx] value=0x%llx (%llu)\n",
                     static_cast<unsigned>(c.queue_origin), what,
                     static_cast<unsigned long long>(addr), static_cast<unsigned long long>(value),
                     static_cast<unsigned long long>(extra));
    };
    if (c.kind == K::ReleaseMem) line("release", c.rel_addr, c.rel_value, c.rel_data_sel);
    if (c.kind == K::WaitRegMem) line("wait", c.wm_addr, c.wm_ref, c.wm_func);
    if (c.kind == K::EventWrite && c.event_addr) line("event", c.event_addr, 0, 0);
    if (c.kind == K::WriteData) line("write", c.wd_addr, c.wd_data ? c.wd_data[0] : 0, c.wd_num);
    if (c.kind == K::DmaData && c.dd_bytes <= 8) line("dma", c.dd_dst, c.dd_src, c.dd_bytes);
}

bool GpuState::pause_at_wait(const Pm4Command& wait) {
    if (!wait_pause || wait_pause->pass_all) return false;
    if (wait_pause->pass_next) {
        wait_pause->pass_next = false;
        return false;
    }
    wait_pause->wait = wait;
    return true;
}

bool GpuState::pause_before(uint64_t address) {
    Pm4Command earlier_work;
    earlier_work.kind = Pm4Command::Kind::WaitRegMem;
    earlier_work.wm_valid = true;
    earlier_work.wm_addr = address;
    earlier_work.wm_func = 0;   // always: the work before it is all there is to wait for
    if (!wait_pause) return false;
    wait_pause->pass_all = false;   // that is for waits that run out, and this one does not
    return pause_at_wait(earlier_work);
}

bool SubmitScheduler::parked() const {
    return std::ranges::any_of(queues_, [](const auto& q) { return !q.second.streams.empty(); });
}

// Runs the queue until it is empty or stands at a wait. True when any work was done.
bool SubmitScheduler::run_queue(Queue& queue, uint64_t now_ms, bool pass_wait) {
    bool ran = false;
    while (!queue.streams.empty()) {
        if (queue.wait && !pass_wait) {
            if (!holds_(*queue.wait)) break;
            queue.timeouts_in_a_row = 0;
            ++resumed_;
            if (submit_queue_log_enabled())
                std::fprintf(stderr, "[queue] %llx resumes at [0x%llx]\n",
                             static_cast<unsigned long long>(queue.streams.front().queue),
                             static_cast<unsigned long long>(queue.wait->wm_addr));
        }
        queue.wait.reset();
        SubmitStream& stream = queue.streams.front();
        const CommandBuffer before = stream.rest.empty() ? CommandBuffer{} : stream.rest.front();
        WaitPause pause;
        pause.pass_next = pass_wait;
        pause.pass_all = now_ms < queue.pass_until_ms;
        pass_wait = false;
        run_(stream, pause);
        stream.started = true;
        if (!pause.wait) {
            queue.streams.pop_front();
            ran = true;
            continue;
        }
        stream.rest = std::move(pause.rest);
        // Standing where it already stood is not progress; the work before a new wait is.
        const bool same_place = !stream.rest.empty() && stream.rest.front().data == before.data;
        ran |= !same_place;
        queue.wait = pause.wait;
        queue.parked_at_ms = now_ms;
        if (submit_queue_log_enabled())
            std::fprintf(stderr, "[queue] %llx stops at [0x%llx]%s\n",
                         static_cast<unsigned long long>(stream.queue),
                         static_cast<unsigned long long>(queue.wait->wm_addr),
                         same_place ? " again" : "");
        // The work before the wait may be what it waits for.
        if (!holds_(*queue.wait)) break;
        // The fold refused a wait whose condition holds: do not offer it the same one for ever.
        pass_wait = same_place;
    }
    if (ran) last_run_ms_ = now_ms;
    return ran;
}

void SubmitScheduler::run_ready(uint64_t first, uint64_t now_ms) {
    for (bool progress = true; progress;) {
        progress = false;
        if (const auto it = queues_.find(first); it != queues_.end())
            progress |= run_queue(it->second, now_ms, false);
        for (auto& [id, queue] : queues_)
            if (id != first) progress |= run_queue(queue, now_ms, false);
    }
}

void SubmitScheduler::submit(SubmitStream stream, uint64_t now_ms) {
    const diagnostics::perf::SubmitStageScope stage(diagnostics::perf::SubmitStage::Commands);
    const uint64_t id = stream.queue;
    if (submit_queue_log_enabled())
        std::fprintf(stderr, "[queue] %llx submits %s, %zu buffers\n",
                     static_cast<unsigned long long>(id), stream.entry, stream.rest.size());
    queues_[id].streams.push_back(std::move(stream));
    run_ready(id, now_ms);
    poll(now_ms);
}

void SubmitScheduler::poll(uint64_t now_ms) {
    if (!parked()) return;
    const diagnostics::perf::SubmitStageScope stage(diagnostics::perf::SubmitStage::Commands);
    run_ready(0, now_ms);
    for (auto& [id, queue] : queues_) {
        if (queue.streams.empty() || !queue.wait) continue;
        const bool idle = now_ms - last_run_ms_ >= limits_.idle_ms &&
                          now_ms - queue.parked_at_ms >= limits_.idle_ms;
        if (!idle && now_ms - queue.parked_at_ms < limits_.parked_ms) continue;
        ++timeouts_;
        const bool give_up = ++queue.timeouts_in_a_row >= limits_.give_up_after;
        if (give_up) queue.pass_until_ms = now_ms + limits_.give_up_ms;
        const Pm4Command wait = *queue.wait;
        std::fprintf(stderr,
                     "[agc] queue %llu waited %llu ms for [0x%llx]&0x%llx func=%u ref=0x%llx and "
                     "nothing wrote it; carrying on past the wait (timeout #%llu)%s\n",
                     static_cast<unsigned long long>(id),
                     static_cast<unsigned long long>(now_ms - queue.parked_at_ms),
                     static_cast<unsigned long long>(wait.wm_addr),
                     static_cast<unsigned long long>(wait.wm_mask), wait.wm_func,
                     static_cast<unsigned long long>(wait.wm_ref),
                     static_cast<unsigned long long>(timeouts_),
                     give_up ? "; this queue is not stopped at its waits for a while" : "");
        run_queue(queue, now_ms, true);
        run_ready(id, now_ms);
        return;   // one queue at a time: what it did may satisfy the others
    }
}

}   // namespace prosper::gpu
