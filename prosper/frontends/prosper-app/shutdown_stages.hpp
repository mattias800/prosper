// Says where a slow shutdown stands. The end of a run waits for the guest's last GPU work, for the
// GPU and for cache files. A run that is killed meanwhile used to leave no trace of which one it was.
//
// A thread watches the clock, because a stage that never ends cannot report itself: one line when a
// stage has taken `limit`, and one with its whole time when it does end. A normal exit prints nothing.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace prosper::app {

class ShutdownStages {
public:
    using Clock = std::chrono::steady_clock;
    using Log = std::function<void(const std::string&)>;

    explicit ShutdownStages(
        const char* first, Clock::duration limit = std::chrono::seconds(2),
        Log log = [](const std::string& line) { std::fputs(line.c_str(), stderr); })
        : limit_(limit), log_(std::move(log)), begin_(Clock::now()), stage_(first), since_(begin_),
          watcher_([this] { watch(); }) {}

    // Not reached when the process ends with _Exit, which stops the watcher too.
    ~ShutdownStages() {
        enter(nullptr);
        watcher_.join();
    }
    ShutdownStages(const ShutdownStages&) = delete;
    ShutdownStages& operator=(const ShutdownStages&) = delete;

    // The current stage is over and `next` begins. Null: everything is done.
    void enter(const char* next) {
        const std::lock_guard lock(mutex_);
        const auto now = Clock::now();
        if (stage_ && now - since_ >= limit_) say(stage_, " took ", now - since_, "");
        if (stage_ && !next && now - begin_ >= limit_)
            say("everything", " took ", now - begin_, "; only leaving the process remains");
        stage_ = next;
        since_ = now;
        announced_ = false;
        changed_.notify_all();
    }

private:
    void say(const char* what, const char* verb, Clock::duration time, const char* tail) {
        char seconds[32];
        std::snprintf(seconds, sizeof seconds, "%.1f s",
                      std::chrono::duration<double>(time).count());
        log_(std::string("[app] shutdown: ") + what + verb + seconds + tail + "\n");
    }

    void watch() {
        std::unique_lock lock(mutex_);
        while (stage_) {
            if (announced_) {
                changed_.wait(lock);
            } else if (Clock::now() - since_ >= limit_) {
                say(stage_, " is not finished after ", Clock::now() - since_, "");
                announced_ = true;
            } else {
                changed_.wait_until(lock, since_ + limit_);
            }
        }
    }

    const Clock::duration limit_;
    const Log log_;
    const Clock::time_point begin_;
    std::mutex mutex_;
    std::condition_variable changed_;
    const char* stage_;
    Clock::time_point since_;
    bool announced_ = false;
    std::thread watcher_;   // last: it uses everything above
};

}   // namespace prosper::app
