// The lines about a slow shutdown (shutdown_stages.hpp).
#include "shutdown_stages.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <vector>

using namespace std::chrono_literals;
using prosper::app::ShutdownStages;

namespace {

struct Lines {
    std::mutex mutex;
    std::condition_variable more;
    std::vector<std::string> all;

    ShutdownStages::Log log() {
        return [this](const std::string& line) {
            const std::lock_guard lock(mutex);
            all.push_back(line);
            more.notify_all();
        };
    }
    bool wait_for(size_t count) {
        std::unique_lock lock(mutex);
        return more.wait_for(lock, 30s, [&] { return all.size() >= count; });
    }
};

bool contains(const std::string& line, const char* text) {
    return line.find(text) != std::string::npos;
}

}   // namespace

TEST(ShutdownStages, AStageThatDoesNotEndIsNamedWhileItRuns) {
    Lines lines;
    ShutdownStages stages("first", 1ms, lines.log());
    ASSERT_TRUE(lines.wait_for(1));   // nobody has called enter(): only the watcher can say it
    EXPECT_TRUE(contains(lines.all[0], "first is not finished after"));
}

TEST(ShutdownStages, ASlowStageAlsoReportsItsWholeTimeAndTheNextOneIsWatchedToo) {
    Lines lines;
    {
        ShutdownStages stages("first", 1ms, lines.log());
        ASSERT_TRUE(lines.wait_for(1));
        stages.enter("second");
        ASSERT_TRUE(lines.wait_for(3));
    }
    ASSERT_EQ(lines.all.size(), 5u);
    EXPECT_TRUE(contains(lines.all[1], "first took"));
    EXPECT_TRUE(contains(lines.all[2], "second is not finished after"));
    EXPECT_TRUE(contains(lines.all[3], "second took"));
    EXPECT_TRUE(contains(lines.all[4], "only leaving the process remains"));
}

TEST(ShutdownStages, AQuickShutdownPrintsNothing) {
    Lines lines;
    {
        ShutdownStages stages("first", 1h, lines.log());
        stages.enter("second");
    }
    EXPECT_TRUE(lines.all.empty());
}
