// Waits without any time, made over and over, come to last a moment; all others keep their length.
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "hle/sync/empty_wait_spin.hpp"

#include <chrono>
#include <cstdint>
#include <gtest/gtest.h>

using namespace prosper;
using namespace std::chrono_literals;

namespace {
constexpr EmptyWaitSpin::Clock::time_point kStart{1h};

// Makes `count` empty waits that time out, `gap` apart. The time of the last one.
EmptyWaitSpin::Clock::time_point spin_for(EmptyWaitSpin& spin, uint32_t count,
                                          std::chrono::microseconds gap) {
    auto now = kStart;
    for (uint32_t i = 0; i < count; ++i, now += gap) {
        EXPECT_EQ(spin.lasts(1, 0, now), 0u) << i;
        EXPECT_EQ(spin.ended(true, now), i + 1 == EmptyWaitSpin::kInARow) << i;
    }
    return now;
}
uint64_t address(const void* p) {
    return reinterpret_cast<uint64_t>(p);
}
}   // namespace

TEST(EmptyWaitSpin, AThreadThatDoesNothingElseIsPaused) {
    EmptyWaitSpin spin;
    const auto now = spin_for(spin, EmptyWaitSpin::kInARow, 1us);
    EXPECT_EQ(spin.lasts(1, 0, now), EmptyWaitSpin::kPauseUs);
    EXPECT_FALSE(spin.ended(true, now + 100us));
    EXPECT_EQ(spin.lasts(1, 0, now + 101us), EmptyWaitSpin::kPauseUs) << "it goes on";
    EXPECT_EQ(spin.lasts(1, 7, now + 101us), 7u) << "a wait with a time is the guest's own";
    EXPECT_EQ(spin.lasts(1, 0, now + 101us), 0u) << "and begins anew";
}

TEST(EmptyWaitSpin, AMatchOrOtherWorkEndsIt) {
    EmptyWaitSpin spin;
    auto now = spin_for(spin, EmptyWaitSpin::kInARow, 1us);
    EXPECT_FALSE(spin.ended(false, now));
    EXPECT_EQ(spin.lasts(1, 0, now), 0u);

    EmptyWaitSpin busy;
    now = spin_for(busy, EmptyWaitSpin::kInARow, 1us);
    EXPECT_EQ(busy.lasts(1, 0, now + EmptyWaitSpin::kGap), 0u) << "51 us since the last one";

    // Once a frame, say: never in a row.
    EmptyWaitSpin poll;
    for (uint32_t i = 0; i < 4 * EmptyWaitSpin::kInARow; ++i) {
        EXPECT_EQ(poll.lasts(1, 0, kStart + i * 1ms), 0u);
        EXPECT_FALSE(poll.ended(true, kStart + i * 1ms));
    }
}

TEST(EmptyWaitSpin, TheEventFlagWaitKeepsItsAnswers) {
    register_builtin_hle();
    const auto create = Hle::lookup(nid_hash("sceKernelCreateEventFlag"));
    const auto wait = Hle::lookup(nid_hash("sceKernelWaitEventFlag"));
    const auto set = Hle::lookup(nid_hash("sceKernelSetEventFlag"));
    ASSERT_TRUE(create && wait && set);
    void* flag = nullptr;
    ASSERT_EQ(create(address(&flag), 0, 0, 0, 0, 0), 0u);
    const uint64_t ef = address(flag);
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < 300; ++i) {
        uint32_t timeout = 0;
        EXPECT_EQ(static_cast<uint32_t>(wait(ef, 1, 0x12, 0, address(&timeout), 0)), 0x8002003cu);
        EXPECT_EQ(timeout, 0u);
    }
    EXPECT_GE(std::chrono::steady_clock::now() - begin, 10ms) << "236 of them last 100 us";
    set(ef, 1, 0, 0, 0, 0);
    uint32_t timeout = 0;
    EXPECT_EQ(wait(ef, 1, 0x12, 0, address(&timeout), 0), 0u) << "the flag is set: no wait at all";
}

TEST(EmptyWaitSpin, OneWhoLooksAtManyThingsInTurnIsNotWaiting) {
    EmptyWaitSpin spin;
    const EmptyWaitSpin::Clock::time_point now{std::chrono::seconds(1)};
    for (uint64_t i = 0; i < 1000; ++i) {
        EXPECT_EQ(spin.lasts(i % 2, 0, now), 0u) << i;
        EXPECT_FALSE(spin.ended(true, now));
    }
}
