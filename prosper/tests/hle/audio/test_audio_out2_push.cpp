// sceAudioOut2ContextPush: a nonblocking push returns at once, and only a full queue refuses it.
#include "hle/audio/audio.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace prosper;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kGrain = 4096;   // 85 ms at 48 kHz
constexpr auto kGrainTime = std::chrono::nanoseconds(uint64_t{kGrain} * 1000000000u / 48000u);
constexpr uint32_t kDepth = 4;      // the default queue
constexpr int32_t kNotReady = static_cast<int32_t>(0x80268008);

struct CountingSink : AudioSink {
    void output(int, const void* pcm, int) override {
        ++paced;
        played.push_back(*static_cast<const float*>(pcm));
    }
    void queue(int, const void* pcm, int) override {
        ++queued;
        played.push_back(*static_cast<const float*>(pcm));
    }
    std::vector<float> played;   // the first sample of each grain
    int paced = 0;
    int queued = 0;
};

template <typename T>
uint64_t address(T* pointer) {
    return reinterpret_cast<uint64_t>(pointer);
}

uint64_t call(const char* name, uint64_t a0 = 0, uint64_t a1 = 0, uint64_t a2 = 0,
              uint64_t a3 = 0) {
    const auto handler = Hle::lookup(nid_hash(name));
    EXPECT_TRUE(handler) << name;
    return handler ? handler(a0, a1, a2, a3, 0, 0) : ~0ull;
}

class AudioOut2Push : public ::testing::Test {
protected:
    void SetUp() override {
        register_builtin_hle();
        audio_reset();
        uint8_t parameters[0x40]{};
        ASSERT_EQ(call("sceAudioOut2ContextResetParam", address(parameters)), 0u);
        std::memcpy(parameters + 0x10, &kGrain, sizeof(kGrain));
        ASSERT_EQ(call("sceAudioOut2ContextCreate", address(parameters), 0, 0, address(&context_)),
                  0u);
    }
    void TearDown() override {
        call("sceAudioOut2ContextDestroy", context_);
        audio_reset();
    }
    int32_t push(bool blocking) {
        return static_cast<int32_t>(call("sceAudioOut2ContextPush", context_, blocking ? 1 : 0));
    }
    // Gives the context a main port with sound in it.
    void add_sound() {
        struct {
            uint16_t type = 0, pad = 0;
            uint32_t format = 0x200, rate = 48000, flags = 0;
            uint64_t user = 0;
            uint32_t reserved[10]{};
        } parameters;
        ASSERT_EQ(call("sceAudioOut2PortCreate", context_, address(&parameters), address(&port_)),
                  0u);
        publish(0.25f);
    }
    // The next grain of the port.
    void publish(float value) {
        std::fill(samples_.begin(), samples_.end(), value);
        struct {
            uint32_t id = 0, reserved = 0;
            uint64_t value = 0, size = sizeof(uint64_t);
        } attribute;
        attribute.value = address(&samples_address_);
        ASSERT_EQ(call("sceAudioOut2PortSetAttributes", port_, address(&attribute), 1), 0u);
    }

    void advance() { EXPECT_EQ(call("sceAudioOut2ContextAdvance", context_), 0u); }
    struct Level {
        uint32_t queued = ~0u, free = ~0u;
        bool operator==(const Level&) const = default;
    };
    Level level() {
        Level result;
        EXPECT_EQ(call("sceAudioOut2ContextGetQueueLevel", context_, address(&result.queued),
                       address(&result.free)),
                  0u);
        return result;
    }

    uint64_t context_ = 0, port_ = 0;
    std::vector<float> samples_ = std::vector<float>(size_t{kGrain} * 2, 0.25f);
    uint64_t samples_address_ = address(samples_.data());
};

// The caller may hold a lock that another thread needs, and take it again right after the call.
TEST_F(AudioOut2Push, NonblockingNeverSleeps) {
    const auto begin = Clock::now();
    for (uint32_t grain = 0; grain < kDepth; ++grain) EXPECT_EQ(push(false), 0) << grain;
    EXPECT_EQ(push(false), kNotReady) << "the queue is the caller's clock";
    EXPECT_LT(Clock::now() - begin, kGrainTime);
}

TEST_F(AudioOut2Push, NonblockingNeverSleepsWithoutADevice) {
    add_sound();   // it reaches the default sink, which is silent and paces its output()
    const auto begin = Clock::now();
    for (uint32_t grain = 0; grain < kDepth; ++grain) EXPECT_EQ(push(false), 0) << grain;
    EXPECT_LT(Clock::now() - begin, kGrainTime);
}

TEST_F(AudioOut2Push, BlockingKeepsRealTime) {
    const auto begin = Clock::now();
    EXPECT_EQ(push(true), 0);
    EXPECT_EQ(push(true), 0);
    EXPECT_GE(Clock::now() - begin, kGrainTime);
}

TEST_F(AudioOut2Push, OnlyABlockingPushIsPacedByTheDevice) {
    CountingSink sink;
    audio_set_sink(&sink);
    add_sound();
    EXPECT_EQ(push(false), 0);
    EXPECT_EQ(sink.queued, 1);
    EXPECT_EQ(sink.paced, 0);
    EXPECT_EQ(push(true), 0);
    EXPECT_EQ(sink.queued, 1);
    EXPECT_EQ(sink.paced, 1);
    audio_set_sink(nullptr);
}

// Wwise ends a grain for each free place, and another thread pushes them. A grain that did not count
// until its push would be asked for again and again: a title would run its sound, and the film that
// follows it, several times too fast, and most of the sound would be lost.
TEST_F(AudioOut2Push, AnAdvancedGrainCountsAndWaitsForItsPush) {
    CountingSink sink;
    audio_set_sink(&sink);
    add_sound();
    EXPECT_EQ(level(), (Level{0, kDepth}));
    std::vector<float> made;
    for (uint32_t grain = 0; level().free; ++grain) {
        ASSERT_LT(grain, kDepth);
        made.push_back(0.125f * static_cast<float>(grain + 1));
        publish(made.back());
        advance();
        EXPECT_EQ(level(), (Level{grain + 1, kDepth - grain - 1}));
    }
    for (uint32_t grain = 0; grain < kDepth; ++grain) EXPECT_EQ(push(false), 0) << grain;
    EXPECT_EQ(sink.played, made);
    EXPECT_EQ(level(), (Level{kDepth, 0}));
    EXPECT_EQ(push(false), kNotReady);
    audio_set_sink(nullptr);
}

// One thread that makes a grain and then waits in its push never looks at the level.
TEST_F(AudioOut2Push, AGrainThatFindsNoRoomIsPlayedByThePushThatWaits) {
    CountingSink sink;
    audio_set_sink(&sink);
    add_sound();
    std::vector<float> made;
    for (uint32_t grain = 0; grain < kDepth + 2; ++grain) {
        made.push_back(0.125f * static_cast<float>(grain + 1));
        publish(made.back());
        advance();
        EXPECT_EQ(push(true), 0);
    }
    EXPECT_EQ(sink.played, made);
    // Nothing new: the port is silent and does not repeat itself.
    advance();
    EXPECT_EQ(push(true), 0);
    EXPECT_EQ(sink.played.back(), 0.0f);
    // A grain that arrives between the two calls is not lost.
    advance();
    publish(0.5f);
    EXPECT_EQ(push(true), 0);
    EXPECT_EQ(sink.played.back(), 0.5f);
    audio_set_sink(nullptr);
}

}   // namespace
