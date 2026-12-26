// sceAudioOut2ContextPush: a nonblocking push returns at once, and only a full queue refuses it.
#include "hle/audio/audio.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"

#include <gtest/gtest.h>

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
    void output(int, const void*, int) override { ++paced; }
    void queue(int, const void*, int) override { ++queued; }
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
        uint64_t port = 0;
        ASSERT_EQ(call("sceAudioOut2PortCreate", context_, address(&parameters), address(&port)),
                  0u);
        struct {
            uint32_t id = 0, reserved = 0;
            uint64_t value = 0, size = sizeof(uint64_t);
        } attribute;
        attribute.value = address(&samples_address_);
        ASSERT_EQ(call("sceAudioOut2PortSetAttributes", port, address(&attribute), 1), 0u);
    }

    uint64_t context_ = 0;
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

}   // namespace
