// A jump that ends a buffer continues in the next one, however many there are; only a jump with
// commands behind it is a nested call. Super Meat Boy 3D and Uncharted chain more than eight.
#include "gpu/pm4/command_processor.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "hle/dispatch/dispatch.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace prosper;
using Hle6 = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

constexpr uint32_t kFirst = agc::Pm4::PA_CL_VPORT_XSCALE;
constexpr uint32_t kNopFiller = 0xC0001000u;   // two dwords, does nothing

// The game's Dcb (hle_agc.cpp's AgcDcb) over storage of its own.
struct Buffer {
    std::vector<uint32_t> words = std::vector<uint32_t>(64);
    struct {
        uint32_t *bottom, *top, *cursor_up, *cursor_down;
        void *callback, *user_data;
        uint32_t reserved_dw, pad;
    } dcb{words.data(), words.data() + 64, words.data(), words.data() + 64, nullptr, nullptr, 0, 0};
    uint64_t handle() { return reinterpret_cast<uint64_t>(&dcb); }
    size_t used() const { return static_cast<size_t>(dcb.cursor_up - words.data()); }
    void fill() {
        *dcb.cursor_up++ = kNopFiller;
        *dcb.cursor_up++ = 0;
    }
};

struct JumpChain : testing::Test {
    void SetUp() override {
        register_builtin_hle();
        set_ = reinterpret_cast<Hle6>(Hle::lookup("LHFXRrlTPD8"));    // DcbSetCxRegisterDirect
        jump_ = reinterpret_cast<Hle6>(Hle::lookup("xSAR0LTcRKM"));   // DcbJump
        ASSERT_TRUE(set_ && jump_);
    }
    void set(Buffer& in, uint32_t reg, uint32_t value) {
        set_(in.handle(), (static_cast<uint64_t>(value) << 32) | reg, 0, 0, 0, 0);
    }
    void jump(Buffer& in, const Buffer& to) {
        ASSERT_NE(
            jump_(in.handle(), 0, 0, reinterpret_cast<uint64_t>(to.words.data()), to.used(), 0),
            0u);
    }
    // `count` buffers, each of which counts itself; `after` adds what follows each jump.
    template <typename After>
    std::vector<std::unique_ptr<Buffer>> chain(uint32_t count, After after) {
        std::vector<std::unique_ptr<Buffer>> made;
        made.reserve(count);
        for (uint32_t i = 0; i < count; ++i) made.push_back(std::make_unique<Buffer>());
        for (uint32_t i = count; i-- > 0;) {
            set(*made[i], kFirst, i + 1);
            if (i + 1 == count) continue;
            jump(*made[i], *made[i + 1]);
            after(*made[i]);
        }
        return made;
    }
    static uint32_t value(const gpu::GpuState& st, uint32_t reg) {
        const auto it = st.cx.find(reg);
        return it == st.cx.end() ? 0 : it->second;
    }
    Hle6 set_ = nullptr, jump_ = nullptr;
};

TEST_F(JumpChain, AJumpAtTheEndOfABufferIsFollowedWithoutLimit) {
    const auto buffers = chain(5000, [](Buffer&) {});
    gpu::GpuState st;
    gpu::run_command_buffer(buffers[0]->words.data(), buffers[0]->used(), st);
    EXPECT_EQ(value(st, kFirst), 5000u);
    EXPECT_EQ(st.jump_depth, 0u);
}

TEST_F(JumpChain, FillersBehindTheJumpAreNothingToReturnTo) {
    const auto buffers = chain(40, [](Buffer& b) { b.fill(); });
    gpu::GpuState st;
    gpu::run_command_buffer(buffers[0]->words.data(), buffers[0]->used(), st);
    EXPECT_EQ(value(st, kFirst), 40u);
}

TEST_F(JumpChain, ACallReturnsAfterTheWholeChainThatItStarted) {
    const auto buffers = chain(20, [](Buffer&) {});
    Buffer parent;
    jump(parent, *buffers[0]);
    set(parent, kFirst + 1, 7);
    set(parent, kFirst, 99);
    gpu::GpuState st;
    gpu::run_command_buffer(parent.words.data(), parent.used(), st);
    EXPECT_EQ(value(st, kFirst + 1), 7u);
    EXPECT_EQ(value(st, kFirst), 99u) << "the parent goes on behind the last buffer of the chain";
}

TEST_F(JumpChain, NestedCallsAreStillBounded) {
    const auto buffers = chain(20, [&](Buffer& b) { set(b, kFirst + 1, 1); });
    gpu::GpuState st;
    gpu::run_command_buffer(buffers[0]->words.data(), buffers[0]->used(), st);
    EXPECT_EQ(value(st, kFirst), 9u) << "the root and eight levels";
}

TEST_F(JumpChain, AChainThatClosesOnItselfEnds) {
    Buffer ring;
    set(ring, kFirst, 3);
    const size_t packet = ring.used();
    jump(ring, ring);
    // The jump was made while the buffer held one packet: give it the length with the jump.
    ring.words[packet + 3] = static_cast<uint32_t>(ring.used());
    gpu::GpuState st;
    testing::internal::CaptureStderr();
    gpu::run_command_buffer(ring.words.data(), ring.used(), st);
    EXPECT_NE(testing::internal::GetCapturedStderr().find("jump chain REFUSED"), std::string::npos);
    EXPECT_EQ(value(st, kFirst), 3u);
}
}   // namespace
