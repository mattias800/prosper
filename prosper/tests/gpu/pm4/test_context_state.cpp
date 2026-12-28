// The guest brackets work that needs its own registers with a save and a restore. AGC's "Decompress
// Htile" helper opens with PushAndClear and ends with Pop, and nothing sets its viewport back but
// that Pop: read as a filler, it left Dragon Quest VII's title with half a depth range.
#include "gpu/pm4/command_processor.hpp"
#include "hle/dispatch/dispatch.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>

using prosper::Hle;
using prosper::gpu::ContextStateOp;
using prosper::gpu::GpuState;
namespace {

constexpr uint32_t kDepthScale = 0x113, kRenderControl = 0;
constexpr uint32_t kHalf = 0x3f000000, kOne = 0x3f800000;

// The guest's own command buffer record.
struct Dcb {
    uint32_t *bottom, *top, *cursor_up, *cursor_down;
    void *callback, *user_data;
    uint32_t reserved_dw, pad;
};

class Stream {
public:
    Stream() {
        prosper::register_builtin_hle();
        dcb_ = {words_.data(),
                words_.data() + words_.size(),
                words_.data(),
                words_.data() + words_.size(),
                nullptr,
                nullptr,
                0,
                0};
    }
    Stream& state(uint32_t op) { return call("qj7QZpgr9Uw", op); }
    Stream& state(ContextStateOp op) { return state(static_cast<uint32_t>(op)); }
    Stream& context(uint32_t offset, uint32_t value) {
        return call("LHFXRrlTPD8", offset | uint64_t{value} << 32u);
    }
    Stream& shader(uint32_t offset, uint32_t value) {
        return call("pFLArOT53+w", offset | uint64_t{value} << 32u);
    }
    Stream& draw() { return call("Yw0jKSqop+E", 3); }
    size_t size() const { return static_cast<size_t>(dcb_.cursor_up - dcb_.bottom); }
    void run(GpuState& state) {
        size_t consumed = 0;
        (void)prosper::gpu::run_command_buffer(words_.data(), size(), state, &consumed);
        EXPECT_EQ(consumed, size());
    }

private:
    Stream& call(const char* nid, uint64_t argument) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the guest passes addresses.
        Hle::lookup(nid)(reinterpret_cast<uint64_t>(&dcb_), argument, 0, 0, 0, 0);
        return *this;
    }
    std::array<uint32_t, 64> words_{};
    Dcb dcb_{};
};

TEST(ContextState, APopBringsBackWhatThePushSaved) {
    Stream stream;
    stream.context(kDepthScale, kOne)
        .state(ContextStateOp::PushAndClear)
        .context(kDepthScale, kHalf)
        .context(kRenderControl, 0x60)
        .state(ContextStateOp::Pop);
    GpuState state;
    stream.run(state);
    EXPECT_EQ(state.cx.at(kDepthScale), kOne);
    EXPECT_EQ(state.cx.count(kRenderControl), 0u) << "never set outside the bracket";
    EXPECT_TRUE(state.saved_cx.empty());
}

TEST(ContextState, OnlyTheClearingOperationsStartFromNothing) {
    for (const auto op :
         {ContextStateOp::Clear, ContextStateOp::Push, ContextStateOp::PushAndClear}) {
        Stream stream;
        stream.context(kDepthScale, kOne).shader(8, 5).state(op);
        GpuState state;
        stream.run(state);
        EXPECT_EQ(state.cx.count(kDepthScale), op == ContextStateOp::Push ? 1u : 0u);
        EXPECT_EQ(state.saved_cx.size(), op == ContextStateOp::Clear ? 0u : 1u);
        EXPECT_EQ(state.sh.at(8), 5u) << "shader registers are not context registers";
    }
}

TEST(ContextState, NestedBracketsCloseInOrder) {
    Stream stream;
    stream.context(kDepthScale, 1)
        .state(ContextStateOp::Push)
        .context(kDepthScale, 2)
        .state(ContextStateOp::PushAndClear)
        .context(kDepthScale, 3)
        .state(ContextStateOp::Pop);
    GpuState state;
    stream.run(state);
    EXPECT_EQ(state.cx.at(kDepthScale), 2u);
    Stream rest;
    rest.state(ContextStateOp::Pop);
    rest.run(state);   // a bracket may close in a later command buffer
    EXPECT_EQ(state.cx.at(kDepthScale), 1u);
}

TEST(ContextState, APopWithoutAPushAndAnUnknownOperationChangeNothing) {
    Stream stream;
    stream.context(kDepthScale, kOne).state(ContextStateOp::Pop).state(9);
    EXPECT_EQ(stream.size(), 5u) << "each operation is one word";
    GpuState state;
    stream.run(state);
    EXPECT_EQ(state.cx.at(kDepthScale), kOne);
}

// Draws share one snapshot of the registers until one is written. A draw right after the bracket,
// before any write, must not get the snapshot from before it.
TEST(ContextState, ADrawAfterAnOperationSeesItWithoutAWrite) {
    Stream stream;
    stream.context(kDepthScale, kOne)
        .draw()
        .state(ContextStateOp::PushAndClear)
        .draw()
        .context(kDepthScale, kHalf)
        .draw()
        .state(ContextStateOp::Pop)
        .draw();
    GpuState state;
    stream.run(state);
    ASSERT_EQ(state.draws.size(), 4u);
    const auto scale = [&](size_t draw) {
        const auto& cx = state.draws[draw].state->cx;
        return cx.count(kDepthScale) ? cx.at(kDepthScale) : 0u;
    };
    EXPECT_EQ(scale(0), kOne);
    EXPECT_EQ(scale(1), 0u);
    EXPECT_EQ(scale(2), kHalf);
    EXPECT_EQ(scale(3), kOne);
}
}   // namespace
