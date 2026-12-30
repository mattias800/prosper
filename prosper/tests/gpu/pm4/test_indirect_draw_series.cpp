// The packets that hold many indirect draws (sceAgcDcbDraw*IndirectMulti) and the GPU clock copy
// (sceAgc*CopyData), from the call the game makes to the draw or the write that comes out.
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include "gpu/execute/indirect_draw.hpp"
#include "gpu/pm4/command_processor.hpp"
#include "gpu/pm4/indirect_draw_series.hpp"
#include "gpu/pm4/pm4_decode.hpp"
#include "hle/dispatch/dispatch.hpp"

namespace prosper::gpu {
namespace {

constexpr uint32_t kUserData = agc::Pm4::SPI_SHADER_USER_DATA_GS_0;

uint64_t address_of(const void* memory) {
    return reinterpret_cast<uint64_t>(memory);
}

// A guest command buffer, and the calls the game makes on it.
class CommandBufferCalls {
public:
    using Call = PROSPER_SYSV_ABI uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                               uint64_t, uint64_t, uint64_t, uint64_t);

    CommandBufferCalls() { register_builtin_hle(); }

    void call(const char* nid, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5,
              uint64_t a6 = 0, uint64_t a7 = 0, uint64_t a8 = 0) {
        const auto function = reinterpret_cast<Call>(Hle::lookup(nid));
        ASSERT_NE(function, nullptr) << nid;
        ASSERT_NE(function(address_of(&dcb_), a1, a2, a3, a4, a5, a6, a7, a8), 0u);
    }
    [[nodiscard]] std::vector<uint32_t> words() const { return {dcb_.bottom, dcb_.cursor_up}; }
    [[nodiscard]] std::vector<Pm4Command> commands() const {
        std::vector<Pm4Command> out;
        const auto size = static_cast<size_t>(dcb_.cursor_up - dcb_.bottom);
        EXPECT_EQ(decode_pm4(dcb_.bottom, size, out), size);
        return out;
    }

private:
    struct Dcb {
        uint32_t *bottom, *top, *cursor_up, *cursor_down;
        void *callback, *user_data;
        uint32_t reserved, padding;
    };
    std::array<uint32_t, 256> ring_{};
    Dcb dcb_{
        ring_.data(), ring_.data() + 256, ring_.data(), ring_.data() + 256, nullptr, nullptr, 0, 0};
};

constexpr const char* kDrawIndexIndirectMulti = "ypVBz4uPKcQ";
constexpr const char* kDrawIndirectMulti = "kUlvghKs-mA";
constexpr const char* kDcbCopyData = "1rZSWUv1IRc";
constexpr const char* kAcbCopyData = "qzMN2XKGA4k";

using Words = std::vector<uint32_t>;

// tests/data/console_oracle/agcbuild.golden.tsv, the packet between the two register writes. The
// console's third argument is even in every marker call, so its count stays in the packet; the
// address is kept out of ours in that case.
// The console writes 16 dwords; the six that are not the draw set a register of its own.
constexpr uint32_t kNopOfSix = 0xc0041000;

TEST(IndirectDrawSeries, TheCallsBuildTheConsolesPacket) {
    CommandBufferCalls indexed;   // agcbuild_DcbDrawIndexIndirectMulti_b
    indexed.call(kDrawIndexIndirectMulti, 1, 2, 3, 0, 5);
    EXPECT_EQ(indexed.words(),
              (Words{0xc0083800, 1, 0x280, 0x280, 0x280, 3, 0, 0, 5, 0, kNopOfSix, 0, 0, 0, 0, 0}));
    CommandBufferCalls plain;   // agcbuild_DcbDrawIndirectMulti_a
    plain.call(kDrawIndirectMulti, 0x11111111, 0x22222222, 0x33333333, 0, 0x55555555);
    EXPECT_EQ(plain.words(), (Words{0xc0082c00, 0x11111111, 0x280, 0x280, 0x280, 0x33333333, 0, 0,
                                    0x55555555, 2, kNopOfSix, 0, 0, 0, 0, 0}));
}

// The five-word arguments of three draws, eight words apart.
struct Arguments {
    std::array<uint32_t, 24> words{};
    uint32_t count = 0;
    Arguments() {
        for (uint32_t i = 0; i < 3; ++i) {
            const size_t at = size_t{8} * i;
            words[at] = 30 + i;       // indices
            words[at + 1] = 1;        // instances
            words[at + 2] = 2 * i;    // start index
            words[at + 3] = 100 + i;  // start vertex
            words[at + 4] = 200 + i;  // start instance
        }
    }
};

GpuState state_with(const Arguments& arguments, const uint16_t* indices) {
    GpuState state;
    Pm4Command base;
    base.kind = Pm4Command::Kind::SetBaseIndirectArgs;
    base.indirect_base = address_of(arguments.words.data()) - 16;
    state.apply(base);
    Pm4Command index_base;
    index_base.kind = Pm4Command::Kind::SetIndexBase;
    index_base.ib_addr = address_of(indices);
    state.apply(index_base);
    return state;
}

TEST(IndirectDrawSeries, EveryDrawHasItsOwnArguments) {
    alignas(4) const Arguments arguments;
    const std::array<uint16_t, 8> indices{};
    CommandBufferCalls calls;
    calls.call(kDrawIndexIndirectMulti, 16, 0, 3, 0, 32, 0x40280805);   // registers 4 and 5
    GpuState state = state_with(arguments, indices.data());
    for (const Pm4Command& command : calls.commands()) state.apply(command);
    ASSERT_EQ(state.draws.size(), 3u);
    for (uint32_t i = 0; i < 3; ++i) {
        const GpuState::Draw& draw = state.draws[i];
        EXPECT_TRUE(draw.indexed);
        if (i != 0) EXPECT_GT(draw.command_order, state.draws[i - 1].command_order);
        GpuState::Draw resolved;
        ASSERT_EQ(resolve_indirect_draw_arguments(state, draw, resolved),
                  IndirectDrawResult::Ready);
        EXPECT_EQ(resolved.index_count, 30 + i);
        EXPECT_EQ(resolved.index_addr, address_of(&indices[size_t{2} * i]));
        EXPECT_EQ(resolved.state->sh.at(kUserData + 4), 100 + i);
        EXPECT_EQ(resolved.state->sh.at(kUserData + 5), 200 + i);
    }
    const uint64_t last = state.draws.back().command_order;
    state.apply(Pm4Command{});
    EXPECT_GT(state.command_order, last);
}

TEST(IndirectDrawSeries, TheCountInMemoryIsReadWhenTheDrawsRun) {
    alignas(8) Arguments arguments;
    const std::array<uint16_t, 8> indices{};
    CommandBufferCalls calls;
    calls.call(kDrawIndexIndirectMulti, 16, 1, 3, address_of(&arguments.count), 32);
    GpuState state = state_with(arguments, indices.data());
    for (const Pm4Command& command : calls.commands()) state.apply(command);
    ASSERT_EQ(state.draws.size(), 3u);
    const auto results = [&] {
        std::vector<IndirectDrawResult> out;
        for (const GpuState::Draw& draw : state.draws) {
            GpuState::Draw resolved;
            out.push_back(resolve_indirect_draw_arguments(state, draw, resolved));
            EXPECT_EQ(past_end_of_indirect_series(draw), out.back() == IndirectDrawResult::Nothing);
        }
        return out;
    };
    using enum IndirectDrawResult;
    EXPECT_EQ(results(), (std::vector{Nothing, Nothing, Nothing}));
    arguments.count = 2;   // what a culling pass of the same submit does
    EXPECT_EQ(results(), (std::vector{Ready, Ready, Nothing}));
    arguments.count = 9;   // never more than the packet allows
    EXPECT_EQ(results(), (std::vector{Ready, Ready, Ready}));
}

TEST(IndirectDrawSeries, TheDrawNumberReachesItsRegister) {
    const IndirectDrawSeries series{.present = true, .max_draws = 2, .stride = 20, .count_addr = 0};
    const IndirectDrawRegisters registers{.draw_number = kUserData + 7};
    const auto words = encode_indirect_series(0, registers, series, false);
    const auto decoded = decode_indirect_series(words, false);
    if (!decoded) GTEST_FAIL();
    EXPECT_EQ(decoded->registers.draw_number, kUserData + 7);
    alignas(4) const std::array<uint32_t, 4> arguments{3, 1, 0, 0};
    GpuState::Draw draw;
    draw.indirect = true;
    draw.indirect_args_addr = address_of(arguments.data());
    draw.indirect_registers = decoded->registers;
    draw.series_index = 1;
    GpuState::Draw resolved;
    ASSERT_EQ(resolve_indirect_draw_arguments(GpuState{}, draw, resolved),
              IndirectDrawResult::Ready);
    EXPECT_EQ(resolved.state->sh.at(kUserData + 7), 1u);
}

TEST(IndirectDrawSeries, AnUnreadableCountDrawsNothing) {
    GpuState::Draw draw;
    draw.indirect = true;
    draw.series_count_addr = 0x40;
    EXPECT_TRUE(past_end_of_indirect_series(draw));
}

// agcbuild_DcbCopyData_a and agcbuild_AcbCopyData_c, with the three arguments the marker calls left
// to chance given as zero, one and zero.
TEST(CopyData, TheCallsBuildTheConsolesPacket) {
    CommandBufferCalls graphics;
    graphics.call(kDcbCopyData, 0x11111111, 0x22222222, 0x33333333, 0x44444444, 0x55555555, 0, 1);
    EXPECT_EQ(graphics.words(), (Words{0xc0044000, 0x04012802, 0, 0, 0x33333333, 0}));
    CommandBufferCalls compute;
    compute.call(kAcbCopyData, 0x1111111122222222, 0x3333333344444444, 0, 0, 0, 0, 1);
    EXPECT_EQ(compute.words(), (Words{0xc0044000, 0x00010200, 0, 0, 0, 0}));
}

// The arguments every caller in Super Meat Boy 3D and Resident Evil Requiem passes.
TEST(CopyData, TheGpuClockIsATimestampWrite) {
    CommandBufferCalls graphics;
    graphics.call(kDcbCopyData, 4, 3, 0x1234567890, 0x12, 3, 0, 1, 0);
    CommandBufferCalls compute;
    compute.call(kAcbCopyData, 2, 3, 0x1234567890, 9, 3, 0, 1, 0);
    EXPECT_EQ(graphics.words(), compute.words());
    const auto commands = graphics.commands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_EQ(commands[0].kind, Pm4Command::Kind::ReleaseMem);
    EXPECT_EQ(commands[0].rel_data_sel, 3u);
    EXPECT_EQ(commands[0].rel_addr, 0x1234567890u);
}

TEST(CopyData, FromMemoryOrFromThePacketItself) {
    CommandBufferCalls memory;
    memory.call(kAcbCopyData, 2, 3, 0x1234567890, 2, 3, 0x9876543210, 0, 0);
    const Pm4Command copy = memory.commands().at(0);
    EXPECT_EQ(copy.kind, Pm4Command::Kind::DmaData);
    EXPECT_EQ(copy.dd_dst, 0x1234567890u);
    EXPECT_EQ(copy.dd_src, 0x9876543210u);
    EXPECT_EQ(copy.dd_bytes, 4u);
    EXPECT_EQ(copy.dd_sels, 0x0303u | kDmaDataAddressSource);
    CommandBufferCalls value;
    value.call(kDcbCopyData, 4, 3, 0x1234567890, 10, 3, 0x55667788'11223344, 1, 0);
    const auto commands = value.commands();
    ASSERT_EQ(commands.at(0).kind, Pm4Command::Kind::WriteData);
    EXPECT_EQ(commands[0].wd_addr, 0x1234567890u);
    ASSERT_EQ(commands[0].wd_num, 2u);
    EXPECT_EQ(commands[0].wd_data[0], 0x11223344u);
    EXPECT_EQ(commands[0].wd_data[1], 0x55667788u);
}

// Neither a count nor a stride: still no single draw.
TEST(IndirectDrawSeries, NoDrawsAreNone) {
    const Arguments arguments;
    const std::array<uint16_t, 4> indices{};
    GpuState state = state_with(arguments, indices.data());
    CommandBufferCalls calls;
    calls.call(kDrawIndirectMulti, 16, 2, 0, 0, 0);
    for (const auto& command : calls.commands()) state.apply(command);
    EXPECT_TRUE(state.draws.empty());
}

}   // namespace
}   // namespace prosper::gpu
