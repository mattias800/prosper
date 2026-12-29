// An indirect draw's start vertex, start index and start instance reach the shader through the user
// registers its packet names, and through nothing else.
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "gpu/execute/indirect_draw.hpp"
#include "gpu/pm4/indirect_draw_registers.hpp"
#include "gpu/pm4/pm4_decode.hpp"
#include "gpu/pm4/pm4_registers.hpp"

namespace prosper::gpu {
namespace {

constexpr uint32_t kUserData = agc::Pm4::SPI_SHADER_USER_DATA_GS_0;

uint64_t address_of(const void* memory) {
    return reinterpret_cast<uint64_t>(memory);
}

uint32_t user_word(const GpuState::Draw& draw, uint32_t number) {
    const auto found = draw.state->sh.find(kUserData + number);
    return found == draw.state->sh.end() ? 0xdeadu : found->second;
}

GpuState registers_of_the_draw() {
    GpuState state;
    for (uint32_t i = 0; i < 12; ++i) state.sh.set(kUserData + i, 0x100 + i);
    return state;
}

TEST(IndirectDrawRegisters, TheModifierNumbersTheRegisters) {
    const auto pair = IndirectDrawRegisters::from_modifier(0x40380c05);
    EXPECT_EQ(pair.base_vertex, kUserData + 6);
    EXPECT_EQ(pair.start_instance, kUserData + 7);
    EXPECT_EQ(pair.start_index, 0u);
    const auto first = IndirectDrawRegisters::from_modifier(0x40080005);
    EXPECT_EQ(first.base_vertex, kUserData);
    EXPECT_EQ(first.start_instance, kUserData + 1);
    EXPECT_FALSE(IndirectDrawRegisters::from_modifier(0x40000000).any());
}

// The console's own packets for the same modifiers (tests/data/console_oracle/agcbuild.golden.tsv).
TEST(IndirectDrawRegisters, TheModifierAndTheConsolePacketAgree) {
    const auto same = [](const IndirectDrawRegisters& a, const IndirectDrawRegisters& b) {
        return a.base_vertex == b.base_vertex && a.start_index == b.start_index &&
               a.start_instance == b.start_instance;
    };
    // agcbuild_DcbDrawIndexIndirect_a, _b and _c
    EXPECT_TRUE(same(IndirectDrawRegisters::from_modifier(0x22222222),
                     IndirectDrawRegisters::from_packet(0x00940280, 0x10000280)));
    EXPECT_TRUE(same(IndirectDrawRegisters::from_modifier(2),
                     IndirectDrawRegisters::from_packet(0x008c0280, 0x10000280)));
    EXPECT_TRUE(same(IndirectDrawRegisters::from_modifier(0x3333333344444444),
                     IndirectDrawRegisters::from_packet(0x00000280, 0x00000094)));
    EXPECT_EQ(IndirectDrawRegisters::from_modifier(0x22222222).start_index, kUserData + 8);
    EXPECT_EQ(IndirectDrawRegisters::from_modifier(0x3333333344444444).start_instance,
              kUserData + 8);
}

TEST(IndirectDrawRegisters, ThePacketsReachTheDraw) {
    // DRAW_INDIRECT as agcbuild_DcbDrawIndirect_c has it, then with a base vertex register.
    const std::array<uint32_t, 10> stream{0xc0032400, 0x20, 0x00000280, 0x00000094, 2,
                                          0xc0032400, 0x40, 0x0000008e, 0x0000008f, 2};
    std::vector<Pm4Command> commands;
    ASSERT_EQ(decode_pm4(stream.data(), stream.size(), commands), stream.size());
    ASSERT_EQ(commands.size(), 2u);
    GpuState state;
    for (const Pm4Command& command : commands) state.apply(command);
    ASSERT_EQ(state.draws.size(), 2u);
    EXPECT_EQ(state.draws[0].indirect_registers.base_vertex, 0u);
    EXPECT_EQ(state.draws[0].indirect_registers.start_instance, kUserData + 8);
    EXPECT_EQ(state.draws[1].indirect_registers.base_vertex, kUserData + 2);
    EXPECT_EQ(state.draws[1].indirect_registers.start_instance, kUserData + 3);
}

TEST(IndirectDraw, TheStartValuesAreInTheNamedRegisters) {
    alignas(4) const std::array<uint32_t, 4> arguments{6, 1, 9, 0x55555555};
    const GpuState state = registers_of_the_draw();
    GpuState::Draw draw;
    draw.indirect = true;
    draw.indirect_args_addr = address_of(arguments.data());
    draw.indirect_registers = IndirectDrawRegisters::from_modifier(0x40280805);   // 4 and 5
    GpuState::Draw resolved;
    ASSERT_EQ(resolve_indirect_draw_arguments(state, draw, resolved), IndirectDrawResult::Ready);
    EXPECT_EQ(resolved.index_count, 6u);
    EXPECT_EQ(resolved.instance_count, 1u);
    EXPECT_FALSE(resolved.indirect);
    ASSERT_NE(resolved.state, nullptr);
    EXPECT_EQ(user_word(resolved, 4), 9u);
    EXPECT_EQ(user_word(resolved, 5), 0x55555555u);
    EXPECT_EQ(user_word(resolved, 3), 0x103u);
    EXPECT_EQ(user_word(resolved, 6), 0x106u);
    // The program adds the start vertex; adding it here as well would count it twice.
    EXPECT_TRUE(resolved.has_vertex_offset_override);
    EXPECT_EQ(resolved.indirect_vertex_offset, 0);
    EXPECT_EQ(resolved.delivered_base_vertex, 9u);
    EXPECT_EQ(state.sh.at(kUserData + 4), 0x104u) << "the next draw keeps its own registers";
}

TEST(IndirectDraw, AnIndexedDrawStartsAtItsIndex) {
    alignas(4) const std::array<uint32_t, 5> arguments{3, 2, 4, 632, 7};
    const std::array<uint16_t, 8> indices{};
    GpuState state = registers_of_the_draw();
    state.index_type = 0;
    GpuState::Draw draw;
    draw.indexed = true;
    draw.indirect = true;
    draw.index_base = address_of(indices.data());
    draw.indirect_args_addr = address_of(arguments.data());
    draw.indirect_registers = IndirectDrawRegisters::from_modifier(0x40481005);   // 8 and 9
    draw.indirect_registers.start_index = kUserData + 10;
    GpuState::Draw resolved;
    ASSERT_EQ(resolve_indirect_draw_arguments(state, draw, resolved), IndirectDrawResult::Ready);
    EXPECT_EQ(resolved.index_addr, draw.index_base + 4 * sizeof(uint16_t));
    EXPECT_EQ(resolved.instance_count, 2u);
    EXPECT_EQ(user_word(resolved, 8), 632u);
    EXPECT_EQ(user_word(resolved, 9), 7u);
    EXPECT_EQ(user_word(resolved, 10), 4u);
}

TEST(IndirectDraw, StartValuesNobodyAskedForDoNotStopTheDraw) {
    alignas(4) const std::array<uint32_t, 4> arguments{3, 1, 5, 7};
    const GpuState state = registers_of_the_draw();
    GpuState::Draw draw;
    draw.indirect = true;
    draw.indirect_args_addr = address_of(arguments.data());
    GpuState::Draw resolved;
    ASSERT_EQ(resolve_indirect_draw_arguments(state, draw, resolved), IndirectDrawResult::Ready);
    EXPECT_EQ(resolved.index_count, 3u);
    EXPECT_EQ(resolved.state, draw.state);
    EXPECT_EQ(resolved.indirect_vertex_offset, 0);
}

TEST(IndirectDraw, AnEmptyDrawIsNotALostOne) {
    alignas(4) const std::array<uint32_t, 4> empty{0, 1, 0, 0};
    const GpuState state;
    GpuState::Draw draw;
    GpuState::Draw resolved;
    draw.indirect = true;
    draw.indirect_args_addr = address_of(empty.data());
    EXPECT_EQ(resolve_indirect_draw_arguments(state, draw, resolved), IndirectDrawResult::Nothing);
    draw.indirect_args_addr = 0;
    EXPECT_EQ(resolve_indirect_draw_arguments(state, draw, resolved), IndirectDrawResult::Invalid);
    alignas(4) const std::array<uint32_t, 4> huge{1u << 21, 1, 0, 0};
    draw.indirect_args_addr = address_of(huge.data());
    EXPECT_EQ(resolve_indirect_draw_arguments(state, draw, resolved), IndirectDrawResult::Invalid);
}

}   // namespace
}   // namespace prosper::gpu
