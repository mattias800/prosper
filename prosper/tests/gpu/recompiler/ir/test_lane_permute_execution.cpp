// DS_PERMUTE_B32, and a Wave32 program that takes a number in VCC as one bit per lane: both are in the
// primitive shader of Nanite. The real recompiler, run by the SPIR-V interpreter.
#include "gpu/recompiler/ir/vector_lane_harness.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

using namespace prosper::test::ir;

namespace {

// S0 is the byte address, S1 the word that is sent.
std::vector<uint32_t> permute(uint32_t offset) {
    return {0xdac80000u | offset, (kVdst << 24) | (kVsrc1 << 8) | kVsrc0};
}

// The manual's loop over the lanes of one half of 32.
std::vector<uint32_t> permuted(const LaneInputs& in, uint32_t offset) {
    std::vector<uint32_t> received(in.lanes());
    for (uint32_t lane = 0; lane < in.lanes(); ++lane)
        if (in.active[lane])
            received[(lane & ~31u) | (((in.s0[lane] + offset) >> 2) & 31u)] = in.s1[lane];
    for (uint32_t lane = 0; lane < in.lanes(); ++lane)
        if (!in.active[lane]) received[lane] = in.old_d[lane];
    return received;
}

// Only a host subgroup that is the guest wave can scatter.
LaneRun run_native(const std::vector<uint32_t>& op, const LaneInputs& in, uint32_t wave) {
    auto program = lane_program(op, wave, wave);
    program.config.native_subgroup_size = wave;
    const uint64_t address = lane_harness_address();
    const auto module = prosper::gpu::recompile_compute(
        program.code.data(), program.code.size(), &program.table, program.config,
        {prosper::gpu::RecompileDiagnosticStage::Compute, address});
    if (module.empty())
        return {{}, "refused: " + prosper::gpu::last_terminal_reject_reason(address)};
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = wave;
    auto out = vm.run_buffers(wave, {{3, lane_buffer(in)}}, 3);
    out.resize(wave);
    return {out, vm.error};
}

TEST(LanePermute, SendsEachDwordToTheLaneItsAddressNames) {
    for (const uint32_t wave : {32u, 64u})
        for (const uint32_t offset : {0u, 4u, 0x7eu}) {
            SCOPED_TRACE(::testing::Message() << "wave=" << wave << " offset=" << offset);
            LaneInputs in = lane_inputs(0x1234 + offset, wave);
            // Reversed, with a few lanes that send to the same one and some that nobody sends to.
            for (uint32_t lane = 0; lane < wave; ++lane)
                in.s0[lane] = lane % 5 == 0 ? 28u : ((wave - 1 - lane) * 4u) + lane % 4;
            in.s0[7] = 0xffffffffu;   // the addition wraps
            const LaneRun run = run_native(permute(offset), in, wave);
            ASSERT_TRUE(run.error.empty()) << run.error;
            EXPECT_EQ(run.d, permuted(in, offset));
        }
}

TEST(LanePermute, WithoutTheNativeWaveItIsRefusedByName) {
    const LaneRun run = run_vector_op_per_lane(permute(0), lane_inputs(5, 32), 32);
    EXPECT_NE(run.error.find("ds-permute-needs-native-wave"), std::string::npos) << run.error;
}

TEST(LanePermute, NobodySendingLeavesZero) {
    LaneInputs in = lane_inputs(5, 32);
    in.active.assign(32, true);
    in.s0.assign(32, 12);   // all to lane 3, where the last one wins
    const LaneRun run = run_native(permute(0), in, 32);
    ASSERT_TRUE(run.error.empty()) << run.error;
    std::vector<uint32_t> expected(32);
    expected[3] = in.s1[31];
    EXPECT_EQ(run.d, expected);
}

constexpr uint32_t kBits = 0xa5c3f00du;
bool bit_of(uint32_t lane) {
    return (kBits >> lane) & 1u;
}

// s_mov_b32 vcc_lo or vcc_hi, kBits before a vector instruction that takes a lane mask there.
TEST(NumberAsLaneMask, AWave32InstructionTakesTheBitOfItsLane) {
    constexpr uint32_t kToLo = 0xbeea03ffu, kToHi = 0xbeeb03ffu;
    constexpr uint32_t kSources = (256 + kVsrc1) << 9 | (256 + kVsrc0);
    const auto from = [](uint32_t word) { return word << 18 | kSources; };
    struct Arm {
        const char* name;
        std::vector<uint32_t> code;
        bool carry;
    };
    const Arm arms[] = {
        {"v_add_co_ci_u32_e32", {kToLo, kBits, vop2(0x28)}, true},
        {"v_cndmask_b32_e32", {kToLo, kBits, vop2(0x01)}, false},
        {"v_add_co_ci_u32_e64 vcc_lo", {kToLo, kBits, 0xd5286a01u, from(106)}, true},
        {"v_add_co_ci_u32_e64 vcc_hi", {kToHi, kBits, 0xd5286a01u, from(107)}, true},
        {"v_cndmask_b32_e64 vcc_hi", {kToHi, kBits, 0xd5010001u, from(107)}, false},
    };
    const LaneInputs in = lane_inputs(77, 32);
    for (const Arm& arm : arms) {
        SCOPED_TRACE(arm.name);
        const LaneRun run = run_vector_op_per_lane(arm.code, in, 32);
        ASSERT_TRUE(run.error.empty()) << run.error;
        ASSERT_EQ(run.d.size(), 32u);
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const uint32_t picked = bit_of(lane) ? in.s1[lane] : in.s0[lane];
            const uint32_t sum = in.s0[lane] + in.s1[lane] + (bit_of(lane) ? 1u : 0u);
            const uint32_t result = arm.carry ? sum : picked;
            EXPECT_EQ(run.d[lane], in.active[lane] ? result : in.old_d[lane]) << "lane " << lane;
        }
    }
}

}   // namespace
