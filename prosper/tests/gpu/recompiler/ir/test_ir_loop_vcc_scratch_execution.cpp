// VCC_LO as a scalar scratch word inside a loop, computed from the loop's own counter. The word is
// data in every lap, so the write needs no lane mask and must not be refused for lacking one.
#include "gpu/recompiler/ir/vector_lane_harness.hpp"

#include <gtest/gtest.h>

namespace {
using namespace prosper::gpu;
using namespace prosper::test::ir;

LaneProgram native_program(std::vector<uint32_t> words) {
    // A second loop: a program with one takes the counted form, which the harness's narrowed EXEC
    // cannot enter.
    words.insert(words.end(), {0xbeda0380, 0x805a815a, 0xbf0a835a, 0xbf85fffd});
    LaneProgram program = lane_program(words, 64, 64);
    program.config.native_subgroup_size = 64;
    return program;
}

// for (s20 = 0; s20 < 8; ++s20) if ((s20 & 1) == 1) s22 += 5;   v1 = s22
TEST(IrLoopVccScratchExecution, ACountersLowBitsInVccLoAreData) {
    const LaneProgram p = native_program({
        0xbe940380,   // s_mov_b32 s20, 0
        0xbe960380,   // s_mov_b32 s22, 0
        0x876a8114,   // s_and_b32 vcc_lo, s20, 1
        0x81148114,   // s_add_i32 s20, s20, 1
        0xbf066a81,   // s_cmp_eq_u32 1, vcc_lo
        0x85178085,   // s_cselect_b32 s23, 5, 0
        0x81161716,   // s_add_i32 s22, s22, s23
        0xbf0a8814,   // s_cmp_lt_u32 s20, 8
        0xbf85fff9,   // s_cbranch_scc1 the s_and
        0x7e020216,   // v_mov_b32 v1, s22
    });
    const uint64_t address = lane_harness_address();
    const auto module = recompile_compute(p.code.data(), p.code.size(), &p.table, p.config,
                                          {RecompileDiagnosticStage::Compute, address});
    ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(address);
    const LaneInputs in = lane_inputs(0x51u);
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = 64;
    const auto out = vm.run_buffers(64, {{3, lane_buffer(in)}}, 3);
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    for (uint32_t lane = 0; lane < 64; ++lane)
        if (in.active[lane]) EXPECT_EQ(out[lane], 20u) << "lane " << lane;
}

// The same read of a carried word the back edge replaces with a launch register nothing describes.
TEST(IrLoopVccScratchExecution, AWordLostOnTheBackEdgeIsStillRefused) {
    LaneProgram p = native_program({
        0xbe940380,   // s_mov_b32 s20, 0
        0xbe950380,   // s_mov_b32 s21, 0
        0xbe960380,   // s_mov_b32 s22, 0
        0x876a8114,   // s_and_b32 vcc_lo, s20, 1
        0xbe940305,   // s_mov_b32 s20, s5
        0x81158115,   // s_add_i32 s21, s21, 1
        0xbf066a81,   // s_cmp_eq_u32 1, vcc_lo
        0x85178085,   // s_cselect_b32 s23, 5, 0
        0x81161716,   // s_add_i32 s22, s22, s23
        0xbf0a8815,   // s_cmp_lt_u32 s21, 8
        0xbf85fff8,   // s_cbranch_scc1 the s_and
        0x7e020216,   // v_mov_b32 v1, s22
    });
    p.config.dispatch_launch.known = 0;
    const uint64_t address = lane_harness_address();
    EXPECT_TRUE(recompile_compute(p.code.data(), p.code.size(), &p.table, p.config,
                                  {RecompileDiagnosticStage::Compute, address})
                    .empty());
    EXPECT_NE(last_terminal_reject_reason(address).find("fabricated on the back edge"),
              std::string::npos)
        << last_terminal_reject_reason(address);
}
}   // namespace
