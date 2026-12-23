// What a pixel program knows about SCC, and about the registers selected with it.
//
// Unreal's light loop keeps its counter in VCC_HI, picks this lap's radius with
// `s_cmp_eq_u32 vcc_hi, N; s_cselect_b32 vcc_lo, ...`, compares it, and leaves through an EXECZ
// break before it stores the next counter. Two facts have to survive for it to compile: a
// condition computed from the counter is as good as the counter, and the back edge is reached only
// by the lanes that did not break.
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "fixtures/inactive_old_word_values.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <vector>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kNop = 0xbf800000u;
constexpr uint32_t kNextCounter = 0xbeeb0304u;   // s_mov_b32 vcc_hi, s4
constexpr uint32_t kNoCounter = 0xbeeb033cu;   // s_mov_b32 vcc_hi, s60, which nothing wrote
constexpr uint32_t kSkipToBackEdge = 0xbf850004u;   // s_cbranch_scc1 -> 27
constexpr uint32_t kSkipOne = 0xbf850001u;   // s_cbranch_scc1 +1

// `distance` is the same in every lane, so that all of them leave the loop together.
std::vector<uint32_t> light_loop(uint32_t before_break = kNop, uint32_t next = kNextCounter,
                                 uint32_t distance = 0) {
    return {
        0xd7650007u,
        0x000100c1u,
        0xd7660007u,
        0x00020ec1u,   // 0 v7 = lane id
        0x7e0a0280u + distance,
        0x7e0a0d05u,   // 4 v5 = float(distance)
        0xbe8003f0u,
        0xbe8103f4u,
        0xbe8203f6u,   // 6 s0, s1, s2 = 0.5, 2.0, 4.0
        0x7e100283u,
        0x7e0c0280u,   // 9 v8 = 3, v6 = 0
        0xbeeb0380u,   // 11 s_mov_b32 vcc_hi, 0
        0xbe88047eu,   // 12 s_mov_b64 s[8:9], exec
        0x7da80d08u,   // 13 loop: v_cmpx_gt_u32 v8, v6
        0xbf88000du,   // 14 s_cbranch_execz -> 28
        0x7e0c026bu,   // 15 v_mov_b32 v6, vcc_hi
        0xbf06816bu,
        0x856a0001u,   // 16 vcc_lo = vcc_hi == 1 ? s1 : s0
        0xbf06826bu,
        0x856a6a02u,   // 18 vcc_lo = vcc_hi == 2 ? s2 : vcc_lo
        0x8104816bu,   // 20 s_add_i32 s4, vcc_hi, 1
        0x7c080a6au,   // 21 v_cmp_gt_f32 vcc, vcc_lo, v5
        before_break,   // 22
        0x8afe6a7eu,   // 23 s_andn2_b64 exec, exec, vcc
        0xbf880003u,   // 24 s_cbranch_execz -> 28
        next,   // 25
        kNop,   // 26
        0xbf82fff1u,   // 27 s_branch -> 13
        0xbefe0408u,   // 28 s_mov_b64 exec, s[8:9]
        0x7e000d06u,   // 29 v_cvt_f32_u32 v0, v6
        0x7e0602f2u,
        0xf800180fu,
        0x03000000u,
        0xbf810000u,
    };
}

constexpr uint32_t kFortyLanes = 0x7d880ea8u;   // v_cmp_gt_u32 vcc, 40, v7
constexpr uint32_t kAllLanes = 0x7d880ec0u;   // v_cmp_gt_u32 vcc, 64, v7
constexpr uint32_t kMaskOfVcc = 0x878c086au;   // s_and_b64 s[12:13], vcc, s[8:9]
constexpr uint32_t kDiffersFromExec = 0xbf13080cu;   // s_cmp_lg_u64 s[12:13], s[8:9]

// Red is 1 when the compare sets SCC and 2 when it does not.
std::vector<uint32_t> mask_compare(uint32_t predicate, uint32_t mask, uint32_t compare) {
    return {
        0xd7650007u, 0x000100c1u, 0xd7660007u, 0x00020ec1u,   // v7 = lane id
        0xbe88047eu,   // s_mov_b64 s[8:9], exec
        predicate,   mask,        compare,
        0x7e0002f4u,   // v_mov_b32 v0, 2.0
        0xbf840001u,   // s_cbranch_scc0 +1
        0x7e0002f2u,   // v_mov_b32 v0, 1.0
        0x7e0602f2u, 0xf800180fu, 0x03000000u, 0xbf810000u,
    };
}

std::vector<uint32_t> compile(const std::vector<uint32_t>& code) {
    return recompile_fragment(code.data(), code.size(), nullptr);
}

std::vector<float> red(const std::vector<uint32_t>& code) {
    const auto module = compile(code);
    if (module.empty()) return {};
    const std::vector<float> none(64, 0.0f);
    std::vector<float> out;
    for (const auto& pixel : prosper::test::inactive_old_word::values(module, none, none, false))
        out.push_back(std::bit_cast<float>(pixel[0]));
    return out;
}
}   // namespace

TEST(ScalarConditionMarks, ALoopCounterSelectsThisLapsValue) {
    const std::array<float, 4> lap{0.0f, 1.0f, 2.0f, 2.0f};   // 0.5 > 0; 2 > 1; 4 > 2; 4 > 3
    for (uint32_t distance = 0; distance < lap.size(); ++distance)
        EXPECT_EQ(red(light_loop(kNop, kNextCounter, distance)),
                  std::vector<float>(64, lap[distance]))
            << distance;
}

TEST(ScalarConditionMarks, ACounterNobodyWroteIsRefusedOnTheBackEdge) {
    EXPECT_TRUE(compile(light_loop(kNop, kNoCounter)).empty());
}

// VCC_HI is half of the compare's mask on a path that goes round again without the new counter.
TEST(ScalarConditionMarks, AnotherPathToTheBackEdgeStillCounts) {
    EXPECT_TRUE(compile(light_loop(kSkipToBackEdge)).empty());   // around the break
    // Behind the break, around the store.
    auto code = light_loop();
    code[25] = kSkipOne;
    code[26] = kNextCounter;
    EXPECT_TRUE(compile(code).empty());
}

TEST(ScalarConditionMarks, ACompareOfTwoLaneMasksDefinesScc) {
    const auto some = red(mask_compare(kFortyLanes, kMaskOfVcc, kDiffersFromExec));
    EXPECT_EQ(some, std::vector<float>(64, 1.0f));
    const auto all = red(mask_compare(kAllLanes, kMaskOfVcc, kDiffersFromExec));
    EXPECT_EQ(all, std::vector<float>(64, 2.0f));
}

// One path narrows the saved mask again. Nobody can say which numbers s[12:13] holds after the
// join, but every lane still knows its own bit.
TEST(ScalarConditionMarks, ACompareOfAJoinedLaneMaskDefinesScc) {
    const auto joined = [](uint32_t predicate) {
        auto code = mask_compare(predicate, kMaskOfVcc, kDiffersFromExec);
        const std::array<uint32_t, 3> narrow_again{
            0xbf068080u,   // s_cmp_eq_u32 0, 0
            0xbf840001u,   // s_cbranch_scc0 +1
            0x878c080cu,   // s_and_b64 s[12:13], s[12:13], s[8:9]
        };
        code.insert(code.begin() + 7, narrow_again.begin(), narrow_again.end());
        return red(code);
    };
    EXPECT_EQ(joined(kFortyLanes), std::vector<float>(64, 1.0f));
    EXPECT_EQ(joined(kAllLanes), std::vector<float>(64, 2.0f));
}

TEST(ScalarConditionMarks, AMaskSelectedWithAnSccNobodyWroteIsRefused) {
    const auto select = [](uint32_t before) {
        return std::vector<uint32_t>{
            before,
            0x7e0202f2u,   // v_mov_b32 v1, 1.0
            0x85ea80c1u,   // s_cselect_b64 vcc, -1, 0
            0x020002f4u,   // v_cndmask_b32 v0, 2.0, v1, vcc
            0x7e0602f2u, 0xf800180fu, 0x03000000u, 0xbf810000u,
        };
    };
    EXPECT_EQ(red(select(0xbf068080u)), std::vector<float>(64, 1.0f));   // s_cmp_eq_u32 0, 0
    EXPECT_EQ(red(select(0xbf078080u)), std::vector<float>(64, 2.0f));   // s_cmp_lg_u32 0, 0
    EXPECT_TRUE(compile(select(0xbf060000u)).empty());   // s_cmp_eq_u32 s0, s0: nobody wrote s0
    EXPECT_TRUE(compile(select(kNop)).empty());
}

// A native program keeps no numbers for a mask that is only used as one. The compare does not need
// them; whoever reads s12 as a number does.
TEST(ScalarConditionMarks, AMaskWithoutStoredWordsStillDefinesScc) {
    RegState rs;
    rs.vector_wave_size = 64;
    rs.sreg_bool[12] = 7;
    rs.unavailable_saved_mask_words = {12, 13};
    const auto compare = rdna2_decode_one(&kDiffersFromExec, 1);   // against s[8:9]
    rs.sreg[8] = rs.sreg[9] = 8;
    const auto marks = [&] { return snapshot_saved_b64_masks(rs, compare); };
    EXPECT_FALSE(marks().condition_marks.placeholder);
    EXPECT_TRUE(marks().source_marks.placeholder);

    rs.sreg_merge_placeholder.insert(13);   // a join lost the mask itself
    EXPECT_TRUE(marks().condition_marks.placeholder);
    rs.sreg_merge_placeholder.clear();
    rs.sreg_merge_placeholder.insert(9);   // the other operand
    EXPECT_TRUE(marks().condition_marks.placeholder);
    rs.sreg_merge_placeholder.clear();
    rs.sreg_bool_b32.insert(12);   // half of a pair is no 64-lane mask
    EXPECT_TRUE(marks().condition_marks.placeholder);
}
