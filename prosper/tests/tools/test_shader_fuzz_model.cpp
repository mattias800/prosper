// The fuzzer's reference model is only worth something if it is right, so every value here was worked
// out by hand from the ISA, and the machine words come from LLVM's assembler. Nothing in this file asks
// the recompiler anything.
#include "shader_fuzz/generate.hpp"
#include "shader_fuzz/model.hpp"
#include "shader_fuzz/wave32.hpp"
#include "shader_fuzz/program.hpp"
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <array>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace prosper::shader_fuzz;
using Status = WaveResult::Status;

struct Encoded {
    const char* text;
    Words words;
};
// llvm-mc -triple=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize64 -show-encoding
const std::vector<Encoded>& encoded() {
    static const std::vector<Encoded> table = {
        {"s_mov_b32 s5, s6", {0xbe850306u}},
        {"s_mov_b64 s[14:15], exec", {0xbe8e047eu}},
        {"s_cmov_b32 vcc_hi, -3", {0xbeeb05c3u}},
        {"s_cmov_b64 vcc, s[16:17]", {0xbeea0610u}},
        {"s_not_b32 s20, vcc_lo", {0xbe94076au}},
        {"s_not_b64 vcc, s[14:15]", {0xbeea080eu}},
        {"s_wqm_b32 exec_lo, exec_lo", {0xbefe097eu}},
        {"s_wqm_b64 exec, exec", {0xbefe0a7eu}},
        {"s_brev_b32 s20, s21", {0xbe940b15u}},
        {"s_bcnt1_i32_b32 s20, s21", {0xbe940f15u}},
        {"s_bcnt1_i32_b64 s20, vcc", {0xbe94106au}},
        {"s_ff1_i32_b32 s20, s21", {0xbe941315u}},
        {"s_ff1_i32_b64 s20, s[14:15]", {0xbe94140eu}},
        {"s_flbit_i32_b32 s20, s21", {0xbe941515u}},
        {"s_flbit_i32_b64 s20, exec", {0xbe94167eu}},
        {"s_and_saveexec_b32 s40, s14", {0xbea83c0eu}},
        {"s_or_saveexec_b32 s40, s14", {0xbea83d0eu}},
        {"s_xor_saveexec_b32 s40, s14", {0xbea83e0eu}},
        {"s_andn2_saveexec_b32 s40, s14", {0xbea83f0eu}},
        {"s_orn2_saveexec_b32 s40, s14", {0xbea8400eu}},
        {"s_nand_saveexec_b32 s40, s14", {0xbea8410eu}},
        {"s_nor_saveexec_b32 s40, s14", {0xbea8420eu}},
        {"s_xnor_saveexec_b32 s40, s14", {0xbea8430eu}},
        {"s_andn1_saveexec_b32 s40, s14", {0xbea8440eu}},
        {"s_orn1_saveexec_b32 s40, s14", {0xbea8450eu}},
        {"s_and_saveexec_b64 s[40:41], vcc", {0xbea8246au}},
        {"s_or_saveexec_b64 s[40:41], s[14:15]", {0xbea8250eu}},
        {"s_xor_saveexec_b64 s[40:41], s[14:15]", {0xbea8260eu}},
        {"s_andn2_saveexec_b64 s[40:41], s[14:15]", {0xbea8270eu}},
        {"s_orn2_saveexec_b64 s[40:41], s[14:15]", {0xbea8280eu}},
        {"s_nand_saveexec_b64 s[40:41], s[14:15]", {0xbea8290eu}},
        {"s_nor_saveexec_b64 s[40:41], s[14:15]", {0xbea82a0eu}},
        {"s_xnor_saveexec_b64 s[40:41], s[14:15]", {0xbea82b0eu}},
        {"s_andn1_saveexec_b64 s[40:41], s[14:15]", {0xbea8370eu}},
        {"s_orn1_saveexec_b64 s[40:41], s[14:15]", {0xbea8380eu}},
        {"s_add_u32 s20, s21, 0x12345678", {0x8014ff15u, 0x12345678u}},
        {"s_sub_u32 s20, 64, s22", {0x809416c0u}},
        {"s_add_i32 s30, s30, 1", {0x811e811eu}},
        {"s_sub_i32 s20, s21, -16", {0x8194d015u}},
        {"s_addc_u32 s20, s21, s22", {0x82141615u}},
        {"s_subb_u32 s20, s21, s22", {0x82941615u}},
        {"s_min_u32 s20, s21, s22", {0x83941615u}},
        {"s_max_u32 s20, s21, s22", {0x84941615u}},
        {"s_cselect_b32 s20, 1, 0", {0x85148081u}},
        {"s_cselect_b64 s[14:15], vcc, 0", {0x858e806au}},
        {"s_and_b32 vcc_lo, s20, 7", {0x876a8714u}},
        {"s_and_b64 exec, exec, s[42:43]", {0x87fe2a7eu}},
        {"s_or_b32 s20, s21, s22", {0x88141615u}},
        {"s_or_b64 exec, exec, s[14:15]", {0x88fe0e7eu}},
        {"s_xor_b32 s20, s21, s22", {0x89141615u}},
        {"s_xor_b64 exec, s[40:41], exec", {0x89fe7e28u}},
        {"s_andn2_b32 s20, s21, s22", {0x8a141615u}},
        {"s_andn2_b64 s[42:43], s[42:43], vcc", {0x8aaa6a2au}},
        {"s_orn2_b32 s20, s21, s22", {0x8b141615u}},
        {"s_orn2_b64 s[14:15], s[16:17], exec", {0x8b8e7e10u}},
        {"s_nand_b32 s20, s21, s22", {0x8c141615u}},
        {"s_nor_b32 s20, s21, s22", {0x8d141615u}},
        {"s_xnor_b32 s20, s21, s22", {0x8e141615u}},
        {"s_nand_b64 s[14:15], s[16:17], s[18:19]", {0x8c8e1210u}},
        {"s_nor_b64 s[14:15], s[16:17], s[18:19]", {0x8d8e1210u}},
        {"s_xnor_b64 s[14:15], s[16:17], s[18:19]", {0x8e8e1210u}},
        {"s_lshl_b32 s20, s21, 3", {0x8f148315u}},
        {"s_lshl_b64 s[14:15], vcc, 33", {0x8f8ea16au}},
        {"s_lshr_b32 s20, s21, 3", {0x90148315u}},
        {"s_lshr_b64 s[14:15], s[16:17], s20", {0x908e1410u}},
        {"s_ashr_i32 s20, s21, 3", {0x91148315u}},
        {"s_bfm_b32 s20, 5, 2", {0x92148285u}},
        {"s_bfm_b64 vcc, 40, 4", {0x92ea84a8u}},
        {"s_mul_i32 s20, s21, s22", {0x93141615u}},
        {"s_bfe_u32 s20, vcc_lo, 0x80004", {0x9394ff6au, 0x00080004u}},
        {"s_bfe_u64 s[14:15], vcc, 0x200020", {0x948eff6au, 0x00200020u}},
        {"s_cmp_eq_u32 s20, 7", {0xbf068714u}},
        {"s_cmp_lg_u32 s20, s21", {0xbf071514u}},
        {"s_cmp_gt_u32 s20, 7", {0xbf088714u}},
        {"s_cmp_lt_u32 s30, 3", {0xbf0a831eu}},
        {"s_cmp_lt_i32 s20, -1", {0xbf04c114u}},
        {"s_bitcmp1_b32 s20, 4", {0xbf0d8414u}},
        {"s_cmp_eq_u64 s[14:15], vcc", {0xbf126a0eu}},
        {"s_cmp_lg_u64 exec, 0", {0xbf13807eu}},
        {"v_mov_b32_e32 v3, 0", {0x7e060280u}},
        {"v_mov_b32_e32 v3, vcc_lo", {0x7e06026au}},
        {"v_readfirstlane_b32 s20, v9", {0x7e280509u}},
        {"v_and_b32_e32 v9, 3, v0", {0x36120083u}},
        {"v_or_b32_e32 v1, v2, v4", {0x38020902u}},
        {"v_xor_b32_e32 v3, s20, v3", {0x3a060614u}},
        {"v_add_nc_u32_e32 v1, 40, v0", {0x4a0200a8u}},
        {"v_sub_nc_u32_e32 v1, v2, v4", {0x4c020902u}},
        {"v_lshrrev_b32_e32 v1, 3, v2", {0x2c020483u}},
        {"v_lshlrev_b32_e32 v3, 1, v3", {0x34060681u}},
        {"v_cndmask_b32_e32 v1, 0, v2, vcc", {0x02020480u}},
        {"v_add_co_ci_u32_e32 v1, vcc, v2, v4, vcc", {0x50020902u}},
        {"v_cndmask_b32_e64 v1, v2, v4, s[14:15]", {0xd5010001u, 0x003a0902u}},
        {"v_mbcnt_lo_u32_b32 v0, -1, 0", {0xd7650000u, 0x000100c1u}},
        {"v_lshrrev_b64 v[1:2], v12, vcc", {0xd7000001u, 0x0000d50cu}},
        {"v_lshlrev_b64 v[1:2], v12, vcc", {0xd6ff0001u, 0x0000d50cu}},
        {"v_ashrrev_i64 v[1:2], v12, vcc", {0xd7010001u, 0x0000d50cu}},
        {"v_mbcnt_hi_u32_b32 v0, -1, v0", {0xd7660000u, 0x000200c1u}},
        {"v_readlane_b32 s20, v1, 5", {0xd7600014u, 0x00010b01u}},
        {"v_writelane_b32 v1, s20, s21", {0xd7610001u, 0x00002a14u}},
        {"v_mov_b32_sdwa v1, v2 dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:WORD_0",
         {0x7e0202f9u, 0x00041402u}},
        {"v_mov_b32_sdwa v1, v2 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:WORD_0",
         {0x7e0202f9u, 0x00041502u}},
        {"v_cmp_lt_u32_e32 vcc, 5, v0", {0x7d820085u}},
        {"v_cmp_eq_u32_e32 vcc, s20, v9", {0x7d841214u}},
        {"v_cmp_le_u32_e32 vcc, 5, v0", {0x7d860085u}},
        {"v_cmp_gt_u32_e32 vcc, 40, v0", {0x7d8800a8u}},
        {"v_cmp_ne_u32_e32 vcc, 5, v0", {0x7d8a0085u}},
        {"v_cmpx_lt_u32_e32 s30, v0", {0x7da2001eu}},
        {"v_cmpx_eq_u32_e32 5, v0", {0x7da40085u}},
        {"v_cmpx_le_u32_e32 5, v0", {0x7da60085u}},
        {"v_cmpx_gt_u32_e32 40, v0", {0x7da800a8u}},
        {"v_cmpx_ne_u32_e32 5, v0", {0x7daa0085u}},
        {"v_cmp_lt_u32_e64 s[14:15], 5, v0", {0xd4c1000eu, 0x00020085u}},
        {"v_cmp_eq_u32_e64 s[14:15], s20, v9", {0xd4c2000eu, 0x00021214u}},
        {"v_cmp_le_u32_e64 vcc, 5, v0", {0xd4c3006au, 0x00020085u}},
        {"v_cmp_gt_u32_e64 s[18:19], 40, v1", {0xd4c40012u, 0x000202a8u}},
        {"v_cmp_ne_u32_e64 s[14:15], 5, v0", {0xd4c5000eu, 0x00020085u}},
        {"v_cmp_lt_u64_e64 s[4:5], s[6:7], vcc", {0xd4e10004u, 0x0000d406u}},
        {"v_cmp_eq_u64_e64 s[4:5], s[6:7], vcc", {0xd4e20004u, 0x0000d406u}},
        {"v_cmp_le_u64_e64 s[4:5], s[6:7], vcc", {0xd4e30004u, 0x0000d406u}},
        {"v_cmp_gt_u64_e64 s[4:5], s[6:7], vcc", {0xd4e40004u, 0x0000d406u}},
        {"v_cmp_ne_u64_e64 s[4:5], s[6:7], vcc", {0xd4e50004u, 0x0000d406u}},
        {"v_cmp_ge_u64_e64 vcc, 0, s[8:9]", {0xd4e6006au, 0x00001080u}},
        {"ds_write_addtid_b32 v5", {0xdac00000u, 0x00000500u}},
        {"ds_write_addtid_b32 v6 offset:256", {0xdac00100u, 0x00000600u}},
        {"ds_read_addtid_b32 v1 offset:256", {0xdac40100u, 0x01000000u}},
        {"buffer_store_dword v3, v0, s[8:11], 0 idxen", {0xe0702000u, 0x80020300u}},
        {"buffer_store_dword v5, v0, s[8:11], 0 idxen offset:256", {0xe0702100u, 0x80020500u}},
        {"buffer_load_dword v5, v0, s[8:11], 0 idxen offset:512", {0xe0302200u, 0x80020500u}},
    };
    return table;
}

Program parsed(const std::string& text) {
    std::string error;
    auto program = parse(text, error);
    EXPECT_TRUE(program) << error;
    return program.value_or(Program{});
}

// v3 of every lane after `text`, on a wave whose v0 is the lane number.
WaveResult wave(const std::string& text) {
    return run_model(parsed(text), {.slots = 2, .fill = 7, .lane_in_v0 = true, .exports_v3 = true});
}

void expect_lanes(const std::string& text, const std::function<uint32_t(uint32_t)>& want) {
    const auto result = wave(text);
    ASSERT_EQ(result.status, Status::Finished) << result.why << "\n" << text;
    for (uint32_t lane = 0; lane < kLanes; ++lane)
        ASSERT_EQ(result.exported[lane], want(lane)) << "lane " << lane << "\n" << text;
}

// A scalar computation whose answer is s20.
void expect_scalar(const std::string& text, uint32_t want) {
    expect_lanes(text + "\nv_mov_b32_e32 v3, s20\n", [&](uint32_t) { return want; });
}
}   // namespace

TEST(ShaderFuzzProgram, EncodesWhatLlvmEncodesAndPrintsWhatItReads) {
    std::set<Op> seen;
    for (const auto& [text, words] : encoded()) {
        const auto program = parsed(text);
        ASSERT_EQ(program.size(), 1u) << text;
        EXPECT_EQ(encode(program), words) << text;
        EXPECT_EQ(parsed(to_text(program)), program)
            << text << " came back as " << to_text(program);
        seen.insert(program.front().op);
    }
    // Labels and branches are below; every other instruction the generator can use is in the table.
    for (auto op = static_cast<size_t>(Op::SMov32); op < static_cast<size_t>(Op::Count); ++op)
        EXPECT_TRUE(seen.contains(static_cast<Op>(op))) << info(static_cast<Op>(op)).text;
}

TEST(ShaderFuzzProgram, BranchesCountWordsFromTheNextInstruction) {
    const auto program = parsed("top:\ns_mov_b32 s5, 0x12345678\ns_cbranch_scc1 end\n"
                                "s_cbranch_execnz top\nend:\n");
    // The literal is a word of its own: +1 to the end, -4 to the top.
    EXPECT_EQ(encode(program), (Words{0xbe8503ffu, 0x12345678u, 0xbf850001u, 0xbf89fffcu}));
    EXPECT_FALSE(encode(parsed("s_branch nowhere\n")));
}

TEST(ShaderFuzzProgram, RefusesTextItDoesNotKnow) {
    std::string error;
    EXPECT_FALSE(parse("s_mov_b32 s5, s6\ns_frobnicate s1\n", error));
    EXPECT_EQ(error, "cannot read: s_frobnicate s1");
    EXPECT_FALSE(parse("s_mov_b32 s5\n", error));
    EXPECT_FALSE(parse("s_mov_b32 s5, q7\n", error));
}

TEST(ShaderFuzzModel, AddsAndSubtractsWithTheRightCarryAndOverflow) {
    const auto scalar = [](Op op, uint32_t a, uint32_t b, bool scc, uint32_t value, bool out) {
        const auto result = eval_scalar(op, a, b, scc);
        EXPECT_EQ(result.value, value) << info(op).text;
        EXPECT_EQ(result.scc, out) << info(op).text;
    };
    scalar(Op::SAddU32, 0xffffffffu, 1, false, 0, true);
    scalar(Op::SAddU32, 0x7fffffffu, 1, false, 0x80000000u, false);
    scalar(Op::SAddI32, 0x7fffffffu, 1, false, 0x80000000u, true);
    scalar(Op::SAddI32, 0xffffffffu, 1, false, 0, false);
    scalar(Op::SSubU32, 3, 5, false, 0xfffffffeu, true);
    scalar(Op::SSubI32, 3, 5, false, 0xfffffffeu, false);
    scalar(Op::SSubI32, 0x80000000u, 1, false, 0x7fffffffu, true);
    scalar(Op::SAddc, 0xfffffffeu, 1, true, 0, true);
    scalar(Op::SAddc, 0xfffffffeu, 1, false, 0xffffffffu, false);
    scalar(Op::SSubb, 5, 5, true, 0xffffffffu, true);
    scalar(Op::SMinU32, 3, 5, false, 3, true);
    scalar(Op::SMinU32, 5, 5, true, 5, false);
    scalar(Op::SMaxU32, 3, 5, true, 5, false);
}

TEST(ShaderFuzzModel, ScansShiftsAndCutsBitFields) {
    const auto value = [](Op op, uint64_t a, uint64_t b = 0) {
        return eval_scalar(op, a, b, false).value;
    };
    EXPECT_EQ(value(Op::SFf1_64, uint64_t{1} << 40), 40u);
    EXPECT_EQ(value(Op::SFf1_64, 0), 0xffffffffu);
    EXPECT_EQ(value(Op::SFlbit64, uint64_t{1} << 40), 23u);
    EXPECT_EQ(value(Op::SFlbit32, 1), 31u);
    EXPECT_EQ(value(Op::SBcnt64, 0xf00000000000000fu), 8u);
    EXPECT_EQ(value(Op::SBfm32, 5, 2), 0x7cu);
    EXPECT_EQ(value(Op::SBfm64, 40, 4), 0xffffffffff0u);
    EXPECT_EQ(value(Op::SBfeU32, 0xabcd1234u, 0x80004u), 0x23u);   // offset 4, width 8
    EXPECT_EQ(value(Op::SBfeU64, 0x0000abcd00000000u, 0x200020u), 0xabcdu);   // offset 32, width 32
    EXPECT_EQ(value(Op::SLshl64, 1, 33), 0x200000000u);
    EXPECT_EQ(value(Op::SLshl32, 3, 33), 6u);   // five bits of the count
    EXPECT_EQ(value(Op::SAshr32, 0x80000000u, 31), 0xffffffffu);
    EXPECT_EQ(value(Op::SBrev32, 1), 0x80000000u);
    EXPECT_EQ(value(Op::SWqm64, 0x8000000000000010u), 0xf0000000000000f0u);
    EXPECT_FALSE(eval_scalar(Op::SBfm32, 5, 2, false).scc);   // these leave SCC alone
    EXPECT_FALSE(eval_scalar(Op::SMul, 5, 2, false).scc);
    EXPECT_FALSE(eval_scalar(Op::SFf1_64, 5, 0, false).scc);
}

TEST(ShaderFuzzModel, EveryScalarInstructionHasAValueComputedByHand) {
    constexpr int kKeeps = -1;   // SCC is left alone
    struct Row {
        Op op;
        uint64_t a, b;
        bool scc;
        uint64_t value;
        int out;
    };
    constexpr uint64_t a = 0x10000000cu, b = 0x30000000au, bit40 = uint64_t{1} << 40;
    const Row rows[] = {
        {Op::SMov32, 12, 0, true, 12, kKeeps},
        {Op::SMov64, a, 0, true, a, kKeeps},
        {Op::SNot32, 12, 0, false, 0xfffffff3u, 1},
        {Op::SNot32, 0xffffffffu, 0, true, 0, 0},
        {Op::SNot64, a, 0, false, 0xfffffffefffffff3u, 1},
        {Op::SWqm32, 0x80000010u, 0, true, 0xf00000f0u, 1},
        {Op::SWqm64, 0, 0, true, 0, 0},
        {Op::SBrev32, 6, 0, true, 0x60000000u, kKeeps},
        {Op::SBcnt32, 0xf0f, 0, false, 8, 1},
        {Op::SBcnt64, bit40, 0, false, 1, 1},
        {Op::SFf1_32, 0x50, 0, true, 4, kKeeps},
        {Op::SFf1_64, bit40, 0, true, 40, kKeeps},
        {Op::SFlbit32, 0, 0, true, 0xffffffffu, kKeeps},
        {Op::SFlbit64, 1, 0, true, 63, kKeeps},
        {Op::SAddU32, 1, 2, true, 3, 0},
        {Op::SSubU32, 5, 3, true, 2, 0},
        {Op::SAddI32, 1, 2, true, 3, 0},
        {Op::SSubI32, 5, 3, true, 2, 0},
        {Op::SAddc, 1, 2, true, 4, 0},
        {Op::SSubb, 5, 3, true, 1, 0},
        {Op::SMinU32, 0xffffffffu, 5, true, 5, 0},
        {Op::SMaxU32, 0xffffffffu, 5, false, 0xffffffffu, 1},
        {Op::SCselect32, 7, 9, true, 7, kKeeps},
        {Op::SCselect32, 7, 9, false, 9, kKeeps},
        {Op::SCselect64, a, b, true, a, kKeeps},
        {Op::SCselect64, a, b, false, b, kKeeps},
        {Op::SAnd32, 12, 10, false, 8, 1},
        {Op::SAnd32, 4, 3, true, 0, 0},
        {Op::SAnd64, a, b, false, 0x100000008u, 1},
        {Op::SOr32, 12, 10, false, 14, 1},
        {Op::SOr64, a, b, false, 0x30000000eu, 1},
        {Op::SXor32, 12, 10, false, 6, 1},
        {Op::SXor64, a, b, false, 0x200000006u, 1},
        {Op::SAndn2_32, 12, 10, false, 4, 1},
        {Op::SAndn2_64, a, b, false, 4, 1},
        {Op::SAndn2_64, b, a, false, 0x200000002u, 1},
        {Op::SOrn2_32, 12, 10, false, 0xfffffffdu, 1},
        {Op::SOrn2_64, a, b, false, 0xfffffffdfffffffdu, 1},
        {Op::SNand32, 12, 10, false, 0xfffffff7u, 1},
        {Op::SNor32, 12, 10, false, 0xfffffff1u, 1},
        {Op::SXnor32, 12, 10, false, 0xfffffff9u, 1},
        {Op::SNand64, a, b, false, 0xfffffffefffffff7u, 1},
        {Op::SNor64, a, b, false, 0xfffffffcfffffff1u, 1},
        {Op::SXnor64, a, b, false, 0xfffffffdfffffff9u, 1},
        {Op::SLshl32, 1, 4, false, 16, 1},
        {Op::SLshl64, 3, 40, false, bit40 * 3, 1},
        {Op::SLshr32, 0x80000000u, 35, false, 0x10000000u, 1},
        {Op::SLshr64, bit40, 36, false, 16, 1},
        {Op::SAshr32, 0x80000000u, 4, false, 0xf8000000u, 1},
        {Op::SBfm32, 3, 1, true, 14, kKeeps},
        {Op::SBfm64, 3, 40, true, bit40 * 7, kKeeps},
        {Op::SMul, 0x10001u, 0x10001u, true, 0x20001u, kKeeps},
        {Op::SBfeU32, 0xf0, 0x20005u, false, 3, 1},
        {Op::SBfeU64, a, 0x20020u, false, 1, 1},
        {Op::SCmpEqU32, 5, 5, false, 0, 1},
        {Op::SCmpLgU32, 5, 5, false, 0, 0},
        {Op::SCmpGtU32, 0x80000000u, 1, false, 0, 1},
        {Op::SCmpLtU32, 0x80000000u, 1, false, 0, 0},
        {Op::SCmpLtI32, 0x80000000u, 1, false, 0, 1},
        {Op::SBitcmp1, 0x10, 36, false, 0, 1},
        {Op::SCmpEqU64, bit40, 0, false, 0, 0},
        {Op::SCmpLgU64, bit40, 0, false, 0, 1},
    };
    std::set<Op> seen{Op::SCmov32, Op::SCmov64};   // in the next test, with the saveexec forms
    for (const auto& row : rows) {
        const auto result = eval_scalar(row.op, row.a, row.b, row.scc);
        EXPECT_EQ(result.value, row.value) << info(row.op).text;
        EXPECT_EQ(result.scc ? int{*result.scc} : kKeeps, row.out) << info(row.op).text;
        seen.insert(row.op);
    }
    for (auto at = static_cast<size_t>(Op::SMov32); at < static_cast<size_t>(Op::VMov); ++at)
        if (at < static_cast<size_t>(Op::SAndSave) || at > static_cast<size_t>(Op::SOrn1Save32))
            EXPECT_TRUE(seen.contains(static_cast<Op>(at))) << info(static_cast<Op>(at)).text;
}

TEST(ShaderFuzzModel, EverySaveexecCombinesItsMaskWithTheOldExec) {
    // The mask is 12 and EXEC is 10. The low word of the new EXEC, and whether the high one is full.
    const std::pair<const char*, std::pair<uint32_t, bool>> rows[] = {
        {"and", {8, false}},           {"or", {14, false}},           {"xor", {6, false}},
        {"andn2", {4, false}},         {"orn2", {0xfffffffdu, true}}, {"nand", {0xfffffff7u, true}},
        {"nor", {0xfffffff1u, true}},  {"xnor", {0xfffffff9u, true}}, {"andn1", {2, false}},
        {"orn1", {0xfffffffbu, true}},
    };
    for (const auto& [operation, want] : rows) {
        const auto text =
            "s_mov_b64 s[18:19], exec\ns_mov_b64 s[14:15], 12\ns_mov_b64 exec, 10\ns_" +
            std::string(operation) +
            "_saveexec_b64 s[16:17], s[14:15]\ns_mov_b64 s[22:23], exec\n"
            "s_mov_b64 exec, s[18:19]\ns_mov_b32 s20, ";
        expect_scalar(text + "s22", want.first);
        expect_scalar(text + "s23", want.second ? 0xffffffffu : 0);
        expect_scalar(text + "s16", 10);
    }
    expect_scalar("s_mov_b32 s20, 1\ns_cmp_eq_u32 s20, 1\ns_cmov_b32 s20, 7", 7);
    expect_scalar("s_mov_b32 s20, 1\ns_cmp_eq_u32 s20, 2\ns_cmov_b32 s20, 7", 1);
    expect_scalar("s_mov_b64 s[20:21], 1\ns_cmp_eq_u32 s20, 1\ns_cmov_b64 s[20:21], 7", 7);
    expect_scalar("s_mov_b64 s[20:21], 1\ns_cmp_eq_u32 s20, 2\ns_cmov_b64 s[20:21], 7", 1);
}

TEST(ShaderFuzzModel, AWaveOf32LanesHasOneWordMasks) {
    const auto run = [](const std::string& text) {
        std::string error;
        const auto body = parse("v_mbcnt_lo_u32_b32 v0, -1, 0\n" + text, error);
        EXPECT_TRUE(body) << error;
        return run_model(body.value_or(Program{}), {.slots = 0, .lanes = 32, .exports_v3 = true});
    };
    // The mask is 12 and EXEC is 10, as above.
    const std::pair<const char*, uint32_t> rows[] = {{"and", 8},
                                                     {"or", 14},
                                                     {"xor", 6},
                                                     {"andn2", 4},
                                                     {"orn2", 0xfffffffdu},
                                                     {"nand", 0xfffffff7u},
                                                     {"nor", 0xfffffff1u},
                                                     {"xnor", 0xfffffff9u},
                                                     {"andn1", 2},
                                                     {"orn1", 0xfffffffbu}};
    for (const auto& [operation, want] : rows) {
        const auto got =
            run("s_mov_b32 s18, exec_lo\ns_mov_b32 s14, 12\ns_mov_b32 exec_lo, 10\ns_" +
                std::string(operation) +
                "_saveexec_b32 s16, s14\ns_mov_b32 s22, exec_lo\n"
                "s_mov_b32 exec_lo, s18\ns_add_u32 s20, s22, s16\n"
                "v_mov_b32_e32 v3, s20\n");
        EXPECT_EQ(got.exported, Words(32, want + 10)) << operation;
    }
    // Lanes 5 and up; a selector wraps at 32; the carry of lane 31 has a place to go.
    Words want(32, 1);
    for (size_t lane = 5; lane < want.size(); ++lane) want[lane] = 2;
    want[4] = 9;
    EXPECT_EQ(run("v_cmp_le_u32_e32 vcc, 5, v0\nv_cndmask_b32_e32 v3, 1, 2, vcc\n"
                  "s_mov_b32 s4, 9\nv_writelane_b32 v3, s4, 36\n")
                  .exported,
              want);
    EXPECT_EQ(run("v_cmp_eq_u32_e32 vcc, 31, v0\nv_add_co_ci_u32_e32 v3, vcc, -1, v0, vcc\n"
                  "s_mov_b32 s4, vcc_lo\nv_mov_b32_e32 v3, s4\n")
                  .exported,
              Words(32, 0xfffffffeu));
    EXPECT_EQ(run("s_mov_b32 s4, vcc_hi\nv_mov_b32_e32 v3, s4\n").status,
              WaveResult::Status::Undefined);
}

TEST(ShaderFuzzModel, EveryVectorInstructionHasAValueComputedByHand) {
    EXPECT_EQ(eval_vector(Op::VMov, 12, 0, 3), 12u);
    EXPECT_EQ(eval_vector(Op::VAnd, 12, 10, 3), 8u);
    EXPECT_EQ(eval_vector(Op::VOr, 12, 10, 3), 14u);
    EXPECT_EQ(eval_vector(Op::VXor, 12, 10, 3), 6u);
    EXPECT_EQ(eval_vector(Op::VAdd, 0xffffffffu, 3, 3), 2u);
    EXPECT_EQ(eval_vector(Op::VSub, 3, 5, 3), 0xfffffffeu);
    EXPECT_EQ(eval_vector(Op::VLshr, 36, 0x80, 3), 8u);   // the count is the first operand
    EXPECT_EQ(eval_vector(Op::VLshl, 33, 3, 3), 6u);
    // 1, 2 and 3 against 2; the three encodings of a compare share the rule.
    const std::pair<std::array<Op, 3>, std::array<bool, 3>> rows[] = {
        {{Op::VCmpLt, Op::VCmpxLt, Op::VCmpLt64}, {true, false, false}},
        {{Op::VCmpEq, Op::VCmpxEq, Op::VCmpEq64}, {false, true, false}},
        {{Op::VCmpLe, Op::VCmpxLe, Op::VCmpLe64}, {true, true, false}},
        {{Op::VCmpGt, Op::VCmpxGt, Op::VCmpGt64}, {false, false, true}},
        {{Op::VCmpNe, Op::VCmpxNe, Op::VCmpNe64}, {true, false, true}},
    };
    for (const auto& [ops, want] : rows)
        for (const auto op : ops)
            for (uint32_t at = 0; at < 3; ++at)
                EXPECT_EQ(eval_compare(op, at + 1, 2), want[at]) << info(op).text;
    EXPECT_TRUE(eval_compare(Op::VCmpGt, 0x80000000u, 1));   // unsigned
}

TEST(ShaderFuzzModel, CountsTheMaskBitsBelowTheLane) {
    EXPECT_EQ(eval_vector(Op::VMbcntLo, 0xffffffffu, 10, 5), 15u);
    EXPECT_EQ(eval_vector(Op::VMbcntLo, 0xffffffffu, 0, 40), 32u);
    EXPECT_EQ(eval_vector(Op::VMbcntHi, 0xffffffffu, 32, 40), 40u);
    EXPECT_EQ(eval_vector(Op::VMbcntHi, 0xffffffffu, 3, 31), 3u);
}

TEST(ShaderFuzzModel, AnInactiveLaneKeepsItsRegisterAndWritesNoMaskBit) {
    // Lanes 0..39 stay on. v1 changes there only, and "v0 != 3" is false in the others.
    expect_lanes("v_mov_b32_e32 v3, 9\ns_mov_b64 s[40:41], exec\nv_cmpx_gt_u32_e32 40, v0\n"
                 "v_mov_b32_e32 v3, 1\nv_cmp_ne_u32_e64 s[14:15], 3, v0\ns_mov_b64 exec, s[40:41]\n"
                 "v_cndmask_b32_e64 v2, 0, v0, s[14:15]\nv_add_nc_u32_e32 v3, v2, v3\n",
                 [](uint32_t lane) { return lane == 3   ? 1
                                            : lane < 40 ? 1 + lane
                                                        : 9; });
}

TEST(ShaderFuzzModel, SaveexecKeepsTheOldMaskAndReportsTheNewOne) {
    // 40 lanes in s[14:15]; andn2 of it with EXEC is empty, so SCC is 0 and the saved mask is full.
    expect_scalar("v_cmp_gt_u32_e64 s[14:15], 40, v0\ns_andn2_saveexec_b64 s[16:17], s[14:15]\n"
                  "s_cselect_b32 s21, 1, 0\ns_mov_b64 exec, s[16:17]\n"
                  "s_bcnt1_i32_b64 s20, s[16:17]\ns_add_u32 s20, s20, s21",
                  64);
    // and(40 lanes, lanes 8..63) leaves 32 lanes.
    expect_scalar("s_mov_b64 s[18:19], exec\nv_cmp_gt_u32_e64 s[14:15], 40, v0\n"
                  "v_cmpx_le_u32_e32 8, v0\ns_and_saveexec_b64 s[16:17], s[14:15]\n"
                  "s_bcnt1_i32_b64 s20, exec\ns_mov_b64 exec, s[18:19]",
                  32);
}

TEST(ShaderFuzzModel, TheHalvesOfAMaskAreItsWords) {
    // Lanes 0..39: the low word is full, the high word has 8 bits.
    expect_scalar("v_cmp_gt_u32_e32 vcc, 40, v0\ns_xor_b32 s20, vcc_lo, vcc_hi", 0xffffff00u);
    // Clearing the low word leaves lanes 32..39.
    expect_lanes("v_mov_b32_e32 v1, 1\nv_cmp_gt_u32_e32 vcc, 40, v0\ns_mov_b32 vcc_lo, 0\n"
                 "v_cndmask_b32_e32 v3, 0, v1, vcc\n",
                 [](uint32_t lane) { return lane >= 32 && lane < 40; });
}

TEST(ShaderFuzzModel, LaneInstructionsIgnoreExecAndReadFirstTakesTheFirstActiveLane) {
    const std::string high = "s_mov_b64 s[40:41], exec\nv_cmpx_le_u32_e32 50, v0\n";
    const std::string back = "\ns_mov_b64 exec, s[40:41]";
    expect_scalar(high + "v_readfirstlane_b32 s20, v0" + back, 50);
    expect_scalar(high + "v_readlane_b32 s20, v0, 5" + back, 5);
    expect_scalar("s_mov_b64 s[40:41], exec\ns_mov_b64 exec, 0\nv_readfirstlane_b32 s20, v0" + back,
                  0);
    expect_lanes("v_mov_b32_e32 v3, 1\n" + high + "v_writelane_b32 v3, 7, 69" + back + "\n",
                 [](uint32_t lane) { return lane == 5 ? 7 : 1; });   // 69 is lane 5 of 64
}

TEST(ShaderFuzzModel, CarryGoesInAndOutThroughVcc) {
    // Lanes 0..9 add 1; v2 is all ones, so exactly they overflow to 0 and carry out.
    expect_lanes("v_mov_b32_e32 v2, -1\nv_mov_b32_e32 v1, 5\nv_cmp_gt_u32_e32 vcc, 10, v0\n"
                 "v_add_co_ci_u32_e32 v3, vcc, 0, v2, vcc\nv_cndmask_b32_e32 v3, v3, v1, vcc\n",
                 [](uint32_t lane) { return lane < 10 ? 5 : 0xffffffffu; });
}

TEST(ShaderFuzzModel, APartialWriteKeepsTheOtherHalf) {
    expect_lanes(
        "v_mov_b32_e32 v3, 0x11112222\nv_mov_b32_e32 v2, 0xaaaabbbb\n"
        "v_mov_b32_sdwa v3, v2 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:WORD_0\n",
        [](uint32_t) { return 0xbbbb2222u; });
    expect_lanes(
        "v_mov_b32_e32 v3, 0x11112222\nv_mov_b32_e32 v2, 0xaaaabbbb\n"
        "v_mov_b32_sdwa v3, v2 dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:WORD_0\n",
        [](uint32_t) { return 0x1111bbbbu; });
}

TEST(ShaderFuzzModel, ALaneLeavesALoopWhenItsOwnTestFails) {
    // The counter goes 0, 16, 32, 48; a lane adds one for every value below its number.
    expect_lanes("v_mov_b32_e32 v3, 0\ns_mov_b64 s[40:41], exec\ns_mov_b32 s30, 0\nagain:\n"
                 "v_cmpx_lt_u32_e32 s30, v0\ns_cbranch_execz end\nv_add_nc_u32_e32 v3, 1, v3\n"
                 "s_add_i32 s30, s30, 16\ns_branch again\nend:\ns_mov_b64 exec, s[40:41]\n",
                 [](uint32_t lane) { return (lane + 15) / 16; });
}

TEST(ShaderFuzzModel, MemoryIsWrittenByActiveLanesOnly) {
    const auto result =
        wave("v_mov_b32_e32 v3, 0\ns_mov_b64 s[40:41], exec\nv_cmpx_gt_u32_e32 2, v0\n"
             "buffer_store_dword v0, v0, s[8:11], 0 idxen offset:256\n"
             "s_mov_b64 exec, s[40:41]\n");
    ASSERT_EQ(result.memory.size(), 128u);
    EXPECT_EQ(result.memory[63], 7u);
    EXPECT_EQ(result.memory[64], 0u);
    EXPECT_EQ(result.memory[65], 1u);
    EXPECT_EQ(result.memory[66], 7u);
    // A spill slot: lanes 2.. keep the first word.
    expect_lanes("s_mov_b32 m0, 0\nv_mov_b32_e32 v1, 4\nds_write_addtid_b32 v1\n"
                 "s_mov_b64 s[40:41], exec\nv_cmpx_gt_u32_e32 2, v0\nds_write_addtid_b32 v0\n"
                 "s_mov_b64 exec, s[40:41]\nds_read_addtid_b32 v3\n",
                 [](uint32_t lane) { return lane < 2 ? lane : 4; });
}

TEST(ShaderFuzzModel, AStoredWordIsReadBackFromItsSlot) {
    expect_lanes(
        "v_add_nc_u32_e32 v1, 5, v0\nbuffer_store_dword v1, v0, s[8:11], 0 idxen offset:256\n"
        "buffer_load_dword v3, v0, s[8:11], 0 idxen offset:256\n",
        [](uint32_t lane) { return lane + 5; });
    expect_lanes("buffer_load_dword v3, v0, s[8:11], 0 idxen offset:256\n",
                 [](uint32_t) { return 7; });
}

TEST(ShaderFuzzModel, EachBranchLooksAtItsOwnCondition) {
    // s20 counts the branches that are not taken: SCC = 1, VCC = 0, EXEC is full.
    const std::string set =
        "s_mov_b32 s21, 5\ns_mov_b64 vcc, 0\ns_mov_b32 s20, 0\ns_cmp_eq_u32 s21, 5\n";
    const std::pair<const char*, uint32_t> rows[] = {{"scc0", 1},  {"scc1", 0},  {"vccz", 0},
                                                     {"vccnz", 1}, {"execz", 1}, {"execnz", 0}};
    for (const auto& [condition, want] : rows)
        expect_scalar(set + "s_cbranch_" + condition + " end\ns_mov_b32 s20, 1\nend:", want);
}

TEST(ShaderFuzzModel, AProgramThatNeedsAnUnwrittenWordHasNoAnswer) {
    EXPECT_EQ(wave("v_mov_b32_e32 v3, s20\n").status, Status::Undefined);
    EXPECT_EQ(wave("v_mov_b32_e32 v3, 0\ns_cbranch_scc1 end\nend:\n").status, Status::Undefined);
    EXPECT_EQ(wave("v_mov_b32_e32 v3, 0\ns_mov_b64 exec, s[14:15]\n").status, Status::Undefined);
    // Written in half of the lanes, and in the other half never read.
    const std::string half = "v_cmp_gt_u32_e32 vcc, 32, v0\ns_and_saveexec_b64 s[40:41], vcc\n"
                             "v_mov_b32_e32 v2, 5\ns_mov_b64 exec, s[40:41]\n";
    EXPECT_EQ(wave(half + "v_mov_b32_e32 v3, v2\n").status, Status::Undefined);
    expect_lanes(half + "v_cndmask_b32_e32 v3, 1, v2, vcc\n",
                 [](uint32_t lane) { return lane < 32 ? 5 : 1; });
    EXPECT_EQ(wave("v_mov_b32_e32 v3, 0\nagain:\ns_branch again\n").status, Status::Endless);
}

TEST(ShaderFuzzModel, AnEmptyExecSkipsCodeButAProgramMayNotDependOnIt) {
    const auto status = [](const std::string& text) {
        auto input = model_input(Target::Pixel64);
        input.lane_in_v0 = true;
        const auto program = parsed(text);
        const auto skipping = run_model(program, input);
        input.skips_empty_code = false;
        const auto running = run_model(program, input);
        EXPECT_EQ(skipping.status, Status::Finished) << skipping.why;
        EXPECT_EQ(running.status, Status::Finished) << running.why;
        return skipping.exported == running.exported;
    };
    const std::string before = "v_mov_b32_e32 v3, 0\ns_mov_b32 s20, 1\ns_mov_b64 s[40:41], exec\n"
                               "s_mov_b64 exec, 0\ns_cbranch_execz end\n";
    const std::string after = "end:\ns_mov_b64 exec, s[40:41]\nv_mov_b32_e32 v3, s20\n";
    EXPECT_TRUE(status(before + "v_mov_b32_e32 v2, 5\n" + after));
    EXPECT_FALSE(status(before + "s_mov_b32 s20, 2\n" + after));
    // The exit of a loop is not such a branch: both runs leave.
    EXPECT_TRUE(status("v_mov_b32_e32 v3, 0\ns_mov_b32 s20, 1\ns_mov_b64 s[40:41], exec\n"
                       "s_mov_b32 s30, 0\nagain:\nv_cmpx_lt_u32_e32 s30, v0\ns_cbranch_execz end\n"
                       "s_add_i32 s30, s30, 16\ns_branch again\n" +
                       after));
}

// The generator promises programs with an answer. One seed in many may loop for too long or read a word
// one path did not write; a rise means that the ctest range tests less than it says.
TEST(ShaderFuzzGenerator, ItsProgramsHaveAnAnswerAndUseEveryInstruction) {
    std::set<Op> used;
    unsigned answered = 0;
    constexpr uint32_t kSeeds = 4000;
    for (uint32_t seed = 1; seed <= kSeeds; ++seed) {
        const auto program = generate(seed);
        for (const auto& inst : program) used.insert(inst.op);
        const auto target = Target::Compute64;
        const auto result = run_model(with_frame(program, target), model_input(target));
        answered += result.status == Status::Finished;
    }
    EXPECT_GE(answered, kSeeds * 98 / 100);
    EXPECT_GT(used.size(), 95u);
    EXPECT_EQ(generate(1), generate(1));
    const auto narrow = wave32_form(generate(1));
    EXPECT_EQ(narrow, wave32_form(narrow));
}
