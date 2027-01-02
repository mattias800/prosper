// A jump to an address the program makes of its own place is a branch (far_jump.hpp). Words by llvm-mc gfx1030.
#include "gpu/recompiler/rdna2_decode.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kGetpcVcc = 0xbeea1f00u, kAddLow = 0x806aff6au, kAddHigh0 = 0x826b806bu,
                   kAddHighMinus1 = 0x826bc16bu, kSwappcNull = 0xbefd216au, kSwappcS4 = 0xbe84216au,
                   kSetpc = 0xbe80206au, kMovVccExec = 0xbeea047eu, kMovVccLoS0 = 0xbeea0300u,
                   kReadVccLo = 0xbe80036au, kReadVccHi = 0xbe80036bu, kNop = 0xbf800000u,
                   kAddS0 = 0x8000ff00u, kEnd = 0xbf810000u;

std::vector<Rdna2Inst> decoded(const std::vector<uint32_t>& words) {
    std::vector<Rdna2Inst> out;
    rdna2_walk(words.data(), words.size(), out);
    return out;
}
// The pc that the instruction at `pc` branches to, or -1 when it is no S_BRANCH.
int64_t branch_from(const std::vector<uint32_t>& words, uint32_t pc) {
    for (const Rdna2Inst& in : decoded(words))
        if (in.pc == pc)
            return in.fmt == Rdna2Format::SOPP && in.opcode == 0x02
                       ? int64_t{in.pc} + in.len_dwords + in.simm16
                       : -1;
    return -2;
}
// 0: the jump over `skipped` S_NOPs; its S_SWAPPC or S_SETPC is at 4.
std::vector<uint32_t> forward(uint32_t skipped, const std::vector<uint32_t>& behind,
                              uint32_t jump = kSwappcNull) {
    std::vector<uint32_t> words{kGetpcVcc, kAddLow, (4u + skipped) * 4u, kAddHigh0, jump};
    words.insert(words.end(), skipped, kNop);
    words.insert(words.end(), behind.begin(), behind.end());
    return words;
}

TEST(FarJump, IsABranchOverAnyDistance) {
    const auto words = forward(40000, {kEnd});
    EXPECT_EQ(branch_from(words, 4), 40005);
    const auto ins = decoded(words);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(ins[i].fmt, Rdna2Format::SOPP) << i;
        EXPECT_EQ(ins[i].opcode, 0u) << i;
    }
    EXPECT_EQ(ins[1].len_dwords, 2u) << "the pcs behind it stay as they are";
    EXPECT_EQ(branch_from(forward(3, {kEnd}, kSetpc), 4), 8);
}

TEST(FarJump, GoesBackToo) {
    EXPECT_EQ(branch_from({kNop, kNop, kGetpcVcc, kAddLow, static_cast<uint32_t>(-8),
                           kAddHighMinus1, kSwappcNull, kEnd},
                          6),
              1);
}

TEST(FarJump, StaysWhenTheAddressIsReadAfterwards) {
    EXPECT_EQ(branch_from(forward(2, {kReadVccLo, kEnd}), 4), -1);
    EXPECT_EQ(branch_from(forward(2, {kMovVccLoS0, kReadVccHi, kEnd}), 4), -1)
        << "half of it is left";
    EXPECT_EQ(branch_from(forward(2, {0xbf860000u, kEnd}), 4), -1) << "s_cbranch_vccz";
    EXPECT_EQ(branch_from(forward(2, {0x02000000u, kEnd}), 4), -1) << "v_cndmask_b32_e32";
    EXPECT_EQ(branch_from(forward(2, {kMovVccExec, kReadVccLo, kEnd}), 4), 7);
    EXPECT_EQ(branch_from(forward(2, {kMovVccLoS0, kReadVccLo, kMovVccExec, kEnd}), 4), 7)
        << "the half that was overwritten is read";
    EXPECT_EQ(branch_from(forward(2, {0xb7ea0001u, kMovVccExec, kEnd}), 4), -1)
        << "s_addk_i32 vcc_lo, 1";
    EXPECT_EQ(branch_from(forward(2, {0x7daa0280u, kMovVccExec, kReadVccLo, kEnd}), 4), 7)
        << "v_cmpx_ne_u32_e32 0, v1 has EXEC alone";
    EXPECT_EQ(branch_from(forward(2, {0x7daa0280u, kReadVccLo, kEnd}), 4), -1);
    EXPECT_EQ(branch_from(forward(2, {0x7d8a0280u, kReadVccLo, kEnd}), 4), 7)
        << "v_cmp_ne_u32_e32 vcc, 0, v1 overwrites it";
    // s_cbranch_scc0 over the write: one path still has the address at its read.
    EXPECT_EQ(branch_from(forward(2, {0xbf068080u, 0xbf840001u, kMovVccExec, kReadVccLo, kEnd}), 4),
              -1);
    // The carry of the addition is left behind as well.
    EXPECT_EQ(branch_from(forward(2, {kMovVccExec, 0xbf840001u, kEnd, kEnd}), 4), -1);
    EXPECT_EQ(branch_from(forward(2, {kMovVccExec, 0xbf068080u, 0xbf840001u, kEnd, kEnd}), 4), 7)
        << "s_cmp_eq_u32 0, 0 makes another";
}

TEST(FarJump, StaysWhenItIsNoPlainJump) {
    EXPECT_EQ(branch_from(forward(2, {kEnd}, kSwappcS4), 4), -1) << "a call";
    EXPECT_EQ(
        branch_from({kGetpcVcc, kAddLow, 20u, kAddHigh0, kSwappcNull, kNop, kAddS0, 0u, kEnd}, 4),
        6)
        << "an instruction begins there";
    EXPECT_EQ(
        branch_from({kGetpcVcc, kAddLow, 24u, kAddHigh0, kSwappcNull, kNop, kAddS0, 0u, kEnd}, 4),
        -1)
        << "a literal";
    EXPECT_EQ(branch_from({kGetpcVcc, kAddLow, 4000u, kAddHigh0, kSwappcNull, kEnd}, 4), -1)
        << "beyond the program";
    EXPECT_EQ(
        branch_from({0xbf840001u, kGetpcVcc, kAddLow, 20u, kAddHigh0, kSwappcNull, kNop, kEnd}, 5),
        -1)
        << "a branch enters behind the s_getpc";
}
}   // namespace
