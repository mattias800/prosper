// test_ir_word_facts_partial -- a VGPR written one half at a time, a word written under an EXEC the
// program never fixed, and the lanes s_not_b64 exec, exec enables. Encodings are llvm-mc gfx1030's.
#include "gpu/recompiler/ir/word_facts_fixture.hpp"

#include <gtest/gtest.h>

#include <initializer_list>
#include <vector>

using namespace prosper::test::word_facts;
using prosper::test::cfg_streams::kEndpgm;
using prosper::test::cfg_streams::kNop;

namespace {

constexpr Validity D = Validity::Defined, A = Validity::Arbitrary, H = Validity::Hard;
constexpr WordId v1 = vgpr_word(1), v2 = vgpr_word(2), v3 = vgpr_word(3), v4 = vgpr_word(4);
constexpr uint32_t kLow = 4, kHigh = 5, kWhole = 6;   // SDWA selects
constexpr uint32_t kSwapExec = 0xBEFE087Eu;   // s_not_b64 exec, exec
using Words = std::vector<uint32_t>;

Words join(std::initializer_list<Words> parts) {
    Words out;
    for (const Words& part : parts) out.insert(out.end(), part.begin(), part.end());
    return out;
}

// v_mov_b32_sdwa vD, vS dst_sel:to dst_unused:UNUSED_PRESERVE src0_sel:from
Words mov_half(uint32_t d, uint32_t s, uint32_t to, uint32_t from) {
    return {v_mov(d, 249), s | to << 8 | (to == kWhole ? 0u : 2u << 11) | from << 16};
}

// What the last instruction before s_nop leaves in `word`.
Validity after(Words words, const Entry& entry, WordId word, const WordFactOptions& options = {}) {
    words.push_back(kNop);
    words.push_back(kEndpgm);
    const auto p = analyze(words, entry, options);
    return p->at(static_cast<uint32_t>(p->ins.size()) - 2, word);
}

// NOLINTNEXTLINE(bugprone-throwing-static-initialization): runs before main, single-threaded
const Entry kGood = {{v1, D}, {v2, D}};

TEST(IrWordFactsPartial, TwoHalvesMakeAWholeWord) {
    const Words low = mov_half(3, 1, kLow, kLow), high = mov_half(3, 2, kHigh, kHigh);
    EXPECT_EQ(after(join({low, high}), kGood, v3), D);
    EXPECT_EQ(after(join({high, low}), kGood, v3), D);
    EXPECT_EQ(after(low, kGood, v3), H);
    EXPECT_EQ(after(join({low, low}), kGood, v3), H);
    EXPECT_EQ(after(join({low, high}), {{v1, D}, {v2, A}}, v3), A);
    WordFactOptions options;
    options.ablations.whole_vgprs = true;
    EXPECT_EQ(after(join({low, high}), kGood, v3, options), H);
}

TEST(IrWordFactsPartial, OneHalfIsReadAlone) {
    const Words low = mov_half(3, 1, kLow, kLow);
    EXPECT_EQ(after(join({low, mov_half(4, 3, kWhole, kLow)}), kGood, v4), D);
    EXPECT_EQ(after(join({low, mov_half(4, 3, kWhole, kHigh)}), kGood, v4), H);
    EXPECT_EQ(after(join({low, mov_half(4, 3, kWhole, kWhole)}), kGood, v4), H);
    // Byte 1 is in the low half and byte 2 in the high one.
    EXPECT_EQ(after(join({low, mov_half(4, 3, kWhole, 1)}), kGood, v4), D);
    EXPECT_EQ(after(join({low, mov_half(4, 3, kWhole, 2)}), kGood, v4), H);
}

// Only the named half of v3 is known, in turn the low and the high one.
TEST(IrWordFactsPartial, ASixteenBitSourceReadsTheHalfItNames) {
    const Words low = mov_half(3, 1, kLow, kLow), high = mov_half(3, 1, kHigh, kLow);
    const Entry good = {{v1, D}, {v2, D}, {v4, D}};
    const auto reads = [&](const Words& op, bool low_half, bool high_half) {
        EXPECT_EQ(after(join({low, op}), good, v4), low_half ? D : H) << std::hex << op[0];
        EXPECT_EQ(after(join({high, op}), good, v4), high_half ? D : H) << std::hex << op[0];
    };
    reads({0x64080501u + 2}, true, false);   // v_add_f16_e32 v4, v3, v2
    reads({0x7E081703u}, true, false);   // v_cvt_f32_f16_e32 v4, v3
    reads({0x7E081503u}, false, false);   // v_cvt_f16_f32_e32 v4, v3
    reads({0xD7030004u, 0x00020503u}, true, false);   // v_add_nc_u16 v4, v3, v2
    reads({0xD7030804u, 0x00020503u}, false, true);   // the same, op_sel:[1,0,0]
    reads({0xD7031004u, 0x00020702u}, false, true);   // v2 + v3, op_sel:[0,1,0]
    reads({0xD74B2004u, 0x040E0501u}, false, true);   // v_fma_f16 v4, v1, v2, v3 op_sel:[0,0,1,0]
    reads({0xD74B0004u, 0x040E0501u}, true, false);
    reads({0xD54B0004u, 0x040E0501u}, false, false);   // v_fma_f32
    // v_add_f16_sdwa and v_add_f32_sdwa v4, v3, v2 with both selectors DWORD.
    reads({0x640804F9u, 0x06060603u}, true, false);
    reads({0x060804F9u, 0x06060603u}, false, false);
    // v_pk_add_f16 v4, v3, v2: both halves, then the low and the high one for both results.
    reads({0xCC0F0004u, 0x18020503u}, false, false);
    reads({0xCC0F0004u, 0x10020503u}, true, false);
    reads({0xCC0F0804u, 0x18020503u}, false, true);
}

TEST(IrWordFactsPartial, AWholeWriteReplacesBothHalves) {
    const Words low = mov_half(3, 1, kLow, kLow), read = mov_half(4, 3, kWhole, kLow);
    EXPECT_EQ(after(join({low, {v_mov(3, v(2))}, read}), {{v1, D}}, v4), H);
    EXPECT_EQ(after(join({{v_mov(3, v(2))}, low}), kGood, v3), D);
    // v_fmac_f32 mixes every bit of its old word into both halves.
    EXPECT_EQ(after(join({low, {v_fmac(3, v(1), 2)}, read}), kGood, v4), H);
}

TEST(IrWordFactsPartial, WhichHalfASixteenBitResultIs) {
    const Words low = mov_half(3, 1, kLow, kLow), high = mov_half(3, 1, kHigh, kLow);
    const Words add_low = {0x64060501u};   // v_add_f16_e32 v3, v1, v2
    EXPECT_EQ(after(join({high, add_low}), kGood, v3), D);
    EXPECT_EQ(after(join({low, add_low}), kGood, v3), H);
    // v_fmac_f16 adds to the old low half, so it cannot supply one.
    EXPECT_EQ(after(join({high, {0x6C060501u}}), kGood, v3), H);
    const Words med_high = {0xD7584003u, 0x04060501u};   // v_med3_i16 with op_sel's result bit
    EXPECT_EQ(after(join({low, med_high}), kGood, v3), D);
    EXPECT_EQ(after(join({high, med_high}), kGood, v3), H);
    const Words mix_low = {0xCC210003u, 0x04060501u}, mix_high = {0xCC220003u, 0x04060501u};
    EXPECT_EQ(after(join({mix_low, mix_high}), kGood, v3), D);
    EXPECT_EQ(after(join({mix_low, mix_low}), kGood, v3), H);
}

// EXEC = s[0:1] & EXEC, whose value the program never fixed.
constexpr uint32_t kNarrow = s_and_saveexec(8, 0);
// NOLINTNEXTLINE(bugprone-throwing-static-initialization): runs before main, single-threaded
const Entry kAnyMask = {{0, A}, {1, A}, {v1, D}};

TEST(IrWordFactsPartial, AWordWrittenUnderAnArbitraryExecIsKnownUnderIt) {
    EXPECT_EQ(after({kNarrow, v_mov(3, v(1))}, kAnyMask, v3), D);
    WordFactOptions options;
    options.ablations.as_good_as_exec = true;
    EXPECT_EQ(after({kNarrow, v_mov(3, v(1))}, kAnyMask, v3, options), A);
    // Which lanes were written is not known, so in any wider EXEC the word is not either.
    EXPECT_EQ(
        after({kNarrow, v_mov(3, v(1)), s_mov64(kExec, 8)}, {{0, A}, {1, A}, {v1, D}, {v3, D}}, v3),
        A);
    EXPECT_EQ(after({kNarrow, v_mov(3, v(2))}, {{0, A}, {1, A}, {v2, A}}, v3), A);
    EXPECT_EQ(after({kNarrow, v_mov(3, v(1))}, {{0, H}, {1, H}, {v1, D}}, v3), H);
}

TEST(IrWordFactsPartial, AnArbitraryExecStillNeedsTheKeptBits) {
    const Entry old_good = {{0, A}, {1, A}, {v1, D}, {v3, D}};
    EXPECT_EQ(after({kNarrow, v_fmac(3, v(1), 1)}, old_good, v3), D);
    EXPECT_EQ(after({kNarrow, v_fmac(3, v(1), 1)}, {{0, A}, {1, A}, {v1, D}, {v3, A}}, v3), A);
}

TEST(IrWordFactsPartial, AnInvertedExecIsTheOtherArm) {
    // v3 is written in both arms; EXEC is every lane again after them.
    const Words words = {v_cmpx(v(1), 1), v_mov(3, 128), kSwapExec, v_mov(3, 129),
                         s_mov64(kExec, 193)};
    EXPECT_EQ(after(words, {{v1, D}}, v3), D);
    Words one_arm = words;
    one_arm[1] = kNop;
    EXPECT_EQ(after(one_arm, {{v1, D}}, v3), H);
    // The complement of some other mask is not the other arm.
    Words other = words;
    other[2] = 0xBEFE0800u;   // s_not_b64 exec, s[0:1]
    EXPECT_EQ(after(other, {{v1, D}, {0, D}, {1, D}}, v3), H);
    WordFactOptions options;
    options.ablations.inverted_exec_unknown = true;
    EXPECT_EQ(after(words, {{v1, D}}, v3, options), H);
}

}   // namespace
