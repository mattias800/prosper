// test_ir_value_uses -- which scalar words a program reads as values (ir/analysis/value_uses).
#include "gpu/recompiler/unused_scalars.hpp"
#include "gpu/recompiler/ir/analysis/value_uses.hpp"
#include "gpu/recompiler/ir/word_facts_fixture.hpp"

#include <gtest/gtest.h>

#include <initializer_list>
#include <string>
#include <vector>

using namespace prosper::test::word_facts;
using namespace prosper::test::cfg_streams;

namespace {

using Words = std::vector<uint32_t>;

constexpr uint32_t kExport = 0xF800180Fu;   // exp mrt0 v0, v0, v0, v0 done vm

constexpr uint32_t sopc(uint32_t op, uint32_t a, uint32_t b) {
    return 0xBF000000u | op << 16 | b << 8 | a;
}
constexpr uint32_t s_cmp_eq(uint32_t a, uint32_t b) {
    return sopc(0x06, a, b);
}
// image_sample v[0:3], v[0:1], s[t#], s[s#]
Words sample(uint32_t t, uint32_t s) {
    return {0xF0800F08u, (t / 4) << 16 | (s / 4) << 21};
}
// s_load_dword s[dst], s[base:base+1], offset -- a register offset when `reg` is one.
Words load(uint32_t dst, uint32_t base, uint32_t reg = 125) {
    return {0xF4000000u | dst << 6 | base / 2, reg << 25};
}
Words store(uint32_t v_sharp, uint32_t soffset) {   // buffer_store_dword v0, s[v#], soffset
    return {0xE0700000u, (v_sharp / 4) << 16 | soffset << 24};
}

Words program(std::initializer_list<Words> parts) {
    Words words;
    for (const Words& part : parts) words.insert(words.end(), part.begin(), part.end());
    words.insert(words.end(), {kExport, 0u, kEndpgm});
    return words;
}

// The SGPRs below 32 whose launch value reaches a use: "s4 s5".
std::string used(const Words& words, const StepOptions& options = {}) {
    const ValueUses uses(walk(words), options);
    std::string text;
    for (WordId word = 0; word < 32; ++word)
        if (uses.at_entry().test(word)) text += (text.empty() ? "s" : " s") + std::to_string(word);
    return text;
}

TEST(IrValueUses, AVectorInstructionUsesItsScalarOperand) {
    EXPECT_EQ(used(program({{v_mov(0, 4)}})), "s4");
    EXPECT_EQ(used(program({{v_mov(0, v(1))}})), "");
}

TEST(IrValueUses, ADescriptorIsNotAValue) {
    EXPECT_EQ(used(program({sample(8, 16)})), "");
    EXPECT_EQ(used(program({load(20, 4), {v_mov(0, 20)}})), "");
    EXPECT_EQ(used(program({store(8, 128)})), "");
}

TEST(IrValueUses, TheOffsetOfAnAccessIsAValue) {
    EXPECT_EQ(used(program({load(20, 4, 7), {v_mov(0, 20)}})), "s7");
    EXPECT_EQ(used(program({store(8, 5)})), "s5");
}

TEST(IrValueUses, ACopyIsUsedAsItsCopyIs) {
    const uint32_t copy = s_mov64(8, 2), more = s_mov64(10, 4);
    EXPECT_EQ(used(program({{copy, more}, sample(8, 16)})), "");
    EXPECT_EQ(used(program({{copy, more, v_mov(0, 9)}, sample(8, 16)})), "s3");
    EXPECT_EQ(used(program({{copy, more}})), "") << "nothing reads the copy";
}

TEST(IrValueUses, ADescriptorThatIsComputedFirstIsStillOne) {
    // s_and_b32 s9, s9, s2; the sampler patch of an ordinary pixel shader.
    EXPECT_EQ(used(program({{sop2(0x0e, 17, 17, 2)}, sample(8, 16)})), "");
    EXPECT_EQ(used(program({{sop2(0x0e, 17, 17, 2), v_mov(0, 17)}, sample(8, 16)})), "s2 s17");
}

TEST(IrValueUses, ARedefinitionEndsTheLaunchValue) {
    EXPECT_EQ(used(program({{s_mov32(4, 128), v_mov(0, 4)}})), "");
    EXPECT_EQ(used(program({load(4, 2), {v_mov(0, 4)}})), "");
    // On one path only: the launch value is still read on the other.
    EXPECT_EQ(used(program({{s_cmp_eq(20, 128), sopp(kScc1, 1), s_mov32(4, 128), v_mov(0, 4)}})),
              "s4 s20");
}

TEST(IrValueUses, ALoopCarriesAUseBackToItsEntry) {
    // v0 = s4; s4 = s5; while (scc) -- s5 is a value from the second iteration on.
    const Words body = {v_mov(0, 4), s_mov32(4, 5), s_cmp_eq(20, 128), sopp(kScc0, -4)};
    EXPECT_EQ(used(program({body})), "s4 s5 s20");
    const Words left = {v_mov(0, 4), s_mov32(4, 5), s_cmp_eq(20, 128), kNop};
    EXPECT_EQ(used(program({left})), "s4");
}

TEST(IrValueUses, SccCarriesAUseLikeAWord) {
    const uint32_t compare = s_cmp_eq(4, 5);
    EXPECT_EQ(used(program({{compare}})), "") << "nothing reads SCC";
    EXPECT_EQ(used(program({{compare, sopp(kScc1, 1), v_mov(0, 128)}})), "s4 s5");
    const uint32_t select = sop2(0x0a, 6, 128, 129);   // s_cselect_b32 s6, 0, 1
    EXPECT_EQ(used(program({{compare, select, v_mov(0, 6)}})), "s4 s5");
    EXPECT_EQ(used(program({{compare, select}})), "");
}

TEST(IrValueUses, M0ForInterpolationIsNotAUse) {
    const uint32_t interpolate = 0xC8080000u;   // v_interp_p1_f32 v2, v0, attr0.x
    const uint32_t relative = 0x7E028703u;   // v_movrels_b32 v1, v3
    EXPECT_EQ(used(program({{s_mov32(kM0, 30), interpolate}})), "");
    EXPECT_EQ(used(program({{s_mov32(kM0, 30), interpolate, relative}})), "s30");
    EXPECT_EQ(used(program({{s_mov32(kM0, 30), interpolate, 0xBF900002u}})), "s30");   // s_sendmsg
    EXPECT_EQ(used(program({{s_mov32(kM0, 30), interpolate, v_mov(0, kM0)}})), "s30");
}

TEST(IrValueUses, ExecAndVccAreReadByWhatRunsUnderThem) {
    EXPECT_EQ(used(program({{s_mov64(kExec, 4)}})), "s4 s5") << "the export runs under EXEC";
    EXPECT_EQ(used(program({{s_mov64(kVcc, 4)}})), "");
    EXPECT_EQ(used(program({{s_mov64(kVcc, 4), v_cndmask(0, v(1), 2)}})), "s4 s5");
    EXPECT_EQ(used(program({{s_mov32(kVcc, 4), v_cndmask(0, v(1), 2)}}), {32, false}), "s4");
}

TEST(IrValueUses, ARelativeReadCanSelectAnyLaterWord) {
    const std::string words = used(program({{sop1(0x2e, 20, 28), v_mov(0, 20)}}));
    EXPECT_EQ(words, "s28 s29 s30 s31");   // s_movrels_b32 s20, s28
}

// s_movreld_b32 s4, s5 writes s4 or a later word, so the launch value of s4 may still be there.
TEST(IrValueUses, ARelativeWriteMayLeaveTheWord) {
    EXPECT_EQ(used(program({{sop1(0x30, 4, 5), v_mov(0, 4)}})), "s4 s5");
    EXPECT_EQ(used(program({{s_mov32(4, 5), v_mov(0, 4)}})), "s5");
}

TEST(IrValueUses, AJumpToAnUnknownPlaceMayReadEverything) {
    const Words calls = {s_mov32(4, 128), kSetpc};   // s_setpc_b64 s[0:1]
    const std::string words = used(calls);
    EXPECT_EQ(words.substr(0, 14), "s0 s1 s2 s3 s5");
    // s_cbranch_scc1 into the literal of s_mov_b32 s5, 0x3f800000.
    const Words middle = {s_cmp_eq(20, 128), sopp(kScc1, 1), s_mov32(5, 255), 0x3F800000u, kEndpgm};
    EXPECT_EQ(used(middle).substr(0, 14), "s0 s1 s2 s3 s4");
}

// A discard branches past s_endpgm to an end of its own, which the module has no code for.
TEST(IrValueUses, ABranchOutOfTheProgramReadsNothing) {
    const Words discard = {s_cmp_eq(20, 128), sopp(kScc1, 2), v_mov(0, 5), kEndpgm, kEndpgm};
    EXPECT_EQ(used(discard), "s5 s20");
    const Words arm = {s_cmp_eq(20, 128), sopp(kScc1, 1), kEndpgm, v_mov(0, 5), kEndpgm};
    EXPECT_EQ(used(arm), "s20");
}

TEST(IrValueUses, AnInstructionWithoutADescriptionUsesItsOperands) {
    const Words unknown = {0xD7FF0000u, 128u << 18 | 6u << 9 | 4u};   // VOP3 0x3ff v0, s4, s6, 0
    const auto ins = walk(program({unknown}));
    ASSERT_TRUE(build_steps(ins, {}).steps[0].unknown);
    EXPECT_EQ(used(program({unknown})), "s4 s5 s6 s7") << "each may be a pair";
    // image_store v[0:3], v[0:1], s[8:15] writes no register and names its descriptor only.
    EXPECT_EQ(used(program({{0xF0200F08u, 2u << 16}})), "");
}

TEST(IrValueUses, AnswersForOneInstructionToo) {
    // s9 = s2; s10 = s3; v0 = s9
    const auto ins = walk(program({{s_mov32(9, 2), s_mov32(10, 3), v_mov(0, 9)}, load(20, 4)}));
    const ValueUses uses(ins, {});
    EXPECT_TRUE(uses.reads_value(0, 2));
    EXPECT_FALSE(uses.reads_value(1, 3));
    EXPECT_TRUE(uses.reads_value(2, 9));
    EXPECT_FALSE(uses.reads_value(3, 4)) << "a base pointer";
    EXPECT_TRUE(uses.reads_value(2, 40)) << "a read the steps do not know of counts";
}

TEST(IrValueUses, AnInstructionHasAnEffectWhenAResultIsUsed) {
    // loop: s9 = s9; s8 = s2; s10 = s3; while (s20 == 0); v0 = s10
    const auto ins = walk(program({{s_mov32(9, 9), s_mov32(8, 2), s_mov32(10, 3), s_cmp_eq(20, 128),
                                    sopp(kScc0, -5), v_mov(0, 10)}}));
    const ValueUses uses(ins, {});
    EXPECT_FALSE(uses.has_effect(0)) << "it feeds itself only";
    EXPECT_FALSE(uses.has_effect(1));
    for (uint32_t i = 2; i < ins.size(); ++i) EXPECT_TRUE(uses.has_effect(i)) << i;
    EXPECT_TRUE(uses.has_effect(static_cast<uint32_t>(ins.size())));
}

TEST(IrValueUses, AWordOfADescriptorIsAUseWhenAskedFor) {
    const auto ins = walk(program({{s_mov32(8, 2)}, sample(8, 16)}));
    EXPECT_FALSE(ValueUses(ins, {}).has_effect(0));
    EXPECT_TRUE(ValueUses(ins, {}, Use::ValueOrResource).has_effect(0));
}

TEST(IrValueUses, TheDescriptorOfAStoreIsAUseToo) {
    const auto ins = walk(program({{s_mov32(11, 2)}, store(8, 128)}));
    EXPECT_TRUE(ValueUses(ins, {}, Use::ValueOrResource).has_effect(0));
}

TEST(IrValueUses, AWordOfAPairComesFromTheSameWordOfItsSources) {
    const uint32_t select = sop2(0x0b, 12, 4, 6), nor = sop2(0x1b, 12, 4, 6);
    EXPECT_EQ(used(program({{s_cmp_eq(20, 128), select, v_mov(0, 12)}})), "s4 s6 s20");
    EXPECT_EQ(used(program({{s_cmp_eq(20, 128), select, v_mov(0, 13)}})), "s5 s7 s20");
    EXPECT_EQ(used(program({{nor, v_mov(0, 13)}})), "s5 s7");
    // SCC of a logical operation tells about both words; a shift moves bits between them.
    EXPECT_EQ(used(program({{nor, sopp(kScc1, 1), v_mov(0, 13), v_mov(0, 13)}})), "s4 s5 s6 s7");
    EXPECT_EQ(used(program({{sop2(0x21, 12, 4, 130), v_mov(0, 12)}})), "s4 s5");
}

TEST(IrValueUses, ScalarWorkThatNothingUsesIsLeftOut) {
    const auto reduced = [](const Words& words) {
        return without_unused_scalars(words.data(), words.size(), 64);
    };
    // s13 is computed for the high word of a select of which v0 takes the low word.
    const uint32_t select = sop2(0x0b, 14, 12, 6), literal_and = sop2(0x0e, 13, 4, 255);
    const Words code = program({{literal_and, 0x1234u, s_cmp_eq(20, 128), select, v_mov(0, 14)}});
    Words expected = code;
    expected[0] = expected[1] = sopp(0x00, 0);
    expected[3] = sop2(0x0a, 14, 12, 6);
    EXPECT_EQ(reduced(code), expected);
    // Both words used, or an inline double: the select stays what it is.
    EXPECT_TRUE(
        reduced(program({{s_cmp_eq(20, 128), select, v_mov(0, 14), v_mov(1, 15)}})).empty());
    EXPECT_TRUE(
        reduced(program({{s_cmp_eq(20, 128), sop2(0x0b, 14, 12, 242), v_mov(0, 14)}})).empty());
    // A branch past the first s_endpgm: s13 may be used there.
    EXPECT_TRUE(
        reduced(program({{s_cmp_eq(20, 128), sopp(kScc1, 9), sop2(0x0e, 13, 4, 5)}})).empty());
    // The exit of a discard stands there too, and reads nothing: s_mov_b64 exec, 0; exp null done.
    Words discards = program({{s_cmp_eq(20, 128), sopp(kScc1, 0), sop2(0x0e, 13, 4, 5)}});
    const size_t leaves = discards.size();
    discards[1] = sopp(kScc1, static_cast<int>(leaves) - 2);
    const Words exit{0xbefe0480u, 0xf8001890u, 0u, sopp(0x01, 0)};
    discards.insert(discards.end(), exit.begin(), exit.end());
    Words kept = discards;
    kept[2] = sopp(0x00, 0);
    EXPECT_EQ(reduced(discards), kept);
    // One that reads s13 first does use it.
    discards[leaves] = v_mov(0, 13);
    EXPECT_TRUE(reduced(discards).empty());
}

// Whether a word is read again depends on the way taken.
TEST(UnreadScalarWords, AreAskedForOnePlaceOfTheProgram) {
    const std::vector<uint32_t> code{0xBF860002u,   // 0 s_cbranch_vccz 3
                                     0x7E00026Au,   // 1 v_mov_b32 v0, vcc_lo
                                     0xBF820002u,   // 2 s_branch 5
                                     0xBEEA0380u,   // 3 s_mov_b32 vcc_lo, 0
                                     0x02000080u,   // 4 v_cndmask_b32 v0, 0, v0, vcc
                                     0xBF810000u};
    const prosper::gpu::UnreadScalarWords unread(code.data(), code.size(), 64);
    EXPECT_FALSE(unread.unread_from(1, 106));
    EXPECT_TRUE(unread.unread_from(1, 107));
    EXPECT_TRUE(unread.unread_from(3, 106)) << "written first";
    EXPECT_FALSE(unread.unread_from(3, 107)) << "v_cndmask reads both words";
    EXPECT_FALSE(unread.unread_from(0, 106));
    EXPECT_TRUE(unread.unread_from(2, 106));
}

}   // namespace
