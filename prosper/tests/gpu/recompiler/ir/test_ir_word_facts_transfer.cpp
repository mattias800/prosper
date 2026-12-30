// test_ir_word_facts_transfer -- IR_CONTROL_FLOW_PLAN step 8b: what one instruction does to the
// facts, and the validity policy of ADR 0038 Decision 5 with its refused twins (#5174, #5185,
// #5193). Encodings are llvm-mc gfx1030's.
#include "gpu/recompiler/ir/word_facts_fixture.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"

#include <gtest/gtest.h>

#include <vector>

using namespace prosper::test::word_facts;
using prosper::test::cfg_streams::kEndpgm;
using prosper::test::cfg_streams::kNop;

namespace {

constexpr Validity D = Validity::Defined, A = Validity::Arbitrary, H = Validity::Hard;
using Words = std::vector<uint32_t>;

// v1, v2, s8..s19, M0 and SCC are Defined; every other word is Hard.
Entry inputs(const Entry& changes = {}) {
    Entry entry = {{vgpr_word(1), D}, {vgpr_word(2), D}, {scalar_word(kM0), D}, {kSccWord, D}};
    for (WordId word = 8; word < 20; ++word) entry[word] = D;
    for (const auto& [word, validity] : changes) entry[word] = validity;
    return entry;
}

// The analysis of `words` alone; the program ends with s_nop, where results are read.
struct Result {
    std::unique_ptr<Program> program;
    Validity operator[](WordId word) const {
        return program->at(static_cast<uint32_t>(program->ins.size()) - 2, word);
    }
    WordFact fact(WordId word) const {
        return program->fact(static_cast<uint32_t>(program->ins.size()) - 2, word);
    }
};

Result run(Words words, const Entry& entry = inputs(), const WordFactOptions& options = {}) {
    words.push_back(kNop);
    words.push_back(kEndpgm);
    return {analyze(words, entry, options)};
}

WordFactOptions wave32() {
    WordFactOptions options;
    options.wave_size = 32;
    return options;
}

constexpr WordId v3 = vgpr_word(3), v4 = vgpr_word(4), s0 = 0, s1 = 1, s8 = 8, s20 = 20;

TEST(IrWordFactsTransfer, AnInstructionTheTableCannotDescribeMakesEverythingHard) {
    const Words unmodeled = {0xDA000000u, 0x00000001u};   // ds_add_src2_u32
    const auto p = run(unmodeled, inputs({{v3, D}}));
    ASSERT_EQ(rdna2_instruction_effects(p.program->ins[0]).status, Rdna2EffectsStatus::Unmodeled);
    const auto q = run({unmodeled[0], unmodeled[1], v_mov(3, v(1)), v_mov(4, 128)});
    EXPECT_EQ(q[v3], H);
    EXPECT_EQ(q[v4], H) << "EXEC itself is no longer known";
    EXPECT_EQ(run({0xBD880001u, v_mov(4, 128)})[v4], H);   // s_subvector_loop_begin s8
}

TEST(IrWordFactsTransfer, LaneWiseResultsAreTheJoinOfTheirSources) {
    EXPECT_EQ(run({v_add(3, v(1), 2)})[v3], D);
    EXPECT_EQ(run({v_add(3, v(1), 2)}, inputs({{vgpr_word(2), A}}))[v3], A);
    EXPECT_EQ(run({v_add(3, v(1), 2)}, inputs({{vgpr_word(1), A}, {vgpr_word(2), H}}))[v3], H);
    EXPECT_EQ(run({v_mov(3, 8)}, inputs({{s8, A}}))[v3], A);
}

TEST(IrWordFactsTransfer, ASixtyFourBitResultWritesAndReadsBothWords) {
    const Words shift = {0xD6FF0003u, 0x00020282u};   // v_lshlrev_b64 v[3:4], 2, v[1:2]
    EXPECT_EQ(run(shift)[v3], D);
    EXPECT_EQ(run(shift)[v4], D);
    EXPECT_EQ(run(shift, inputs({{vgpr_word(2), H}}))[v3], H);
}

TEST(IrWordFactsTransfer, AWriteThatKeepsOldBitsKeepsTheirStatus) {
    const Words forms[] = {{v_fmac(3, v(1), 2)},
                           {0x64060501u},   // v_add_f16: the high half
                           {0x7E0602F9u, 0x00061401u},   // SDWA WORD_0 UNUSED_PRESERVE
                           v_mov_next_lane(3, 1),   // DPP: a lane whose source is off
                           {v_add(3, 250, 2), 0xAF00E401u}};   // DPP row_mask 0xa
    for (const Words& words : forms) {
        EXPECT_EQ(run(words, inputs({{v3, D}}))[v3], D) << std::hex << words[0];
        EXPECT_EQ(run(words, inputs({{v3, A}}))[v3], A) << std::hex << words[0];
        EXPECT_EQ(run(words)[v3], H) << std::hex << words[0];
    }
}

// v1 is Defined in the narrowed EXEC only; a lane-wise read is good and a cross-lane one is not.
TEST(IrWordFactsTransfer, ACrossLaneReadNeedsEveryLane) {
    const Words narrow = {v_cmpx(v(2), 2), v_mov(1, 128)};
    const auto then = [&](Words more, Validity old) {
        Words words = narrow;
        words.insert(words.end(), more.begin(), more.end());
        // v3 is Defined because DPP without BOUND_CTRL can leave a lane of it alone.
        return run(words, inputs({{vgpr_word(1), old}, {v3, D}}));
    };
    EXPECT_EQ(then({v_mov(3, v(1))}, H)[v3], D);
    const Words cross[] = {v_mov_next_lane(3, 1),
                           {0xD7770003u, 0x00241101u},   // v_permlane16 v3, v1, s8, s9
                           {0xD8D48001u, 0x03000001u},   // ds_swizzle v3, v1
                           {0xDACC0000u, 0x03000201u}};   // ds_bpermute v3, v1, v2
    for (const Words& words : cross) {
        EXPECT_EQ(then(words, H)[v3], H) << std::hex << words[0];
        EXPECT_EQ(then(words, D)[v3], D) << std::hex << words[0];
        // A permute through arbitrary lanes is a function of arbitrary values.
        EXPECT_EQ(then(words, A)[v3], words[0] >> 26 == 0x36 ? H : A) << std::hex << words[0];
    }
    // BOUND_CTRL reads zero from a lane that is off: only active lanes count, and all are written.
    const Words bounded[] = {v_mov_next_lane(3, 1, true),
                             {v_mov(3, 250), 0xFF092801u},   // DPP row_ror:8
                             {v_mov(3, 250), 0xFF096401u},   // DPP row_xmask:4
                             {v_mov(3, 250), 0xFF091101u},   // DPP row_shr:1
                             {0xD7771003u, 0x00241101u},   // v_permlane16
                             {0xD7781003u, 0x00241101u}};   // v_permlanex16
    for (const Words& words : bounded) {
        EXPECT_EQ(then(words, H)[v3], D) << std::hex << words.back();
        Words all = words;
        EXPECT_EQ(run(all, inputs({{vgpr_word(1), D}}))[v3], D) << std::hex << words.back();
    }
    // FETCH_INACTIVE reads the lane that is off.
    EXPECT_EQ(then({0xD7781803u, 0x00241101u}, H)[v3], H);
    EXPECT_EQ(then({0xD7600008u, 0x00010101u}, H)[s8], H);   // v_readlane s8, v1, 0
    EXPECT_EQ(then({v_readfirstlane(8, 1)}, H)[s8], D);
}

// The decoder leaves has_modifier set on a second dword it does not model.
TEST(IrWordFactsTransfer, AnUndecodedModifierHidesTheSources) {
    const auto p = run({v_mov(3, 250), 0x3F00E401u});   // DPP row_mask 0x3
    ASSERT_TRUE(p.program->ins[0].has_modifier);
    EXPECT_EQ(p[v3], H);
}

TEST(IrWordFactsTransfer, AWritelaneKeepsTheOtherLanes) {
    const Words writelane = {0xD7610003u, 0x00010008u};   // v_writelane v3, s8, 0
    EXPECT_EQ(run(writelane)[v3], H);
    EXPECT_EQ(run(writelane, inputs({{v3, D}}))[v3], D);
    EXPECT_EQ(run(writelane, inputs({{v3, D}, {s8, H}}))[v3], H);
}

TEST(IrWordFactsTransfer, ASwapNeedsBothWords) {
    EXPECT_EQ(run({0x7E06CB01u}, inputs({{v3, D}}))[vgpr_word(1)], D);
    EXPECT_EQ(run({0x7E06CB01u})[vgpr_word(1)], H);
}

TEST(IrWordFactsTransfer, RelativeMovesAreFailClosed) {
    EXPECT_EQ(run({0x7E068701u})[v3], H);   // v_movrels v3, v1
    const auto movreld = run({v_mov(3, 128), v_mov(4, 128), 0x7E068501u}, inputs());
    EXPECT_EQ(movreld[v3], D);   // v_movreld v3, v1: each word is the old one or v1
    const auto hard =
        run({v_mov(3, 128), v_mov(4, 128), 0x7E068501u}, inputs({{scalar_word(kM0), H}}));
    EXPECT_EQ(hard[v3], H);
    EXPECT_EQ(hard[v4], H) << "the destination may be any register from v3 up";
    EXPECT_EQ(run({0xBE882E09u})[s8], H);   // s_movrels_b32 s8, s9
    EXPECT_EQ(run({s_mov32(20, 128), 0xBE883009u}, inputs({{9, H}}))[s20], H);   // s_movreld
}

TEST(IrWordFactsTransfer, ACompareNeedsItsActiveLanesOnly) {
    const Words narrow = {v_cmpx(v(2), 2), v_mov(1, 128), v_cmp(v(1), 1), v_cndmask(3, 128, 1)};
    EXPECT_EQ(run(narrow, inputs({{vgpr_word(1), H}}))[v3], D);
    EXPECT_EQ(run({v_cmp(v(1), 1)}, inputs({{vgpr_word(1), H}}))[scalar_word(kVcc)], H);
    EXPECT_EQ(run({v_cndmask(3, 128, 1)})[v3], H) << "no launch supplies VCC";
}

TEST(IrWordFactsTransfer, ACarryChainReadsAndWritesVcc) {
    const Words chain = {0xD70F6A03u, 0x00020501u, 0x50080501u};
    EXPECT_EQ(run(chain)[v4], D);
    EXPECT_EQ(run({0x50080501u})[v4], H);
    EXPECT_EQ(run(chain, inputs({{vgpr_word(1), A}}))[v4], A);
}

TEST(IrWordFactsTransfer, HalfALaneMaskIsNotADword) {
    const uint32_t save = s_and_saveexec(0, 18), lo = s_mov32(8, 0);
    EXPECT_EQ(run({save, lo})[s8], H);
    EXPECT_EQ(run({save, lo}, inputs(), wave32())[s8], D);
    EXPECT_EQ(run({save, 0xBE881000u})[s8], D);   // s_bcnt1_i32_b64 s8, s[0:1]
    EXPECT_EQ(run({0xD4040000u, 0x00020501u, 0xD5010003u, 0x00020501u})[v3], D);
    // One dword written over half of it: the pair is neither a mask nor two dwords.
    EXPECT_EQ(run({save, s_mov32(0, 128), 0xBE881000u})[s8], H);
    EXPECT_EQ(run({save, s_mov32(0, 128), s_mov32(1, 128), 0xBE881000u})[s8], D);
    // EXEC is a mask even when two dwords were written to it.
    EXPECT_EQ(run({s_mov64(0, 18), s_mov32(8, 0)})[s8], D);
    EXPECT_EQ(run({s_mov64(kExec, 18), s_mov32(8, kExec)})[s8], H);
    // v_mbcnt_lo v3, exec_lo, 0 counts exactly that half's bits.
    EXPECT_EQ(run({0xD7650003u, 0x0001007Eu})[v3], D);
}

constexpr WordId kVccHi = kVcc + 1;
constexpr uint32_t kMinusOne = 193, kZero = 128, kLiteral = 255;
constexpr uint32_t s_bfm64(uint32_t d, uint32_t width, uint32_t offset) {
    return sop2(0x25, d, width, offset);
}

// The dwords prosper keeps of s[20:21] and VCC after `words`, from Defined sources.
void expect_dword(const Words& words, WordId low, bool held) {
    const Entry entry = inputs({{kVcc, D}, {kVccHi, D}});
    for (WordId word : {low, static_cast<WordId>(low + 1)})
        EXPECT_EQ(holds_dword(run(words, entry).fact(word).domain), held)
            << word << " after " << std::hex << words.back();
    // Either way the pair is a lane mask that can be read whole.
    Words read = words;
    read.push_back(s_mov64(kExec, low));
    read.push_back(v_mov(3, 128));
    EXPECT_EQ(run(read, entry)[v3], D) << low << " as a mask after " << std::hex << words.back();
}

// ir/lower/sop2_b64_routes.cpp, sop2_cselect_routes.cpp, sop1_b64_mask_routes.cpp.
TEST(IrWordFactsTransfer, WhichSixtyFourBitResultsAreABoolAlone) {
    for (uint32_t to : {uint32_t{s20}, kVcc}) {
        const WordId low = static_cast<WordId>(to);
        expect_dword({s_and_64(to, 8, 10)}, low, false);
        expect_dword({sop1(0x08, to, 8)}, low, false);   // s_not_b64
        expect_dword({sop1(0x0a, to, 8)}, low, false);   // s_wqm_b64
        expect_dword({s_mov64(to, 8)}, low, true);
        expect_dword({s_mov64(to, kMinusOne)}, low, true);
        expect_dword({s_mov64(to, kExec)}, low, false);
        expect_dword({sop2(0x1f, to, 8, 10)}, low, true);   // s_lshl_b64
        expect_dword({sop2(0x29, to, 8, 10)}, low, true);   // s_bfe_u64
        expect_dword({s_bfm64(to, 8, kZero)}, low, to == s20);
        expect_dword({s_bfm64(to, kVcc, kZero)}, low, false);
        expect_dword({s_cselect_64(to, 8, 10)}, low, true);
        expect_dword({s_cselect_64(to, kExec, kZero)}, low, false);
    }
}

TEST(IrWordFactsTransfer, ASelectOfTwoBoolsHasNoDwords) {
    expect_dword({s_cselect_64(20, kMinusOne, kZero)}, s20, false);
    expect_dword({s_cselect_64(20, kLiteral, kZero), 0x12345u}, s20, true);
    expect_dword({s_cselect_64(20, 8, kZero)}, s20, true);
    // s_mov_b64 of a constant keeps both, and so does a copy of it.
    const uint32_t both = s_mov64(12, kMinusOne);
    expect_dword({both, s_cselect_64(20, 12, kZero)}, s20, false);
    expect_dword({both, s_mov64(14, 12), s_cselect_64(20, 14, kZero)}, s20, false);
    expect_dword({both, s_mov64(12, 8), s_cselect_64(20, 12, kZero)}, s20, true);
    expect_dword({s_bfm64(12, 8, kZero), s_cselect_64(20, 12, kZero)}, s20, false);
    // VCC has its Bool from the launch on, whatever its dwords were written from.
    expect_dword({s_mov64(kVcc, 8), s_cselect_64(20, kVcc, kZero)}, s20, false);
    expect_dword({s_mov32(kVcc, 8), s_mov32(kVccHi, 8), s_cselect_64(20, kVcc, kZero)}, s20, false);
}

// vs_25080995's prologue: EXEC is a Bool per lane although only data was written to it, so what is
// selected from it leaves no dword in the half a 32-bit write does not replace.
TEST(IrWordFactsTransfer, ExecIsAMaskWhateverWasWrittenToIt) {
    for (uint32_t write : {s_mov64(kExec, 8), s_bfm64(kExec, 8, kZero), sop2(0x1f, kExec, 8, 10)}) {
        const auto r = run({write, s_cselect_64(kVcc, kExec, kZero), s_mov32(kVcc, 8),
                            s_mov32(20, kVccHi), s_mov32(21, kVcc)});
        EXPECT_EQ(r[s20], H) << std::hex << write;
        EXPECT_EQ(r[21], D) << std::hex << write;
        EXPECT_EQ(run({write, s_mov32(20, kExec)})[s20], H) << std::hex << write;
    }
}

TEST(IrWordFactsTransfer, DwordsThatNeedAProvedSourceAreNotKeptWithoutOne) {
    const Entry arbitrary = inputs({{s8, A}});
    const uint32_t bfm = s_bfm64(20, 8, kZero), bfe = sop2(0x29, kVcc, 10, 8);
    EXPECT_FALSE(holds_dword(run({bfm}, arbitrary).fact(s20).domain));
    EXPECT_FALSE(holds_dword(run({bfe}, arbitrary).fact(kVcc).domain));
    EXPECT_TRUE(holds_dword(run({sop2(0x29, 20, 10, 8)}, arbitrary).fact(s20).domain));
    // s_and_b32 of one half of VCC: the lanes of that half in the Bool, or the dword.
    const Words half = {sop2(0x0e, kVccHi, 8, 9)};
    EXPECT_TRUE(holds_dword(run(half).fact(kVccHi).domain));
    EXPECT_FALSE(holds_dword(run(half, arbitrary).fact(kVccHi).domain));
    EXPECT_TRUE(holds_dword(run({sop2(0x0e, 20, 8, 9)}, arbitrary).fact(s20).domain));
}

// v3 is Defined in the lanes of the inner EXEC only, and s8 is read from the first of them: Defined
// while one is active, but not in every lane.
Words read_in_narrow_exec() {
    return {s_and_saveexec(0, 10), v_mov(3, 128), v_readfirstlane(8, 3)};
}

TEST(IrWordFactsTransfer, ABitFieldMaskOfAScalarKnownInTheCurrentExecOnlyIsABool) {
    const Entry arbitrary = inputs({{v3, A}});
    const uint32_t bfm = s_bfm64(20, 8, kZero);
    Words words = read_in_narrow_exec();
    EXPECT_EQ(run(words, arbitrary)[s8], D);
    EXPECT_NE(run(words, arbitrary).fact(s8).defined_in, kAllLanes);
    words.push_back(bfm);
    EXPECT_FALSE(holds_dword(run(words, arbitrary).fact(s20).domain));
    const Words everywhere = {v_mov(3, 128), s_and_saveexec(0, 10), v_readfirstlane(8, 3), bfm};
    EXPECT_TRUE(holds_dword(run(everywhere, arbitrary).fact(s20).domain));
}

// 4016 of cs_4ba6a3f1. Outside the lanes in which s8 is Defined prosper may have the Bool alone.
TEST(IrWordFactsTransfer, AVccDwordIsClaimedInTheLanesOfItsSourceOnly) {
    const Entry arbitrary = inputs({{v3, A}});
    Words words = read_in_narrow_exec();
    EXPECT_EQ(run(words, arbitrary).fact(s8).no_hard_in, kAllLanes);
    words.push_back(sop2(0x0e, kVccHi, 8, kMinusOne));
    const Result result = run(words, arbitrary);
    EXPECT_TRUE(holds_dword(result.fact(kVccHi).domain));
    EXPECT_EQ(result[kVccHi], D);
    EXPECT_NE(result.fact(kVccHi).defined_in, kAllLanes);
    EXPECT_EQ(result.fact(kVccHi).no_hard_in, result.fact(kVccHi).defined_in);
}

// The select of two pairs without a Bool leaves none in either word, so the high word, spilled and
// reloaded as a low one, brings none: the second select picks dwords as well.
TEST(IrWordFactsTransfer, ASelectOfDwordsLeavesNoBoolInEitherWord) {
    const Words select = {s_cselect_64(20, 10, 12)};
    Words words = select;
    words.insert(words.end(), {0xD7610003u, 21u | kZero << 9});   // v3[0] = s21
    words.insert(words.end(), {0xD7600014u, v(3) | kZero << 9});   // s20 = v3[0]
    words.push_back(s_cselect_64(22, 20, kZero));
    const Result result = run(words);
    for (const WordId word : {WordId{20}, WordId{22}, WordId{23}}) {
        EXPECT_EQ(result.fact(word).domain, Domain::Data) << word;
        EXPECT_EQ(result[word], D) << word;
    }
}

TEST(IrWordFactsTransfer, TheProgramCounterIsNotHeld) {
    EXPECT_EQ(run({sop1(0x1f, 20, 0)})[s20], H);
}

TEST(IrWordFactsTransfer, AnInstructionsSourcesIncludeAnExecItReads) {
    const auto sources = [](uint32_t word, const Entry& entry = inputs()) {
        const auto r = run({s_cselect_64(kExec, 8, 10), word}, entry);
        return r.program->facts->source_validity(0, 1);
    };
    const Entry bad_scc = inputs({{kSccWord, H}});   // so EXEC is Hard before the second
    EXPECT_EQ(sources(s_and_64(20, kExec, 8)), D);
    EXPECT_EQ(sources(s_and_64(20, kExec, 8), bad_scc), H);
    EXPECT_EQ(sources(s_and_saveexec(20, 8), bad_scc), H);
    EXPECT_EQ(sources(s_and_64(20, 8, kExec), inputs({{s8, H}})), H) << "the first read";
    EXPECT_EQ(sources(sop2(0x0e, 20, 8, 9), inputs({{s8, H}})), H);
    // v_writelane_b32 v5, s8, 0 does not read EXEC: its first read is a source.
    const auto r = run({0xD7610005u, 8u | 128u << 9}, inputs({{s8, H}}));
    EXPECT_EQ(r.program->facts->source_validity(0, 0), H);
}

TEST(IrWordFactsTransfer, TheSavedMaskIsTheOldExec) {
    const auto p = run({s_and_saveexec(0, 18), kNop}, inputs({{18, A}}));
    EXPECT_EQ(p[s0], D);
    EXPECT_EQ(p[s1], D);
    EXPECT_EQ(p[scalar_word(kExec)], A);
}

// Under an EXEC prosper does not hold, a write reaches lanes prosper does not write.
TEST(IrWordFactsTransfer, AWriteUnderAnUnknownExecIsAsUnknownAsTheExec) {
    const Words words = {s_and_saveexec(0, 18), v_mov(3, 128), s_mov64(kExec, 0)};
    EXPECT_EQ(run(words, inputs({{v3, D}}))[v3], D);
    EXPECT_EQ(run(words, inputs({{v3, D}, {18, A}}))[v3], A);
    EXPECT_EQ(run(words, inputs({{v3, D}, {18, H}}))[v3], H);
}

TEST(IrWordFactsTransfer, ScalarResultsJoinTheirSourcesAndSccFollows) {
    EXPECT_EQ(run({0xBF060A09u}, inputs({{10, H}}))[kSccWord], H);   // s_cmp_eq_u32 s9, s10
    EXPECT_EQ(run({0xBF060A09u}, inputs({{kSccWord, H}}))[kSccWord], D);
    EXPECT_EQ(run({0x85080A09u}, inputs({{kSccWord, H}}))[s8], H);   // s_cselect_b32
    EXPECT_EQ(run({0xBE880509u}, inputs({{s8, H}}))[s8], H);   // s_cmov_b32 keeps the old s8
    EXPECT_EQ(run({0xBE880509u})[s8], D);
    EXPECT_EQ(run({0xB7880001u}, inputs({{s8, A}}))[s8], A);   // s_addk_i32 s8, 1
    EXPECT_EQ(run({0xB908F801u})[s8], H);   // s_getreg_b32: hardware state
    EXPECT_EQ(run({s_mov32(8, 125)}, inputs({{s8, H}}))[s8], D);   // null reads zero
}

// v3, v1, s[8:11], s12 offen
// NOLINTNEXTLINE(bugprone-throwing-static-initialization): two words, in a test binary.
const Words kBufferLoad = {0xE0301000u, 0x0C020301u};

TEST(IrWordFactsTransfer, ALoadFromAnArbitraryAddressIsArbitrary) {
    const Words loads[] = {kBufferLoad,
                           {0xD8D80000u, 0x03000001u},   // ds_read_b32 v3, v1
                           {0xF0000108u, 0x00020301u},   // image_load v3, v[1:2]
                           {0xF0800108u, 0x00820301u}};   // image_sample v3, v[1:2]
    for (const Words& load : loads) {
        const auto good = run(load);
        EXPECT_EQ(good[v3], D) << std::hex << load[0];
        EXPECT_TRUE(good.fact(v3).loaded);
        EXPECT_EQ(run(load, inputs({{vgpr_word(1), A}}))[v3], A) << std::hex << load[0];
        EXPECT_EQ(run(load, inputs({{vgpr_word(1), H}}))[v3], H) << std::hex << load[0];
    }
}

// A mask of a comparison is about the lanes of this wave, whatever memory the operands came from.
TEST(IrWordFactsTransfer, AComparesMaskIsNotAWordFromMemory) {
    // s_buffer_load_dwordx2 s[20:21], s[8:11], 0; then a compare into the pair, or a copy of it.
    const Words load = {0xF4240504u, 0xFA000000u};
    const auto loaded = run(load);
    const auto compared = run({load[0], load[1], 0xD4C20014u, 0x00020214u});   // of s20 and v1
    const auto copied = run({load[0], load[1], 0xBE960414u});   // s_mov_b64 s[22:23], s[20:21]
    for (WordId half : {20, 21}) {
        EXPECT_TRUE(loaded.fact(half).loaded);
        EXPECT_FALSE(compared.fact(half).loaded);
        EXPECT_TRUE(copied.fact(half + 2).loaded);
    }
}

// SCC is one bit for the whole wave: a mask it chooses names no lanes from memory. The number it chooses
// may still be one from memory.
TEST(IrWordFactsTransfer, AChoiceByAConditionFromMemoryIsNotAWordFromMemory) {
    // The load; s_cmp_eq_u32 s20, 0; s_cselect_b64 s[22:23], exec, 0 or s_cselect_b32 s22, s20, 0.
    const Words condition = {0xF4240504u, 0xFA000000u, 0xBF068014u};
    const auto with = [&](uint32_t choice) {
        Words all = condition;
        all.push_back(choice);
        return run(all);
    };
    const auto mask = with(0x8596807Eu), number = with(0x85168014u);
    EXPECT_FALSE(mask.fact(22).loaded);
    EXPECT_FALSE(mask.fact(23).loaded);
    EXPECT_TRUE(number.fact(22).loaded);
}

// A lane that was spilled to knows for itself whether its word is from memory, whatever the VGPR held.
TEST(IrWordFactsTransfer, ASpilledLaneOfALoadedVectorIsNotAWordFromMemory) {
    const Words spill = {0xD7610003u, 0x0001020Au};   // v_writelane_b32 v3, s10, 1
    const auto lane = [&](uint32_t selector) {
        Words all = kBufferLoad;   // of v3
        all.insert(all.end(), spill.begin(), spill.end());
        all.insert(all.end(),
                   {0xD7600016u, 0x103u | selector << 9u});   // v_readlane_b32 s22, v3, lane
        return run(all).fact(22).loaded;
    };
    EXPECT_FALSE(lane(129));
    EXPECT_TRUE(lane(130));
}

TEST(IrWordFactsTransfer, AScalarAddressMustBeDefined) {
    for (Validity bad : {A, H}) {
        EXPECT_EQ(run(kBufferLoad, inputs({{12, bad}}))[v3], H);   // SOFFSET
        EXPECT_EQ(run({0xF4040504u, 0x18000000u}, inputs({{12, bad}}))[21], H);   // s_load_dwordx2
        // A buffer's range holds whatever offset it is read at.
        EXPECT_EQ(run({0xF4240504u, 0x18000000u}, inputs({{12, bad}}))[21], bad);
    }
}

// The emitter binds what the resource table resolved and never reads the descriptor's words. Only an
// arbitrary address asks about them, because #5193 rests on the resource's own bounds: words nothing
// fixed still name some resource, a hard one names none.
TEST(IrWordFactsTransfer, ADescriptorOnlyMattersAtAnArbitraryAddress) {
    const WordId address = vgpr_word(1);
    const Words image = {0xF0000108u, 0x00020301u}, sample = {0xF0800108u, 0x00820301u};
    for (Validity bad : {A, H}) {
        EXPECT_EQ(run(kBufferLoad, inputs({{11, bad}}))[v3], D);
        EXPECT_EQ(run(image, inputs({{15, bad}}))[v3], D);
        EXPECT_EQ(run(sample, inputs({{19, bad}}))[v3], D);
        EXPECT_EQ(run({0xF4000504u, 0xFA000000u}, inputs({{9, bad}}))[s20], D);   // s_load_dword
        EXPECT_EQ(run(kBufferLoad, inputs({{11, bad}, {address, A}}))[v3], bad);
        EXPECT_EQ(run(image, inputs({{15, bad}, {address, A}}))[v3], bad);
        EXPECT_EQ(run(sample, inputs({{19, bad}, {address, A}}))[v3], bad);
        EXPECT_EQ(run(kBufferLoad, inputs({{11, bad}, {address, H}}))[v3], H);
    }
    EXPECT_EQ(run({0xF4000504u, 0xFA000000u})[s20], D);
    EXPECT_EQ(run({0xF4240504u, 0x18000000u})[21], D);
    EXPECT_EQ(run({0xF4900500u, 0u})[s20], H);   // s_memtime
}

// D16 packs two components into each VGPR. An odd count leaves the upper half of the last one alone.
TEST(IrWordFactsTransfer, AHalfWidthImageLoadKeepsTheHalfItDoesNotWrite) {
    const WordId v4 = vgpr_word(4);
    // image_load v3, v[1:2] d16, with the component mask in DMASK.
    const auto load = [](uint32_t dmask) { return Words{0xF0000008u | dmask << 8, 0x80020301u}; };
    const Entry old = inputs({{v3, H}, {v4, H}});
    EXPECT_EQ(run(load(0x1), old)[v3], H) << "one component: v3's upper half is the old one";
    EXPECT_EQ(run(load(0x1), inputs({{v3, D}}))[v3], D);
    EXPECT_EQ(run(load(0x3), old)[v3], D);
    EXPECT_EQ(run(load(0x3), old)[v4], H) << "two components fit in v3";
    EXPECT_EQ(run(load(0x7), old)[v3], D);
    EXPECT_EQ(run(load(0x7), old)[v4], H);
    EXPECT_EQ(run(load(0xf), old)[v4], D);
    // image_gather4_lz v3, v[1:2] dmask:0x1 d16: the mask picks the channel, four texels return.
    EXPECT_EQ(run({0xF11C0108u, 0x80820301u}, old)[v4], D);
}

// A buffer atomic is held to its buffer's bounds, so at an address nothing fixed it returns a word
// nothing fixed; LDS and GDS have no such bound.
TEST(IrWordFactsTransfer, OnlyABoundsCheckedAtomicMayMeetAnArbitraryAddress) {
    const Words atomic = {0xE0C85000u, 0x80020301u};   // buffer_atomic_add v3, v1 glc
    EXPECT_EQ(run(atomic, inputs({{v3, D}}))[v3], D);
    EXPECT_EQ(run(atomic, inputs({{v3, A}}))[v3], A);
    EXPECT_EQ(run(atomic, inputs({{v3, D}, {vgpr_word(1), A}}))[v3], A);
    EXPECT_EQ(run(atomic, inputs({{v3, H}}))[v3], H);
    EXPECT_EQ(run(atomic, inputs({{v3, D}, {vgpr_word(1), H}}))[v3], H);
    const Words lds = {0xD8800000u, 0x03000201u};   // ds_add_rtn_u32 v3, v1, v2
    EXPECT_EQ(run(lds)[v3], D);
    EXPECT_EQ(run(lds, inputs({{vgpr_word(1), A}}))[v3], H);
    EXPECT_EQ(run(lds, inputs({{vgpr_word(2), A}}))[v3], H);
    EXPECT_EQ(run({0xD8DA0000u, 0x03000001u}, inputs({{vgpr_word(1), A}}))[v3], H);   // gds
    // Without GLC, and for a store, VDATA is a source and keeps its fact.
    EXPECT_EQ(run({0xE0C81000u, 0x80020301u}, inputs({{v3, A}}))[v3], A);
    EXPECT_EQ(run({0xE0701000u, 0x80020301u}, inputs({{v3, A}}))[v3], A);
}

// Silent Hill 2's compute program 0x49c10b6800 (pc 1142) counts with what an image atomic returns.
TEST(IrWordFactsTransfer, AnImageAtomicReturnsAWordAsKnownAsItsAddress) {
    const Words atomic = {0xF0442108u, 0x00020301u};   // image_atomic_add v3, v[1:2] 2d glc
    const Entry all = inputs({{vgpr_word(2), D}, {v3, D}});
    EXPECT_EQ(run(atomic, all)[v3], D);
    for (const WordId word : {vgpr_word(1), vgpr_word(2), v3}) {
        for (const Validity bad : {A, H}) {
            Entry one_bad = all;
            one_bad[word] = bad;
            EXPECT_EQ(run(atomic, one_bad)[v3], bad) << word;
        }
    }
    // Without GLC the sum stays in memory and VDATA keeps its fact.
    EXPECT_EQ(run({0xF0440108u, 0x00020301u}, inputs({{v3, A}}))[v3], A);
    // A compare-and-swap reads two words and returns one, which nobody has described.
    EXPECT_EQ(run({0xF0402308u, 0x00020301u}, all)[v3], H);
}

TEST(IrWordFactsTransfer, UnmodelledMemoryFormsAreHard) {
    EXPECT_EQ(run({0xF0880108u, 0x00820301u})[v3], H);   // image_sample_d
    EXPECT_EQ(run({0xD8F80000u, 0x03000000u}, inputs({{scalar_word(kM0), A}}))[v3], H);   // append
}

TEST(IrWordFactsTransfer, NsaAddressesNameTheirOwnRegisters) {
    const Words load = {0xF000010Au, 0x00020301u, 0x00000006u};   // image_load v3, [v1, v6]
    EXPECT_EQ(run(load)[v3], H);
    EXPECT_EQ(run(load, inputs({{vgpr_word(6), D}, {vgpr_word(2), H}}))[v3], D);
}

TEST(IrWordFactsTransfer, PackedAndDerivativeAddressesAreCounted) {
    // image_load v3, v1 a16: x and y share one dword.
    const Words packed = {0xF0000108u, 0x40020301u};
    EXPECT_EQ(run(packed, inputs({{vgpr_word(2), H}}))[v3], D);
    EXPECT_EQ(run(packed, inputs({{vgpr_word(1), H}}))[v3], H);
    const Words lod = {0xF1800108u, 0x00820301u};   // image_get_lod v3, v[1:2]
    EXPECT_EQ(run(lod)[v3], D);
    EXPECT_EQ(run(lod, inputs({{vgpr_word(2), H}}))[v3], H);
    // image_sample_d v7, v[1:6]: four gradients and the coordinates.
    const Words sample = {0xF0880108u, 0x00820701u};
    Entry all = inputs();
    for (int reg = 1; reg <= 6; ++reg) all[vgpr_word(reg)] = D;
    EXPECT_EQ(run(sample, all)[vgpr_word(7)], D);
    const Words coarse = {0xF1A00108u, 0x00820701u};   // image_sample_cd, the same operands
    EXPECT_EQ(run(coarse, all)[vgpr_word(7)], D);
    for (int reg = 1; reg <= 6; ++reg) {
        Entry one_bad = all;
        one_bad[vgpr_word(reg)] = H;
        EXPECT_EQ(run(sample, one_bad)[vgpr_word(7)], H) << reg;
        EXPECT_EQ(run(coarse, one_bad)[vgpr_word(7)], H) << reg;
    }
}

TEST(IrWordFactsTransfer, AHalfLoadKeepsTheOtherHalfAndTfeWritesAStatusWord) {
    const Words half = {0xE0901000u, 0x80020301u};   // buffer_load_short_d16
    EXPECT_EQ(run(half)[v3], H);
    EXPECT_EQ(run(half, inputs({{v3, D}}))[v3], D);
    EXPECT_EQ(run({0xE0301000u, 0x80820301u})[v4], D);   // tfe
    EXPECT_EQ(run({0xE0301000u, 0x80020301u})[v4], H);
}

TEST(IrWordFactsTransfer, NativeInterpolationSuppliesP2AndMovButNotP1) {
    WordFactOptions native;
    native.native_interpolation = true;
    EXPECT_EQ(run({0xC80D0002u}, inputs(), native)[v3], D);
    EXPECT_EQ(run({0xC80E0002u}, inputs(), native)[v3], D);
    EXPECT_EQ(run({0xC80C0001u}, inputs({{v3, D}}), native)[v3], H);
    // Every P1 and then every P2, as compilers emit them: no instruction can see the P1 results.
    const Words both = {0xC80C0001u, 0xC8100001u, 0xC80D0002u, 0xC8110002u};
    EXPECT_EQ(run(both, inputs({{v3, D}}), native)[v3], D);
    const Words seen = {0xC80C0001u, v_mov(4, v(3)), 0xC80D0002u};
    EXPECT_EQ(run(seen, inputs({{v3, D}}), native)[v4], H);
    const Words unseen = {0xC80C0001u, v_mov(4, 128), 0xC80D0002u};
    EXPECT_EQ(run(unseen, inputs({{v3, D}}), native)[v3], D);
    // V_CMPX leaves lanes P2 does not reach, and they keep what P1 wrote.
    const Words narrowed = {s_mov64(0, kExec), 0xC80C0001u, v_cmpx(128, 5), 0xC80D0002u,
                            s_mov64(kExec, 0)};
    EXPECT_EQ(run(narrowed, inputs({{v3, D}, {vgpr_word(5), D}}), native)[v3], H);
    EXPECT_EQ(run({0xC80D0002u})[v3], H) << "P2 accumulates onto P1's result";
    EXPECT_EQ(run({0xC80C0001u, 0xC80D0002u})[v3], D);
}

}   // namespace
