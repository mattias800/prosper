// test_ir_cfg_exec_values -- IR_CONTROL_FLOW_PLAN step 7a. The static EXEC values and relations
// (exec_values.hpp) on synthetic streams, one per rule, and the shadow census
// (exec_value_census.hpp) over every committed fixture: no exec_within answer or complement read
// may be one the SPIR-V-id relations prove and the static relations do not.
#include "gpu/recompiler/ir/cfg/exec_values.hpp"

#include "gpu/recompiler/ir/cfg/exec_value_census.hpp"

#include "gpu/recompiler/ir/cfg_fixtures.hpp"
#include "gpu/recompiler/ir/cfg_streams.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::gpu::ir::cfg;
using prosper::test::cfg_streams::kEndpgm;
using prosper::test::cfg_streams::kExecnz;
using prosper::test::cfg_streams::kExecz;
using prosper::test::cfg_streams::kNop;
using prosper::test::cfg_streams::sopp;
using prosper::test::cfg_streams::walk;

namespace {

constexpr uint32_t kCmpVcc = 0x7C080080u;   // v_cmp_gt_f32 vcc, 0, v0
constexpr uint32_t kCmpxExec = 0x7C280080u;   // v_cmpx_gt_f32 exec, 0, v0
constexpr uint32_t kAndSaveexec = 0xBE80246Au;   // s_and_saveexec_b64 s[0:1], vcc
constexpr uint32_t kAndn2Exec = 0x8AFE7E00u;   // s_andn2_b64 exec, s[0:1], exec
constexpr uint32_t kOrExec = 0x88FE007Eu;   // s_or_b64 exec, exec, s[0:1]
constexpr uint32_t kMovExecS0 = 0xBEFE0400u;   // s_mov_b64 exec, s[0:1]
constexpr uint32_t kSaveS0 = 0xBE80047Eu;   // s_mov_b64 s[0:1], exec
constexpr uint32_t kMovExecAllOnes = 0xBEFE04C1u;   // s_mov_b64 exec, -1

struct Built {
    std::vector<Rdna2Inst> ins;
    GuestCfg cfg;
    ExecValues values;
};

Built build(const std::vector<uint32_t>& words, ExecValueOptions options = {}) {
    Built out;
    out.ins = walk(words);
    out.cfg = build_guest_cfg(out.ins, SplitPolicy{});
    out.values = build_exec_values(out.cfg, out.ins, options);
    return out;
}

ExecValue::Kind kind(const Built& b, uint32_t value) {
    return b.values.values.at(value).kind;
}

// The encodings above, decoded: a wrong constant would test some other instruction.
TEST(IrExecValues, TheTestEncodingsDecodeAsIntended) {
    const auto ins = walk({kCmpVcc, kCmpxExec, kAndSaveexec, kAndn2Exec, kOrExec, kMovExecS0,
                           kMovExecAllOnes, kEndpgm});
    ASSERT_EQ(ins.size(), 8u);
    EXPECT_EQ(ins[0].fmt, Rdna2Format::VOPC);
    EXPECT_FALSE(vopc_is_cmpx(ins[0].opcode));
    EXPECT_EQ(ins[1].fmt, Rdna2Format::VOPC);
    EXPECT_TRUE(vopc_is_cmpx(ins[1].opcode));
    EXPECT_EQ(ins[2].fmt, Rdna2Format::SOP1);
    EXPECT_EQ(ins[2].opcode, 0x24u);
    EXPECT_EQ(exec_mask_location(ins[2].src[0]), kVccLocation);
    EXPECT_EQ(ins[3].fmt, Rdna2Format::SOP2);
    EXPECT_EQ(ins[3].opcode, 0x15u);
    EXPECT_EQ(exec_mask_location(ins[3].dst), kExecLocation);
    EXPECT_EQ(exec_mask_location(ins[3].src[1]), kExecLocation);
    EXPECT_EQ(ins[4].opcode, 0x11u);
    EXPECT_EQ(ins[5].opcode, 0x04u);
    EXPECT_EQ(exec_mask_location(ins[5].dst), kExecLocation);
    EXPECT_EQ(ins[6].src[0].kind, OperandKind::InlineInt);
}

TEST(IrExecValues, AVcmpxIsAWriteWithinTheEntryValue) {
    const auto b = build({kCmpxExec, kEndpgm});
    const uint32_t entry = b.values.exec_before[0], narrowed = b.values.exec_after[0];
    EXPECT_EQ(kind(b, entry), ExecValue::Kind::Entry);
    EXPECT_EQ(kind(b, narrowed), ExecValue::Kind::Write);
    EXPECT_TRUE(b.values.within(narrowed, entry));
    EXPECT_FALSE(b.values.within(entry, narrowed));
}

// The if/else lowering: saveexec narrows, andn2 runs the second arm under the complement, and the
// or restores the saved mask.
TEST(IrExecValues, AnIfElseLoweringHasItsSubsetsAndComplement) {
    const auto b = build({kCmpVcc, kAndSaveexec, kNop, kAndn2Exec, kNop, kOrExec, kEndpgm});
    const uint32_t entry = b.values.exec_before[0];
    const uint32_t mask = b.values.exec_after[0] == entry ? b.values.defined[0][0].second : kNone;
    const uint32_t then_exec = b.values.exec_after[1], else_exec = b.values.exec_after[3];
    EXPECT_TRUE(b.values.within(mask, entry));   // VCC = EXEC & cmp
    EXPECT_TRUE(b.values.within(then_exec, entry));
    EXPECT_TRUE(b.values.within(else_exec, entry));
    EXPECT_FALSE(b.values.within(else_exec, then_exec));
    const ExecComplement fact = b.values.complement(else_exec);
    ASSERT_TRUE(fact.present());
    EXPECT_EQ(b.values.representative(fact.whole), entry);
    EXPECT_EQ(b.values.representative(fact.part), then_exec);
    EXPECT_TRUE(b.values.within(b.values.exec_after[5], entry));   // OR with a superset
    EXPECT_FALSE(b.values.complement(then_exec).present());
}

// The carry replaces VCC without naming it, so EXEC set from it is not the compared mask.
TEST(IrExecValues, ACarryIsANewMaskInVcc) {
    constexpr uint32_t kMovExecVcc = 0xBEFE046Au;   // s_mov_b64 exec, vcc
    constexpr uint32_t kCarry = 0x50040903u;   // v_add_co_ci_u32 v2, vcc, v3, v4, vcc
    constexpr uint32_t kSaveVcc = 0xBE84046Au;   // s_mov_b64 s[4:5], vcc
    constexpr uint32_t kMovExecS4 = 0xBEFE0404u;   // s_mov_b64 exec, s[4:5]
    const std::vector<uint32_t> words = {kSaveS0,  kCmpVcc,     kMovExecVcc, kMovExecS0, kCarry,
                                         kSaveVcc, kMovExecVcc, kMovExecS0,  kMovExecS4, kEndpgm};
    for (const bool halves : {false, true}) {
        const auto b = build(words, {.mask_halves = halves});
        const uint32_t compared = b.values.exec_after[2], carried = b.values.exec_after[6];
        EXPECT_EQ(b.ins[4].fmt, Rdna2Format::VOP2);
        EXPECT_FALSE(b.values.within(carried, compared)) << halves;
        EXPECT_FALSE(b.values.within(compared, carried)) << halves;
        EXPECT_EQ(b.values.representative(b.values.exec_after[8]), b.values.representative(carried))
            << halves;
    }
}

TEST(IrExecValues, AMoveIntoExecIsTheSameValue) {
    const auto b = build({kCmpVcc, kAndSaveexec, kMovExecS0, kEndpgm});
    const uint32_t entry = b.values.exec_before[0], restored = b.values.exec_after[2];
    EXPECT_EQ(kind(b, restored), ExecValue::Kind::Write);
    EXPECT_EQ(b.values.values[restored].same_as, entry);
    EXPECT_TRUE(b.values.within(entry, restored));
    EXPECT_TRUE(b.values.within(restored, entry));
}

// v_cmp; s_and_saveexec; s_cbranch_execz over one v_cmpx; merge.
std::vector<uint32_t> one_armed_if() {
    return {kCmpVcc, kAndSaveexec, sopp(kExecz, 1), kCmpxExec, kNop, kEndpgm};
}

TEST(IrExecValues, AOneArmedIfMergeIsAPhiWithinTheSkippedValue) {
    const auto b = build(one_armed_if());
    const uint32_t skipped = b.values.exec_after[1], taken = b.values.exec_after[3];
    const uint32_t merged = b.values.exec_before[4];
    EXPECT_EQ(kind(b, merged), ExecValue::Kind::Phi);
    EXPECT_TRUE(b.values.within(taken, skipped));
    EXPECT_TRUE(b.values.within(merged, skipped));
    EXPECT_FALSE(b.values.within(skipped, merged));
}

// Wave32: a mask is one dword and VCC_HI holds another. The bounds test of Silent Hill 2's compute
// program 0x49c10b6800 (pc 72..77): two compares, ANDed with a third mask, become EXEC.
TEST(IrExecValues, Wave32MaskOperationsKeepTheirSubsets) {
    constexpr uint32_t kAndVccS16 = 0x876A106Au;   // s_and_b32 vcc_lo, vcc_lo, s16
    constexpr uint32_t kAndVccHi = 0x876A6B6Au;   // s_and_b32 vcc_lo, vcc_lo, vcc_hi
    constexpr uint32_t kMovExecLoVcc = 0xBEFE036Au;   // s_mov_b32 exec_lo, vcc_lo
    constexpr uint32_t kSaveexec32S0 = 0xBE803C6Au;   // s_and_saveexec_b32 s0, vcc_lo
    constexpr uint32_t kAndn2ExecLo = 0x8A7E7E00u;   // s_andn2_b32 exec_lo, s0, exec_lo
    const std::vector<uint32_t> bounds = {kCmpVcc, kAndVccS16, kAndVccHi, kMovExecLoVcc, kEndpgm};
    const auto b = build(bounds, {.ancestor_relations = true, .wave32_masks = true});
    EXPECT_EQ(b.ins[1].opcode, kSop2OpcodeAndB32);
    EXPECT_TRUE(b.values.within(b.values.exec_after[3], b.values.exec_before[0]));
    const auto wave64 = build(bounds, {.ancestor_relations = true});
    EXPECT_FALSE(wave64.values.within(wave64.values.exec_after[3], wave64.values.exec_before[0]));

    const auto arms = build({kCmpVcc, kSaveexec32S0, kNop, kAndn2ExecLo, kNop, kEndpgm},
                            {.ancestor_relations = true, .wave32_masks = true});
    const uint32_t entry = arms.values.exec_before[0], then_exec = arms.values.exec_after[1];
    EXPECT_TRUE(arms.values.within(then_exec, entry));
    const ExecComplement fact = arms.values.complement(arms.values.exec_after[3]);
    ASSERT_TRUE(fact.present());
    EXPECT_EQ(arms.values.representative(fact.whole), entry);
    EXPECT_EQ(arms.values.representative(fact.part), then_exec);
}

// The mask in s0 does not reach into s1, and a write of VCC_HI leaves the mask in VCC_LO.
TEST(IrExecValues, AWave32MaskIsOneDword) {
    constexpr uint32_t kSaveExecLoS0 = 0xBE80037Eu;   // s_mov_b32 s0, exec_lo
    constexpr uint32_t kZeroS1 = 0xBE810380u;   // s_mov_b32 s1, 0
    constexpr uint32_t kZeroVccHi = 0xBEEB0380u;   // s_mov_b32 vcc_hi, 0
    constexpr uint32_t kZeroS0 = 0xBE800380u;   // s_mov_b32 s0, 0
    constexpr uint32_t kMovExecLoS0 = 0xBEFE0300u;   // s_mov_b32 exec_lo, s0
    constexpr uint32_t kMovExecLoVcc = 0xBEFE036Au;   // s_mov_b32 exec_lo, vcc_lo
    const ExecValueOptions options{.ancestor_relations = true, .wave32_masks = true};
    const auto kept =
        build({kSaveExecLoS0, kCmpVcc, kZeroS1, kZeroVccHi, kMovExecLoVcc, kMovExecLoS0, kEndpgm},
              options);
    const uint32_t entry = kept.values.exec_before[0];
    // Neither does a number written beside it, nor the one dword a VOP3 compare writes below it.
    constexpr uint32_t kSaveExecLoVccHi = 0xBEEB037Eu;   // s_mov_b32 vcc_hi, exec_lo
    constexpr uint32_t kMovExecLoVccHi = 0xBEFE036Bu;   // s_mov_b32 exec_lo, vcc_hi
    for (const std::vector<uint32_t>& write :
         {std::vector<uint32_t>{0x80010101u},   // s_add_u32 s1, s1, s1
          {0xD4C2006Au, 0x00020300u}}) {   // v_cmp_eq_u32_e64 vcc_lo, v0, v1
        std::vector<uint32_t> words = {kSaveExecLoS0, kSaveExecLoVccHi, kCmpxExec};
        words.insert(words.end(), write.begin(), write.end());
        words.insert(words.end(), {kMovExecLoS0, kMovExecLoVccHi, kEndpgm});
        const auto beside = build(words, options);
        for (const uint32_t back : {4u, 5u})
            EXPECT_EQ(beside.values.representative(beside.values.exec_after[back]),
                      beside.values.exec_before[0])
                << back;
    }
    EXPECT_TRUE(kept.values.within(kept.values.exec_after[4], entry));
    EXPECT_EQ(kept.values.representative(kept.values.exec_after[5]), entry);
    const auto lost = build({kSaveExecLoS0, kZeroS0, kMovExecLoS0, kEndpgm}, options);
    EXPECT_FALSE(lost.values.within(lost.values.exec_after[2], lost.values.exec_before[0]));
}

TEST(IrExecValues, ADispatchReloadEqualsTheValueReachingItsCase) {
    const auto b = build(one_armed_if(), {true});
    const uint32_t arm = b.values.exec_before[3];
    ASSERT_EQ(kind(b, arm), ExecValue::Kind::DispatchReload);
    EXPECT_EQ(b.values.representative(arm), b.values.exec_after[1]);
    EXPECT_EQ(kind(b, b.values.exec_before[0]), ExecValue::Kind::DispatchReload);
    // The merge's reload stands for its phi, so the phi's relation survives the reload.
    const uint32_t merged = b.values.exec_before[4];
    ASSERT_EQ(kind(b, merged), ExecValue::Kind::DispatchReload);
    EXPECT_EQ(kind(b, b.values.representative(merged)), ExecValue::Kind::Phi);
    EXPECT_TRUE(b.values.within(merged, arm));
}

// s_nop; header: <body>; s_cbranch_execnz header; s_endpgm.
std::vector<uint32_t> bottom_tested_loop(uint32_t body) {
    return {kNop, body, sopp(kExecnz, -2), kEndpgm};
}

TEST(IrExecValues, ALoopThatOnlyNarrowsKeepsItsHeaderWithinThePreheader) {
    const auto b = build(bottom_tested_loop(kCmpxExec));
    const uint32_t header = b.values.exec_before[1];
    EXPECT_EQ(kind(b, header), ExecValue::Kind::Phi);
    EXPECT_TRUE(b.values.within(header, b.values.exec_before[0]));
    EXPECT_TRUE(b.values.within(b.values.exec_after[1], b.values.exec_before[0]));
}

TEST(IrExecValues, ALoopThatSetsExecRefusesTheHeaderInduction) {
    const auto b = build(bottom_tested_loop(kMovExecAllOnes));
    const uint32_t header = b.values.exec_before[1];
    EXPECT_EQ(kind(b, header), ExecValue::Kind::Phi);
    EXPECT_FALSE(b.values.within(header, b.values.exec_before[0]));
}

// ancestor_relations: relations only ir/analysis asks for. s[2:3] holds the V_CMPX mask when the
// loop is entered, and `body` writes it before the back edge.
Built saved_mask_loop(uint32_t body) {
    return build({kSaveS0, kCmpxExec, 0xBE82047Eu /* s_mov_b64 s[2:3], exec */, kNop, body, kCmpVcc,
                  sopp(kExecnz, -4), kEndpgm},
                 {.ancestor_relations = true});
}

uint32_t saved_mask_phi(const Built& b) {
    for (uint32_t id = 0; id < b.values.values.size(); ++id)
        if (b.values.values[id].kind == ExecValue::Kind::Phi && b.values.values[id].location == 2)
            return id;
    return kNone;
}

TEST(IrExecValues, ASavedMaskALoopNarrowsStaysWithinItsEntryValue) {
    const Built b = saved_mask_loop(0x87826A02u);   // s_and_b64 s[2:3], s[2:3], vcc
    const uint32_t phi = saved_mask_phi(b);
    ASSERT_NE(phi, kNone);
    EXPECT_TRUE(b.values.within(phi, b.values.exec_after[1]));
}

TEST(IrExecValues, ASavedMaskALoopWidensRefusesTheInduction) {
    const Built b = saved_mask_loop(0xBE820400u);   // s_mov_b64 s[2:3], s[0:1]
    const uint32_t phi = saved_mask_phi(b);
    ASSERT_NE(phi, kNone);
    EXPECT_FALSE(b.values.within(phi, b.values.exec_after[1]));
}

TEST(IrExecValues, AUnionLiesWithinWhatBothOperandsLieWithin) {
    // s[2:3] = compare; vcc = compare; s_or_b64 s[2:3], s[2:3], vcc -- only when asked for.
    const std::vector<uint32_t> words = {0xD4040002u, 0x00010080u, kCmpVcc, 0x88826A02u, kEndpgm};
    for (const bool asked : {false, true}) {
        const Built b = build(words, {.ancestor_relations = asked});
        const auto& defined = b.values.defined[2];
        ASSERT_FALSE(defined.empty());
        EXPECT_EQ(b.values.within(defined.front().second, b.values.exec_before[0]), asked);
    }
}

struct CensusTotal {
    size_t within = 0, equal = 0, stronger = 0, complement = 0, complement_equal = 0;
    std::vector<std::string> weaker;
    void add(const ExecValueCensus& census, const std::string& where) {
        within += census.within().total();
        equal += census.within().counts[size_t(ExecCompare::Equal)];
        stronger += census.within().counts[size_t(ExecCompare::StaticStronger)];
        complement += census.complement().total();
        complement_equal += census.complement().counts[size_t(ExecCompare::Equal)];
        for (const auto& c : census.weaker())
            weaker.push_back(where + " " + c.site + " pc=" + std::to_string(c.pc) + " " + c.detail);
    }
};

// Every exec_within answer and complement read of every committed fixture, in each stage.
TEST(IrExecValuesCensus, NoFixtureComparisonIsStaticWeaker) {
    CensusTotal total;
    for (const auto& path : prosper::test::cfg_fixtures::guest_program_fixtures(__FILE__)) {
        const auto words = prosper::test::cfg_fixtures::load_words(path);
        const std::string name = path.filename().string();
        {
            ExecValueCensus census;
            (void)recompile_vertex(words.data(), words.size());
            total.add(census, name + " vertex");
        }
        {
            ExecValueCensus census;
            (void)recompile_fragment(words.data(), words.size());
            total.add(census, name + " fragment");
        }
        {
            ExecValueCensus census;
            (void)recompile_compute(words.data(), words.size(), nullptr, ComputeShaderConfig{});
            total.add(census, name + " compute");
        }
    }
    for (const auto& line : total.weaker) ADD_FAILURE() << line;
    RecordProperty("within", static_cast<int>(total.within));
    RecordProperty("static_stronger", static_cast<int>(total.stronger));
    RecordProperty("complement", static_cast<int>(total.complement));
}

// The table-less fixtures reach few exec_within calls, so the same census also runs over table-
// backed lane programs that exercise each recorder: V_CMPX, saveexec, the andn2 partition and its
// complement read, the or restore, and a one-armed execz if whose merge is a phi. Dropping the
// compare rule or the complement rule from exec_values makes this test report static-weaker.
constexpr uint32_t kCmpGtU32 = 0x7D880702u;   // v_cmp_gt_u32 vcc, v2, v3
constexpr uint32_t kCmpxGtU32 = 0x7DA80702u;   // v_cmpx_gt_u32 exec, v2, v3
constexpr uint32_t kMovV20V2 = 0x7E280302u, kMovV20V3 = 0x7E280303u;   // v_mov_b32 v20, v2/v3
constexpr uint32_t kMovV1V20 = 0x7E020314u;   // v_mov_b32 v1, v20

std::vector<std::vector<uint32_t>> recorder_programs() {
    return {
        {kCmpGtU32, kAndSaveexec, kMovV20V2, kAndn2Exec, kMovV20V3, kOrExec, kMovV1V20},
        {kSaveS0, kCmpxGtU32, sopp(kExecz, 1), kMovV20V2, kMovExecS0, kMovV1V20},
        {kCmpGtU32, kAndSaveexec, sopp(kExecz, 1), kMovV20V2, kAndn2Exec, sopp(kExecz, 1),
         kMovV20V3, kOrExec, kMovV1V20},
        // A word written under EXEC, then again under a V_CMPX narrowing of it: the second write
        // asks whether the new EXEC is within the first write's owner.
        {kSaveS0, kMovV20V2, kCmpxGtU32, kMovV20V3, kMovExecS0, kMovV1V20},
    };
}

TEST(IrExecValuesCensus, NoRecorderProgramComparisonIsStaticWeaker) {
    CensusTotal total;
    size_t index = 0;
    for (const auto& ops : recorder_programs()) {
        for (uint32_t wave : {32u, 64u}) {
            const auto p = prosper::test::ir::lane_program(ops, 64, wave);
            ExecValueCensus census;
            (void)recompile_compute(p.code.data(), p.code.size(), &p.table, p.config);
            total.add(census, "program " + std::to_string(index) + " wave" + std::to_string(wave));
        }
        ++index;
    }
    for (const auto& line : total.weaker) ADD_FAILURE() << line;
    EXPECT_GT(total.equal, 0u) << "no recorder program reached exec_within";
    EXPECT_GT(total.complement_equal, 0u) << "no recorder program read exec_complement_in";
    RecordProperty("within", static_cast<int>(total.within));
    RecordProperty("static_stronger", static_cast<int>(total.stronger));
    RecordProperty("complement", static_cast<int>(total.complement));
}

}   // namespace
