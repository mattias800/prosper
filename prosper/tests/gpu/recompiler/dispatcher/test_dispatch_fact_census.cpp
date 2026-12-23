// test_dispatch_fact_census -- IR_CONTROL_FLOW_PLAN step 9 in shadow: the facts plan_facts computes
// for a dispatcher region against one validity analysis over the region's own blocks
// (dispatcher/shadow/), and the entry state the analysis starts from.
#include "gpu/recompiler/dispatcher/dispatcher_matrix.hpp"
#include "gpu/recompiler/dispatcher/shadow/dispatch_fact_census.hpp"
#include "gpu/recompiler/dispatcher/region_entry.hpp"
#include "gpu/recompiler/dispatcher/validity_source.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"
#include "gpu/recompiler/ir/word_facts_fixture.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

namespace {
namespace matrix = prosper::test::dispatcher;
using namespace prosper::gpu;
using namespace prosper::gpu::ir::analysis;
using namespace prosper::gpu::dispatcher;
using namespace prosper::gpu::dispatcher::shadow;
using namespace prosper::test::word_facts;
using matrix::Words;

std::string describe(const FactCase& c) {
    return std::string(fact_field_name(c.field)) + " pc=" + std::to_string(c.pc) +
           " entry=" + std::to_string(c.block_pc) + " " + word_name(c.word) + ": " +
           validity_name(c.plan) + " -> " + validity_name(c.analysis) + " " +
           word_compare_name(c.compare) + "/" + fact_gap_name(c.gap) + " (" + c.reason + ")";
}

// One guest wave that runs the program as a single dispatcher region.
matrix::Variant variant(uint32_t wave) {
    return {wave, wave, wave};
}

constexpr uint32_t kBranchNext = 0xbf820000u, kEnd = 0xbf810000u, kMinusOne = 193, kOne = 129;

const FactCase* find(const DispatchFactCensus& census, uint32_t pc, WordId word) {
    const auto at = std::ranges::find_if(
        census.cases(), [&](const FactCase& c) { return c.pc == pc && c.word == word; });
    return at == census.cases().end() ? nullptr : &*at;
}

TEST(DispatchFactCensus, TheMatrixAgreesAndItsModulesAreUnchanged) {
    size_t compared = 0, equal = 0;
    for (const auto& body : matrix::bodies())
        for (uint32_t f = 0; f < static_cast<uint32_t>(matrix::Frame::Count); ++f)
            for (const auto& v : matrix::compute_variants()) {
                const auto frame = static_cast<matrix::Frame>(f);
                const Words code = matrix::program(body, frame, v.wave);
                const auto plain = matrix::compile_compute(code, v);
                const DispatchFactCensus census;
                const auto observed = matrix::compile_compute(code, v);
                const std::string name =
                    std::string(body.name) + '/' + matrix::frame_name(frame) + '/' + v.name();
                ASSERT_EQ(observed.module, plain.module) << name;
                EXPECT_EQ(observed.rejection, plain.rejection) << name;
                for (const FactRegion& region : census.regions()) {
                    EXPECT_NE(region.compared, region.refused) << name;
                    compared += region.compared ? 1 : 0;
                    equal += region.equal;
                }
                if (plain.module.empty()) continue;
                for (const FactCase& c : census.cases())
                    if (c.gap == FactGap::None)
                        EXPECT_EQ(fact_effect(c), FactEffect::None) << name << ' ' << describe(c);
            }
    std::printf("dispatch-facts compared=%zu equal=%zu\n", compared, equal);
    EXPECT_GT(compared, 2000u);
    EXPECT_GT(equal, 15000u);
}

// v9 never gets a value and nothing marked it: the plan takes the variable's zero for a value.
TEST(DispatchFactCensus, AWordTheRegionNeverHadIsAContradiction) {
    const ValiditySourceScope plan(ValiditySource::Plan);
    const Words code{kBranchNext, v_mov(6, v(9)), v_cmp(v(9), 9), kEnd};
    const DispatchFactCensus census;
    matrix::compile_compute(code, variant(64));
    const FactCase* move = find(census, 1, vgpr_word(9));
    const FactCase* compare = find(census, 2, vgpr_word(9));
    ASSERT_TRUE(move && compare);
    EXPECT_EQ(move->compare, WordCompare::Contradicts);
    EXPECT_EQ(move->reason, "launch v9 [0]");
    // The move hands the state on; the compare needs the value.
    EXPECT_EQ(fact_effect(*move), FactEffect::None);
    EXPECT_EQ(fact_effect(*compare), FactEffect::Refuses);
    EXPECT_EQ(census.count(FactField::VectorWord, WordCompare::Contradicts, FactGap::None), 2u);
}

// The same words with a value: nothing to report, and the reads are counted.
TEST(DispatchFactCensus, AHeldWordIsEqual) {
    const ValiditySourceScope plan(ValiditySource::Plan);
    const Words code{v_mov(9, kOne), kBranchNext, v_mov(6, v(9)), v_cmp(v(9), 9), kEnd};
    const DispatchFactCensus census;
    matrix::compile_compute(code, variant(64));
    EXPECT_TRUE(census.cases().empty()) << describe(census.cases().front());
    ASSERT_EQ(census.regions().size(), 1u);
    EXPECT_TRUE(census.regions()[0].compared);
    EXPECT_EQ(census.regions()[0].equal, 3u);   // v9 twice at the second compare, once at the move
}

// Only a read that can still see the entry value is a case. v9 has none, as above.
TEST(DispatchFactCensus, AWriteHidesTheEntryValueInItsOwnLanes) {
    const ValiditySourceScope plan(ValiditySource::Plan);
    const uint32_t cmp = 0xd4c20008u, zero = 0x00010100u;   // v_cmp_eq_u32 s[8:9], v0, 0
    const Words replaced{cmp, zero, kBranchNext, v_mov(9, kOne), v_mov(6, v(9)), kEnd};
    const Words narrowed{cmp,
                         zero,
                         kBranchNext,
                         s_mov64(kExec, 8),
                         v_mov(9, kOne),
                         v_mov(6, v(9)),
                         s_mov64(kExec, kMinusOne),
                         v_mov(7, v(9)),
                         kEnd};
    {
        const DispatchFactCensus census;
        matrix::compile_compute(replaced, variant(64));
        EXPECT_TRUE(census.cases().empty()) << describe(census.cases().front());
    }
    const DispatchFactCensus census;
    matrix::compile_compute(narrowed, variant(64));
    EXPECT_FALSE(find(census, 5, vgpr_word(9)));
    EXPECT_TRUE(find(census, 7, vgpr_word(9)));
}

TEST(DispatchFactCensus, HalfOfAMaskIsAGapOfItsOwn) {
    const Words code{s_mov32(20, kExec), kBranchNext,    v_mov(6, 20),
                     kBranchNext,        v_cmp(v(6), 6), kEnd};
    const DispatchFactCensus census;
    matrix::compile_compute(code, variant(64));
    const FactCase* word = find(census, 2, scalar_word(20));
    const FactCase* copy = find(census, 4, vgpr_word(6));
    ASSERT_TRUE(word && copy);
    EXPECT_EQ(word->gap, FactGap::MaskHalf) << describe(*word);
    EXPECT_EQ(copy->gap, FactGap::MaskHalf) << describe(*copy);
}

TEST(DispatchFactCensus, TheEffectIsTheReadersVerdict) {
    FactCase c;
    c.plan = Validity::Hard;
    c.analysis = Validity::Arbitrary;
    EXPECT_EQ(fact_effect(c), FactEffect::None);   // a reader that passes the state on
    c.strict = true;
    EXPECT_EQ(fact_effect(c), FactEffect::Admits);
    c.must_be_defined = true;
    EXPECT_EQ(fact_effect(c), FactEffect::None);
    c.plan = Validity::Defined;
    EXPECT_EQ(fact_effect(c), FactEffect::Refuses);
    c.resource = true;   // the binding owns it
    EXPECT_EQ(fact_effect(c), FactEffect::None);
}

// Two regions over one RegState, as the phases around a barrier are. v9 is written under s[8:9]
// only, so the second region starts without a value for the other lanes.
TEST(DispatchFactCensus, AResumedRegionStartsFromWhatTheLastOneHandedOn) {
    const Words code{0xd4c20008u,
                     0x00010100u,   // v_cmp_eq_u32 s[8:9], v0, 0
                     v_mov(8, kOne),
                     s_mov64(kExec, 8),
                     v_mov(9, kOne),
                     s_mov64(kExec, kMinusOne),
                     kEnd,
                     v_mov(5, v(8)),
                     v_mov(6, v(9)),
                     v_mov(7, v(1)),
                     kEnd};
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code.data(), 7, ins);
    std::vector<Rdna2Inst> second;
    rdna2_walk(code.data() + 7, 4, second);
    for (Rdna2Inst& in : second) in.pc += 7;
    SpirvCompute b;
    b.native_subgroup_size = 64;
    b.begin(8, nullptr, 64, 1, 1, 64, 0, true, true);
    RegState state;
    state.exec = b.btrue();
    state.vcc = b.bfalse();
    state.max_vgpr = 12;
    state.vector_wave_size = 64;
    for (int reg = 0; reg < 8; ++reg) state.vreg[reg] = b.load_input(static_cast<uint32_t>(reg));
    state.vreg_source_marks[9].placeholder = true;
    state.vreg_source_marks[9].hard = true;
    const DispatchFactCensus census;
    for (const auto* region : {&ins, &second})
        ASSERT_TRUE(emit_cfg_state_machine(
            b, state, *region, {}, nullptr, true, false,
            [](RegState&, const Rdna2Inst&) { return false; }, code.data(), code.size(), 0, false));
    ASSERT_EQ(census.regions().size(), 2u);
    EXPECT_FALSE(census.regions()[0].resumed);
    EXPECT_TRUE(census.regions()[1].resumed);
    EXPECT_TRUE(census.regions()[1].compared);
    const RegionEntry entry = region_entry(state, 64);
    EXPECT_EQ(entry.words[vgpr_word(8)], uniform_fact(Validity::Defined));
    EXPECT_NE(entry.words[vgpr_word(9)].defined_in, kAllLanes);
    EXPECT_FALSE(entry.options.entry_exec_full);
    for (const FactCase& c : census.cases())
        EXPECT_EQ(fact_effect(c), FactEffect::None) << describe(c);
}

struct Entry : ::testing::Test {
    RegState rs;
    Entry() { rs.exec = 1; }
    WordFact at(WordId word, uint32_t wave = 64) const {
        return region_entry(rs, wave, {40}).words[word];
    }
};

TEST_F(Entry, AScalarNeedsAValueThatIsNoPlaceholder) {
    rs.sreg = {{4, 11}, {5, 11}, {kM0, 11}};
    rs.sreg_input = {{6, 11}};
    rs.sreg_merge_placeholder.insert(5);
    EXPECT_EQ(at(scalar_word(4)), uniform_fact(Validity::Defined));
    EXPECT_EQ(at(scalar_word(6)), uniform_fact(Validity::Defined));
    EXPECT_EQ(at(kM0Word), uniform_fact(Validity::Defined));
    EXPECT_EQ(at(scalar_word(5)), uniform_fact(Validity::Hard));
    EXPECT_EQ(at(scalar_word(7)), uniform_fact(Validity::Hard));
}

TEST_F(Entry, ABoundDescriptorIsTheLaunchsUntilItIsWritten) {
    EXPECT_EQ(at(scalar_word(40)), uniform_fact(Validity::Defined));
    rs.sreg_written.insert(40);
    EXPECT_EQ(at(scalar_word(40)), uniform_fact(Validity::Hard));
}

TEST_F(Entry, ALaneSlotHoldsAScalarUnlessItIsAPlaceholder) {
    rs.vgpr_lane_slots[3] = {{0, 11}, {1, 11}};
    rs.lane_slot_merge_placeholder.insert({3, 1});
    EXPECT_EQ(region_entry(rs, 64).options.entry_slots, std::set<WordId>{lane_slot(3, 0)});
}

// The Bool of s[20:21] is good and so is the dword in s20, but the one in s21 may be a zero from a
// merge. A mask fact would let the next block read that zero as data.
TEST_F(Entry, AMaskDoesNotHideAFabricatedDword) {
    rs.sreg_bool = {{20, 9}};
    rs.sreg = {{20, 11}, {21, 11}};
    rs.sreg_merge_placeholder.insert(21);
    WordFact both = uniform_fact(Validity::Defined, Domain::DataAndBool);
    both.mask = kEntryMasks + 20;
    EXPECT_EQ(at(scalar_word(20)), both);
    EXPECT_EQ(at(scalar_word(20), 32), uniform_fact(Validity::Defined));
    for (const uint32_t wave : {32u, 64u})
        EXPECT_EQ(at(scalar_word(21), wave), uniform_fact(Validity::Hard));
}

// Every shell starts with a false SCC and VCC mask that no launch provides, and an id does not say
// whether it is that false. VCC's words as scalar data were written by somebody.
TEST_F(Entry, SccAndTheVccMaskAreNotKnownToBeWritten) {
    rs.scc = 3;
    rs.vcc = 9;
    for (const uint32_t wave : {32u, 64u}) {
        EXPECT_EQ(at(kSccWord, wave), uniform_fact(Validity::Hard));
        EXPECT_EQ(at(kVccWord, wave), uniform_fact(Validity::Hard));
        EXPECT_EQ(at(kVccWord + 1, wave), uniform_fact(Validity::Hard));
    }
    rs.sreg = {{106, 11}, {107, 11}};
    EXPECT_EQ(at(kVccWord), uniform_fact(Validity::Defined));
    EXPECT_EQ(at(kVccWord + 1), uniform_fact(Validity::Defined));
}

TEST_F(Entry, AMaskIsAPairInWave64AndAWordInWave32) {
    rs.sreg_bool = {{20, 9}, {22, 9}, {24, 9}};
    rs.sreg_bool_b32.insert(24);
    rs.sreg = {{21, 11}};
    const auto half = [](Domain domain, uint32_t base) {
        WordFact fact = uniform_fact(Validity::Defined, domain);
        fact.mask = kEntryMasks + base;
        return fact;
    };
    EXPECT_EQ(at(scalar_word(20)), half(Domain::MaskLo, 20));
    EXPECT_EQ(at(scalar_word(21)), half(Domain::DataAndBool, 20));   // held as a dword as well
    EXPECT_EQ(at(scalar_word(23)), half(Domain::MaskHi, 22));
    EXPECT_EQ(at(scalar_word(24)), uniform_fact(Validity::Hard));   // no Wave64 mask
    EXPECT_EQ(at(scalar_word(24), 32), uniform_fact(Validity::Defined));
    EXPECT_EQ(at(scalar_word(25), 32), uniform_fact(Validity::Hard));
}

TEST_F(Entry, AVectorMarkSaysWhichLanesAreMissing) {
    for (int reg = 0; reg < 6; ++reg) rs.vreg[reg] = 11;
    auto& marks = rs.vreg_source_marks;
    for (int reg = 1; reg < 6; ++reg) marks[reg].placeholder = true;
    for (int reg = 2; reg < 6; ++reg) marks[reg].hard = true;
    marks[3].arbitrary = marks[5].arbitrary = true;
    marks[4].outside_exec = marks[5].outside_exec = rs.exec;
    EXPECT_EQ(at(vgpr_word(0)), uniform_fact(Validity::Defined));
    EXPECT_EQ(at(vgpr_word(1)), uniform_fact(Validity::Hard));
    EXPECT_EQ(at(vgpr_word(2)), uniform_fact(Validity::Hard));
    EXPECT_EQ(at(vgpr_word(3)), uniform_fact(Validity::Arbitrary));
    EXPECT_EQ(at(vgpr_word(4)), (WordFact{.defined_in = kEntryLanes, .no_hard_in = kEntryLanes}));
    EXPECT_EQ(at(vgpr_word(5)), (WordFact{.defined_in = kEntryLanes, .no_hard_in = kAllLanes}));
    EXPECT_EQ(at(vgpr_word(6)), uniform_fact(Validity::Hard));   // no value at all
    marks[4].outside_exec = rs.exec + 1;   // another EXEC
    EXPECT_EQ(at(vgpr_word(4)), uniform_fact(Validity::Hard));
}

}   // namespace
