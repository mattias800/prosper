// test_ir_emission_facts -- IR_CONTROL_FLOW_PLAN step 10: what EmissionFacts answers for a VGPR read,
// and everything it must not answer.
#include "gpu/recompiler/ir/analysis/emission_facts.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_census.hpp"
#include "gpu/recompiler/ir/word_facts_fixture.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <utility>
#include <vector>

using namespace prosper::test::word_facts;
using prosper::test::cfg_streams::kEndpgm;
using prosper::test::cfg_streams::kExecz;
using prosper::test::cfg_streams::kScc1;
using prosper::test::cfg_streams::sopp;

namespace {

using Words = std::vector<uint32_t>;

// v_writelane_b32 vD, 0, 3
Words v_writelane(uint32_t d) {
    return {0xD7610000u | d, 128u | 131u << 9};
}
Words operator+(Words a, const Words& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

std::vector<Rdna2Inst> walk_at(Words code, uint32_t pc) {
    code.push_back(kEndpgm);
    auto ins = prosper::test::cfg_streams::walk(code);
    for (Rdna2Inst& in : ins) in.pc += pc;
    return ins;
}

// One program entered from a launch where v0..v7 and s0..s7 are Defined, unless `hard` names it.
struct Compile {
    EmissionFacts facts;
    std::vector<Rdna2Inst> ins;

    void begin(Words code, int hard = -1, bool dispatcher = false) {
        WordLaunch launch;
        for (int reg = 0; reg < 8; ++reg) {
            launch.words[scalar_word(reg)] = uniform_fact(Validity::Defined);
            if (reg != hard) launch.words[vgpr_word(reg)] = uniform_fact(Validity::Defined);
        }
        seed_word_launch(launch, true);
        ins = walk_at(std::move(code), 0);
        cfg::exec_census_program(cfg::build_guest_cfg(ins, {}), ins, dispatcher);
    }
    // The last instruction before s_endpgm.
    bool last_reads(int vgpr, const ReadfirstRoutes& routes = {}) {
        return facts.reads_defined(ins[ins.size() - 2], vgpr, routes);
    }
};

bool last_reads(Words code, int vgpr, int hard = -1) {
    Compile c;
    c.begin(std::move(code), hard);
    return c.last_reads(vgpr);
}

TEST(IrEmissionFacts, EveryWayAnInstructionReadsTheWordCounts) {
    EXPECT_TRUE(last_reads({v_add(8, v(1), 2)}, 1));
    EXPECT_FALSE(last_reads({v_add(8, v(1), 2)}, 1, 1));
    // The accumulator is no source operand, and a register it does not read has no answer.
    EXPECT_TRUE(last_reads({v_fmac(3, v(1), 2)}, 3));
    EXPECT_FALSE(last_reads({v_fmac(3, v(1), 2)}, 3, 3));
    EXPECT_FALSE(last_reads({v_add(8, v(1), 2)}, 4));
    // buffer_store_dword v1, v0, s[0:3], idxen: the data word is no input of a result.
    const Words store{0xE0702000u, 0x80000100u};
    EXPECT_TRUE(last_reads(store, 1));
    EXPECT_FALSE(last_reads(store, 1, 1));
    EXPECT_FALSE(last_reads(store, 0, 0));
}

TEST(IrEmissionFacts, ALaneWriteLeavesNoValueOfTheRegister) {
    const Words read{v_add(8, v(3), 2)};
    EXPECT_FALSE(last_reads(v_writelane(3) + read, 3));
    // On one arm, and around the back edge of a loop that reads it first.
    EXPECT_FALSE(last_reads(Words{v_cmpx(v(0), 1), sopp(kExecz, 2)} + v_writelane(3) + read, 3));
    Compile loop;
    loop.begin(read + v_writelane(3) + Words{0xBF068080u, sopp(kScc1, -5)});
    EXPECT_FALSE(loop.facts.reads_defined(loop.ins[0], 3, {}));
    // A complete write under the EXEC of the read gives it one again.
    EXPECT_TRUE(last_reads(v_writelane(3) + Words{v_mov(3, 128)} + read, 3));
    // For the guest every lane but the written one is untouched, and that one is known too.
    const auto guest =
        analyze(v_writelane(3) + read + Words{kEndpgm},
                {{vgpr_word(3), Validity::Defined}, {vgpr_word(2), Validity::Defined}});
    EXPECT_EQ(guest->at(1, vgpr_word(3)), Validity::Defined);
}

TEST(IrEmissionFacts, AReadfirstlaneResultIsNotTakenForTheFirstLanesValue) {
    const ReadfirstRoutes native{{}, [](uint32_t) { return true; }};
    const ReadfirstRoutes emitted_own_lane{{0}, native.first_lane};
    const Words code{v_readfirstlane(9, 1), v_mov(9, 9), v_add(8, v(9), 2)};
    Compile c;
    c.begin(code);
    EXPECT_FALSE(c.last_reads(9));
    EXPECT_TRUE(c.last_reads(9, native));
    EXPECT_FALSE(c.last_reads(9, emitted_own_lane));   // answered anew, not from the last solution
    EXPECT_TRUE(c.last_reads(2, emitted_own_lane));
    c.begin(code, 1);
    EXPECT_FALSE(c.last_reads(9, native));
}

TEST(IrEmissionFacts, APhaseThatFollowsAnOwnLaneReadIsNotAnswered) {
    WordLaunch launch;
    launch.words[vgpr_word(1)] = uniform_fact(Validity::Defined);
    launch.pc = 20;
    const auto ins = walk_at({v_add(8, v(1), 1)}, 20);
    for (const bool begins_program : {true, false}) {
        SCOPED_TRACE(begins_program);
        EmissionFacts facts;
        seed_word_launch(launch, begins_program);
        cfg::exec_census_program(cfg::build_guest_cfg(ins, {}), ins, false);
        EXPECT_TRUE(facts.reads_defined(ins[0], 1, {}));
        EXPECT_EQ(facts.reads_defined(ins[0], 1, {{3}, {}}), begins_program);
    }
}

TEST(IrEmissionFacts, NothingInADispatcherRegionIsAnswered) {
    Compile whole;
    whole.begin({v_add(8, v(1), 2)}, -1, true);
    EXPECT_FALSE(whole.last_reads(1));

    // A region inside a structured program, which nobody told the start state of.
    Compile inner;
    inner.begin({v_add(8, v(1), 2), v_add(9, v(1), 2), v_add(10, v(1), 2)});
    const std::vector<Rdna2Inst> region(inner.ins.begin() + 1, inner.ins.begin() + 2);
    cfg::exec_census_program(cfg::build_guest_cfg(region, {}), region, true);
    EXPECT_TRUE(inner.facts.reads_defined(inner.ins[0], 1, {}));
    EXPECT_FALSE(inner.facts.reads_defined(inner.ins[1], 1, {}));
    EXPECT_TRUE(inner.facts.reads_defined(inner.ins[2], 1, {}));
}

TEST(IrEmissionFacts, OnlyTheProgramItWasToldOfIsAnswered) {
    Compile c;
    c.begin({v_add(8, v(1), 2)});
    EXPECT_FALSE(c.facts.reads_defined(walk_at({v_add(9, v(1), 2)}, 0)[0], 1, {}));
    EXPECT_FALSE(c.facts.reads_defined(walk_at({v_add(8, v(1), 2)}, 40)[0], 1, {}));
    // The next program's launch forgets this one.
    WordLaunch other;
    other.pc = 40;
    seed_word_launch(other, true);
    EXPECT_FALSE(c.last_reads(1));
}

TEST(IrEmissionFacts, TheCensusKeepsTheReadsOfTheLastProgram) {
    WordFactCensus census;
    Compile c;
    c.begin({v_add(8, v(1), 2)});
    EXPECT_TRUE(hard_read_proven(c.ins[0], 1, {}));
    word_census_hard_read(0, 1);
    word_census_hard_read(0, 1);
    EXPECT_EQ(census.hard_reads().size(), 1u);
    {
        const cfg::ExecCensusSuspend linear_walk;
        EXPECT_FALSE(hard_read_proven(c.ins[0], 1, {}));
    }
    c.begin({v_add(8, v(1), 2)});
    EXPECT_TRUE(census.hard_reads().empty());
}

TEST(IrEmissionFacts, WithoutAScopeNothingIsProven) {
    EXPECT_FALSE(word_launch_wanted());
    EXPECT_FALSE(hard_read_proven(walk_at({v_add(8, v(1), 2)}, 0)[0], 1, {}));
}

}   // namespace
