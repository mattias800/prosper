// test_ir_emission_facts -- IR_CONTROL_FLOW_PLAN step 10: what EmissionFacts answers for a VGPR read,
// and everything it must not answer.
#include "gpu/recompiler/ir/analysis/emission_facts.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_census.hpp"
#include "gpu/recompiler/ir/word_facts_fixture.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <unordered_set>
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
    bool last_reads(int vgpr, const EmittedRoutes& routes = {}) {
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

// A loop keeps the lanes of one round in two lanes of a VGPR and takes them back at its end, so EXEC
// only narrows and a word written before the loop is still known behind it.
TEST(IrEmissionFacts, AMaskSpilledByHalvesComesBackAsThatMask) {
    // v_cmpx_gt_u32 9, v0; v_mov v5, 3; loop: v_cmpx_gt_u32 3, v1; s_cbranch_execz out;
    // v_writelane v20, exec_lo, 3; v_writelane v20, exec_hi, 4; v_cmpx_gt_u32 2, v2; v_add v1, 1, v5;
    // v_readlane s0, v20, 3; v_readlane s1, v20, 4; s_mov_b64 exec, s[0:1]; s_branch loop; out: ...
    const Words halves{
        0x7da80089u, 0x7e0a0283u, 0x7da80283u, 0xbf88000cu, 0xd7610014u, 0x0001067eu,
        0xd7610014u, 0x0001087fu, 0x7da80482u, 0x4a020a81u, 0xd7600000u, 0x00010714u,
        0xd7600001u, 0x00010914u, 0xbefe0400u, 0xbf82fff2u, 0x4a120a82u,
    };
    // Asked inside the loop: it is left with no lane on, where every read is known.
    const auto loop_reads = [](const Words& code) {
        Compile c;
        c.begin(code, 5);
        for (const Rdna2Inst& in : c.ins)
            if (in.pc == 9) return c.facts.reads_defined(in, 5, {});
        return false;
    };
    EXPECT_TRUE(loop_reads(halves));
    auto swapped = halves;   // s1 comes from lane 3, too: no mask
    swapped[13] = halves[11];
    EXPECT_FALSE(loop_reads(swapped));
}

TEST(IrEmissionFacts, AReadfirstlaneResultIsNotTakenForTheFirstLanesValue) {
    const EmittedRoutes native{{}, [](uint32_t) { return true; }};
    const EmittedRoutes emitted_own_lane{{0}, native.first_lane};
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

// Under an EXEC that may be empty the first lane's value is known only while a lane is on, unless the
// emitter's own form of the read always leaves a number.
TEST(IrEmissionFacts, AReadfirstlaneThatNeverFindsExecEmptyIsKnownEverywhere) {
    const Words code{v_cmpx(v(0), 2), v_mov(1, 128),    v_readfirstlane(9, 1),
                     0xBEFE04C1u,   // s_mov_b64 exec, -1
                     v_mov(9, 9),     v_add(8, v(9), 2)};
    const std::unordered_set<uint32_t> at_the_read{2}, elsewhere{1};
    EmittedRoutes routes{{}, [](uint32_t) { return true; }};
    Compile c;
    c.begin(code, 1);
    EXPECT_FALSE(c.last_reads(9, routes));
    routes.never_empty = &elsewhere;
    EXPECT_FALSE(c.last_reads(9, routes));
    routes.never_empty = &at_the_read;
    EXPECT_TRUE(c.last_reads(9, routes));
    c.begin({code[0], v_mov(7, 128), code[2], code[3], code[4], code[5]}, 1);
    EXPECT_FALSE(c.last_reads(9, routes)) << "v1 is not known under that EXEC";
}

TEST(IrEmissionFacts, EachReadIsToldInExecAndInEveryLane) {
    using Held = EmissionFacts::Held;
    const auto held = [](Words code, int hard) {
        Compile c;
        c.begin(std::move(code), hard);
        std::map<int, Held> out;
        c.facts.read_vgprs(
            c.ins[c.ins.size() - 2], {}, [](int vgpr) { return vgpr != 2; },
            [&](int vgpr, Held value) { out[vgpr] = value; });
        return out;
    };
    // v3 written under the EXEC of the read, over a word nobody knows.
    auto words = held({v_cmpx(v(0), 1), v_mov(3, 128), v_add(8, v(3), 2)}, 3);
    ASSERT_EQ(words.size(), 1u) << "v2 was not wanted, v8 is not read";
    EXPECT_EQ(words[3].in_exec, Validity::Defined);
    EXPECT_EQ(words[3].every_lane, Validity::Hard);
    EXPECT_EQ(held({v_add(8, v(3), 2)}, -1)[3].every_lane, Validity::Defined);
    // What an export or a store sends is read too: exp mrt0 v3, v4 (compressed: two registers).
    words = held({0xF800040Fu, 0x00000403u}, 4);
    ASSERT_EQ(words.size(), 2u);
    EXPECT_EQ(words[3].in_exec, Validity::Defined);
    EXPECT_EQ(words[4].in_exec, Validity::Hard);
    words = held({0xE0702000u, 0x80000100u}, 1);   // buffer_store_dword v1, v0
    EXPECT_EQ(words[1].in_exec, Validity::Hard);
    EXPECT_EQ(words[0].in_exec, Validity::Defined);
}

// s_and_b32 vcc_lo, s0, s1 is a number, unless the emitter kept it as one bit per lane. An answer
// that took the number says so, for the emitter that then finds it cannot give one.
TEST(IrEmissionFacts, ALogicalOpOnHalfOfVccIsANumberUntilEmittedAsLanes) {
    const Words code{0x876A0100u, v_mov(9, 106), v_add(8, v(9), 2)};
    Compile c;
    c.begin(code);
    EXPECT_FALSE(c.facts.counts_on_dword(c.ins[0])) << "nobody asked yet";
    EXPECT_TRUE(c.last_reads(9));
    EXPECT_TRUE(c.facts.counts_on_dword(c.ins[0]));
    EmittedRoutes lanes;
    lanes.bool_vcc_halves = {0};
    EXPECT_FALSE(c.last_reads(9, lanes));
    // Sources that are no numbers give none.
    c.begin({0xBE80047Eu, 0x876A0100u, v_mov(9, 106), v_add(8, v(9), 2)});   // s[0:1] = EXEC
    c.last_reads(9);
    EXPECT_FALSE(c.facts.counts_on_dword(walk_at({v_mov(9, 9)}, 1)[0]));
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
