// test_ir_word_fact_census -- IR_CONTROL_FLOW_PLAN step 8b. The shadow census
// (word_fact_census.hpp) over every committed guest program and over table-backed lane programs:
// where the emitter asks about a register word, ir/analysis must not answer worse than the
// ScalarSourceMarks do except through the gaps its AGENTS.md lists, and must not answer better
// without a reason from ADR 0038's list. A census never changes the module.
#include "gpu/recompiler/ir/analysis/word_fact_census.hpp"

#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"
#include "gpu/recompiler/ir/cfg_fixtures.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/ir/word_facts_fixture.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <array>
#include <functional>
#include <string>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::gpu::ir::analysis;
using namespace prosper::test::word_facts;

namespace {

using Words = std::vector<uint32_t>;

struct Total {
    std::array<size_t, kWordCompares> counts{};
    size_t consulted = 0, unseeded = 0, misses = 0;
    std::vector<std::string> worse, unexplained;
};

std::string describe(const std::string& where, const WordCensusCase& c) {
    return where + " pc=" + std::to_string(c.pc) + " " + word_site_name(c.site) + " " +
           word_name(c.word) + ": " + validity_name(c.old_verdict) + " -> " +
           validity_name(c.new_verdict) + " (" + c.reason + ")";
}

// Recompiles with and without a census and adds what it saw.
void observe(Total& total, const std::string& where, const std::function<Words()>& recompile) {
    const Words plain = recompile();
    WordFactCensus census;
    EXPECT_EQ(recompile(), plain) << where << ": the census changed the module";
    total.consulted += census.programs_consulted();
    total.unseeded += census.unseeded();
    total.misses += census.misses();
    for (const WordCensusCase& c : census.cases()) {
        ++total.counts[static_cast<size_t>(c.compare)];
        if (c.compare == WordCompare::Contradicts || c.compare == WordCompare::Downgrade)
            total.worse.push_back(describe(where, c));
        if (c.compare == WordCompare::Unexplained) total.unexplained.push_back(describe(where, c));
    }
}

size_t count(const Total& total, WordCompare compare) {
    return total.counts[static_cast<size_t>(compare)];
}

TEST(IrWordFactCensus, CommittedPrograms) {
    Total total;
    for (const auto& path : prosper::test::cfg_fixtures::guest_program_fixtures(__FILE__)) {
        const Words words = prosper::test::cfg_fixtures::load_words(path);
        const std::string name = path.filename().string();
        observe(total, name + " vertex",
                [&] { return recompile_vertex(words.data(), words.size()); });
        observe(total, name + " fragment",
                [&] { return recompile_fragment(words.data(), words.size()); });
        observe(total, name + " compute", [&] {
            return recompile_compute(words.data(), words.size(), nullptr, ComputeShaderConfig{});
        });
    }
    for (const auto& line : total.worse) ADD_FAILURE() << line;
    for (const auto& line : total.unexplained) ADD_FAILURE() << line;
    EXPECT_GT(total.consulted, 0u);
    EXPECT_GT(count(total, WordCompare::Equal), 0u);
    EXPECT_EQ(total.unseeded, 0u);
    EXPECT_EQ(total.misses, 0u);
    RecordProperty("consulted", static_cast<int>(total.consulted));
    RecordProperty("equal", static_cast<int>(count(total, WordCompare::Equal)));
    RecordProperty("refines", static_cast<int>(count(total, WordCompare::Refines)));
}

Total observe_lanes(const Words& ops, uint32_t wave = 64) {
    Total total;
    const auto p = prosper::test::ir::lane_program(ops, 64, wave);
    observe(total, "lane program",
            [&] { return recompile_compute(p.code.data(), p.code.size(), &p.table, p.config); });
    return total;
}

// The lane harness loads v2 and v3 and stores v1.
TEST(IrWordFactCensus, BothModelsAgreeOnAPartition) {
    const Total total = observe_lanes({v_cmp(v(2), 3), s_and_saveexec(0, kVcc), v_mov(20, v(2)),
                                       s_andn2_64(kExec, 0, kExec), v_mov(20, v(3)),
                                       s_or_64(kExec, kExec, 0), v_cmp(v(20), 3), v_mov(1, v(20))});
    for (const auto& line : total.worse) ADD_FAILURE() << line;
    EXPECT_GT(count(total, WordCompare::Equal), 0u);
}

// A phase after a guest barrier starts from what the phase before it left: v20 was written in every
// lane, and v22 under a V_CMPX only.
TEST(IrWordFactCensus, APhaseStartsFromWhatTheOneBeforeItLeft) {
    const Total total =
        observe_lanes({v_mov(20, v(2)), s_mov64(0, kExec), v_cmpx(v(2), 3), v_mov(22, v(2)),
                       s_mov64(kExec, 0), 0xBF8A0000u, v_readfirstlane(8, 3),   // s_barrier
                       v_cmp(v(20), 3), v_cmp(v(22), 3), v_mov(1, v(20))});
    for (const auto& line : total.worse) ADD_FAILURE() << line;
    for (const auto& line : total.unexplained) ADD_FAILURE() << line;
    EXPECT_EQ(total.unseeded, 0u);
    EXPECT_EQ(total.misses, 0u);
    EXPECT_GT(count(total, WordCompare::Equal), 1u);
}

// A vertex program is seeded as compute and fragment programs are. The harness' buffer loads ask
// about their address words; that this stage then refuses the harness' store is beside the point.
TEST(IrWordFactCensus, AVertexProgramHasALaunchState) {
    const auto p = prosper::test::ir::lane_program({v_mov(20, v(2)), v_mov(1, v(20))}, 64, 64);
    Total total;
    observe(total, "vertex",
            [&] { return recompile_vertex(p.code.data(), p.code.size(), &p.table); });
    for (const auto& line : total.worse) ADD_FAILURE() << line;
    EXPECT_EQ(total.unseeded, 0u);
    EXPECT_GT(total.consulted, 0u);
}

// v20 is written under a V_CMPX and read once EXEC is whole again: neither model may call the
// compare's sources Defined. An analysis that ignored lanes would refine this without a reason.
TEST(IrWordFactCensus, NeitherModelAdmitsAWordWrittenInFewerLanes) {
    const Words ops = {s_mov64(0, kExec), v_cmpx(v(2), 3), v_mov(20, v(2)),
                       s_mov64(kExec, 0), v_cmp(v(20), 3), v_mov(1, v(3))};
    const auto p = prosper::test::ir::lane_program(ops, 64, 64);
    WordFactCensus census;
    (void)recompile_compute(p.code.data(), p.code.size(), &p.table, p.config);
    size_t seen = 0;
    for (const WordCensusCase& c : census.cases()) {
        if (c.site != WordSite::FreshMask || c.old_verdict == Validity::Defined) continue;
        ++seen;
        EXPECT_NE(c.new_verdict, Validity::Defined) << describe("compare", c);
    }
    EXPECT_GT(seen, 0u) << "the old model admitted it, or was never asked";
}

// The reasons of the refined cases. Nothing may differ any other way.
std::vector<std::string> refinements(const std::function<Words()>& recompile) {
    WordFactCensus census;
    (void)recompile();
    std::vector<std::string> reasons;
    for (const WordCensusCase& c : census.cases()) {
        if (c.compare == WordCompare::Equal) continue;
        EXPECT_EQ(c.compare, WordCompare::Refines) << describe("program", c);
        reasons.push_back(c.reason);
    }
    return reasons;
}

// The reason names only the opcodes somebody checked a program for.
TEST(IrWordFactCensus, AnAtomicResultIsNamedAsAMissingRule) {
    const std::string reason = "result the old model has no rule for";
    const auto program = [](uint32_t word0) {   // under the harness' V_CMPX
        return prosper::test::ir::lane_program(
            {word0, 20u << 24 | 3u << 8 | 2u, v_cmp(v(20), 3), v_mov(1, v(3))}, 64, 64);
    };
    const auto atomic = program(0xd8800000u);   // ds_add_rtn_u32 v20, v2, v3
    const auto reasons = refinements([&] {
        return recompile_compute(atomic.code.data(), atomic.code.size(), &atomic.table,
                                 atomic.config);
    });
    ASSERT_FALSE(reasons.empty());
    for (const auto& given : reasons) EXPECT_EQ(given, reason);
    // ds_wrxchg_rtn_b32 is as unruled, but nobody has checked a program that needs it.
    const auto p = program(0xd8b40000u);
    WordFactCensus census;
    (void)recompile_compute(p.code.data(), p.code.size(), &p.table, p.config);
    size_t unexplained = 0;
    for (const WordCensusCase& c : census.cases()) {
        EXPECT_NE(c.reason, reason);
        unexplained += c.compare == WordCompare::Unexplained;
    }
    EXPECT_GT(unexplained, 0u) << "the twin never reached the question";
}

// What the lanes of `v_cmp` know of v3, written at the start of a phase whose recompiler does not
// know its EXEC, and read once every lane is on. `first` is the phase before it, `gap` the words
// between the two.
Validity behind_phase(Words first, uint32_t gap) {
    constexpr uint32_t kAllOn = 0xC1;   // the inline constant -1
    WordFactCensus census;
    cfg::EmissionObserver& observer = census;
    std::array<WordFact, kWordIds> words;
    words.fill(uniform_fact(Validity::Hard));
    words[0] = words[1] = uniform_fact(Validity::Defined);   // the mask s_and_saveexec takes
    const auto phase = [&](Words code, uint32_t pc, bool launch) {
        code.push_back(prosper::test::cfg_streams::kEndpgm);
        auto ins = prosper::test::cfg_streams::walk(code);
        for (Rdna2Inst& in : ins) in.pc += pc;
        WordFactOptions options;
        options.entry_exec_full = launch;
        census.seed({words, options, pc}, launch);
        observer.program(cfg::build_guest_cfg(ins, cfg::SplitPolicy{}), ins, false);
        return ins.back().pc;
    };
    const uint32_t end = phase(std::move(first), 0, true), next = end + 1 + gap;
    phase({v_mov(3, 0x80), s_mov64(kExec, kAllOn), v_cmp(v(3), 3)}, next, false);
    census.consult(WordSite::FreshMask, next + 2, vgpr_word(3), Validity::Defined, false);
    return census.cases().at(0).new_verdict;
}

TEST(IrWordFactCensus, APhaseStartsWithTheExecTheLastOneLeft) {
    EXPECT_EQ(behind_phase({v_mov(1, 0x80)}, 0), Validity::Defined);
    EXPECT_EQ(behind_phase({s_and_saveexec(8, 0)}, 0), Validity::Hard);
    EXPECT_EQ(behind_phase({s_and_saveexec(8, 0), s_mov64(kExec, 0xC1)}, 0), Validity::Defined);
    // Code between the two that the census did not see may have changed EXEC.
    EXPECT_EQ(behind_phase({v_mov(1, 0x80)}, 3), Validity::Hard);
}

}   // namespace
