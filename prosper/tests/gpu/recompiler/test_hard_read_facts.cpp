// The placeholder retry lets a VGPR read through where the validity analysis proves the guest's word
// (ir/analysis/emission_facts.hpp), and only where prosper holds a value for the register.
#include "fixtures/two_arm_reads.hpp"
#include "gpu/recompiler/ir/analysis/emission_facts.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_census.hpp"
#include "gpu/recompiler/ir/cfg_streams.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::gpu::ir::analysis;
namespace fixture = prosper::test::two_arm_reads;

namespace {

std::vector<uint32_t> compile(const fixture::Words& code, uint64_t address) {
    const auto resources = fixture::resources();
    return recompile_compute(code.data(), code.size(), &resources,
                             prosper::test::arbitrary_placeholder::config(),
                             {RecompileDiagnosticStage::Compute, address});
}

// Compiles v_add_nc_u32 v1, v2, v2 inside the retry, with v2 Defined for the analysis and marked
// hard, and says whether the read of v2 refuses it.
bool retry_refuses(bool prosper_holds_v2, Validity guest) {
    const auto ins = prosper::test::cfg_streams::walk({0x4A020502u, 0xBF810000u});
    bool refused = false;
    int attempts = 0;
    recompile_with_arbitrary_placeholders({}, [&]() -> std::vector<uint32_t> {
        SpirvCompute b;
        if (++attempts == 1) {   // only this makes the wrapper try again
            admit_arbitrary_placeholder_read(
                b, 0, ArbitraryPlaceholderRead::FreshMask,
                {{PlaceholderOrigin::Unloaded, {PlaceholderFile::Vector, 2}, 0}});
            return {};
        }
        WordLaunch launch;
        launch.words[vgpr_word(2)] = uniform_fact(guest);
        seed_word_launch(launch, true);
        ir::cfg::exec_census_program(ir::cfg::build_guest_cfg(ins, {}), ins, false);
        RegState rs;
        rs.exec = 1;
        if (prosper_holds_v2) rs.vreg[2] = 7;
        rs.vreg_source_marks[2].placeholder = rs.vreg_source_marks[2].hard = true;
        bool ok = true;
        refused = refuse_arbitrary_placeholder_operand(b, rs, ins[0], ins[0].src[0], &ok);
        EXPECT_EQ(refused, !ok);
        return {};
    });
    EXPECT_EQ(attempts, 2);
    return refused;
}

TEST(HardReadFacts, LanesAnotherArmLeftOutReadWhatWasWrittenBeforeIt) {
    WordFactCensus census;
    EXPECT_FALSE(compile(fixture::program(), 0x4808a00).empty())
        << last_terminal_reject_reason(0x4808a00);
    // v14 under saved & ~EXEC, and what the inner loop accumulated from it.
    const std::set<std::pair<uint32_t, WordId>> proven{
        {39, vgpr_word(14)}, {50, vgpr_word(22)}, {55, vgpr_word(22)}};
    EXPECT_EQ(census.hard_reads(), proven);
}

TEST(HardReadFacts, ANativeFirstLaneReadPassesItsSourcesProofOn) {
    WordFactCensus census;
    EXPECT_FALSE(compile(fixture::first_lane_added(), 0x4808c00).empty())
        << last_terminal_reject_reason(0x4808c00);
    EXPECT_TRUE(census.hard_reads().contains({41, vgpr_word(14)}));
}

TEST(HardReadFacts, ARegisterTheEmitterDroppedForALaneWriteStaysRefused) {
    for (const bool loop : {false, true}) {
        SCOPED_TRACE(loop ? "loop" : "arm");
        WordFactCensus census;
        EXPECT_TRUE(
            compile(loop ? fixture::lane_write_in_loop() : fixture::lane_write_in_arm(), 0x4808b00)
                .empty());
        for (const auto& [pc, word] : census.hard_reads()) EXPECT_NE(word, vgpr_word(14)) << pc;
    }
}

// The guest's v22 is known. Prosper's is until pc 43 adds a dword of VCC that the emitter dropped.
TEST(HardReadFacts, AVccDwordTheEmitterMayHaveDroppedProvesNothing) {
    WordFactCensus census;
    EXPECT_TRUE(compile(fixture::vcc_dword_carried(), 0x4808d00).empty());
    for (const auto& [pc, word] : census.hard_reads())
        EXPECT_TRUE(word != vgpr_word(22) || pc <= 43) << pc;
}

TEST(HardReadFacts, AProvenWordStillNeedsAValueToRead) {
    EXPECT_FALSE(retry_refuses(true, Validity::Defined));
    EXPECT_TRUE(retry_refuses(false, Validity::Defined));
}

TEST(HardReadFacts, AHeldValueStillNeedsAProof) {
    EXPECT_TRUE(retry_refuses(true, Validity::Arbitrary));
    EXPECT_TRUE(retry_refuses(true, Validity::Hard));
}

}   // namespace
