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
#include <algorithm>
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

// v14 under saved & ~EXEC, and what the inner loop accumulated from it.
TEST(HardReadFacts, LanesAnotherArmLeftOutReadWhatWasWrittenBeforeIt) {
    WordFactCensus census;
    auto code = fixture::behind_unloaded_compare(fixture::first_lane_added());
    // ds_add_rtn_u32 v14, v0, v14 for the buffer atomic: what it returns the placeholder trace does
    // not know, so the analysis is asked.
    code[6] = 0xd8800000u;
    code[7] = 0x0e000e00u;
    EXPECT_FALSE(compile(code, 0x4808c00).empty()) << last_terminal_reject_reason(0x4808c00);
    const std::set<std::pair<uint32_t, WordId>> proven{
        {10, vgpr_word(14)}, {44, vgpr_word(14)}, {55, vgpr_word(22)}, {60, vgpr_word(22)}};
    // Among the other words the marks doubt on the way (rdna2_proved_words.hpp).
    EXPECT_TRUE(std::ranges::includes(census.hard_reads(), proven))
        << testing::PrintToString(census.hard_reads());
}

TEST(HardReadFacts, AProvenWordStillNeedsAValueToRead) {
    EXPECT_FALSE(retry_refuses(true, Validity::Defined));
    EXPECT_TRUE(retry_refuses(false, Validity::Defined));
}

TEST(HardReadFacts, AHeldValueStillNeedsAProof) {
    // At worst what an unloaded register holds: the guest reads that too.
    EXPECT_FALSE(retry_refuses(true, Validity::Arbitrary));
    EXPECT_TRUE(retry_refuses(false, Validity::Arbitrary)) << "no value is held";
    EXPECT_TRUE(retry_refuses(true, Validity::Hard));
}

}   // namespace
