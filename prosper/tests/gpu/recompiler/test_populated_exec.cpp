// Which v_readfirstlane_b32 always find a lane on (rdna2_populated_exec.hpp).
#include "gpu/recompiler/rdna2_populated_exec.hpp"

#include "gpu/recompiler/ir/cfg_streams.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {

using Words = std::vector<uint32_t>;
constexpr uint32_t kReadfirst = 0x7e000501u;   // v_readfirstlane_b32 s0, v1

// Whether the last instruction before s_endpgm, a v_readfirstlane, has a lane on.
bool lane_on(Words code, bool at_entry = true) {
    code.push_back(kReadfirst);
    code.push_back(0xbf810000u);
    const auto ins = prosper::test::cfg_streams::walk(code);
    return prosper::gpu::readfirst_with_a_lane_on(ins, at_entry).contains(ins[ins.size() - 2].pc);
}

constexpr uint32_t kSaveexec = 0xbe84246au;   // s_and_saveexec_b64 s[4:5], vcc
constexpr uint32_t kRestore = 0xbefe0404u;   // s_mov_b64 exec, s[4:5]

TEST(PopulatedExec, TheStartAndABranchShowALane) {
    EXPECT_TRUE(lane_on({}));
    EXPECT_FALSE(lane_on({}, /*at_entry=*/false));
    EXPECT_FALSE(lane_on({kSaveexec}));
    EXPECT_TRUE(lane_on({kSaveexec, 0xbf880001u}));   // s_cbranch_execz past the read
    EXPECT_FALSE(lane_on({kSaveexec, 0xbf880000u})) << "both ways lead to the read";
    EXPECT_FALSE(lane_on({kSaveexec, 0xbf890001u})) << "s_cbranch_execnz past it: none is on";
}

TEST(PopulatedExec, ASavedMaskKeepsItsLane) {
    EXPECT_TRUE(lane_on({kSaveexec, kRestore}));
    EXPECT_FALSE(lane_on({kSaveexec, kRestore}, /*at_entry=*/false));
    EXPECT_TRUE(lane_on({kSaveexec, 0xbe880404u, 0xbefe0408u}));   // through s[8:9]
    EXPECT_FALSE(lane_on({kSaveexec, 0xbe850380u, kRestore})) << "s5 written over";
    EXPECT_FALSE(lane_on({kSaveexec, 0xbe840480u, kRestore})) << "s[4:5] = 0";
    EXPECT_FALSE(lane_on({kSaveexec, kSaveexec, kRestore})) << "saved again, maybe empty";
}

TEST(PopulatedExec, QuadsAndAUnionHaveTheLanesOfTheMask) {
    EXPECT_TRUE(lane_on({kSaveexec, 0xbefe0a04u}));   // s_wqm_b64 exec, s[4:5]
    EXPECT_TRUE(lane_on({kSaveexec, 0x88fe6a04u}));   // s_or_b64 exec, s[4:5], vcc
    EXPECT_FALSE(lane_on({kSaveexec, 0x88fe6a08u}));   // s_or_b64 exec, s[8:9], vcc
    EXPECT_FALSE(lane_on({kSaveexec, 0x87fe6a04u}));   // s_and_b64
}

TEST(PopulatedExec, EveryWayInHasToKeepIt) {
    // s_cbranch_scc1 around the write of s5
    EXPECT_FALSE(lane_on({kSaveexec, 0xbf850001u, 0xbe850380u, kRestore}));
    EXPECT_TRUE(lane_on({kSaveexec, 0xbf850001u, 0xbe880380u, kRestore}));
    // A loop that restores EXEC keeps it on; one whose end narrows it does not.
    EXPECT_TRUE(lane_on({kRestore, 0xbf800000u, 0xbf85fffeu}, true) == false)
        << "s[4:5] is nobody's mask";
    EXPECT_TRUE(lane_on({0xbe84047eu, kRestore, 0x87fe6a7eu, 0xbf85fffdu, kRestore}));
    EXPECT_FALSE(lane_on({0xbe84047eu, 0x7e000300u, 0x87fe6a7eu, 0xbf85fffdu}));
}

}   // namespace
