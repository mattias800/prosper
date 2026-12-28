// A vertex export needs every vertex: which exports are known to run under the launch mask
// (rdna2_launch_exec.hpp).
#include "gpu/recompiler/rdna2_launch_exec.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using namespace prosper::gpu;

namespace {
constexpr uint32_t kCmpx = 0x7da80a84u;   // v_cmpx_gt_u32 4, v5
constexpr uint32_t kSave = 0xbe90047eu, kRestore = 0xbefe0410u;   // s[16:17]
constexpr uint32_t kPack = 0x90fe6ac1u;   // s_lshr_b64 exec, -1, vcc_lo

bool every_vertex(std::vector<uint32_t> code, uint32_t wave_size = 64) {
    code.insert(code.end(),
                {0xf80008cfu, 0x01010201u, 0xbf810000u});   // exp pos0 v1, v2, v1, v1 done
    std::vector<Rdna2Inst> ins;
    EXPECT_EQ(rdna2_walk(code.data(), code.size(), ins), code.size());
    return exports_under_launch_exec(ins, wave_size).size() == 1;
}
}   // namespace

TEST(VertexExportLanes, TheLaunchMaskIsFollowedThroughItsCopies) {
    EXPECT_TRUE(every_vertex({}));
    EXPECT_FALSE(every_vertex({kCmpx}));
    EXPECT_TRUE(every_vertex({kSave, kCmpx, kRestore}));
    EXPECT_FALSE(every_vertex({kCmpx, kSave, kCmpx, kRestore}));
    // s_mov_b64 vcc, s[16:17]; s_mov_b64 exec, vcc
    EXPECT_TRUE(every_vertex({kSave, kCmpx, 0xbeea0410u, 0xbefe046au}));
}

// Outer Wilds saves EXEC in two lanes of a VGPR.
TEST(VertexExportLanes, TheLaunchMaskIsFollowedThroughTheLanesOfARegister) {
    // v_writelane_b32 v16, exec_lo, 0 and v16, exec_hi, 1; v_readlane_b32 s16, v16, 0 and
    // s17, v16, lane
    const auto spilled = [](uint32_t lane, uint32_t wave_size) {
        return every_vertex({0xd7610010u, 0x0001007eu, 0xd7610010u, 0x0001027fu, kCmpx, 0xd7600010u,
                             0x00010110u, 0xd7600011u, 0x00010110u | lane << 9, kRestore},
                            wave_size);
    };
    EXPECT_TRUE(spilled(1, 64));
    EXPECT_FALSE(spilled(0, 64)) << "the low half twice";
    EXPECT_FALSE(spilled(1, 32)) << "a Wave32 mask is one dword";
}

TEST(VertexExportLanes, AnNggProgramPacksItsOwn) {
    EXPECT_TRUE(every_vertex({kPack}));
    EXPECT_TRUE(every_vertex({kPack, kSave, kCmpx, kRestore}));
    // Packing changes nothing here, so it does not undo a compare (route_lshr_b64_exec_pack).
    EXPECT_FALSE(every_vertex({kCmpx, kPack}));
}

TEST(VertexExportLanes, EveryWayToTheExportCounts) {
    // The restore is on one side of a branch only.
    EXPECT_FALSE(every_vertex({kSave, kCmpx, 0xbf850001u, kRestore}));
    // A loop that narrows, then the restore behind it.
    EXPECT_TRUE(every_vertex({kPack, kSave, kCmpx, 0xbf89fffeu, kRestore}));
}
