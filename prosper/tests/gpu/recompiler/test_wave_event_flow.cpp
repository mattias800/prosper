// A program with a v_readfirstlane may still load its constants through an ordinary pointer. Only an
// address that such a read can change needs the guest's own wave.
#include "gpu/recompiler/rdna2_wave_event_flow.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {
using prosper::gpu::WaveWidth;

constexpr uint32_t kFirstLane = 0x7e280500u;   // v_readfirstlane_b32 s20, v0
constexpr uint32_t kEnd = 0xbf810000u;

// v_readfirstlane; s_load_dwordx2 s[10:11], s[0:1]; `between`; s_load_dwordx4 s[12:15], s[10:11], 16.
// Returns whether the last load needs the guest's wave.
bool depends(const std::vector<uint32_t>& between, WaveWidth width = WaveWidth::Wave64) {
    std::vector<uint32_t> code{kFirstLane, 0xf4040280u, 0xfa000000u};
    code.insert(code.end(), between.begin(), between.end());
    const auto load = static_cast<uint32_t>(code.size());
    code.insert(code.end(), {0xf4080305u, 0xfa000010u, 0x7e00020cu, kEnd});
    std::vector<prosper::gpu::Rdna2Inst> decoded;
    prosper::gpu::rdna2_walk(code.data(), code.size(), decoded);
    const auto kept = prosper::gpu::rdna2_wave_dependent_loads(decoded, {load}, width);
    EXPECT_TRUE(kept.empty() || kept == std::vector<uint32_t>{load});
    return !kept.empty();
}

constexpr uint32_t kMovS10S20 = 0xbe8a0314u;   // s_mov_b32 s10, s20
// v_writelane_b32 v23, s10 | s20, 3; v_readlane_b32 s10, v23, 3
constexpr uint32_t kSave = 0xd7610017u, kSaveS10 = 0x0001060au, kSaveS20 = 0x00010614u;
constexpr uint32_t kReload = 0xd760000au, kReloadLane3 = 0x00010717u;
}   // namespace

TEST(WaveEventFlow, AnUnrelatedLaneReadLeavesAPointerAlone) {
    EXPECT_FALSE(depends({}));
    EXPECT_FALSE(depends({0x800a800au}));   // s_add_u32 s10, s10, 0
}

TEST(WaveEventFlow, AWordFromALaneReachesTheAddress) {
    EXPECT_TRUE(depends({kMovS10S20}));
    EXPECT_TRUE(depends({0x800a140au}));   // s_add_u32 s10, s10, s20
    EXPECT_TRUE(depends({0x800b140bu}));   // s_add_u32 s11, s11, s20
    EXPECT_FALSE(depends({0x80091409u}));   // s_add_u32 s9, s9, s20
}

TEST(WaveEventFlow, ALaneMaskIsAWordOfTheWave) {
    EXPECT_TRUE(depends({0x878a7e0au}));   // s_and_b64 s[10:11], s[10:11], exec
    EXPECT_TRUE(depends({0xbf068014u, 0x850a0b0au}));   // s_cmp_eq_u32 s20, 0; s_cselect_b32 s10
    EXPECT_FALSE(depends({0xbf068000u, 0x850a0b0au}));   // s_cmp_eq_u32 s0, 0; s_cselect_b32 s10
}

TEST(WaveEventFlow, ASpilledPointerComesBackAsItWas) {
    EXPECT_FALSE(depends({kSave, kSaveS10, kMovS10S20, kReload, kReloadLane3}));
    EXPECT_TRUE(depends({kSave, kSaveS20, kReload, kReloadLane3}));
    // A vector value replaces the lane that held the pointer.
    EXPECT_TRUE(
        depends({kSave, kSaveS10, 0x7e2e0300u, kReload, kReloadLane3}));   // v_mov_b32 v23, v0
}

TEST(WaveEventFlow, ASpilledPointerMayShareItsRegisterWithAMask) {
    // v_writelane_b32 v23, exec_lo, 12 and, much later, s_mov_b64 exec back from it: prosper then
    // keeps v23 as a vector value. Lane 3 of it is the pointer all the same.
    const std::vector<uint32_t> parked{kSave,       0x0001187eu, kSave,         kSaveS10,
                                       kReload,     kReloadLane3, 0xd760007eu, 0x00011917u,
                                       0x7e2c0317u};   // v_mov_b32 v22, v23
    EXPECT_FALSE(depends(parked));
    EXPECT_FALSE(depends(parked, WaveWidth::Wave32));
}

TEST(WaveEventFlow, AWave32MaskIsOneWord) {
    // v_cmp_gt_f32_e64 s9, v0, v1: with 64 lanes it writes s10 too.
    const std::vector<uint32_t> compare{0xd4040009u, 0x00020300u};
    EXPECT_FALSE(depends(compare, WaveWidth::Wave32));
    EXPECT_TRUE(depends(compare, WaveWidth::Wave64));
}

TEST(WaveEventFlow, EveryPathIsFollowed) {
    // s_cbranch_scc0 over the write: one of the two paths brings the lane's word.
    EXPECT_TRUE(depends({0xbf840001u, kMovS10S20}));
    // Over a write that both paths then replace.
    EXPECT_FALSE(depends({0xbf840001u, kMovS10S20, 0xbe8a0300u}));   // s_mov_b32 s10, s0
    EXPECT_TRUE(depends({0xbe80201eu}));   // s_setpc_b64 s[30:31]: where to is not known
    EXPECT_TRUE(depends({0xbf84ff00u}));   // a branch to before the program
    EXPECT_FALSE(depends({0xbf840100u}));   // behind the end: the exit of a discard
}

TEST(WaveEventFlow, UnnamedReadsOfTheWaveCount) {
    // s_or_saveexec_b64 s[2:3], -1; s_ff1_i32_b64 s10, s[2:3]
    EXPECT_TRUE(depends({0xbe8225c1u, 0xbe8a1402u}));
    EXPECT_TRUE(depends({0xbe8a03fbu}));   // s_mov_b32 s10, vccz
    EXPECT_TRUE(depends({0xbe8a03fcu}));   // s_mov_b32 s10, execz
    EXPECT_TRUE(depends({0xbe8a2e08u}));   // s_movrels_b32 s10, s8
    EXPECT_TRUE(depends({0xbe883009u}));   // s_movreld_b32 s8, s9 may write any word
    EXPECT_TRUE(depends({0xb90af801u}));   // s_getreg_b32 s10, hwreg(1)
    EXPECT_TRUE(depends({0xbb1e0000u}));   // s_call_b64 s[30:31]
    EXPECT_TRUE(depends({kReload, kReloadLane3}));   // a lane that nothing saved
}

TEST(WaveEventFlow, TheCountsOfAMergedWaveAreItsOwn) {
    constexpr uint32_t kAddS3 = 0x800a030au, kAddS4 = 0x800a040au;   // s_add_u32 s10, s10, s3 | s4
    constexpr uint32_t kExportPrimitive = 0xf8000941u;
    EXPECT_FALSE(depends({kAddS3}));
    EXPECT_TRUE(depends({kAddS3, kExportPrimitive, 0u}));
    EXPECT_FALSE(depends({kAddS4, kExportPrimitive, 0u}));
}
