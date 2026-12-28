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
    // The register also holds a vector value, so the lane is no spill slot.
    EXPECT_TRUE(depends({kSave, kSaveS10, 0x7e2e0300u, kReload, kReloadLane3}));   // v_mov_b32 v23, v0
}

TEST(WaveEventFlow, EveryPathIsFollowed) {
    // s_cbranch_scc0 over the write: one of the two paths brings the lane's word.
    EXPECT_TRUE(depends({0xbf840001u, kMovS10S20}));
    // Over a write that both paths then replace.
    EXPECT_FALSE(depends({0xbf840001u, kMovS10S20, 0xbe8a0300u}));   // s_mov_b32 s10, s0
    EXPECT_TRUE(depends({0xbe80201eu}));   // s_setpc_b64 s[30:31]: where to is not known
    EXPECT_TRUE(depends({0xbf840100u}));   // a branch out of the listing
}
