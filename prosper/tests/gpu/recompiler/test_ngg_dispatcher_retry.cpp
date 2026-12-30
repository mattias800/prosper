// A primitive shader that the structured emitter refuses goes to the dispatcher, as a compute program
// does, and there the launch words s0..s7 stay what they are. Onimusha: Way of the Sword's culling
// programs (0x221f87b300, 0x21a40da700) needed both.
#include "fixtures/ngg_lane_slots.hpp"
#include "gpu/recompiler/ngg_subgroup_shell.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

using namespace prosper::gpu;
namespace f = prosper::test::ngg_slots;

namespace {
// The number of a mask's lanes below this one, in one arm of a branch on VCC. No region of the
// structured emitter holds a count over the wave there.
std::vector<uint32_t> compacts_inside_a_branch() {
    auto code = f::begin();
    f::append(code, {0x9395ff03u, 0x00080008u});   // s_bfe_u32 s21, s3, 0x80008
    // The lanes that exist: s_sub_i32 vcc_lo, 64, s21; s_lshr_b64 exec, -1, vcc_lo; and all again.
    f::append(code, {0x81ea15c0u, 0x90fe6ac1u, f::kExecFull});
    f::append(code, {0xd4c40012u, 0x000200a8u});   // v_cmp_gt_u32_e64 s[18:19], 40, v0
    f::append(code, {0xbe941012u});   // s_bcnt1_i32_b64 s20, s[18:19]
    f::append(code, {0xbf071514u,
                     0x8596807eu});   // s_cmp_lg_u32 s20, s21; s_cselect_b64 s[22:23], exec, 0
    f::append(code,
              {0xbf088014u, 0x85ea807eu});   // s_cmp_gt_u32 s20, 0; s_cselect_b64 vcc, exec, 0
    f::append(code,
              {0x87ea166au});   // s_and_b64 vcc, vcc, s[22:23]: some lanes are culled, not all
    const size_t skip = f::branch(code, 0x06);   // s_cbranch_vccz
    f::append(code, {0xd7650009u, 0x00010012u});   // v_mbcnt_lo_u32_b32 v9, s18, 0
    f::append(code, {0xd7660009u, 0x00021213u});   // v_mbcnt_hi_u32_b32 v9, s19, v9
    const size_t join = f::branch(code, 0x02);   // s_branch
    f::target(code, skip, code.size());
    f::append(code, {0x7e120215u});   // v_mov_b32_e32 v9, s21
    f::target(code, join, code.size());
    f::append(code, {0x7e2a0509u});   // v_readfirstlane_b32 s21, v9: the primitive word
    f::finish(code);
    return code;
}

std::string refusal_of(const std::vector<uint32_t>& code, const ShaderResourceTable* table) {
    NggSubgroupShellConfig config;
    config.waves = 4;
    config.wave_lanes = 64;
    config.native_wave64 = true;
    config.rsrc2_gs_lds_size = 1;
    std::string refusal;
    const auto module =
        recompile_ngg_subgroup(code.data(), code.size(), table, config, nullptr,
                               {RecompileDiagnosticStage::Vertex, 0x221f0000u}, &refusal);
    EXPECT_EQ(module.empty(), !refusal.empty());
    return refusal;
}
}   // namespace

TEST(NggDispatcherRetry, ACountOverTheWaveInsideABranch) {
    EXPECT_EQ(refusal_of(compacts_inside_a_branch(), nullptr), "");
}

TEST(NggDispatcherRetry, ADescriptorLoadedOverTheLaunchWordsDoesNotTakeThemAway) {
    ShaderResourceTable table;
    ShaderResource buffer;
    buffer.cls = ResourceClass::ConstantBuffer;
    buffer.sgpr_base = 0;   // s[0:3], by the program's own load
    buffer.srt_offset = 0xFFFFFFFFu;
    buffer.binding = 3;
    table.resources.push_back(buffer);
    EXPECT_EQ(refusal_of(compacts_inside_a_branch(), &table), "");
}
