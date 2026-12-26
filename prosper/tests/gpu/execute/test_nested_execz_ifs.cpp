// A Wave64 pixel program whose S_CBRANCH_EXECZ guard blocks that hold further ifs (Sonic Frontiers
// 0x40059fb600: an if/else, each arm with an if of its own, and a saved mask copied behind them).
// The colours are counted, not placed: a 64x64 fullscreen draw is 64 full waves.
#include "fixtures/render_runner.h"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_nested_execz_ifs.hpp"
#include "gpu/recompiler/rdna2_recompile_shared.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <iterator>
#include <map>
#include <span>
#include <unordered_set>
#include <vector>

using namespace prosper::gpu;

namespace {
// v5 = lane, v6 = lane & 3, v1 = 0; twice:
//   s[2:3] = EXEC
//   if (v6 > 1) { vcc_lo = 0.25; v1 += vcc_lo; vcc = EXEC; if (v6 == 3) v1 += 0.25; EXEC = vcc }
//   EXEC = s[2:3] & ~EXEC; if (EXEC) v1 += 0.125; EXEC = s[2:3]
// colour = (0, v1, 0, 1)
constexpr uint32_t kIfElse[] = {
    0xd7650005u, 0x000100c1u, 0xd7660005u, 0x00020ac1u, 0x360c0a83u, 0x7e020280u, 0xbe940380u,
    0xbe82047eu, 0x7da20c81u, 0xbf880009u, 0xbeea03ffu, 0x3e800000u, 0x0602026au, 0xbeea047eu,
    0x7da40c83u, 0xbf880002u, 0x060202ffu, 0x3e800000u, 0xbefe046au, 0x8afe7e02u, 0xbf880002u,
    0x060202ffu, 0x3e000000u, 0xbefe0402u, 0x81148114u, 0xbf0a8214u, 0xbf85ffecu, 0x7e000280u,
    0x7e040280u, 0x7e0602f2u, 0xf800180fu, 0x03020100u, 0xbf810000u};
constexpr uint32_t kCondition = 8;   // v_cmpx_lt_u32 1, v6
constexpr uint32_t kNoLane = 0x7da20ac0u;   // v_cmpx_lt_u32 64, v5
constexpr uint32_t kOuterIf = 9, kAdd = 12, kSave = 13, kInnerIf = 15, kInner = 16, kElse = 20;
constexpr uint32_t kColour = 27;   // v_mov_b32 v0, 0

// s_mov_b64 s[2:3], exec | v1 = 0 | vcc_lo = -1 | vcc_hi = 0 | s_mov_b64 exec, vcc | v1 = 1.0 |
// s_mov_b64 exec, s[2:3] | colour = (0, v1, 0, 1)
constexpr uint32_t kExecFromScalarVcc[] = {
    0xbe82047eu, 0x7e020280u, 0xbeea03c1u, 0xbeeb0380u, 0xbefe046au, 0x7e0202f2u, 0xbefe0402u,
    0x7e000280u, 0x7e040280u, 0x7e0602f2u, 0xf800180fu, 0x03020100u, 0xbf810000u,
};

constexpr uint32_t kFullscreenVs[] = {
    0x7e140d00u, 0x36020081u, 0x2c040081u, 0x7e020d01u, 0x7e040d02u, 0x100202f6u,
    0x100404f6u, 0x060202f3u, 0x060404f3u, 0x7e060280u, 0x7e0802f2u, 0xf80008cfu,
    0x04030201u, 0xf800020fu, 0x0403030au, 0xbf810000u,
};

bool native_fragment_wave64() {
    const auto& ctx = prosper::test::render_vk_ctx();
    return ctx.subgroup_size_control && (ctx.subgroup_stages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
           (ctx.subgroup_operations & VK_SUBGROUP_FEATURE_BALLOT_BIT) &&
           ctx.min_subgroup_size <= 64 && ctx.max_subgroup_size >= 64 &&
           (ctx.required_subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT);
}

// Pixels by their green byte.
std::map<uint32_t, uint32_t> greens(const std::vector<uint32_t>& fs) {
    prosper::test::BackendDraw d;
    d.vs = recompile_vertex(kFullscreenVs, std::size(kFullscreenVs));
    d.fs = fs;
    d.vcount = 3;
    for (uint32_t set = 0; set < 2; ++set)
        for (uint32_t binding : {2u, 3u}) {
            prosper::test::FrameResource buffer;
            buffer.binding = binding;
            buffer.set = set;
            d.R.push_back(buffer);
        }
    const auto pixels = prosper::test::render_draws_rgba({d}, 64, 64);
    std::map<uint32_t, uint32_t> result;
    for (size_t i = 0; i + 3 < pixels.size(); i += 4) ++result[pixels[i + 1]];
    return result;
}

std::unordered_set<uint32_t> nested(std::span<const uint32_t> code) {
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code.data(), code.size(), ins);
    return nested_execz_ifs(ins, {});
}

// kIfElse with the word at `at` replaced.
std::vector<uint32_t> with(uint32_t at, uint32_t word) {
    std::vector<uint32_t> code(std::begin(kIfElse), std::end(kIfElse));
    code[at] = word;
    if (at == kInner) code[at + 1] = 0xbf800000u;   // was the literal: s_nop
    return code;
}
// kIfElse with s[4:5] for the VCC that holds the saved EXEC, `words` for the instructions in front of
// it, and a v1 that takes its last value from VCC.
std::vector<uint32_t> with_long_effect(const std::array<uint32_t, 2>& words) {
    std::vector<uint32_t> code(std::begin(kIfElse), std::end(kIfElse));
    code[10] = words[0];
    code[11] = words[1];
    code[kAdd] = 0xbf800000u;
    code[kSave] = 0xbe84047eu;   // s_mov_b64 s[4:5], exec
    code[kSave + 5] = 0xbefe0404u;   // s_mov_b64 exec, s[4:5]
    code[kColour] = 0x02020280u;   // v_cndmask_b32 v1, 0, v1, vcc
    return code;
}
}   // namespace

TEST(NestedExeczIfs, EveryArmReachesItsLanes) {
    const auto fs = recompile_fragment(kIfElse, std::size(kIfElse));
    ASSERT_FALSE(fs.empty());
    if (!native_fragment_wave64()) GTEST_SKIP() << "the device cannot require 64 fragment lanes";
    const std::map<uint32_t, uint32_t> expected{{64, 2048}, {128, 1024}, {255, 1024}};
    EXPECT_EQ(greens(fs), expected);
}

// The branch is taken by the whole wave: the block runs with no lane and must leave no trace.
TEST(NestedExeczIfs, ABlockNoLaneEntersLeavesNothing) {
    const auto code = with(kCondition, kNoLane);
    const auto fs = recompile_fragment(code.data(), code.size());
    ASSERT_FALSE(fs.empty());
    if (!native_fragment_wave64()) GTEST_SKIP() << "the device cannot require 64 fragment lanes";
    const std::map<uint32_t, uint32_t> expected{{64, 4096}};
    EXPECT_EQ(greens(fs), expected);
}

TEST(NestedExeczIfs, TheOuterIfCountsOnlyWithItsInnerOne) {
    EXPECT_EQ(nested(kIfElse), (std::unordered_set<uint32_t>{kOuterIf, kInnerIf, kElse}));
    // An inner if that does something no lane asked for: s_mov_b32 s2, 0.5 changes the saved EXEC.
    EXPECT_EQ(nested(with(kInner, 0xbe8203f0u)), (std::unordered_set<uint32_t>{kElse}));
}

TEST(NestedExeczIfs, ABlockWithAnEffectOfItsOwnKeepsItsBranch) {
    const std::map<const char*, uint32_t> effects{
        {"s_mov_b32 s2, 0.5: read behind the block", 0xbe8203f0u},
        {"s_mov_b64 exec, -1: runs lanes that left", 0xbefe04c1u},
        {"s_mov_b64 exec, s[2:3]: likewise", 0xbefe0402u},
        {"s_or_b64 exec, exec, s[2:3]: likewise", 0x88fe027eu},
        {"v_readfirstlane_b32 s2, v1: takes lane 0", 0x7e040501u},
    };
    for (const auto& [what, word] : effects)
        EXPECT_FALSE(nested(with(kAdd, word)).contains(kOuterIf)) << what;
    // Two words each, in place of the literal s_mov_b32 in front of kAdd; the saved EXEC moves to
    // s[4:5], so that VCC is not needed in the block.
    const std::map<const char*, std::array<uint32_t, 2>> long_effects{
        {"v_cmp_lt_u32_e64 vcc, v1, v6: a mask of no lane", {0xd4c1006au, 0x00020d01u}},
        {"v_cmp_lt_u32_e64 s[2:3], v1, v6: likewise", {0xd4c10002u, 0x00020d01u}},
        {"v_writelane_b32 v1, 0, 0: ignores EXEC", {0xd7610001u, 0x00010080u}},
    };
    for (const auto& [what, words] : long_effects)
        EXPECT_FALSE(nested(with_long_effect(words)).contains(kOuterIf)) << what;
    EXPECT_TRUE(nested(with_long_effect({0xbf800000u, 0xbf800000u})).contains(kOuterIf));
    // s_mov_b32 s9, 0.5: nobody reads s9.
    EXPECT_TRUE(nested(with(kAdd, 0xbe8903f0u)).contains(kOuterIf));
    // The saved EXEC must be the empty one: s_mov_b64 vcc, s[2:3] brings lanes back at pc 18.
    EXPECT_FALSE(nested(with(kSave, 0xbeea0402u)).contains(kOuterIf));
}

// v_cmpx_lt_u32 64, v5 | s_cbranch_execz +2 | v_writelane_b32 v4, 0, 0 | v_readlane_b32 s9, v4, 0
TEST(NestedExeczIfs, ALaneWrittenPastExecKeepsAPlainBranchToo) {
    constexpr uint32_t code[] = {kNoLane,     0xbf880002u, 0xd7610004u, 0x00010080u,
                                 0xd7600009u, 0x00010104u, 0xbf810000u};
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code, std::size(code), ins);
    EXPECT_TRUE(safe_execz_branches(ins).empty());
}

TEST(NestedExeczIfs, ExecTakesAPairWrittenAsTwoWords) {
    const auto fs = recompile_fragment(kExecFromScalarVcc, std::size(kExecFromScalarVcc));
    ASSERT_FALSE(fs.empty());
    if (!native_fragment_wave64()) GTEST_SKIP() << "the device cannot require 64 fragment lanes";
    const std::map<uint32_t, uint32_t> expected{{0, 2048}, {255, 2048}};
    EXPECT_EQ(greens(fs), expected);
}
