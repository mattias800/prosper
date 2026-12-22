// #5558: a native fragment wave on the CFG dispatcher lost every vector word completed under the
// current EXEC at the next case entry, because the ActiveVectorWords MUST set was tracked for
// compute only. Evergate's gameplay program (ps 0x40165a5000) interpolates a coordinate, samples a
// texture, narrows EXEC on the sample and compares a second sampled word in the next block; that
// compare was refused as `fabricated-fresh-mask-source` although each reading lane was written.
// Three facts were missing: the fragment stage itself, a published V_INTERP result, and the launch
// SGPRs holding a direct S#. Every refused twin below makes one of them false.
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/recompiler/rdna2_active_vector_words.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

// Encodings from llvm-mc -mcpu=gfx1013 -mattr=+wavefrontsize64.
constexpr uint32_t kNop = 0xbf800000u;
constexpr uint32_t kP1X = 0xc8100000u;   // v_interp_p1_f32 v4, v0, attr0.x
constexpr uint32_t kP2X = 0xc8110001u;   // v_interp_p2_f32 v4, v1, attr0.x
constexpr uint32_t kP1Y = 0xc8140100u;
constexpr uint32_t kP2Y = 0xc8150101u;
constexpr uint32_t kSaveExec = 0xbea8246au;   // s_and_saveexec_b64 s[40:41], vcc
constexpr uint32_t kFullExec = 0xbefe04c1u;   // s_mov_b64 exec, -1
constexpr uint32_t kRestore = 0xbefe0428u;   // s_mov_b64 exec, s[40:41]
constexpr uint32_t kMissingCoordinate = 0x7e0a023cu;   // v_mov_b32 v5, s60 (never written)
constexpr uint32_t kMissingSamplerWord = 0xbe91033cu;   // s_mov_b32 s17, s60
constexpr uint32_t kGenuineScc = 0xbf068080u;   // s_cmp_eq_u32 0, 0: no arm is pruned
// s_wqm_b64 exec, exec. Without it EXEC is still the full launch mask, every write below completes
// the whole register, and none of these programs would need the fact under test.
constexpr uint32_t kWqm = 0xbefe0a7eu;
constexpr uint32_t kOpSwitch = 251;

Words cat(std::initializer_list<Words> pieces) {
    Words code;
    for (const auto& piece : pieces) code.insert(code.end(), piece.begin(), piece.end());
    return code;
}

// Defines its own operands, then an irreducible loop only the dispatcher can express.
Words tail() {
    return {0x7e100280u, 0x7e120280u,   // v8 = 0, v9 = 0
            0x7e140280u, 0x7c021308u, 0xbf860001u, 0x7e140281u, 0x7d841108u,
            0xbf870001u, 0xbf82fffdu, 0xf800180fu, 0x02020202u, 0xbf810000u};
}

// Interpolate v[4:5]; `before` the sample; v[0:3] = sample(s[8:15], s[16:19]); narrow EXEC on v0;
// `after` the narrowing; a new case compares v1.
Words sampled(Words before = {kNop}, uint32_t after = kNop) {
    return cat({{kWqm, kP1X, kP2X, kP1Y, kP2Y},
                std::move(before),
                {0xf0800f08u, 0x00820004u,   // image_sample v[0:3], v[4:5], s[8:15], s[16:19]
                 0x7c020080u,   // v_cmp_lt_f32 vcc, 0, v0
                 kSaveExec, after,
                 0xbf880002u,   // s_cbranch_execz +2
                 0x7c080280u,   // v_cmp_gt_f32 vcc, 0, v1
                 0x02040280u,   // v_cndmask_b32 v2, 0, v1, vcc
                 kRestore},
                tail()});
}

// The same reader over an interpolated word, with no image: v4 is compared in the next case. v4
// first takes a possibly missing word; a VGPR hardware never loads would be admitted as arbitrary.
Words interpolated(uint32_t second) {
    return cat({{0x7e040280u, 0x7e0c0280u,   // v2 = 0, v6 = 0
                 0x7e08023cu,   // v4 = s60 (never written)
                 kWqm, kP1X, second,
                 0x7d840d06u,   // v_cmp_eq_u32 vcc, v6, v6
                 kSaveExec, 0xbf880002u,
                 0x7c080880u,   // v_cmp_gt_f32 vcc, 0, v4
                 0x02040880u,   // v_cndmask_b32 v2, 0, v4, vcc
                 kRestore},
                tail()});
}

struct Result {
    Words module;
    std::string reason;
};

// `user_sgprs` < 0 leaves SPI_SHADER_PGM_RSRC2_PS unavailable.
Result compile(const Words& code, int user_sgprs = 32) {
    namespace P = prosper::agc::Pm4;
    static uint64_t address = 0x5558000000ull;
    address += 0x100;
    ShaderResource texture;
    texture.cls = ResourceClass::Texture;
    texture.binding = 4;
    texture.img_dim = 1;
    texture.width = texture.height = texture.declared_mip_levels = 1;
    texture.format = DataFormat::Float32;
    texture.num_components = 4;
    texture.sgpr_base = 8;
    texture.sampler_sgpr_base = 16;
    ShaderResourceTable table;
    table.resources.push_back(texture);
    PixelSystemInputMapping inputs;
    inputs.ena = inputs.addr = 2u;   // PERSP_CENTER in v[0:1]
    if (user_sgprs >= 0) {
        const auto count = static_cast<uint32_t>(user_sgprs);
        inputs.parameter_launch = {
            true, ((count & 31u) << P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_SHIFT) |
                      ((count >> 5u) << P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MSB_SHIFT)};
    }
    auto module = recompile_fragment(code.data(), code.size(), &table, &inputs, UINT32_MAX, nullptr,
                                     false, {RecompileDiagnosticStage::Fragment, address});
    return {std::move(module), last_terminal_reject_reason(address)};
}

bool uses_dispatcher(const Words& module) {
    for (std::size_t at = 5; at < module.size();) {
        const uint32_t words = module[at] >> 16u;
        if (!words) return false;
        if ((module[at] & 0xffffu) == kOpSwitch) return true;
        at += words;
    }
    return false;
}

void accepted(const Words& code) {
    const auto result = compile(code);
    ASSERT_FALSE(result.module.empty()) << result.reason;
    EXPECT_TRUE(uses_dispatcher(result.module)) << "the reload this test is about never happened";
}

void refused_at(const Result& result, uint32_t pc) {
    EXPECT_TRUE(result.module.empty());
    EXPECT_NE(result.reason.find("reason=fabricated-fresh-mask-source"), std::string::npos)
        << result.reason;
    EXPECT_NE(result.reason.find(" pc=" + std::to_string(pc) + " "), std::string::npos)
        << "refused at another reader: " << result.reason;
}

Rdna2Inst decode(uint32_t word) {
    std::vector<Rdna2Inst> instructions;
    EXPECT_EQ(rdna2_walk(&word, 1, instructions), 1u);
    return instructions.empty() ? Rdna2Inst{} : instructions.front();
}
}   // namespace

TEST(FragmentDispatcherActiveWords, ASampledWordIsGenuineInTheNextCase) {
    accepted(sampled());
}

TEST(FragmentDispatcherActiveWords, AnInterpolatedWordIsGenuineInTheNextCase) {
    accepted(interpolated(kP2X));
}

TEST(FragmentDispatcherActiveWords, P1AlonePublishesNothing) {
    refused_at(compile(interpolated(kNop)), 9);
}

TEST(FragmentDispatcherActiveWords, AMissingCoordinateStillRefuses) {
    refused_at(compile(sampled({kMissingCoordinate})), 8);
}

TEST(FragmentDispatcherActiveWords, WideningExecAfterTheSampleStillRefuses) {
    refused_at(compile(sampled({kNop}, kFullExec)), 12);
}

TEST(FragmentDispatcherActiveWords, AnOverwrittenSamplerWordIsNoLongerLaunchData) {
    refused_at(compile(sampled({kMissingSamplerWord})), 12);
}

TEST(FragmentDispatcherActiveWords, ASamplerOverwrittenOnOnePathIsNotLaunchDataAfterTheJoin) {
    refused_at(compile(sampled({kGenuineScc, 0xbf850001u, kMissingSamplerWord})), 14);
}

TEST(FragmentDispatcherActiveWords, SamplerWordsPastTheUserDataAreNotLaunchData) {
    // s[0:15] are user data and s16 the first system word, so s[17:19] were never loaded.
    refused_at(compile(sampled(), 16), 12);
    refused_at(compile(sampled(), -1), 12);
}

// A program specialized to one jump-table target leaves the other targets' routines unreachable.
// Their operands have no live value, so judging them refused Evergate's reachable code (pc 1878).
Words with_skipped_block(uint32_t entry) {
    return cat({{entry,
                 0x7e0a023cu,   // v5 = s60 (never written)
                 0x7c080a80u},   // v_cmp_gt_f32 vcc, 0, v5
                sampled()});
}

TEST(FragmentDispatcherActiveWords, ABlockNoBranchReachesDoesNotRefuseTheProgram) {
    accepted(with_skipped_block(0xbf820002u));   // s_branch +2
}

TEST(FragmentDispatcherActiveWords, TheSameBlockBehindAConditionalBranchStillRefuses) {
    // s_cbranch_scc1 +2 on a genuine SCC: either arm may run, so the block is judged.
    refused_at(compile(cat({{kGenuineScc}, with_skipped_block(0xbf850002u)})), 3);
}

// The graphics dispatcher runs straight through a droppable s_cbranch_execz, so one can sit inside a
// block and name the same target as the block's fall-through. That edge is taken with live lanes.
Words nested_ifs(uint32_t inner_branch, uint32_t define_v5) {
    return cat(
        {{0x7e040280u, 0x7e0c0280u, 0x7e0e0280u,   // v2 = v6 = v7 = 0
          define_v5, kWqm, 0x7d840d06u, kSaveExec, 0xbf880004u,   // vcc = v6 == v6; execz -> pc 12
          0x7d840d06u, 0xbeaa246au, inner_branch,   // the same, saved in s[42:43]
          0x7e0e0280u,   // v7 = 0
          0x7c080a80u, 0x02040a80u,   // pc 12: vcc = 0 > v5; v2 = vcc ? v5 : 0
          kRestore},
         tail()});
}

TEST(FragmentDispatcherActiveWords, ASkipInsideABlockDoesNotMakeItsFallThroughEmpty) {
    constexpr uint32_t kInnerExecz = 0xbf880001u;   // -> pc 12, where the fall-through also goes
    refused_at(compile(nested_ifs(kInnerExecz, kMissingCoordinate)), 12);
    refused_at(compile(nested_ifs(kNop, kMissingCoordinate)), 12);
    accepted(nested_ifs(kInnerExecz, 0x7e0a02f2u));   // v5 = 1.0
}

// then: v1 = 1.0; else: `else_arm`; EXEC is restored at the loop header that reads v1.
Words if_else(uint32_t else_arm) {
    return cat({{0x7e040280u, 0x7e0c0280u, 0x7e0e0280u,
                 0x7e02023cu,   // v1 = s60 (never written)
                 kWqm, 0x7d840d06u, kSaveExec,
                 0x7e0202f2u,   // v1 = 1.0
                 0x8afe7e28u, 0xbf880001u, else_arm,   // exec = s[40:41] & ~exec; execz -> pc 11
                 kRestore, 0x7c080280u, 0x02040280u,   // pc 12: vcc = 0 > v1
                 kGenuineScc, 0xbf84fffbu},   // s_cbranch_scc0 -> pc 11
                tail()});
}

TEST(FragmentDispatcherActiveWords, AnElseArmThatNeverWroteTheWordIsNotCompletedByTheThenArm) {
    refused_at(compile(if_else(0x7e0e0280u)), 12);   // v7 = 0
    accepted(if_else(0x7e0202f2u));   // v1 = 1.0
}

// DS_WRITE_ADDTID v5, DS_READ_ADDTID v1: in a fragment, a spill slot holding whatever v5 was.
Words spilled(uint32_t define_v5, Words before_write = {}, Words before_read = {}) {
    return cat({{0x7e040280u, 0x7e0c0280u, define_v5, 0xbefc0380u, kWqm},   // v2 = v6 = 0; m0 = 0
                std::move(before_write),
                {0xdac00000u, 0x00000500u},
                std::move(before_read),
                {0xdac40000u, 0x01000000u, 0x7d840d06u, 0xbeaa246au,
                 0xbf880002u,   // vcc = v6 == v6, saved in s[42:43]
                 0x7c080280u, 0x02040280u, 0xbefe042au},   // vcc = 0 > v1
                tail()});
}

TEST(FragmentDispatcherActiveWords, AReloadedSpillIsNoMoreGenuineThanTheSpilledWord) {
    refused_at(compile(spilled(kMissingCoordinate)), 12);
    // Spilled under a narrowed EXEC and reloaded after its restore: the other lanes read a slot
    // they never wrote, although v5 itself is genuine everywhere.
    refused_at(compile(spilled(0x7e0a02f2u, {0x7d840d06u, kSaveExec}, {kRestore})), 15);
}

TEST(FragmentDispatcherActiveWords, OnlyComputeReadsAddtidFromLds) {
    std::vector<Rdna2Inst> read;
    constexpr uint32_t words[] = {0xdac40000u, 0x01000000u};
    ASSERT_EQ(rdna2_walk(words, 2, read), 2u);
    ActiveVectorWords facts;
    facts.enabled = true;
    EXPECT_TRUE(active_vector_sources_defined(facts, read.front(), {}, {}, {124}, {}, true));
    facts.addtid_is_spill_slot = true;
    EXPECT_FALSE(active_vector_sources_defined(facts, read.front(), {}, {}, {124}, {}, true));
}

TEST(FragmentDispatcherActiveWords, AWordReplacedBeforeTheDispatcherIsNotLaunchData) {
    SpirvCompute builder;
    auto program = std::make_shared<PlaceholderOriginProgram>();
    program->loaded_scalars = {16, 17, 18};
    builder.placeholder_origin_program = program;
    RegState initial;
    initial.sreg_written = {17};
    ActiveVectorWords facts;
    seed_active_vector_words(builder, facts, initial, {});
    EXPECT_EQ(facts.launch_scalars, (std::set<int>{16, 18}));
}

TEST(FragmentDispatcherActiveWords, EveryScalarWriterRetiresTheLaunchWordsItMayReplace) {
    const std::set<int> launch{8, 9, 10, 11, 12};
    const auto after = [&](uint32_t word, const std::vector<std::pair<int, uint32_t>>& writes,
                           int mask) {
        ActiveVectorWords facts;
        facts.enabled = true;
        facts.launch_scalars = launch;
        advance_active_vector_words(facts, decode(word), writes, {}, mask, false, false);
        return facts.launch_scalars;
    };
    EXPECT_EQ(after(kNop, {}, -1), launch);
    EXPECT_EQ(after(kNop, {{9, 2}}, -1), (std::set<int>{8, 11, 12}));
    EXPECT_EQ(after(kNop, {}, 10), (std::set<int>{8, 9, 12}));
    EXPECT_TRUE(after(0xbe883000u, {{8, 1}}, -1).empty());   // s_movreld_b32 s8, s0
}

TEST(FragmentDispatcherActiveWords, AJoinKeepsOnlyTheLaunchWordsBothPathsStillHold) {
    // The end-to-end join above is also refused by the relay fact, so pin the meet on its own.
    ActiveVectorWords into, incoming;
    into.enabled = incoming.enabled = true;
    into.launch_scalars = {8, 9, 10};
    incoming.launch_scalars = {9, 10, 11};
    meet_active_vector_words(into, incoming);
    EXPECT_EQ(into.launch_scalars, (std::set<int>{9, 10}));
}
