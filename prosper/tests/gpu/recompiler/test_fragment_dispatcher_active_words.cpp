// #5558: a native fragment wave on the CFG dispatcher lost every vector word completed under the
// current EXEC at the next case entry, because the ActiveVectorWords MUST set was tracked for
// compute only. Evergate's gameplay program (ps 0x40165a5000) interpolates a coordinate, samples a
// texture, narrows EXEC on the sample and compares a second sampled word in the next block; that
// compare was refused as `fabricated-fresh-mask-source` although each reading lane was written.
// Three facts were missing: the fragment stage itself, a published V_INTERP result, and the launch
// SGPRs holding a direct S#. Every refused twin below makes one of them false.
#include "fixtures/dispatcher_route.hpp"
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
constexpr uint32_t kCmpxV6 = 0x7da40d06u;   // v_cmpx_eq_u32 v6, v6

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
Result compile(const Words& code, int user_sgprs = 32, bool wave32 = false) {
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
                                     wave32, {RecompileDiagnosticStage::Fragment, address});
    return {std::move(module), last_terminal_reject_reason(address)};
}

void accepted(const Words& code) {
    const auto result = compile(code);
    ASSERT_FALSE(result.module.empty()) << result.reason;
    EXPECT_TRUE(prosper::test::uses_dispatcher(result.module))
        << "the reload this test is about never happened";
}

void refused_at(const Result& result, uint32_t pc,
                const std::string& reason = "fabricated-fresh-mask-source") {
    EXPECT_TRUE(result.module.empty());
    EXPECT_NE(result.reason.find("reason=" + reason), std::string::npos) << result.reason;
    EXPECT_NE(result.reason.find(" pc=" + std::to_string(pc) + " "), std::string::npos)
        << "refused at another reader: " << result.reason;
}

// Refused at the reload itself: a lane it reads for never spilled, whoever reads the register later.
void refused_reload_at(const Result& result, uint32_t pc) {
    refused_at(result, pc, "addtid-reload-without-a-proven-spill");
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

// s_mov_b64 exec, -1 turns on the lanes of the wave no pixel was launched in, and nothing shows what
// those compute. A pixel the sample left out is another matter.
TEST(FragmentDispatcherActiveWords, WideningExecKeepsTheSampleWhenEveryPixelTookIt) {
    accepted(sampled({kNop}, kFullExec));
    refused_at(compile(sampled({0x7e0c0280u /* v6 = 0 */, kCmpxV6}, kFullExec)), 13);
}

// Astro Bot's lens sprites test alpha first. When no pixel of the wave survives they branch past the
// program's end, to code that clears EXEC and signs off without a colour: those pixels are discarded.
TEST(FragmentDispatcherActiveWords, ABranchToAKillPastTheEndDiscardsThePixels) {
    const uint32_t clear = 0xbefe0480u;   // s_mov_b64 exec, 0
    const uint32_t end = 0xbf810000u;
    const auto killing = [&](const Words& kill) {
        const Words test = {0xbea8047eu,   // s_mov_b64 s[40:41], exec
                            kP1X, kP2X, 0x7c080880u,   // v_cmp_gt_f32 vcc, 0, v4
                            0x8aa86a28u};   // s_andn2_b64 s[40:41], s[40:41], vcc
        const Words rest = tail();
        const uint32_t skip = static_cast<uint32_t>(rest.size());
        return cat({test, {0xbf840000u | skip /* s_cbranch_scc0 past the end */}, rest, kill});
    };
    const auto kills = [](const Words& module) {
        size_t count = 0;
        for (size_t at = 5; at < module.size() && (module[at] >> 16); at += module[at] >> 16)
            count += (module[at] & 0xffffu) == 252u;   // OpKill
        return count;
    };
    // The export, compressed or not, needs DONE and VM; without VM the pixels keep the old mask.
    const auto killed = compile(killing({clear, 0xf8001800u, 0u, end}));
    ASSERT_FALSE(killed.module.empty()) << killed.reason;
    EXPECT_TRUE(prosper::test::uses_dispatcher(killed.module));
    const auto plain = compile(killing({end}));
    ASSERT_FALSE(plain.module.empty()) << plain.reason;
    EXPECT_EQ(kills(killed.module), kills(plain.module) + 1u);
    for (const Words& other : {Words{clear, 0xf8000800u, 0u, end}, Words{0xf8001800u, 0u, end},
                               Words{0xbefe0380u /* exec_lo only */, 0xf8001800u, 0u, end}}) {
        const auto result = compile(killing(other));
        EXPECT_TRUE(result.module.empty());
        EXPECT_NE(result.reason.find("branch-target"), std::string::npos) << result.reason;
    }
}

// The sample itself is refused (test_image_sampler_words), so no word depends on it.
void refused_at_the_sample(const Result& result, uint32_t pc) {
    EXPECT_TRUE(result.module.empty());
    EXPECT_NE(result.reason.find("missing-sampler-word"), std::string::npos) << result.reason;
    EXPECT_NE(result.reason.find(" pc=" + std::to_string(pc) + " "), std::string::npos)
        << result.reason;
}

TEST(FragmentDispatcherActiveWords, AnOverwrittenSamplerWordIsNoLongerLaunchData) {
    refused_at_the_sample(compile(sampled({kMissingSamplerWord})), 6);
}

TEST(FragmentDispatcherActiveWords, ASamplerOverwrittenOnOnePathIsNotLaunchDataAfterTheJoin) {
    refused_at_the_sample(compile(sampled({kGenuineScc, 0xbf850001u, kMissingSamplerWord})), 8);
}

TEST(FragmentDispatcherActiveWords, SamplerWordsPastTheUserDataAreTheTablesAnswer) {
    // s[0:15] are user data and s16 the first system word, so s[17:19] were never loaded. The
    // sampler comes from the resource table, and its words are judged at the sample
    // (test_image_sampler_words), in this route as in the structured one.
    for (const int user_sgprs : {16, -1}) {
        const auto result = compile(sampled(), user_sgprs);
        EXPECT_FALSE(result.module.empty()) << result.reason;
    }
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

// ds_write_addtid_b32 v6 offset:4: another access that reaches a slot at offset 0. Without one, what
// the slot holds in a lane that never spilled is an arbitrary word (test_addtid_spill_cases.cpp).
Words shared_slot() {
    return {0xdac00004u, 0x00000600u};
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
    refused_reload_at(
        compile(spilled(0x7e0a02f2u, cat({shared_slot(), {0x7d840d06u, kSaveExec}}), {kRestore})),
        12);
}

// #5560: the relay facts did not follow the slot, so a reload counted as clean in every lane.
TEST(FragmentDispatcherActiveWords, AReloadInALaneThatNeverSpilledIsRefused) {
    constexpr uint32_t kOne = 0x7e0a02f2u;   // v5 = 1.0
    // The spill runs under an EXEC v_cmpx may have narrowed; the reload runs in every lane.
    refused_reload_at(compile(spilled(kOne, cat({shared_slot(), {0x7da40d06u}}), {kFullExec})),
                      11);   // v_cmpx_eq_u32 v6, v6
    refused_reload_at(compile(spilled(kOne, cat({shared_slot(), {0x7daa0d06u}}), {kFullExec})),
                      11);   // v_cmpx_ne_u32 v6, v6
    // An M0 write between them may name another slot.
    EXPECT_TRUE(compile(spilled(kOne, {}, {0xbefc0384u})).module.empty());   // m0 = 4
}

TEST(FragmentDispatcherActiveWords, AReloadInTheLanesThatSpilledIsGenuine) {
    constexpr uint32_t kOne = 0x7e0a02f2u;
    accepted(spilled(kOne));
    // Narrowing after the spill leaves only lanes that wrote the slot, and so does restoring the
    // mask that was saved while the slot was already written.
    accepted(spilled(kOne, {}, {0x7da40d06u}));
    accepted(spilled(kOne, {}, {0x7d840d06u, kSaveExec, kRestore}));
}

constexpr uint32_t kSpillV5 = 0x00000500u, kSpillV6 = 0x00000600u;   // second DS dword

// Hardware keeps the first spill in the lanes the second one skipped, and so does the emitter: a
// spill completes the slot's word in its own lanes, as a partial write completes a VGPR's.
TEST(FragmentDispatcherActiveWords, ANarrowerSecondSpillKeepsTheFirstOnesGuarantee) {
    constexpr uint32_t kOne = 0x7e0a02f2u;
    const Words narrow{0x7d840d06u, kSaveExec, 0xdac00000u, kSpillV6};
    accepted(spilled(kOne, {}, cat({narrow, {kRestore}})));
    accepted(spilled(kOne, {kFullExec}, cat({narrow, {kFullExec}})));
    // Not when the second word may be missing: its lanes lose the guarantee.
    const Words missing{0x7e0c023cu, 0x7d840502u, kSaveExec, 0xdac00000u, kSpillV6};   // v6 = s60
    refused_at(compile(spilled(kOne, {}, cat({missing, {kRestore, 0x7e0c0280u}}))), 19);
    // Read back inside the narrower EXEC, only lanes the second spill wrote look at the slot.
    accepted(spilled(kOne, {}, narrow));
    // The same two spills in every lane leave one genuine word.
    accepted(spilled(kOne, {}, {0xdac00000u, kSpillV6}));
}

// As spilled(), but the reload and the comparison are in one case with both spills.
Words same_case(const Words& respill, uint32_t before_read = kRestore,
                uint32_t define_v5 = 0x7e0a02f2u, const Words& end = tail()) {
    return cat({{0x7e040280u, 0x7e0c0280u, define_v5, 0xbefc0380u, kWqm, 0xdac00000u, kSpillV5,
                 0x7d840d06u, kSaveExec},
                respill,
                {before_read, 0xdac40000u, 0x01000000u, 0x7c080280u, 0x02040280u},
                end});
}

// Within a case the emitter has the first word, so the slot holds one of the two in every lane.
// AddtidSpillGpu draws the same two spills.
TEST(FragmentDispatcherActiveWords, ASecondSpillInTheSameCaseKeepsTheFirstOutsideItsExec) {
    const Words respill{0xdac00000u, kSpillV6};
    accepted(same_case({kNop, kNop}));
    accepted(same_case(respill));
    // The first word is missing: only the lanes of the second spill hold a genuine one.
    refused_at(compile(same_case(respill, kRestore, kMissingCoordinate)), 14);
    accepted(same_case(respill, kNop, kMissingCoordinate));
    // Without the loop the marks of the slot decide alone.
    const Words exported{0xf800180fu, 0x02020202u, 0xbf810000u};   // exp mrt0 v2; s_endpgm
    const auto within = compile(same_case(respill, kNop, kMissingCoordinate, exported));
    ASSERT_FALSE(within.module.empty()) << within.reason;
    EXPECT_FALSE(prosper::test::uses_dispatcher(within.module));
    refused_at(compile(same_case(respill, kRestore, kMissingCoordinate, exported)), 14);
}

TEST(FragmentDispatcherActiveWords, ASpillInEveryLaneOutlivesALaterExec) {
    constexpr uint32_t kOne = 0x7e0a02f2u;
    accepted(spilled(kOne, {kFullExec}, {0x7d840d06u, kSaveExec, kFullExec}));
    refused_at(compile(spilled(kMissingCoordinate, {kFullExec}, {kNop, kNop, kFullExec})), 16);
    // Without the full EXEC before the spill the same reload covers lanes that never spilled.
    refused_reload_at(
        compile(spilled(kOne, cat({shared_slot(), {0x7da40d06u}}), {kNop, kNop, kFullExec})), 13);
}

// A Wave32 fragment dispatcher follows no active words, but a spill in every lane needs none.
TEST(FragmentDispatcherActiveWords, AWave32SpillInEveryLaneIsGenuine) {
    const auto program = [](uint32_t define_v5, uint32_t before_write, const Words& before_read) {
        return cat({{0x7e040280u, 0x7e0c0280u, define_v5, 0xbefc0380u, before_write, 0xdac00000u,
                     kSpillV5},
                    before_read,
                    {0xbefe03c1u,   // exec_lo = -1
                     0xdac40000u, 0x01000000u, 0x7d840d06u,
                     0xbeaa3c6au,   // s_and_saveexec_b32 s42, vcc_lo
                     0xbf880002u, 0x7c080280u, 0x02040280u, 0xbefe032au},
                    tail()});
    };
    constexpr uint32_t kOne = 0x7e0a02f2u, kFullExecLo = 0xbefe03c1u, kCmpx = kCmpxV6;
    const auto full = compile(program(kOne, kFullExecLo, {kNop}), 32, true);
    ASSERT_FALSE(full.module.empty()) << full.reason;
    EXPECT_TRUE(prosper::test::uses_dispatcher(full.module));
    // Memory no other access of the program reaches holds an arbitrary word in the other lanes.
    EXPECT_FALSE(compile(program(kOne, kCmpx, {kNop}), 32, true).module.empty());
    refused_at(compile(program(kMissingCoordinate, kFullExecLo, {kNop}), 32, true), 14);
    // A second spill in fewer lanes: the others keep the first word.
    const auto twice =
        compile(program(kOne, kFullExecLo, {kCmpx, 0xdac00000u, kSpillV6}), 32, true);
    EXPECT_FALSE(twice.module.empty()) << twice.reason;
    refused_at(
        compile(program(kOne, kFullExecLo, {kCmpx, kMissingCoordinate, 0xdac00000u, kSpillV5}), 32,
                true),
        17);
    EXPECT_TRUE(compile(program(kOne, kFullExecLo, {0xbefc0384u}), 32, true).module.empty());
}

TEST(FragmentDispatcherActiveWords, RewritingM0WithTheSameConstantKeepsTheSlot) {
    accepted(spilled(0x7e0a02f2u, {}, {0xbefc0380u}));   // m0 = 0 again
    accepted(spilled(0x7e0a02f2u, {}, {0xb07c0000u}));   // s_movk_i32 m0, 0
    refused_at(compile(spilled(kMissingCoordinate, {}, {0xbefc0380u})), 13);
}

TEST(FragmentDispatcherActiveWords, ASpillEndsAnOverlappingSlot) {
    // Offset 4 in lane k is offset 0 in lane k + 1; offset 256 is the next slot of a 64-lane wave.
    EXPECT_TRUE(compile(spilled(0x7e0a02f2u, {}, {0xdac00004u, kSpillV6})).module.empty());
    accepted(spilled(0x7e0a02f2u, {}, {0xdac00100u, kSpillV6}));
    // The same memory reached through another M0: m0 = 4, spill at offset 0, m0 = 0.
    const Words through_m0{0xbefc0384u, 0xdac00000u, kSpillV6, 0xbefc0380u};
    EXPECT_TRUE(compile(same_case(through_m0)).module.empty());
    accepted(same_case({0xbefc0380u, 0xdac00100u, kSpillV6, 0xbefc0380u}));
}

// The slot's lifetime in the facts alone: the emitter refuses some of these for its own reasons.
TEST(FragmentDispatcherActiveWords, ASpillSlotEndsWithAnUnprovenSpillOrAnM0Write) {
    std::vector<Rdna2Inst> spill;
    constexpr uint32_t words[] = {0xdac00000u, 0x00000500u};
    ASSERT_EQ(rdna2_walk(words, 2, spill), 2u);
    const int slot = addtid_spill_word(spill.front());
    const auto spilled_slot = [&] {
        ActiveVectorWords facts;
        facts.enabled = facts.addtid_is_spill_slot = true;
        facts.masks[42];
        advance_active_vector_words(facts, spill.front(), {}, {}, -1, true, false);
        facts.masks[42] = facts.current;
        return facts;
    };
    ASSERT_TRUE(spilled_slot().current.contains(slot));
    auto facts = spilled_slot();
    advance_active_vector_words(facts, spill.front(), {}, {}, -1, false, false);
    EXPECT_FALSE(facts.current.contains(slot) || facts.masks[42].contains(slot));
    facts = spilled_slot();
    advance_active_vector_words(facts, decode(0xbefc0384u), {{124, 1}}, {}, -1, false, false);
    EXPECT_FALSE(facts.current.contains(slot) || facts.masks[42].contains(slot));   // s_mov m0, 4
    facts = spilled_slot();
    advance_active_vector_words(facts, decode(0xbe8a0384u), {{10, 1}}, {}, -1, false, false);
    EXPECT_TRUE(facts.current.contains(slot) && facts.masks[42].contains(slot));   // s_mov s10, 4
    // In compute the same instruction writes real LDS and publishes nothing.
    ActiveVectorWords compute;
    compute.enabled = true;
    advance_active_vector_words(compute, spill.front(), {}, {}, -1, true, false);
    EXPECT_TRUE(compute.current.empty());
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
    facts.current.insert(addtid_spill_word(read.front()));
    EXPECT_TRUE(active_vector_sources_defined(facts, read.front(), {}, {}, {124}, {}, true));
    EXPECT_FALSE(
        active_vector_sources_defined(facts, read.front(), {}, {}, {}, {}, true));   // no M0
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
