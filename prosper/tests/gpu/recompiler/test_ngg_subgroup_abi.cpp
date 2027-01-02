// Static admission of linked merged-NGG programs for the subgroup shell (#3135 P2). Every refusal
// reason is reached by a minimal program, and each is paired with a control one edit away that is
// admitted, so a refusal cannot pass by refusing everything. The captured Kena chain (tests/data)
// must be admitted with its real user-SGPR count and refused with one fewer.
#include "gpu/recompiler/ngg_subgroup_abi.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_local_vcc_data.hpp"
#include "fixtures/test_data.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

using namespace prosper::gpu;

namespace {

constexpr uint32_t kExecAllOnes = 0xbefe04c1u;   // s_mov_b64 exec, -1
constexpr uint32_t kEnd = 0xbf810000u;           // s_endpgm
// EXP PRIM v9 (en=1) and EXP POS0 v0..v3.
constexpr std::array<uint32_t, 4> kExports = {0xf8000941u, 0x00000009u, 0xf80000cfu, 0x03020100u};

std::vector<uint32_t> program(std::initializer_list<uint32_t> body, bool exec_first = true,
                              const std::vector<uint32_t>& exports = {kExports.begin(),
                                                                      kExports.end()}) {
    std::vector<uint32_t> code;
    if (exec_first) code.push_back(kExecAllOnes);
    code.push_back(0x7e120280u);   // v_mov_b32 v9, 0
    code.insert(code.end(), body);
    code.push_back(0xb07c3005u);   // s_movk_i32 m0, 0x3005
    code.push_back(0xbf900009u);   // s_sendmsg GS_ALLOC_REQ
    code.insert(code.end(), exports.begin(), exports.end());
    code.push_back(kEnd);
    return code;
}

NggSubgroupAbiFacts analyze(const std::vector<uint32_t>& code, uint32_t user_sgprs = 0,
                            bool address = false, bool wave32 = false) {
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code.data(), code.size(), ins);
    NggSubgroupAbiLaunch launch;
    launch.user_sgprs = user_sgprs;
    launch.user_data_address_known = address;
    launch.wave32 = wave32;
    return analyze_ngg_subgroup_abi(ins, launch);
}

// Admitted, with every read of an unsupplied VGPR shown to follow its write in every lane, or not.
bool proven(const NggSubgroupAbiFacts& facts) {
    return facts.ok() && facts.unproven_reads.empty();
}
bool unproven(const NggSubgroupAbiFacts& facts) {
    return facts.ok() && !facts.unproven_reads.empty();
}

std::vector<uint32_t> load_words(const char* name) {
    const auto path = prosper::test::tests_root(__FILE__) / "data" / name;
    std::vector<uint32_t> words;
    if (FILE* file = std::fopen(path.string().c_str(), "rb")) {
        uint32_t word = 0;
        while (std::fread(&word, 4, 1, file) == 1) words.push_back(word);
        std::fclose(file);
    }
    return words;
}

std::vector<uint32_t> kena_linked() {
    const auto prolog = load_words("ngg_merged_es_prolog.bin");
    const auto main = load_words("ngg_merged_gs_main.bin");
    const VertexPrologInfo info = rdna2_vertex_prolog_info(prolog.data(), prolog.size());
    const size_t span = rdna2_recompile_code_span(main.data(), main.size());
    if (!info.valid || !span) return {};
    std::vector<uint32_t> linked(prolog.begin(), prolog.begin() + info.prefix_dwords);
    linked.insert(linked.end(), main.begin(), main.begin() + span);
    return linked;
}

}   // namespace

TEST(NggSubgroupAbi, MinimalProgramIsAdmittedWithFlagsPrimPos0Layout) {
    const auto facts = analyze(program({}));
    ASSERT_TRUE(facts.ok()) << facts.refusal;
    EXPECT_EQ(facts.layout.words_per_lane, 6u) << "flags + PRIM + POS0";
    EXPECT_EQ(facts.layout.pos1_word, kNggRecordAbsent);
    EXPECT_TRUE(facts.layout.param_targets.empty());
    EXPECT_EQ(facts.layout.prim_channels, 1u);
    EXPECT_EQ(facts.layout.pos0_channels, 0xfu);
}

TEST(NggSubgroupAbi, LayoutOrdersParamTargetsAndPlacesPos1) {
    // POS1.z from v9, then PARAM1 before PARAM0 in program order.
    const std::vector<uint32_t> exports = {0xf8000941u, 0x00000009u, 0xf80000cfu, 0x03020100u,
                                           0xf80000d4u, 0x00090000u, 0xf800021fu, 0x03020100u,
                                           0xf8000203u, 0x00000100u};
    const auto facts = analyze(program({}, true, exports));
    ASSERT_TRUE(facts.ok()) << facts.refusal;
    EXPECT_EQ(facts.layout.pos1_word, 6u);
    EXPECT_EQ(facts.layout.pos1_channels, 4u);
    ASSERT_EQ(facts.layout.param_targets, (std::vector<uint32_t>{32u, 33u}));
    EXPECT_EQ(facts.layout.param_channels, (std::vector<uint32_t>{3u, 0xfu}));
    EXPECT_EQ(facts.layout.first_param_word, 10u);
    EXPECT_EQ(facts.layout.param_word(1), 14u);
    EXPECT_EQ(facts.layout.words_per_lane, 18u);
    EXPECT_EQ(facts.layout.block_words(2), kNggSubgroupHeaderWords + 128u * 18u);
}

// What POS1..POS3 mean is for the draw's registers to say, so every channel is recorded.
TEST(NggSubgroupAbi, LayoutPlacesTheAncillaryPositionVectorsAscending) {
    // PRIM, POS3.xy, POS2.xyzw, POS0, POS1.x, PARAM0.
    const std::vector<uint32_t> exports = {0xf8000941u, 0x00000009u, 0xf80000f3u, 0x00000100u,
                                           0xf80000efu, 0x03020100u, 0xf80000cfu, 0x03020100u,
                                           0xf80000d1u, 0x00000009u, 0xf8000203u, 0x00000100u};
    const auto facts = analyze(program({}, true, exports));
    ASSERT_TRUE(facts.ok()) << facts.refusal;
    EXPECT_EQ(facts.layout.pos_word(1), 6u);
    EXPECT_EQ(facts.layout.pos_word(2), 10u);
    EXPECT_EQ(facts.layout.pos_word(3), 14u);
    EXPECT_EQ(facts.layout.pos_channels(1), 1u);
    EXPECT_EQ(facts.layout.pos_channels(2), 0xfu);
    EXPECT_EQ(facts.layout.pos_channels(3), 3u);
    EXPECT_EQ(facts.layout.first_param_word, 18u);
    EXPECT_EQ(facts.layout.words_per_lane, 22u);
}

TEST(NggSubgroupAbi, LaunchSgprReadsAreRefusedByName) {
    EXPECT_EQ(analyze(program({0xbe940300u})).reason, "ngg-abi-read-s0-s1");   // s_mov s20, s0
    EXPECT_TRUE(analyze(program({0xbe940300u}), 0, true).ok())
        << "a known user-data address makes s0 a launch value";
    EXPECT_EQ(analyze(program({0xbe940302u})).reason, "ngg-abi-read-s2");
    EXPECT_EQ(analyze(program({0xbe940304u})).reason, "ngg-abi-read-s4-s5");
    EXPECT_EQ(analyze(program({0xbe940305u})).reason, "ngg-abi-read-s4-s5");
    EXPECT_EQ(analyze(program({0xbe940306u})).reason, "ngg-abi-read-s6-s7");
    EXPECT_EQ(analyze(program({0xbe940307u})).reason, "ngg-abi-read-s6-s7");
    // Written first, s2 is ordinary scratch.
    EXPECT_TRUE(analyze(program({0xbe820380u, 0xbe940302u})).ok());   // s_mov s2, 0; s_mov s20, s2
}

// #4808: s2 carries the subgroup's ES vertex count [20:12] and primitive count [30:22] (Yakuza
// Kiwami's Wave32 NGG VS reads both with s_bfe_u32 to build its GS_ALLOC_REQ M0). Those two fields
// are admitted; a read that can see any other bit is not.
TEST(NggSubgroupAbi, S2IsAdmittedOnlyThroughItsSubgroupCountFields) {
    EXPECT_TRUE(analyze(program({0x9394ff02u, 0x0009000cu})).ok());   // s_bfe_u32 s20, s2, [20:12]
    EXPECT_TRUE(analyze(program({0x9394ff02u, 0x00090016u})).ok());   // s_bfe_u32 s20, s2, [30:22]
    EXPECT_EQ(analyze(program({0x9394ff02u, 0x00080000u})).reason, "ngg-abi-read-s2")
        << "[7:0] is not supplied";
    EXPECT_EQ(analyze(program({0x9394ff02u, 0x000a000cu})).reason, "ngg-abi-read-s2")
        << "one bit wider than the vertex count field reaches bit 21";
    EXPECT_EQ(analyze(program({0x8714ff02u, 0x7fdff000u})).ok(), true)
        << "s_and_b32 with exactly the supplied mask";
    EXPECT_EQ(analyze(program({0x8714ff02u, 0x80000000u})).reason, "ngg-abi-read-s2");
}

// #4808: under GS_W32_EN a wave's EXEC is EXEC_LO alone. s_mov_b32 exec_lo, -1 enables every lane
// of a Wave32 wave, so the vector instruction after it reads a defined EXEC; in a Wave64 wave the
// same write leaves EXEC_HI undefined and the read is refused.
TEST(NggSubgroupAbi, AWave32ExecIsDefinedByItsLowHalf) {
    std::vector<uint32_t> code = {0xbefe03c1u,   // s_mov_b32 exec_lo, -1
                                  0x7e120280u,   // v_mov_b32 v9, 0
                                  0xb07c3005u, 0xbf900009u};
    code.insert(code.end(), kExports.begin(), kExports.end());
    code.push_back(kEnd);
    EXPECT_TRUE(analyze(code, 0, false, true).ok()) << analyze(code, 0, false, true).refusal;
    EXPECT_EQ(analyze(code).reason, "ngg-abi-exec-read-before-write");
}

// Nanite's primitive shader opens with v_readlane_b32 s0, v5, 0, which ignores EXEC.
TEST(NggSubgroupAbi, ALaneReadByItsNumberNeedsNoExec) {
    std::vector<uint32_t> code = {0xd7600014u, 0x00010105u,   // v_readlane_b32 s20, v5, 0
                                  0xbefe04c1u,   // s_mov_b64 exec, -1
                                  0xb07c3005u, 0xbf900009u};
    code.insert(code.end(), kExports.begin(), kExports.end());
    code.push_back(kEnd);
    EXPECT_EQ(analyze(code).refusal, "");
    std::swap(code[0], code[1]);
    code[0] = 0x7e280505u;   // v_readfirstlane_b32 s20, v5 asks EXEC for its lane
    code[1] = 0xbf800000u;
    EXPECT_EQ(analyze(code).reason, "ngg-abi-exec-read-before-write");
}

// A register the launch never loads may be read where only one path wrote it.
TEST(NggSubgroupAbi, AScalarWrittenOnOnePathIsAdmittedAndReported) {
    constexpr uint32_t kCompare = 0xbf068080u, kSkipOne = 0xbf840001u, kNop = 0xbf800000u;
    constexpr uint32_t kWriteVccHi = 0xbeeb0380u, kReadVccHi = 0xbe94036bu;
    const auto facts = analyze(program({kCompare, kSkipOne, kWriteVccHi, kReadVccHi}));
    EXPECT_EQ(facts.refusal, "");
    ASSERT_EQ(facts.unproven_reads.size(), 1u);
    EXPECT_EQ(facts.unproven_reads[0].reg, 107);
    EXPECT_EQ(facts.unproven_reads[0].cause, MissingReadCause::NeverLoaded);

    EXPECT_TRUE(analyze(program({kWriteVccHi, kReadVccHi})).unproven_reads.empty());
    EXPECT_EQ(analyze(program({kCompare, kSkipOne, kNop, kReadVccHi})).reason,
              "ngg-abi-read-undefined-vcc");
    // s20 may be a user SGPR that this launch did not supply; s40 is none.
    EXPECT_EQ(analyze(program({kCompare, kSkipOne, 0xbe940380u, 0xbe9e0314u})).reason,
              "ngg-abi-read-undefined-sgpr");
    EXPECT_EQ(analyze(program({kCompare, kSkipOne, 0xbea80380u, 0xbe9e0328u})).refusal, "");
    // The launch does load s5, and the shell cannot supply it.
    EXPECT_EQ(analyze(program({kCompare, kSkipOne, 0xbe850380u, 0xbe940305u})).reason,
              "ngg-abi-read-s4-s5");
}

// v_add_co_ci_u32_e64 v9, vcc_lo, 0, v9, vcc_hi: the carry of a Wave32 wave is one word.
TEST(NggSubgroupAbi, AWave32LaneMaskInVccHiIsOneWord) {
    const auto code =
        program({0x7e120280u, 0xbeeb0380u, 0xd5286a09u, 107u << 18 | 0x109u << 9 | 0x80u});
    EXPECT_EQ(analyze(code, 0, false, true).refusal, "");
    EXPECT_EQ(analyze(code).reason, "ngg-abi-read-ttmp");
}

TEST(NggSubgroupAbi, UserSgprsAboveTheSuppliedRangeAreRefused) {
    const auto code = program({0xbe940309u});   // s_mov_b32 s20, s9
    EXPECT_EQ(analyze(code, 1).reason, "ngg-abi-read-undefined-sgpr");
    EXPECT_TRUE(analyze(code, 2).ok());
}

TEST(NggSubgroupAbi, S3IsAdmittedOnlyWithoutItsGsWaveIdBits) {
    // s_lshr_b32 s20, s3, 16 demands [31:16]; shifting by 24 demands only [31:24].
    EXPECT_EQ(analyze(program({0x90149003u, 0xbe950314u})).reason, "ngg-abi-read-s3-gs-wave-id");
    EXPECT_TRUE(analyze(program({0x90149803u})).ok());
    // s_bfe_u32 s20, s3: wave index [27:24] is admitted, [23:16] is not.
    EXPECT_TRUE(analyze(program({0x9394ff03u, 0x00040018u})).ok());
    EXPECT_EQ(analyze(program({0x9394ff03u, 0x00080010u})).reason, "ngg-abi-read-s3-gs-wave-id");
    // A whole-register copy demands every bit.
    EXPECT_EQ(analyze(program({0xbe940303u})).reason, "ngg-abi-read-s3-gs-wave-id");
    // s_and_b32 with a mask clear of [23:16] is admitted.
    EXPECT_TRUE(analyze(program({0x8714ff03u, 0x0f00ffffu})).ok());
    EXPECT_EQ(analyze(program({0x8714ff03u, 0x00010000u})).reason, "ngg-abi-read-s3-gs-wave-id");
}

// #4808: The Pathless's merged ES prolog sets its EXEC from s3 with `s_bfm_b64 exec, s3, 0`
// (S0[5:0], the ES thread count) and `s_bitcmp1_b32 s3, 6` (is the count 64?) before
// `s_cmov_b64 exec, -1`. Neither can observe the GS wave id in s3[23:16]; a bit test that can is
// still refused.
TEST(NggSubgroupAbi, S3BitFieldMaskAndBitTestDemandOnlyTheirBits) {
    EXPECT_TRUE(analyze(program({0x92fe8003u, 0xbf0d8603u, 0xbefe06c1u})).ok())
        << analyze(program({0x92fe8003u, 0xbf0d8603u, 0xbefe06c1u})).refusal;
    EXPECT_TRUE(analyze(program({0x92148003u})).ok()) << "s_bfm_b32 s20, s3, 0 reads s3[4:0]";
    EXPECT_EQ(analyze(program({0xbf0d9003u})).reason, "ngg-abi-read-s3-gs-wave-id")
        << "s_bitcmp1_b32 s3, 16 tests a GS wave id bit";
    EXPECT_EQ(analyze(program({0xbf0d0303u})).reason, "ngg-abi-read-s3-gs-wave-id")
        << "a bit index from an SGPR can test any bit";
}

// Unreal Engine's NGG prologue: s_lshr_b32 vcc_lo, s3, 8; s_sub_i32 vcc_lo, 0, vcc_lo;
// s_lshr_b64 exec, -1, vcc_lo. The shift reads six bits of its amount.
TEST(NggSubgroupAbi, S3BitsThatNoResultShowsAreNotDemanded) {
    constexpr uint32_t kShift = 0x906a8803u;
    constexpr uint32_t kNegate = 0x81ea6a80u;
    constexpr uint32_t kMask = 0x90fe6ac1u;
    constexpr uint32_t kOverwrite = 0xbeea0380u;   // s_mov_b32 vcc_lo, 0
    EXPECT_EQ(analyze(program({kShift, kNegate, kMask, kOverwrite})).reason, "");
    // s_mov_b32 s20, vcc_lo reads all of it; s_cselect_b32 s20, 0, 0 reads the last SCC.
    EXPECT_EQ(analyze(program({kShift, kNegate, kMask, 0xbe94036au})).reason,
              "ngg-abi-read-s3-gs-wave-id");
    EXPECT_EQ(analyze(program({kShift, 0x85148080u, kNegate, kMask, kOverwrite})).reason,
              "ngg-abi-read-s3-gs-wave-id");
    // A shift by 16 brings the wave id down into the six bits.
    EXPECT_EQ(analyze(program({0x906a9003u, kNegate, kMask, kOverwrite})).reason,
              "ngg-abi-read-s3-gs-wave-id");
}

// s21 = s3 >> 8, then a vector mask into s20 and a read of s21: in Wave64 the mask covers s21, in
// Wave32 it is one word, and the read sees the wave id.
TEST(NggSubgroupAbi, AWave32MaskOverwritesOneWord) {
    constexpr uint32_t kShift = 0x90158803u, kRead = 0xbe960315u;
    const std::vector<std::vector<uint32_t>> masks = {
        {0xd4c40014u, 0x00010080u},   // v_cmp_gt_u32_e64 s20, 0, 0
        {0xd5761400u, 0x02010080u},   // v_mad_u64_u32 v[0:1], s20, 0, 0, 0
    };
    for (const auto& mask : masks) {
        EXPECT_EQ(analyze(program({kShift, mask[0], mask[1], kRead})).reason, "");
        EXPECT_EQ(analyze(program({kShift, mask[0], mask[1], kRead}), 0, false, true).reason,
                  "ngg-abi-read-s3-gs-wave-id");
        // The other place that forgets a register: s3 itself is not overwritten by a mask in s2.
        const uint32_t into_s2 = mask[0] == 0xd4c40014u ? 0xd4c40002u : 0xd5760200u;
        EXPECT_EQ(analyze(program({into_s2, mask[1], 0xbe960303u})).reason, "");
        EXPECT_EQ(analyze(program({into_s2, mask[1], 0xbe960303u}), 0, false, true).reason,
                  "ngg-abi-read-s3-gs-wave-id");
    }
}

TEST(NggSubgroupAbi, ExecMustBeWrittenBeforeAnyVectorInstruction) {
    EXPECT_EQ(analyze(program({}, false)).reason, "ngg-abi-exec-read-before-write");
    EXPECT_TRUE(analyze(program({}, true)).ok());
}

TEST(NggSubgroupAbi, UnsuppliedLaunchVgprsMustBeWrittenOnTheLaneFirst) {
    EXPECT_EQ(analyze(program({0x7e120304u})).reason, "ngg-abi-read-v4");   // v_mov v9, v4
    EXPECT_EQ(analyze(program({0x7e120306u})).reason, "ngg-abi-read-v6-v7");   // v_mov v9, v6
    EXPECT_EQ(analyze(program({0x7e120307u})).reason, "ngg-abi-read-v6-v7");
    EXPECT_TRUE(analyze(program({0x7e080280u, 0x7e120304u})).ok())   // v_mov v4, 0 first
        << "a full-EXEC write defines the register on every lane";
    EXPECT_TRUE(analyze(program({0x7e120305u, 0x7e120308u})).ok()) << "v5 and v8 are supplied";
}

TEST(NggSubgroupAbi, MixHalfResultsRequireTheirPreservedDestination) {
    // MIXLO/MIXHI produce only one half of v7; their other half is an actual old-VDST read.
    for (uint32_t opcode : {0x21u, 0x22u}) {
        const uint32_t first = 0xcc000007u | (opcode << 16u);
        const uint32_t sources = 256u | (257u << 9u) | (258u << 18u);
        const auto refused = analyze(program({first, sources, 0x7e120307u}));
        EXPECT_EQ(refused.reason, "ngg-abi-read-v6-v7");
        EXPECT_NE(refused.refusal.find("pc=2"), std::string::npos)
            << "the preserving writer itself must refuse: " << refused.refusal;
        const auto supplied = analyze(program({0x7e0e0280u, first, sources, 0x7e120307u}));
        EXPECT_TRUE(supplied.ok()) << supplied.refusal;
    }
    const uint32_t full_mix = 0xcc200007u;
    EXPECT_TRUE(analyze(program({full_mix, 256u | (257u << 9u) | (258u << 18u), 0x7e120307u})).ok())
        << "full-word MIX_F32 does not require the old destination";
}

TEST(NggSubgroupAbi, AVgprWrittenUnderNarrowEXECIsDefinedOnlyWhileEXECStaysNarrow) {
    // s_mov_b64 exec, 1; v_mov v6, 0; v_mov v9, v6: the read sees the lanes the write covered.
    EXPECT_TRUE(analyze(program({0xbefe0481u, 0x7e0c0280u, 0x7e120306u})).ok());
    // Widening EXEC again exposes lanes whose v6 was never written: admitted, and reported.
    const auto widened = analyze(program({0xbefe0481u, 0x7e0c0280u, kExecAllOnes, 0x7e120306u}));
    EXPECT_TRUE(widened.ok()) << widened.refusal;
    ASSERT_EQ(widened.unproven_reads.size(), 1u);
    EXPECT_EQ(widened.unproven_reads[0].reg, 6);
    // v4 holds adjacency offsets, real data that the shell does not supply: that stays refused.
    EXPECT_EQ(analyze(program({0xbefe0481u, 0x7e080280u, kExecAllOnes, 0x7e120304u})).reason,
              "ngg-abi-read-v4");
    // Narrowing with s_and_b64 exec, exec, s[20:21] keeps the definition.
    EXPECT_TRUE(
        analyze(program({0xbefe0481u, 0x7e0c0280u, 0xbe940480u, 0x87fe147eu, 0x7e120306u})).ok());
}

// if (v0 == 0) v6 = 0; else v6 = v1; v9 = v6 -- the second arm runs under `saved & ~exec`, and the
// two arms together cover every lane. Silent Hill 2's vertex programs do this in v6.
TEST(NggSubgroupAbi, TwoArmsThatWriteEveryLaneBetweenThemDefineAVgpr) {
    constexpr uint32_t kSave = 0xbea4047eu;   // s_mov_b64 s[36:37], exec
    constexpr uint32_t kCmpx = 0x7da40080u;   // v_cmpx_eq_u32 0, v0
    constexpr uint32_t kElse = 0x8afe7e24u;   // s_andn2_b64 exec, s[36:37], exec
    constexpr uint32_t kRestore = 0xbefe0424u;   // s_mov_b64 exec, s[36:37]
    constexpr uint32_t kWrite = 0x7e0c0280u, kOther = 0x7e0c0301u;   // v6 = 0, v6 = v1
    constexpr uint32_t kRead = 0x7e120306u;   // v_mov_b32 v9, v6
    const auto both = analyze(program({kSave, kCmpx, kWrite, kElse, kOther, kRestore, kRead}));
    EXPECT_TRUE(both.ok()) << both.refusal;
    EXPECT_TRUE(both.unproven_reads.empty());
}

// v6 is written in the lanes of one mask and read in those of another that data gives. The program
// must know that the second lies in the first; the read is admitted and reported.
TEST(NggSubgroupAbi, AReadInLanesThatDataPicksIsReportedWhenEveryPathWroteTheVgpr) {
    constexpr uint32_t kCmpx = 0x7da40080u;   // v_cmpx_eq_u32 0, v0
    constexpr uint32_t kCmpxOther = 0x7da40280u;   // v_cmpx_eq_u32 0, v1
    constexpr uint32_t kWrite = 0x7e0c0280u, kRead = 0x7e120306u;   // v6 = 0; v9 = v6
    const auto facts = analyze(program({kCmpx, kWrite, kExecAllOnes, kCmpxOther, kRead}));
    EXPECT_TRUE(facts.ok()) << facts.refusal;
    ASSERT_EQ(facts.unproven_reads.size(), 1u);
    EXPECT_EQ(facts.unproven_reads[0].reg, 6);
    EXPECT_EQ(analyze(program({kCmpx, kExecAllOnes, kCmpxOther, kRead})).reason,
              "ngg-abi-read-v6-v7")
        << "nothing wrote it";
}

// #3135 P6: the compiler's EXEC save/restore idiom. Kena's indexed producer writes v7 under the ES
// EXEC, saves EXEC with s_mov_b64 s[36:37], exec, changes EXEC, restores it with s_mov_b64 exec,
// s[36:37] and then stores v7 to LDS. The restored EXEC is the saved one, so v7 is defined on every
// lane the store reads. Each control is one edit away and must not count as proven.
TEST(NggSubgroupAbi, RestoringASavedExecBringsBackItsDefinitions) {
    constexpr uint32_t kExecOne = 0xbefe0481u;   // s_mov_b64 exec, 1 (a narrow launch EXEC)
    constexpr uint32_t kWriteV7 = 0x7e0e0280u;   // v_mov_b32 v7, 0
    constexpr uint32_t kReadV7 = 0x7e120307u;   // v_mov_b32 v9, v7
    constexpr uint32_t kSave = 0xbea4047eu;   // s_mov_b64 s[36:37], exec
    constexpr uint32_t kRestore = 0xbefe0424u;   // s_mov_b64 exec, s[36:37]
    constexpr uint32_t kClobber = 0xbea40480u;   // s_mov_b64 s[36:37], 0
    constexpr uint32_t kZero20 = 0xbe940480u;   // s_mov_b64 s[20:21], 0
    constexpr uint32_t kNarrow = 0x87fe147eu;   // s_and_b64 exec, exec, s[20:21]
    constexpr uint32_t kAndSave = 0xbea42414u;   // s_and_saveexec_b64 s[36:37], s[20:21]
    EXPECT_TRUE(
        proven(analyze(program({kExecOne, kWriteV7, kSave, kExecAllOnes, kRestore, kReadV7}))))
        << "the restored EXEC is the one v7 was written under";
    EXPECT_TRUE(unproven(analyze(program({kExecOne, kWriteV7, kSave, kExecAllOnes, kReadV7}))))
        << "control: without the restore the widened EXEC exposes unwritten lanes";
    EXPECT_TRUE(unproven(
        analyze(program({kExecOne, kWriteV7, kSave, kClobber, kExecAllOnes, kRestore, kReadV7}))))
        << "control: the saved pair was overwritten, so the restore is not that EXEC";
    EXPECT_TRUE(
        proven(analyze(program({kExecOne, kSave, kWriteV7, kExecAllOnes, kRestore, kReadV7}))))
        << "a write after the save, under the unchanged EXEC, covers the saved lanes too";
    EXPECT_TRUE(unproven(analyze(
        program({kExecOne, kSave, kZero20, kNarrow, kWriteV7, kExecAllOnes, kRestore, kReadV7}))))
        << "control: written under a narrower EXEC than the one saved";
    EXPECT_TRUE(proven(
        analyze(program({kExecOne, kWriteV7, kZero20, kAndSave, kExecAllOnes, kRestore, kReadV7}))))
        << "a SAVEEXEC saves the EXEC from before it narrows";
    // #4733 review: s_and_saveexec_b32 s38, s20 changes EXEC_LO implicitly -- its only named
    // destination is s38 -- and with s20 = 0 it leaves no lane on which the v7 write lands.
    EXPECT_TRUE(unproven(analyze(program(
        {kExecOne, kSave, kZero20, 0xbea63c14u, kWriteV7, kExecAllOnes, kRestore, kReadV7}))))
        << "control: an implicit B32 SAVEEXEC EXEC write ends the saved EXEC";
    // s_cbranch_execz +1 skips the save on one path (s[36:37] is written on both, so the restore
    // reads a defined pair): the join has no common saved EXEC.
    EXPECT_TRUE(unproven(analyze(program(
        {kExecOne, kWriteV7, kClobber, 0xbf880001u, kSave, kExecAllOnes, kRestore, kReadV7}))))
        << "control: saved on one path only";
    // The same join reached first by the path that KEEPS the save: s_cbranch_execz +1 skips the
    // clobber, so the branch target's first state still holds the pair, and only the meet with the
    // fall-through (which overwrote s[36:37]) can drop it.
    EXPECT_TRUE(unproven(analyze(program(
        {kExecOne, kWriteV7, kSave, 0xbf880001u, kClobber, kExecAllOnes, kRestore, kReadV7}))))
        << "control: the pair is overwritten on one path into the join";
}

// #3135: nested saves inside a loop, the shape of Kena's indexed producer 11562c72 (its main saves
// the loop EXEC into s[4:5] and the inner EXEC into s[6:7], restores s[6:7] in the body and s[4:5]
// before the back edge, and reads a VGPR written before the loop at the top of the body). The read
// is defined only if the analysis keeps BOTH saved pairs: with one slot, the inner save evicts the
// outer one, the back edge arrives with EXEC widened, and the loop-head join loses v7.
TEST(NggSubgroupAbi, NestedSavedExecPairsSurviveALoop) {
    constexpr uint32_t kExecOne = 0xbefe0481u;   // s_mov_b64 exec, 1
    constexpr uint32_t kWriteV7 = 0x7e0e0280u;   // v_mov_b32 v7, 0
    constexpr uint32_t kReadV7 = 0x7e120307u;   // v_mov_b32 v9, v7
    constexpr uint32_t kZero20 = 0xbe940480u;   // s_mov_b64 s[20:21], 0
    constexpr uint32_t kAndSave = 0xbea42414u;   // s_and_saveexec_b64 s[36:37], s[20:21]
    constexpr uint32_t kSaveInner = 0xbea6047eu;   // s_mov_b64 s[38:39], exec
    constexpr uint32_t kRestoreInner = 0xbefe0426u;   // s_mov_b64 exec, s[38:39]
    constexpr uint32_t kRestoreOuter = 0xbefe0424u;   // s_mov_b64 exec, s[36:37]
    constexpr uint32_t kCmp = 0xbf068014u;   // s_cmp_eq_u32 s20, 0
    constexpr uint32_t kBack = 0xbf84fff8u;   // s_cbranch_scc0 -> the s_and_saveexec
    EXPECT_TRUE(proven(analyze(program({kExecOne, kWriteV7, kZero20, kAndSave, kReadV7, kSaveInner,
                                        kExecAllOnes, kRestoreInner, kRestoreOuter, kCmp, kBack}))))
        << "both pairs are tracked: the back edge restores the loop EXEC";
    EXPECT_TRUE(
        unproven(analyze(program({kExecOne, kWriteV7, kZero20, kAndSave, kReadV7, kSaveInner,
                                  kRestoreInner, kExecAllOnes, kCmp, kBack, kRestoreOuter}))))
        << "control: the back edge leaves with EXEC widened past the loop EXEC";
}

// Five nested saves overflow the four slots: the oldest record is dropped, which only forgets
// definitions. A restore from the newest still brings back v7; one from the dropped oldest pair is
// answered by the word facts, which have no such limit (#4735 review).
TEST(NggSubgroupAbi, AFifthNestedSaveDropsOnlyTheOldest) {
    constexpr uint32_t kExecOne = 0xbefe0481u;   // s_mov_b64 exec, 1
    constexpr uint32_t kWriteV7 = 0x7e0e0280u;   // v_mov_b32 v7, 0
    constexpr uint32_t kReadV7 = 0x7e120307u;   // v_mov_b32 v9, v7
    const std::vector<uint32_t> saves = {0xbea4047eu, 0xbea6047eu, 0xbea8047eu, 0xbeaa047eu,
                                         0xbeac047eu};   // s_mov_b64 s[36..45 by pairs], exec
    const auto with = [&](uint32_t restore) {
        std::vector<uint32_t> body = {kExecOne, kWriteV7};
        body.insert(body.end(), saves.begin(), saves.end());
        body.insert(body.end(), {kExecAllOnes, restore, kReadV7});
        std::vector<uint32_t> code = {kExecAllOnes, 0x7e120280u};
        code.insert(code.end(), body.begin(), body.end());
        code.insert(code.end(), {0xb07c3005u, 0xbf900009u});
        code.insert(code.end(), kExports.begin(), kExports.end());
        code.push_back(kEnd);
        return analyze(code);
    };
    EXPECT_TRUE(proven(with(0xbefe042cu))) << "s_mov_b64 exec, s[44:45]: the newest save is kept";
    EXPECT_TRUE(proven(with(0xbefe0424u)))
        << "s_mov_b64 exec, s[36:37]: the slots dropped it; the word facts keep every save";
}

TEST(NggSubgroupAbi, MemoryEffectsAreRefused) {
    // buffer_store_dword v9, off, s[8:11], 0 versus buffer_load_dword v10 with the same operands.
    EXPECT_EQ(analyze(program({0xe0700000u, 0x80020900u}), 4).reason, "ngg-side-effect");
    EXPECT_TRUE(analyze(program({0xe0300000u, 0x80020a00u}), 4).ok());
    // ds_add_u32 v0, v1: LDS atomics stay inside the subgroup; the GDS form is refused.
    EXPECT_TRUE(analyze(program({0xd8000000u, 0x00000100u})).ok());
    EXPECT_EQ(analyze(program({0xd8020000u, 0x00000100u})).reason, "ngg-side-effect");
}

TEST(NggSubgroupAbi, OnlyGsAllocReqWithAProvenM0IsAdmitted) {
    const uint32_t movk_m0 = 0xb07c3005u;   // s_movk_i32 m0, 0x3005
    EXPECT_TRUE(analyze(program({movk_m0, 0xbf900009u})).ok());
    EXPECT_EQ(analyze(program({movk_m0, 0xbf900003u})).reason, "ngg-sendmsg-unsupported");
    EXPECT_EQ(analyze(program({0xbf900009u})).reason, "ngg-sendmsg-m0-unproven");
    // Written on only one of two paths: s_cbranch_execz +1 skips the write.
    EXPECT_EQ(analyze(program({0xbf880001u, movk_m0, 0xbf900009u})).reason,
              "ngg-sendmsg-m0-unproven");
    // s_load_dword m0, s[8:9], 0: a memory word is not a proven scalar ALU value.
    EXPECT_EQ(analyze(program({0xf4001f04u, 0xfa000000u, 0xbf900009u}), 2).reason,
              "ngg-sendmsg-m0-unproven");
}

TEST(NggSubgroupAbi, ExportShapesOutsideTheRecordAreRefused) {
    const auto with = [](std::initializer_list<uint32_t> extra) {
        std::vector<uint32_t> exports(kExports.begin(), kExports.end());
        exports.insert(exports.end(), extra);
        return exports;
    };
    EXPECT_EQ(analyze(program({}, true, with({0xf800040fu, 0x00000100u}))).reason,
              "ngg-export-compressed");   // COMPR MRT0
    EXPECT_EQ(analyze(program({}, true, with({0xf800000fu, 0x03020100u}))).reason,
              "ngg-export-target-unsupported");   // MRT0
    EXPECT_EQ(analyze(program({}, true, with({0xf800010fu, 0x03020100u}))).reason,
              "ngg-export-target-unsupported");   // POS4
    EXPECT_EQ(analyze(program({}, true, with({0xf80000cfu, 0x03020100u}))).reason,
              "ngg-export-duplicate-target");
    EXPECT_EQ(
        analyze(program({}, true, {0xf8000943u, 0x00000009u, 0xf80000cfu, 0x03020100u})).reason,
        "ngg-export-prim-channels");
    EXPECT_EQ(analyze(program({}, true, {0xf80000cfu, 0x03020100u})).reason,
              "ngg-export-missing-prim");
    EXPECT_EQ(analyze(program({}, true, {0xf8000941u, 0x00000009u})).reason,
              "ngg-export-missing-pos0");
}

TEST(NggSubgroupAbi, AnExportInsideALoopIsRefused) {
    // exp param0 v0..v3; s_cbranch_scc0 back to it.
    const std::vector<uint32_t> looped = {kExecAllOnes, 0x7e120280u, 0xf800020fu, 0x03020100u,
                                          0xbf84fffdu,  0xf8000941u, 0x00000009u, 0xf80000cfu,
                                          0x03020100u,  kEnd};
    EXPECT_EQ(analyze(looped).reason, "ngg-export-in-cycle");
    auto forward = looped;
    forward[4] = 0xbf880000u;   // a forward branch (execz +0) in its place
    forward.insert(forward.end() - 1, {0xb07c3005u, 0xbf900009u});   // m0; GS_ALLOC_REQ
    EXPECT_TRUE(analyze(forward).ok());
}

TEST(NggSubgroupAbi, IndirectControlAndUnresolvedTargetsAreRefused) {
    EXPECT_EQ(analyze(program({0xbe802008u}), 2).reason, "ngg-abi-control-transfer");   // s_setpc
    EXPECT_EQ(analyze(program({0xbf820010u})).reason, "ngg-abi-cfg-unresolved");   // s_branch
    EXPECT_TRUE(analyze(program({0xbf970010u})).ok())
        << "s_cbranch_cdbgsys: no debugger is attached, so the same target is never reached";
}

TEST(NggSubgroupAbi, CapturedKenaChainNeedsItsEightUserSgprs) {
    const auto linked = kena_linked();
    ASSERT_EQ(linked.size(), 514u) << "the 101-dword prolog prefix plus the 413-dword main";
    const auto facts = analyze(linked, 8);
    ASSERT_TRUE(facts.ok()) << facts.refusal;
    EXPECT_EQ(facts.layout.words_per_lane, 14u) << "flags, PRIM, POS0, POS1, PARAM0";
    EXPECT_EQ(facts.layout.pos1_word, 6u);
    EXPECT_EQ(facts.layout.pos1_channels, 4u) << "the layer is the only POS1 channel";
    EXPECT_EQ(facts.layout.param_targets, (std::vector<uint32_t>{32u}));
    EXPECT_EQ(facts.alloc_request_pcs.size(), 1u);
    // RSRC2 says USER_SGPR=0, but the ES part reads s8..s15 (open question 1 on #3135).
    EXPECT_EQ(analyze(linked, 7).reason, "ngg-abi-read-undefined-sgpr");
    EXPECT_EQ(analyze(linked, 0).reason, "ngg-abi-read-undefined-sgpr");
}

TEST(NggSubgroupAbi, AProgramWithoutGsAllocReqIsRefused) {
    std::vector<uint32_t> code = program({});
    // Drop the s_movk m0 / s_sendmsg pair program() adds before the exports.
    code.erase(code.begin() + 2, code.begin() + 4);
    EXPECT_EQ(analyze(code).reason, "ngg-sendmsg-missing");
    EXPECT_TRUE(analyze(program({})).ok());
}

// Every lowered 64-bit vector source names two registers; reading v[3:4] reads launch v4.
TEST(NggSubgroupAbi, SixtyFourBitVectorSourcesChargeTheirHighRegister) {
    // v_cmp_eq_u64 vcc, 0, v[3:4] (VOPC e32) and its v[2:3] control.
    EXPECT_EQ(analyze(program({0x7dc40680u})).reason, "ngg-abi-read-v4");
    EXPECT_TRUE(analyze(program({0x7dc40480u})).ok());
    // v_cmp_eq_u64 s[20:21], v[3:4], 0 (VOP3-encoded VOPC).
    EXPECT_EQ(analyze(program({0xd4e20014u, 0x00010103u})).reason, "ngg-abi-read-v4");
    EXPECT_TRUE(analyze(program({0xd4e20014u, 0x00010102u})).ok());
    // v_cvt_f32_f64 v9, v[5:6] (VOP1) and its VOP3 form read v6.
    EXPECT_EQ(analyze(program({0x7e121f05u})).reason, "ngg-abi-read-v6-v7");
    EXPECT_TRUE(analyze(program({0x7e121f02u})).ok());
    // The unused VOP3 source fields are inline 0: the decoder reports an encoded 0 as a read of s0.
    EXPECT_EQ(analyze(program({0xd58f0009u, 0x02010105u})).reason, "ngg-abi-read-v6-v7");
    EXPECT_TRUE(analyze(program({0xd58f0009u, 0x02010102u})).ok());
    // v_qsad_pk_u16_u8 v[10:11], v[3:4], 0, v[0:1].
    EXPECT_EQ(analyze(program({0xd572000au, 0x04010103u})).reason, "ngg-abi-read-v4");
    EXPECT_TRUE(analyze(program({0xd572000au, 0x04010100u})).ok());
}

// Ninja Gaiden 4: global_load_dword v4, v[2:3], off offset:8, then v_mov_b32 v9, v4.
TEST(NggSubgroupAbi, AGlobalLoadWritesItsDataFieldWithoutReadingIt) {
    EXPECT_TRUE(analyze(program({0xdc308008u, 0x047d0002u, 0x7e120304u})).ok());
    EXPECT_EQ(analyze(program({0xdc308008u, 0x047d0003u})).reason, "ngg-abi-read-v4")
        << "through v[3:4]";
}

TEST(NggSubgroupAbi, AnUnclassifiedVectorWidthIsRefused) {
    // VOP3 opcode 0x161 has no gfx10.3 entry; 0x16f (v_div_fmas_f32) is classified.
    EXPECT_EQ(analyze(program({0xd5610009u, 0x040a0300u})).reason,
              "ngg-abi-unclassified-vector-width");
}

TEST(NggSubgroupAbi, AMimgAddressIsChargedThroughV7) {
    // image_load v[10:13], v0, s[8:15] dmask 0xf: a 2D address could run past v3.
    const std::initializer_list<uint32_t> load = {0xf0000f08u, 0x00020a00u};
    EXPECT_EQ(analyze(program(load), 8).reason, "ngg-abi-read-v4");
    // v_mov v4, 0; v_mov v6, 0; v_mov v7, 0 first.
    EXPECT_TRUE(
        analyze(program({0x7e080280u, 0x7e0c0280u, 0x7e0e0280u, 0xf0000f08u, 0x00020a00u}), 8)
            .ok());
}

TEST(NggSubgroupAbi, ImplicitSccAndVccReadsBeforeWriteAreRefused) {
    // s_cbranch_scc0 +0 before any SCC write; control: s_cmp_eq_u32 0, 0 first.
    EXPECT_EQ(analyze(program({0xbf840000u})).reason, "ngg-abi-read-undefined-scc");
    EXPECT_TRUE(analyze(program({0xbf068080u, 0xbf840000u})).ok());
    // v_cndmask_b32_sdwa v9, v0, v1 reads VCC; control: v_cmp_eq_u32 vcc, 0, v0 first.
    const std::initializer_list<uint32_t> sdwa_cndmask = {0x021202f9u, 0x06060600u};
    EXPECT_EQ(analyze(program(sdwa_cndmask)).reason, "ngg-abi-read-undefined-vcc");
    EXPECT_TRUE(analyze(program({0x7d840080u, 0x021202f9u, 0x06060600u})).ok());
    // v_div_fmas_f32 v9, v0, v1, v2 reads VCC.
    EXPECT_EQ(analyze(program({0xd56f0009u, 0x040a0300u})).reason, "ngg-abi-read-undefined-vcc");
    EXPECT_TRUE(analyze(program({0x7d840080u, 0xd56f0009u, 0x040a0300u})).ok());
}

// v_xor3_b32 (VOP3 0x178) reads three 32-bit VGPRs. It sat in the unclassified 0x178-0x17f band,
// so a program using it was refused for an unknown source width.
TEST(NggSubgroupAbi, Xor3ReadsThirtyTwoBitSources) {
    // v_xor3_b32 v10, v0, v1, v2
    const auto facts = analyze(program({0xd578000au, 0x040a0300u}));
    EXPECT_TRUE(facts.ok()) << facts.refusal;
    // The neighbour 0x179 is still unclassified: the band was widened by one opcode, not dropped.
    EXPECT_EQ(analyze(program({0xd579000au, 0x040a0300u})).reason,
              "ngg-abi-unclassified-vector-width");
}

// A VOP3 encoding always carries three source fields, and the ones the opcode does not read decode
// as s0. Without a known user-data address s0 is not a launch value, so counting that phantom read
// refused programs that never touch s0.
TEST(NggSubgroupAbi, UnusedVop3SourceFieldsAreNotReads) {
    EXPECT_EQ(rdna2_valu_source_count(Rdna2Format::VOP3, 0x181), 1u) << "VOP3-encoded VOP1";
    EXPECT_EQ(rdna2_valu_source_count(Rdna2Format::VOP3, 0x125), 2u) << "VOP3-encoded VOP2";
    EXPECT_EQ(rdna2_valu_source_count(Rdna2Format::VOP3, 0x101), 3u)
        << "cndmask reads its mask from SRC2";
    EXPECT_EQ(rdna2_valu_source_count(Rdna2Format::VOP3, 0x14b), 3u) << "v_fma_f32";
    // The two-source VOP3-only forms the old opcode-band rule left at three (#5146 step 4).
    EXPECT_EQ(rdna2_valu_source_count(Rdna2Format::VOP3, 0x376), 2u) << "v_sub_nc_i32";
    EXPECT_EQ(rdna2_valu_source_count(Rdna2Format::VOP3, 0x164), 2u) << "v_add_f64";
    EXPECT_EQ(rdna2_valu_source_count(Rdna2Format::VOP3, 0x11f), 2u)
        << "v_mac_f32_e64 has two encoded sources and a separate implicit old VDST";
    EXPECT_TRUE(rdna2_instruction_effects(Rdna2Format::VOP3, 0x11f).accumulates);
    EXPECT_EQ(rdna2_valu_result_keeps_old_vdst(Rdna2Format::VOP3, 0x11f), Rdna2Answer::Yes);
    // v_mov_b32_e64 v10, v0: SRC1 and SRC2 are zero fields, i.e. s0.
    EXPECT_TRUE(analyze(program({0xd581000au, 0x00000100u})).ok());
    // v_add_nc_u32_e64 v10, v0, v1: SRC2 is a zero field.
    EXPECT_TRUE(analyze(program({0xd525000au, 0x00020300u})).ok());
    // v_cndmask_b32_e64 v10, v0, v1, s0: the mask is a real read of s0.
    EXPECT_EQ(analyze(program({0xd501000au, 0x00020300u})).reason, "ngg-abi-read-s0-s1");
    // A real read of s0 is still counted: v_add_nc_u32_e64 v10, s0, v1 reads it through SRC0.
    EXPECT_EQ(analyze(program({0xd525000au, 0x00020200u})).reason, "ngg-abi-read-s0-s1");
}

// rdna2_local_vcc_data: a scalar write into VCC keeps data only when its sources were written
// earlier in the same basic block. A branch INTO the block between the writes and the VCC write
// joins a path on which they never ran, the debugger-conditional branches included (#4819 review).
TEST(NggSubgroupAbi, ALocalVccWriteNeedsItsSourcesWrittenInItsOwnBlock) {
    // pc0 <first> | s_mov_b32 s8, 1 | s_mov_b32 s9, 1 | s_mov_b32 vcc_hi, 3
    // pc4 s_bfe_u64 vcc, s[8:9], vcc_hi | s_endpgm
    const auto proven = [](uint32_t first) {
        const std::vector<uint32_t> code = {first,       0xBE880381u, 0xBE890381u,
                                            0xBEEB0383u, 0x94EA6B08u, 0xBF810000u};
        std::vector<Rdna2Inst> ins;
        rdna2_walk(code.data(), code.size(), ins);
        return proven_local_vcc_scalar_write_pcs(ins).contains(4u);
    };
    EXPECT_TRUE(proven(0xBF800000u)) << "control: s_nop, every source written in the block";
    // s_cbranch_scc0 +2 and s_cbranch_cdbgsys +2 both land on pc 3, past the s[8:9] writes.
    EXPECT_FALSE(proven(0xBF840002u)) << "a conditional branch joins at pc 3";
    EXPECT_FALSE(proven(0xBF970002u)) << "a debugger-conditional branch joins at pc 3";
}

TEST(NggSubgroupAbi, AccumulatorsStillReadUndefinedOldVdstWithoutPhantomSrc2) {
    for (uint32_t op : {0x11fu, 0x12bu}) {
        const uint32_t encoded = 0xd4000006u | (op << 16);   // D=v6, S0=v0, S1=v1.
        const auto missing = analyze(program({encoded, 0x00020300u}));
        EXPECT_EQ(missing.reason, "ngg-abi-read-v6-v7") << missing.refusal;
        const auto genuine = analyze(program({0x7e0c0280u, encoded, 0x00020300u}));
        EXPECT_TRUE(genuine.ok()) << genuine.refusal;
    }
}
