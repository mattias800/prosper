// Each 32-bit half of VCC is a word a compiler also uses as an ordinary scalar register (#2420).
// A write with number sources leaves a number there, whatever the other half holds: every scalar
// reader takes it, and a mask reader is refused while VCC has no complete lane view. The loops
// matter: a value from another block is what no same-block proof covers.
#include "bpermute_spirv_oracle.hpp"
#include "fixtures/checked_compute_launch.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <gtest/gtest.h>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

constexpr uint32_t kEnd = 0xbf810000u;
constexpr uint32_t kLanes = 64;

ShaderResourceTable output_buffer() {
    ShaderResource out{};
    out.cls = ResourceClass::ConstantBuffer;
    out.format = DataFormat::Uint32;
    out.num_components = 1;
    out.binding = 3;
    out.sgpr_base = 8;
    out.stride = 4;
    ShaderResourceTable result;
    result.resources.push_back(out);
    return result;
}

Words compile(const Words& code, uint64_t address, uint32_t native = 0, uint32_t wave = kLanes,
              bool mask_words_retry = false) {
    const auto resources = output_buffer();
    ComputeShaderConfig config;
    config.mask_words_retry = mask_words_retry;
    config.native_subgroup_size = native;
    config.wave_size = wave;
    config.local_x = wave;
    prosper::test::complete_compute_launch(config);
    return recompile_compute(code.data(), code.size(), &resources, config,
                             {RecompileDiagnosticStage::Compute, address});
}

void append(Words& to, const Words& more) {
    to.insert(to.end(), more.begin(), more.end());
}

// buffer_store_dword v3, v0, s[8:11] idxen; s_endpgm. v0 is the local invocation index.
void store_and_end(Words& code) {
    append(code, {0xe0702000u, 0x80020300u, kEnd});
}

// for (s20 = 0; s20 < 4; s20++) body;  with v3 = 0 before it and stored after it.
Words loop(const Words& body) {
    Words code{0x7e060280u, 0xbe940380u};
    append(code, body);
    append(code, {0x81148114u, 0xbf0a8414u});
    code.push_back(0xbf850000u | (0xffffu & static_cast<uint32_t>(-int(body.size()) - 3)));
    store_and_end(code);
    return code;
}

void every_lane_is(const Words& code, const Words& expected, uint64_t address, uint32_t native = 0,
                   uint32_t wave = kLanes, bool mask_words_retry = false) {
    const auto module = compile(code, address, native, wave, mask_words_retry);
    ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(address);
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = native;
    vm.partial_collectives = native != 0;   // a lane that left a loop is missing from its ballots
    const auto values = vm.run(wave, Words(wave, 0xdeadbeefu));
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    ASSERT_EQ(values.size(), expected.size());
    for (size_t lane = 0; lane < expected.size(); ++lane)
        EXPECT_EQ(values[lane], expected[lane]) << "lane=" << lane;
}

void refused(const Words& code, uint64_t address, uint32_t native = 0, uint32_t wave = kLanes) {
    EXPECT_TRUE(compile(code, address, native, wave).empty());
    EXPECT_FALSE(last_terminal_reject_reason(address).empty());
}

constexpr uint32_t kBfeLo0 = 0x93eaff14u, kBfeHi0 = 0x93ebff14u, kBfe1 = 0x00010001u;
constexpr uint32_t kAndLo = 0x876a8114u;   // s_and_b32 vcc_lo, s20, 1
constexpr uint32_t kAndHi = 0x876b8114u;   // s_and_b32 vcc_hi, s20, 1
constexpr uint32_t kAddLo = 0x4a06066au;   // v_add_nc_u32 v3, vcc_lo, v3
constexpr uint32_t kAddHi = 0x4a06066bu;   // v_add_nc_u32 v3, vcc_hi, v3
constexpr uint32_t kSelectVcc = 0x02060280u;   // v_cndmask_b32 v3, 0, v1, vcc
}   // namespace

// The Blood of Dawnwalker 0x268007e000 pc 27: the earlier field extracts retired the lane mask.
TEST(VccHalfScalarStorage, TheLowHalfTakesANumberAfterTheMaskIsGone) {
    every_lane_is(loop({kBfeLo0, kBfe1, kBfeHi0, kBfe1, kAndLo, kAddLo, kAddHi}),
                  Words(kLanes, (0 + 1 + 0 + 1) + (0 + 0 + 1 + 1)), 0x2420000001ull);
}

// 0x268007e500 pc 114 writes the high half.
TEST(VccHalfScalarStorage, TheHighHalfTakesANumberAndTheLowOneKeepsItsOwn) {
    every_lane_is(loop({kBfeLo0, kBfe1, kAndHi, kAddLo, kAddHi}),
                  Words(kLanes, (0 + 0 + 1 + 1) + (0 + 1 + 0 + 1)), 0x2420000002ull);
}

// 0x290005f800 pc 6-8: the mask is still there, and the next compare reads the number.
TEST(VccHalfScalarStorage, ANumberIsReadableWhileTheOtherHalfIsStillAMask) {
    every_lane_is(loop({0x7d8400a8u, kAndLo, kAddLo}), Words(kLanes, 2), 0x2420000003ull);
}

// The lanes of the written half take the number's bits; the others keep the comparison.
TEST(VccHalfScalarStorage, TheMergedLaneViewStaysExact) {
    Words expected(kLanes, 0);
    expected[0] = expected[40] = 1;   // bit 0 of the last s20 & 1, and v0 == 40
    every_lane_is(loop({0x7e020281u, 0x7d8400a8u, kAndLo, kSelectVcc}), expected, 0x2420000004ull);
}

TEST(VccHalfScalarStorage, AMaskReaderDoesNotGetAHalfDefinedMask) {
    // The extracts retired the comparison; VCC_HI was never written again.
    refused(loop({0x7e020281u, 0x7d8400a8u, kBfeLo0, kBfe1, kAndLo, kSelectVcc}), 0x2420000005ull);
}

namespace {
// Find the highest set bit of the wave's mask: s_flbit_i32_b64 vcc_lo, <mask>; 64 - vcc_lo.
Words highest_bit(const Words& mask, uint32_t scan) {
    Words code{0x7e060280u};
    append(code, mask);
    append(code, {scan, 0x81ea6ac0u, 0xbefe04c1u, 0x7e06026au});
    store_and_end(code);
    return code;
}
constexpr uint32_t kCmpxBelow40 = 0x7da800a8u;   // v_cmpx_gt_u32 40, v0
constexpr uint32_t kScanExec = 0xbeea167eu;   // s_flbit_i32_b64 vcc_lo, exec
constexpr uint32_t kScanS14 = 0xbeea160eu;   // s_flbit_i32_b64 vcc_lo, s[14:15]
}   // namespace

// 0x26000d7000 pc 10 and 0x264000b200 pc 97.
TEST(VccHalfScalarStorage, TheHighestActiveLaneIsAScanOfTheExecWords) {
    every_lane_is(highest_bit({kCmpxBelow40}, kScanExec), Words(kLanes, 40), 0x2420000006ull, 64);
}

TEST(VccHalfScalarStorage, ASavedCompareMaskIsScannedTheSameWay) {
    every_lane_is(highest_bit({0xd4c4000eu, 0x000200a8u}, kScanS14), Words(kLanes, 40),
                  0x2420000007ull, 64);
}

// The Blood of Dawnwalker 0x2ac0136500 pc 1198-1204: V_READLANE takes the last lane of VCC, and the
// register that names the lane held half of a mask before.
TEST(VccHalfScalarStorage, TheLastLaneOfVccSelectsAReadlane) {
    const Words body{0xd4c4000eu, 0x00020089u,   // v_cmp_gt_u32 s[14:15], 9, v0
                     0xd5010005u, 0x003a0280u,   // v_cndmask_b32 v5, 0, v1, s[14:15]
                     0x7d8800a8u,   // v_cmp_gt_u32 vcc, 40, v0
                     0xbeea166au,   // s_flbit_i32_b64 vcc_lo, vcc
                     0x818f6abfu,   // s_sub_i32 s15, 63, vcc_lo
                     0xd7600010u, 0x00001f00u,   // v_readlane_b32 s16, v0, s15
                     0x7e060210u};   // v_mov_b32 v3, s16
    every_lane_is(loop(body), Words(kLanes, 39), 0x242000000aull, 64);
    refused(loop(body), 0x242000000bull);
}

// 0x2680195b00 pc 108-112: in Wave32 VCC_HI holds a mask of its own, not the upper half of VCC.
TEST(VccHalfScalarStorage, AWave32MaskInVccHiIsCounted) {
    const Words body{0x7e020294u,   // v_mov_b32 v1, 20
                     0x7d8800f9u, 0x0606eb01u,   // v_cmp_gt_u32_sdwa vcc_hi, v1, v0
                     0x7d880089u,   // v_cmp_gt_u32 vcc_lo, 9, v0
                     0xd7650003u, 0x0001006bu};   // v_mbcnt_lo_u32_b32 v3, vcc_hi, 0
    Words expected(32);
    for (uint32_t lane = 0; lane < 32; ++lane) expected[lane] = std::min(lane, 20u);
    for (const uint32_t native : {0u, 32u}) {
        SCOPED_TRACE(native);
        every_lane_is(loop(body), expected, 0x242000000cull + native, native, 32);
        Words straight = body;
        store_and_end(straight);
        every_lane_is(straight, expected, 0x242000000dull + native, native, 32);
    }
}

// Marvel's Wolverine 0x11d0369e00 pc 320-359: the word counted is a number, not a mask of lanes.
TEST(VccHalfScalarStorage, AWave32NumberIsCountedBitByBit) {
    constexpr uint32_t kNumber = 0x000ff00fu;
    Words expected(32);
    for (uint32_t lane = 0; lane < 32; ++lane)
        expected[lane] = static_cast<uint32_t>(std::popcount(kNumber & ((1u << lane) - 1u)));
    // s_mov_b32 vcc_hi|s5, kNumber; v_cmp_gt_u32 vcc_lo, 9, v0; v_mbcnt_lo_u32_b32 v3, vcc_hi|s5, 0
    const Words vcc_hi{0xbeeb03ffu, kNumber, 0x7d880089u, 0xd7650003u, 0x0001006bu};
    const Words s5{0xbe8503ffu, kNumber, 0x7d880089u, 0xd7650003u, 0x00010005u};
    uint64_t address = 0x2420000040ull;
    for (const Words& body : {vcc_hi, s5})
        for (const uint32_t native : {0u, 32u}) {
            SCOPED_TRACE(testing::Message() << (&body == &s5) << native);
            every_lane_is(loop(body), expected, address++, native, 32);
        }
    // One way leaves the mask of a compare there.
    refused(loop({0x7e020294u, 0x7d8800f9u, 0x0606eb01u,   // v_cmp_gt_u32_sdwa vcc_hi, v1, v0
                  0xbf880002u, 0xbeeb03ffu, kNumber,   // s_cbranch_execz over s_mov_b32 vcc_hi
                  0xd7650003u, 0x0001006bu}),
            address);
}

// The Blood of Dawnwalker 0x2b80aa3000 pc 2708-2756: a buffer word in vcc_lo, or the zero that the
// branch around its load found there.
TEST(VccHalfScalarStorage, AnEmptyWave32VccIsTheNumberZero) {
    uint64_t address = 0x2420000010ull;
    for (const bool any : {false, true}) {
        const uint32_t compare = any ? 0x7d880089u : 0x7d880080u;   // v_cmp_gt_u32 vcc_lo, 9|0, v0
        for (const bool jumps_when_zero : {false, true}) {
            SCOPED_TRACE(testing::Message() << any << jumps_when_zero);
            Words body;
            if (jumps_when_zero)   // compare; vccz read; s_mov_b32 vcc_lo, 5
                body = {compare, 0xbf860001u, 0xbeea0385u};
            else   // s_branch test; five: s_mov_b32 vcc_lo, 5; s_branch read; test: compare; vccnz five
                body = {0xbf820002u, 0xbeea0385u, 0xbf820002u, compare, 0xbf87fffcu};
            body.push_back(0x7e06026au);   // read: v_mov_b32 v3, vcc_lo
            every_lane_is(loop(body), Words(32, any ? 5 : 0), address++, 32, 32);
        }
        // The way on that finds lanes in it still has the mask's bits.
        // s_mov_b32 s5, 7; compare; vccz +1; s_bcnt1_i32_b32 s5, vcc_lo; v_mov_b32 v3, s5
        every_lane_is(loop({0xbe850387u, compare, 0xbf860001u, 0xbe850f6au, 0x7e060205u}),
                      Words(32, any ? 9 : 7), address++, 32, 32);
    }
}

TEST(VccHalfScalarStorage, WithoutTheGuestWaveAsSubgroupTheScanIsRefused) {
    refused(highest_bit({kCmpxBelow40}, kScanExec), 0x2420000008ull);
}

// 0x26000d7000 pc 11-40: `exec & -exec`, computed as two numbers, selects the first active lane.
TEST(VccHalfScalarStorage, APairOfNumbersNarrowsExecAsAMask) {
    Words code{0x7e060280u,   // v3 = 0
               0x7da200a5u,   // v_cmpx_lt_u32 37, v0: lanes 38..63 stay
               0x80907e80u, 0x82917f80u,   // s[16:17] = 0 - exec
               0xbe902410u,   // s_and_saveexec_b64 s[16:17], s[16:17]
               0x7e060287u,   // v3 = 7 on the selected lane only
               0xbefe04c1u};
    store_and_end(code);
    Words expected(kLanes, 0);
    expected[38] = 7;
    every_lane_is(code, expected, 0x2420000009ull, 64);
}

// 0x2b00214800 pc 224-226 asks "did any lane compare true?" of the complete mask; lane 40 is in
// its high word.
TEST(VccHalfScalarStorage, ASixtyFourBitCompareReadsBothWordsOfAMask) {
    for (const auto& [compare, any] : {std::pair{0x7d8400a8u, 1u}, std::pair{0x7d8400c0u, 0u}}) {
        SCOPED_TRACE(any);
        // s_cmp_lg_u64 vcc, 0; s_cselect_b32 s20, 1, 0; v_mov_b32 v3, s20
        Words code{compare, 0xbf13806au, 0x85148081u, 0x7e060214u};
        store_and_end(code);
        every_lane_is(code, Words(kLanes, any), 0x2420000010ull + any, 64);
    }
}

namespace {
// v3 = 0; s[24:25] = exec; before; s20 = 0; head: body; s20 += 16; the lanes with v0 <= s20 leave.
Words leaving_loop(const Words& before, const Words& body) {
    Words code{0x7e060280u, 0xbe98047eu};
    append(code, before);
    code.push_back(0xbe940380u);
    append(code, body);
    append(code, {0x81149014u, 0x7da20014u});   // s_add_i32 s20, s20, 16; v_cmpx_lt_u32 s20, v0
    code.push_back(0xbf890000u | (0xffffu & static_cast<uint32_t>(-int(body.size()) - 3)));
    code.push_back(0xbefe0418u);   // s_mov_b64 exec, s[24:25]
    store_and_end(code);
    return code;
}
constexpr uint32_t kCompareBelow5 = 0x7d880085u;   // v_cmp_gt_u32 vcc, 5, v0
constexpr uint32_t kMovLo = 0x7e06026au;   // v_mov_b32 v3, vcc_lo
Words is_zero() {   // v3 = (vcc == 0), 64 bits
    return {0xbf12806au, 0x85168081u, 0x7e060216u};
}
}   // namespace

// The five lanes that VCC names leave after the first lap. Their bits stay set in the guest's word,
// but a ballot in a later lap of a host loop does not have them: 0 instead of 31. The dispatcher
// keeps the whole wave, so it has the word; the structured loop refuses.
TEST(VccHalfScalarStorage, AMaskFromBeforeTheLanesLeftIsNotCountedByTheOnesThatStay) {
    every_lane_is(leaving_loop({kCompareBelow5}, {kMovLo}), Words(kLanes, 31), 0x2420000020ull, 64);
    every_lane_is(leaving_loop({kCompareBelow5}, is_zero()), Words(kLanes, 0), 0x2420000021ull, 64);
}

// The same loop with the exit between the comparison and the read.
TEST(VccHalfScalarStorage, ACompareIsStaleAsAWordAfterTheExitOfItsLap) {
    // No lane below 5 enters the laps with s20 = 32 and 48, so VCC is zero there.
    Words expected(kLanes, 0);
    for (uint32_t lane = 33; lane < kLanes; ++lane) expected[lane] = 1;
    every_lane_is({0x7e060280u, 0xbe98047eu, 0xbe940380u, kCompareBelow5, 0x7da20014u, 0xbf880005u,
                   0xbf12806au, 0x85168081u, 0x7e060216u, 0x81149014u, 0xbf82fff8u, 0xbefe0418u,
                   0xe0702000u, 0x80020300u, kEnd},
                  expected, 0x2420000022ull, 64);
}

// s_not_b64 vcc, exec sets the bits of the lanes that left, which only the dispatcher can report.
TEST(VccHalfScalarStorage, TheComplementOfExecNamesTheLanesThatLeft) {
    Words expected(kLanes, 0);
    for (uint32_t lane = 0; lane <= 16; ++lane)
        expected[lane] = 1;   // the first lap has every lane
    every_lane_is(leaving_loop({}, {0xbeea087eu, 0xbf12806au, 0x85168081u, 0x7e060216u}), expected,
                  0x2420000023ull, 64);
}

// Read where it is made, a comparison is complete: a lane that left has its EXEC bit clear.
TEST(VccHalfScalarStorage, ACompareIsAWordInItsOwnBlockOfAnyLap) {
    Words expected(kLanes, 0);
    for (uint32_t lane = 0; lane <= 16; ++lane) expected[lane] = 31;   // lap 0: lanes 0-4
    every_lane_is(leaving_loop({}, {kCompareBelow5, kMovLo}), expected, 0x2420000024ull, 64);
}

// A loop that counts laps in s20, with an s_cbranch_execz out of it: each lane that is off leaves
// there alone, although the loop's own condition is the wave's.
TEST(VccHalfScalarStorage, ACountedLoopWithAnExecBreakLosesLanesToo) {
    // vcc_lo = 5; for (s20 = 0; s20 < 3; ++s20) { v3 += vcc_lo; vcc = v0 < 5; v_cmpx 4 < v0; break }
    Words code{0xbeea0385u, 0x7e060280u, 0xbe98047eu, 0xbe940380u, 0xbf098314u,    0xbf850009u,
               0xbf068714u, 0xbf840001u, 0xbe860385u, kAddLo,      kCompareBelow5, 0x7da20084u,
               0xbf880002u, 0x81148114u, 0xbf82fff5u, 0xbefe0418u};
    Words laps = code;
    store_and_end(code);
    // The lanes that stay need 5 + 31; without the bits of lanes 0-4 they would get 5.
    refused(code, 0x2420000040ull, 64);
    laps.push_back(0x7e060214u);   // v3 = s20, the wave's count for every lane
    store_and_end(laps);
    refused(laps, 0x2420000041ull, 64);
}

// The same two rules for a Wave32 program.
TEST(VccHalfScalarStorage, AWave32CompareIsAWordOnlyWhereItIsMade) {
    Words code{0x7e060280u, kCompareBelow5, kMovLo};
    store_and_end(code);
    every_lane_is(code, Words(32, 31), 0x2420000032ull, 32, 32);
    // s_mov_b32 s24, exec_lo; ...; v_cmpx; s_cbranch_execnz; s_mov_b32 exec_lo, s24
    Words left{0x7e060280u, 0xbe98037eu, kCompareBelow5, 0xbe940380u, kMovLo,
               0x81149014u, 0x7da20014u, 0xbf89fffcu,    0xbefe0318u};
    store_and_end(left);
    every_lane_is(left, Words(32, 31), 0x2420000033ull, 32, 32);
}

// One path leaves a mask in the low half and the other a number: a number reader has no word for the
// first path.
TEST(VccHalfScalarStorage, AHalfThatIsAMaskOnOnePathIsNotANumberAfterTheJoin) {
    // v_cmp vcc, 40, v0; if (s20 != 2) s_and_b32 vcc_lo, s20, 5; v_add v3, vcc_lo, v3
    const Words body{0x7d8800a8u, 0xbf068214u, 0xbf850001u, 0x876a8514u, kAddLo};
    refused(loop(body), 0x2420000025ull);
    every_lane_is(loop(body), Words(kLanes, 0u + 1u - 1u + 1u), 0x2420000026ull, 64);
    // The same half as the low word of a 64-bit compare.
    Words pair{0x7d8800a8u, 0x876b8014u, 0xbf068214u, 0xbf850001u, 0x876a8514u};
    append(pair, is_zero());
    refused(loop(pair), 0x2420000034ull, 64);
}

// The number from before the loop, read at the top of each lap; the loop then only compares into VCC.
// From the second lap on the low half is 32 mask bits, not the 5.
TEST(VccHalfScalarStorage, ANumberFromBeforeTheLoopIsGoneAfterItsFirstCompare) {
    Words code{0x7e060280u, 0xbeea0385u, 0xbe940380u};   // v3 = 0; s_mov_b32 vcc_lo, 5; s20 = 0
    append(code, {kAddLo, 0x7d8800a8u, 0x81148114u, 0xbf0a8414u, 0xbf85fffbu});
    store_and_end(code);
    refused(code, 0x2420000028ull);
    every_lane_is(code, Words(kLanes, 5u - 3u), 0x2420000029ull, 64);
    // Written again after the compare, it is a number in every lap: 5, then s20 & 1 = 0, 1, 0.
    every_lane_is({0x7e060280u, 0xbeea0385u, 0xbe940380u, kAddLo, 0x7d8800a8u, kAndLo, 0x81148114u,
                   0xbf0a8414u, 0xbf85fffau, 0xe0702000u, 0x80020300u, kEnd},
                  Words(kLanes, 6), 0x242000002aull);
}

// The lane view does cross the header while a half is a mask before the loop and a number after its
// first lap: only the dword has no value there.
TEST(VccHalfScalarStorage, AMaskReaderAtTheHeaderNeedsNoDword) {
    // v3 = v3 << 1 | vcc[lane]; vcc_lo = s20 & 1
    const Words body{0x02040280u, 0x34060681u, 0x38060503u, kAndLo};
    Words code{0x7e060280u, 0x7e020281u, 0x7d8800a8u, 0xbe940380u};
    append(code, body);
    append(code, {0x81148114u, 0xbf0a8414u, 0xbf85fff9u});
    store_and_end(code);
    Words expected(kLanes, 0);
    for (uint32_t lane = 0; lane < 40; ++lane) expected[lane] = lane < 32 ? 8 : 15;
    expected[0] = 10;
    every_lane_is(code, expected, 0x242000002bull);
}

// s14 is half of a mask in the first lap and a number afterwards. Without the guest wave as the host
// subgroup its first word is unknown, so s14 & 7 is no lane mask.
TEST(VccHalfScalarStorage, AnInventedWordMakesNoLaneMask) {
    const Words code{0x7e060280u, 0x7e020281u, 0xd4c4000eu, 0x000200a8u, 0xbe940380u, 0x7d8800a8u,
                     0x876a870eu, 0x34060681u, 0x02040280u, 0x4a060702u, 0x810e8114u, 0x81148114u,
                     0xbf0a8414u, 0xbf85fff7u, 0xe0702000u, 0x80020300u, kEnd};
    refused(code, 0x242000002cull);
    Words expected(kLanes, 0);
    expected[0] = 13, expected[1] = 11, expected[2] = 8;
    for (uint32_t lane = 32; lane < 40; ++lane) expected[lane] = 15;
    every_lane_is(code, expected, 0x242000002dull, 64);
}

// Crossing forward branches go through the dispatcher: one path writes a number over the mask.
TEST(VccHalfScalarStorage, TheDispatcherKeepsTheWrittenHalfAsANumber) {
    Words code{0x7e060280u, 0x7e020281u, 0xbe8c0380u, 0xbe8d0381u, 0xbe940383u, 0x7d8800a8u,
               0xbf06800cu, 0xbf850002u, 0xbf06800du, 0xbf850003u, kAndLo,      0xbf06810du,
               0xbf850002u, 0x4a0606ffu, 0x00000100u, kMovLo};
    store_and_end(code);
    every_lane_is(code, Words(kLanes, 1), 0x242000002eull);
    every_lane_is(code, Words(kLanes, 1), 0x242000002full, 64);
    code[15] = 0x7e06026bu;   // v_mov_b32 v3, vcc_hi: still 32 mask bits
    refused(code, 0x2420000030ull);
}

// The leaving loop behind the dispatcher: a wave branches there as one, so no lane is ever absent.
TEST(VccHalfScalarStorage, NoLaneLeavesTheDispatcherBeforeItsWave) {
    every_lane_is({0x7e060280u,    0x7e020281u, 0xbe8c0380u, 0xbe8d0381u, 0xbe940383u, 0xbe98047eu,
                   kCompareBelow5, 0xbf06800cu, 0xbf850002u, 0xbf06800du, 0xbf850002u, 0xbf06810du,
                   0xbf850002u,    0x4a0606ffu, 0x00000100u, 0xbe940380u, kMovLo,      0x81149014u,
                   0x7da20014u,    0xbf89fffcu, 0xbefe0418u, 0xe0702000u, 0x80020300u, kEnd},
                  Words(kLanes, 31), 0x2420000031ull, 64);
}

// v_mul_i32_i24 v3, v0, v1 as VOP3: the same arithmetic as the VOP2 form.
TEST(VccHalfScalarStorage, TheSignedMul24HasItsLongForm) {
    Words code{0x7e0202ffu, 0x00ffffffu, 0xd5090003u, 0x00020300u};
    store_and_end(code);
    Words expected(kLanes);
    for (uint32_t lane = 0; lane < kLanes; ++lane) expected[lane] = 0u - lane;
    every_lane_is(code, expected, 0x2420000027ull);
}

// The Blood of Dawnwalker 0x2b0012c000 pc 49-78: a loop counts the lanes of its comparisons in a
// register that is half of a saved EXEC later. Behind it one path has a number in s8 and a descriptor
// word in s9, and the other a mask in both. Nothing reads the pair after that, and it has no form there.
TEST(VccHalfScalarStorage, ALoopCountsTheLanesOfItsOwnComparison) {
    Words code{0x7e060280u, 0xbe940380u, 0xbe9b0380u};   // v3, s20 and s27 = 0
    const Words body{
        0xbe98047eu, 0x7da800a8u,   // s_mov_b64 s[24:25], exec; v_cmpx_gt_u32 40, v0
        0x7e040300u,   // v_mov_b32 v2, v0
        0x7d8a04f9u, 0x06869014u,   // v_cmp_ne_u32_sdwa s[16:17], s20, v2
        0xbeea2410u, 0xbf880001u,   // s_and_saveexec_b64 vcc, s[16:17]; s_cbranch_execz +1
        0x4a08061bu, 0xbefe0418u,   // v_add_nc_u32 v4, s27, v3; s_mov_b64 exec, s[24:25]
        0xbe960f10u, 0x8117161bu,   // s_bcnt1_i32_b32 s22, s16; s_add_i32 s23, s27, s22
        0xbe960f11u, 0x811b1617u,   // s_bcnt1_i32_b32 s22, s17; s_add_i32 s27, s23, s22
        0x81148114u, 0xbf0a8414u,   // s20 += 1; s_cmp_lt_u32 s20, 4
    };
    append(code, body);
    code.push_back(0xbf850000u | (0xffffu & static_cast<uint32_t>(-int(body.size()) - 1)));
    append(code, {0x7e06021bu, 0xe0702000u, 0x80020300u,   // v3 = s27; store it
                  0xbe9a047eu, 0xbf0a8316u, 0xbf850003u,   // s[26:27] = exec; branch on s22 < 3
                  0x87089f14u, 0x4a060608u, 0xbf820004u,   // s8 = s20 & 31; v3 += s8; branch +4
                  0x7d8600f9u, 0x06868814u,   // v_cmp_le_u32_sdwa s[8:9], s20, v0
                  0xd5010003u, 0x00220700u,   // v_cndmask_b32 v3, v0, v3, s[8:9]
                  0xbefe041au, 0x7e060280u, kEnd});   // exec = s[26:27]
    every_lane_is(code, Words(kLanes, 4 * 39), 0x2420000030ull, kLanes, kLanes, true);
}

// Found in review. One path has s[4:5] as a mask, the other a number in s4 and the high half of an
// older mask in s5, which no variable holds. It must not come back as a zero, which stands for a register
// that was never loaded (s30).
TEST(VccHalfScalarStorage, AHalfThatWasAMaskIsNotAnUnloadedRegister) {
    Words code{0x7e060280u, 0xbe940380u, 0xbe9b0380u};   // v3, s20 and s27 = 0
    const Words body{
        0xbe98047eu, 0x7da800a8u,   // s_mov_b64 s[24:25], exec; v_cmpx_gt_u32 40, v0
        0x7e040300u,   // v_mov_b32 v2, v0
        0x7d8a04f9u, 0x06869014u,   // v_cmp_ne_u32_sdwa s[16:17], s20, v2
        0xbeea2410u, 0xbf880001u,   // s_and_saveexec_b64 vcc, s[16:17]; s_cbranch_execz +1
        0x4a08061bu, 0xbefe0418u,   // v_add_nc_u32 v4, s27, v3; s_mov_b64 exec, s[24:25]
        0xbe960f10u, 0x8117161bu,   // s_bcnt1_i32_b32 s22, s16; s_add_i32 s23, s27, s22
        0xbe960f11u, 0x811b1617u,   // s_bcnt1_i32_b32 s22, s17; s_add_i32 s27, s23, s22
        0x81148114u, 0xbf0a8414u,   // s20 += 1; s_cmp_lt_u32 s20, 4
    };
    append(code, body);
    code.push_back(0xbf850000u | (0xffffu & static_cast<uint32_t>(-int(body.size()) - 1)));
    append(code, {0x7e06021bu, 0x7d8600f9u, 0x06868414u, 0xbf0aff16u, 0x00000041u, 0xbf840001u,
                  0xbe840385u, 0xbf0aff16u, 0x00000042u, 0xbf850002u, 0x7d8600f9u, 0x06868414u,
                  0x7e0a021eu, 0xd5010003u, 0x00120680u, 0xe0702000u, 0x80020300u});
    code.push_back(kEnd);
    // v3 is 156 in the lanes of s[4:5], whose low word is 5 and whose high word is all ones, else 0.
    Words expected(kLanes, 0);
    for (uint32_t lane = 0; lane < kLanes; ++lane)
        if (lane == 0 || lane == 2 || lane >= 32) expected[lane] = 4 * 39;
    every_lane_is(code, expected, 0x2420000031ull, kLanes, kLanes, true);
}
