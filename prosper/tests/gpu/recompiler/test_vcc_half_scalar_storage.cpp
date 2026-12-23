// Each 32-bit half of VCC is a word a compiler also uses as an ordinary scalar register (#2420).
// A write with number sources leaves a number there, whatever the other half holds: every scalar
// reader takes it, and a mask reader is refused while VCC has no complete lane view. The loops
// matter: a value from another block is what no same-block proof covers.
#include "bpermute_spirv_oracle.hpp"
#include "fixtures/checked_compute_launch.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"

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

Words compile(const Words& code, uint64_t address, uint32_t native = 0) {
    const auto resources = output_buffer();
    ComputeShaderConfig config;
    config.native_subgroup_size = native;
    config.wave_size = kLanes;
    config.local_x = kLanes;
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

void every_lane_is(const Words& code, const Words& expected, uint64_t address,
                   uint32_t native = 0) {
    const auto module = compile(code, address, native);
    ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(address);
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = native;
    const auto values = vm.run(kLanes, Words(kLanes, 0xdeadbeefu));
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    ASSERT_EQ(values.size(), expected.size());
    for (size_t lane = 0; lane < expected.size(); ++lane)
        EXPECT_EQ(values[lane], expected[lane]) << "lane=" << lane;
}

void refused(const Words& code, uint64_t address, uint32_t native = 0) {
    EXPECT_TRUE(compile(code, address, native).empty());
    EXPECT_FALSE(last_terminal_reject_reason(address).empty());
}

constexpr uint32_t kBfeLo0 = 0x93eaff14u, kBfeHi0 = 0x93ebff14u, kBfe1 = 0x00010001u;
constexpr uint32_t kAndLo = 0x876a8114u;       // s_and_b32 vcc_lo, s20, 1
constexpr uint32_t kAndHi = 0x876b8114u;       // s_and_b32 vcc_hi, s20, 1
constexpr uint32_t kAddLo = 0x4a06066au;       // v_add_nc_u32 v3, vcc_lo, v3
constexpr uint32_t kAddHi = 0x4a06066bu;       // v_add_nc_u32 v3, vcc_hi, v3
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
constexpr uint32_t kScanExec = 0xbeea167eu;      // s_flbit_i32_b64 vcc_lo, exec
constexpr uint32_t kScanS14 = 0xbeea160eu;       // s_flbit_i32_b64 vcc_lo, s[14:15]
}   // namespace

// 0x26000d7000 pc 10 and 0x264000b200 pc 97.
TEST(VccHalfScalarStorage, TheHighestActiveLaneIsAScanOfTheExecWords) {
    every_lane_is(highest_bit({kCmpxBelow40}, kScanExec), Words(kLanes, 40), 0x2420000006ull, 64);
}

TEST(VccHalfScalarStorage, ASavedCompareMaskIsScannedTheSameWay) {
    every_lane_is(highest_bit({0xd4c4000eu, 0x000200a8u}, kScanS14), Words(kLanes, 40),
                  0x2420000007ull, 64);
}

TEST(VccHalfScalarStorage, WithoutTheGuestWaveAsSubgroupTheScanIsRefused) {
    refused(highest_bit({kCmpxBelow40}, kScanExec), 0x2420000008ull);
}

// 0x26000d7000 pc 11-40: `exec & -exec`, computed as two numbers, selects the first active lane.
TEST(VccHalfScalarStorage, APairOfNumbersNarrowsExecAsAMask) {
    Words code{0x7e060280u,               // v3 = 0
               0x7da200a5u,               // v_cmpx_lt_u32 37, v0: lanes 38..63 stay
               0x80907e80u, 0x82917f80u,  // s[16:17] = 0 - exec
               0xbe902410u,               // s_and_saveexec_b64 s[16:17], s[16:17]
               0x7e060287u,               // v3 = 7 on the selected lane only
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
