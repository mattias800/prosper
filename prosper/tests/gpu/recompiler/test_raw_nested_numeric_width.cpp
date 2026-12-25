// The nested raw loads a graphics draw must supply depend on the launch width: a compare writes one
// mask word in a 32-lane wave and two in a 64-lane wave.
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using namespace prosper::gpu;

TEST(RawNestedNumericWidth, ACompareOverBothLoadedWordsEndsThemOnlyInA64LaneWave) {
    // clang-format off: one line per instruction
    const std::vector<uint32_t> code = {
        0xf4040100u, 0xfa000000u,   // pc0 s_load_dwordx2 s[4:5], s[0:1]
        0xf4080202u, 0xfa000000u,   // pc2 s_load_dwordx4 s[8:11], s[4:5]
        0xf4200504u, 0xfa000000u,   // pc4 s_buffer_load_dword s20, s[8:11]: a V#, not data
        0xd4c1000au, 0x00020300u,   // pc6 v_cmp_lt_u32 s[10:11], v0, v1
        0x7e04020bu,                // pc8 v_mov_b32 v2, s11
        0xbf810000u,
    };
    // clang-format on
    std::vector<Rdna2Inst> ins;
    ASSERT_EQ(rdna2_walk(code.data(), code.size(), ins), code.size());
    EXPECT_TRUE(rdna2_raw_nested_numeric_loads(ins, WaveWidth::Wave64).empty());
    EXPECT_EQ(rdna2_raw_nested_numeric_loads(ins), std::vector<uint32_t>{2u})
        << "s11 is still the loaded word after a 32-lane compare";
}

TEST(RawNestedNumericWidth, AMaskOperandReadsOneWordOnlyInA32LaneWave) {
    // Astro Bot's lens sprites: s0 and s1 hold two 32-lane masks beside the rest of a V#.
    // clang-format off: one line per instruction
    const std::vector<uint32_t> code = {
        0xf4080202u, 0xfa000000u,   // pc0 s_load_dwordx4 s[8:11], s[4:5]
        0xf4200504u, 0xfa000000u,   // pc2 s_buffer_load_dword s20, s[8:11]
        0x87fe1e7eu,                // pc4 s_and_b64 exec, exec, s[30:31]
        0xd4c10009u, 0x00020300u,   // pc5 v_cmp_lt_u32 s9, v0, v1
        0xd5286a2au, 0x00265a80u,   // pc7 v_add_co_ci_u32 v42, vcc, 0, v45, s9
        0x7daa5480u,                // pc9 v_cmpx_ne_u32 0, v42
        0xbf880001u,                // pc10 s_cbranch_execz: the carry decides a branch
        0x7e02032au,                // pc11 v_mov_b32 v1, v42
        0xbf810000u,
    };
    // clang-format on
    std::vector<Rdna2Inst> ins;
    ASSERT_EQ(rdna2_walk(code.data(), code.size(), ins), code.size());
    EXPECT_TRUE(rdna2_raw_wide_data_loads(ins, WaveWidth::Wave32).empty());
    EXPECT_EQ(rdna2_raw_wide_data_loads(ins), std::vector<uint32_t>{0u})
        << "a 64-lane carry would read s10 too";
}
