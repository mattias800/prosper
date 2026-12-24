// The shape of a deferred-shading tile program (#4808): a mask is saved, a first arm runs a counted
// loop around a V_CMPX loop for some of its lanes, and the lanes it left out then read, under
// saved & ~EXEC, what was written before it. llvm-mc gfx1030, wavefrontsize64:
//
//       v_cmpx_gt_u32 48, v0 ; v_add_nc_u32 v13, 5, v0 ; v_mov_b32 v14, 0
//       buffer_atomic_or v14, v0, s[4:7], 0 idxen glc     v14 = in[lane], a root no contract names
//       s_mov_b64 s[24:25], exec ; v_cmpx_gt_u32 20, v0 ; s_cbranch_execz else
//       s_mov_b32 s26, 0
//   o1: v_mul_u32_u24 v4, 3, v13 ; v_mov_b32 v21, 0 ; s_mov_b32 s30, 0 ; s_mov_b64 s[28:29], exec
//   i1: v_cmpx_gt_u32 v0, v21 ; v_cmpx_lt_u32 s30, 10 ; s_cbranch_execz x1
//       buffer_load_dword v25, v21, s[4:7], 0 idxen ; v_add_nc_u32 v4, v4, v25
//       s_add_i32 s30, s30, 1 ; v_add_nc_u32 v21, 6, v21 ; s_branch i1
//   x1: s_mov_b64 exec, s[28:29] ; buffer_store_dword v4, v0, s[8:11], 0 idxen
//       s_add_i32 s26, s26, 1 ; s_cmp_lt_i32 s26, 2 ; s_cbranch_scc1 o1
// else: s_andn2_b64 exec, s[24:25], exec ; s_cbranch_execz end
//       v_mul_u32_u24 v4, 3, v13 ; v_cmpx_gt_u32 135, v4 ; s_cbranch_execz end ; s_mov_b32 s26, 0
//   o2: v_mul_u32_u24 v4, 5, v13 ; v_xor_b32 v22, v4, v14 ; (as o1)
//   i2: v_cmpx_gt_u32 v13, v21 ; v_cmpx_lt_u32 s30, 6 ; (as i1, into v22)
//   x2: s_mov_b64 exec, s[28:29] ; buffer_store_dword v22, v0, s[8:11], 0 idxen ; (as x1)
//  end: s_mov_b64 exec, -1 ; s_barrier ; s_endpgm       the barrier keeps it out of the dispatcher
#pragma once
#include "fixtures/arbitrary_placeholder.hpp"

#include <cstdint>
#include <vector>

namespace prosper::test::two_arm_reads {
using Words = std::vector<uint32_t>;

inline Words program() {
    return {
        0x7da800b0u, 0x4a1a0085u, 0x7e1c0280u, 0xe0e86000u, 0x80010e00u, 0xbf8c3f70u, 0xbe98047eu,
        0x7da80094u, 0xbf880016u, 0xbe9a0380u, 0x16081a83u, 0x7e2a0280u, 0xbe9e0380u, 0xbe9c047eu,
        0x7da82b00u, 0x7da314f9u, 0x8686001eu, 0xbf880007u, 0xe0302000u, 0x80011915u, 0xbf8c3f70u,
        0x4a083304u, 0x811e811eu, 0x4a2a2a86u, 0xbf82fff5u, 0xbefe041cu, 0xe0702000u, 0x80020400u,
        0x811a811au, 0xbf04821au, 0xbf85ffebu, 0x8afe7e18u, 0xbf88001bu, 0x16081a83u, 0x7da808ffu,
        0x00000087u, 0xbf880017u, 0xbe9a0380u, 0x16081a85u, 0x3a2c1d04u, 0x7e2a0280u, 0xbe9e0380u,
        0xbe9c047eu, 0x7da82b0du, 0x7da30cf9u, 0x8686001eu, 0xbf880007u, 0xe0302000u, 0x80011915u,
        0xbf8c3f70u, 0x4a2c3316u, 0x811e811eu, 0x4a2a2a86u, 0xbf82fff5u, 0xbefe041cu, 0xe0702000u,
        0x80021600u, 0x811a811au, 0xbf04821au, 0xbf85ffeau, 0xbefe04c1u, 0xbf8a0000u, 0xbf810000u,
    };
}
// v_writelane_b32 v14, s26, 3 behind the first arm's loop, and at the end of the second one's: the
// emitter keeps the lane and drops v14.
inline Words lane_write_in_arm() {
    return {
        0x7da800b0u, 0x4a1a0085u, 0x7e1c0280u, 0xe0e86000u, 0x80010e00u, 0xbf8c3f70u, 0xbe98047eu,
        0x7da80094u, 0xbf880018u, 0xbe9a0380u, 0x16081a83u, 0x7e2a0280u, 0xbe9e0380u, 0xbe9c047eu,
        0x7da82b00u, 0x7da314f9u, 0x8686001eu, 0xbf880007u, 0xe0302000u, 0x80011915u, 0xbf8c3f70u,
        0x4a083304u, 0x811e811eu, 0x4a2a2a86u, 0xbf82fff5u, 0xbefe041cu, 0xe0702000u, 0x80020400u,
        0x811a811au, 0xbf04821au, 0xbf85ffebu, 0xd761000eu, 0x0001061au, 0x8afe7e18u, 0xbf88001bu,
        0x16081a83u, 0x7da808ffu, 0x00000087u, 0xbf880017u, 0xbe9a0380u, 0x16081a85u, 0x3a2c1d04u,
        0x7e2a0280u, 0xbe9e0380u, 0xbe9c047eu, 0x7da82b0du, 0x7da30cf9u, 0x8686001eu, 0xbf880007u,
        0xe0302000u, 0x80011915u, 0xbf8c3f70u, 0x4a2c3316u, 0x811e811eu, 0x4a2a2a86u, 0xbf82fff5u,
        0xbefe041cu, 0xe0702000u, 0x80021600u, 0x811a811au, 0xbf04821au, 0xbf85ffeau, 0xbefe04c1u,
        0xbf8a0000u, 0xbf810000u,
    };
}
inline Words lane_write_in_loop() {
    return {
        0x7da800b0u, 0x4a1a0085u, 0x7e1c0280u, 0xe0e86000u, 0x80010e00u, 0xbf8c3f70u, 0xbe98047eu,
        0x7da80094u, 0xbf880016u, 0xbe9a0380u, 0x16081a83u, 0x7e2a0280u, 0xbe9e0380u, 0xbe9c047eu,
        0x7da82b00u, 0x7da314f9u, 0x8686001eu, 0xbf880007u, 0xe0302000u, 0x80011915u, 0xbf8c3f70u,
        0x4a083304u, 0x811e811eu, 0x4a2a2a86u, 0xbf82fff5u, 0xbefe041cu, 0xe0702000u, 0x80020400u,
        0x811a811au, 0xbf04821au, 0xbf85ffebu, 0x8afe7e18u, 0xbf88001du, 0x16081a83u, 0x7da808ffu,
        0x00000087u, 0xbf880019u, 0xbe9a0380u, 0x16081a85u, 0x3a2c1d04u, 0x7e2a0280u, 0xbe9e0380u,
        0xbe9c047eu, 0x7da82b0du, 0x7da30cf9u, 0x8686001eu, 0xbf880007u, 0xe0302000u, 0x80011915u,
        0xbf8c3f70u, 0x4a2c3316u, 0x811e811eu, 0x4a2a2a86u, 0xbf82fff5u, 0xbefe041cu, 0xe0702000u,
        0x80021600u, 0xd761000eu, 0x0001061au, 0x811a811au, 0xbf04821au, 0xbf85ffe8u, 0xbefe04c1u,
        0xbf8a0000u, 0xbf810000u,
    };
}

// v_readfirstlane_b32 s20, v13 ; v_add_nc_u32 v14, s20, v14 before the mask is saved: every lane adds
// the 5 of lane 0, not its own lane + 5.
inline Words first_lane_added() {
    return {0x7da800b0u, 0x4a1a0085u, 0x7e1c0280u, 0xe0e86000u, 0x80010e00u, 0xbf8c3f70u,
            0x7e28050du, 0x4a1c1c14u, 0xbe98047eu, 0x7da80094u, 0xbf880016u, 0xbe9a0380u,
            0x16081a83u, 0x7e2a0280u, 0xbe9e0380u, 0xbe9c047eu, 0x7da82b00u, 0x7da314f9u,
            0x8686001eu, 0xbf880007u, 0xe0302000u, 0x80011915u, 0xbf8c3f70u, 0x4a083304u,
            0x811e811eu, 0x4a2a2a86u, 0xbf82fff5u, 0xbefe041cu, 0xe0702000u, 0x80020400u,
            0x811a811au, 0xbf04821au, 0xbf85ffebu, 0x8afe7e18u, 0xbf88001bu, 0x16081a83u,
            0x7da808ffu, 0x00000087u, 0xbf880017u, 0xbe9a0380u, 0x16081a85u, 0x3a2c1d04u,
            0x7e2a0280u, 0xbe9e0380u, 0xbe9c047eu, 0x7da82b0du, 0x7da30cf9u, 0x8686001eu,
            0xbf880007u, 0xe0302000u, 0x80011915u, 0xbf8c3f70u, 0x4a2c3316u, 0x811e811eu,
            0x4a2a2a86u, 0xbf82fff5u, 0xbefe041cu, 0xe0702000u, 0x80021600u, 0x811a811au,
            0xbf04821au, 0xbf85ffeau, 0xbefe04c1u, 0xbf8a0000u, 0xbf810000u};
}

// The second arm adds VCC_LO to v22 at the top of its loop and writes it anew at the end, from a
// counter the loop carries. Where the emitter keeps only the lane
// mask of that s_bfe_u64 and drops the dword, the next pass would add zero:
//       s_mov_b32 s20, 10 ; s_mov_b32 s21, 0 ; s_mov_b32 vcc_lo, 3
//   o2: v_mul_u32_u24 v4, 5, v13 ; v_xor_b32 v22, v4, v14 ; v_add_nc_u32 v22, vcc_lo, v22 ; ...
//   x2: s_mov_b64 exec, s[28:29] ; buffer_store_dword v22, v0, s[8:11], 0 idxen
//       s_bfe_u64 vcc, s[20:21], 0x40000 ; s_add_i32 s20, s20, 1 ; (as x1)
inline Words vcc_dword_carried() {
    return {
        0x7da800b0u, 0x4a1a0085u, 0x7e1c0280u, 0xe0e86000u, 0x80010e00u, 0xbf8c3f70u, 0xbe98047eu,
        0x7da80094u, 0xbf880016u, 0xbe9a0380u, 0x16081a83u, 0x7e2a0280u, 0xbe9e0380u, 0xbe9c047eu,
        0x7da82b00u, 0x7da314f9u, 0x8686001eu, 0xbf880007u, 0xe0302000u, 0x80011915u, 0xbf8c3f70u,
        0x4a083304u, 0x811e811eu, 0x4a2a2a86u, 0xbf82fff5u, 0xbefe041cu, 0xe0702000u, 0x80020400u,
        0x811a811au, 0xbf04821au, 0xbf85ffebu, 0x8afe7e18u, 0xbf880022u, 0x16081a83u, 0x7da808ffu,
        0x00000087u, 0xbf88001eu, 0xbe9a0380u, 0xbe94038au, 0xbe950380u, 0xbeea0383u, 0x16081a85u,
        0x3a2c1d04u, 0x4a2c2c6au, 0x7e2a0280u, 0xbe9e0380u, 0xbe9c047eu, 0x7da82b0du, 0x7da30cf9u,
        0x8686001eu, 0xbf880007u, 0xe0302000u, 0x80011915u, 0xbf8c3f70u, 0x4a2c3316u, 0x811e811eu,
        0x4a2a2a86u, 0xbf82fff5u, 0xbefe041cu, 0xe0702000u, 0x80021600u, 0x94eaff14u, 0x00040000u,
        0x81148114u, 0x811a811au, 0xbf04821au, 0xbf85ffe6u, 0xbefe04c1u, 0xbf8a0000u, 0xbf810000u};
}

// Behind a compare of a word the launch never loaded, which is what makes the compiler try again:
//       v_mov_b32 v7, s60 ; v_cmp_eq_u32 vcc, v7, v7 ; v_cndmask_b32 v8, 0, v7, vcc
inline Words behind_unloaded_compare(Words code) {
    const Words start{0x7e0e023cu, 0x7d840f07u, 0x02100e80u};
    code.insert(code.begin(), start.begin(), start.end());
    return code;
}

inline auto resources(uint64_t input_address = 0, uint64_t output_address = 0) {
    auto result = arbitrary_placeholder::table(output_address);
    auto input = result.resources.front();
    input.binding = 2;
    input.sgpr_base = 4;
    input.gpu_addr = input_address;
    result.resources.push_back(input);
    return result;
}
inline Words input(uint32_t seed) {
    Words values(64);
    for (uint32_t i = 0; i < 64; ++i) values[i] = (i + 1) * 0x01000193u ^ seed;
    return values;
}
// Computed lane by lane from the listing above, not from a run.
inline Words expected(const Words& in, uint32_t added = 0) {
    Words out(64, 0xdeadbeefu);
    for (uint32_t lane = 0; lane < 20; ++lane) {
        out[lane] = 3 * (lane + 5);
        for (uint32_t k = 0, trip = 0; k < lane && trip < 10; k += 6, ++trip) out[lane] += in[k];
    }
    for (uint32_t lane = 20; lane < 40; ++lane) {
        out[lane] = (5 * (lane + 5)) ^ (in[lane] + added);
        for (uint32_t k = 0, trip = 0; k < lane + 5 && trip < 6; k += 6, ++trip) out[lane] += in[k];
    }
    return out;
}
}   // namespace prosper::test::two_arm_reads
