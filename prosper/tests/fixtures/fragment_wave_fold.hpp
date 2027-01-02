#pragma once
// A pixel program that takes WaveActiveMin the way the guest compiler writes it, as assembled by LLVM
// for gfx1030: colour = min(x >= from ? value : none) / 8, over the lanes of the wave. And the other
// forms of it that games have.
#include <cstddef>
#include <cstdint>
#include <vector>
namespace prosper::test::fragment_wave_fold {
using Words = std::vector<uint32_t>;
inline constexpr size_t kMaskWrite = 3, kFold = 4, kFirstMin = 7, kSwap = 15, kRestore = 18,
                        kReadlane = 19, kMin = 23;
// `value`: v_cvt_u32_f32 v1, v0 (the pixel's x), or another write of v1.
inline Words program(uint32_t from = 0, uint32_t value = 0x7e020f00u) {
    return {
        0x7e0c0f00u,   // v_cvt_u32_f32 v6, v0
        value,
        0x7d860c80u + from,   // v_cmp_le_u32 vcc, from, v6
        0x87846a7eu,   // s_and_b64 s[4:5], exec, vcc
        0xbe86287eu,   // s_orn2_saveexec_b64 s[6:7], exec
        0xd5010002u,
        0x001202c1u,   // v_cndmask_b32_e64 v2, -1, v1, s[4:5]
        0x260404fau,
        0xff011102u,   // v_min_u32_dpp v2, v2, v2 row_shr:1
        0x260404fau,
        0xff011202u,
        0x260404fau,
        0xff011402u,
        0x260404fau,
        0xff011802u,
        0xd7781003u,
        0x03058302u,   // v_permlanex16_b32 v3, v2, -1, -1, BOUND_CTRL
        0x26040702u,   // v_min_u32 v2, v2, v3
        0xbefe0406u,   // s_mov_b64 exec, s[6:7]
        0xd7600008u,
        0x00013f02u,   // v_readlane_b32 s8, v2, 31
        0xd7600009u,
        0x00017f02u,   // v_readlane_b32 s9, v2, 63
        0x83880908u,   // s_min_u32 s8, s8, s9
        0x7e080c08u,   // v_cvt_f32_u32 v4, s8
        0x100808ffu,
        0x3e000000u,   // v_mul_f32 v4, 0.125, v4
        0x7e0a02f2u,   // v_mov_b32 v5, 1.0
        0xf800180fu,
        0x05040404u,
        0xbf810000u,
    };
}
// Over all lanes that are on: the fold chooses them by the EXEC it saves, in VCC (Sifu).
inline Words over_exec(uint32_t value = 0x7e020f00u) {
    Words code = program(0, value);
    code[kMaskWrite] = 0xbf800000u;
    code[kFold] = 0xbeea287eu;   // s_orn2_saveexec_b64 vcc, exec
    code[kFold + 1] = 0x020402c1u;   // v_cndmask_b32_e32 v2, -1, v1, vcc
    code[kFold + 2] = 0xbf800000u;
    code[kRestore] = 0xbefe046au;   // s_mov_b64 exec, vcc
    return code;
}
// The bits of any lane (Demon's Souls).
inline Words bits_or(uint32_t from = 0, uint32_t value = 0x7e020f00u) {
    Words code = program(from, value);
    for (uint32_t& word : code)
        if ((word & 0xfe000000u) == 0x26000000u)
            word = word - 0x26000000u + 0x38000000u;   // v_or_b32
    code[kFold + 2] = 0x00120280u;   // 0 for the lanes that are off
    code[kMin] = 0x88080908u;   // s_or_b32
    return code;
}
// A wave of 32, with other work among the steps (Onimusha).
inline Words wave32(uint32_t from = 0, uint32_t value = 0x7e020f00u) {
    return {
        0x7e0c0f00u,   // v_cvt_u32_f32 v6, v0
        value,
        0x7d860c80u + from,   // v_cmp_le_u32 vcc_lo, from, v6
        0x87046a7eu,   // s_and_b32 s4, exec_lo, vcc_lo
        0x7e0e0280u,   // v_mov_b32 v7, 0
        0xbeea407eu,   // s_orn2_saveexec_b32 vcc_lo, exec_lo
        0xd5010002u,
        0x001202c1u,   // v_cndmask_b32_e64 v2, -1, v1, s4
        0x260404fau,
        0xff011102u,
        0x260404fau,
        0xff011202u,
        0x260404fau,
        0xff011402u,
        0x260404fau,
        0xff011802u,
        0xbefe036au,   // s_mov_b32 exec_lo, vcc_lo
        0x7e100280u,   // v_mov_b32 v8, 0
        0xd7600004u,
        0x00011f02u,   // v_readlane_b32 s4, v2, 15, over the mask
        0xd7600005u,
        0x00013f02u,   // v_readlane_b32 s5, v2, 31
        0x7e120280u,   // v_mov_b32 v9, 0
        0x83980504u,   // s_min_u32 s24, s4, s5
        0x7e080c18u,   // v_cvt_f32_u32 v4, s24
        0x100808ffu,
        0x3e000000u,   // v_mul_f32 v4, 0.125, v4
        0x7e0a02f2u,   // v_mov_b32 v5, 1.0
        0xf800180fu,
        0x05040404u,
        0xbf810000u,
    };
}
}   // namespace prosper::test::fragment_wave_fold
