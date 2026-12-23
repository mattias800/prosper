// A program whose verdict depends on who answers DispatchValidity: the plan's relay marks lose a
// value that passes through VCC read as data, the validity analysis does not.
#pragma once
#include <cstdint>
#include <vector>

namespace prosper::test::dispatch_validity {
using Words = std::vector<uint32_t>;

// Two sides that meet in a third block: no structured form, so the dispatcher takes the program.
// Then v1 is stored by lane.
inline void append_dispatched_output(Words& words) {
    const Words suffix{
        0x7e040280u, 0x7c020100u, 0xbf860001u, 0x7e040281u, 0x7d840100u, 0xbf870001u,
        0xbf82fffdu, 0x7e040d02u, 0xe0702000u, 0x80020100u,   // buffer_store_dword v1, v0, s[8:11] idxen
        0xbf810000u,
    };
    words.insert(words.end(), suffix.begin(), suffix.end());
}

// v1 = 14 in the lanes below 32 and 22 in the others.
inline Words value_through_vcc() {
    Words out{
        0x7e020296u,   // v_mov_b32 v1, 22
        0xbe98047eu,   // s_mov_b64 s[24:25], exec
        0xd4c1006au,
        0x100u | (0xa0u << 9u),   // v_cmp_lt_u32 vcc, v0, 32
        0xbe9a246au,   // s_and_saveexec_b64 s[26:27], vcc
        0xbf88000au,   // s_cbranch_execz to the restore
        0xb06a0007u,   // s_movk_i32 vcc_lo, 7
        0x7e0a026au,   // v_mov_b32 v5, vcc_lo
        0x7e180505u,   // v_readfirstlane_b32 s12, v5
        0xbf820000u,   // the next block: the facts cross an edge
        0x4a0c0a0cu,   // v_add_nc_u32 v6, s12, v5
        0x7d840c8eu,   // v_cmp_eq_u32 vcc, 14, v6
        0xbf820000u,
        0xd1010001u,
        0x96u | ((0x100u + 6u) << 9u) | (106u << 18u),   // v1 = vcc ? v6 : 22
        0xbf820000u,
        0xbefe0418u,   // s_mov_b64 exec, s[24:25]
    };
    append_dispatched_output(out);
    return out;
}

inline Words expected() {
    Words out(64, 22);
    for (int lane = 0; lane < 32; ++lane) out[lane] = 14;
    return out;
}
}   // namespace prosper::test::dispatch_validity
