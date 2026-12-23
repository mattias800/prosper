#pragma once
// Compute programs that read a scalar word whose writer keeps a lane mask or a field of it. Shared
// by device execution and spirv-val.
#include <cstdint>
#include <vector>

namespace prosper::test::lost_scalar_words {
using Words = std::vector<uint32_t>;

// Every program ends by storing v1 of each lane.
inline Words program(Words body) {
    body.insert(body.end(), {0xe0702000u, 0x80020100u, 0xbf810000u});
    return body;
}

// The same program behind a loop with two ways out, which only the CFG dispatcher can emit.
inline Words dispatched(const Words& code) {
    Words out{0x7e040280u, 0x7c020100u, 0xbf860001u, 0x7e040281u,
              0x7d840100u, 0xbf870001u, 0xbf82fffdu};
    out.insert(out.end(), code.begin(), code.end());
    return out;
}

// v1 = lane + vcc_lo, twice; between the two, s_bfe_u64 vcc, s[20:21], {0, 4} with s20 = 10.
inline Words vcc_field_carried() {
    return program({0xbe94038au, 0xbe950380u, 0xbeea0383u, 0xbe9a0380u,
                    0x4a02006au,   // pc 4: v_add_nc_u32 v1, vcc_lo, v0
                    0x94eaff14u, 0x00040000u,   // s_bfe_u64 vcc, s[20:21], 0x40000
                    0x81148114u, 0x811a811au, 0xbf04821au, 0xbf85fff9u});
}

// The same loop around s_bfm_b64 s[22:23], s20, 3.
inline Words bit_mask_carried() {
    return program({0xbe94038au, 0xbe960383u, 0xbe9a0380u,
                    0x4a020016u,   // pc 3: v_add_nc_u32 v1, s22, v0
                    0x92968314u,   // s_bfm_b64 s[22:23], s20, 3
                    0x81148114u, 0x811a811au, 0xbf04821au, 0xbf85fffau});
}

// VCC is a compare's mask (lanes 0..29); an arm that runs when s20 is not 10 writes 7 to it. Then
// v1 = lane + vcc_lo.
inline Words mask_or_words(uint32_t s20) {
    return program({0xbe940380u | s20,
                    0x7d88009eu,   // v_cmp_gt_u32 vcc, 30, v0
                    0xbf078a14u, 0xbf840002u,   // s_cmp_lg_u32 s20, 10; s_cbranch_scc0 +2
                    0xbeea0387u, 0xbeeb0380u,   // vcc = 7
                    0x4a02006au});
}

// The two writers of VCC in the two arms of one branch, each with its own v2, added to v1.
inline Words words_else_mask(uint32_t s20) {
    return program({0xbe940380u | s20, 0x7e040281u, 0xbf078a14u, 0xbf840003u, 0xbeea0387u,
                    0xbeeb0380u, 0xbf820002u, 0x7d88009eu, 0x7e040282u, 0x4a02006au, 0x4a020501u});
}

// VCC is the number 7, unless s20 = 10: then a compare in the first arm or in the second replaces it.
inline Words number_or_mask(uint32_t s20, bool second_arm) {
    Words out{0xbe940380u | s20, 0xbeea0387u, 0xbeeb0380u, 0xbf078a14u};
    if (second_arm)   // s_cbranch_scc0 to the compare
        out.insert(out.end(), {0xbf840002u, 0xbe950381u, 0xbf820001u, 0x7d88009eu});
    else
        out.insert(out.end(), {0xbf850002u, 0x7d88009eu, 0xbf820001u, 0xbe950381u});
    out.push_back(0x4a02006au);
    return program(out);
}

// v1 = v0, and two trips of { v1 += vcc_lo ; vcc_lo = s26 & 5 } after a compare into VCC; s26 = 1.
inline Words mask_enters_loop() {
    return program({0x7e020300u, 0x7d88009eu, 0xbe9a0381u, 0x4a02026au, 0x876a851au, 0x811a811au,
                    0xbf04831au, 0xbf85fffbu});
}

// VCC is the number 7; a loop's first trip of two compares into it, inside an if of the body, and
// v1 = lane + vcc_lo after the loop.
inline Words compare_nested_in_loop() {
    return program({0xbeea0387u, 0xbeeb0380u, 0xbe9a0381u, 0xbf0a831au, 0xbf840005u, 0xbf06811au,
                    0xbf840001u, 0x7d88009eu, 0x811a811au, 0xbf82fff9u, 0x4a02006au});
}

// Nothing writes VCC before an arm that makes numbers of it, s_and_b64 vcc, s[14:15], -1; then
// v1 = lane + vcc_hi.
inline Words number_in_one_arm() {
    return program({0xbe94038au, 0xbe8e0389u, 0xbe8f0380u, 0xbf078514u, 0xbf850001u, 0x87eac10eu,
                    0x4a02006bu});
}
}   // namespace prosper::test::lost_scalar_words
