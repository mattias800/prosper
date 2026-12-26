// A program whose verdict depends on who answers DispatchValidity: the plan's relay marks lose a
// value that passes through VCC read as data, the validity analysis does not.
#pragma once
#include "gpu/resources/shader_resources.hpp"

#include <cstdint>
#include <iterator>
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

// v1 = the sum of two words of a table behind the program, each loaded in a block of its own. Both
// blocks form the table's address in s[24:25], which held data before: prosper has no value for the
// program's own address, and folds the loads by their pc. The read of s60 makes the recompiler take
// its second attempt, which refuses a word that was written and has no value.
inline Words table_address_formed_twice() {
    Words out{
        0xbe980385u,   // s_mov_b32 s24, 5
        0xbe990386u,   // s_mov_b32 s25, 6
        0xbf820000u,   // the next block
        0x7e020218u,   // v_mov_b32 v1, s24
        0xb01a0010u,   // s_movk_i32 s26, 16
        0xbe9b03ffu,
        0x10005004u,   // s_mov_b32 s27, 0x10005004
        0x7e020280u,   // v_mov_b32 v1, 0
        0x7e0c023cu,   // v_mov_b32 v6, s60: never loaded
        0x7d840d06u,   // v_cmp_eq_u32 vcc, v6, v6
    };
    std::vector<size_t> literals;
    for (const uint32_t offset : {0u, 4u}) {
        const Words load{
            0xbf820000u,   // the next block
            0xbe981f00u,   // s_getpc_b64 s[24:25]
            0x801818ffu,
            0u,   // s_add_u32 s24, <the table>, s24
            0x82191980u,   // s_addc_u32 s25, 0, s25
            0xf420030cu,
            0xfa000000u | offset,   // s_buffer_load_dword s12, s[24:27], offset
            0x4a02020cu,   // v_add_nc_u32 v1, s12, v1
        };
        literals.push_back(out.size() + 3);
        out.insert(out.end(), load.begin(), load.end());
    }
    out.push_back(0xbf820000u);
    append_dispatched_output(out);
    // The address is that of the instruction after s_getpc_b64, one word before the literal.
    for (const size_t literal : literals)
        out[literal] = static_cast<uint32_t>((out.size() - (literal - 1)) * 4);
    out.insert(out.end(), {37u, 41u, 43u, 47u});
    return out;
}

// A pixel shader that samples s[8:15] with the sampler in s[16:19], which it never writes, and
// compares a second channel of the texel in a later block, under a narrower EXEC. Lanes 0..31
// sample the left half of the texture, the others the right. With the texels of
// `half_yellow_texels`, green is 1 in lanes 0..31 and red is 1 where the comparison found the texel:
// they are equal in every pixel, however the pixels are grouped into waves.
inline Words texel_read_under_a_narrower_exec(const Words& before_sample = {}) {
    Words code{
        0xbefe0a7eu,   // s_wqm_b64 exec, exec
        0xd7650007u,
        0x000100c1u,
        0xd7660007u,
        0x00020ec1u,   // v7 = the lane number
        0xd4c1006au,
        0x107u | (0xa0u << 9u),   // v_cmp_lt_u32 vcc, v7, 32
        0xd501000bu,
        0x80u | (0xf2u << 9u) | (106u << 18u),   // v11 = vcc ? 1.0 : 0
        0x7e140280u,   // v_mov_b32 v10, 0
        0x7e0a02ffu,
        0x3e800000u,   // v5 = 0.25
        0x7e0c02ffu,
        0x3f400000u,   // v6 = 0.75
        0x02080b06u,   // v4 = vcc ? v5 : v6
    };
    code.insert(code.end(), before_sample.begin(), before_sample.end());
    const uint32_t rest[] = {
        0xf0800f08u,
        0x00820004u,   // image_sample v[0:3], v[4:5], s[8:15], s[16:19]
        0x7c020080u,   // v_cmp_lt_f32 vcc, 0, v0
        0xbea8246au,   // s_and_saveexec_b64 s[40:41], vcc
        0xbf880004u,   // s_cbranch_execz to the restore
        0xbefc0380u,   // s_mov_b32 m0, 0: what no lane decides, so the branch cannot be dropped
        0x7c0402f2u,   // v_cmp_eq_f32 vcc, 1.0, v1
        0xd501000au,
        0x80u | (0xf2u << 9u) | (106u << 18u),   // v10 = vcc ? 1.0 : 0
        0xbefe0428u,   // s_mov_b64 exec, s[40:41]
        // Two sides that meet in a third block: no structured form.
        0x7e180280u,
        0x7c020f07u,
        0xbf860001u,
        0x7e180281u,
        0x7d840f07u,
        0xbf870001u,
        0xbf82fffdu,
        0x7e1a02f2u,   // v_mov_b32 v13, 1.0
        0x7e1c0280u,   // v_mov_b32 v14, 0
        0xf800080fu,
        0x0d0e0b0au,   // exp mrt0 v10, v11, v14, v13 done
        0xbf810000u,
    };
    code.insert(code.end(), std::begin(rest), std::end(rest));
    return code;
}
// Two by two texels: yellow on the left, black on the right.
inline constexpr uint8_t half_yellow_texels[] = {255, 255, 0, 255, 0, 0, 0, 255,
                                                 255, 255, 0, 255, 0, 0, 0, 255};
inline prosper::gpu::ShaderResourceTable sampled_table() {
    prosper::gpu::ShaderResource texture;
    texture.cls = prosper::gpu::ResourceClass::Texture;
    texture.binding = 4;
    texture.img_dim = 1;
    texture.width = texture.height = 2;
    texture.sgpr_base = 8;
    texture.sampler_sgpr_base = 16;
    prosper::gpu::ShaderResourceTable table;
    table.resources.push_back(texture);
    return table;
}
}   // namespace prosper::test::dispatch_validity
