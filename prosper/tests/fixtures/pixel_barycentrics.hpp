#pragma once
// Pixel programs that read their I/J launch words (v0, v1 under PERSP_CENTER) as registers (#5519).
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <cstdint>
#include <vector>

namespace prosper::test::pixel_barycentrics {

using Words = std::vector<uint32_t>;

inline constexpr uint32_t kPerspSample = 1u << 0, kPerspCenter = 1u << 1, kPerspCentroid = 1u << 2,
                          kLinearSample = 1u << 4, kLinearCenter = 1u << 5;
inline constexpr uint32_t kEnd = 0xbf810000u;
inline constexpr uint32_t kReadV0 = 0x7e0c0300u;   // v_mov_b32 v6, v0
inline constexpr uint32_t kZeroV0 = 0x7e000280u;   // v_mov_b32 v0, 0
inline constexpr uint32_t kInterpP1V0 = 0xc8000000u;   // v_interp_p1_f32 v0, v0, attr0.x
inline constexpr uint32_t kInterpP2V0 = 0xc8010001u;   // v_interp_p2_f32 v0, v1, attr0.x
inline constexpr uint32_t kNarrow = 0x7c2200f0u;   // v_cmpx_lt_f32 0.5, v0
inline constexpr uint32_t kFullExec = 0xbefe04c1u;   // s_mov_b64 exec, -1

inline prosper::gpu::PixelSystemInputMapping mapping(uint32_t fields,
                                                     prosper::gpu::PixelBarycentrics offered) {
    prosper::gpu::PixelSystemInputMapping inputs{fields, fields};
    inputs.retain_barycentrics(offered);
    return inputs;
}

// exp mrt0 (v<red>, v<green>, 0, 1.0)
inline Words exported(Words body, uint32_t red, uint32_t green) {
    const uint32_t blue = 14, alpha = 15;
    for (const uint32_t word :
         {0x7e000280u | (blue << 17), 0x7e0002f2u | (alpha << 17), 0xf800180fu,
          red | (green << 8) | (blue << 16) | (alpha << 24), kEnd})
        body.push_back(word);
    return body;
}

// v_cmp_eq_i32 vcc, 0, v0 ; v8 = vcc ? 0 : 1.0. A predicate over a word without a value is refused.
inline Words compared() {
    return exported({0x7d040080u, 0x7e120280u, 0x021012f2u}, 8, 9);
}

// Clears I where it is above one half and reads it in every lane: the lanes outside EXEC keep I.
inline Words kept_outside_exec() {
    return exported({kNarrow, kZeroV0, kFullExec}, 0, 1);
}

}   // namespace prosper::test::pixel_barycentrics
