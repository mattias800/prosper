// Bound-id adapters only; admission, subgroup contracts and write predication stay at the caller.
#pragma once
#include <cstdint>
namespace prosper::gpu {
struct SpirvCompute;
struct RegState;
struct Rdna2Inst;
}
namespace prosper::gpu::ir {
// `has_source` is where BOUND_CTRL 0 writes the destination, or 0 when every active lane is written.
struct DppSourceIds {
    uint32_t word;
    uint32_t has_source;
};
DppSourceIds emit_dpp_row_shr_source(SpirvCompute& b, uint32_t source, uint32_t active,
                                     uint32_t shift, bool bound_control);
// A pixel shader's unbounded ROW_SHR; it asks for the exact-width subgroup the row needs.
DppSourceIds emit_dpp_fragment_row_shr_source(SpirvCompute& b, uint32_t source, uint32_t active,
                                              uint32_t shift);
// The mask a fragment QUAD_PERM must test in its source lane, or 0 when it reads the lane as it is.
uint32_t dpp_quad_source_mask(const SpirvCompute& b, const RegState& rs, const Rdna2Inst& in);
DppSourceIds emit_dpp_quad_source(SpirvCompute& b, uint32_t source, uint32_t active,
                                  uint32_t control, bool bound_control);
// A pixel shader's QUAD_PERM; `active` is dpp_quad_source_mask's answer.
DppSourceIds emit_dpp_fragment_quad_source(SpirvCompute& b, uint32_t source, uint32_t active,
                                           uint32_t control, bool bound_control);
} // namespace prosper::gpu::ir
