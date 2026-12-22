// Lower only the compute source value; reserved fragment/scratch paths keep their existing helpers.
#include "gpu/recompiler/ir/lower/vector_dpp_source_lowering.hpp"
#include "gpu/recompiler/ir/ops/vector_dpp_source.hpp"
#include "gpu/recompiler/ir/builder.hpp"
#include "gpu/recompiler/ir/emit/spirv_emitter.hpp"
#include "gpu/recompiler/ir/ir.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <array>

namespace prosper::gpu::ir {
static DppSourceIds emitted(SpirvCompute& b, const Block& block, const DppSource& result,
                            uint32_t source, uint32_t active) {
    const auto ids = emit_spirv(b, block, std::array{source, active});
    return {ids[result.word.index], result.has_source.valid() ? ids[result.has_source.index] : 0u};
}
DppSourceIds emit_dpp_row_shr_source(SpirvCompute& b, uint32_t source, uint32_t active,
                                     uint32_t shift, bool bound_control) {
    Block block;
    Builder ir(block);
    const Value word = ir.input(Type::U32), exec = ir.input(Type::Bool);
    return emitted(b, block, dpp_row_shr_source(ir, word, exec, shift, bound_control), source,
                   active);
}
DppSourceIds emit_dpp_fragment_row_shr_source(SpirvCompute& b, uint32_t source, uint32_t active,
                                              uint32_t shift) {
    b.mark_subgroup_min16();
    Block block;
    Builder ir(block);
    const Value word = ir.input(Type::U32), exec = ir.input(Type::Bool);
    return emitted(b, block, dpp_fragment_row_shr_source(ir, word, exec, shift), source, active);
}
uint32_t dpp_quad_source_mask(const SpirvCompute& b, const RegState& rs, const Rdna2Inst& in) {
    // After an inexact WQM this EXEC may call a lane off that hardware has on, so every lane then
    // counts as on. A lane that reads itself is on whenever it is written.
    const bool reads_itself = in.dpp_ctrl == kDppQuadPermIdentity && !in.dpp_bound_ctrl;
    return rs.exec_narrowed && !b.inexact_wqm && !reads_itself ? rs.exec : 0u;
}
DppSourceIds emit_dpp_quad_source(SpirvCompute& b, uint32_t source, uint32_t active,
                                  uint32_t control, bool bound_control) {
    Block block;
    Builder ir(block);
    const Value word = ir.input(Type::U32), exec = ir.input(Type::Bool);
    return emitted(b, block, dpp_quad_source(ir, word, exec, control, bound_control), source,
                   active);
}
// Vulkan's quad order is this invocation's own (x & 1) + 2 * (y & 1), as the guest's is.
static uint32_t fragment_quad_lane(SpirvCompute& b) {
    const auto parity = [&](uint32_t component) {
        const uint32_t pixel = b.id();
        b.put(b.code, Op_ConvertFToU, {b.t_u32, pixel, b.bcf(b.fragcoord_component(component))});
        return b.ibin(Op_BitwiseAnd, pixel, b.uconst(1));
    };
    const uint32_t x = parity(0), y = parity(1);
    return b.ibin(Op_BitwiseOr, x, b.ibin(Op_ShiftLeftLogical, y, b.uconst(1)));
}
DppSourceIds emit_dpp_fragment_quad_source(SpirvCompute& b, uint32_t source, uint32_t active,
                                           uint32_t control, bool bound_control) {
    Block block;
    Builder ir(block);
    const Value word = ir.input(Type::U32), exec = active ? ir.input(Type::Bool) : Value{};
    const uint32_t lane_slot = block.input_count();
    const DppSource result = dpp_fragment_quad_source(ir, word, exec, control, bound_control,
                                                      [&] { return ir.input(Type::U32); });
    const auto ids = emit_spirv_resolving_inputs(b, block, [&](uint32_t slot) {
        return slot == lane_slot ? fragment_quad_lane(b) : slot == 0 ? source : active;
    });
    return {ids[result.word.index], result.has_source.valid() ? ids[result.has_source.index] : 0u};
}
}   // namespace prosper::gpu::ir
