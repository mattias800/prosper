// Lower only the compute source value; reserved fragment/scratch paths keep their existing helpers.
#include "gpu/recompiler/ir/lower/vector_dpp_source_lowering.hpp"
#include "gpu/recompiler/ir/ops/vector_dpp_source.hpp"
#include "gpu/recompiler/ir/builder.hpp"
#include "gpu/recompiler/ir/emit/spirv_emitter.hpp"
#include "gpu/recompiler/ir/ir.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <array>

namespace prosper::gpu::ir {
DppRowSourceIds emit_dpp_row_shr_source(SpirvCompute& b, uint32_t source, uint32_t active,
                                        uint32_t shift, bool bound_control) {
    Block block;
    Builder ir(block);
    const Value word = ir.input(Type::U32), exec = ir.input(Type::Bool);
    const auto result = dpp_row_shr_source(ir, word, exec, shift, bound_control);
    const std::array<uint32_t, 2> inputs{source, active};
    const auto ids = emit_spirv(b, block, inputs);
    return {ids[result.word.index], ids[result.in_bounds.index]};
}
DppRowSourceIds emit_dpp_fragment_row_shr_source(SpirvCompute& b, uint32_t source, uint32_t active,
                                                 uint32_t shift) {
    b.mark_subgroup_min16();
    Block block;
    Builder ir(block);
    const Value word = ir.input(Type::U32), exec = ir.input(Type::Bool);
    const auto result = dpp_fragment_row_shr_source(ir, word, exec, shift);
    const auto ids = emit_spirv(b, block, std::array{source, active});
    return {ids[result.word.index], ids[result.in_bounds.index]};
}
uint32_t dpp_quad_source_mask(const SpirvCompute& b, const RegState& rs, const Rdna2Inst& in) {
    // CONFIDENCE: HIGH -- ISA 70648 DPP16, FI=0: BOUND_CTRL=1 replaces a source lane that EXEC has
    // switched off with zero. After an inexact WQM this EXEC may call a lane off that hardware has
    // on, so the lane is then read as it is. No recorded fragment program uses BOUND_CTRL=0, which
    // would keep the old destination instead; it also reads the lane as it is.
    return in.dpp_bound_ctrl && rs.exec_narrowed && !b.inexact_wqm ? rs.exec : 0u;
}
uint32_t emit_dpp_quad_source(SpirvCompute& b, uint32_t source, uint32_t active, uint32_t control) {
    Block block;
    Builder ir(block);
    const Value word = ir.input(Type::U32), exec = ir.input(Type::Bool);
    const Value result = dpp_quad_source(ir, word, exec, control);
    const std::array<uint32_t, 2> inputs{source, active};
    return emit_spirv(b, block, inputs)[result.index];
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
uint32_t emit_dpp_fragment_quad_source(SpirvCompute& b, uint32_t source, uint32_t active,
                                       uint32_t control) {
    Block block;
    Builder ir(block);
    const Value word = ir.input(Type::U32), exec = active ? ir.input(Type::Bool) : Value{};
    const uint32_t lane_slot = block.input_count();
    const Value result =
        dpp_fragment_quad_source(ir, word, exec, control, [&] { return ir.input(Type::U32); });
    return emit_spirv_resolving_inputs(b, block, [&](uint32_t slot) {
        return slot == lane_slot ? fragment_quad_lane(b) : slot == 0 ? source : active;
    })[result.index];
}
}   // namespace prosper::gpu::ir
namespace prosper::gpu {
uint32_t SpirvCompute::subgroup_quad_permute(uint32_t value, uint32_t ctrl, uint32_t active) {
    return ir::emit_dpp_quad_source(*this, value, active, ctrl);
}
}   // namespace prosper::gpu
