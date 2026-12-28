// dispatch_registers.cpp -- which guest registers the dispatcher keeps in Function variables.
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_descriptor_sregs.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_relative_vgpr_source.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu::dispatcher {

// Discover every scalar pair that lives in the per-lane mask domain.  Besides defining the
// dispatcher variables, this identifies s_cmp_{eq,lg}_u64 mask,0: its SCC result is a
// whole-wave reduction and therefore must be lowered in the common synchronized phase.
std::set<int> find_static_mask_keys(const std::vector<Rdna2Inst>& ins, const RegState& initial,
                                    const DispatchShape& shape) {
    std::set<int> static_mask_keys;
    for (const auto& kv : initial.sreg_bool) static_mask_keys.insert(kv.first);
    for (const auto& in : ins) {
        if (in.is_end) break;
        for_each_scalar_write(
            in,
            [&](int base, uint32_t) {
                const bool wave32_one_word_mask =
                    shape.proven_wave32_masks &&
                    ((in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode)) ||
                     (in.fmt == Rdna2Format::VOP3 && in.opcode >= 0x128 && in.opcode <= 0x12a &&
                      base == in.sdst.value) ||
                     (vop3b_fresh_carry_output(in) && base == in.sdst.value) ||
                     (shape.compute_scalar_vcc_bridge && is_scalar_cselect_b32_to_vcc_lo(in) &&
                      base == 106));
                if (wave32_one_word_mask)
                    static_mask_keys.insert(base);
                else if (base <= 105 && scalar_write_is_b64_mask(in, base))
                    static_mask_keys.insert(base);
            },
            shape.proven_wave32_masks);
    }
    return static_mask_keys;
}

// Persist only registers that the stream reads or writes, plus the caller's initialized inputs.
void plan_registers(const SpirvCompute& b, const DispatchRequest& request, const RegState& initial,
                    const DispatchShape& shape, DispatchRegisters& registers) {
    const auto& ins = request.ins;
    loop_written_regs(ins, 0, shape.end_pc, registers.vregs, registers.sregs,
                      b.is_fragment_packet());
    for (const auto& in : ins) {
        if (in.is_end) break;
        for (uint32_t k = 0; k < in.n_src; ++k) {
            const Operand& src = in.src[k];
            if (src.kind == OperandKind::VGPR)
                registers.vregs.insert(src.value);
            else if (src.kind == OperandKind::SGPR ||
                     (src.kind == OperandKind::Special && src.value >= 106 && src.value <= 124))
                registers.sregs.insert(src.value);
        }
        // 64-bit scalar compares encode only the low SGPR of each pair in their two source fields.
        if (in.fmt == Rdna2Format::SOPC && (in.opcode == 0x12 || in.opcode == 0x13))
            for (uint32_t k = 0; k < 2; ++k)
                if (in.src[k].kind == OperandKind::SGPR)
                    registers.sregs.insert(in.src[k].value + 1);
        if (in.fmt == Rdna2Format::SOP2 && (in.opcode == 0x1f || in.opcode == 0x21) &&
            (in.src[0].kind == OperandKind::SGPR ||
             (in.src[0].kind == OperandKind::Special && in.src[0].value >= 106 &&
              in.src[0].value < 124)))
            registers.sregs.insert(in.src[0].value + 1);
    }
    add_allocated_vgprs(registers.vregs, b.allocated_vgprs);
    for (const auto& kv : initial.vreg) registers.vregs.insert(kv.first);
    for (const auto& kv : initial.sreg) registers.sregs.insert(kv.first);
    // Most vector destinations are one static consecutive range. V_MOVRELD is different: M0 can
    // select any observable VGPR at or above VDST, exactly the range emit_alu updates. Analyses that
    // protect v_writelane spill lifetimes must invalidate that full range as well, or a dynamic
    // ordinary write can leave a stale mask-half proof attached to an erased slot.
    registers.max_observable_vgpr = allocated_vgpr_max(ins, b.allocated_vgprs);
    registers.direct_descriptor_sregs =
        cfg_direct_descriptor_sregs(request.rt, b.launch_system_sgprs);
}

}   // namespace prosper::gpu::dispatcher
