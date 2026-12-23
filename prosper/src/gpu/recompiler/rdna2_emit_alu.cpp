// rdna2_emit_alu.cpp — emit_alu: which lowering takes an RDNA2 instruction, split out of
// rdna2_to_spirv.cpp. Shared state lives in gpu/recompiler/rdna2_to_spirv_internal.hpp; the families
// themselves are in gpu/recompiler/ir/lower/.
#include "gpu/recompiler/ir/cfg/exec_value_census.hpp"
#include "gpu/recompiler/ir/lower/buffer_case_routes.hpp"
#include "gpu/recompiler/ir/lower/descriptor_provenance.hpp"
#include "gpu/recompiler/ir/lower/ds_case_lowering.hpp"
#include "gpu/recompiler/ir/lower/flat_case_routes.hpp"
#include "gpu/recompiler/ir/lower/image_case_routes.hpp"
#include "gpu/recompiler/ir/lower/interpolation_case.hpp"
#include "gpu/recompiler/ir/lower/lowering_context.hpp"
#include "gpu/recompiler/ir/lower/scalar_alu_lowering.hpp"
#include "gpu/recompiler/ir/lower/smem_case_routes.hpp"
#include "gpu/recompiler/ir/lower/sopp_case_routes.hpp"
#include "gpu/recompiler/ir/lower/vector_alu_lowering.hpp"
#include "gpu/recompiler/ir/lower/vop1_case_routes.hpp"
#include "gpu/recompiler/ir/lower/vop3_case_routes.hpp"
#include "gpu/recompiler/ir/lower/vop3_cross_lane_lowering.hpp"
#include "gpu/recompiler/ir/lower/vop3_float_modifiers.hpp"
#include "gpu/recompiler/ir/lower/vop3p_integer_dot_lowering.hpp"
#include "gpu/recompiler/ir/lower/vop3p_mixed_float.hpp"
#include "gpu/recompiler/ir/lower/vop3p_packed_integer_lowering.hpp"
#include "gpu/recompiler/ir/lower/vop3p_packed_values.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_mask_write.hpp"
#include "gpu/recompiler/rdna2_portable_mask_slots.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <cstdint>
#include <functional>
#include <unordered_set>

namespace prosper::gpu {


// Emit one ALU instruction (VOP1/2/C/3 or SOP1/2) into `b`, updating `rs`. Returns true if `in` is an
// ALU format handled here; sets ok=false if it is an ALU op this stage doesn't support yet. Non-ALU
// formats (EXP/memory/...) return false so the stage-specific caller can handle them.
static bool instruction_reads_scc_as_scalar_data(const Rdna2Inst& in) {
    return rdna2_reads_scc_as_data(in.fmt, in.opcode) != Rdna2Answer::No;
}

bool emit_alu(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok, bool allow_exec_update,
              const std::unordered_set<uint32_t>* safe_execz, bool allow_smem,
              const ShaderResourceTable* rt, bool allow_wave) {
    const ir::cfg::ExecCensusObservation exec_census(b, rs, in);   // step 7a shadow; observes only
    b.mark_guest_pc(in.pc);
    rs.native_interpolation_publication = {};
    if (ir::drop_program_address(rs, in)) return true;
    if (b.is_fragment && instruction_reads_scc_as_scalar_data(in))
        b.mark_fragment_wave_scalar_use(rs.scc);
    auto& vreg = rs.vreg;
    auto val = [&](const Operand& o) { return operand_bits(b, rs, in, o, &ok); };
    // SDWA/DPP forms carry a sub-dword select or cross-lane control word we don't model. The decoder
    // flags them (and gets their length right); reject here rather than compute with a wrong operand.
    if (refuse_arbitrary_placeholder_export(b, rs, in, ok) ||
        refuse_arbitrary_placeholder_old_destination(b, rs, in, ok))
        return true;
    if ((rdna2_instruction_effects(in).implicit_reads & kRdna2ImplicitScc) &&
        !ir::sopp_drops_scc_branch(in, safe_execz) &&
        refuse_arbitrary_placeholder_operand(b, rs, in, {OperandKind::Special, 253}, &ok))
        return true;
    PortableMaskHalfInstruction portable_halves(b, rs, in, ok);
    if (!ok || portable_halves.handled()) return true;
    VccMaskViewDrop drop(b, rs);   // takes VCC's lane view away at exit when armed
    if (refuse_mask_write(b, rs, in, drop, ok) || emit_exec_cmov(b, rs, in, ok)) return true;
    switch (in.fmt) {
        case Rdna2Format::SOP1: {
            return ir::lower_sop1(b, rs, in, ok, allow_wave);
        }
        case Rdna2Format::SOP2: {
            return ir::lower_sop2(b, rs, in, ok, allow_wave);
        }
        case Rdna2Format::VOP3P: {
            if (ir::lower_vop3p_packed_integer(b, rs, in, ok, allow_wave)) return true;
            if (auto routed = ir::lower_vop3p_packed_values(b, rs, in, ok, allow_wave))
                return *routed;
            if (ir::lower_vop3p_integer_dot(b, rs, in, ok, allow_wave)) return true;
            return ir::lower_vop3p_mixed_float(b, rs, in, ok, allow_wave);
        }
        case Rdna2Format::SOPC: {
            return ir::lower_sopc(b, rs, in, ok, allow_wave);
        }
        case Rdna2Format::SOPK: {
            return ir::lower_sopk(b, rs, in, ok, allow_wave);
        }
        case Rdna2Format::VOP1: {
            return ir::Vop1CaseRoutes{ir::LoweringContext{b, rs, in, ok, allow_wave}, vreg,
                                      std::cref(val)}
                .lower();
        }
        case Rdna2Format::VOP2: {
            return ir::lower_vop2(b, rs, in, ok, allow_wave);
        }
        case Rdna2Format::VOPC: {                                     // v_cmp_* -> VCC; v_cmpx_* also -> EXEC
            return ir::lower_vopc(b, rs, in, ok, allow_wave, allow_exec_update);
        }
        case Rdna2Format::VOP3: {
            if (auto routed = ir::lower_vop3_cross_lane(b, rs, in, ok, allow_wave)) return *routed;
            uint32_t old_d = vreg_old(b, rs, in.dst.value);
            bool clamp_routed = false;
            ir::Vop3FloatModifiers modifiers{b, in, val, clamp_routed, ok};
            auto fv = [&](int k) { return modifiers.fv(k); };
            auto fresult = [&](uint32_t bits) { return modifiers.fresult(bits); };
            ir::Vop3CaseRoutes{
                {b, rs, in, ok, allow_wave}, vreg, old_d, std::cref(val), std::cref(fv),
                std::cref(fresult)}
                .lower();
            // A set CLAMP bit on an opcode that does not route through fresult means unmodeled
            // INTEGER saturation (ISA 6.5: "for integer operations, it clamps the result to the
            // largest and smallest representable value") or an unhandled pack/select combination
            // (v_cvt_pkrtz, v_cndmask_e64, the VOP3B carry ops) — reject fail-visibly rather than
            // silently emitting the wrapping/unclamped result. OMOD on integer results is
            // architecturally ignored, so only CLAMP gates here.
            if (ok && in.clamp && !clamp_routed) ok = false;
            if (ok) predicate_write(b, rs, in.dst.value, old_d);
            return true;
        }
        case Rdna2Format::SOPP: {
            return ir::SoppCaseRoutes{b, rs, in, ok, safe_execz}.lower();
        }
        case Rdna2Format::SMEM: {
            // Scalar memory load. Modeled as a load from a single bound constant buffer indexed by the
            // immediate byte offset (>>2 -> dword index); SBASE/descriptor base is folded into the
            // binding. N consecutive dwords -> SDATA..SDATA+N-1. Only the compute path binds the cbuf,
            // so reject in graphics stages (allow_smem=false). Register-offset SMEM not yet handled.
            uint32_t n = 0;
            switch (in.opcode) {
                case 0x0: case 0x8: n = 1;  break;   // s_load_dword     / s_buffer_load_dword
                case 0x1: case 0x9: n = 2;  break;   // s_load_dwordx2   / s_buffer_load_dwordx2
                case 0x2: case 0xA: n = 4;  break;   // s_load_dwordx4   / s_buffer_load_dwordx4
                case 0x3: case 0xB: n = 8;  break;   // s_load_dwordx8   / s_buffer_load_dwordx8
                case 0x4: case 0xC: n = 16; break;   // s_load_dwordx16  / s_buffer_load_dwordx16
                default: ok = false; return true;    // stores / others not yet
            }
            if (emit_owned_raw_window(b, rs, in, n, ok)) return true;
            ir::SmemCaseRoutes smem_routes{{b, rs, in, ok, allow_wave},
                                           allow_smem,
                                           rt,
                                           sreg_range_written,
                                           sreg_srt_range_tag};
            if (auto routed = smem_routes.pcrel(n)) return *routed;
            if (auto routed = smem_routes.resolved(n)) return *routed;
            return smem_routes.memory(n);
        }
        case Rdna2Format::FLAT: {
            const FlatAccessInfo access = flat_access_info(in.opcode);
            return ir::FlatCaseRoutes{{b, rs, in, ok, allow_wave}, access, rt, std::cref(val)}
                .lower();
        }
        case Rdna2Format::MUBUF:
        case Rdna2Format::MTBUF: {
            return ir::BufferCaseRoutes{{b, rs, in, ok, allow_wave}, allow_smem, rt}.lower();
        }
        case Rdna2Format::MIMG: {
            return ir::ImageCaseRoutes{{b, rs, in, ok, allow_wave}, allow_smem, rt}.lower();
        }
        case Rdna2Format::DS: {
            return ir::lower_ds_case(b, rs, in, ok, allow_wave);
        }
        case Rdna2Format::VINTRP: {
            return ir::lower_interpolation(b, rs, in, ok);
        }
        default: return false;   // not a VALU format
    }
}

} // namespace prosper::gpu
