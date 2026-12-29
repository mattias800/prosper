// VOP1 integer lowering: the relocated scan modifier guards, then the shared operation.
// Slot 1 of emit_vector_op is deliberately unbound (id 0); no definition reads it.
#include "gpu/recompiler/ir/lower/vop1_integer_lowering.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/ir/ops/vector_alu.hpp"
#include "gpu/recompiler/ir/ops/vector_integer_unary.hpp"
#include "gpu/recompiler/ir/ops/vector_subword.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <cstdint>
namespace prosper::gpu::ir {
void select_vop1_integer_source(SpirvCompute& b, const Rdna2Inst& in, uint32_t& a) {
    // SDWA BREV, FFBH_U32 and FFBL_B32 select and zero-extend their byte/word before working on the resulting
    // dword. The decoder admits only this unmodified full-destination subset, so neither
    // sign extension nor destination preservation can reach this path.
    const bool scans = in.opcode == kVop1OpcodeFfbhU32 || in.opcode == kVop1OpcodeFfblB32;
    if ((in.opcode == 0x38 || scans) && in.has_sdwa && in.sdwa_src0_sel <= 5)
        a = emit_extract_field(b, a, sdwa_field(in.sdwa_src0_sel), false);
}
bool lower_vop1_integer(SpirvCompute& b, const Rdna2Inst& in, uint32_t a, uint32_t& d, bool& ok) {
    const VectorOpDef* def = find_vector_integer_unary_op(in.fmt, in.opcode);
    if (!def) return false;
    switch (in.opcode) {
        case kVop1OpcodeFfbhU32: {                            // v_ffbh_u32 (plain e32)
            // AMD RDNA2 ISA: count the zeroes preceding the first set bit from the MSB;
            // return -1 when no bit is set. GLSL.std.450 FindUMsb instead returns the SET
            // BIT INDEX (and all bits set at zero). OR bit zero in before calling it (which
            // leaves every nonzero input's highest bit unchanged), convert index -> count,
            // then explicitly select the architectural zero sentinel. GTA V uses the exact in-place
            // e32 packets 7e087304 / 7e047302 in its compute culling kernels.
            //
            // Only the word selects the decoder admits for it. Its generic DWORD SDWA path can
            // carry NEG/ABS, which the caller’s VOP1 prologue applies in the f32 domain; that
            // is not an integer source modifier and would silently change FFBH's operand.
            // DPP reaches and rejects in the stage-specific source-transform block above.
            if ((in.has_sdwa && in.sdwa_src0_sel > 5) || in.has_dpp) {
                ok = false;
                break;
            }
            d = emit_vector_op(b, *def, a, 0);
            break;
        }
        case kVop1OpcodeFfbhI32:   // v_ffbh_i32 (plain e32); same admission as its siblings
        case kVop1OpcodeFfblB32: {   // v_ffbl_b32 (plain e32)
            // GTA V's Wave32 terrain dispatcher reaches the exact 0x7e047515 packet at
            // pc106. Like FFBH above it takes no other SDWA/DPP form than a word select:
            // accepting either would let the common VOP1 modifier path reinterpret the
            // source as float before scanning its bits.
            const bool word_of_ffbl = in.opcode == kVop1OpcodeFfblB32 && in.sdwa_src0_sel <= 5;
            if ((in.has_sdwa && !word_of_ffbl) || in.has_dpp) {
                ok = false;
                break;
            }
            d = emit_vector_op(b, *def, a, 0);
            break;
        }
        default: d = emit_vector_op(b, *def, a, 0); break;
    }
    return true;
}
}   // namespace prosper::gpu::ir
