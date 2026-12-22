// interpolation_case.cpp — VINTRP (interpolation_case.hpp).
#include "gpu/recompiler/ir/lower/interpolation_case.hpp"

#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"

namespace prosper::gpu::ir {

bool lower_interpolation(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok) {
    // Pixel-shader attribute interpolation. The rasterizer performs the interpolation; v_interp_p1
    // (opcode 0) initializes and is a no-op here, while v_interp_p2 (1) and v_interp_mov (2)
    // deliver the interpolated attribute component from the matching Input varying. Fragment-only.
    if (!b.is_fragment) {
        ok = false;
        return true;
    }
    if (in.opcode == 0) return true;   // p1: no-op (p2/mov produce the value)
    uint32_t old = vreg_old(b, rs, in.dst.value);
    if (in.opcode == 2) {
        const uint32_t parameter =
            b.interp_parameter(in.vintrp_attr, in.vintrp_chan, in.src[0].value);
        if (!parameter) {
            ok = false;
            return true;
        }
        rs.vreg[in.dst.value] = parameter;
    } else {
        rs.vreg[in.dst.value] = b.interp_read(in.vintrp_attr, in.vintrp_chan);
    }
    predicate_write(b, rs, in.dst.value, old);
    record_native_interpolation_publication(b, rs, in);
    return true;
}

}   // namespace prosper::gpu::ir
