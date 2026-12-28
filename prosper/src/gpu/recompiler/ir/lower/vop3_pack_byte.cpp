#include "gpu/recompiler/ir/lower/vop3_pack_byte_lowering.hpp"
#include "gpu/recompiler/ir/ops/vector_pack_byte.hpp"
#include "gpu/recompiler/ir/ops/vector_ternary_integer.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <cstdint>
namespace prosper::gpu::ir {
bool lower_vop3_pack_byte(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok,
                          const std::function<uint32_t(int)>& float_source) {
    const auto* def = find_vector_pack_byte_op(in.fmt, in.opcode);
    if (!def) return false;
    const uint32_t result = emit_ternary_integer_op(b, *def, [&](uint32_t source) {
        return source == 0 ? float_source(0) : operand_bits(b, rs, in, in.src[source], &ok);
    });
    if (ok) rs.vreg[in.dst.value] = result;
    return true;
}
}   // namespace prosper::gpu::ir
