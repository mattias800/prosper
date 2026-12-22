// AMD 70648 V_CUBEID_F32, V_CUBESC_F32, V_CUBETC_F32 and V_CUBEMA_F32 (ops 324-327): Z wins ties,
// then Y, then X; MA retains the axis sign, and "-S0.f" is a sign flip, so -(+0) is -0.
#include "gpu/recompiler/ir/ops/vector_cube_axis.hpp"
#include "gpu/recompiler/ir/ops/float_source_modifier.hpp"
#include "gpu/recompiler/ir/ops/vector_ternary_integer.hpp"
#include "gpu/recompiler/ir/builder.hpp"
#include "gpu/recompiler/ir/ir.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include <cstdint>
#include <span>
namespace prosper::gpu::ir {
namespace {
struct Prepared {
    Value x, y, z, zmaj, ymaj, zneg, yneg, xneg;
};
Prepared prepare(Builder& ir, const TernaryInputs& in) {
    const Value x = in.s0(), y = in.s1(), z = in.s2();
    const Value ax = ir.f32abs(x), ay = ir.f32abs(y), az = ir.f32abs(z);
    const Value zmaj = ir.booland_(ir.f32ge(az, ax), ir.f32ge(az, ay));
    const Value ymaj = ir.f32ge(ay, ax);
    const Value zneg = ir.f32lt(z, ir.c32(0));
    const Value yneg = ir.f32lt(y, ir.c32(0));
    const Value xneg = ir.f32lt(x, ir.c32(0));
    // Keep even unused prelude instructions: they are part of the existing module byte contract.
    return {x, y, z, zmaj, ymaj, zneg, yneg, xneg};
}
Value cube_id(Builder& ir, const TernaryInputs& in) {
    const auto p = prepare(ir, in);
    const Value idz = ir.select(p.zneg, ir.c32(0x40a00000), ir.c32(0x40800000));
    const Value idy = ir.select(p.yneg, ir.c32(0x40400000), ir.c32(0x40000000));
    const Value idx = ir.select(p.xneg, ir.c32(0x3f800000), ir.c32(0));
    return ir.select(p.zmaj, idz, ir.select(p.ymaj, idy, idx));
}
Value negate(Builder& ir, Value bits) {
    return build_f32_source(ir, bits, false, true);
}
// The S numerator: Z major is z < 0 ? -x : x; Y major is x; X major is x < 0 ? z : -z.
Value cube_sc(Builder& ir, const TernaryInputs& in) {
    const auto p = prepare(ir, in);
    const Value z_face = ir.select(p.zneg, negate(ir, p.x), p.x);
    const Value x_face = ir.select(p.xneg, p.z, negate(ir, p.z));
    return ir.select(p.zmaj, z_face, ir.select(p.ymaj, p.x, x_face));
}
// The T numerator: Y major is y < 0 ? -z : z; the other two are -y.
Value cube_tc(Builder& ir, const TernaryInputs& in) {
    const auto p = prepare(ir, in);
    const Value y_face = ir.select(p.yneg, negate(ir, p.z), p.z);
    return ir.select(p.zmaj, negate(ir, p.y), ir.select(p.ymaj, y_face, negate(ir, p.y)));
}
Value cube_ma(Builder& ir, const TernaryInputs& in) {
    const auto p = prepare(ir, in);
    const Value maj = ir.select(p.zmaj, p.z, ir.select(p.ymaj, p.y, p.x));
    return ir.f32mul(ir.c32(0x40000000), maj);
}
constexpr TernaryIntegerDef kDefs[] = {
    {Rdna2Format::VOP3, 0x144, cube_id},
    {Rdna2Format::VOP3, 0x145, cube_sc},
    {Rdna2Format::VOP3, 0x146, cube_tc},
    {Rdna2Format::VOP3, 0x147, cube_ma},
};
}   // namespace
std::span<const TernaryIntegerDef> vector_cube_axis_defs() {
    return kDefs;
}
const TernaryIntegerDef* find_vector_cube_axis_op(Rdna2Format fmt, uint32_t op) {
    for (const auto& d : kDefs)
        if (d.fmt == fmt && d.opcode == op) return &d;
    return nullptr;
}
}   // namespace prosper::gpu::ir
