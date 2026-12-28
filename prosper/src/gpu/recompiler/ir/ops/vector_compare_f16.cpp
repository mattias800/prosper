// AMD 70648 section 12.9, Table 61: the sixteen F16 relations.
// The lowering unpacks the operands before these definitions. Binary16 embeds in
// binary32, so the relation uses prepared F32 bits; no conversion belongs here.
#include "gpu/recompiler/ir/ops/vector_compare.hpp"

#include "gpu/recompiler/ir/builder.hpp"
#include "gpu/recompiler/ir/ir.hpp"

#include <span>

namespace prosper::gpu::ir {
namespace {
using In = VectorCompareIn;

Value cmp_f(Builder& ir, const In&) {
    return ir.cfalse();
}
Value cmp_lt(Builder& ir, const In& x) {
    return ir.f32lt(x.s0, x.s1);
}
Value cmp_eq(Builder& ir, const In& x) {
    return ir.f32eq(x.s0, x.s1);
}
Value cmp_le(Builder& ir, const In& x) {
    return ir.f32le(x.s0, x.s1);
}
Value cmp_gt(Builder& ir, const In& x) {
    return ir.f32gt(x.s0, x.s1);
}
Value cmp_lg(Builder& ir, const In& x) {
    return ir.f32lg(x.s0, x.s1);
}
Value cmp_ge(Builder& ir, const In& x) {
    return ir.f32ge(x.s0, x.s1);
}

// O: neither source is a NaN. A word equals itself exactly when it is not a NaN.
Value cmp_o(Builder& ir, const In& x) {
    const Value s0_ordered = ir.f32eq(x.s0, x.s0);
    const Value s1_ordered = ir.f32eq(x.s1, x.s1);
    return ir.booland_(s0_ordered, s1_ordered);
}
// U: either source is a NaN.
Value cmp_u(Builder& ir, const In& x) {
    const Value s0_nan = ir.f32unordne(x.s0, x.s0);
    const Value s1_nan = ir.f32unordne(x.s1, x.s1);
    return ir.boolor_(s0_nan, s1_nan);
}
// The negated relations are also true where a source is a NaN.
Value cmp_nge(Builder& ir, const In& x) {
    return ir.f32unordlt(x.s0, x.s1);
}
Value cmp_nlg(Builder& ir, const In& x) {
    return ir.f32unordeq(x.s0, x.s1);
}
Value cmp_ngt(Builder& ir, const In& x) {
    return ir.f32unordle(x.s0, x.s1);
}
Value cmp_nle(Builder& ir, const In& x) {
    return ir.f32unordgt(x.s0, x.s1);
}
Value cmp_neq(Builder& ir, const In& x) {
    return ir.f32unordne(x.s0, x.s1);
}
Value cmp_nlt(Builder& ir, const In& x) {
    return ir.f32unordge(x.s0, x.s1);
}
Value cmp_tru(Builder& ir, const In&) {
    return ir.ctrue();
}

constexpr VectorCompareDef kDefs[] = {
    {0xc8, cmp_f},   {0xc9, cmp_lt},  {0xca, cmp_eq},  {0xcb, cmp_le},
    {0xcc, cmp_gt},  {0xcd, cmp_lg},  {0xce, cmp_ge},  {0xcf, cmp_o},
    {0xe8, cmp_u},   {0xe9, cmp_nge}, {0xea, cmp_nlg}, {0xeb, cmp_ngt},
    {0xec, cmp_nle}, {0xed, cmp_neq}, {0xee, cmp_nlt}, {0xef, cmp_tru},
};
} // namespace

std::span<const VectorCompareDef> vector_compare_f16_defs() {
    return kDefs;
}

} // namespace prosper::gpu::ir
