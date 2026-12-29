// CLASS_F16 tests raw IEEE-754 classes of a half: AMD 70648, 12.9.
// SRC0 is the half in bits 15:0, after integer ABS/NEG; SRC1 is the raw class mask.
#include "gpu/recompiler/ir/ops/vector_compare.hpp"
#include "gpu/recompiler/ir/builder.hpp"
#include "gpu/recompiler/ir/ir.hpp"

#include <span>

namespace prosper::gpu::ir {
namespace {
Value class_f16(Builder& ir, const VectorCompareIn& x) {
    const Value sign = ir.ine(ir.and_(x.s0, ir.c32(0x8000u)), ir.c32(0));
    const Value magnitude = ir.and_(x.s0, ir.c32(0x7fffu));
    // Mask order: sNaN, qNaN, -Inf, -normal, -subnormal, -zero, +zero, +subnormal, +normal, +Inf.
    const auto signed_class = [&](uint32_t negative, uint32_t positive) {
        return ir.select(sign, ir.c32(negative), ir.c32(positive));
    };
    Value bit = ir.select(ir.ult(magnitude, ir.c32(0x7e00u)), ir.c32(1), ir.c32(2));
    bit = ir.select(ir.ieq(magnitude, ir.c32(0x7c00u)), signed_class(4, 512), bit);
    bit = ir.select(ir.ult(magnitude, ir.c32(0x7c00u)), signed_class(8, 256), bit);
    bit = ir.select(ir.ult(magnitude, ir.c32(0x0400u)), signed_class(16, 128), bit);
    bit = ir.select(ir.ieq(magnitude, ir.c32(0)), signed_class(32, 64), bit);
    return ir.ine(ir.and_(x.s1, bit), ir.c32(0));
}
constexpr VectorCompareDef kDefs[] = {{0x8f, class_f16}};
}   // namespace
std::span<const VectorCompareDef> vector_compare_class_f16_defs() {
    return kDefs;
}
}   // namespace prosper::gpu::ir
