// Append in the native helpers' order: data shuffle precedes the source-EXEC shuffle.
#include "gpu/recompiler/ir/ops/vector_dpp_source.hpp"
#include "gpu/recompiler/ir/builder.hpp"

#include <array>

namespace prosper::gpu::ir {
DppRowSource dpp_row_shr_source(Builder& ir, Value source, Value active, uint32_t shift,
                                bool bound_control) {
    const Value lane = ir.lane_id();
    const Value row_lane = ir.and_(lane, ir.c32(15));
    const Value in_bounds = ir.uge(row_lane, ir.c32(shift));
    const Value peer = ir.select(in_bounds, ir.isub(lane, ir.c32(shift)), lane);
    const Value shuffled = ir.shuffle(source, peer);
    const Value source_active = ir.shuffle(ir.select(active, ir.c32(1), ir.c32(0)), peer);
    const Value word = ir.select(ir.ine(source_active, ir.c32(0)), shuffled, ir.c32(0));
    return {bound_control ? ir.select(in_bounds, word, ir.c32(0)) : word, in_bounds};
}

DppRowSource dpp_fragment_row_shr_source(Builder& ir, Value source, Value active, uint32_t shift) {
    const Value amount = ir.c32(shift), lane = ir.lane_id();
    const Value in_bounds = ir.uge(ir.and_(lane, ir.c32(15)), amount);
    // The index stays valid in the first lanes of a row, whose answer is not used.
    const Value peer = ir.select(in_bounds, ir.isub(lane, amount), lane);
    const Value shuffled = ir.shuffle(source, peer);
    const Value source_active = ir.shuffle(ir.select(active, ir.c32(1), ir.c32(0)), peer);
    const Value valid = ir.booland_(in_bounds, ir.ine(source_active, ir.c32(0)));
    return {ir.select(valid, shuffled, source), valid};
}

Value dpp_quad_source(Builder& ir, Value source, Value active, uint32_t control) {
    const Value lane = ir.lane_id();
    const Value quad_lane = ir.and_(lane, ir.c32(3));
    Value selected = ir.c32(control & 3u);
    for (uint32_t output_lane = 1; output_lane < 4; ++output_lane)
        selected = ir.select(ir.ieq(quad_lane, ir.c32(output_lane)),
                             ir.c32((control >> (2u * output_lane)) & 3u), selected);
    const Value peer = ir.or_(ir.and_(lane, ir.c32(~3u)), selected);
    const Value shuffled = ir.shuffle(source, peer);
    const Value source_active = ir.shuffle(ir.select(active, ir.c32(1), ir.c32(0)), peer);
    return ir.select(ir.ine(source_active, ir.c32(0)), shuffled, ir.c32(0));
}

Value dpp_fragment_quad_source(Builder& ir, Value source, Value active, uint32_t control,
                               const std::function<Value()>& quad_lane) {
    // One broadcast per distinct selector; most guest tables name a single lane.
    std::array<Value, 4> selected{};
    const auto read = [&](uint32_t lane) {
        Value& word = selected[lane];
        if (!word.valid()) {
            word = ir.quad_broadcast(source, lane);
            if (active.valid())
                word = ir.select(ir.quad_broadcast_bool(active, lane), word, ir.c32(0));
        }
        return word;
    };
    Value result = read(control & 3u);
    if (control == (control & 3u) * 0x55u) return result;
    const Value lane = quad_lane();
    for (uint32_t k = 1; k < 4; ++k)
        result = ir.select(ir.ieq(lane, ir.c32(k)), read((control >> (2u * k)) & 3u), result);
    return result;
}
} // namespace prosper::gpu::ir
