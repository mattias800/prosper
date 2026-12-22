// Append in the native helpers' order: data shuffle precedes the source-EXEC shuffle.
#include "gpu/recompiler/ir/ops/vector_dpp_source.hpp"
#include "gpu/recompiler/ir/builder.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <array>

namespace prosper::gpu::ir {
DppSource dpp_row_shr_source(Builder& ir, Value source, Value active, uint32_t shift,
                             bool bound_control) {
    const Value lane = ir.lane_id();
    const Value row_lane = ir.and_(lane, ir.c32(15));
    const Value in_bounds = ir.uge(row_lane, ir.c32(shift));
    const Value peer = ir.select(in_bounds, ir.isub(lane, ir.c32(shift)), lane);
    const Value shuffled = ir.shuffle(source, peer);
    const Value source_active = ir.shuffle(ir.select(active, ir.c32(1), ir.c32(0)), peer);
    const Value on = ir.ine(source_active, ir.c32(0));
    if (!bound_control) return {shuffled, ir.booland_(in_bounds, on)};
    const Value word = ir.select(on, shuffled, ir.c32(0));
    return {ir.select(in_bounds, word, ir.c32(0)), {}};
}

DppSource dpp_fragment_row_shr_source(Builder& ir, Value source, Value active, uint32_t shift) {
    const Value amount = ir.c32(shift), lane = ir.lane_id();
    const Value in_bounds = ir.uge(ir.and_(lane, ir.c32(15)), amount);
    // The index stays valid in the first lanes of a row, whose answer is not used.
    const Value peer = ir.select(in_bounds, ir.isub(lane, amount), lane);
    const Value shuffled = ir.shuffle(source, peer);
    const Value source_active = ir.shuffle(ir.select(active, ir.c32(1), ir.c32(0)), peer);
    const Value valid = ir.booland_(in_bounds, ir.ine(source_active, ir.c32(0)));
    return {ir.select(valid, shuffled, source), valid};
}

DppSource dpp_quad_source(Builder& ir, Value source, Value active, uint32_t control,
                          bool bound_control) {
    const Value lane = ir.lane_id();
    const Value quad_lane = ir.and_(lane, ir.c32(3));
    Value selected = ir.c32(control & 3u);
    for (uint32_t output_lane = 1; output_lane < 4; ++output_lane)
        selected = ir.select(ir.ieq(quad_lane, ir.c32(output_lane)),
                             ir.c32((control >> (2u * output_lane)) & 3u), selected);
    const Value peer = ir.or_(ir.and_(lane, ir.c32(~3u)), selected);
    const Value shuffled = ir.shuffle(source, peer);
    const Value source_active = ir.shuffle(ir.select(active, ir.c32(1), ir.c32(0)), peer);
    const Value on = ir.ine(source_active, ir.c32(0));
    if (bound_control || control == kDppQuadPermIdentity)
        return {ir.select(on, shuffled, ir.c32(0)), {}};
    return {shuffled, on};
}

DppSource dpp_fragment_quad_source(Builder& ir, Value source, Value active, uint32_t control,
                                   bool bound_control, const std::function<Value()>& quad_lane) {
    Value lane;
    // `read` of the quad lane the table names for this one. One broadcast per distinct selector;
    // most guest tables name a single lane.
    const auto from_table = [&](const std::function<Value(uint32_t)>& read) {
        std::array<Value, 4> selected{};
        const auto once = [&](uint32_t from) {
            if (!selected[from].valid()) selected[from] = read(from);
            return selected[from];
        };
        Value result = once(control & 3u);
        if (control == (control & 3u) * 0x55u) return result;
        if (!lane.valid()) lane = quad_lane();
        for (uint32_t k = 1; k < 4; ++k)
            result = ir.select(ir.ieq(lane, ir.c32(k)), once((control >> (2u * k)) & 3u), result);
        return result;
    };
    const auto word = [&](uint32_t from) { return ir.quad_broadcast(source, from); };
    const auto on = [&](uint32_t from) { return ir.quad_broadcast_bool(active, from); };
    if (!active.valid()) return {from_table(word), {}};
    if (bound_control) {
        return {from_table([&](uint32_t from) {
                    const Value read = word(from);
                    return ir.select(on(from), read, ir.c32(0));
                }),
                {}};
    }
    const Value shuffled = from_table(word);
    const Value source_active =
        from_table([&](uint32_t from) { return ir.select(on(from), ir.c32(1), ir.c32(0)); });
    return {shuffled, ir.ine(source_active, ir.c32(0))};
}
} // namespace prosper::gpu::ir
