// AMD 70648 Tables 90/91: DPP16 SRC0 values; EXEC is data, not a mask register here.
#pragma once
#include "gpu/recompiler/ir/ir.hpp"
#include <cstdint>
#include <functional>

namespace prosper::gpu::ir {
class Builder;
struct DppRowSource {
    Value word;
    Value in_bounds;
};
// The caller keeps the BC0 write predicate separate from FI0 source zeroing.
DppRowSource dpp_row_shr_source(Builder& ir, Value source, Value active, uint32_t shift,
                                bool bound_control);
// A pixel shader's unbounded ROW_SHR. `in_bounds` is also false when the source lane is off, and the
// word is then this lane's own, for the caller to drop when it keeps the old destination.
DppRowSource dpp_fragment_row_shr_source(Builder& ir, Value source, Value active, uint32_t shift);
Value dpp_quad_source(Builder& ir, Value source, Value active, uint32_t control);
// The same table in a pixel shader, whose quad is not a slice of the lane number. `quad_lane` is
// this invocation's place in it, asked for only when the table names more than one lane. An
// invalid `active` reads every lane as it is.
Value dpp_fragment_quad_source(Builder& ir, Value source, Value active, uint32_t control,
                               const std::function<Value()>& quad_lane);
} // namespace prosper::gpu::ir
