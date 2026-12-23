// AMD 70648 Tables 90/91: DPP16 SRC0 values; EXEC is data, not a mask register here.
#pragma once
#include "gpu/recompiler/ir/ir.hpp"
#include <cstdint>
#include <functional>

namespace prosper::gpu::ir {
class Builder;
// CONFIDENCE: HIGH -- with FI 0, BOUND_CTRL decides what a lane does whose source is missing: before
// the row, or switched off by EXEC. BOUND_CTRL 1 reads zero and writes; BOUND_CTRL 0 does not write
// the lane, and `has_source` is where it does write. Measured on a GFX11.5 GPU for both controls, and
// LLVM's AMDGPUModifierSyntax says the same; AMD 70648 Table 90 states the zero without naming
// BOUND_CTRL. Not measured on GFX10.
struct DppSource {
    Value word;
    Value has_source;   // Invalid when every active lane has a source to read.
};
DppSource dpp_row_shr_source(Builder& ir, Value source, Value active, uint32_t shift,
                             bool bound_control);
// A pixel shader's unbounded ROW_SHR. Without a source the word is this lane's own, for the caller to
// drop when it keeps the old destination.
DppSource dpp_fragment_row_shr_source(Builder& ir, Value source, Value active, uint32_t shift);
DppSource dpp_quad_source(Builder& ir, Value source, Value active, uint32_t control,
                          bool bound_control);
// The same table in a pixel shader, whose quad is not a slice of the lane number. `quad_lane` is
// this invocation's place in it, asked for only when the table names more than one lane. An
// invalid `active` reads every lane as it is.
DppSource dpp_fragment_quad_source(Builder& ir, Value source, Value active, uint32_t control,
                                   bool bound_control, const std::function<Value()>& quad_lane);
} // namespace prosper::gpu::ir
