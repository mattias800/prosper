// indirect_draw.hpp -- turns an indirect draw into the direct draw its argument buffer asks for.
#pragma once

#include <cstdint>

#include "gpu/pm4/command_processor.hpp"

namespace prosper::gpu {

enum class IndirectDrawResult : uint8_t {
    Ready,
    Nothing,   // the arguments ask for no vertices or no instances: hardware draws nothing
    Invalid,   // the arguments cannot be read, or name a draw that cannot exist
};

// Whether `draw` belongs to a *_MULTI packet that turned out to have fewer draws. Like the arguments,
// the count is read at the time of the call. A count that cannot be read ends the series too.
bool past_end_of_indirect_series(const GpuState::Draw& draw);

// Reads `source`'s arguments at the time of the call, so everything that writes them must be done.
// `draw_state` holds the registers the draw runs with. When the draw names user registers for its
// start values, `resolved.state` is a copy of them with the values in place; otherwise it stays
// `source.state`. A direct draw comes back unchanged.
IndirectDrawResult resolve_indirect_draw_arguments(const GpuState& draw_state,
                                                   const GpuState::Draw& source,
                                                   GpuState::Draw& resolved);

}   // namespace prosper::gpu
