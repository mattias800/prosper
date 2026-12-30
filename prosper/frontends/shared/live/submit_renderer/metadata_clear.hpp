// A colour target cleared by filling its compression metadata, found through the metadata address
// the colour registers bind with the target.
//
// The clear usually reaches a pass through the descriptor that sampled the target before
// (note_rtt_dcc_descriptor). An engine that hands out target memory per frame has no such
// descriptor yet: Super Meat Boy 3D clears its sun shadow mask to white on a new address and lost
// all sunlight in the frames that did.
#pragma once

#include "shared/live/live_renderer_internal.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace prosper::frontend::submit_renderer {

// Tells each retained target that `items` render to where its metadata lies. A clear that was
// written since the target's pixels, before that was known, is applied to it.
void adopt_bound_dcc_planes(RttCache& cache, const std::vector<prosper::gpu::DrawItem>& items,
                            uint32_t render_scale);

// The colour that a pass on a target the renderer does not hold starts from: the metadata's clear,
// when prosper remembers that write and none to the target's own memory after it.
std::optional<std::array<float, 4>>
unheld_target_clear(const RttCache& cache,
                    const prosper::gpu::DrawItem::ColorTargetBinding& binding, uint32_t samples,
                    VkFormat guest_format);

}   // namespace prosper::frontend::submit_renderer
