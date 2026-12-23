// The renderer keeps some guest colour formats folded into RGBA8 UNORM (backend_color_format): the
// 16-bit UNORM/SNORM, 2_10_10_10 and SNORM8 formats among them. The values survive to eight bits per
// channel and the guest's bits do not. A compute view that reads bits needs those back.
#pragma once
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <cstdint>
#include <vulkan/vulkan_core.h>

namespace prosper::frontend {

// Whether the renderer's texels are the guest's own bits. A BGRA order is undone for readers and an
// sRGB target keeps its encoded bytes. An unrecorded guest format is no evidence of folding.
bool live_target_holds_guest_bits(VkFormat guest_format, VkFormat host_format);

enum class FoldedTarget : uint8_t {
    Unfolded,          // nothing to do: the texels are the guest's, or the view reads numbers
    Restored,          // the snapshot now holds the guest's texels, as an integer format
    OtherAllocation,   // the guest's texel has another size: a stale occupant of reused memory
    Lost               // the view is of this target and its bits cannot be made again
};

// Prepare a CPU snapshot for a sampled view of `view` x `components`. A restored channel has the
// eight bits the renderer kept; it is the nearest value of the guest's format to it.
FoldedTarget restore_folded_target_bits(prosper::gpu::LiveTargetSnapshot& snapshot,
                                        prosper::gpu::DataFormat view, uint32_t components);

}   // namespace prosper::frontend
