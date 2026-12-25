// Which colour targets still own bytes of a sampled depth array.
//
// A layer the depth block never wrote is read from guest memory (render_runner.h, DepthArrayGuestSource),
// which is wrong while a live colour target holds newer pixels of those bytes. Engines recycle that
// memory: Astro Bot puts a 16-layer shadow array over the targets of its opening film. Once the array
// has been written as depth, a target last written before that is a dead tenant.
// CONFIDENCE: MED -- a target with the shape and place of a layer is not one: a game may clear a depth
// layer through a colour view. A clear of the array's memory through a target of another shape, followed
// by depth writes to other layers only, would still read the layer as it was before that clear.
#pragma once

#include <cstddef>
#include <cstdint>

namespace prosper::frontend {
struct RttSurf;
}

namespace prosper::frontend::submit_renderer {

// The generation (persistent_ds_write_generation) of the newest depth write to a layer of the array
// at `base`; zero when none was written. The caller holds BackendPersistentResourceGuard.
uint64_t newest_depth_write_in_array(uint64_t base, uint32_t width, uint32_t height,
                                     uint32_t layers);

// Upper bound of the guest bytes of a colour target: extent padded to whole 256x256 texels (covers any
// 64 KiB swizzle block), 16 bytes for a format without a texel size, every sample of an unresolved
// MSAA target (#3906), or the proven volume span.
uint64_t color_target_guest_bytes(const RttSurf& target);

struct SampledDepthArray {
    uint64_t base = 0, layer_stride = 0;
    uint32_t width = 0, height = 0;
    uint64_t newest_depth_write = 0;   // newest_depth_write_in_array
};

// Whether the target at `target_base` still hides [address, address + bytes) of `array`. An uncertain
// overlap counts as one.
bool color_target_hides_guest_bytes(uint64_t target_base, const RttSurf& target, uint64_t address,
                                    size_t bytes, const SampledDepthArray& array);

}   // namespace prosper::frontend::submit_renderer
