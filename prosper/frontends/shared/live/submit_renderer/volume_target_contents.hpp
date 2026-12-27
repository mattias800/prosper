// What a volume colour target's guest memory holds, for a pass that adds to it (Stray's fog).
//
// A game may fill a volume with a dispatch and then draw into it. The renderer then holds no copy
// of the slices, or one the dispatch has made old. Without these bytes the pass would start from
// its clear colour. For Stray that was opaque black: an extinction of 1.0 in every fog cell, which
// hid the whole scene.
#pragma once

#include "shared/live/live_compute.hpp"
#include "shared/live/live_renderer_internal.hpp"
#include "shared/live/volume_publisher.hpp"
#include "shared/rtt/volume_producer_shape.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace prosper::frontend::submit_renderer {

// The view of one colour slot a pass is about to LOAD.
struct VolumeSlotLoad {
    uint64_t base = 0;
    VkFormat guest_format = VK_FORMAT_UNDEFINED;
    VolumeProducerShape shape;
    uint32_t first_slice = 0, slice_count = 0;
    uint64_t metadata = 0;   // where the target's compression metadata lies; zero: not compressed
};

// Makes the memory of a volume the renderer holds no slice of speak for it: a version memory has not
// seen (a write that reached part of it ended it) is written back first. Null when memory is current,
// else why it is not. A clear of the compression metadata leaves the colour bytes older than the clear.
const char* bring_volume_memory_current(RttCache& cache, bool invalidate_ds, uint64_t base,
                                        uint64_t bytes, SubmissionBatch* batch);

// What a pass starts from: the colour the volume's compression metadata says it was cleared to, else
// the image a dispatch stored it to, while that is still what memory holds, else every slice read from
// memory, rows tight.
struct VolumeStart {
    std::optional<std::array<float, 4>> clear;
    LiveComputeImageImport image;
    std::vector<uint8_t> texels;
};

// Nothing when the renderer already holds the view's slices or the memory cannot be read as this
// target (which is reported). May drain guest writes and so erase entries of `cache`. `batch`:
// recorded work not submitted yet, which may have drawn it.
VolumeStart volume_target_contents(RttCache& cache, bool invalidate_ds, const VolumeSlotLoad& load,
                                   SubmissionBatch* batch);

}   // namespace prosper::frontend::submit_renderer
