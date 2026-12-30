// Storage images that one dispatch leaves to the next instead of writing them to guest memory.
//
// A game may fill one image with hundreds of dispatches in a row. Copying the image to guest memory
// after each of them is wasted: the next one replaces the copy before anybody can read it. The executor
// knows the next dispatch, so it decides here; the compute backend keeps the image (#5775).
// Rules: docs/gpu/DEFERRED_GUEST_RESULTS.md, "A run of dispatches that write one image".
#pragma once

#include "gpu/execute/producer_taint.hpp"
#include <cstdint>
#include <vector>

namespace prosper::gpu {
struct ComputeItem;

// Shared by the two dispatches: ComputeItem::gives of the first and ComputeItem::takes of the second.
struct ResultHandover {
    std::vector<uint64_t> images;   // guest addresses the second dispatch takes over
    // Set by the backend. `left`: the first dispatch ran, and guest memory lacks at least one of the
    // images. `taken`: the second one reached the GPU with them and answers for them from there on.
    bool left = false;
    bool taken = false;
    bool outstanding() const { return left && !taken; }
};

// Smaller images cost less to copy than it costs to look ahead for them.
inline constexpr uint64_t kSmallestHandedOverImage = uint64_t{1} << 20;

bool result_handover_enabled();   // PROSPER_WRITE_BACK_EVERY_DISPATCH=1 turns it off

// Whether it is worth preparing the next dispatch early: `item` writes an image that could be left.
bool may_leave_images(const ComputeItem& item);

// The images of `first` that `next`, run directly after it, takes over. `read_early`: guest bytes read
// while `next` was prepared, before `first` ran. Empty when `next` cannot be used as it was prepared, or
// when it reads one of the images in another way than through the same descriptor.
std::vector<uint64_t> images_taken_over(const ComputeItem& first, const ComputeItem& next,
                                        const std::vector<GuestByteRange>& read_early);

// `item` with no group left: it takes the images and writes them to guest memory, nothing else.
ComputeItem write_back_only(ComputeItem item);
}   // namespace prosper::gpu
