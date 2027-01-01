// image_rewrites.hpp -- a kept image whose guest memory prosper itself wrote again needs no comparison.
//
// Comparing it reads the whole image twice on the CPU and only pays when the same bytes were written
// again. Where the GPU shares its memory with the CPU it refills the image from guest memory faster
// than that.
#pragma once
#include "gpu/diagnostics/recent_guest_writes.hpp"
#include "gpu/execute/gpu_execute.hpp"

#include <algorithm>
#include <cstdint>

namespace prosper::frontend {

// When an image was last known to hold what guest memory holds: in the journal of this submission's
// writes, and in the order of all writes of prosper.
struct ImageValidation : prosper::gpu::GuestGpuWriteSnapshot {
    uint64_t serial = 0;
    ImageValidation() = default;
    // NOLINTNEXTLINE(google-explicit-constructor): it is that snapshot, with the time it was taken
    ImageValidation(const prosper::gpu::GuestGpuWriteSnapshot& snapshot)
        : GuestGpuWriteSnapshot(snapshot), serial(prosper::gpu::latest_guest_write_serial()) {}
};

// Says for each use of an image whether prosper wrote its bytes again since the last one. An image that
// this happens to repeatedly is watched instead of copied: the watch says for nothing that a second use
// finds the same bytes.
class ImageRewrites {
public:
    bool written_again(ImageValidation& valid, uint64_t address, uint64_t bytes) {
        const uint64_t newest = prosper::gpu::latest_guest_write_serial();
        again_ = valid.serial && prosper::gpu::recent_guest_write_serial(
                                     address, bytes, valid.serial, /*changed=*/true) != 0;
        if (again_)
            times_ = std::min(times_ + 1, 2u);
        else if (valid.serial)
            valid.serial = newest;   // so that the next question looks at later writes only
        return again_;
    }
    bool repeatedly() const { return again_ && times_ == 2; }

private:
    uint32_t times_ = 0;
    bool again_ = false;
};

}   // namespace prosper::frontend
