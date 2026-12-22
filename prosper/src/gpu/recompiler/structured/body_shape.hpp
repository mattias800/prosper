#pragma once
// body_shape.hpp -- what the detectors found in one body, and which layouts that allows. It emits
// nothing.
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/structured/body_request.hpp"

#include <cstddef>
#include <vector>

namespace prosper::gpu::structured {

struct BodyShape {
    std::vector<DivLoop> loops;
    std::vector<ForwardIf> branches;
    // The forward-if scan met control flow it does not model.
    bool detector_refused = false;
    size_t branch_count = 0;   // conditional and unconditional guest branches
    bool has_backedge = false;
    // No guest barrier, so the whole stream may enter the dispatcher.
    bool dispatch_safe = false;
    // More than two branches, and dispatch_safe.
    bool complex_compute = false, complex_graphics = false;
    // A compute branch needs the verdict of the complete guest wave.
    bool exact_compute_wave = false;
    // The conditions for taking that verdict without the dispatcher, and their conjunction.
    bool barriers_are_top_level = false, has_cross_lane_mbcnt = false, wave_ifs_allowed = false;
    bool structured_compute_wave = false;
};

BodyShape describe_body(const SpirvCompute& b, const BodyRequest& q);
void report_body_shape(const SpirvCompute& b, const BodyRequest& q, const BodyShape& shape);

}   // namespace prosper::gpu::structured
