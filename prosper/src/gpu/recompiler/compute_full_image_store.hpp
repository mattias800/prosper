// Does one compute dispatch store every texel of one 2D or 3D image, whatever that image held before?
//
// The renderer refuses a compute program that binds a volume whose guest bytes are out of date. A
// program that overwrites the whole volume never looks at those bytes, so the refusal only loses the
// new content. The same goes for an image in memory where the renderer still holds another target
// (shared/live/target_memory_reuse.hpp). This proof separates the two cases. It is one-sided: a reason
// means "not proved".
//
// The accepted shape is a clear or a fill: every thread runs the same straight code up to an
// unconditional image_store, and each coordinate is `group id * group size + local id` for its own
// axis, with enough groups to reach the image's far edge.
#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace prosper::gpu {

struct ComputeShaderConfig;
struct Rdna2Inst;
struct ShaderResourceTable;

// nullptr when the dispatch is proved to store every texel of the image at `binding`; otherwise a
// literal that names the first part of the proof that failed. `program` is the decoded program from
// its entry. COMPUTE_START_X/Y/Z is not applied by prosper, so groups count from zero here too.
const char* compute_full_image_store_gap(std::span<const Rdna2Inst> program,
                                         const ComputeShaderConfig& config,
                                         const ShaderResourceTable& resources, uint32_t binding);

}   // namespace prosper::gpu
