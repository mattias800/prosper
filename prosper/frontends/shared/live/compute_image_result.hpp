// Questions about one compute image binding whose answer may be "none": which renderer format its
// result has, whether the result is the whole exact 2D image, and what a clear left in it.
//
// They are functions of their own because clang-tidy's bugprone-unchecked-optional-access analyses
// every function that calls a member of std::optional, and needs over 25 minutes for a function as
// long as the dispatch itself. Keep such calls out of execute_item() and finish_dispatch_tail().
#pragma once

#include "diagnostics/perf/perf_ledger.hpp"
#include "gpu/capture/color_target_formats.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "shared/live/live_compute_bound_resources.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace prosper::frontend {

inline std::optional<prosper::gpu::LiveTargetPixelFormat>
storage_target_format(const prosper::gpu::ShaderResource& r) {
    const uint32_t components = r.num_components ? r.num_components : 1;
    if (r.format == prosper::gpu::DataFormat::Unorm8 && components == 4)
        return prosper::gpu::LiveTargetPixelFormat::Rgba8Unorm;
    if (r.format == prosper::gpu::DataFormat::Float16 && components == 4)
        return prosper::gpu::LiveTargetPixelFormat::Rgba16Float;
    if (r.format == prosper::gpu::DataFormat::Float32 && components == 4)
        return prosper::gpu::LiveTargetPixelFormat::Rgba32Float;
    if (r.format == prosper::gpu::DataFormat::Float10_11_11 && (components == 3 || components == 4))
        return prosper::gpu::LiveTargetPixelFormat::R11G11B10Float;
    if (r.format == prosper::gpu::DataFormat::Unorm8 && components == 1)
        return prosper::gpu::LiveTargetPixelFormat::R8Unorm;
    return std::nullopt;
}

// The format `bi`'s result is handed to the renderer in as a CPU snapshot. False: it has none.
inline bool snapshot_result_format(const BoundImage& bi, const prosper::gpu::ShaderResource& r,
                                   prosper::gpu::LiveTargetPixelFormat& format) {
    const auto found = bi.held_integer_target ? bi.held_integer_target : storage_target_format(r);
    if (found) format = *found;
    return found.has_value();
}

// The format of the renderer image that can take the result of `r` on the GPU. False: none can.
inline bool renderer_result_format(const prosper::gpu::ShaderResource& r, bool unorm10_convert,
                                   prosper::gpu::LiveTargetPixelFormat& format) {
    const auto found = unorm10_convert ? prosper::gpu::LiveTargetPixelFormat::Rgba8Unorm
                                       : storage_target_format(r);
    if (found) format = *found;
    return found.has_value();
}

// `bi` was seeded from a renderer target of `format`: remember an integer format (#4713).
inline void hold_integer_target(BoundImage& bi, prosper::gpu::LiveTargetPixelFormat format) {
    const auto* native = prosper::gpu::color_target_format(format);
    if (native && prosper::gpu::color_target_is_integer(*native)) bi.held_integer_target = format;
}

// True when `clear` holds a colour: the image is that colour everywhere and needs no upload.
inline bool record_uniform_clear(BoundImage& bi, const std::optional<std::array<float, 4>>& clear) {
    if (!clear) return false;
    bi.uniform_clear.emplace();
    std::ranges::copy(*clear, bi.uniform_clear->float32);
    return true;
}

// The whole, exact, single-level 2D result of this dispatch for one guest address: the shape proof
// both the renderer destination mirror and the GPU-present scanout mirror (#3915) need before a
// staging result may stand in for the guest bytes.
//
// A guest-backed storage-writeback result is a CANDIDATE; this names the first field that
// disqualifies it (in the order tested), or Accepted. Anything else is not a candidate at all
// (std::nullopt), so the perf census counts results, not every binding. `staged`: the result has a
// staging buffer. `one_layer_array`: a 2D array view of one layer counts as 2D.
inline std::optional<prosper::diagnostics::perf::ExactResultDecline>
exact_result_verdict(const BoundImage& bi, bool staged, bool one_layer_array) {
    using ExactResultDecline = prosper::diagnostics::perf::ExactResultDecline;
    const prosper::gpu::ShaderResource* r = bi.resource;
    if (!r || !r->gpu_addr || r->host_data || !bi.storage_writeback) return std::nullopt;
    if (bi.alias_of != SIZE_MAX) return ExactResultDecline::AliasedBinding;
    if (!bi.exact_storage_bytes()) return ExactResultDecline::InexactStorageBytes;
    if (bi.storage_write_mask) return ExactResultDecline::PartialWriteMask;
    if (bi.mirror_result_to_imported) return ExactResultDecline::MirrorToImported;
    if (bi.prior_output_conflict) return ExactResultDecline::PriorOutputConflict;
    if (bi.final_output_conflict) return ExactResultDecline::FinalOutputConflict;
    if (!(r->img_dim == 1 || (r->img_dim == 5 && one_layer_array)))
        return ExactResultDecline::ImageDim;
    if (r->depth != 1) return ExactResultDecline::Depth;
    if (bi.array_layers != 1) return ExactResultDecline::ArrayLayers;
    if (bi.texel_depth != 1) return ExactResultDecline::TexelDepth;
    if (bi.mip_levels != 1) return ExactResultDecline::MipLevels;
    if (r->sample_count != 1) return ExactResultDecline::Samples;
    if (r->in_mip_tail) return ExactResultDecline::MipTail;
    if (r->mip_chain_base_level) return ExactResultDecline::MipBaseLevel;
    if (r->layer_mip_offset_bytes) return ExactResultDecline::LayerMipOffset;
    if (r->linear_row_pitch_bytes) return ExactResultDecline::LinearPitch;
    if (r->layer_stride_bytes) return ExactResultDecline::LayerStride;
    if (!r->width || !r->height) return ExactResultDecline::ZeroExtent;
    if (!staged) return ExactResultDecline::NoStaging;
    return ExactResultDecline::Accepted;
}

inline bool exact_full_result(const BoundImage& bi, bool staged, bool one_layer_array) {
    return exact_result_verdict(bi, staged, one_layer_array) ==
           prosper::diagnostics::perf::ExactResultDecline::Accepted;
}

// The same, and a candidate that is declined is counted.
inline bool exact_full_result_or_note(const BoundImage& bi, bool staged, bool one_layer_array) {
    const auto verdict = exact_result_verdict(bi, staged, one_layer_array);
    if (!verdict) return false;
    if (*verdict == prosper::diagnostics::perf::ExactResultDecline::Accepted) return true;
    prosper::diagnostics::perf::note_exact_result(*verdict);
    return false;
}

}   // namespace prosper::frontend
