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
#include "shared/live/folded_target_bits.hpp"
#include "shared/live/live_compute_bound_resources.hpp"
#include "shared/live/live_target_format.hpp"
#include "shared/live/storage_dcc_plane.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace prosper::frontend {

// The format `bi`'s result is handed to the renderer in as a CPU snapshot. False: it has none.
inline bool snapshot_result_format(const BoundImage& bi, const prosper::gpu::ShaderResource& r,
                                   prosper::gpu::LiveTargetPixelFormat& format) {
    const auto found = bi.held_bytes_target ? bi.held_bytes_target : storage_target_format(r);
    if (found) format = *found;
    return found.has_value();
}

// The renderer gets this result as pixels in host memory, in `format`: no copy on the GPU brings it
// there. Asked twice, because the row-major bytes have to be brought to the host for it.
inline bool renderer_takes_cpu_snapshot(const BoundImage& bi, const prosper::gpu::ShaderResource& r,
                                        prosper::gpu::LiveTargetPixelFormat& format) {
    return bi.storage && !bi.mirror_destination.valid() && !bi.mirror_destination_recorded &&
           !bi.mirror_result_to_imported && r.width && r.height && r.depth == 1 && !r.in_mip_tail &&
           !r.layer_mip_offset_bytes && !r.mip_chain_base_level &&
           snapshot_result_format(bi, r, format);
}

// Guest memory holds the published result too, as the same bytes, and a reader that cannot use the
// UNORM16 image may take it from there (see draw_reads_guest_memory_instead).
inline bool result_is_also_in_guest_memory(const BoundImage& bi,
                                           const prosper::gpu::ShaderResource& r) {
    const auto format = bi.held_bytes_target ? bi.held_bytes_target : storage_target_format(r);
    return format && live_target_is_wide_unorm(*format);
}

// `bi`, a store through the view `r`, was seeded from a renderer target of `format`: remember one
// that keeps the guest's bytes, so the result goes back into it in that format (#4713).
//
// A wide UNORM target does not take back the result of a view that has a renderer format of its
// own: the next reader has a view of that kind, and the wide image would give it other numbers.
inline void hold_target_bytes(BoundImage& bi, const prosper::gpu::ShaderResource& r,
                              prosper::gpu::LiveTargetPixelFormat format) {
    const auto* native = prosper::gpu::color_target_format(format);
    if (!native || !prosper::gpu::color_target_keeps_bytes(*native)) return;
    if (live_target_is_wide_unorm(format) && storage_target_format(r)) return;
    bi.held_bytes_target = format;
}

// The storage image of `bi` and a renderer image of `target` have one Vulkan format, so each is a raw
// copy of the other. R11 is held as its packed word, and is copied through a buffer.
inline bool copies_renderer_texels(const BoundImage& bi, VkFormat storage,
                                   prosper::gpu::LiveTargetPixelFormat target) {
    if (bi.packed_r11_storage) return target == prosper::gpu::LiveTargetPixelFormat::R11G11B10Float;
    return (bi.native_float_storage || bi.native_uint_storage) && storage != VK_FORMAT_UNDEFINED &&
           live_target_pixel_format_vk(target) == storage;
}

// A raw copy of the renderer's image gives `bi` the texels that guest memory would: the formats may
// differ where a texel has the same size. The guest puts another surface where an older target was.
inline bool seeds_from_renderer_texels(const BoundImage& bi, VkFormat storage,
                                       const prosper::gpu::LiveTargetImageImport& source) {
    if (copies_renderer_texels(bi, storage, source.format)) return true;
    const auto guest = static_cast<VkFormat>(source.guest_format);
    const auto* held = prosper::gpu::color_target_format(source.format);
    return held && (bi.native_float_storage || bi.native_uint_storage) &&
           live_target_holds_guest_bits(guest, live_target_pixel_format_vk(source.format)) &&
           !guest_format_is_bgra_integer(guest) &&
           std::ranges::any_of(prosper::gpu::kColorTargetFormats, [&](const auto& row) {
               return live_target_pixel_format_vk(row.live) == storage && row.bytes == held->bytes;
           });
}

// The format of the renderer image that can take the result of `r` on the GPU. False: none can, or
// `mapped` is set and only a CPU snapshot carries it over.
inline bool renderer_result_format(const BoundImage& bi, const prosper::gpu::ShaderResource& r,
                                   VkFormat storage, prosper::gpu::LiveTargetPixelFormat& format,
                                   bool& mapped) {
    const auto found = bi.held_bytes_target ? bi.held_bytes_target : storage_target_format(r);
    mapped = found.has_value();
    if (!mapped) return false;
    format = *found;
    return format == prosper::gpu::LiveTargetPixelFormat::Rgba8Unorm ||
           copies_renderer_texels(bi, storage, format);
}

// True when `clear` holds a colour: the image is that colour everywhere and needs no upload.
inline bool record_uniform_clear(BoundImage& bi, const std::optional<std::array<float, 4>>& clear) {
    if (!clear) return false;
    bi.uniform_clear.emplace();
    std::ranges::copy(*clear, bi.uniform_clear->float32);
    return true;
}

// How a storage image starts out when its metadata says the game cleared it to zero. Its texels in
// guest memory are what was there before the clear, so a program that reads it, or that leaves some
// texels unwritten, must not see them.
enum class StorageClear : uint8_t {
    None,   // the metadata does not say so: guest memory holds the texels
    Image,   // recorded in `bi`: the GPU clears the image, nothing is uploaded
    Texels,   // the image does not hold the guest's own texels, or only some results go back:
    // convert zero texels like any other source
};
inline StorageClear record_storage_clear(BoundImage& bi, const prosper::gpu::ShaderResource& r,
                                         bool from_renderer) {
    // One level of one 2D layer, or a whole volume: the metadata of any other view also describes
    // texels outside it.
    if (from_renderer || !bi.storage || bi.imported || !r.compression_enabled ||
        !(r.img_dim == 2u || ((r.img_dim == 1u || r.img_dim == 5u) && r.depth == 1u)) ||
        r.declared_mip_levels != 1u || r.in_mip_tail || r.layer_stride_bytes ||
        r.layer_mip_offset_bytes || !storage_dcc_plane_is_zero_clear(bi.dcc) ||
        prosper::gpu::classify_compression_metadata_kind(prosper::gpu::MetadataKindRequest{
            r.metadata_addr, r.gpu_addr, r.format, r.num_components, r.img_dim}) ==
            prosper::gpu::CompressionMetadataKind::Htile)
        return StorageClear::None;
    if (!bi.exact_storage_bytes() || bi.storage_write_mask) return StorageClear::Texels;
    bi.uniform_clear.emplace();   // all-zero bits: zero in every format
    return StorageClear::Image;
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
