#include "shared/live/address_store_publish.hpp"
#include "shared/live/bridged_image_copy.hpp"
#include "shared/live/compute_wait_census.hpp"
#include "shared/live/compressed_base_proof.hpp"
#include "shared/live/compute_image_result.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/output_write_notify.hpp"
#include "shared/live/storage_dcc_plane.hpp"
#include "shared/live/storage_load_census.hpp"
#include "diagnostics/perf/perf_ledger.hpp"   // #3891: shader-compile alarm
#include "diagnostics/perf/submit_stages.hpp"
#include "diagnostics/perf/wave64_refusal.hpp"
#include "shared/compute/storage_write_mask_spirv.hpp"
#include "shared/diagnostics/trip_bound_witness.hpp"
#include "shared/compute/compute_authority_live_census.hpp"
#include "shared/compute/compute_image_borrow_census.hpp"
#include "shared/compute/compute_fence_wait.hpp"
#include "shared/compute/kept_guest_inputs.hpp"
#include "shared/compute/host_image_census.hpp"
#include "shared/compute/native_bc_compute.hpp"
#include "gpu/memory/guest_memory_table.hpp"
#include "shared/compute/in_place_windows.hpp"
#include "shared/compute/stated_output.hpp"
#include "shared/compute/declined_mip_chain.hpp"
#include "shared/compute/mapped_buffer_run.hpp"
#include "shared/compute/null_texture.hpp"
#include "shared/compute/write_watch_settings.hpp"
#include "shared/compute/storage_materialize_census.hpp"
#include "shared/compute/compute_timing_selector.hpp"
#include "diagnostics/env_submit.hpp"
#include "diagnostics/exit_census.hpp"
#include "diagnostics/transfer_pressure.hpp"
#include "shared/compute/buffer_arena_registry.hpp"
#include "shared/compute/compute_transfer_gate_stats.hpp"
#include "shared/compute/image_handoff.hpp"
#include "shared/compute/gpu_retile_census.hpp"
#include "shared/compute/parent_scan.hpp"
#include "shared/compute/print_resources.hpp"
#include "shared/compute/compute_phase_attribution.hpp"
#include "shared/compute/linear_image_pitch.hpp"
#include "shared/live/borrowed_seed_copy.hpp"
#include "shared/live/submit_renderer/texture_heap_binding.hpp"
#include "shared/live/layered_image_sources.hpp"
#include "shared/live/compute_alias_census.hpp"
#include "shared/live/dispatch_repeats.hpp"
#include "shared/live/left_images.hpp"
#include "shared/live/gpu_home_copies.hpp"
#include "gpu/execute/queue_submitter_vk.hpp"
#include "shared/live/home_copy_census.hpp"
#include "shared/live/idle_compute_memory.hpp"
#include "shared/live/kept_retile_output.hpp"
#include "shared/live/miss_note_buffer.hpp"
#include "shared/live/native_storage_format.hpp"
#include "shared/live/live_compute_bound_resources.hpp"
#include "shared/live/cleared_depth_array.hpp"
#include "shared/live/sampled_clear_color.hpp"
#include "shared/live/pipeline_observe_hook.hpp"
#include "shared/compute/compute_buffer_timing.hpp"
#include "shared/compute/compute_transfer_gate_census.hpp"
#include "shared/compute/storage_image_alias_plan.hpp"
#include "shared/compute/sampled_float16_view.hpp"
#include "shared/live/decode_scratch.hpp"  // pooled full-surface intermediates (#3309's mechanism)
#include "shared/live/cpu_rtt_snapshot_pool.hpp"
#include "shared/live/compute_image_decline.hpp"
#include "shared/live/compute_view_swizzle.hpp"
#include "shared/live/folded_target_bits.hpp"
#include "shared/live/chain_level_seeds.hpp"
#include "shared/live/chain_level_sources.hpp"
#include "shared/live/live_target_format.hpp"
#include "shared/live/uint10_11_11_upload.hpp"
#include "shared/live/staging_mirror_copy.hpp"
#include "shared/live/bgra_seed_scratch.hpp"
#include "shared/live/indirect_dispatch.hpp"   // #3656
#include "shared/live/gpu_retile.hpp"
#include "shared/live/volume_seed.hpp"
#include "shared/present/compute_scanout.hpp"   // #3915: GPU-present mirror of a compute-written display buffer
#include "shared/rtt/rtt_scale.hpp"
#include "shared/rtt/rtt_authority.hpp"
#include "shared/rtt/depth_plane_view.hpp"
#include "shared/device/pipeline_cache_file.hpp"  // #3425: one checked envelope for both stages
#include "shared/device/vulkan_device_select.hpp"
#include "shared/device/float_device.hpp"
#include "shared/device/image_robustness.hpp"  // #3531: the recompiler's OOB image-read contract
#include "shared/texture/write_watch_census.hpp"
#include "shared/texture/write_watch_policy.hpp"
#include "diagnostics/env_numeric.hpp"   // #3253: a typo must not select a different setting
#include "diagnostics/env_cache.hpp"     // process-lifetime opt-out for direct storage detile
#include "shared/perf/performance_capture.hpp"      // bounded F8 post-trigger compute timing
#include "shared/perf/performance_timing_policy.hpp" // F8 measures without enabling verbose timing logs

#include "gpu/memory/idle_memory_release.hpp"
#include "gpu/texture/srgb_views_vk.hpp"
#include "gpu/texture/bc_decode.hpp"
#include "gpu/diagnostics/vk_object_names.hpp"   // #3578
#include "diagnostics/watch_list.hpp"   // strict opt-in address trace
#include "diagnostics/diag_ratelimit.hpp"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/diagnostics/gpu_memory_budget_vk.hpp"  // #3533: how much of the heap does prosper hold?
#include "gpu/diagnostics/gpu_breadcrumbs_vk.hpp"    // PROSPER_GPU_BREADCRUMBS: where did the GPU stop?
#include "gpu/diagnostics/gpu_labels_vk.hpp"         // PROSPER_GPU_LABELS: guest-meaningful command labels
#include "gpu/diagnostics/memory_placement_log.hpp"  // #3888: GPU-only images prefer VRAM
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/graphics_execution_activity.hpp"
#include "gpu/execute/host_read_barrier.hpp"  // #3249: a host read of a dispatch result needs an availability op
#include "gpu/execute/renderer_volume_publication.hpp"   // #4625
#include "gpu/execute/float_controls_probe.hpp"  // #3479: the device gate on SignedZeroInfNanPreserve
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_cf9200_contract.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/recompiler/spirv_builder.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/resources/volume_chain_upload.hpp"   // volume-tail chain staging/upload (#4842)
#include "gpu/resources/atomic_image_staging.hpp"  // #3195: the LOGICAL/PHYSICAL atomic-image extent split
#include "gpu/resources/image_identity.hpp"
#include "gpu/resources/compressed_source_authority.hpp"
#include "gpu/resources/spirv_storage_match.hpp"  // #3204: SPIR-V/guest storage agreement  // #3204: named image-identity predicates
#include "gpu/texture/tile.hpp"
#include "gpu/capture/writer_provenance.hpp"
#include "gpu/memory/guest_memory_import_vk.hpp"
#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/gpu_result_read_census.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "hle/memory/guest_memory_topology.hpp"
#include "host/platform/gpu_submit_gate.hpp"  // #3225: refuse submits once the frontend shuts down

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <set>
#include <unordered_set>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define PROSPER_HAVE_TARGET_F16C 1
#endif
#include "shared/compute/compute_buffer_bytes.hpp"

// The VideoOut buffer registry (hle_graphics.cpp). #3915 asks whether a storage result is a display buffer.
extern "C" int prosper_vo_buffer_count();
extern "C" uint64_t prosper_vo_buffer_addr(int i);
#include "shared/live/compute_wave_admission.hpp"
#include "shared/live/live_compute_storage_codec.hpp"
#include "shared/live/slow_pipeline_note.hpp"
#include "shared/live/linear_store_in_place.hpp"
#include "shared/live/renderer_cpu_copies.hpp"
#include "shared/live/tail_store_in_place.hpp"
#include "shared/live/traced_program_dump.hpp"

namespace prosper::frontend {

bool compute_pipeline_cache_blob_compatible(
    const uint8_t* blob, size_t blob_bytes,
    uint32_t vendor_id, uint32_t device_id,
    const uint8_t* pipeline_cache_uuid, size_t uuid_bytes) {
    // VkPipelineCacheHeaderVersionOne is a serialized five-field prefix. Avoid casting untrusted
    // file bytes to the structure so short and unaligned files are rejected before any read.
    // The decode itself lives in PipelineCacheFile so the graphics and compute paths cannot drift
    // apart; this wrapper keeps the exported name and its own regression coverage.
    if (!blob || !pipeline_cache_uuid || uuid_bytes != VK_UUID_SIZE) return false;
    PipelineCacheFile identity;
    identity.device.vendorID = vendor_id;
    identity.device.deviceID = device_id;
    std::memcpy(identity.device.pipelineCacheUUID, pipeline_cache_uuid, VK_UUID_SIZE);
    return identity.compatible(std::span<const uint8_t>(blob, blob_bytes));
}

LiveComputeBufferDescriptorPlan plan_live_compute_buffer_descriptors(
    const std::vector<prosper::gpu::SpirvDescriptorBinding>& descriptors,
    const prosper::gpu::ShaderResourceTable* resources,
    bool descriptor_indexing_support) {
    using namespace prosper::gpu;
    LiveComputeBufferDescriptorPlan plan;
    plan.bindings.reserve(descriptors.size());
    if (!resources) return plan;

    uint64_t total = 0;
    for (const SpirvDescriptorBinding& descriptor : descriptors) {
        if (descriptor.kind != SpirvDescriptorKind::StorageBuffer) return plan;

        const ShaderResource* resource = resources->by_binding(descriptor.binding);
        if (!resource || !valid_shader_buffer_table_contract(*resource)) return plan;
        const uint32_t runtime_count = resource->table_index_count
            ? resource->table_index_count : 1u;
        const bool array = resource->table_index_count != 0u;
        if (descriptor.descriptor_count == kDescriptorArityUnknown ||
            (array && descriptor.descriptor_count != runtime_count) ||
            (!array && descriptor.descriptor_count != 1u) ||
            (array &&
             (!descriptor_indexing_support ||
              ((descriptor.writable || descriptor.atomic_access) && !resource->guest_table))))
            return plan;
        if (total + runtime_count > UINT32_MAX) return plan;

        plan.bindings.push_back({static_cast<size_t>(total), runtime_count});
        total += runtime_count;
    }
    plan.total_descriptor_count = static_cast<uint32_t>(total);
    plan.valid = true;
    return plan;
}

namespace {

std::atomic<uint64_t> g_buffer_gpu_result_skips{0};
std::atomic<uint64_t> g_compute_storage_transfer_seeds{0};
std::atomic<uint64_t> g_in_place_buffers{0};
std::atomic<bool> g_chain_on_own_device_for_test{false};
std::atomic<uint64_t> g_dcc_post_writeback_promotions{0};

// #3155 write-watch promotion census (see shared/texture/write_watch_census.hpp for why it is
// counted from inside the decision rather than by interposing on memcmp).
//
// Counting is unconditional; only the report is gated on PROSPER_WATCH_PROMOTE_CENSUS. Unlike the
// alias census above -- whose counters are deliberately non-atomic because it instruments a
// per-dispatch path it must not perturb -- these fire at most a few times per cached resource, on
// a path whose expensive branch is a multi-megabyte memcmp, so a relaxed atomic add is free by
// comparison and lets a test read the totals from another thread.
prosper::frontend::WriteWatchCensus g_write_watch_census;

bool write_watch_census_report_enabled() {
    static const bool on = std::getenv("PROSPER_WATCH_PROMOTE_CENSUS") != nullptr;
    return on;
}

void report_write_watch_census() {
    // 1 KiB, not 512: the two lines carry thirteen counters plus three MiB figures, which fits 512
    // only while the counters stay under about ten digits. Truncation is graceful but silently
    // drops the second line, which is the one carrying the cost partition.
    char line[1024];
    const size_t used = prosper::frontend::format_write_watch_census(
        g_write_watch_census.snapshot(), line, sizeof line);
    if (used) std::fwrite(line, 1, used, stderr);
}

// #3307 compute->graphics image borrow census. Same contract as the write-watch census above:
// counting is unconditional (a handful of relaxed adds per import, against a path whose alternative
// is a multi-megabyte detile), only the report is gated. See
// shared/compute/compute_image_borrow_census.hpp for why every decline branch is counted rather
// than the one a status doc guessed at.
prosper::frontend::ComputeImageBorrowCensus g_image_borrow_census;

// The census stores both query results as bare ordinals so its header can stay free of every
// dependency these two enums drag in. Pin the mapping where both are visible: a renumbering
// upstream would otherwise silently re-label every authority bucket without touching a line here.
static_assert(static_cast<uint8_t>(prosper::gpu::GuestGpuWriteQuery::Unchanged) == 0);
static_assert(static_cast<uint8_t>(prosper::gpu::GuestGpuWriteQuery::Overlap) == 1);
static_assert(static_cast<uint8_t>(prosper::gpu::GuestGpuWriteQuery::Unknown) == 2);
static_assert(static_cast<uint8_t>(prosper::host::GuestWriteWatchQuery::Unchanged) == 0);
static_assert(static_cast<uint8_t>(prosper::host::GuestWriteWatchQuery::Dirty) == 1);
static_assert(static_cast<uint8_t>(prosper::host::GuestWriteWatchQuery::Unknown) == 2);

bool image_borrow_census_report_enabled() {
    static const bool on = std::getenv("PROSPER_COMPUTE_BORROW_CENSUS") != nullptr;
    return on;
}

void report_image_borrow_census() {
    // Sized by the header against a saturated census rather than by estimate: 2 KiB was thinner
    // than its own comment implied -- four lines with every bucket and every key field non-zero
    // reach roughly 1.7 KiB at seven-digit counters and exceed 2 KiB at nine, which would drop the
    // producer partition exactly when the run had enough traffic to be worth reading. The formatter
    // also announces truncation now, so a short report cannot read as an absent line.
    char line[prosper::frontend::compute_image_borrow_census_report_bytes];
    const size_t used = prosper::frontend::format_compute_image_borrow_census(
        g_image_borrow_census.snapshot(), line, sizeof line);
    if (used) std::fwrite(line, 1, used, stderr);
}

std::atomic<uint64_t> g_dcc_forced_seed_allocation_reuses{0};
std::atomic<uint64_t> g_dcc_post_writeback_replacements{0};
std::atomic<bool> g_fail_next_storage_readback_for_test{false};
std::function<void(uint32_t, const uint8_t*, size_t)> g_image_readback_observer_for_test;
std::function<void()> g_before_image_publish_observer_for_test;
std::atomic<bool> g_fail_next_buffer_readback_for_test{false};
std::atomic<bool> g_fail_next_indirect_readback_for_test{false};
std::atomic<bool> g_leave_next_dcc_metadata_compressed_for_test{false};
std::atomic<bool> g_disable_next_dcc_allocation_reuse_for_test{false};
std::atomic<bool> g_limit_next_image_replacement_for_test{false};
std::atomic<bool> g_zero_next_cold_storage_snapshot_minimum_for_test{false};
std::atomic<bool> g_force_next_image_result_host_fallback_for_test{false};
std::atomic<bool> g_fail_next_image_result_buffer_retain_for_test{false};
std::atomic<int> g_forced_queue_submit_result_for_test{VK_SUCCESS};   // of the next submit only
std::atomic<VkResult> g_next_retile_allocation_for_test{VK_SUCCESS};
std::atomic<VkResult> g_next_retile_mapping_for_test{VK_SUCCESS};
std::atomic<uint64_t> g_live_compute_queue_submit_attempts{0};
// These are independent diagnostic totals, not a synchronization or ownership protocol. Keep
// relaxed operations in one place so observing them never adds ordering to the hot dispatch path.
struct RttMirrorCounter {
    std::atomic<uint64_t> count{0};
    uint64_t add() { return count.fetch_add(1, std::memory_order_relaxed) + 1; }
    uint64_t value() const { return count.load(std::memory_order_relaxed); }
};
struct RttDestinationCensus {
    RttMirrorCounter candidates, borrowed, recorded, published, failed;
    RttMirrorCounter r11_source_seed_recorded, rgba16_source_seed_recorded, bgra_source_seed_recorded;
    RttMirrorCounter r8_source_seed_recorded, raw_source_seed_recorded;
    LiveComputeRttDestinationMirrorCounters snapshot() const {
        return {candidates.value(),
                borrowed.value(),
                recorded.value(),
                published.value(),
                failed.value(),
                r11_source_seed_recorded.value(),
                rgba16_source_seed_recorded.value(),
                bgra_source_seed_recorded.value(),
                r8_source_seed_recorded.value(),
                raw_source_seed_recorded.value()};
    }
};
RttDestinationCensus& rtt_destination_census() {
    static constinit RttDestinationCensus census{};
    // The destination borrow is the ONLY way a render target that has fallen to CPU-only authority
    // regains GPU authority: the seed import requires `gpu_valid`, and the mirror-back that would
    // set it requires the seed import, so without this path the state is a latch. Its counters
    // existed already but printed only under an active F8 perf capture, every sixteenth candidate
    // -- so on an ordinary run nothing could say whether the escape hatch was ever attempted.
    static const bool once = [] {
        prosper::diagnostics::register_census("PROSPER_NO_RTT_DESTINATION_CENSUS", [] {
            const auto t = rtt_destination_census().snapshot();
            if (!t.candidates) return false;
            std::fprintf(stderr,
                "[rtt-destination] RUN TOTAL candidates=%llu borrowed=%llu recorded=%llu "
                "published=%llu failed=%llu\n",
                (unsigned long long)t.candidates, (unsigned long long)t.borrowed,
                (unsigned long long)t.recorded, (unsigned long long)t.published,
                (unsigned long long)t.failed);
            destination_refusal_census().report(
                "[rtt-destination-refused] RUN TOTAL why a compute result could not go back "
                "into the renderer's device image:");
            std::fflush(stderr);
            return true;
        });
        return true;
    }();
    (void)once;
    return census;
}
thread_local uint64_t g_perf_compute_gpu_timestamp_samples = 0;
thread_local double g_perf_compute_gpu_device_ms = 0.0;
thread_local double g_perf_compute_gpu_shader_ms = 0.0;
thread_local double g_perf_compute_gpu_pre_ms = 0.0;
thread_local double g_perf_compute_gpu_storage_copy_ms = 0.0;
thread_local double g_perf_compute_gpu_image_transfer_ms = 0.0;
thread_local double g_perf_compute_gpu_retile_ms = 0.0;
thread_local double g_perf_compute_gpu_compare_ms = 0.0;
thread_local double g_perf_compute_gpu_restore_ms = 0.0;
thread_local double g_perf_compute_setup_ms = 0.0;
thread_local double g_perf_compute_pipeline_ms = 0.0;
thread_local double g_perf_compute_dispatch_wait_ms = 0.0;
thread_local double g_perf_compute_writeback_ms = 0.0;
thread_local double g_perf_compute_cleanup_ms = 0.0;

// #3948 stage 0: one dispatch's GPU device time into the perf ledger. `raw_ticks` is end - start
// before masking to the queue's valid timestamp bits.
void note_ledger_compute_device_ticks(uint64_t raw_ticks, uint32_t valid_bits, float period_ns) {
    if (!valid_bits || period_ns <= 0.0f) return;
    const uint64_t mask = valid_bits >= 64 ? UINT64_MAX : ((uint64_t{1} << valid_bits) - 1u);
    prosper::diagnostics::perf::add(
        prosper::diagnostics::perf::Counter::GpuDeviceNsCompute,
        static_cast<uint64_t>(static_cast<double>(raw_ticks & mask) * period_ns));
    prosper::diagnostics::perf::add(prosper::diagnostics::perf::Counter::GpuDeviceSamplesCompute);
}

VkFormat sampled_snorm_vk_format(prosper::gpu::DataFormat format, uint32_t components) {
    const bool wide = format == prosper::gpu::DataFormat::Snorm16;
    switch (components) {
        case 1: return wide ? VK_FORMAT_R16_SNORM : VK_FORMAT_R8_SNORM;
        case 2: return wide ? VK_FORMAT_R16G16_SNORM : VK_FORMAT_R8G8_SNORM;
        case 4: return wide ? VK_FORMAT_R16G16B16A16_SNORM : VK_FORMAT_R8G8B8A8_SNORM;
        default: return VK_FORMAT_UNDEFINED;
    }
}

// The exact R11G11B10 storage lowering deliberately writes packed words through R32_UINT to avoid
// driver-dependent float rounding. Vulkan image copies are bit-preserving between these equal-size
// uncompressed texel formats, so a later B10G11R11 sampled image may be seeded without round-tripping
// 33 MiB through guest memory. Uint8 and Uint16 storage images are the other deliberate cross-view
// cases: GTA V writes integer texels and immediately samples those same bits as normalized values.
// Their images are created mutable and leased through compatible UNORM views without a copy.
VkFormat compute_transfer_storage_vk_format(prosper::gpu::DataFormat format,
                                            uint32_t components) {
    if (format == prosper::gpu::DataFormat::Float10_11_11 && components == 3)
        return VK_FORMAT_R32_UINT;
    return native_storage_vk_format(format, components);
}

bool compute_transfer_vk_formats_bit_compatible(prosper::gpu::DataFormat format,
                                                uint32_t components,
                                                VkFormat storage_format,
                                                VkFormat sampled_format) {
    return storage_format == sampled_format ||
        (format == prosper::gpu::DataFormat::Float10_11_11 && components == 3 &&
         storage_format == VK_FORMAT_R32_UINT &&
         sampled_format == VK_FORMAT_B10G11R11_UFLOAT_PACK32) ||
        // GTA V writes a depth-like transition surface through R32_UINT and reads the same four
        // bytes through an R32_SFLOAT sampled descriptor. This is an exact equal-width image copy;
        // no numeric conversion or relaxed component/extent matching is involved.
        (format == prosper::gpu::DataFormat::Float32 && components == 1 &&
         storage_format == VK_FORMAT_R32_UINT &&
         sampled_format == VK_FORMAT_R32_SFLOAT);
}

bool native_storage_image_create_supported(VkPhysicalDevice physical, VkFormat format,
                                           VkImageType image_type, uint32_t width,
                                           uint32_t height, uint32_t depth,
                                           uint32_t array_layers,
                                           VkImageUsageFlags extra_usage = 0) {
    if (!physical || format == VK_FORMAT_UNDEFINED || !width || !height || !depth ||
        !array_layers)
        return false;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | extra_usage;
    struct FormatPropKey {
        VkFormat format;
        VkImageType image_type;
        VkImageUsageFlags usage;
        bool operator==(const FormatPropKey& o) const {
            return format == o.format && image_type == o.image_type && usage == o.usage;
        }
    };
    struct FormatPropEntry {
        FormatPropKey key{};
        VkImageFormatProperties properties{};
        bool success = false;
        bool valid = false;
    };
    constexpr size_t kCacheSize = 32;
    thread_local std::array<FormatPropEntry, kCacheSize> cache{};
    const FormatPropKey key{format, image_type, usage};
    const size_t slot = (static_cast<size_t>(format) ^ static_cast<size_t>(image_type) ^
                         static_cast<size_t>(usage)) % kCacheSize;
    FormatPropEntry& entry = cache[slot];
    if (!entry.valid || !(entry.key == key)) {
        entry.key = key;
        entry.success = vkGetPhysicalDeviceImageFormatProperties(
            physical, format, image_type, VK_IMAGE_TILING_OPTIMAL,
            usage, 0, &entry.properties) == VK_SUCCESS;
        entry.valid = true;
    }
    if (!entry.success) return false;
    return width <= entry.properties.maxExtent.width &&
           height <= entry.properties.maxExtent.height &&
           depth <= entry.properties.maxExtent.depth &&
           array_layers <= entry.properties.maxArrayLayers;
}

// Storage images use an RGBA32_UINT interchange surface so format conversion remains bit-exact on
// readback. A valid 10K x 2K single-channel PS5 surface consequently expands from 40 MiB of guest
// memory to 320 MiB on the host. Keep a hard allocation guard, but leave enough room for one such
// console-sized resource instead of rejecting it solely because of the interchange representation.
constexpr VkDeviceSize kMaxComputeImageBytes = 512ull << 20;
constexpr size_t kMaxCachedComputePipelines = 4096;

size_t linear_array_row_pitch(const prosper::gpu::ShaderResource& resource,
                              uint32_t bytes_per_texel) {
    const size_t tight = static_cast<size_t>(resource.width) * bytes_per_texel;
    const size_t pitch = resource.linear_row_pitch_bytes
        ? resource.linear_row_pitch_bytes
        : prosper::gpu::linear_sampled_row_pitch(resource.width, bytes_per_texel);
    return pitch >= tight ? pitch : 0;
}

size_t linear_array_surface_bytes(const prosper::gpu::ShaderResource& resource,
                                  uint32_t bytes_per_texel) {
    const size_t pitch = linear_array_row_pitch(resource, bytes_per_texel);
    if (!pitch || !resource.height || pitch > SIZE_MAX / resource.height) return 0;
    return pitch * resource.height;
}

// A non-depth, one-layer T# array has historically been lowered as an ordinary 2D SPIR-V image:
// its guest bytes are identical and several shaders use DIM=2D despite the descriptor type. Keep
// that established contract while materializing real layered/depth-array views as Vulkan arrays.
bool backend_uses_2d_array(const prosper::gpu::ShaderResource& resource) {
    return resource.img_dim == 5 &&
           (resource.depth_compare || resource.depth > 1 || resource.layer_stride_bytes != 0);
}
using prosper::frontend::ComputeMemoryKey;
using prosper::frontend::ComputeMemoryKeyHash;
using prosper::frontend::IdleComputeMemory;

struct ComputeMemoryPool {
    std::mutex mutex;
    IdleComputeMemory idle;
    std::unordered_map<VkDeviceMemory, ComputeMemoryKey> active;
    std::unordered_map<VkDeviceMemory, void*> persistent_mappings;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t discarded = 0;
};

struct ComputeMemoryPoolStats {
    VkDeviceSize card_bytes = 0;
    VkDeviceSize host_bytes = 0;
    size_t cached_allocations = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t discarded = 0;
};

constexpr uint32_t kComputeBufferWriteWatchChunkBytes = 1u << 20;

struct ComputeBufferWriteWatchChunk {
    uint32_t offset = 0;
    uint32_t bytes = 0;
    prosper::host::GuestWriteWatch watch;
};

enum class ComputeBufferSourceProof {
    Changed,
    ExactUnchanged,
    PublishedUnchanged,
};

struct CachedComputeBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize allocation_bytes = 0;
    uint64_t last_use = 0;
    uint32_t pins = 0;
    bool content_valid = true;
    // Proof about this primary allocation, established only by a completed exact full fill.
    // Current guest equality is a separate acquire_cached_buffer obligation.
    bool uniform_fill_valid = false;
    std::array<uint32_t, 4> uniform_fill_pattern{};
    // GuestWriteWatch is page-granular internally, but its public query historically collapsed a
    // registration to one Dirty bit. A four-byte guest write could therefore make the persistent
    // compute cache compare an entire 32 MiB buffer. Split large sources into moderately-sized
    // registrations so an exact refresh only scans chunks containing a dirtied page. An unavailable
    // chunk watch remains fail-closed: acquire_cached_buffer falls back to the full byte comparison.
    std::vector<ComputeBufferWriteWatchChunk> write_watches;
    uint32_t write_watch_stable_validations = 0;
    prosper::gpu::GuestGpuWriteSnapshot validation_snapshot;
    // Exact previous writable result. Persistent buffers are host-visible because their ordinary
    // fallback must publish guest bytes, but mapping and comparing a 32 MiB result every frame is
    // still expensive. Keep a second storage buffer so the shared exact comparator can reduce an
    // unchanged result to one flag on the GPU. This is a byte-for-byte baseline, never a hash.
    VkBuffer result_buffer = VK_NULL_HANDLE;
    VkDeviceMemory result_memory = VK_NULL_HANDLE;
    VkDeviceSize result_bytes = 0;
    VkDeviceSize result_allocation_bytes = 0;
    // `result_buffer` holds the bytes of `buffer`. Not after an upload: another dispatch may have
    // asked for it, so an unchanged source alone does not prove it.
    bool result_current = false;
    // Names the bytes of `buffer`: another number after every change (dispatch_repeats.hpp).
    uint64_t generation = prosper::frontend::next_buffer_generation();
    // What shaders use instead of `buffer` on a discrete GPU.
    prosper::frontend::CachedDeviceCopy device_copy;
};

ComputeImageCacheKey storage_image_cache_key(const prosper::gpu::ShaderResource& resource,
                                              uint32_t guest_bytes,
                                              VkFormat native_format,
                                              uint32_t mip_levels = 1,
                                              bool cube_compatible = false) {
    return {
        resource.gpu_addr, reinterpret_cast<uintptr_t>(resource.host_data),
        guest_bytes, resource.size,
        resource.width, resource.height, resource.depth,
        static_cast<uint32_t>(resource.format),
        resource.num_components ? resource.num_components : 1u,
        resource.tile_mode, resource.img_dim, resource.linear_row_pitch_bytes,
        resource.layer_stride_bytes, resource.layer_mip_offset_bytes,
        resource.mip_tail_offset, resource.mip_tail_bytes,
        resource.mip_tail_x, resource.mip_tail_y,
        static_cast<uint32_t>(native_format), true, resource.in_mip_tail,
        resource.srgb, resource.depth_compare, mip_levels, cube_compatible};
}

// Which fields two same-address cache keys disagree on, as a bitmask over ComputeImageKeyField.
// #3307: a borrow that finds nothing under its key needs to say whether a producer is absent or
// merely keyed differently, and only a field-by-field comparison can. Diagnostic only -- the key's
// own `operator==` remains the identity used by the cache.
//
// `gpu_addr` is deliberately absent: it is the predicate that selects which entries are compared at
// all, so it can never differ among them.
uint32_t compute_image_key_field_diff_mask(const ComputeImageCacheKey& a,
                                           const ComputeImageCacheKey& b) {
    using Field = prosper::frontend::ComputeImageKeyField;
    uint32_t mask = 0;
    const auto note = [&](Field field, bool differs) {
        if (differs) mask |= 1u << static_cast<uint32_t>(field);
    };
    note(Field::HostData, a.host_data != b.host_data);
    note(Field::GuestBytes, a.guest_bytes != b.guest_bytes);
    note(Field::ResourceBytes, a.resource_bytes != b.resource_bytes);
    note(Field::Width, a.width != b.width);
    note(Field::Height, a.height != b.height);
    note(Field::Depth, a.depth != b.depth);
    note(Field::Format, a.format != b.format);
    note(Field::Components, a.components != b.components);
    note(Field::TileMode, a.tile_mode != b.tile_mode);
    note(Field::ImgDim, a.img_dim != b.img_dim);
    note(Field::LinearRowPitch, a.linear_row_pitch != b.linear_row_pitch);
    note(Field::LayerStride, a.layer_stride != b.layer_stride);
    note(Field::LayerMipOffset, a.layer_mip_offset != b.layer_mip_offset);
    note(Field::MipTailOffset, a.mip_tail_offset != b.mip_tail_offset);
    note(Field::MipTailBytes, a.mip_tail_bytes != b.mip_tail_bytes);
    note(Field::MipTailX, a.mip_tail_x != b.mip_tail_x);
    note(Field::MipTailY, a.mip_tail_y != b.mip_tail_y);
    note(Field::VkFormat, a.vk_format != b.vk_format);
    note(Field::Storage, a.storage != b.storage);
    note(Field::InMipTail, a.in_mip_tail != b.in_mip_tail);
    note(Field::Srgb, a.srgb != b.srgb);
    note(Field::DepthCompare, a.depth_compare != b.depth_compare);
    note(Field::MipLevels, a.mip_levels != b.mip_levels);
    note(Field::CubeCompatible, a.cube_compatible != b.cube_compatible);
    return mask;
}

struct CachedComputeImage {
    // The kept compute result (host/memory/deferred_guest_result.hpp) whose bytes `image` holds; 0
    // when that is unknown. While guest memory still is that result, no other proof is needed.
    uint64_t content_version = 0;
    // Those bytes themselves, for an image filled from them. A pass that repeats an earlier result
    // gives it a new name, and comparing with these is far cheaper than filling the image again.
    prosper::host::GuestResultView content;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize allocation_bytes = 0;
    uint64_t last_use = 0;
    uint32_t pins = 0;
    bool content_valid = true;
    // Several descriptors in one dispatch can name the same image with different sampler state.
    // They need distinct views/samplers but validate the same guest byte range. Remember the first
    // exact result for that setup epoch so later bindings do not rescan the complete surface.
    uint64_t validation_epoch = 0;
    bool validation_result = false;
    prosper::host::GuestWriteWatch write_watch;
    uint32_t write_watch_stable_validations = 0;
    prosper::gpu::GuestGpuWriteSnapshot validation_snapshot;
    // A successful typed-storage dispatch leaves `image` in GENERAL with the exact result. Graphics
    // may borrow it only while a current-submit journal or this watch proves that no later guest
    // write changed the architectural backing. This is separate from source validation: a failed
    // dispatch can leave the old guest mirror valid while making the Vulkan result unknowable.
    prosper::gpu::GuestGpuWriteSnapshot graphics_export_snapshot;
    uint64_t graphics_export_command_order = 0;
    bool graphics_export_valid = false;
    prosper::gpu::GuestGpuWriteSnapshot compute_transfer_snapshot;
    bool compute_transfer_valid = false;
    prosper::frontend::ImageLayerWatches layer_watches;
    bool equals_guest_memory = false;   // see VulkanComputeContext::equals_guest_memory
    // A dispatch left its result here for the next one (left_images.hpp). What the other members say
    // about the contents describes guest memory, which is older. Nobody but that dispatch looks.
    bool newer_than_guest_memory = false;
    std::vector<uint8_t> source_snapshot;
    // Exact row-major bytes produced by the last storage dispatch. Full-overwrite post-processes
    // commonly reproduce the same large target on successive frames. Retaining the result lets a
    // later dispatch prove byte-for-byte that the guest mirror is already current before omitting
    // its CPU pack/retile/writeback. This is deliberately not a hash: a collision must never turn a
    // changed GPU result into a missed guest write or cache invalidation.
    std::vector<uint8_t> result_snapshot;
    // Exact GPU-side result baseline for native storage targets and validated raw write-only
    // targets. The next dispatch compares its transfer buffer to this one word-for-word and returns
    // a four-byte changed flag to the CPU.
    // Keeping the baseline as a buffer avoids rereading 30-70 MiB of host-visible staging memory
    // merely to discover that a full-screen post-process reproduced the previous frame exactly.
    VkBuffer result_buffer = VK_NULL_HANDLE;
    VkDeviceMemory result_memory = VK_NULL_HANDLE;
    VkDeviceSize result_allocation_bytes = 0;
    VkDeviceSize result_bytes = 0;
};

using prosper::frontend::ComputeTransferBorrowResult;
using prosper::frontend::copy_bytes_parallel;

bool persistent_compute_buffer_enabled(uint32_t bytes) {
    static const bool enabled =
        std::getenv("PROSPER_NO_PERSISTENT_COMPUTE_BUFFERS") == nullptr;
    // Small bindings are cheap and numerous. Residency targets the multi-megabyte SSBOs whose
    // create/bind/full-compare cycle is visible in every Astro Bot frame.
    return enabled && bytes >= (1u << 20);
}

bool persistent_compute_buffer_result_enabled(uint32_t bytes, uint64_t default_minimum_mib) {
    static const bool enabled =
        std::getenv("PROSPER_NO_PERSISTENT_COMPUTE_BUFFER_RESULTS") == nullptr;
    static const std::optional<uint64_t> requested = []() -> std::optional<uint64_t> {
        const char* value = std::getenv("PROSPER_COMPUTE_BUFFER_RESULT_MIN_MB");
        if (!value || !*value) return std::nullopt;
        char* end = nullptr;
        const uint64_t parsed = std::strtoull(value, &end, 10);
        return end && !*end ? std::optional(parsed) : std::nullopt;
    }();
    // Budgeted near-16 MiB owners benefit from exact GPU comparison once idle owners retire.
    // The crossover remains configurable for other devices and compact production-backend tests.
    return enabled && (bytes >> 20) >= requested.value_or(default_minimum_mib);
}

VkDeviceSize persistent_compute_buffer_limit(const VkPhysicalDeviceMemoryProperties& memory) {
    static const VkDeviceSize limit = [&]() -> VkDeviceSize {
        // A cache CAP: `-1` saturated this to UINT64_MAX, i.e. unbounded, and `1gb` to 1 MiB.
        // Both look deliberate afterwards; neither is (#3267).
        const char* value = std::getenv("PROSPER_COMPUTE_BUFFER_CACHE_MB");
        const uint64_t mib = prosper::diag::env_u64_or_default_capped(
            "PROSPER_COMPUTE_BUFFER_CACHE_MB", value,
            compute_buffer_cache_default_limit_bytes(
                prosper::frontend::largest_device_local_heap(memory)) >>
                20,
            UINT64_MAX / (1024ull * 1024ull), "MiB");
        return static_cast<VkDeviceSize>(mib) * 1024ull * 1024ull;
    }();
    return limit;
}

bool persistent_compute_image_enabled(VkDeviceSize bytes,
                                      ComputeImageCacheClass image_class) {
    static const bool enabled =
        std::getenv("PROSPER_NO_PERSISTENT_COMPUTE_IMAGES") == nullptr;
    static const VkDeviceSize sampled_minimum = [] {
        return compute_image_cache_minimum(
            std::getenv("PROSPER_COMPUTE_IMAGE_CACHE_MIN_KB"),
            compute_image_cache_default_minimum_bytes(ComputeImageCacheClass::sampled));
    }();
    static const VkDeviceSize storage_minimum = [] {
        const char* value = std::getenv("PROSPER_COMPUTE_STORAGE_IMAGE_CACHE_MIN_KB");
        // The historical generic override applied to both image roles. Preserve that contract when
        // no storage-specific value is supplied, while allowing the production defaults to diverge.
        if (!value || !*value)
            value = std::getenv("PROSPER_COMPUTE_IMAGE_CACHE_MIN_KB");
        return compute_image_cache_minimum(
            value,
            compute_image_cache_default_minimum_bytes(ComputeImageCacheClass::storage));
    }();
    const VkDeviceSize minimum = image_class == ComputeImageCacheClass::storage
        ? storage_minimum : sampled_minimum;
    // Both thresholds are configurable so production-backend tests can exercise residency without
    // large allocations and device-specific profiling can retune either crossover independently.
    return enabled && bytes >= minimum;
}

VkDeviceSize persistent_compute_image_limit(
    const VkPhysicalDeviceMemoryProperties& memory) {
    static const std::optional<VkDeviceSize> override_limit = []()
        -> std::optional<VkDeviceSize> {
        const char* value = std::getenv("PROSPER_COMPUTE_IMAGE_CACHE_MB");
        if (!value || !*value) return std::nullopt;
        // There is no numeric default to fall back to -- unset means "derive from device memory"
        // -- so a refusal must fall back to that CODE PATH, not to a number. env_u64_or_report is
        // the named helper for that shape; a hand-written fprintf here would be invisible to
        // tools/env/check_env_numeric_arms.py, which is how the one site with bespoke arithmetic
        // became the one site the anti-drift gate could not see (#3267 N2).
        uint64_t mib = 0;
        if (!prosper::diag::env_u64_or_report("PROSPER_COMPUTE_IMAGE_CACHE_MB", value, &mib, "MiB",
                                              "the device-derived budget"))
            return std::nullopt;
        if (mib > UINT64_MAX / (1024ull * 1024ull)) return VkDeviceSize{UINT64_MAX};
        return static_cast<VkDeviceSize>(mib) * 1024ull * 1024ull;
    }();
    if (override_limit) return *override_limit;

    return compute_image_cache_default_limit_bytes(
        prosper::frontend::largest_device_local_heap(memory));
}

uint32_t compute_write_watch_promotion_validations() {
    static const uint32_t value = [] {
        // 0 here is not "off": `stable >= 0` is always true, so every source arms on first
        // acquisition. A malformed value must therefore keep the default rather than becoming it
        // (#3253).
        const char* text = std::getenv("PROSPER_COMPUTE_WRITE_WATCH_PROMOTE_HITS");
        return static_cast<uint32_t>(prosper::diag::env_u64_or_default_capped(
            "PROSPER_COMPUTE_WRITE_WATCH_PROMOTE_HITS", text, 3ull, UINT32_MAX,
            "unchanged validations"));
    }();
    return value;
}

bool adaptive_storage_result_validation_enabled() {
    static const bool enabled =
        std::getenv("PROSPER_NO_ADAPTIVE_STORAGE_RESULT_VALIDATION") == nullptr;
    return enabled;
}

bool native_3d_transfer_enabled() {
    static const bool enabled =
        std::getenv("PROSPER_NO_NATIVE_3D_COMPUTE_TRANSFER") == nullptr;
    return enabled;
}

bool native_2d_transfer_enabled() {
    static const bool enabled =
        std::getenv("PROSPER_NO_NATIVE_2D_COMPUTE_TRANSFER") == nullptr;
    return enabled;
}

size_t cold_storage_result_snapshot_defer_min_bytes() {
    if (g_zero_next_cold_storage_snapshot_minimum_for_test.exchange(
            false, std::memory_order_acq_rel))
        return 0;
    static const size_t bytes = [] {
        // This one already validated its end pointer but fell back in SILENCE, which fails the
        // other way from the rest of the family: a typo left you measuring the default while
        // believing you had moved it (#3253). Same helper, so the refusal is now audible.
        const char* value = std::getenv("PROSPER_COLD_STORAGE_SNAPSHOT_MIN_MB");
        const uint64_t mib = prosper::diag::env_u64_or_default_capped(
            "PROSPER_COLD_STORAGE_SNAPSHOT_MIN_MB", value, 16ull,
            SIZE_MAX / (1024ull * 1024ull), "MiB");
        return static_cast<size_t>(mib * (1024ull * 1024ull));
    }();
    return bytes;
}

size_t max_gpu_compare_image_bytes();

// Whether the GPU result comparison has to cross a bus to reach the staging buffer it reads.
// Written once by VulkanComputeContext::init(); 0 = not yet known, 1 = discrete, 2 = unified.
// Not an enum class because it is read with relaxed ordering from the size query below. Relaxed is
// adequate: every consumer sits downstream of the function-local static whose initializer calls
// init(), and magic-static initialization supplies the release/acquire edge.
std::atomic<uint32_t>& compare_memory_topology() {
    static std::atomic<uint32_t> value{0};
    return value;
}

bool compute_memory_is_discrete() {
    return compare_memory_topology().load(std::memory_order_relaxed) == 1u;
}

// Called once from each device-init path, with the physical device that will run the comparison.
// INTEGRATED_GPU is the signal, not a heap-size heuristic: it is what the Vulkan spec offers for
// "this device shares memory with the host", it is what decides whether the comparison's reads cross
// a bus, and it does not need a threshold anybody has to tune. VIRTUAL_GPU and CPU devices are
// deliberately left on the conservative ceiling -- a software rasterizer's cost model is neither of
// the two this is choosing between, and lavapipe is what CI runs.
void record_compare_memory_topology(VkPhysicalDevice physical) {
    if (!physical) return;
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physical, &properties);
    const bool unified = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    compare_memory_topology().store(unified ? 2u : 1u, std::memory_order_relaxed);
    if (std::getenv("PROSPER_COMPUTELOG") || std::getenv("PROSPER_GFXLOG"))
        std::fprintf(stderr,
                     "[compute] gpu result-compare ceiling: %zu MiB (%s device: %s)\n",
                     max_gpu_compare_image_bytes() / (1024 * 1024),
                     unified ? "unified-memory" : "discrete", properties.deviceName);
}

// The ceiling on the result size the GPU equality comparison will accept. Above it, the comparison
// is skipped and every writeback publishes unconditionally.
//
// **This default is a property of the BUS, not of the workload**, which is why it is derived rather
// than fixed. The 2 MiB ceiling came from GTA V on Windows/NVIDIA (#3275): there the comparison read
// 33-66 MB of staging back across PCIe on every writeback and `gpu_compare_ms` reached 1,138.6 ms per
// window, so bounding it was worth 38x. On a unified-memory device the same comparison reads memory
// the GPU already owns, and the ceiling instead disables the mechanism for every 4K target -- which
// is every compute target that matters.
//
// Measured on an integrated Radeon 8060S, one 5.02 s window each, PPSA03831 default launch:
//
//     ceiling   compute CPU   CPU writeback   GPU compare   process CPU
//       2 MiB      2,545 ms        1,321 ms        0.1 ms      1.90 cores
//     128 MiB      1,961 ms          512 ms      173.8 ms      1.66 cores
//
// i.e. it trades 174 ms on a GPU measured 9% busy for 809 ms of CPU writeback. Six interleaved 60 s
// arms of THIS derivation against an explicit `=2` put distinct frames at 1233/1231/1304 against
// 1493/1472/1489, with no overlap between the groups. (An earlier six-arm run comparing an explicit
// `=128` against `=2` gave 1280/1257/1210 against 1448/1481/1526 -- the same conclusion from a
// different binary, and NOT the run that justifies this code.)
//
// The discrete default is deliberately left at 2 MiB: this changes which devices take the shipped
// GTA V/NVIDIA tuning, and does not retune it. An explicit PROSPER_MAX_GPU_COMPARE_IMAGE_MB still
// overrides both.
size_t max_gpu_compare_image_bytes() {
    // 128 MiB covers a 4K RGBA16F target (66 MB) with room for a larger one, and still refuses a
    // result big enough that the comparison would cost more than the publication it avoids.
    constexpr size_t kUnifiedBytes = 128ull * 1024 * 1024;
    constexpr size_t kDiscreteBytes = 2ull * 1024 * 1024;
    // Not latched: this function is reachable before the compute device exists, and latching then
    // would pin every later call to the conservative value on exactly the devices the derivation is
    // for. Two relaxed atomic loads and a compare.
    const size_t derived = compare_memory_topology().load(std::memory_order_relaxed) == 2u
        ? kUnifiedBytes : kDiscreteBytes;
    // The ENV READ is latched; the derived default is not, so the latch cannot pin an early call's
    // conservative answer. A malformed value keeps the DERIVED ceiling rather than the discrete one,
    // which matters because the two now differ by 64x: falling back to the constant would let a typo
    // quietly cost a unified-memory device the whole mechanism. An explicit 0 is honoured and
    // disables the comparison -- a real setting, and not to be confused with a parse failure. #3267.
    //
    // A separate `present` flag rather than a sentinel value: UINT64_MAX is a REACHABLE input here
    // (parse_u64_strict refuses only overflow, so `=18446744073709551615` parses exactly), and a
    // sentinel it can reach is not a sentinel. Review finding on #3685.
    struct Requested { bool present; uint64_t mib; };
    static const Requested requested = [] {
        const char* value = std::getenv("PROSPER_MAX_GPU_COMPARE_IMAGE_MB");
        if (!value || !*value) return Requested{false, 0};
        // The VALUE and the refusal message both come from the shared helper, so this site keeps the
        // one grammar and the one operator-facing line every other numeric knob uses -- which
        // `check_env_numeric_arms.py` also requires of any knob carrying an arm in
        // test_env_numeric_sites.cpp. `parse_u64_strict` is asked separately, and only to tell a
        // well-formed value from a refused one, because the helper reports that distinction to the
        // operator but cannot return it.
        uint64_t probe = 0;
        const bool well_formed = prosper::diag::parse_u64_strict(value, &probe);
        const uint64_t mib = prosper::diag::env_u64_or_default(
            "PROSPER_MAX_GPU_COMPARE_IMAGE_MB", value, 0ull, "MiB",
            "so the device-derived ceiling stands: 128 MiB on unified memory, 2 MiB on discrete");
        return well_formed ? Requested{true, mib} : Requested{false, 0};
    }();
    if (!requested.present) return derived;
    const uint64_t capped = std::min<uint64_t>(requested.mib, SIZE_MAX / (1024ull * 1024ull));
    return static_cast<size_t>(capped * (1024ull * 1024ull));
}

struct CachedComputePipeline {
    VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    prosper::gpu::SpirvModule module;   // keeps the identity in the key alive
};

bool gpu_retile_census_enabled() {
    static const bool enabled = std::getenv("PROSPER_GPU_RETILE_CENSUS") != nullptr;
    return enabled;
}

bool compute_memory_pool_enabled() {
    static const bool enabled = std::getenv("PROSPER_NO_MEMORY_POOL") == nullptr;
    return enabled;
}

// For the card and for the PC's memory each. Astro Bot settles at about 614 MiB of images and staging
// buffers of different sizes; 256 MiB threw about 200 allocations away and paid for their pages again.
VkDeviceSize compute_memory_pool_limit() {
    static const VkDeviceSize limit = []() -> VkDeviceSize {
        const char* value = std::getenv("PROSPER_COMPUTE_MEMORY_POOL_MB");
        const uint64_t mib = prosper::diag::env_u64_or_default_capped(
            "PROSPER_COMPUTE_MEMORY_POOL_MB", value, 640ull,
            UINT64_MAX / (1024ull * 1024ull), "MiB");
        return static_cast<VkDeviceSize>(mib) * 1024ull * 1024ull;
    }();
    return limit;
}

// What the compute device this process runs on offers the recompiled storage-image path (#3531).
// Written once by VulkanComputeContext::init(), on whichever of the two device paths it took, and
// read by live_compute_storage_image_device(). A record rather than a member because the context is
// constructed lazily at the first dispatch: a caller asking "did the shipped init acquire image
// robustness?" must not be the thing that decides whether init has happened.
LiveComputeStorageImageDevice& mutable_storage_image_device() {
    static LiveComputeStorageImageDevice record;
    return record;
}

// What recording and submitting one dispatch needs, made at first use and used again by the next
// dispatch, or by a later one while the GPU still has this set.
struct DispatchObjects {
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    uint32_t descriptor_buffer_capacity = 0;
    uint32_t descriptor_sampled_capacity = 0;
    uint32_t descriptor_storage_capacity = 0;
    // #3157: the GPU result-comparison pool, reset rather than recreated per dispatch. The renderer
    // creates one pool per render pass; that is where the rest of the pool churn comes from.
    VkDescriptorPool compare_pool = VK_NULL_HANDLE;
    uint32_t compare_pool_sets = 0;
    uint32_t compare_pool_buffers = 0;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkCommandBuffer home_copies = VK_NULL_HANDLE;   // submitted ahead of it (gpu_home_copies.hpp)
    VkFence dispatch_fence = VK_NULL_HANDLE;
    VkQueryPool dispatch_timestamp_pool = VK_NULL_HANDLE;
    uint32_t dispatch_timestamp_capacity = 0;

    void destroy(VkDevice device) {
        if (dispatch_fence) vkDestroyFence(device, dispatch_fence, nullptr);
        if (dispatch_timestamp_pool) vkDestroyQueryPool(device, dispatch_timestamp_pool, nullptr);
        if (command_pool) vkDestroyCommandPool(device, command_pool, nullptr);
        if (descriptor_pool) vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
        if (compare_pool) vkDestroyDescriptorPool(device, compare_pool, nullptr);
        *this = {};
    }
};

struct DispatchOwned;   // below: what the GPU may still use of a dispatch

struct ChainedDispatch {
    DispatchObjects objects;
    std::shared_ptr<DispatchOwned> owned;
    uint32_t number = 0;   // see host/memory/gpu_completion.hpp
    bool timed = false;   // two timestamps around it, for the performance ledger
    uint64_t program = 0, submit_no = 0, command_order = 0;
};

struct VulkanComputeContext : DispatchObjects {
    prosper::gpu::FloatTransportConfig float_transport{};
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
    PipelineCacheFile pipeline_cache_file;
    // Bytes the driver ACCEPTED from disk when this device's cache was created; 0 means the run
    // started cold. Written once during init, before any other thread can observe the context.
    uint64_t pipeline_cache_loaded_bytes = 0;
    // Timed, not plain: the shutdown snapshot runs on the main thread while a detached guest thread
    // may still be inside vkCreateComputePipelines, and a driver compile that never returns must
    // cost a missed save rather than an app that will not close (#3425).
    std::timed_mutex pipeline_cache_mutex;
    // The dispatches that were submitted and not waited for, oldest first (chained_dispatches.hpp
    // says who may rely on what). Only the submit thread touches them.
    std::deque<ChainedDispatch> chained;
    std::vector<DispatchObjects> idle_objects;
    VkBuffer completion_buffer = VK_NULL_HANDLE;
    VkDeviceMemory completion_memory = VK_NULL_HANDLE;
    std::atomic<uint32_t>* completion_word = nullptr;   // in it: the last dispatch that is complete
    uint32_t last_dispatch_number = 0;
    // Destroys what the finished ones held; `wait` waits until at most `leave` are left. False: none
    // was retired. After a failed wait the device counts as lost and everything stays allocated.
    bool retire_chained(bool wait, size_t leave = 0);
    bool prepare_completion_word();
    uint32_t record_completion_number(VkCommandBuffer command);   // after everything before it
    prosper::frontend::GuestPagesNeeded guest_pages_needed;   // by the dispatch being set up
    // The GPU time of a completed dispatch, for the performance ledger.
    void note_dispatch_time(const DispatchObjects& objects) const {
        uint64_t pair[2]{};
        if (vkGetQueryPoolResults(device, objects.dispatch_timestamp_pool, 0, 2, sizeof(pair), pair,
                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            note_ledger_compute_device_ticks(pair[1] - pair[0], timestamp_valid_bits,
                                             timestamp_period_ns);
    }
    // The dispatch whose objects these are goes on alone; the next one gets others.
    DispatchObjects hand_over_objects() {
        const DispatchObjects taken = static_cast<DispatchObjects&>(*this);
        static_cast<DispatchObjects&>(*this) = {};
        if (!idle_objects.empty()) {
            static_cast<DispatchObjects&>(*this) = idle_objects.back();
            idle_objects.pop_back();
        }
        return taken;
    }
    float timestamp_period_ns = 0.0f;
    prosper::frontend::DeviceMemoryBackoff device_memory_backoff;
    uint32_t timestamp_valid_bits = 0;
    bool timestamp_properties_observed = false;
    // VUID-VkWriteDescriptorSet-descriptorType-00328: a STORAGE_BUFFER descriptor's offset must be
    // a multiple of this. It is 4 on RADV and 16 on lavapipe, which is why binding one 4-byte flag
    // per compare target at a 4-byte stride passed every developer GPU and failed CI (#1727).
    VkDeviceSize storage_buffer_offset_alignment = 1;
    std::unordered_map<std::string, CachedComputePipeline> pipelines;
    uint32_t queue_family = UINT32_MAX;
    VkPhysicalDeviceMemoryProperties memory{};
    ComputeMemoryPool memory_pool;
    std::unordered_map<ComputeBufferCacheKey, CachedComputeBuffer,
                       ComputeBufferCacheKeyHash> buffer_cache;
    // The uncached buffers of the current dispatch in device memory.
    prosper::frontend::DeviceBuffer shared_device_buffer;
    // Shared resident copies of overlapping windows (interim, see buffer_arena_plan.hpp).
    BufferArenaRegistry buffer_arenas;
    VkDeviceSize buffer_cache_bytes = 0;
    uint64_t buffer_cache_clock = 0;
    std::unordered_map<ComputeImageCacheKey, CachedComputeImage,
                       ComputeImageCacheKeyHash> image_cache;
    VkDeviceSize image_cache_bytes = 0;
    uint64_t image_cache_clock = 0;
    uint64_t image_validation_clock = 0;
    WriteWatchPromotionBudget write_watch_promotion_budget;
    uint64_t image_source_snapshot_copies = 0;
    uint64_t image_source_snapshot_bytes = 0;
    uint64_t storage_result_snapshot_copies = 0;
    uint64_t storage_result_snapshot_bytes = 0;
    uint64_t image_result_snapshot_copies = 0;
    uint64_t image_result_snapshot_bytes = 0;
    // WHY each snapshot was taken. The total above cannot be acted on: measured on GTA V gameplay
    // it is 35 GB in one routed run and 48% of all CPU cycles land in the memmove underneath it,
    // but the adaptive storage-result path already halves the rate (measured: disabling it doubles
    // snapshots/pool-hit from 0.0715 to 0.1404), so the remaining traffic is whatever that path
    // never sees. Two branches reach the copy without consulting it -- an early return for
    // host-data sources, and read/modify/write or partial storage targets, which genuinely need an
    // exact baseline. Which of those dominates decides whether there is anything left to win here,
    // and no existing counter separates them. Same reasoning as the res_buffer_* leaves.
    uint64_t snapshot_reason_host_data_copies = 0;
    uint64_t snapshot_reason_host_data_bytes = 0;
    uint64_t snapshot_reason_rmw_copies = 0;
    uint64_t snapshot_reason_rmw_bytes = 0;
    uint64_t snapshot_reason_changed_copies = 0;
    uint64_t snapshot_reason_changed_bytes = 0;
    VkDescriptorSetLayout compare_descriptor_layout = VK_NULL_HANDLE;
    VkShaderModule compare_shader = VK_NULL_HANDLE;
    VkPipelineLayout compare_pipeline_layout = VK_NULL_HANDLE;
    VkPipeline compare_pipeline = VK_NULL_HANDLE;
    BgraSeedScratch bgra_seed_scratch;
    // #3656: device-side bounding of a device-resolved indirect dispatch's argument record.
    IndirectDispatchValidator indirect_validator;
    VkBuffer indirect_scratch = VK_NULL_HANDLE;
    VkDeviceMemory indirect_scratch_memory = VK_NULL_HANDLE;
    bool indirect_scratch_attempted = false;
    prosper::frontend::MissNoteBuffer miss_note;
    std::array<GpuRetilePipeline, prosper::gpu::kRetileShaderKinds> retile_pipelines,
        detile_pipelines;   // by RetileShaderKind
    GpuRetilePipeline compare_retile_pipeline;
    std::array<GpuRetilePipeline, 4> compare_image_retile_pipelines;
    std::array<GpuRetilePipeline, 4> image_retile_pipelines; // R32/RGBA8, ordinary/one-layer array
    // Storage-image support (#590): the recompiler's storage path declares the
    // StorageImageRead/WriteWithoutFormat capabilities (raw uvec4 texel model — see
    // tests/fixtures/image_compute_runner.h, the exec-diff harness for that contract). When the device lacks
    // the features, image-binding dispatches are skipped loudly instead of creating an invalid device.
    // Since #3531 it also requires image robustness: the recompiled read is issued for EXEC-inactive
    // lanes whose coordinate may be out of range, which is defined only when the device enables
    // robustImageAccess. `image_support` is assigned from `storage_image_features` and from nowhere
    // else, on BOTH device paths, so the capability and the feature acquisition cannot drift apart.
    bool image_support = false;
    // What the device this backend runs on actually offers the storage-image path. Written only by
    // init(), from prosper::frontend::acquire_storage_image_device_features() on the own-device path
    // and from the adopted device's published capabilities on the shared path. Exposed through
    // live_compute_storage_image_device_features() so a test can assert the SHIPPED init acquired
    // the feature, rather than asserting that some copy of the code would have.
    prosper::frontend::StorageImageDeviceFeatures storage_image_features{};
    bool storage_image_device_adopted = false;
    prosper::frontend::ComputeBcFormats bc_formats;
    prosper::gpu::GuestMemoryImport guest_memory;
    prosper::frontend::ResultHistory result_history;
    prosper::frontend::RepeatedDispatches repeated_dispatches;
    // Stage 1 of the descriptor lift (#2412): true when this compute device can express an indexed
    // descriptor array. Assigned on the own-device path below, and inherited from SharedVulkanContext on
    // the adopt path -- both are real assignments. An earlier revision of this comment claimed the
    // inheritance while no code and no struct field implemented it; see the note at the adopt site.
    bool descriptor_indexing_support = false;
    uint32_t subgroup_size = 0;
    VkShaderStageFlags subgroup_stages = 0;
    VkSubgroupFeatureFlags subgroup_operations = 0;
    std::array<uint32_t, 3> max_compute_workgroup_count{};
    uint32_t max_storage_buffer_range = 0;
    float max_sampler_lod_bias = 0.0f;
    // Exact-subgroup pipelines are valid only on an adopted renderer device that enabled the
    // published size-control/full-subgroup contract. Private fallback devices deliberately do not
    // enable that optional extension.
    bool native_subgroup_contract = false;
    uint32_t min_native_subgroup_size = 0, max_native_subgroup_size = 0;
    // True when instance/device/queue were ADOPTED from the live renderer (#1091). A borrowed
    // context is owned by the renderer: destroy our own pipelines/pools/memory, never its device.
    bool borrowed = false;
    // VK_ERROR_DEVICE_LOST is permanent for a VkDevice. Keep the first failure latched so later
    // PM4 dispatches cannot spend minutes rebuilding resources and submitting work that Vulkan is
    // required to reject. AGC submit execution serializes access to this context.
    std::atomic<bool> device_lost{false};
    // A queue API was entered and no fence or queue-idle result proved completion. The current item
    // and this context then retain objects that Vulkan may still own; neither may be destroyed.
    std::atomic<bool> completion_unproven{false};

    bool create_pipeline_cache() {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physical, &properties);
        // Loading a driver-produced cache blob is not yet a safe default. Repeated GTA V runs on
        // NVIDIA reproduced an nvoglv64.dll crash only on the cache-load route; UUID/header
        // validation proves device compatibility, not that the vendor blob itself is robust. Keep
        // persistence available for controlled measurements, but require an explicit opt-in until
        // that driver failure has a guarded reproducer. PipelineCacheFile owns that policy for
        // both stages, so graphics and compute cannot drift apart on it.
        std::vector<uint8_t> initial;
        try {
            pipeline_cache_file = PipelineCacheFile::compute(properties);
            initial = pipeline_cache_file.load();
        } catch (const std::exception&) {
            std::fprintf(stderr, "[compute] disk pipeline cache unavailable; starting empty\n");
            initial.clear();
        }
        VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        pcci.initialDataSize = initial.size();
        pcci.pInitialData = initial.empty() ? nullptr : initial.data();
        VkResult result = vkCreatePipelineCache(device, &pcci, nullptr, &pipeline_cache);
        if (result != VK_SUCCESS && !initial.empty()) {
            // Driver rejection of an otherwise identity-compatible blob is a cache miss, not a
            // reason to disable compute. Recreate empty and replace the stale file on clean exit.
            pcci.initialDataSize = 0;
            pcci.pInitialData = nullptr;
            result = vkCreatePipelineCache(device, &pcci, nullptr, &pipeline_cache);
            initial.clear();
        }
        if (result != VK_SUCCESS) return false;
        pipeline_cache_loaded_bytes = initial.size();
        if (!pipeline_cache_file.path.empty())
            std::fprintf(stderr, "[compute] disk pipeline cache %s: %s (%zu bytes)\n",
                         initial.empty() ? "cold" : "loaded",
                         pipeline_cache_file.path.string().c_str(), initial.size());
        return true;
    }

    // Snapshot the driver cache WITHOUT tearing the context down, so a frontend that leaves through
    // _Exit still persists what this run compiled (#3425). Returns whether the file was written, so
    // a caller and a test can tell "nothing to save" from "the save was declined".
    //
    // `lock_budget` bounds the wait deliberately: on the shutdown path a detached guest thread may
    // still be inside vkCreateComputePipelines, and a compile that never returns must cost a missed
    // cache rather than an app that cannot close.
    bool persist_pipeline_cache(
            std::chrono::milliseconds lock_budget = std::chrono::milliseconds(1000)) {
        if (!pipeline_cache || pipeline_cache_file.path.empty()) return false;
        // Read once, and read the atomics: this runs on the main thread while the guest thread may
        // still be writing them. A lost device or an unproven completion means Vulkan may still own
        // objects here, so touching the cache handle at all is unsafe.
        if (device_lost.load(std::memory_order_acquire) ||
            completion_unproven.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "[compute] disk pipeline cache save skipped: device state unproven\n");
            return false;
        }
        try {
            std::vector<uint8_t> blob;
            {
                // VkPipelineCache is externally synchronized: serialize against every
                // vkCreateComputePipelines call that mutates it.
                std::unique_lock<std::timed_mutex> lock(pipeline_cache_mutex, std::defer_lock);
                if (!lock.try_lock_for(lock_budget)) {
                    std::fprintf(stderr,
                                 "[compute] disk pipeline cache save skipped: compilation busy\n");
                    return false;
                }
                blob = pipeline_cache_file.read_driver_data([&](size_t* bytes, void* data) {
                    return vkGetPipelineCacheData(device, pipeline_cache, bytes, data);
                });
                if (blob.empty()) return false;
            }
            const bool saved = pipeline_cache_file.save(blob);
            std::fprintf(stderr, "[compute] disk pipeline cache %s: %s (%zu bytes)\n",
                         saved ? "saved" : "save failed",
                         pipeline_cache_file.path.string().c_str(), blob.size());
            return saved;
        } catch (const std::exception&) {
            std::fprintf(stderr, "[compute] disk pipeline cache save failed\n");
            return false;
        }
    }

    ~VulkanComputeContext() {
        retire_chained(true);
        // Drawing writes its numbers into this context's memory.
        if (!device_lost && !completion_unproven) prosper::host::wait_for_submitted_gpu_work();
        try {   // the results still kept in this context's buffers
            prosper::host::deferred_guest_results_stop();
        } catch (...) { std::fputs("[guest-results] some results were lost at exit\n", stderr); }
        indirect_validator.destroy();
        miss_note.destroy(device);
        if (indirect_scratch) vkDestroyBuffer(device, indirect_scratch, nullptr);
        if (indirect_scratch_memory) release_memory(indirect_scratch_memory);
        prosper::host::set_gpu_completion_word(nullptr);
        if (completion_buffer) vkDestroyBuffer(device, completion_buffer, nullptr);
        if (completion_memory) release_memory(completion_memory);
        // Before the pool is emptied: release_cached_memory() frees every ACTIVE allocation too,
        // so releasing the scratch afterwards misses in the pool and frees it a second time.
        try {   // release_memory() takes the pool mutex; a destructor must not throw
            bgra_seed_scratch.destroy(device, [&](VkDeviceMemory m) { release_memory(m); });
        } catch (...) {
        }
        release_cached_buffers();
        release_cached_images();
        release_cached_memory();
        guest_memory.destroy();
        destroy(device);
        for (DispatchObjects& objects : idle_objects) objects.destroy(device);
        for (auto& pipeline : retile_pipelines) pipeline.destroy();
        for (auto& pipeline : detile_pipelines) pipeline.destroy();
        for (auto& pipeline : image_retile_pipelines) pipeline.destroy();
        compare_retile_pipeline.destroy();
        for (auto& pipeline : compare_image_retile_pipelines) pipeline.destroy();
        if (compare_pipeline) vkDestroyPipeline(device, compare_pipeline, nullptr);
        if (compare_pipeline_layout)
            vkDestroyPipelineLayout(device, compare_pipeline_layout, nullptr);
        if (compare_shader) vkDestroyShaderModule(device, compare_shader, nullptr);
        if (compare_descriptor_layout)
            vkDestroyDescriptorSetLayout(device, compare_descriptor_layout, nullptr);
        for (const auto& [key, cached] : pipelines) {
            (void)key;
            if (cached.pipeline) vkDestroyPipeline(device, cached.pipeline, nullptr);
            if (cached.pipeline_layout)
                vkDestroyPipelineLayout(device, cached.pipeline_layout, nullptr);
            if (cached.shader) vkDestroyShaderModule(device, cached.shader, nullptr);
            if (cached.descriptor_layout)
                vkDestroyDescriptorSetLayout(device, cached.descriptor_layout, nullptr);
        }
        persist_pipeline_cache();
        if (pipeline_cache) vkDestroyPipelineCache(device, pipeline_cache, nullptr);
        if (borrowed) return;                       // renderer owns the device/instance
        if (device) {
            prosper::gpu::descriptor_pool_cache().forget(device);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    static bool compare_pool_reuse_enabled() {   // opt-out for bisection
        static const bool enabled = std::getenv("PROSPER_NO_COMPARE_POOL_REUSE") == nullptr;
        return enabled;
    }

    static bool descriptor_pool_reuse_enabled() {
        static const bool enabled = std::getenv("PROSPER_NO_DESCRIPTOR_POOL_REUSE") == nullptr;
        return enabled;
    }

    bool prepare_dispatch_commands() {
        if (!command_pool) {
            VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            pool_info.queueFamilyIndex = queue_family;
            if (vkCreateCommandPool(device, &pool_info, nullptr, &command_pool) != VK_SUCCESS)
                return false;
            VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            allocate.commandPool = command_pool;
            allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocate.commandBufferCount = 1;
            if (vkAllocateCommandBuffers(device, &allocate, &command_buffer) != VK_SUCCESS ||
                vkAllocateCommandBuffers(device, &allocate, &home_copies) != VK_SUCCESS)
                return false;
        } else if (vkResetCommandPool(device, command_pool, 0) != VK_SUCCESS) {
            return false;
        }
        if (!dispatch_fence) {
            VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            if (vkCreateFence(device, &fence_info, nullptr, &dispatch_fence) != VK_SUCCESS)
                return false;
        } else if (vkResetFences(device, 1, &dispatch_fence) != VK_SUCCESS) {
            return false;
        }
        return command_buffer != VK_NULL_HANDLE;
    }

    bool prepare_dispatch_timestamps(uint32_t count) {
        if (dispatch_timestamp_pool && dispatch_timestamp_capacity >= count)
            return timestamp_valid_bits != 0;
        uint32_t family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, nullptr);
        if (queue_family >= family_count) return false;
        std::vector<VkQueueFamilyProperties> families(family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families.data());
        timestamp_valid_bits = families[queue_family].timestampValidBits;
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physical, &properties);
        timestamp_period_ns = properties.limits.timestampPeriod;
        timestamp_properties_observed = true;
        if (!timestamp_valid_bits || timestamp_period_ns <= 0.0f) return false;
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = count;
        VkQueryPool replacement = VK_NULL_HANDLE;
        if (vkCreateQueryPool(device, &info, nullptr, &replacement) != VK_SUCCESS)
            return false;
        // The synchronous context has completed the previous dispatch before growing this pool.
        if (dispatch_timestamp_pool) vkDestroyQueryPool(device, dispatch_timestamp_pool, nullptr);
        dispatch_timestamp_pool = replacement;
        dispatch_timestamp_capacity = count;
        return true;
    }

    // NOT the source of the ~700 remaining vkCreateDescriptorPool/s: all three capacities below
    // grow monotonically and the reuse test is <= on each, so this recreates only on a new maximum.
    // The renderer creates one pool per RENDER PASS (tests/fixtures/render_runner.h, reached via
    // render_draws_rgba) -- that is where to look next (#3157 review).
    VkDescriptorPool prepare_descriptor_pool(uint32_t buffers, uint32_t sampled,
                                             uint32_t storage) {
        if (!descriptor_pool_reuse_enabled()) return VK_NULL_HANDLE;
        if (descriptor_pool && buffers <= descriptor_buffer_capacity &&
            sampled <= descriptor_sampled_capacity && storage <= descriptor_storage_capacity) {
            if (vkResetDescriptorPool(device, descriptor_pool, 0) == VK_SUCCESS)
                return descriptor_pool;
            vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
            descriptor_pool = VK_NULL_HANDLE;
        } else if (descriptor_pool) {
            vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
            descriptor_pool = VK_NULL_HANDLE;
        }
        descriptor_buffer_capacity = std::max(buffers, descriptor_buffer_capacity);
        descriptor_sampled_capacity = std::max(sampled, descriptor_sampled_capacity);
        descriptor_storage_capacity = std::max(storage, descriptor_storage_capacity);
        VkDescriptorPoolSize sizes[3];
        uint32_t count = 0;
        if (descriptor_buffer_capacity)
            sizes[count++] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptor_buffer_capacity};
        if (descriptor_sampled_capacity)
            sizes[count++] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                              descriptor_sampled_capacity};
        if (descriptor_storage_capacity)
            sizes[count++] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, descriptor_storage_capacity};
        VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        info.maxSets = 1;
        info.poolSizeCount = count;
        info.pPoolSizes = sizes;
        if (!count || vkCreateDescriptorPool(device, &info, nullptr, &descriptor_pool) != VK_SUCCESS)
            descriptor_pool = VK_NULL_HANDLE;
        return descriptor_pool;
    }

    // Reset-and-reuse the comparison descriptor pool. Same contract as prepare_descriptor_pool:
    // grow capacities monotonically, reset when the request fits, recreate only when it does not.
    VkDescriptorPool prepare_compare_descriptor_pool(uint32_t sets, uint32_t buffers) {
        if (!compare_pool_reuse_enabled() || !sets || !buffers) return VK_NULL_HANDLE;
        if (compare_pool && sets <= compare_pool_sets && buffers <= compare_pool_buffers) {
            if (vkResetDescriptorPool(device, compare_pool, 0) == VK_SUCCESS) return compare_pool;
            vkDestroyDescriptorPool(device, compare_pool, nullptr);
            compare_pool = VK_NULL_HANDLE;
        } else if (compare_pool) {
            vkDestroyDescriptorPool(device, compare_pool, nullptr);
            compare_pool = VK_NULL_HANDLE;
        }
        compare_pool_sets = std::max(sets, compare_pool_sets);
        compare_pool_buffers = std::max(buffers, compare_pool_buffers);
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, compare_pool_buffers};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = compare_pool_sets;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &size;
        if (vkCreateDescriptorPool(device, &dpci, nullptr, &compare_pool) != VK_SUCCESS)
            compare_pool = VK_NULL_HANDLE;
        return compare_pool;
    }

    static bool persistent_mapping_enabled() {
        static const bool enabled =
            std::getenv("PROSPER_NO_PERSISTENT_COMPUTE_MAP") == nullptr;
        return enabled;
    }

    // Without a discrete GPU there is one memory, and one share of the pool.
    IdleComputeMemory::Place memory_place(uint32_t memory_type) const {
        return compute_memory_is_discrete() && memory_type < memory.memoryTypeCount &&
                       (memory.memoryTypes[memory_type].propertyFlags &
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                   ? IdleComputeMemory::Place::Card
                   : IdleComputeMemory::Place::Host;
    }

    // Needs `memory_pool.mutex`.
    void free_pooled_memory(VkDeviceMemory allocation) {
        if (memory_pool.persistent_mappings.erase(allocation)) vkUnmapMemory(device, allocation);
        prosper::gpu::free_device_memory(device, allocation);
    }

    size_t release_idle_memory(IdleComputeMemory::Place place) {
        std::lock_guard<std::mutex> lock(memory_pool.mutex);
        const size_t released = memory_pool.idle.release(
            place, [this](VkDeviceMemory allocation) { free_pooled_memory(allocation); });
        memory_pool.discarded += released;
        return released;
    }

    size_t release_available_memory() {
        return release_idle_memory(IdleComputeMemory::Place::Card) +
               release_idle_memory(IdleComputeMemory::Place::Host);
    }

    // `allocation_status`, when given, receives the ALLOCATION's result only (VK_SUCCESS for a pool
    // hit) -- unlike `setup_status` it arms no test fault injection and ignores the mapping, so a
    // caller can tell VK_ERROR_OUT_OF_DEVICE_MEMORY apart and retry another type (#3897).
    VkDeviceMemory
    allocate_memory(VkDeviceSize bytes, uint32_t memory_type, bool persistently_map = false,
                    VkResult* setup_status = nullptr, VkResult* allocation_status = nullptr,
                    const std::source_location& where = std::source_location::current()) {
        if (setup_status) *setup_status = VK_SUCCESS;
        if (allocation_status) *allocation_status = VK_SUCCESS;
        if (memory_type == UINT32_MAX) {
            if (setup_status) *setup_status = VK_ERROR_FEATURE_NOT_PRESENT;
            if (allocation_status) *allocation_status = VK_ERROR_FEATURE_NOT_PRESENT;
            return VK_NULL_HANDLE;
        }
        // Fault controls are scoped to the caller requesting exact setup errors
        // (retile), at the actual driver boundaries rather than after propagation.
        auto allocate = [&](const VkMemoryAllocateInfo& info, VkDeviceMemory* result) {
            const auto injected = setup_status ? g_next_retile_allocation_for_test.exchange(
                VK_SUCCESS, std::memory_order_acq_rel) : VK_SUCCESS;
            if (injected != VK_SUCCESS) return injected;
            // Counted HERE, at the one place a driver allocation really happens. The pool above
            // recycles allocations, so counting in allocate_memory's body would measure prosper's
            // churn rather than its footprint -- the opposite of the question (#3533).
            return prosper::gpu::allocate_device_memory(device, &info, result, where);
        };
        auto map = [&](VkDeviceMemory allocation, VkDeviceSize size, void** mapping) {
            const auto injected = setup_status ? g_next_retile_mapping_for_test.exchange(
                VK_SUCCESS, std::memory_order_acq_rel) : VK_SUCCESS;
            return injected != VK_SUCCESS ? injected : vkMapMemory(device, allocation, 0, size, 0, mapping);
        };
        const ComputeMemoryKey key{bytes, memory_type};
        static const bool best_fit_reuse =
            std::getenv("PROSPER_COMPUTE_MEMORY_POOL_EXACT") == nullptr;
        if (compute_memory_pool_enabled()) {
            std::lock_guard<std::mutex> lock(memory_pool.mutex);
            // Exact-size-only reuse fragmented Astro Bot's 256 MiB pool across many nearly-identical
            // image/staging sizes, forcing hundreds of fresh AMD BO allocations and kernel page-zero
            // passes. The block keeps its REAL size in active so release/accounting remain exact and a
            // large allocation is never accidentally treated as a smaller one.
            if (const auto idle =
                    memory_pool.idle.take(memory_place(memory_type), key, !best_fit_reuse, where)) {
                const auto& [allocation_key, allocation] = *idle;
                ++memory_pool.hits;
                memory_pool.active.emplace(allocation, allocation_key);
                if (persistently_map && persistent_mapping_enabled() &&
                    memory_pool.persistent_mappings.find(allocation) ==
                        memory_pool.persistent_mappings.end()) {
                    void* mapping = nullptr;
                    const auto mapped = map(allocation, allocation_key.bytes, &mapping);
                    if (setup_status) *setup_status = mapped;
                    if (mapped == VK_SUCCESS)
                        memory_pool.persistent_mappings.emplace(allocation, mapping);
                }
                return allocation;
            }
            ++memory_pool.misses;
        }

        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = bytes;
        allocation.memoryTypeIndex = memory_type;
        VkDeviceMemory result = VK_NULL_HANDLE;
        VkResult allocation_result = allocate(allocation, &result);
        if (allocation_result != VK_SUCCESS && allocation_result != VK_ERROR_DEVICE_LOST &&
            compute_memory_pool_enabled()) {
            // Cached allocations are expendable. Under real heap pressure, release them before
            // propagating OOM so an enlarged reuse cache can never strand memory needed now.
            retire_chained(true);   // they hold allocations of their own
            size_t released = 0;
            for (auto& [key, cached] : buffer_cache)
                if (!cached.pins && cached.device_copy.storage.memory) {
                    cached.device_copy.drop(*this);
                    ++released;   // a large one goes to the driver, not to the pool
                }
            released += release_available_memory();
            if (released) {
                fprintf(stderr,
                        "[compute] allocation failed (%d); evicted %zu cached allocation(s) and retrying\n",
                        static_cast<int>(allocation_result), released);
                allocation_result = allocate(allocation, &result);
            }
        }
        if (setup_status) *setup_status = allocation_result;
        if (allocation_status) *allocation_status = allocation_result;
        // The budget reports the failure from inside allocate_device_memory, which is the only
        // place that sees every one of them (#3533).
        if (allocation_result != VK_SUCCESS) return VK_NULL_HANDLE;
        if (compute_memory_pool_enabled()) {
            std::lock_guard<std::mutex> lock(memory_pool.mutex);
            memory_pool.active.emplace(result, key);
            if (persistently_map && persistent_mapping_enabled()) {
                void* mapping = nullptr;
                const auto mapped = map(result, bytes, &mapping);
                if (setup_status) *setup_status = mapped;
                if (mapped == VK_SUCCESS)
                    memory_pool.persistent_mappings.emplace(result, mapping);
            }
        }
        return result;
    }

    VkResult map_memory(VkDeviceMemory allocation, VkDeviceSize offset, VkDeviceSize bytes,
                        void** mapping) {
        if (compute_memory_pool_enabled() && persistent_mapping_enabled()) {
            std::lock_guard<std::mutex> lock(memory_pool.mutex);
            const auto found = memory_pool.persistent_mappings.find(allocation);
            if (found != memory_pool.persistent_mappings.end()) {
                *mapping = static_cast<uint8_t*>(found->second) + offset;
                return VK_SUCCESS;
            }
        }
        return vkMapMemory(device, allocation, offset, bytes, 0, mapping);
    }

    void unmap_memory(VkDeviceMemory allocation) {
        if (compute_memory_pool_enabled() && persistent_mapping_enabled()) {
            std::lock_guard<std::mutex> lock(memory_pool.mutex);
            if (memory_pool.persistent_mappings.find(allocation) !=
                memory_pool.persistent_mappings.end())
                return;
        }
        vkUnmapMemory(device, allocation);
    }

    void release_memory(VkDeviceMemory allocation) {
        if (!allocation) return;
        if (!compute_memory_pool_enabled()) {
            prosper::gpu::free_device_memory(device, allocation);
            return;
        }
        std::lock_guard<std::mutex> lock(memory_pool.mutex);
        auto found = memory_pool.active.find(allocation);
        if (found == memory_pool.active.end()) {
            if (memory_pool.persistent_mappings.erase(allocation))
                vkUnmapMemory(device, allocation);
            prosper::gpu::free_device_memory(device, allocation);
            return;
        }
        const ComputeMemoryKey key = found->second;
        memory_pool.active.erase(found);
        const auto discard = [this](VkDeviceMemory memory) {
            ++memory_pool.discarded;
            free_pooled_memory(memory);
        };
        const IdleComputeMemory::Place place = memory_place(key.memory_type);
        if (!memory_pool.idle.keep(place, {key, allocation}, compute_memory_pool_limit(), discard))
            discard(allocation);
    }

    ComputeMemoryPoolStats memory_pool_stats() {
        std::lock_guard<std::mutex> lock(memory_pool.mutex);
        return {memory_pool.idle.bytes(IdleComputeMemory::Place::Card),
                memory_pool.idle.bytes(IdleComputeMemory::Place::Host),
                memory_pool.idle.count(),
                memory_pool.hits,
                memory_pool.misses,
                memory_pool.discarded};
    }

    void release_cached_memory() {
        if (!device) return;
        release_available_memory();
        std::lock_guard<std::mutex> lock(memory_pool.mutex);
        for (const auto& [allocation, key] : memory_pool.active) {
            (void)key;
            if (memory_pool.persistent_mappings.erase(allocation))
                vkUnmapMemory(device, allocation);
            prosper::gpu::free_device_memory(device, allocation);
        }
        memory_pool.active.clear();
        memory_pool.persistent_mappings.clear();
    }

    void release_cached_buffers() {
        if (!device) return;
        for (auto& [key, cached] : buffer_cache) {
            (void)key;
            cached.write_watches.clear();
            if (cached.buffer) vkDestroyBuffer(device, cached.buffer, nullptr);
            if (cached.memory) release_memory(cached.memory);
            if (cached.result_buffer) vkDestroyBuffer(device, cached.result_buffer, nullptr);
            if (cached.result_memory) release_memory(cached.result_memory);
            cached.device_copy.storage.destroy(*this);
        }
        shared_device_buffer.destroy(*this);
        buffer_cache.clear();
        buffer_cache_bytes = 0;
    }

    void release_cached_images() {
        if (!device) return;
        for (auto& [key, cached] : image_cache) {
            (void)key;
            destroy_cached_image_resources(cached);
        }
        image_cache.clear();
        image_cache_bytes = 0;
    }

    void begin_write_watch_promotions() {
        write_watch_promotion_budget.reset(
            prosper::frontend::compute_write_watch_promotion_budget_bytes());
        if (!write_watch_census_report_enabled()) return;
        // Report periodically as well as at exit, for the same reason the alias census does: a
        // bounded run is usually stopped with SIGTERM, whose default action skips atexit entirely,
        // and an atexit-only census then yields a clean run and no number.
        if (++write_watch_census_submits % 256 == 0) report_write_watch_census();
        static const bool once = [] { std::atexit(report_write_watch_census); return true; }();
        (void)once;
    }
    uint64_t write_watch_census_submits = 0;

    // #3307. Separate counter and separate gate from the write-watch census above: the two answer
    // different questions and are read in different runs, and sharing a period would make one
    // report's cadence an artefact of the other's variable being set.
    void report_image_borrow_census_periodically() {
        if (!image_borrow_census_report_enabled()) return;
        if (++image_borrow_census_submits % 256 == 0) report_image_borrow_census();
        static const bool once = [] { std::atexit(report_image_borrow_census); return true; }();
        (void)once;
    }
    uint64_t image_borrow_census_submits = 0;

    // Its own gate and its own period, for the reason the comment above gives: a shared cadence makes
    // one report's timing an artefact of the other's variable.
    //
    // BOTH mechanisms, and the roles are the opposite way round from the obvious reading: the PERIODIC
    // report is the one that survives a routed run, because SIGTERM's default action terminates
    // without running atexit handlers at all. atexit is the fallback for an ordinary return from
    // main(). An earlier version of this comment had the two swapped.
    void report_gpu_retile_census_periodically() {
        if (!gpu_retile_census_enabled()) return;
        if (++gpu_retile_census_submits % 256 == 0) gpu_retile_census().report();
        static const bool once = [] { std::atexit([] { gpu_retile_census().report(); }); return true; }();
        (void)once;
    }
    uint64_t gpu_retile_census_submits = 0;

    bool may_promote_write_watch_before_exact(size_t source_bytes,
                                              uint32_t stable_validations) {
        const uint32_t promotion_validations =
            compute_write_watch_promotion_validations();
        const uint32_t prospective_stability = update_write_watch_stability(
            stable_validations, true, promotion_validations);
        // The defer minimum defaults to the historical literal 1, which makes the policy's size
        // exemption unreachable and leaves the stability ladder as the only route to a watch. See
        // prosper::frontend::compute_write_watch_defer_min_bytes() for why that is an open question rather than an
        // obvious defect, and do not change its default without production census numbers -- #3155
        // has already retracted one measurement and closed one PR that retuned this mechanism.
        const bool threshold_met = should_promote_write_watch(
            source_bytes, prospective_stability,
            prosper::frontend::compute_write_watch_defer_min_bytes(), promotion_validations);
        const bool granted =
            threshold_met && write_watch_promotion_budget.try_consume(source_bytes);
        g_write_watch_census.record_promotion_decision(
            stable_validations, threshold_met, granted);
        return granted;
    }

    enum class SnapshotReason { Unattributed, HostData, ReadModifyWrite, ContentChanged };

    void remember_image_source_snapshot(CachedComputeImage& cached,
                                        const uint8_t* source, size_t bytes,
                                        bool storage_result = false,
                                        SnapshotReason reason = SnapshotReason::Unattributed) {
        if (!source) return;
        // Not worth the wait: without the copy the next use asks the journal, or fills it again.
        if (prosper::host::pending_gpu_write(reinterpret_cast<uint64_t>(source), bytes)) {
            std::vector<uint8_t>().swap(cached.source_snapshot);
            return;
        }
        cached.source_snapshot.assign(source, source + bytes);
        ++image_source_snapshot_copies;
        image_source_snapshot_bytes += bytes;
        if (storage_result) {
            ++storage_result_snapshot_copies;
            storage_result_snapshot_bytes += bytes;
        }
        switch (reason) {
        case SnapshotReason::HostData:
            ++snapshot_reason_host_data_copies; snapshot_reason_host_data_bytes += bytes; break;
        case SnapshotReason::ReadModifyWrite:
            ++snapshot_reason_rmw_copies; snapshot_reason_rmw_bytes += bytes; break;
        case SnapshotReason::ContentChanged:
            ++snapshot_reason_changed_copies; snapshot_reason_changed_bytes += bytes; break;
        case SnapshotReason::Unattributed: break;
        }
    }

    void update_image_source_snapshot_layers(CachedComputeImage& cached,
                                             const uint8_t* source, size_t bytes,
                                             uint32_t depth, uint64_t written_layers_mask,
                                             size_t layer_stride, size_t slice_bytes,
                                             size_t mip_offset) {
        if (!source || !bytes) return;
        if (cached.source_snapshot.size() != bytes || depth <= 1 || depth > 64 ||
            written_layers_mask == ~0ULL || layer_stride == 0 || slice_bytes == 0 ||
            mip_offset > bytes || slice_bytes > bytes - mip_offset ||
            layer_stride > (bytes - mip_offset - slice_bytes) / (depth - 1)) {
            remember_image_source_snapshot(
                cached, source, bytes, true, SnapshotReason::ReadModifyWrite);
            return;
        }
        size_t copied = 0;
        for (uint32_t layer = 0; layer < depth && layer < 64; ++layer) {
            if (!(written_layers_mask & (1ULL << layer))) continue;
            const size_t offset = layer_stride * layer + mip_offset;
            std::memcpy(cached.source_snapshot.data() + offset, source + offset, slice_bytes);
            copied += slice_bytes;
        }
        ++image_source_snapshot_copies;
        image_source_snapshot_bytes += copied;
        ++storage_result_snapshot_copies;
        storage_result_snapshot_bytes += copied;
        ++snapshot_reason_rmw_copies;
        snapshot_reason_rmw_bytes += copied;
    }

    bool make_buffer_cache_room(VkDeviceSize bytes, bool idle_only = false) {
        const VkDeviceSize limit = persistent_compute_buffer_limit(this->memory);
        if (bytes > limit) return false;
        if (buffer_cache_bytes <= limit - bytes) return true;
        // A refusal must not destroy reusable entries first. Pins cover both the primary buffer
        // and any result-baseline handle borrowed by an in-flight BoundBuffer.
        const VkDeviceSize needed = buffer_cache_bytes - (limit - bytes);
        // Optional result baselines may retire old owners, but must never compete with a recently
        // accessed primary working set. This is a cache-access grace period, not elapsed time.
        // Pins remain authoritative even after arbitrarily many accesses by other buffers.
        auto can_reclaim = [&](const CachedComputeBuffer& cached) {
            return !cached.pins && (!idle_only ||
                (cached.last_use <= buffer_cache_clock &&
                 buffer_cache_clock - cached.last_use >= 256));
        };
        VkDeviceSize reclaimable = 0;
        for (const auto& [key, cached] : buffer_cache) {
            if (!can_reclaim(cached)) continue;
            reclaimable += cached.allocation_bytes;
            if (reclaimable >= needed) break;
        }
        if (reclaimable < needed)
            return retire_chained(true) && make_buffer_cache_room(bytes, idle_only);
        while (buffer_cache_bytes > limit - bytes) {
            auto victim = buffer_cache.end();
            for (auto it = buffer_cache.begin(); it != buffer_cache.end(); ++it) {
                if (!can_reclaim(it->second)) continue;
                // Optional comparisons must not displace the input/result allocation they exist
                // to accelerate. Reclaim the oldest unpinned baseline before an entire primary.
                const bool has_result = it->second.result_buffer != VK_NULL_HANDLE;
                if (victim == buffer_cache.end() ||
                    (has_result && !victim->second.result_buffer) ||
                    (has_result == (victim->second.result_buffer != VK_NULL_HANDLE) &&
                     it->second.last_use < victim->second.last_use))
                    victim = it;
            }
            if (victim == buffer_cache.end()) return false;
            if (victim->second.result_buffer) {
                auto& cached = victim->second;
                vkDestroyBuffer(device, cached.result_buffer, nullptr);
                release_memory(cached.result_memory);
                buffer_cache_bytes -= cached.result_allocation_bytes;
                cached.allocation_bytes -= cached.result_allocation_bytes;
                cached.result_buffer = VK_NULL_HANDLE;
                cached.result_memory = VK_NULL_HANDLE;
                cached.result_bytes = 0;
                cached.result_allocation_bytes = 0;
                continue;
            }
            victim->second.write_watches.clear();
            if (victim->second.buffer) vkDestroyBuffer(device, victim->second.buffer, nullptr);
            if (victim->second.memory) release_memory(victim->second.memory);
            victim->second.device_copy.storage.destroy(*this);
            buffer_cache_bytes -= victim->second.allocation_bytes;
            buffer_cache.erase(victim);
        }
        return true;
    }

    // A replaced arena's entry is dead weight against the cache budget; drop it unless a dispatch
    // still holds it.
    void drop_cached_buffer(const ComputeBufferCacheKey& key) {
        const auto found = buffer_cache.find(key);
        if (found == buffer_cache.end()) return;
        if (found->second.pins) retire_chained(true);
        if (found->second.pins) return;
        found->second.write_watches.clear();
        if (found->second.buffer) vkDestroyBuffer(device, found->second.buffer, nullptr);
        if (found->second.memory) release_memory(found->second.memory);
        if (found->second.result_buffer)
            vkDestroyBuffer(device, found->second.result_buffer, nullptr);
        if (found->second.result_memory) release_memory(found->second.result_memory);
        found->second.device_copy.storage.destroy(*this);
        buffer_cache_bytes -= found->second.allocation_bytes;
        buffer_cache.erase(found);
    }

    bool acquire_cached_buffer(const ComputeBufferCacheKey& key, const uint8_t* source,
                               VkBuffer& buffer, VkDeviceMemory& memory, bool& upload_skipped,
                               uint32_t& dirty_watch_chunks, uint32_t& total_watch_chunks,
                               ComputeBufferTiming& timing) {
        auto found = buffer_cache.find(key);
        if (found == buffer_cache.end()) {
            timing.cache = "miss";
            return false;
        }
        timing.cache = "hit";
        ComputeBufferCostScope validation_cost(timing.enabled, timing.validation_ms);
        CachedComputeBuffer& cached = found->second;
        cached.last_use = ++buffer_cache_clock;
        ++cached.pins;
        buffer = cached.buffer;
        memory = cached.memory;
        const bool submit_unchanged = cached.content_valid && !key.host_data &&
            prosper::gpu::guest_gpu_writes_since(cached.validation_snapshot,
                                                  key.gpu_addr, key.bytes) ==
                prosper::gpu::GuestGpuWriteQuery::Unchanged;
        std::vector<size_t> dirty_chunks;
        bool watches_complete = cached.content_valid && !cached.write_watches.empty();
        if (!submit_unchanged) {
            for (size_t i = 0; i < cached.write_watches.size(); ++i) {
                ++total_watch_chunks;
                const auto query = cached.write_watches[i].watch.query();
                if (query == prosper::host::GuestWriteWatchQuery::Unknown) {
                    watches_complete = false;
                } else if (query == prosper::host::GuestWriteWatchQuery::Dirty) {
                    dirty_chunks.push_back(i);
                }
            }
        }
        dirty_watch_chunks = static_cast<uint32_t>(dirty_chunks.size());
        upload_skipped = submit_unchanged || (watches_complete && dirty_chunks.empty());
        timing.validation = submit_unchanged ? "journal" : upload_skipped ? "watch"
                            : watches_complete ? "dirty-chunks" : "full";
        if (submit_unchanged) g_write_watch_census.record_journal_skip(key.bytes);
        else if (upload_skipped) g_write_watch_census.record_watch_skip(key.bytes);
        if (!upload_skipped) {
            // A source refresh may replace any primary byte. Conservatively discard even
            // when an exact comparison later discovers that the dirty input stayed equal.
            cached.uniform_fill_valid = false;
            // A dispatch that is still running may read or write these bytes.
            if (cached.pins > 1) retire_chained(true);
            // Establish the mutation boundary before the authoritative guest-byte comparison.
            // Arming after memcmp would leave a compare-to-arm gap where a concurrent guest CPU
            // write could become permanently invisible to this cache entry.
            {
                ComputeBufferCostScope cost(timing.enabled, timing.upload_watch_ms);
                prepare_cached_buffer_write_watches_before_exact(key);
            }
            void* mapped = nullptr;
            VkResult map_result;
            {
                ComputeBufferCostScope cost(timing.enabled, timing.upload_map_ms);
                map_result = map_memory(cached.memory, 0, key.bytes, &mapped);
            }
            if (map_result != VK_SUCCESS) {
                timing.cache = "map-failed";
                --cached.pins;
                buffer = VK_NULL_HANDLE;
                memory = VK_NULL_HANDLE;
                return false;
            }
            if (watches_complete) {
                bool changed = false;
                auto* destination = static_cast<uint8_t*>(mapped);
                // One census record per ACQUISITION, carrying the summed dirty-chunk bytes, so the
                // three proofs stay a partition of the same denominator. This partial compare is
                // exactly what an armed watch buys on the buffer path: the clean chunks are never
                // read.
                uint64_t compared_bytes = 0;
                for (size_t index : dirty_chunks) {
                    const ComputeBufferWriteWatchChunk& chunk = cached.write_watches[index];
                    compared_bytes += chunk.bytes;
                    bool equal;
                    {
                        ComputeBufferCostScope cost(timing.enabled, timing.upload_compare_ms);
                        equal = std::memcmp(destination + chunk.offset, source + chunk.offset,
                                            chunk.bytes) == 0;
                    }
                    if (equal) continue;
                    {
                        ComputeBufferCostScope cost(timing.enabled, timing.upload_copy_ms);
                        std::memcpy(destination + chunk.offset, source + chunk.offset, chunk.bytes);
                    }
                    timing.uploaded_bytes += chunk.bytes;
                    changed = true;
                }
                g_write_watch_census.record_exact_compare(compared_bytes, source);
                timing.compared_bytes += compared_bytes;
                upload_skipped = !changed;
            } else {
                g_write_watch_census.record_exact_compare(key.bytes, source);
                // Default: one pass copies each differing 64 KiB block as it is found, so compare and
                // copy are fused and the whole cost lands in upload_compare_ms (upload_copy_ms stays
                // 0). PROSPER_NO_COMPUTE_BLOCK_SYNC=1 restores the separate compare and full copy.
                static const bool block_sync = !PROSPER_ENV_ON("PROSPER_NO_COMPUTE_BLOCK_SYNC");
                bool changed;
                {
                    ComputeBufferCostScope cost(timing.enabled, timing.upload_compare_ms);
                    if (block_sync) {
                        const uint64_t copied = sync_compute_buffer_blocks(mapped, source, key.bytes);
                        timing.uploaded_bytes += copied;
                        changed = copied != 0;
                    } else {
                        changed = !compute_buffers_equal(mapped, source, key.bytes);
                    }
                }
                timing.compared_bytes += key.bytes;
                if (changed && !block_sync) {
                    ComputeBufferCostScope cost(timing.enabled, timing.upload_copy_ms);
                    copy_compute_buffer(mapped, source, key.bytes);
                    timing.uploaded_bytes += key.bytes;
                }
                upload_skipped = !changed;
            }
            {
                ComputeBufferCostScope cost(timing.enabled, timing.upload_map_ms);
                unmap_memory(cached.memory);
            }
            cached.content_valid = true;
            if (!upload_skipped) {
                cached.device_copy.current = cached.result_current = false;
                cached.generation = prosper::frontend::next_buffer_generation();
            }
            if (!key.host_data) {
                ComputeBufferCostScope cost(timing.enabled, timing.upload_watch_ms);
                validate_cached_buffer_source(key, upload_skipped
                    ? ComputeBufferSourceProof::ExactUnchanged
                    : ComputeBufferSourceProof::Changed, true);
            }
        }
        return true;
    }

    bool retain_buffer(const ComputeBufferCacheKey& key, VkBuffer buffer, VkDeviceMemory memory,
                       VkDeviceSize allocation_bytes) {
        if (buffer_cache.find(key) != buffer_cache.end()) return false;
        if (!make_buffer_cache_room(allocation_bytes)) return false;
        CachedComputeBuffer cached;
        cached.buffer = buffer;
        cached.memory = memory;
        cached.allocation_bytes = allocation_bytes;
        cached.last_use = ++buffer_cache_clock;
        cached.pins = 1;
        if (!key.host_data)
            cached.validation_snapshot = prosper::gpu::guest_gpu_write_snapshot();
        auto [it, inserted] = buffer_cache.emplace(key, std::move(cached));
        if (!inserted) return false;
        buffer_cache_bytes += allocation_bytes;
        return true;
    }

    void release_cached_buffer(const ComputeBufferCacheKey& key) {
        auto found = buffer_cache.find(key);
        if (found != buffer_cache.end() && found->second.pins) --found->second.pins;
    }

    void prepare_cached_buffer_write_watches_before_exact(
        const ComputeBufferCacheKey& key) {
        auto found = buffer_cache.find(key);
        if (found == buffer_cache.end() || key.host_data) return;
        CachedComputeBuffer& cached = found->second;
        if (cached.write_watches.empty()) {
            if (!may_promote_write_watch_before_exact(
                    key.bytes, cached.write_watch_stable_validations))
                return;
            for (uint32_t offset = 0; offset < key.bytes;) {
                const uint32_t bytes = std::min(kComputeBufferWriteWatchChunkBytes,
                                                key.bytes - offset);
                cached.write_watches.push_back({
                    offset, bytes,
                    prosper::host::GuestWriteWatch::create(key.gpu_addr + offset, bytes)});
                offset += bytes;
            }
            return;
        }
        for (ComputeBufferWriteWatchChunk& chunk : cached.write_watches) {
            if (chunk.watch && chunk.watch.rearm()) continue;
            chunk.watch.reset();
            chunk.watch = prosper::host::GuestWriteWatch::create(
                key.gpu_addr + chunk.offset, chunk.bytes);
        }
    }

    void validate_cached_buffer_source(const ComputeBufferCacheKey& key,
                                       ComputeBufferSourceProof proof,
                                       bool watch_prepared_before_validation = false) {
        auto found = buffer_cache.find(key);
        if (found == buffer_cache.end() || key.host_data) return;
        CachedComputeBuffer& cached = found->second;
        cached.content_valid = true;
        cached.validation_snapshot = prosper::gpu::guest_gpu_write_snapshot();
        // An unchanged publication preserves the proof already earned at acquisition. Counting
        // it again promotes too early; treating it as changed prevents writable buffers from ever
        // reaching the normal promotion threshold across submits.
        if (proof != ComputeBufferSourceProof::PublishedUnchanged)
            cached.write_watch_stable_validations = update_write_watch_stability(
                cached.write_watch_stable_validations,
                proof == ComputeBufferSourceProof::ExactUnchanged,
                compute_write_watch_promotion_validations());
        if (watch_prepared_before_validation || cached.write_watches.empty()) return;
        for (ComputeBufferWriteWatchChunk& chunk : cached.write_watches) {
            if (chunk.watch && chunk.watch.rearm()) continue;
            chunk.watch.reset();
            chunk.watch = prosper::host::GuestWriteWatch::create(
                key.gpu_addr + chunk.offset, chunk.bytes);
        }
    }

    void invalidate_cached_buffer_source(const ComputeBufferCacheKey& key) {
        const auto found = buffer_cache.find(key);
        if (found != buffer_cache.end()) {
            found->second.content_valid = false;
            found->second.uniform_fill_valid = false;
            found->second.write_watch_stable_validations = 0;
        }
    }

    bool cached_buffer_matches_fill(const ComputeBufferCacheKey& key, VkBuffer primary,
                                    const std::array<uint32_t, 4>& pattern) const {
        const auto found = buffer_cache.find(key);
        return found != buffer_cache.end() && found->second.buffer == primary &&
            found->second.pins && found->second.content_valid &&
            found->second.uniform_fill_valid && found->second.uniform_fill_pattern == pattern;
    }

    // A dispatch is about to write the buffer.
    void forget_cached_buffer_proofs(BoundBuffer& buffer) {
        const auto found = buffer_cache.find(buffer.cache_key);
        if (found == buffer_cache.end()) return;
        found->second.uniform_fill_valid = found->second.result_current = false;
        buffer.generation_before = found->second.generation;
        buffer.generation_written = found->second.generation =
            prosper::frontend::next_buffer_generation();
    }

    // The dispatch wrote what was there already, and nobody has written it since.
    void cached_buffer_kept_its_bytes(const BoundBuffer& buffer) {
        const auto found = buffer_cache.find(buffer.cache_key);
        if (found != buffer_cache.end() && buffer.generation_written &&
            found->second.generation == buffer.generation_written)
            found->second.generation = buffer.generation_before;
    }

    // It has completed, and refreshed every previous result it was given.
    void results_refreshed(const std::vector<BoundBuffer>& buffers) {
        for (const BoundBuffer& buffer : buffers)
            if (buffer.alias_of == SIZE_MAX && buffer.writable && buffer.result_baseline)
                if (const auto found = buffer_cache.find(buffer.cache_key);
                    found != buffer_cache.end())
                    found->second.result_current = true;
    }

    bool cached_result_current(const ComputeBufferCacheKey& key) const {
        const auto found = buffer_cache.find(key);
        return found != buffer_cache.end() && found->second.result_current;
    }

    void remember_cached_buffer_fill(const ComputeBufferCacheKey& key, VkBuffer primary,
                                     const std::array<uint32_t, 4>& pattern) {
        const auto found = buffer_cache.find(key);
        if (found == buffer_cache.end() || found->second.buffer != primary ||
            !found->second.pins || !found->second.content_valid) return;
        found->second.uniform_fill_pattern = pattern;
        found->second.uniform_fill_valid = true;
    }

    bool cached_buffer_result_buffer(const ComputeBufferCacheKey& key, VkDeviceSize bytes,
                                     VkBuffer& result) const {
        const auto found = buffer_cache.find(key);
        if (found == buffer_cache.end() || found->second.result_bytes != bytes ||
            !found->second.result_buffer)
            return false;
        result = found->second.result_buffer;
        return true;
    }

    bool retain_cached_buffer_result(const ComputeBufferCacheKey& key,
                                     const uint8_t* result, ComputeBufferTiming& timing) {
        ComputeBufferCostScope cost(timing.enabled, timing.baseline_ms);
        timing.baseline = "disabled";
        if (!persistent_compute_buffer_result_enabled(
                key.bytes, prosper::frontend::compared_buffer_minimum_mib(
                               compute_memory_is_discrete(), this->memory)))
            return false;
        timing.baseline = "invalid";
        if (!result || !key.bytes || (key.bytes & 15u)) return false;
        timing.baseline = "device-limit";
        if (!result_compare_group_count(key.bytes)) return false;
        auto found = buffer_cache.find(key);
        timing.baseline = "missing-entry";
        if (found == buffer_cache.end()) return false;
        timing.baseline = "already-present";
        if (found->second.result_buffer) return false;

        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = key.bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer buffer = VK_NULL_HANDLE;
        timing.baseline = "create-failed";
        if (vkCreateBuffer(device, &bci, nullptr, &buffer) != VK_SUCCESS) return false;
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device, buffer, &requirements);
        // Keep the recent primary working set intact. A full-cache census found old owners can
        // otherwise strand enough capacity for useful comparisons indefinitely. Admission proves
        // the complete request fits before reclaiming anything; pinned and recent owners are excluded.
        static const bool reclaim_idle =
            std::getenv("PROSPER_NO_IDLE_COMPUTE_BUFFER_RECLAIM") == nullptr;
        const VkDeviceSize limit = persistent_compute_buffer_limit(this->memory);
        const bool fits = requirements.size <= limit &&
            (buffer_cache_bytes <= limit - requirements.size ||
             (reclaim_idle && make_buffer_cache_room(requirements.size, true)));
        if (!fits) {
            timing.baseline = "budget";
            vkDestroyBuffer(device, buffer, nullptr);
            return false;
        }
        const VkDeviceMemory result_memory =
            allocate_compare_memory(*this, compute_memory_is_discrete(), requirements);
        if (!result_memory || vkBindBufferMemory(device, buffer, result_memory, 0) != VK_SUCCESS) {
            timing.baseline = "memory-failed";
            if (result_memory) release_memory(result_memory);
            vkDestroyBuffer(device, buffer, nullptr);
            return false;
        }
        void* mapped = nullptr;
        if (map_memory(result_memory, 0, key.bytes, &mapped) != VK_SUCCESS) {
            timing.baseline = "map-failed";
            release_memory(result_memory);
            vkDestroyBuffer(device, buffer, nullptr);
            return false;
        }
        copy_compute_buffer(mapped, result, key.bytes);
        unmap_memory(result_memory);

        // Publish ownership only after the optional allocation and seed copy succeeded.
        found = buffer_cache.find(key);
        if (found == buffer_cache.end() || found->second.result_buffer) {
            timing.baseline = found == buffer_cache.end() ? "missing-entry" : "already-present";
            release_memory(result_memory);
            vkDestroyBuffer(device, buffer, nullptr);
            return false;
        }
        found->second.result_buffer = buffer;
        found->second.result_memory = result_memory;
        found->second.result_bytes = key.bytes;
        found->second.result_current = true;
        found->second.result_allocation_bytes = requirements.size;
        found->second.allocation_bytes += requirements.size;
        buffer_cache_bytes += requirements.size;
        timing.baseline = "created";
        return true;
    }

    void destroy_cached_image_resources(CachedComputeImage& cached) {
        cached.write_watch.reset();
        if (cached.image) vkDestroyImage(device, cached.image, nullptr);
        if (cached.memory) release_memory(cached.memory);
        if (cached.result_buffer) vkDestroyBuffer(device, cached.result_buffer, nullptr);
        if (cached.result_memory) release_memory(cached.result_memory);
        cached.image = VK_NULL_HANDLE;
        cached.memory = VK_NULL_HANDLE;
        cached.result_buffer = VK_NULL_HANDLE;
        cached.result_memory = VK_NULL_HANDLE;
    }

    bool make_image_cache_room(VkDeviceSize bytes) {
        const VkDeviceSize limit = persistent_compute_image_limit(memory);
        if (bytes > limit) return false;
        while (image_cache_bytes > limit - bytes) {
            auto victim = image_cache.end();
            for (auto it = image_cache.begin(); it != image_cache.end(); ++it) {
                if (it->second.pins) continue;
                if (victim == image_cache.end() ||
                    it->second.last_use < victim->second.last_use)
                    victim = it;
            }
            if (victim == image_cache.end()) {
                if (retire_chained(true)) continue;
                return false;
            }
            destroy_cached_image_resources(victim->second);
            image_cache_bytes -= victim->second.allocation_bytes;
            image_cache.erase(victim);
        }
        return true;
    }

    bool acquire_cached_image(const ComputeImageCacheKey& key, const uint8_t* source,
                              uint64_t validation_epoch, VkImage& image,
                              VkDeviceMemory& memory, bool& upload_skipped,
                              bool source_snapshot_required = true) {
        auto found = image_cache.find(key);
        if (found == image_cache.end()) return false;
        CachedComputeImage& cached = found->second;
        cached.last_use = ++image_cache_clock;
        ++cached.pins;
        cached.equals_guest_memory = false;
        image = cached.image;
        memory = cached.memory;
        if (cached.newer_than_guest_memory) {
            upload_skipped = true;
            return true;
        }
        if (!key.host_data && validation_epoch && cached.validation_epoch == validation_epoch) {
            upload_skipped = cached.validation_result;
            return true;
        }
        // Capture-owned bytes are not architectural guest mappings: direct writes to host_data do
        // not enter the submit journal and cannot be protected by GuestWriteWatch. Validate those
        // entries only against their exact retained snapshot. This makes warm replay exercise the
        // same image residency as live execution without ever trusting an unrelated guest address.
        const bool exact_source_only = key.host_data != 0;
        prosper::host::GuestResultView kept;
        if (!exact_source_only)
            prosper::host::find_deferred_guest_result(key.gpu_addr, key.guest_bytes, kept);
        const uint64_t version = kept.version;
        const bool version_unchanged =
            cached.content_valid && version && cached.content_version == version;
        cached.content_version = version;
        const bool has_snapshot = cached.source_snapshot.size() == key.guest_bytes;
        // What the image was filled from, and where to read what it should hold now.
        const uint8_t* const filled_from =
            cached.content.bytes ? cached.content.bytes
                                 : (has_snapshot ? cached.source_snapshot.data() : nullptr);
        const uint8_t* const wanted = kept.bytes ? kept.bytes : source;
        // A result that is still being made counts as new: comparing it would cost the wait.
        const bool still_running =
            !prosper::host::gpu_completion_reached(kept.ready) ||
            !prosper::host::gpu_completion_reached(cached.content.ready) ||
            (wanted &&
             prosper::host::pending_gpu_write(reinterpret_cast<uint64_t>(wanted), key.guest_bytes));
        // A named result decides alone: the journal knows addresses, and the same memory may have
        // been written through another one.
        const bool submit_unchanged =
            cached.content_valid && !version && !exact_source_only &&
            prosper::gpu::guest_gpu_writes_since(cached.validation_snapshot, key.gpu_addr,
                                                 key.guest_bytes) ==
                prosper::gpu::GuestGpuWriteQuery::Unchanged;
        const prosper::host::GuestWriteWatchQuery watch_query =
            !exact_source_only && !version && !submit_unchanged && cached.content_valid &&
                    cached.write_watch
                ? cached.write_watch.query()
                : prosper::host::GuestWriteWatchQuery::Unknown;
        const bool watch_unchanged = !submit_unchanged &&
            watch_query == prosper::host::GuestWriteWatchQuery::Unchanged;
        if (!exact_source_only && cached.content_valid && !version && !submit_unchanged &&
            !watch_unchanged && source) {
            // Rearm a dirtied watch, or promote a repeatedly stable exact source, before memcmp.
            // A write racing the comparison then remains Dirty for the next acquisition instead of
            // being erased by a post-comparison rearm.
            if (cached.write_watch && !cached.write_watch.rearm())
                cached.write_watch.reset();
            if (!cached.write_watch && may_promote_write_watch_before_exact(
                    key.guest_bytes, cached.write_watch_stable_validations)) {
                cached.write_watch = prosper::host::GuestWriteWatch::create(
                    key.gpu_addr, key.guest_bytes);
            }
        }
        // Same predicate as before, split so the census can count the comparison WHERE IT RUNS.
        // Recording at the consumer would over-count: the chain reaches `exact_unchanged` through
        // several branches that never touch a byte (no source, no retained snapshot, a snapshot of
        // the wrong size, an entry whose content is not valid).
        bool exact_unchanged = false;
        if (version_unchanged) {
            g_write_watch_census.record_journal_skip(key.guest_bytes);
        } else if (cached.content_valid && !submit_unchanged && !watch_unchanged && source &&
                   filled_from && !still_running) {
            g_write_watch_census.record_exact_compare(key.guest_bytes, wanted);
            exact_unchanged = std::memcmp(filled_from, wanted, key.guest_bytes) == 0;
        } else if (submit_unchanged) {
            g_write_watch_census.record_journal_skip(key.guest_bytes);
        } else if (watch_unchanged) {
            g_write_watch_census.record_watch_skip(key.guest_bytes);
        }
        upload_skipped =
            version_unchanged || submit_unchanged || watch_unchanged || exact_unchanged;
        cached.validation_epoch = validation_epoch;
        cached.validation_result = upload_skipped;
        cached.equals_guest_memory = exact_unchanged;
        // The newest copy of the same bytes is kept, so the older one can be reused.
        if (!version_unchanged && kept.bytes && source)
            cached.content = std::move(kept);
        else if (!upload_skipped)
            cached.content = {};
        if (exact_unchanged) {
            if (!exact_source_only) {
                cached.validation_snapshot = prosper::gpu::guest_gpu_write_snapshot();
                cached.write_watch_stable_validations = update_write_watch_stability(
                    cached.write_watch_stable_validations, true,
                    compute_write_watch_promotion_validations());
            }
        } else if (!upload_skipped) {
            cached.write_watch_stable_validations = 0;
            // A kept result names its contents, so they need no copy to be compared with later.
            if (source && source_snapshot_required && !version)
                remember_image_source_snapshot(
                    cached, source, key.guest_bytes, key.storage,
                    SnapshotReason::ContentChanged);
            else if (version)
                std::vector<uint8_t>().swap(cached.source_snapshot);
            // Do not trust the new mirror until the corresponding transfer completes. A failed
            // submit leaves this false, so the next use refreshes instead of skipping stale pixels.
            cached.content_valid = false;
            cached.graphics_export_valid = false;
            cached.compute_transfer_valid = false;
        }
        return true;
    }

    // DCC-compressed guest bytes cannot authorize an upload skip, but an exact unpinned cache entry
    // still owns a perfectly compatible Vulkan allocation. Lease that allocation before preparing
    // the mandatory seed so a changing producer does not destroy and recreate tens of MiB after
    // every writeback. Invalidate all source/export authority immediately: only this dispatch's
    // forced upload plus successful DCC publication may authorize the reused allocation again.
    bool acquire_cached_image_allocation_for_forced_seed(
        const ComputeImageCacheKey& key, VkImage& image, VkDeviceMemory& memory,
        VkDeviceSize& allocation_bytes) {
        auto found = image_cache.find(key);
        if (found != image_cache.end() && found->second.pins) retire_chained(true);
        if (found == image_cache.end() || found->second.pins || !found->second.image ||
            !found->second.memory)
            return false;
        if (g_disable_next_dcc_allocation_reuse_for_test.exchange(
                false, std::memory_order_acq_rel))
            return false;
        CachedComputeImage& cached = found->second;
        cached.last_use = ++image_cache_clock;
        ++cached.pins;
        image = cached.image;
        memory = cached.memory;
        allocation_bytes = cached.allocation_bytes;
        // A zero-sized snapshot carries no authority, but retaining its capacity lets successful
        // writeback refresh the exact bytes without a second large allocation in the hot path.
        // The forced seed revokes all source/export authority, but the previous graphics
        // export's page registration still names this exact guest range. Keep that registration
        // until completed writeback can rearm it; failure and unresolved DCC cleanup reset it.
        static const bool retain_export_watch =
            std::getenv("PROSPER_NO_DCC_FORCED_EXPORT_WATCH_RETENTION") == nullptr;
        invalidate_cached_image_source(key, true, retain_export_watch);
        g_dcc_forced_seed_allocation_reuses.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // Images that had no watch on their pages when a draw of a later submission asked for them.
    std::unordered_set<uint64_t> wanted_by_later_submissions;

    void invalidate_cached_image_export(const ComputeImageCacheKey& key) {
        const auto found = image_cache.find(key);
        if (found == image_cache.end()) return;
        found->second.graphics_export_valid = false;
        found->second.compute_transfer_valid = false;
    }

    // Returns whether an entry was actually published. A publish-eligible binding whose cache entry
    // was evicted or invalidated between writeback and here leaves the consumer with nothing to
    // borrow, and that is a different failure from an ineligible binding (#3307).
    bool authorize_cached_image_export(const ComputeImageCacheKey& key,
                                       uint64_t producer_command_order, double* watch_ms = nullptr,
                                       bool* watch_had = nullptr, bool* watch_rearmed = nullptr,
                                       bool require_prearmed_watch = false,
                                       bool within_submission = false) {
        const auto found = image_cache.find(key);
        if (found == image_cache.end() || !found->second.content_valid || !found->second.image)
            return false;
        // While guest memory is the kept result that `image` holds, its hidden pages are the watch.
        const uint64_t version = kept_version(key);
        const bool holds_result = version && found->second.content_version == version;
        if (require_prearmed_watch && !holds_result &&
            (!found->second.write_watch ||
             found->second.write_watch.query() != prosper::host::GuestWriteWatchQuery::Unchanged)) {
            // This image's completed writeback armed the retained watch. A later guest writer or
            // remap must not be blessed by a second rearm at publication: the VkImage still holds
            // the earlier result. Decline all retained authority and let the next use reseed.
            invalidate_cached_image_source(key);
            return false;
        }
        found->second.graphics_export_snapshot = prosper::gpu::guest_gpu_write_snapshot();
        found->second.graphics_export_command_order = producer_command_order;
        found->second.graphics_export_valid = true;
        if (holds_result) return true;
        // The ordered journal answers until this submission ends.
        if (within_submission && !wanted_by_later_submissions.contains(key.gpu_addr)) {
            found->second.write_watch.reset();
            return true;
        }
        const auto watch_start = watch_ms ? std::chrono::steady_clock::now() :
            std::chrono::steady_clock::time_point{};
        const bool had_watch = static_cast<bool>(found->second.write_watch);
        const bool rearmed = had_watch && !require_prearmed_watch &&
            found->second.write_watch.rearm();
        if (had_watch && !rearmed && !require_prearmed_watch)
            found->second.write_watch.reset();
        if (!found->second.write_watch)
            found->second.write_watch = prosper::host::GuestWriteWatch::create(
                key.gpu_addr, key.guest_bytes);
        if (watch_had) *watch_had = had_watch;
        if (watch_rearmed) *watch_rearmed = rearmed;
        if (watch_ms)
            *watch_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - watch_start).count();
        return true;
    }

    bool authorize_cached_image_compute_transfer(const ComputeImageCacheKey& key) {
        const auto found = image_cache.find(key);
        if (found == image_cache.end() || !found->second.content_valid || !found->second.image)
            return false;
        CachedComputeImage& cached = found->second;
#if defined(_WIN32)
        // Without the fault helper Windows cannot page-protect guest mappings for dirty tracking: a
        // VEH frame is built below the interrupted SysV RSP and would corrupt the guest's live red
        // zone. Then keep one exact guest-format mirror for exportable compute results. With the
        // helper the journal and the watch decide, as on Linux, and reading a kept result here would
        // copy it home at once. A changed full-overwrite result clears the old snapshot before this
        // point; an unchanged result can keep it. The later borrower validates with memcmp, so
        // direct CPU writes still fail closed.
        if (!key.host_data && !prosper::host::guest_write_watch_available() &&
            cached.source_snapshot.empty() &&
            prosper::gpu::guest_readable(key.gpu_addr, key.guest_bytes)) {
            remember_image_source_snapshot(
                cached, reinterpret_cast<const uint8_t*>(uintptr_t(key.gpu_addr)),
                key.guest_bytes, true);
        }
#endif
        cached.compute_transfer_snapshot = prosper::gpu::guest_gpu_write_snapshot();
        cached.compute_transfer_valid = true;
        return true;
    }

    // Fills `seeds` when every layer of the array `consumer` is on the GPU: in the kept image that
    // stored it, or already in the array image under `key`.
    bool borrow_image_layers(const ComputeImageCacheKey& key,
                             const prosper::gpu::ShaderResource& consumer, VkFormat native_format,
                             std::vector<BoundImage::LayerSeed>& seeds) {
        const auto layers = prosper::frontend::separate_image_layers(consumer, key.guest_bytes);
        if (!layers || native_format == VK_FORMAT_UNDEFINED) {
            prosper::frontend::report_layers_from_guest_memory(consumer, " no separate layers");
            return false;
        }
        const auto array = image_cache.find(key);
        const bool array_valid = array != image_cache.end() && array->second.content_valid;
        seeds.assign(layers->count, {});
        bool complete = true;
        std::string words;
        for (uint32_t l = 0; l < layers->count; ++l) {
            const uint64_t address = consumer.gpu_addr + l * layers->stride;
            ComputeTransferBorrowResult result = ComputeTransferBorrowResult::NoCache;
            for (const auto& [stored, unused] : image_cache) {
                if (!prosper::frontend::stores_layer_of(stored, consumer, address,
                                                        static_cast<uint32_t>(native_format)))
                    continue;
                seeds[l].key = stored;
                if (borrow_cached_image_for_compute_transfer(stored, consumer, seeds[l].image,
                                                             false, &result))
                    break;
            }
            const bool kept = !seeds[l].image && array != image_cache.end() &&
                              array->second.layer_watches.kept(l, layers->count, array_valid);
            words.append(" ").append(kept ? "kept" : compute_transfer_borrow_result_name(result));
            complete = complete && (kept || seeds[l].image);
        }
        if (complete) return true;
        if (array_valid) prosper::frontend::report_layers_from_guest_memory(consumer, words);
        // The upload that follows makes the array provable next time. Watch before it reads memory.
        if (array != image_cache.end()) array->second.layer_watches.arm(*layers, consumer.gpu_addr);
        for (const auto& seed : seeds)
            if (seed.image) release_cached_image(seed.key);
        seeds.clear();
        return false;
    }
    // The levels that the renderer does not hold (`seeds` names those it does, or is empty): from
    // the results that dispatches stored, from the image kept under `key` where guest memory did not
    // change since, else by upload. False when every level is guest memory's: the ordinary path
    // validates such a chain as a whole. `filled` says that an earlier binding of this dispatch
    // fills the image under `key`: its watches have to catch a write since then, so they stay.
    bool borrow_image_levels(const ComputeImageCacheKey& key, bool filled,
                             const prosper::gpu::ShaderResource& consumer,
                             const prosper::gpu::MipChainPlan& plan, VkFormat native_format,
                             uint64_t program, std::vector<BoundImage::LayerSeed>& seeds) {
        bool on_gpu = !seeds.empty();
        seeds.resize(plan.level_count);
        const auto kept_chain = image_cache.find(key);
        const bool entry = kept_chain != image_cache.end();
        const bool valid = entry && kept_chain->second.content_valid;
        auto* watches = entry && !filled ? &kept_chain->second.layer_watches : nullptr;
        std::string words;
        std::vector<bool> kept(plan.level_count);
        for (uint32_t l = 0; l < plan.level_count; ++l) {
            if (seeds[l].target_addr) continue;
            const uint64_t address = prosper::gpu::mip_chain_level_address(consumer, plan, l);
            // Watch a level before anything reads it, and before a result is found to be current: a
            // write after that must count against this image.
            kept[l] = watches && watches->kept(l, plan.level_count, valid);
            if (watches && !kept[l])
                watches->arm(l, plan.level_count, address, plan.levels[l].byte_size);
            for (const auto& [stored, unused] : image_cache) {
                if (native_format == VK_FORMAT_UNDEFINED || consumer.host_data ||
                    !prosper::frontend::stores_level_of(stored, consumer, plan.levels[l], address,
                                                        static_cast<uint32_t>(native_format)))
                    continue;
                seeds[l].key = stored;
                if (borrow_cached_image_for_compute_transfer(stored, consumer, seeds[l].image))
                    break;
            }
            on_gpu |= seeds[l].image != VK_NULL_HANDLE;
        }
        for (uint32_t l = 0; l < plan.level_count; ++l) {
            auto& seed = seeds[l];
            seed.upload = !seed.image && !kept[l];
            words += seed.target_addr ? " renderer" : seed.image ? " result" : " memory";
            // Without a fill to follow, a level that was not kept is unproven.
            if (watches && (seed.target_addr || (!on_gpu && !kept[l])))
                watches->forget(l, plan.level_count);
        }
        if (!on_gpu) {
            seeds.clear();
            return false;
        }
        prosper::frontend::report_chain_sources(consumer, program, words);
        return true;
    }
    // The last acquire compared the image with memory as it is now. The submit's journal cannot say
    // that, for it does not see the CPU's writes; nor can the page watch, for it is armed after an
    // upload completes and a write during the upload is lost to it.
    bool equals_guest_memory(const ComputeImageCacheKey& key) const {
        const auto found = image_cache.find(key);
        return found != image_cache.end() && found->second.equals_guest_memory;
    }
    // Nothing shows that the array image holds what its layers held once their watches were armed.
    void forget_image_layers(const ComputeImageCacheKey& key) {
        const auto found = image_cache.find(key);
        if (found != image_cache.end()) found->second.layer_watches.watches.clear();
    }
    static uint64_t kept_version(const ComputeImageCacheKey& key) {
        return key.host_data
                   ? 0
                   : prosper::frontend::kept_result_version(key.gpu_addr, key.guest_bytes);
    }
    // `content` names what the image holds now; its bytes are kept only when it carries them.
    void note_cached_image_content(const ComputeImageCacheKey& key,
                                   prosper::host::GuestResultView content) {
        const auto found = image_cache.find(key);
        if (found == image_cache.end()) return;
        found->second.content_version = content.version;
        found->second.content =
            content.bytes ? std::move(content) : prosper::host::GuestResultView{};
    }

    bool cached_image_exact_guest_mirror_unchanged(
        const ComputeImageCacheKey& key, const CachedComputeImage& cached) const {
#if !defined(_WIN32)
        // Linux has the ordered journal plus page-protection write watch. Falling back to byte
        // equality after either authority becomes unknown would revive a retained image after an
        // explicitly notified architectural writer. The mirror exists solely for Windows without
        // the fault helper, where protecting guest pages would corrupt the SysV red zone under VEH.
        (void)key;
        (void)cached;
        return false;
#else
        return !key.host_data && !prosper::host::guest_write_watch_available() &&
               cached.source_snapshot.size() == key.guest_bytes &&
               prosper::gpu::guest_readable(key.gpu_addr, key.guest_bytes) &&
               std::memcmp(cached.source_snapshot.data(),
                           reinterpret_cast<const void*>(uintptr_t(key.gpu_addr)),
                           key.guest_bytes) == 0;
#endif
    }

    // `observation`, when supplied, records which admission check declined. It never
    // changes what the function decides and never evaluates a predicate the decision did not
    // already evaluate -- in particular `write_watch.query()` stays behind exactly the same
    // short circuit, because a census that pays for a query the borrow skips would be measuring
    // its own cost. #3307.
    bool borrow_cached_image_for_graphics(
        const ComputeImageCacheKey& key, const prosper::gpu::ShaderResource& consumer,
        VkImage& image, uint64_t& producer_command_order,
        prosper::frontend::ComputeImageBorrowObservation* observation = nullptr,
        bool scan_near_miss = false) {
        using Outcome = prosper::frontend::ComputeImageBorrowOutcome;
        const auto set_outcome = [&](Outcome outcome) {
            if (observation) observation->outcome = outcome;
        };
        const auto found = image_cache.find(key);
        if (found == image_cache.end()) {
            set_outcome(Outcome::NoCacheEntry);
            if (scan_near_miss && observation && image_borrow_census_report_enabled())
                scan_image_cache_for_near_miss(key, *observation);
            return false;
        }
        CachedComputeImage& cached = found->second;
        if (!cached.graphics_export_valid || !cached.content_valid || !cached.image) {
            set_outcome(!cached.graphics_export_valid ? Outcome::ExportNotAuthorized
                        : !cached.content_valid      ? Outcome::ContentInvalid
                                                     : Outcome::NoImage);
            return false;
        }
        const prosper::gpu::GuestGpuWriteQuery submit_query =
            prosper::gpu::guest_gpu_writes_since(cached.graphics_export_snapshot,
                                                  key.gpu_addr, key.guest_bytes);
        const uint64_t version = kept_version(key);   // decides alone when there is one
        const bool version_unchanged = version && cached.content_version == version;
        const bool submit_unchanged =
            !version && submit_query == prosper::gpu::GuestGpuWriteQuery::Unchanged;
        const bool watch_consulted =
            !submit_unchanged && !version && static_cast<bool>(cached.write_watch);
        const prosper::host::GuestWriteWatchQuery watch_query = watch_consulted
            ? cached.write_watch.query() : prosper::host::GuestWriteWatchQuery::Unknown;
        const bool watch_unchanged =
            watch_consulted && watch_query == prosper::host::GuestWriteWatchQuery::Unchanged;
        // An exact mirror is the fail-closed fallback only when neither ordered journal nor page
        // watch can decide. It must never launder a KNOWN architectural writer whose bytes happened
        // to compare equal (for example a same-value clear or the explicit GPU-write test hook).
        const bool exact_unchanged = submit_query == prosper::gpu::GuestGpuWriteQuery::Unknown &&
                                     !watch_unchanged && !version &&
                                     cached_image_exact_guest_mirror_unchanged(key, cached);
        if (!submit_unchanged && !version_unchanged && !watch_unchanged && !exact_unchanged) {
            set_outcome(Outcome::AuthorityChanged);
            // From its next result on, this image has a watch.
            if (!version && !cached.write_watch && wanted_by_later_submissions.size() < 1024)
                wanted_by_later_submissions.insert(key.gpu_addr);
            if (observation) {
                observation->journal_armed = prosper::gpu::guest_gpu_write_tracking_active();
                observation->submit_query = static_cast<uint8_t>(submit_query);
                observation->watch_present = watch_consulted;
                observation->watch_query = static_cast<uint8_t>(watch_query);
                observation->export_snapshot_unjournaled =
                    cached.graphics_export_snapshot.submit_serial == 0;
#if defined(_WIN32)
                observation->exact_mirror_supported = true;
#endif
            }
            return false;
        }
        if (!prosper::frontend::compressed_base_proves_plain(consumer)) {
            set_outcome(Outcome::MetadataUnproven);
            return false;
        }
        if (exact_unchanged || watch_unchanged || version_unchanged)
            cached.graphics_export_snapshot = prosper::gpu::guest_gpu_write_snapshot();
        cached.last_use = ++image_cache_clock;
        ++cached.pins;
        image = cached.image;
        producer_command_order = cached.graphics_export_command_order;
        set_outcome(Outcome::Hit);
        return true;
    }

    // Turn "nothing is cached under this key" into "an entry at this address disagrees on
    // `tile_mode`". The importer's key carries twenty-three fields, so a lookup miss on its own
    // cannot distinguish a producer that never ran from a producer whose descriptor differs in one
    // of them -- and those have completely different fixes. O(cache) rather than O(1), so it runs
    // only under PROSPER_COMPUTE_BORROW_CENSUS. The NEAREST entry wins: an address holding several
    // retained descriptors would otherwise report the union of their differences as if one entry
    // disagreed on everything.
    //
    // It takes no lock, and inherits the caller's discipline rather than establishing its own:
    // `borrow_cached_image_for_graphics` already does an unlocked `find` and unlocked writes to the
    // entry it returns. This is the only whole-container traversal on that path, so it is a longer
    // window against a concurrent rehash than anything else there -- which is a second reason, on
    // top of its cost, that it is reached only under PROSPER_COMPUTE_BORROW_CENSUS and never on a
    // default launch.
    void scan_image_cache_for_near_miss(
        const ComputeImageCacheKey& key,
        prosper::frontend::ComputeImageBorrowObservation& observation) const {
        observation.no_entry_scanned = true;
        uint32_t best_mask = 0;
        int best_bits = -1;
        for (const auto& [candidate, cached] : image_cache) {
            (void)cached;
            if (candidate.gpu_addr != key.gpu_addr) continue;
            const uint32_t mask = compute_image_key_field_diff_mask(key, candidate);
            const int bits = __builtin_popcount(mask);
            if (best_bits < 0 || bits < best_bits) { best_bits = bits; best_mask = mask; }
        }
        if (best_bits < 0) return;
        observation.no_entry_same_addr = true;
        observation.no_entry_field_diff_mask = best_mask;
    }

    bool borrow_cached_image_for_compute_transfer(const ComputeImageCacheKey& key,
                                                  const prosper::gpu::ShaderResource& consumer,
                                                  VkImage& image, bool trace = false,
                                                  ComputeTransferBorrowResult* result = nullptr) {
        if (result) *result = ComputeTransferBorrowResult::NotAttempted;
        const auto found = image_cache.find(key);
        if (found == image_cache.end()) {
            if (result) *result = ComputeTransferBorrowResult::NoCache;
            if (trace)
                std::fprintf(stderr,
                             "[compute]   native storage transfer miss: no storage cache\n");
            return false;
        }
        CachedComputeImage& cached = found->second;
        if (!cached.compute_transfer_valid || !cached.content_valid || !cached.image) {
            if (result) *result = ComputeTransferBorrowResult::InvalidCache;
            if (trace)
                std::fprintf(stderr,
                             "[compute]   native storage transfer miss: "
                             "export=%u content=%u image=%u\n",
                             cached.compute_transfer_valid ? 1u : 0u,
                             cached.content_valid ? 1u : 0u, cached.image ? 1u : 0u);
            return false;
        }
        const prosper::gpu::GuestGpuWriteQuery submit_query =
            prosper::gpu::guest_gpu_writes_since(cached.compute_transfer_snapshot,
                                                  key.gpu_addr, key.guest_bytes);
        const uint64_t version = kept_version(key);   // decides alone when there is one
        const bool version_unchanged = version && cached.content_version == version;
        const bool submit_unchanged =
            !version && submit_query == prosper::gpu::GuestGpuWriteQuery::Unchanged;
        const bool watch_unchanged =
            !submit_unchanged && !version && cached.write_watch &&
            cached.write_watch.query() == prosper::host::GuestWriteWatchQuery::Unchanged;
        const bool exact_unchanged = submit_query == prosper::gpu::GuestGpuWriteQuery::Unknown &&
                                     !watch_unchanged && !version &&
                                     cached_image_exact_guest_mirror_unchanged(key, cached);
        if (!submit_unchanged && !version_unchanged && !watch_unchanged && !exact_unchanged) {
            if (result) *result = ComputeTransferBorrowResult::AuthorityChanged;
            if (trace)
                std::fprintf(stderr,
                             "[compute]   native storage transfer miss: "
                             "submit-query=%u watch=%u\n",
                             static_cast<unsigned>(submit_query),
                             cached.write_watch ? 1u : 0u);
            return false;
        }
        if (!prosper::frontend::compressed_base_proves_plain(consumer)) {
            if (result) *result = ComputeTransferBorrowResult::MetadataUnproven;
            if (trace)
                std::fprintf(stderr,
                             "[compute]   native storage transfer miss: metadata authority\n");
            return false;
        }
        if (exact_unchanged)
            cached.compute_transfer_snapshot = prosper::gpu::guest_gpu_write_snapshot();
        cached.last_use = ++image_cache_clock;
        ++cached.pins;
        image = cached.image;
        if (result) *result = ComputeTransferBorrowResult::Hit;
        return true;
    }

    bool retain_image(const ComputeImageCacheKey& key, VkImage image, VkDeviceMemory memory,
                      VkDeviceSize allocation_bytes,
                      std::vector<uint8_t>&& prepared_source_snapshot) {
        if (!prepared_source_snapshot.empty() &&
            prepared_source_snapshot.size() != key.guest_bytes)
            return false;
        if (!make_image_cache_room(allocation_bytes)) return false;
        CachedComputeImage cached;
        cached.image = image;
        cached.memory = memory;
        cached.allocation_bytes = allocation_bytes;
        cached.last_use = ++image_cache_clock;
        cached.pins = 1;
        if (!key.host_data)
            cached.validation_snapshot = prosper::gpu::guest_gpu_write_snapshot();
        if (!prepared_source_snapshot.empty()) {
            cached.source_snapshot = std::move(prepared_source_snapshot);
            ++image_source_snapshot_copies;
            image_source_snapshot_bytes += key.guest_bytes;
            if (key.storage) {
                ++storage_result_snapshot_copies;
                storage_result_snapshot_bytes += key.guest_bytes;
            }
        }
        auto [it, inserted] = image_cache.emplace(key, std::move(cached));
        if (!inserted) return false;
        image_cache_bytes += allocation_bytes;
        return true;
    }

    bool retain_image(const ComputeImageCacheKey& key, VkImage image, VkDeviceMemory memory,
                      VkDeviceSize allocation_bytes, const uint8_t* source) {
        if (!make_image_cache_room(allocation_bytes)) return false;
        CachedComputeImage cached;
        cached.image = image;
        cached.memory = memory;
        cached.allocation_bytes = allocation_bytes;
        cached.last_use = ++image_cache_clock;
        cached.pins = 1;
        if (!key.host_data)
            cached.validation_snapshot = prosper::gpu::guest_gpu_write_snapshot();
        if (source)
            remember_image_source_snapshot(
                cached, source, key.guest_bytes, key.storage);
        auto [it, inserted] = image_cache.emplace(key, std::move(cached));
        if (!inserted) return false;
        image_cache_bytes += allocation_bytes;
        return true;
    }

    // A compressed producer can follow a consumer that already retained the same exact storage
    // identity.  The producer's transient image must replace that stale entry after successful DCC
    // writeback; plain emplace would decline on the collision and forfeit the producer-to-consumer
    // device-local handoff.  Never disturb a pinned entry.  Preflight all required eviction before
    // mutating the cache so capacity failure preserves both the old cache authority and the caller's
    // transient fallback.
    bool replace_or_retain_image(const ComputeImageCacheKey& key,
                                 VkImage image, VkDeviceMemory memory,
                                 VkDeviceSize allocation_bytes, const uint8_t* source) {
        auto exact = image_cache.find(key);
        if (exact == image_cache.end())
            return retain_image(key, image, memory, allocation_bytes, source);
        if (exact->second.pins) retire_chained(true);
        if (exact->second.pins) return false;

        VkDeviceSize limit = persistent_compute_image_limit(this->memory);
        // Exercise the real capacity preflight, rather than bypassing this function at its caller.
        // The exact entry must remain untouched when the incoming allocation cannot fit.
        if (g_limit_next_image_replacement_for_test.exchange(
                false, std::memory_order_acq_rel))
            limit = allocation_bytes ? allocation_bytes - 1u : 0u;
        if (allocation_bytes > limit || exact->second.allocation_bytes > image_cache_bytes)
            return false;
        const VkDeviceSize retained_without_exact =
            image_cache_bytes - exact->second.allocation_bytes;
        const VkDeviceSize allowed_without_exact = limit - allocation_bytes;
        if (retained_without_exact > allowed_without_exact) {
            VkDeviceSize reclaimable = 0;
            for (const auto& [candidate_key, cached] : image_cache) {
                if (candidate_key == key || cached.pins) continue;
                if (cached.allocation_bytes >=
                    retained_without_exact - allowed_without_exact - reclaimable) {
                    reclaimable = retained_without_exact - allowed_without_exact;
                    break;
                }
                reclaimable += cached.allocation_bytes;
            }
            if (reclaimable < retained_without_exact - allowed_without_exact)
                return false;
        }

        CachedComputeImage replacement;
        replacement.image = image;
        replacement.memory = memory;
        replacement.allocation_bytes = allocation_bytes;
        replacement.last_use = ++image_cache_clock;
        replacement.pins = 1;
        if (!key.host_data)
            replacement.validation_snapshot = prosper::gpu::guest_gpu_write_snapshot();
        if (source)
            remember_image_source_snapshot(
                replacement, source, key.guest_bytes, key.storage);

        // Capacity was preflighted while the exact entry remained protected.  Evict only the
        // required other entries; the exact entry's bytes are replaced, not added a second time.
        while (image_cache_bytes - exact->second.allocation_bytes > allowed_without_exact) {
            auto victim = image_cache.end();
            for (auto it = image_cache.begin(); it != image_cache.end(); ++it) {
                if (it->first == key || it->second.pins) continue;
                if (victim == image_cache.end() ||
                    it->second.last_use < victim->second.last_use)
                    victim = it;
            }
            if (victim == image_cache.end()) return false;
            destroy_cached_image_resources(victim->second);
            image_cache_bytes -= victim->second.allocation_bytes;
            image_cache.erase(victim);
        }
        exact = image_cache.find(key);
        if (exact == image_cache.end() || exact->second.pins) return false;
        image_cache_bytes -= exact->second.allocation_bytes;
        destroy_cached_image_resources(exact->second);
        exact->second = std::move(replacement);
        image_cache_bytes += allocation_bytes;
        g_dcc_post_writeback_replacements.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // Images that wait for the dispatch that takes them over. Each has a pin of its own.
    std::vector<ComputeImageCacheKey> left_images;
    void leave_image(const ComputeImageCacheKey& key) {
        CachedComputeImage& cached = image_cache.at(key);
        cached.newer_than_guest_memory = true;
        cached.graphics_export_valid = false;
        cached.compute_transfer_valid = false;
        cached.validation_epoch = 0;
        ++cached.pins;
        left_images.push_back(key);
    }
    void left_images_taken() {
        for (const ComputeImageCacheKey& key : left_images) {
            CachedComputeImage& cached = image_cache.at(key);
            cached.newer_than_guest_memory = false;
            --cached.pins;
        }
        left_images.clear();
    }
    // The write to guest memory failed as well, and the executor has said which result is lost.
    void forget_left_images() {
        const auto lost = left_images;
        left_images_taken();
        for (const ComputeImageCacheKey& key : lost) invalidate_cached_image_source(key);
    }

    void release_cached_image(const ComputeImageCacheKey& key) {
        auto found = image_cache.find(key);
        if (found != image_cache.end() && found->second.pins) --found->second.pins;
    }

    void invalidate_cached_image_source(const ComputeImageCacheKey& key,
                                        bool preserve_snapshot_capacity = false,
                                        bool preserve_export_watch_registration = false) {
        const auto found = image_cache.find(key);
        if (found == image_cache.end()) return;
        CachedComputeImage& cached = found->second;
        // The dispatch that was to take it failed before the GPU saw it. The image is still right.
        if (cached.newer_than_guest_memory) return;
        const bool retain_watch = preserve_export_watch_registration &&
            cached.content_valid && cached.graphics_export_valid && !key.host_data;
        cached.content_valid = false;
        cached.graphics_export_valid = false;
        cached.compute_transfer_valid = false;
        if (!retain_watch) cached.write_watch.reset();
        if (preserve_snapshot_capacity)
            cached.source_snapshot.clear();
        else if (!cached.source_snapshot.empty())
            std::vector<uint8_t>().swap(cached.source_snapshot);
        // acquire_cached_image may otherwise reuse a same-submit validation result before checking
        // content_valid. A failed post-submit readback can leave the retained image/result buffer
        // newer than guest memory, so every source/export authority must be rebuilt by the retry.
        cached.validation_epoch = 0;
        cached.validation_result = false;
    }

    void validate_cached_image_source_from_compute_transfer(
        const ComputeImageCacheKey& key) {
        const auto found = image_cache.find(key);
        if (found == image_cache.end()) return;
        CachedComputeImage& cached = found->second;
        cached.content_valid = true;
        cached.validation_snapshot = prosper::gpu::guest_gpu_write_snapshot();
        cached.write_watch_stable_validations = 0;
        cached.write_watch.reset();
        if (!cached.source_snapshot.empty())
            std::vector<uint8_t>().swap(cached.source_snapshot);
    }

    // The GPU stores this result in guest memory itself, perhaps later, so there is no copy of its bytes
    // to compare with. A watch on the pages, if the image has one, tells what the guest writes; without
    // it the next use fills the image again, which the GPU does too.
    void note_result_stored_in_place(const ComputeImageCacheKey& key) {
        const auto found = image_cache.find(key);
        if (found == image_cache.end()) return;
        CachedComputeImage& cached = found->second;
        cached.content_valid = true;
        cached.content = {};
        cached.content_version = 0;
        cached.validation_snapshot = prosper::gpu::guest_gpu_write_snapshot();
        cached.write_watch_stable_validations = 0;
        std::vector<uint8_t>().swap(cached.source_snapshot);
        if (cached.write_watch && !cached.write_watch.rearm()) cached.write_watch.reset();
    }

    void validate_cached_image_source(
        const ComputeImageCacheKey& key, const uint8_t* current_source = nullptr,
        bool result_unchanged = false, bool source_snapshot_required = true,
        bool compute_transfer_watch = false, bool retain_export_watch = false,
        uint32_t array_depth = 1, uint64_t written_layers_mask = ~0ULL, size_t layer_stride = 0,
        size_t slice_bytes = 0, bool* watch_backed_forced_repair = nullptr,
        uint64_t kept_version = 0) {
        auto found = image_cache.find(key);
        const bool forced_repair_requested = watch_backed_forced_repair &&
            *watch_backed_forced_repair;
        if (watch_backed_forced_repair) *watch_backed_forced_repair = false;
        if (found == image_cache.end()) return;
        CachedComputeImage& cached = found->second;
        const bool source_was_valid = cached.content_valid;
        // A storage dispatch replaces both the image and its guest-memory mirror. Retain those
        // result bytes as the exact comparison baseline; keeping the pre-dispatch input here could
        // misclassify a later guest write that restores that old input as "unchanged".
        cached.content_valid = true;
        if (!key.host_data)
            cached.validation_snapshot = prosper::gpu::guest_gpu_write_snapshot();
        cached.write_watch_stable_validations = 0;
        if (kept_version) {
            // Guest memory is this named result until somebody opens its pages, so neither a copy
            // nor a watch is needed to recognize it. Afterwards the next use fills the image anew.
            cached.content_version = kept_version;
            cached.write_watch.reset();
            std::vector<uint8_t>().swap(cached.source_snapshot);
            return;
        }
        if (key.host_data) {
            if (current_source)
                remember_image_source_snapshot(
                    cached, current_source, key.guest_bytes, true,
                    SnapshotReason::HostData);
            cached.write_watch.reset();
            return;
        }
        if (!adaptive_storage_result_validation_enabled()) {
            // Diagnostic/control path matching the pre-optimization policy: every successful
            // storage writeback retains exact guest bytes, and only an already-existing generic
            // source watch may be rearmed.
            if (current_source)
                remember_image_source_snapshot(
                    cached, current_source, key.guest_bytes, true);
            if (cached.write_watch && cached.write_watch.rearm()) return;
            cached.write_watch.reset();
            return;
        }
        if (source_snapshot_required) {
            // Read/modify/write and partial storage targets still need the ordinary exact source
            // contract because their prior guest bytes are observable by the next dispatch.
            if (current_source) {
                if (array_depth > 1 && written_layers_mask != ~0ULL) {
                    // Match array writeback's selected subresource. Packed tails are addressed
                    // within the slice base by mip_tail_x/y; ordinary mips add their byte offset.
                    update_image_source_snapshot_layers(
                        cached, current_source, key.guest_bytes, array_depth,
                        written_layers_mask, layer_stride, slice_bytes,
                        key.tile_mode && key.in_mip_tail ? 0 : key.layer_mip_offset);
                } else {
                    remember_image_source_snapshot(
                        cached, current_source, key.guest_bytes, true,
                        SnapshotReason::ReadModifyWrite);
                }
            }
            if (cached.write_watch && cached.write_watch.rearm()) return;
            cached.write_watch.reset();
            return;
        }
        // Storage-result adaptation deliberately uses exact bytes, not a page watch. Page-watch
        // queries walk one record per host page and were slower than memcmp for Plucky's stable
        // post-process targets. A repeated result keeps one collision-free baseline; an identical
        // GPU skip never reaches this function, so that baseline is not recopied.
        if (compute_transfer_watch || cached.graphics_export_valid) {
            if (cached.write_watch && !cached.write_watch.rearm())
                cached.write_watch.reset();
            if (!cached.write_watch)
                cached.write_watch = prosper::host::GuestWriteWatch::create(
                    key.gpu_addr, key.guest_bytes);
        } else if (!retain_export_watch) {
            cached.write_watch.reset();
        }
        // Export authority is revoked before dispatch, independently of the watch's lifetime.
        // A successful exportable full writer can retain its registration through the dispatch.
        // Ordinary results rearm at publication; a forced DCC repair rearms immediately after its
        // own writeback and checks again at publication. Failure cleanup discards the watch.
        if (!source_was_valid) {
            // A failed dispatch/readback may have advanced the retained GPU result while leaving
            // guest memory at the old baseline. The successful repair must replace that invalidated
            // authority even when the GPU comparator calls the retried result "unchanged". A
            // retained registration may replace the large exact snapshot only when it rearms
            // immediately after this image's completed guest writeback. Publication later queries
            // it without rearming, so intervening writes revoke this image's cache authority.
            const bool watch_rearmed = forced_repair_requested && cached.write_watch &&
                cached.write_watch.rearm();
            if (watch_backed_forced_repair) *watch_backed_forced_repair = watch_rearmed;
            if (forced_repair_requested && !watch_rearmed) cached.write_watch.reset();
            if (current_source && !watch_rearmed)
                remember_image_source_snapshot(
                    cached, current_source, key.guest_bytes, true);
        } else if (result_unchanged) {
            if (current_source && cached.source_snapshot.empty())
                remember_image_source_snapshot(
                    cached, current_source, key.guest_bytes, true);
        } else if (!cached.source_snapshot.empty()) {
            std::vector<uint8_t>().swap(cached.source_snapshot);
        }
    }

    // Called only after completion. A refreshed read-only input changes the image/guest mirror
    // without producing a result baseline. The previous writer's baseline must not suppress a
    // later writer that happens to reproduce that old result against the now-different guest input.
    void discard_cached_image_result(const ComputeImageCacheKey& key) {
        const auto found = image_cache.find(key);
        if (found == image_cache.end()) return;
        auto& cached = found->second;
        cached.result_snapshot.clear();
        // An earlier dispatch that nobody waited for may still copy its result into the baseline.
        if (cached.result_buffer) retire_chained(true);
        if (!completion_unproven) {   // else the GPU may use it for ever: it stays
            if (cached.result_buffer) vkDestroyBuffer(device, cached.result_buffer, nullptr);
            if (cached.result_memory) release_memory(cached.result_memory);
        }
        cached.allocation_bytes -= cached.result_allocation_bytes;
        image_cache_bytes -= cached.result_allocation_bytes;
        cached.result_buffer = VK_NULL_HANDLE;
        cached.result_memory = VK_NULL_HANDLE;
        cached.result_allocation_bytes = 0;
        cached.result_bytes = 0;
    }

    // For a result nobody has looked at. A baseline on the GPU has followed it already, and may be
    // in use there; the copy on the CPU still shows the result before it.
    void drop_cached_image_snapshot(const ComputeImageCacheKey& key) {
        const auto found = image_cache.find(key);
        if (found != image_cache.end()) found->second.result_snapshot.clear();
    }

    bool cached_image_result_matches(const ComputeImageCacheKey& key,
                                     const uint8_t* result, size_t bytes) const {
        if (!result) return false;
        const auto found = image_cache.find(key);
        return found != image_cache.end() && found->second.content_valid &&
               found->second.result_snapshot.size() == bytes &&
               std::memcmp(found->second.result_snapshot.data(), result, bytes) == 0;
    }

    bool cached_image_result_buffer(const ComputeImageCacheKey& key, VkDeviceSize bytes,
                                    VkBuffer& result) const {
        const auto found = image_cache.find(key);
        if (found == image_cache.end() || found->second.result_bytes != bytes ||
            !found->second.result_buffer)
            return false;
        result = found->second.result_buffer;
        return true;
    }

    // Whether completing this retiled result reads its row-major bytes on the CPU. `watched`: a test
    // or trace looks at them.
    bool host_reads_row_major_result(const BoundImage& bi, bool watched) {
        const auto found = image_cache.find(bi.cache_key);
        prosper::gpu::LiveTargetPixelFormat format{};
        return watched || bi.storage_write_mask || !bi.exact_storage_bytes() ||
               prosper::frontend::renderer_takes_cpu_snapshot(bi, *bi.resource, format) ||
               (found != image_cache.end() && !found->second.result_snapshot.empty()) ||
               (bi.persistent && bi.exact_result_bytes <= max_gpu_compare_image_bytes() &&
                (!result_compare_group_count(bi.exact_result_bytes) ||
                 !prepare_compare_pipeline()));
    }

    bool retain_cached_image_result_buffer(const ComputeImageCacheKey& key,
                                           VkBuffer& buffer, VkDeviceMemory& memory,
                                           VkDeviceSize allocation_bytes,
                                           VkDeviceSize result_bytes) {
        if (!buffer || !memory || !result_bytes || (result_bytes & 3u)) return false;
        const auto found = image_cache.find(key);
        if (found == image_cache.end()) return false;
        CachedComputeImage& cached = found->second;
        if (cached.result_buffer) return false;
        // This staging buffer contains the current dispatch result. Once the caller chooses it as
        // the replacement baseline, an older host fallback is no longer authoritative even when
        // ownership fails (for example because every cache entry is pinned). Leaving that fallback
        // behind could let a later A result match stale A after failed result B remained in guest
        // memory, incorrectly suppressing the required A writeback.
        std::vector<uint8_t>().swap(cached.result_snapshot);
        if (g_fail_next_image_result_buffer_retain_for_test.exchange(
                false, std::memory_order_acq_rel))
            return false;
        if (!make_image_cache_room(allocation_bytes)) return false;
        cached.result_buffer = buffer;
        cached.result_memory = memory;
        cached.result_allocation_bytes = allocation_bytes;
        cached.result_bytes = result_bytes;
        cached.allocation_bytes += allocation_bytes;
        image_cache_bytes += allocation_bytes;
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        return true;
    }

    void remember_cached_image_result(const ComputeImageCacheKey& key,
                                      const uint8_t* result, size_t bytes) {
        if (!result) return;
        const auto found = image_cache.find(key);
        if (found == image_cache.end()) return;
        // A retained GPU baseline is updated in the dispatch command buffer. Keep the old host
        // snapshot only as the exact fallback for small/unaligned results that cannot use it.
        if (!found->second.result_buffer) {
            found->second.result_snapshot.assign(result, result + bytes);
            ++image_result_snapshot_copies;
            image_result_snapshot_bytes += bytes;
        }
    }

    bool prepare_compare_pipeline() {
        if (compare_pipeline) return true;
        VkDescriptorSetLayoutBinding bindings[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dlci.bindingCount = 4;
        dlci.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(device, &dlci, nullptr,
                                        &compare_descriptor_layout) != VK_SUCCESS)
            return false;
        const std::vector<uint32_t> spirv = prosper::gpu::build_compute_compare_uvec4();
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spirv.size() * sizeof(uint32_t);
        smci.pCode = spirv.data();
        if (vkCreateShaderModule(device, &smci, nullptr, &compare_shader) != VK_SUCCESS)
            return false;
        // #3578: prosper's OWN helper kernels get names too. In a capture these sit among the guest's
        // dispatches and are the ones most easily mistaken for game work.
        prosper::gpu::vk_name_object(device, VK_OBJECT_TYPE_SHADER_MODULE, (uint64_t)compare_shader,
                                     "prosper compare_uvec4");
        VkPushConstantRange push{};
        push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push.size = sizeof(uint32_t);
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &compare_descriptor_layout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &push;
        if (vkCreatePipelineLayout(device, &plci, nullptr,
                                   &compare_pipeline_layout) != VK_SUCCESS)
            return false;
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = compare_shader;
        cpci.stage.pName = "main";
        cpci.layout = compare_pipeline_layout;
        std::lock_guard<std::timed_mutex> cache_lock(pipeline_cache_mutex);
        return vkCreateComputePipelines(device, pipeline_cache, 1, &cpci, nullptr,
                                        &compare_pipeline) == VK_SUCCESS;
    }

    // A GRAPHICS queue family is not required by spec to also advertise COMPUTE, and the renderer
    // selects its family on GRAPHICS alone. Dispatching on a family without COMPUTE is invalid usage,
    // so verify before adopting rather than assuming the common family-0 layout.
    static bool queue_family_supports_compute(VkPhysicalDevice phys, uint32_t family) {
        if (!phys || family == UINT32_MAX) return false;
        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, nullptr);
        if (family >= count) return false;
        std::vector<VkQueueFamilyProperties> props(count);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, props.data());
        return (props[family].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
    }

    void query_subgroup_support() {
        VkPhysicalDeviceSubgroupProperties subgroup{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        properties.pNext = &subgroup;
        vkGetPhysicalDeviceProperties2(physical, &properties);
        subgroup_size = subgroup.subgroupSize;
        subgroup_stages = subgroup.supportedStages;
        subgroup_operations = subgroup.supportedOperations;
        std::copy_n(properties.properties.limits.maxComputeWorkGroupCount, 3,
                    max_compute_workgroup_count.begin());
        max_storage_buffer_range = properties.properties.limits.maxStorageBufferRange;
        max_sampler_lod_bias = properties.properties.limits.maxSamplerLodBias;
        storage_buffer_offset_alignment = std::max<VkDeviceSize>(
            1, properties.properties.limits.minStorageBufferOffsetAlignment);
    }

    uint32_t result_compare_group_count(VkDeviceSize bytes) const {
        return prosper::frontend::compute_result_compare_group_count(
            bytes, max_storage_buffer_range, max_compute_workgroup_count[0]);
    }

    // Byte distance between consecutive per-target compare flags. Each flag is one uint32_t, but it
    // is addressed through its OWN storage-buffer descriptor at `index * stride`, so the stride is
    // governed by the descriptor-offset limit rather than by the datum's size. Both terms are powers
    // of two, so the max is a multiple of the alignment for every value the limit can take.
    VkDeviceSize compare_flag_stride() const {
        return std::max<VkDeviceSize>(sizeof(uint32_t), storage_buffer_offset_alignment);
    }

    bool init() {
        // Adopt the live renderer's device when it published one (#1091). Sharing a device is what
        // makes it possible for a dispatch to bind a renderer-owned image at all; without it every
        // such binding must round-trip through host memory. Declined when the renderer's device
        // lacks the storage-image features this backend needs, and absent entirely in headless
        // compute-only use (tests/gpu/recompiler/test_game_compute.cpp), where the private device below is created
        // exactly as before.
        const prosper::gpu::SharedVulkanContext shared = prosper::gpu::shared_vulkan_context();
        if (shared.valid() && shared.storage_image_read_without_format &&
            shared.storage_image_write_without_format &&
            queue_family_supports_compute(static_cast<VkPhysicalDevice>(shared.physical),
                                          shared.queue_family)) {
            instance = static_cast<VkInstance>(shared.instance);
            physical = static_cast<VkPhysicalDevice>(shared.physical);
            device = static_cast<VkDevice>(shared.device);
            float_transport = shared.float_transport;
            std::fprintf(stderr, "[compute] float transport profile=%s ENABLED witness "
                                 "inherited from the adopted device\n",
                         float_transport.explicit_nonfinite32() ? "explicit-nonfinite32" :
                             (float_transport.available() ? "implicit" : "unknown"));
            queue = static_cast<VkQueue>(shared.queue);
            queue_family = shared.queue_family;
            borrowed = true;
            // Storage-image capability is INHERITED, never assumed (#3531). The adopt condition above
            // already required the two format-free features; image robustness is the third term of the
            // same contract, and the renderer publishes whether it enabled it. Adoption itself still
            // proceeds — a second private device would be no more robust than the first, and sharing
            // is what lets a dispatch bind a renderer-owned image at all — but the storage-image path
            // is declined loudly instead of executing the recompiler's deliberate out-of-range reads
            // against a device where they are undefined.
            storage_image_features = prosper::frontend::storage_image_device_features(
                shared.image_robustness, shared.storage_image_read_without_format,
                shared.storage_image_write_without_format);
            storage_image_device_adopted = true;
            bc_formats.probe(physical, shared.texture_compression_bc);
            guest_memory.init(
                physical, device, shared.guest_memory_import || shared.guest_memory_copies,
                prosper::gpu::GuestMemoryUse::Copies, shared.guest_memory_mirror_family);
            image_support = storage_image_features.storage_image_capable();
            mutable_storage_image_device() = {storage_image_features, true, true};
            record_compare_memory_topology(physical);
            // Inherit the descriptor-indexing capability from the device being adopted. Its absence was
            // the blocking review finding on #2458: the flag stayed false on the shared path -- which is
            // the normal path whenever a renderer exists -- even though the adopted device had the
            // extension enabled and the features on. That direction fails safe on its own (a false
            // reading skips the indexed path rather than executing an undeclared one), but the member
            // comment asserted the inheritance, so a later stage would have gated on the flag, read the
            // comment, and searched for "indexed arrays never engage in the live renderer" anywhere
            // except in a struct field that did not exist.
            descriptor_indexing_support = shared.descriptor_indexing;
            native_subgroup_contract = shared.compute_subgroup_size_control &&
                shared.compute_full_subgroups && shared.compute_subgroup_vote &&
                shared.compute_subgroup_arithmetic;
            min_native_subgroup_size = shared.min_compute_subgroup_size;
            max_native_subgroup_size = shared.max_compute_subgroup_size;
            if (create_pipeline_cache()) {
                vkGetPhysicalDeviceMemoryProperties(physical, &memory);
                prosper::gpu::set_device_heaps(memory);
                prosper::gpu::report_device_memory("adopted device");
                query_subgroup_support();
                std::fprintf(stderr, "[compute] Vulkan device: adopted the renderer's device "
                                     "(shared, queue family %u)\n", queue_family);
                // Report the inherited capability in BOTH directions. A log that fires only when the
                // feature is present makes its absence silent, which is how #2458 shipped a comment
                // claiming an inheritance that no code performed: there was nothing a run could print
                // that would have contradicted it. Printing "unavailable" is what makes the adopt path
                // falsifiable from a log rather than from reading the source.
                std::fprintf(stderr, "[compute] descriptor indexing %s (inherited from the adopted "
                                     "device)\n",
                             descriptor_indexing_support ? "ENABLED" : "unavailable");
                std::fprintf(stderr, "[compute] storage-buffer int64 atomics %s "
                                     "(inherited from the adopted device)\n",
                             shared.storage_buffer_int64_atomics ? "ENABLED" : "unavailable");
                // Read, never re-measured: the renderer that owns this device already published
                // its float contract to the recompiler, and a second publisher of the same device
                // could only repeat it. Printed anyway, because this backend's own log is where a
                // reader looks to find out whether a black graded frame is the device's doing
                // (#3479), and a capability visible only in another component's log is the shape
                // #2458 shipped.
                std::fprintf(stderr, "[compute] SignedZeroInfNanPreserve %s "
                                     "(inherited from the adopted device)\n",
                             prosper::gpu::signed_zero_inf_nan_preserve_declared()
                                 ? "ENABLED" : "unavailable");
                // Same both-directions rule for the OOB image contract (#3531). "unavailable" here
                // means every storage-image dispatch will be declined, which is a large behavioural
                // difference that must be readable from the log rather than inferred from a black
                // frame.
                std::fprintf(stderr, "[compute] image robustness %s -> recompiled storage-image "
                                     "dispatches %s (inherited from the adopted device)\n",
                             storage_image_features.robust_image_access ? "ENABLED" : "unavailable",
                             image_support ? "enabled" : "DECLINED");
                // Same both-directions rule, one field over -- and this one decides whether a whole
                // class of kernel can compile at all. A shader that reads VCC or EXEC as scalar DATA
                // is materialised from subgroupBallot, and only when the native subgroup IS the guest
                // wave; without the contract that operand is unresolvable and the kernel is rejected
                // outright. Which of the four features is missing is the actionable half, so name
                // them individually rather than printing the conjunction.
                std::fprintf(stderr,
                             "[compute] native subgroup contract %s (size_control=%d "
                             "full_subgroups=%d vote=%d arithmetic=%d, sizes %u..%u) "
                             "(inherited from the adopted device)\n",
                             native_subgroup_contract ? "ENABLED" : "unavailable",
                             (int)shared.compute_subgroup_size_control,
                             (int)shared.compute_full_subgroups,
                             (int)shared.compute_subgroup_vote,
                             (int)shared.compute_subgroup_arithmetic,
                             min_native_subgroup_size, max_native_subgroup_size);
                return true;
            }
            // Anything failing here must fall through to a private device rather than killing the
            // whole compute backend for the run: adoption is an optimization, never a requirement.
            // Release only what we created (nothing yet: the pipeline cache is what failed) and drop
            // the borrowed handles so the private path below starts from a clean context.
            instance = VK_NULL_HANDLE; physical = VK_NULL_HANDLE;
            device = VK_NULL_HANDLE; queue = VK_NULL_HANDLE;
            queue_family = UINT32_MAX; borrowed = false; image_support = false;
            storage_image_features = {}; storage_image_device_adopted = false;
            float_transport = {};
            native_subgroup_contract = false;
            min_native_subgroup_size = max_native_subgroup_size = 0;
            pipeline_cache = VK_NULL_HANDLE;
        }
        if (!require_vulkan_runtime_loader("compute")) return false;
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = kVulkanRuntimeVersion;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        // VK_EXT_debug_utils, add-if-available (#3597). Guest compute shader modules are named through
        // `vk_object_name_fn`, which resolves per DEVICE -- but the entry point only exists when the
        // INSTANCE enabled the extension. The renderer arms it; this private instance did not, so
        // `guest cs 0x...` naming was silently inert whenever compute did not adopt the renderer's
        // device, which is exactly the configuration a compute-only capture runs in.
        //
        // Probed rather than pushed blind: an unadvertised extension fails the whole vkCreateInstance,
        // and losing the compute backend to a debug convenience would be a far worse trade than
        // unnamed modules.
        std::vector<const char*> compute_inst_exts;
        {
            uint32_t count = 0;
            vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
            std::vector<VkExtensionProperties> avail(count);
            if (count) vkEnumerateInstanceExtensionProperties(nullptr, &count, avail.data());
            for (const auto& e : avail)
                if (!strcmp(e.extensionName, "VK_EXT_debug_utils"))
                    compute_inst_exts.push_back("VK_EXT_debug_utils");
        }
        if (!compute_inst_exts.empty()) {
            ici.enabledExtensionCount = (uint32_t)compute_inst_exts.size();
            ici.ppEnabledExtensionNames = compute_inst_exts.data();
        }
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) return false;

        uint32_t device_count = 0;
        vkEnumeratePhysicalDevices(instance, &device_count, nullptr);
        if (!device_count) return false;
        std::vector<VkPhysicalDevice> devices(device_count);
        vkEnumeratePhysicalDevices(instance, &device_count, devices.data());
        const auto selection = select_vulkan_device(devices, VK_QUEUE_COMPUTE_BIT);
        physical = selection.device;
        queue_family = selection.queue_family;
        if (!physical || queue_family == UINT32_MAX) {
            std::fprintf(stderr, "[compute] no Vulkan 1.4 device with a compute queue and robustBufferAccess\n");
            return false;
        }
        std::fprintf(stderr, "[compute] Vulkan device: %s (%s)\n",
                     selection.properties.deviceName,
                     vulkan_device_type_name(selection.properties.deviceType));
        log_vulkan_runtime_device("compute", physical, selection.properties);

        float priority = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &priority;
        VkPhysicalDeviceFeatures supported{};
        vkGetPhysicalDeviceFeatures(physical, &supported);
        if (!supported.robustBufferAccess) {
            std::fprintf(stderr, "[compute] device lacks robustBufferAccess\n");
            return false;
        }
        VkPhysicalDeviceFeatures enabled{};
        enabled.robustBufferAccess = VK_TRUE;
        enabled.shaderInt64 = supported.shaderInt64;
        enabled.shaderFloat64 = supported.shaderFloat64;   // binary64 guest ops (#5325)
        // The standalone device must enable the same gather capability as the shared renderer.
        enabled.shaderImageGatherExtended = supported.shaderImageGatherExtended;
        enabled.textureCompressionBC = supported.textureCompressionBC;
        enabled.imageCubeArray = supported.imageCubeArray;
        bc_formats.probe(physical, supported.textureCompressionBC == VK_TRUE);
        // Image bindings (#590): enable the format-free storage-image features when available. The
        // third term of the contract -- image robustness -- is acquired below, once the
        // VkDeviceCreateInfo exists to chain it into.
        const bool format_free_storage_images = supported.shaderStorageImageReadWithoutFormat &&
                                                supported.shaderStorageImageWriteWithoutFormat;
        if (format_free_storage_images) {
            enabled.shaderStorageImageReadWithoutFormat = VK_TRUE;
            enabled.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        }
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &enabled;
        std::vector<const char*> dev_exts;
        // Runtime-selected descriptors (#2412, stage 1). This path only runs when there is NO renderer
        // to adopt a device from (the shared case logs "adopted the renderer's device"), but it must
        // acquire the same capability: otherwise a compute-only run would gate on a flag the graphics
        // device set and emit indexed-array SPIR-V against a device that cannot execute it — silent
        // undefined behaviour rather than a clean failure. Successful contracts are fixed storage-
        // buffer arrays, so only their non-uniform indexing feature is requested.
        // Descriptor indexing and shader-buffer int64 atomics are core in 1.2. The runtime
        // requires 1.4, so an absent promoted extension name must not disable either feature.
        VkPhysicalDeviceDescriptorIndexingFeatures di_features{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
        VkPhysicalDeviceShaderAtomicInt64Features atomic_int64_features{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES};
        VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features2.pNext = &di_features;
        di_features.pNext = &atomic_int64_features;
        vkGetPhysicalDeviceFeatures2(physical, &features2);
        descriptor_indexing_support = di_features.shaderStorageBufferArrayNonUniformIndexing;
        const bool private_storage_buffer_int64_atomics =
            supported.shaderInt64 && atomic_int64_features.shaderBufferInt64Atomics;
        // Only request the bits used by this backend, not every bit returned by the query.
        di_features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
        di_features.shaderStorageBufferArrayNonUniformIndexing = descriptor_indexing_support;
        atomic_int64_features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES};
        atomic_int64_features.shaderBufferInt64Atomics = private_storage_buffer_int64_atomics;
        di_features.pNext = &atomic_int64_features;
        dci.pNext = &di_features;
        std::fprintf(stderr, "[compute] descriptor indexing %s (own device, core feature)\n",
                     descriptor_indexing_support ? "ENABLED" : "unavailable");
        // Private discovery does not publish an admission capability: raw live translation
        // chooses its qword-atomic config before this lazy initialization can run. This still
        // allows replaying modules compiled against a known feature contract.
        std::fprintf(stderr, "[compute] storage-buffer int64 atomics %s (own device, core feature)\n",
                     private_storage_buffer_int64_atomics ? "ENABLED" : "unavailable");
        // Image robustness (#3531). This device executes the SAME recompiled kernels as the
        // renderer's, and those kernels read out of range from EXEC-inactive lanes by construction;
        // the renderer chained this feature and this path did not, so every storage-image dispatch on
        // a run with no live renderer -- boot_trace registers compute unconditionally, and one such
        // run executed ~135,000 dispatches -- was undefined behaviour. Chained last so it extends
        // whatever pNext chain the features above built, and declared here so it outlives
        // vkCreateDevice.
        VkPhysicalDeviceImageRobustnessFeatures image_robustness_features{};
        storage_image_features = prosper::frontend::acquire_storage_image_device_features(
            "compute", physical, format_free_storage_images, format_free_storage_images,
            image_robustness_features, dci);
        storage_image_device_adopted = false;
        image_support = storage_image_features.storage_image_capable();
        mutable_storage_image_device() = {storage_image_features, false, true};
        FloatDeviceFeatures float_features;
        float_transport = float_features.request("compute", physical, kVulkanRuntimeVersion, dci);
        record_compare_memory_topology(physical);
        std::vector<const char*> import_exts;
        {
            uint32_t ne = 0;
            vkEnumerateDeviceExtensionProperties(physical, nullptr, &ne, nullptr);
            std::vector<VkExtensionProperties> available(ne);
            vkEnumerateDeviceExtensionProperties(physical, nullptr, &ne, available.data());
            import_exts = prosper::gpu::guest_memory_import_extensions(available);
            dev_exts.insert(dev_exts.end(), import_exts.begin(), import_exts.end());
        }
#ifdef __APPLE__
        // Spec-mandated on MoltenVK: enable VK_KHR_portability_subset when advertised (always is).
        { uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(physical, nullptr, &ne, nullptr);
          std::vector<VkExtensionProperties> de(ne);
          vkEnumerateDeviceExtensionProperties(physical, nullptr, &ne, de.data());
          for (auto& e : de) if (!std::strcmp(e.extensionName, "VK_KHR_portability_subset")) {
              dev_exts.push_back("VK_KHR_portability_subset"); break; } }
#endif
        // PROSPER_GPU_BREADCRUMBS on the standalone device, so a compute-only run (boot_trace registers
        // compute unconditionally) can say where the GPU stopped too. Add-if-advertised and only when
        // asked for; a default run requests nothing new. With a live renderer this path does not run
        // and the renderer's device arms the process-wide emitter instead.
        prosper::gpu::BreadcrumbDeviceSupport breadcrumb_support;
        VkPhysicalDeviceFaultFeaturesEXT fault_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
        bool breadcrumb_fault_enabled = false;
        if (prosper::gpu::breadcrumbs_requested()) {
            uint32_t ne = 0;
            vkEnumerateDeviceExtensionProperties(physical, nullptr, &ne, nullptr);
            std::vector<VkExtensionProperties> de(ne);
            vkEnumerateDeviceExtensionProperties(physical, nullptr, &ne, de.data());
            for (const VkExtensionProperties& e : de) {
                if (const char* name = breadcrumb_support.note_extension(e.extensionName))
                    dev_exts.push_back(name);
                if (!std::strcmp(e.extensionName, VK_EXT_DEVICE_FAULT_EXTENSION_NAME)) {
                    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                    f2.pNext = &fault_features;
                    vkGetPhysicalDeviceFeatures2(physical, &f2);
                    if (fault_features.deviceFault) {
                        fault_features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
                        fault_features.deviceFault = VK_TRUE;
                        fault_features.pNext = const_cast<void*>(dci.pNext);
                        dci.pNext = &fault_features;
                        dev_exts.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
                        breadcrumb_fault_enabled = true;
                    }
                }
            }
        }
        dci.enabledExtensionCount = (uint32_t)dev_exts.size();
        dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
        prosper::gpu::GuestMemoryMirrorQueue mirror_queue;
        if (!import_exts.empty()) mirror_queue.request(physical, enabled, dci);
        if (vkCreateDevice(physical, &dci, nullptr, &device) != VK_SUCCESS) return false;
        guest_memory.init(physical, device, !import_exts.empty(),
                          prosper::gpu::GuestMemoryUse::Copies, mirror_queue.family());
        if (prosper::gpu::breadcrumbs_requested())
            prosper::gpu::breadcrumb_arm_device(device, physical, breadcrumb_support,
                                                breadcrumb_fault_enabled, "compute");
        // Same measurement the renderer makes, for the same reason image robustness is acquired
        // here through a shared helper (#3531): this device executes the SAME recompiled modules,
        // and a module declaring a capability only one of the two devices can take is invalid on
        // the other. Publishers are ANDed, so whichever device is weaker decides (#3479).
        float_features.publish("compute", physical, kVulkanRuntimeVersion,
                               enabled.shaderFloat64 == VK_TRUE);
        vkGetDeviceQueue(device, queue_family, 0, &queue);
        if (!create_pipeline_cache())
            return false;
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);
        prosper::gpu::set_device_heaps(memory);
        prosper::gpu::report_device_memory("own device");
        query_subgroup_support();
        return true;
    }

    bool prepare_bgra_seed(uint32_t width, uint32_t height) {
        if (width > bgra_seed_scratch.width || height > bgra_seed_scratch.height)
            retire_chained(true);   // it is replaced, and an earlier dispatch may still use it
        return bgra_seed_scratch.prepare(
            physical, device, queue_family, PROSPER_ENV_ON("PROSPER_NO_BGRA_STANDALONE_SEED"),
            width, height,
            [&](const VkMemoryRequirements& req) {
                VkDeviceMemory out = VK_NULL_HANDLE;
                prosper::gpu::allocate_gpu_only(
                    prosper::gpu::GpuOnlyMemoryClass::ComputeImage, memory, req.memoryTypeBits,
                    req.size, [&](uint32_t type) {
                        VkResult status = VK_SUCCESS;
                        out = allocate_memory(req.size, type, false, nullptr, &status);
                        return status;
                    },
                    prosper::gpu::force_gpu_only_oom(prosper::gpu::GpuOnlyMemoryClass::ComputeImage));
                return out;
            },
            [&](VkDeviceMemory m) { release_memory(m); });
    }

    uint32_t host_memory_type(uint32_t bits) const {
        return prosper::frontend::host_read_memory_type(memory, bits);
    }

    // The retile's buffers and descriptors, and the bridge. Only for work never submitted, or completed.
    void release_retile_output(BoundImage& image) {
        prosper::gpu::descriptor_pool_cache().release(device, image.retile_pool);
        image.retile_pool = VK_NULL_HANDLE;
        image.retile_set = VK_NULL_HANDLE;
        image.retile_device_output.destroy(*this);
        image.retile_device_linear.destroy(*this);
        image.bridge.destroy(*this);
        if (!image.deferred_result) {
            if (image.retile_buffer) vkDestroyBuffer(device, image.retile_buffer, nullptr);
            if (image.retile_memory) release_memory(image.retile_memory);
        }
        image.deferred_result.reset();
        image.retile_buffer = VK_NULL_HANDLE;
        image.retile_memory = VK_NULL_HANDLE;
    }

    // #3656. Lazily builds the scratch argument record and the validation pass. False means the
    // device-resolved route is unavailable on this context and every such dispatch is resolved on
    // the host instead; the attempt is made once.
    bool prepare_indirect_dispatch() {
        if (indirect_validator.ready()) return true;
        if (indirect_scratch_attempted) return false;
        indirect_scratch_attempted = true;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = IndirectDispatchValidator::kRecordBytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vkCreateBuffer(device, &bci, nullptr, &indirect_scratch) != VK_SUCCESS) {
            indirect_scratch = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device, indirect_scratch, &requirements);
        const uint32_t memory_type = host_memory_type(requirements.memoryTypeBits);
        if (memory_type != UINT32_MAX)
            indirect_scratch_memory = allocate_memory(requirements.size, memory_type, true);
        if (!indirect_scratch_memory ||
            vkBindBufferMemory(device, indirect_scratch, indirect_scratch_memory, 0) !=
                VK_SUCCESS)
            return false;   // the destructor releases whatever exists
        // Words 4..6 of the record carry the per-axis device limits for the validation pass.
        void* mapped = nullptr;
        if (map_memory(indirect_scratch_memory, 0, IndirectDispatchValidator::kRecordBytes,
                       &mapped) != VK_SUCCESS)
            return false;
        uint32_t record[8] = {};
        for (uint32_t axis = 0; axis < 3; ++axis) record[4 + axis] = max_compute_workgroup_count[axis];
        std::memcpy(mapped, record, sizeof(record));
        unmap_memory(indirect_scratch_memory);
        return indirect_validator.initialize(device, pipeline_cache, indirect_scratch) ==
               VK_SUCCESS;
    }

    uint32_t indirect_group_count_limit() const {
        return std::min({max_compute_workgroup_count[0], max_compute_workgroup_count[1],
                         max_compute_workgroup_count[2]});
    }

    // #3656: pin a retained persistent buffer that is AUTHORITATIVE for `bytes` at `address`:
    // exact identity materialization of guest memory (not a replay/owned copy), content valid, the
    // range lies wholly inside it at a 4-byte offset, and the cache's own write journal proves
    // nothing has written the range since the buffer was last made equal to guest memory. That is
    // the same proof the cache accepts to skip an upload, so a pinned buffer cannot be older than
    // what the CPU copy would have read. Anything weaker -- no containing buffer, a replay-owned
    // buffer, a stale journal -- is a refusal, never a guess. The pin keeps the entry from being
    // evicted until release_cached_buffer(key); nothing here allocates, uploads or evicts, so it
    // cannot invalidate a descriptor chosen earlier.
    bool pin_authoritative_indirect_arguments(uint64_t address, uint64_t bytes,
                                              ComputeBufferCacheKey& pinned_key,
                                              VkBuffer& buffer, VkDeviceSize& offset) {
        for (auto& [key, cached] : buffer_cache) {
            if (key.host_data || !cached.buffer || !cached.content_valid ||
                key.materialization.semantic != prosper::gpu::StorageBufferTailSemantic::None)
                continue;
            if (address < key.gpu_addr) continue;
            const uint64_t relative = address - key.gpu_addr;
            if ((relative & 3u) || relative > key.bytes || key.bytes - relative < bytes) continue;
            if (prosper::gpu::guest_gpu_writes_since(cached.validation_snapshot, address, bytes) !=
                prosper::gpu::GuestGpuWriteQuery::Unchanged)
                continue;
            ++cached.pins;
            cached.last_use = ++buffer_cache_clock;
            pinned_key = key;
            buffer = cached.buffer;
            offset = relative;
            return true;
        }
        return false;
    }
};

// Published with release / read with acquire: prosper-app's shutdown snapshot reads this from
// the MAIN thread while the guest thread is still dispatching (#3425).
std::atomic<VulkanComputeContext*> g_live_compute_context{nullptr};
std::atomic<uint64_t> g_sampled_image_upload_skips{0};
std::atomic<uint64_t> g_cpu_fill_dispatches{0};
std::atomic<uint64_t> g_cached_fill_dispatches{0};

struct BorrowedComputeImageLease {
    VulkanComputeContext* context = nullptr;
    ComputeImageCacheKey key{};
    ~BorrowedComputeImageLease() {
        if (context) context->release_cached_image(key);
    }
};

// Image conversion writes straight into the host-visible Vulkan staging allocation. Keep the map
// scoped so every validation/error exit unmaps it before cleanup releases the pooled memory.
bool gpu_detile_disabled() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
    static const bool disabled = PROSPER_ENV_ON("PROSPER_NO_GPU_DETILE");
    return disabled;
}

struct ScopedMappedMemory {
    explicit ScopedMappedMemory(VulkanComputeContext& c) : context(c) {}
    ~ScopedMappedMemory() { unmap(); }
    ScopedMappedMemory(const ScopedMappedMemory&) = delete;
    ScopedMappedMemory& operator=(const ScopedMappedMemory&) = delete;

    void unmap() {
        if (!data) return;
        context.unmap_memory(memory);
        data = nullptr;
    }

    VulkanComputeContext& context;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* data = nullptr;
};

// Unpack `count` consecutive texels (source stride `src_stride`) into `count` RGBA32 quads.
//
// storage_unpack_texel re-derives the format for every texel AND re-enters a switch for every
// component, so a full-resolution storage image pays ~texels function calls plus ~4x texels switch
// dispatches. That dominated compute image setup (measured: ~56 ms per image-bearing dispatch on
// Blasphemous 2's menu, against 0.39 ms of actual GPU dispatch). This hoists the format dispatch out
// of the loop so each specialized path is a tight typed loop.
//
// Every specialized path is bit-identical to storage_unpack_texel by construction; formats without a
// specialization fall through to the per-texel helper, and PROSPER_VERIFY_UNPACK=1 checks the two
// against each other at runtime.
uint64_t fnv1a(const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < size; i++) {
        hash ^= bytes[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

bool trace_compute_item(const prosper::gpu::ComputeItem& item) {
    if (PROSPER_ENV_ON_PER_SUBMIT("PROSPER_COMPUTELOG")) return true;
    const char* code_env = PROSPER_ENV_VALUE_PER_SUBMIT("PROSPER_COMPUTELOG_CODE");
    const char* size_env = PROSPER_ENV_VALUE_PER_SUBMIT("PROSPER_COMPUTELOG_SIZE");
    if ((!code_env || !*code_env) && (!size_env || !*size_env)) return false;
    if (code_env && *code_env) {
        char* end = nullptr;
        const uint64_t first = std::strtoull(code_env, &end, 0);   // one program, or FIRST-LAST
        const uint64_t last = end && *end == '-' ? std::strtoull(end + 1, &end, 0) : first;
        if (!end || *end || item.code_addr < first || item.code_addr > last) return false;
    }
    if (size_env && *size_env) {
        char* end = nullptr;
        const unsigned long wanted = std::strtoul(size_env, &end, 0);
        if (!end || *end || !item.resources) return false;
        const auto found = std::find_if(item.resources->resources.begin(),
                                       item.resources->resources.end(),
            [&](const auto& resource) { return resource.size == wanted; });
        if (found == item.resources->resources.end()) return false;
    }
    return true;
}

bool time_compute_address_matches(const prosper::gpu::ComputeItem& item) {
    const char* code_env = PROSPER_ENV_VALUE_PER_SUBMIT("PROSPER_COMPUTE_TIMING_CODE");
    if (!code_env || !*code_env) return true;
    char* end = nullptr;
    errno = 0;
    const uint64_t wanted = std::strtoull(code_env, &end, 0);
    return !errno && end != code_env && end && !*end && item.code_addr == wanted;
}

class RuntimeComputeTimingSelector {
public:
    RuntimeComputeTimingSelector() {
        const char* hash_env = std::getenv("PROSPER_COMPUTE_TIMING_HASH");
        if (!hash_env) return;
        hash_requested_ = true;
        const ComputeTimingSelectorParseResult parsed =
            parse_compute_timing_selector_u64(hash_env);
        hash_error_ = parsed.error;
        selector_.hash_requested = true;
        selector_.hash_valid = parsed.accepted();
        selector_.hash = parsed.value;
        const char* address_env = std::getenv("PROSPER_COMPUTE_TIMING_CODE");
        const bool address_requested = address_env && *address_env;
        if (parsed.accepted()) {
            std::fprintf(stderr,
                         "[compute-timing-filter] PROSPER_COMPUTE_TIMING_HASH accepted "
                         "value=0x%016llx mode=%s\n",
                         static_cast<unsigned long long>(parsed.value),
                         address_requested ? "address+hash-AND" : "hash-only");
        } else {
            std::fprintf(stderr,
                         "[compute-timing-filter] PROSPER_COMPUTE_TIMING_HASH ignored "
                         "reason=%s; selector fails closed\n",
                         compute_timing_selector_parse_error_name(parsed.error));
        }
    }

    ~RuntimeComputeTimingSelector() {
        report_summary();
    }

    void report_summary() {
        if (!hash_requested_) return;
        std::lock_guard lock(mutex_);
        if (!claim_compute_timing_selector_summary(counters_)) return;
        if (!selector_.hash_valid) {
            std::fprintf(stderr,
                         "[compute-timing-filter] summary status=ignored reason=%s "
                         "seen=%llu matched=%llu verdict=INVALID-selector-not-armed\n",
                         compute_timing_selector_parse_error_name(hash_error_),
                         static_cast<unsigned long long>(counters_.seen),
                         static_cast<unsigned long long>(counters_.matched));
            return;
        }
        std::fprintf(stderr,
                     "[compute-timing-filter] summary status=accepted hash=0x%016llx "
                     "seen=%llu matched=%llu verdict=%s\n",
                     static_cast<unsigned long long>(selector_.hash),
                     static_cast<unsigned long long>(counters_.seen),
                     static_cast<unsigned long long>(counters_.matched),
                     compute_timing_zero_match_is_invalid(counters_)
                         ? "INVALID-zero-matches" : "matched");
    }

    bool matches(const prosper::gpu::ComputeItem& item, uint64_t program_hash) {
        if (!hash_requested_) return time_compute_address_matches(item);

        ComputeTimingSelector current = selector_;
        const char* code_env = PROSPER_ENV_VALUE_PER_SUBMIT("PROSPER_COMPUTE_TIMING_CODE");
        if (code_env && *code_env) {
            current.address_enabled = true;
            char* end = nullptr;
            errno = 0;
            current.address = std::strtoull(code_env, &end, 0);
            current.address_valid = !errno && end != code_env && end && !*end;
        }
        std::lock_guard lock(mutex_);
        const ComputeTimingSelectorObservation observation =
            observe_compute_timing_selector(
                current, counters_, item.code_addr, program_hash);
        if (observation.first_match) {
            std::fprintf(stderr,
                         "[compute-timing-filter] first-match hash=0x%016llx "
                         "code=0x%llx seen=%llu matched=%llu\n",
                         static_cast<unsigned long long>(program_hash),
                         static_cast<unsigned long long>(item.code_addr),
                         static_cast<unsigned long long>(counters_.seen),
                         static_cast<unsigned long long>(counters_.matched));
        }
        return observation.matched;
    }

private:
    bool hash_requested_ = false;
    ComputeTimingSelectorParseError hash_error_ =
        ComputeTimingSelectorParseError::Unset;
    ComputeTimingSelector selector_;
    ComputeTimingSelectorCounters counters_;
    std::mutex mutex_;
};

RuntimeComputeTimingSelector& runtime_compute_timing_selector() {
    static RuntimeComputeTimingSelector selector;
    return selector;
}

const char* compute_transfer_gate_role_name(ComputeTransferGateRole role) {
    switch (role) {
        case ComputeTransferGateRole::Producer: return "producer";
        case ComputeTransferGateRole::Consumer: return "consumer";
        case ComputeTransferGateRole::None: return "none";
    }
    return "none";
}

void increment_gate_counter(uint64_t& value, bool condition = true) {
    if (condition) value = saturating_increment(value);
}

class RuntimeComputeTransferGateCensus {
public:
    RuntimeComputeTransferGateCensus() {
        const char* producer_env =
            std::getenv("PROSPER_COMPUTE_TRANSFER_PRODUCER_HASH");
        const char* consumer_env =
            std::getenv("PROSPER_COMPUTE_TRANSFER_CONSUMER_HASH");
        if (!producer_env && !consumer_env) return;
        selector_.requested = true;
        const ComputeTimingSelectorParseResult producer =
            parse_compute_timing_selector_u64(producer_env);
        const ComputeTimingSelectorParseResult consumer =
            parse_compute_timing_selector_u64(consumer_env);
        selector_.producer_hash = producer.value;
        selector_.consumer_hash = consumer.value;
        selector_.valid = producer.accepted() && consumer.accepted() &&
                          producer.value != consumer.value;
        producer_error_ = producer.error;
        consumer_error_ = consumer.error;
        if (selector_.valid) {
            std::fprintf(stderr,
                         "[compute-transfer-gates] accepted producer=0x%016llx "
                         "consumer=0x%016llx mode=exact-hash\n",
                         static_cast<unsigned long long>(selector_.producer_hash),
                         static_cast<unsigned long long>(selector_.consumer_hash));
        } else {
            std::fprintf(stderr,
                         "[compute-transfer-gates] ignored producer-reason=%s "
                         "consumer-reason=%s distinct=%u; selector fails closed\n",
                         compute_timing_selector_parse_error_name(producer.error),
                         compute_timing_selector_parse_error_name(consumer.error),
                         producer.value != consumer.value ? 1u : 0u);
        }
    }

    ~RuntimeComputeTransferGateCensus() {
        report_summary();
    }

    bool requested() const {
        return selector_.requested;
    }

    ComputeTransferGateSelectorObservation observe(
        const prosper::gpu::ComputeItem& item, uint64_t program_hash) {
        if (!selector_.requested) return {};
        std::lock_guard lock(mutex_);
        const ComputeTransferGateSelectorObservation observation =
            observe_compute_transfer_gate_selector(selector_, counters_, program_hash);
        if (observation.first_match) {
            const uint64_t matches = observation.role == ComputeTransferGateRole::Producer
                ? counters_.producer_matches : counters_.consumer_matches;
            std::fprintf(stderr,
                         "[compute-transfer-gates] first-match role=%s hash=0x%016llx "
                         "code=0x%llx seen=%llu role-matched=%llu\n",
                         compute_transfer_gate_role_name(observation.role),
                         static_cast<unsigned long long>(program_hash),
                         static_cast<unsigned long long>(item.code_addr),
                         static_cast<unsigned long long>(counters_.seen),
                         static_cast<unsigned long long>(matches));
        }
        return observation;
    }

    void record_reflection(ComputeTransferGateRole role,
                           const prosper::gpu::SpirvDescriptorBinding& descriptor,
                           const prosper::gpu::ShaderResource& resource,
                           bool storage, bool ordinary_2d,
                           bool native_semantic, bool native_device,
                           bool detail) {
        if (role == ComputeTransferGateRole::None) return;
        std::lock_guard lock(mutex_);
        ComputeTransferGateStats& stats = stats_for(role);
        increment_gate_counter(stats.reflected_images);
        increment_gate_counter(stats.reflected_storage, storage);
        increment_gate_counter(stats.reflected_sampled, !storage);
        increment_gate_counter(stats.reflected_dim_2d, descriptor.image_dim == 1u);
        increment_gate_counter(stats.reflected_nonarrayed, !descriptor.image_arrayed);
        increment_gate_counter(stats.reflected_nonmsaa, !descriptor.image_multisampled);
        increment_gate_counter(stats.ordinary_2d, ordinary_2d);
        increment_gate_counter(stats.storage_float, storage && descriptor.storage_float);
        increment_gate_counter(stats.storage_native_semantic, storage && native_semantic);
        increment_gate_counter(stats.storage_native_device, storage && native_device);
        if (detail) {
            std::fprintf(stderr,
                         "[compute-transfer-gates] detail role=%s stage=reflection "
                         "binding=%u class=%s addr=0x%llx extent=%ux%ux%u "
                         "resource-dim=%u format=%u components=%u reflected-dim=%u "
                         "arrayed=%u msaa=%u storage-float=%u ordinary-2d=%u "
                         "native-semantic=%u native-device=%u\n",
                         compute_transfer_gate_role_name(role), descriptor.binding,
                         storage ? "storage" : "sampled",
                         static_cast<unsigned long long>(resource.gpu_addr),
                         resource.width, resource.height, resource.depth, resource.img_dim,
                         static_cast<unsigned>(resource.format), resource.num_components,
                         descriptor.image_dim, descriptor.image_arrayed ? 1u : 0u,
                         descriptor.image_multisampled ? 1u : 0u,
                         descriptor.storage_float ? 1u : 0u, ordinary_2d ? 1u : 0u,
                         native_semantic ? 1u : 0u, native_device ? 1u : 0u);
        }
    }

    void record_sampled_gates(ComputeTransferGateRole role,
                              const prosper::gpu::ShaderResource& resource,
                              uint32_t binding, bool cache_candidate,
                              bool persistent_setup, bool ordinary_2d,
                              bool format_compatible, bool transfer_dimension,
                              bool hostless, bool format_match,
                              bool validation_enabled, bool native_defined,
                              ComputeTransferBorrowResult borrow_result,
                              bool detail) {
        if (role == ComputeTransferGateRole::None) return;
        std::lock_guard lock(mutex_);
        ComputeTransferGateStats& stats = stats_for(role);
        increment_gate_counter(stats.sampled_gate_evaluated);
        increment_gate_counter(stats.sampled_cache_candidate, cache_candidate);
        increment_gate_counter(stats.sampled_persistent_setup, persistent_setup);
        increment_gate_counter(stats.sampled_ordinary_2d, ordinary_2d);
        increment_gate_counter(stats.sampled_format_compatible, format_compatible);
        increment_gate_counter(stats.sampled_transfer_dimension, transfer_dimension);
        increment_gate_counter(stats.sampled_hostless, hostless);
        increment_gate_counter(stats.sampled_format_match, format_match);
        increment_gate_counter(stats.sampled_validation_enabled, validation_enabled);
        increment_gate_counter(stats.sampled_native_defined, native_defined);
        const bool attempted = borrow_result != ComputeTransferBorrowResult::NotAttempted;
        increment_gate_counter(stats.borrow_attempts, attempted);
        increment_gate_counter(stats.borrow_hits,
                               borrow_result == ComputeTransferBorrowResult::Hit);
        increment_gate_counter(stats.borrow_no_cache,
                               borrow_result == ComputeTransferBorrowResult::NoCache);
        increment_gate_counter(stats.borrow_invalid_cache,
                               borrow_result == ComputeTransferBorrowResult::InvalidCache);
        increment_gate_counter(stats.borrow_authority_changed,
                               borrow_result == ComputeTransferBorrowResult::AuthorityChanged);
        increment_gate_counter(stats.borrow_metadata_unproven,
                               borrow_result == ComputeTransferBorrowResult::MetadataUnproven);
        if (detail) {
            std::fprintf(stderr,
                         "[compute-transfer-gates] detail role=%s stage=sampled-gates "
                         "binding=%u addr=0x%llx cache-candidate=%u persistent=%u "
                         "ordinary-2d=%u format-compatible=%u transfer-dimension=%u "
                         "hostless=%u format-match=%u validation=%u native-defined=%u "
                         "borrow=%s\n",
                         compute_transfer_gate_role_name(role), binding,
                         static_cast<unsigned long long>(resource.gpu_addr),
                         cache_candidate ? 1u : 0u, persistent_setup ? 1u : 0u,
                         ordinary_2d ? 1u : 0u, format_compatible ? 1u : 0u,
                         transfer_dimension ? 1u : 0u, hostless ? 1u : 0u, format_match ? 1u : 0u,
                         validation_enabled ? 1u : 0u, native_defined ? 1u : 0u,
                         prosper::frontend::compute_transfer_borrow_result_name(borrow_result));
        }
    }

    void record_storage_cache(ComputeTransferGateRole role,
                              const prosper::gpu::ShaderResource& resource,
                              uint32_t binding,
                              const ComputeStorageCacheGateInputs& inputs,
                              bool cache_candidate,
                              bool persistent_setup) {
        if (role == ComputeTransferGateRole::None) return;
        std::lock_guard lock(mutex_);
        const bool detail =
            record_compute_transfer_storage_gate_observation(role, counters_);
        ComputeTransferGateStats& stats = stats_for(role);
        increment_gate_counter(stats.storage_cache_evaluated);
        increment_gate_counter(stats.storage_renderer_owned, inputs.renderer_owned);
        increment_gate_counter(stats.storage_dcc_cache_safe, inputs.dcc_cache_safe);
        increment_gate_counter(stats.storage_poison_verify, inputs.poison_verify);
        increment_gate_counter(stats.storage_exact, inputs.exact_storage);
        increment_gate_counter(stats.storage_write_only, inputs.write_only);
        increment_gate_counter(stats.storage_persistent_enabled,
                               inputs.persistent_enabled);
        increment_gate_counter(stats.storage_cache_candidate, cache_candidate);
        increment_gate_counter(stats.storage_persistent_setup, persistent_setup);
        if (detail) {
            std::fprintf(stderr,
                         "[compute-transfer-gates] detail role=%s stage=storage-cache "
                         "binding=%u addr=0x%llx renderer-owned=%u dcc-cache-safe=%u "
                         "poison-verify=%u exact-storage=%u write-only=%u "
                         "persistent-enabled=%u cache-candidate=%u persistent=%u\n",
                         compute_transfer_gate_role_name(role), binding,
                         static_cast<unsigned long long>(resource.gpu_addr),
                         inputs.renderer_owned ? 1u : 0u,
                         inputs.dcc_cache_safe ? 1u : 0u,
                         inputs.poison_verify ? 1u : 0u,
                         inputs.exact_storage ? 1u : 0u,
                         inputs.write_only ? 1u : 0u,
                         inputs.persistent_enabled ? 1u : 0u,
                         cache_candidate ? 1u : 0u, persistent_setup ? 1u : 0u);
        }
    }

    void record_storage_publish(ComputeTransferGateRole role, bool native,
                                bool unique, bool cache_candidate,
                                bool persistent, bool authorized) {
        if (role == ComputeTransferGateRole::None) return;
        std::lock_guard lock(mutex_);
        ComputeTransferGateStats& stats = stats_for(role);
        increment_gate_counter(stats.storage_publish_evaluated);
        increment_gate_counter(stats.storage_publish_native, native);
        increment_gate_counter(stats.storage_publish_unique, unique);
        increment_gate_counter(stats.storage_publish_candidate, cache_candidate);
        increment_gate_counter(stats.storage_publish_persistent, persistent);
        increment_gate_counter(stats.storage_publish_authorized, authorized);
    }

    void report_summary() {
        if (!selector_.requested) return;
        std::lock_guard lock(mutex_);
        if (!claim_compute_transfer_gate_selector_summary(counters_)) return;
        const bool invalid = compute_transfer_gate_selector_is_invalid(selector_, counters_);
        std::fprintf(stderr,
                     "[compute-transfer-gates] summary producer=0x%016llx "
                     "consumer=0x%016llx seen=%llu producer-matched=%llu "
                     "consumer-matched=%llu producer-storage-gates=%llu "
                     "consumer-storage-gates=%llu verdict=%s producer-reason=%s "
                     "consumer-reason=%s\n",
                     static_cast<unsigned long long>(selector_.producer_hash),
                     static_cast<unsigned long long>(selector_.consumer_hash),
                     static_cast<unsigned long long>(counters_.seen),
                     static_cast<unsigned long long>(counters_.producer_matches),
                     static_cast<unsigned long long>(counters_.consumer_matches),
                     static_cast<unsigned long long>(
                         counters_.producer_storage_gate_observations),
                     static_cast<unsigned long long>(
                         counters_.consumer_storage_gate_observations),
                     invalid ? "INVALID" : "matched",
                     compute_timing_selector_parse_error_name(producer_error_),
                     compute_timing_selector_parse_error_name(consumer_error_));
        report_role_summary(ComputeTransferGateRole::Producer, producer_stats_);
        report_role_summary(ComputeTransferGateRole::Consumer, consumer_stats_);
    }

private:
    ComputeTransferGateStats& stats_for(ComputeTransferGateRole role) {
        return role == ComputeTransferGateRole::Producer
            ? producer_stats_ : consumer_stats_;
    }

    static void report_role_summary(ComputeTransferGateRole role,
                                    const ComputeTransferGateStats& s) {
        std::fprintf(stderr,
                     "[compute-transfer-gates] summary role=%s reflected=%llu storage=%llu "
                     "sampled=%llu dim2d=%llu nonarrayed=%llu nonmsaa=%llu ordinary2d=%llu "
                     "storage-float=%llu native-semantic=%llu native-device=%llu "
                     "storage-cache-eval=%llu renderer-owned=%llu "
                     "dcc-cache-safe=%llu poison-verify=%llu exact-storage=%llu "
                     "write-only=%llu persistent-enabled=%llu storage-candidate=%llu "
                     "storage-persistent-setup=%llu publish-eval=%llu publish-native=%llu "
                     "publish-unique=%llu publish-candidate=%llu publish-persistent=%llu "
                     "publish-authorized=%llu\n",
                     compute_transfer_gate_role_name(role),
                     static_cast<unsigned long long>(s.reflected_images),
                     static_cast<unsigned long long>(s.reflected_storage),
                     static_cast<unsigned long long>(s.reflected_sampled),
                     static_cast<unsigned long long>(s.reflected_dim_2d),
                     static_cast<unsigned long long>(s.reflected_nonarrayed),
                     static_cast<unsigned long long>(s.reflected_nonmsaa),
                     static_cast<unsigned long long>(s.ordinary_2d),
                     static_cast<unsigned long long>(s.storage_float),
                     static_cast<unsigned long long>(s.storage_native_semantic),
                     static_cast<unsigned long long>(s.storage_native_device),
                     static_cast<unsigned long long>(s.storage_cache_evaluated),
                     static_cast<unsigned long long>(s.storage_renderer_owned),
                     static_cast<unsigned long long>(s.storage_dcc_cache_safe),
                     static_cast<unsigned long long>(s.storage_poison_verify),
                     static_cast<unsigned long long>(s.storage_exact),
                     static_cast<unsigned long long>(s.storage_write_only),
                     static_cast<unsigned long long>(s.storage_persistent_enabled),
                     static_cast<unsigned long long>(s.storage_cache_candidate),
                     static_cast<unsigned long long>(s.storage_persistent_setup),
                     static_cast<unsigned long long>(s.storage_publish_evaluated),
                     static_cast<unsigned long long>(s.storage_publish_native),
                     static_cast<unsigned long long>(s.storage_publish_unique),
                     static_cast<unsigned long long>(s.storage_publish_candidate),
                     static_cast<unsigned long long>(s.storage_publish_persistent),
                     static_cast<unsigned long long>(s.storage_publish_authorized));
        std::fprintf(stderr,
                     "[compute-transfer-gates] summary role=%s sampled-gate-eval=%llu "
                     "sampled-candidate=%llu sampled-persistent-setup=%llu "
                     "sampled-ordinary2d=%llu format-compatible=%llu "
                     "transfer-dimension=%llu hostless=%llu format-match=%llu "
                     "validation=%llu native-defined=%llu borrow-attempts=%llu hits=%llu "
                     "no-cache=%llu invalid-cache=%llu authority-changed=%llu metadata-unproven=%llu\n",
                     compute_transfer_gate_role_name(role),
                     static_cast<unsigned long long>(s.sampled_gate_evaluated),
                     static_cast<unsigned long long>(s.sampled_cache_candidate),
                     static_cast<unsigned long long>(s.sampled_persistent_setup),
                     static_cast<unsigned long long>(s.sampled_ordinary_2d),
                     static_cast<unsigned long long>(s.sampled_format_compatible),
                     static_cast<unsigned long long>(s.sampled_transfer_dimension),
                     static_cast<unsigned long long>(s.sampled_hostless),
                     static_cast<unsigned long long>(s.sampled_format_match),
                     static_cast<unsigned long long>(s.sampled_validation_enabled),
                     static_cast<unsigned long long>(s.sampled_native_defined),
                     static_cast<unsigned long long>(s.borrow_attempts),
                     static_cast<unsigned long long>(s.borrow_hits),
                     static_cast<unsigned long long>(s.borrow_no_cache),
                     static_cast<unsigned long long>(s.borrow_invalid_cache),
                     static_cast<unsigned long long>(s.borrow_authority_changed),
                     static_cast<unsigned long long>(s.borrow_metadata_unproven));
    }

    ComputeTransferGateSelector selector_;
    ComputeTransferGateSelectorCounters counters_;
    ComputeTimingSelectorParseError producer_error_ =
        ComputeTimingSelectorParseError::Unset;
    ComputeTimingSelectorParseError consumer_error_ =
        ComputeTimingSelectorParseError::Unset;
    ComputeTransferGateStats producer_stats_;
    ComputeTransferGateStats consumer_stats_;
    std::mutex mutex_;
};

RuntimeComputeTransferGateCensus& runtime_compute_transfer_gate_census() {
    static RuntimeComputeTransferGateCensus census;
    return census;
}

const char* compute_authority_action_name(ShadowComputeAuthorityAction action) {
    switch (action) {
        case ShadowComputeAuthorityAction::NoPendingResult: return "no-pending";
        case ShadowComputeAuthorityAction::TrackPendingResult: return "track";
        case ShadowComputeAuthorityAction::ReplacePendingResult: return "replace";
        case ShadowComputeAuthorityAction::KeepGpuAuthority: return "keep-gpu";
        case ShadowComputeAuthorityAction::MaterializeGuestMirror: return "materialize";
        case ShadowComputeAuthorityAction::MaterializeAndTrackResult:
            return "materialize+track";
        case ShadowComputeAuthorityAction::RejectResult: return "reject";
    }
    return "unknown";
}

const char* compute_authority_reason_name(ShadowComputeAuthorityReason reason) {
    switch (reason) {
        case ShadowComputeAuthorityReason::NoPendingResult: return "no-pending";
        case ShadowComputeAuthorityReason::ResultAdmitted: return "result-admitted";
        case ShadowComputeAuthorityReason::ResultReplaced: return "result-replaced";
        case ShadowComputeAuthorityReason::ProvenGpuConsumer: return "proven-gpu-consumer";
        case ShadowComputeAuthorityReason::UnrelatedConsumer: return "unrelated-consumer";
        case ShadowComputeAuthorityReason::OverlappingGuestImageConsumer:
            return "guest-image-overlap";
        case ShadowComputeAuthorityReason::OverlappingRawBufferConsumer:
            return "raw-buffer-overlap";
        case ShadowComputeAuthorityReason::OverlappingDrawConsumer: return "draw-overlap";
        case ShadowComputeAuthorityReason::OverlappingDmaConsumer: return "dma-overlap";
        case ShadowComputeAuthorityReason::OverlappingOrderedMemoryEffectConsumer:
            return "ordered-memory-effect-overlap";
        case ShadowComputeAuthorityReason::CaptureConsumer: return "capture";
        case ShadowComputeAuthorityReason::UnknownConsumerRange: return "unknown-range";
        case ShadowComputeAuthorityReason::UnknownConsumer: return "unknown-consumer";
        case ShadowComputeAuthorityReason::SubmitEnd: return "submit-end";
        case ShadowComputeAuthorityReason::ResultRangeChanged: return "result-range-changed";
        case ShadowComputeAuthorityReason::InvalidResultRange: return "invalid-result-range";
    }
    return "unknown";
}

const char* compute_authority_boundary_name(
        prosper::gpu::ComputeAuthorityBoundaryKind kind) {
    using Kind = prosper::gpu::ComputeAuthorityBoundaryKind;
    switch (kind) {
        case Kind::SubmitBegin: return "submit-begin";
        case Kind::Draw: return "draw";
        case Kind::DrawResource: return "draw-resource";
        case Kind::DrawResourceEnd: return "draw-resource-end";
        case Kind::Dma: return "dma";
        case Kind::OrderedMemoryEffect: return "ordered-memory-effect";
        case Kind::Capture: return "capture";
        case Kind::SubmitEnd: return "submit-end";
        case Kind::Compute: return "compute";
        case Kind::IndirectArgumentRead: return "indirect-argument-read";
    }
    return "unknown";
}

class RuntimeComputeAuthorityCensus {
public:
    RuntimeComputeAuthorityCensus()
        : census_(parse_compute_authority_live_selector(
              std::getenv("PROSPER_COMPUTE_AUTHORITY_HASH"),
              std::getenv("PROSPER_COMPUTE_AUTHORITY_BINDING"))) {
        const ComputeAuthorityLiveSelector& selector = census_.selector();
        if (!selector.requested) return;
        if (selector.valid) {
            std::fprintf(stderr,
                         "[compute-authority] PROSPER_COMPUTE_AUTHORITY_HASH accepted "
                         "producer=0x%016llx binding=%s%u "
                         "mode=exact-stable-hash shadow-only\n",
                         static_cast<unsigned long long>(selector.producer_hash),
                         selector.binding_requested ? "" : "any:",
                         selector.binding_requested ? selector.binding : 0u);
        } else {
            std::fprintf(stderr,
                         "[compute-authority] PROSPER_COMPUTE_AUTHORITY_HASH ignored "
                         "hash-reason=%s binding-reason=%s; selector fails closed\n",
                         compute_timing_selector_parse_error_name(selector.error),
                         compute_timing_selector_parse_error_name(selector.binding_error));
        }
    }

    ~RuntimeComputeAuthorityCensus() { report_summary(); }

    bool requested() const { return census_.selector().requested; }

    ComputeAuthorityLiveObservation observe_program(
            const prosper::gpu::ComputeItem& item, uint64_t program_hash) {
        if (!requested()) return {};
        std::lock_guard lock(mutex_);
        verify_submit_locked(item.submit_no, "dispatch");
        const ComputeAuthorityLiveObservation observation =
            census_.observe_program(program_hash);
        if (observation.first_match) {
            std::fprintf(stderr,
                         "[compute-authority] first-match producer=0x%016llx "
                         "code=0x%llx submit=%llu dispatch=%llu order=%llu seen=%llu\n",
                         static_cast<unsigned long long>(program_hash),
                         static_cast<unsigned long long>(item.code_addr),
                         static_cast<unsigned long long>(item.submit_no),
                         static_cast<unsigned long long>(item.dispatch_index),
                         static_cast<unsigned long long>(item.command_order),
                         static_cast<unsigned long long>(
                             census_.counters().programs_seen));
        }
        return observation;
    }

    void observe_compute_access(const prosper::gpu::ComputeItem& item,
                                uint32_t binding,
                                ShadowComputeAuthorityConsumerKind kind,
                                const ShadowComputeAuthorityRange& range,
                                const char* stage) {
        if (!requested()) return;
        std::lock_guard lock(mutex_);
        verify_submit_locked(item.submit_no, stage);
        const ShadowComputeAuthorityTransition transition = census_.observe(kind, range);
        record_detail_locked(stage, item.submit_no, item.command_order, binding,
                             range, transition);
    }

    void observe_compute_image_access(
            const prosper::gpu::ComputeItem& item,
            const ShadowComputeAuthorityRange& range,
            const ComputeAuthorityImageSourceFacts& facts) {
        if (!requested()) return;
        const ComputeAuthorityImageSourceDecision decision =
            classify_compute_authority_image_source(facts);
        if (!decision.observe) return;
        std::lock_guard lock(mutex_);
        verify_submit_locked(item.submit_no, "compute-image-input");
        const ShadowComputeAuthorityTransition transition = census_.observe(
            decision.consumer_kind(), range);
        record_detail_locked(decision.proven_gpu ? "compute-image-input-gpu" :
                                                   "compute-image-input-guest",
                             item.submit_no, item.command_order, facts.binding,
                             range, transition);
        record_image_source_detail_locked(item, facts, decision, transition);
    }

    void record_selected_storage_output(
            const prosper::gpu::ComputeItem& item, uint32_t binding,
            const ShadowComputeAuthorityRange& range, bool retained) {
        if (!requested()) return;
        std::lock_guard lock(mutex_);
        verify_submit_locked(item.submit_no, "storage-output");
        const ShadowComputeAuthorityTransition transition =
            census_.record_selected_storage_output(binding, range, retained);
        const bool selected_binding = !census_.selector().binding_requested ||
            binding == census_.selector().binding;
        record_detail_locked(!selected_binding ? "sibling-storage-output" :
                             retained ? "retained-storage-output" :
                                        "synchronous-storage-output",
                             item.submit_no, item.command_order, binding,
                             range, transition);
    }

    void observe_boundary(const prosper::gpu::ComputeAuthorityBoundary& boundary) {
        if (!requested()) return;
        std::lock_guard lock(mutex_);
        using BoundaryKind = prosper::gpu::ComputeAuthorityBoundaryKind;
        boundary_counts_[static_cast<size_t>(boundary.kind)] =
            shadow_compute_authority_increment(
                boundary_counts_[static_cast<size_t>(boundary.kind)]);
        if (boundary.kind == BoundaryKind::SubmitBegin) {
            submit_draw_probe_.begin_submit(boundary.submit_no);
            census_.begin_submit(boundary.submit_no);
            return;
        }
        verify_submit_locked(boundary.submit_no,
                             compute_authority_boundary_name(boundary.kind));
        const ShadowComputeAuthorityRange range = boundary.range_known
            ? ShadowComputeAuthorityRange::from(boundary.address, boundary.bytes)
            : ShadowComputeAuthorityRange::unknown();
        if (boundary.kind == BoundaryKind::DrawResource) {
            const ShadowComputeAuthorityDrawProbeAction action =
                draw_probe_.observe_resource(
                    boundary.submit_no, boundary.command_order, range);
            if (action == ShadowComputeAuthorityDrawProbeAction::OverlappingRange) {
                draw_probe_overlap_events_ = shadow_compute_authority_increment(
                    draw_probe_overlap_events_);
                if (draw_probe_overlap_events_ <= 16 ||
                    (draw_probe_overlap_events_ & (draw_probe_overlap_events_ - 1)) == 0) {
                    draw_probe_overlap_detail_lines_ = shadow_compute_authority_increment(
                        draw_probe_overlap_detail_lines_);
                    std::fprintf(stderr,
                                 "[compute-authority] draw-resource-overlap n=%llu "
                                 "submit=%llu order=%llu binding=%u class=%u "
                                 "range=0x%llx+%llu\n",
                                 static_cast<unsigned long long>(
                                     draw_probe_overlap_events_),
                                 static_cast<unsigned long long>(boundary.submit_no),
                                 static_cast<unsigned long long>(boundary.command_order),
                                 boundary.binding, boundary.resource_class,
                                 static_cast<unsigned long long>(range.address),
                                 static_cast<unsigned long long>(range.bytes));
                }
            }
            const uint64_t draw_ordinal = submit_draw_probe_.next_draw_ordinal();
            const ShadowComputeAuthoritySubmitDrawProbeAction submit_action =
                submit_draw_probe_.observe_resource(
                    boundary.submit_no, boundary.command_order, range);
            if (submit_action ==
                    ShadowComputeAuthoritySubmitDrawProbeAction::OverlappingRange) {
                submit_draw_probe_overlap_events_ = shadow_compute_authority_increment(
                    submit_draw_probe_overlap_events_);
                if (submit_draw_probe_overlap_events_ <= 16 ||
                    (submit_draw_probe_overlap_events_ &
                     (submit_draw_probe_overlap_events_ - 1)) == 0) {
                    submit_draw_probe_overlap_detail_lines_ =
                        shadow_compute_authority_increment(
                            submit_draw_probe_overlap_detail_lines_);
                    std::fprintf(stderr,
                                 "[compute-authority] submit-draw-resource-overlap n=%llu "
                                 "submit=%llu draw-ordinal=%llu order=%llu binding=%u class=%u "
                                 "range=0x%llx+%llu\n",
                                 static_cast<unsigned long long>(
                                     submit_draw_probe_overlap_events_),
                                 static_cast<unsigned long long>(boundary.submit_no),
                                 static_cast<unsigned long long>(draw_ordinal),
                                 static_cast<unsigned long long>(boundary.command_order),
                                 boundary.binding, boundary.resource_class,
                                 static_cast<unsigned long long>(range.address),
                                 static_cast<unsigned long long>(range.bytes));
                }
            }
            return;
        }
        if (boundary.kind == BoundaryKind::DrawResourceEnd) {
            (void)draw_probe_.complete(
                boundary.submit_no, boundary.command_order, boundary.draw_realized);
            (void)submit_draw_probe_.complete_draw(
                boundary.submit_no, boundary.command_order, boundary.draw_realized);
            return;
        }
        ShadowComputeAuthorityTransition transition;
        switch (boundary.kind) {
            case BoundaryKind::Draw: {
                const ShadowComputeAuthorityRange pending_range =
                    census_.pending_range();
                transition = census_.observe(
                    ShadowComputeAuthorityConsumerKind::Draw, range);
                if (transition.pending_before &&
                    transition.reason ==
                        ShadowComputeAuthorityReason::UnknownConsumerRange)
                    draw_probe_.arm(
                        boundary.submit_no, boundary.command_order, pending_range);
                if (transition.pending_before &&
                    transition.reason ==
                        ShadowComputeAuthorityReason::UnknownConsumerRange)
                    submit_draw_probe_.arm(
                        boundary.submit_no, boundary.command_order, pending_range);
                break;
            }
            case BoundaryKind::Dma:
                transition = census_.observe(
                    ShadowComputeAuthorityConsumerKind::Dma, range);
                break;
            case BoundaryKind::OrderedMemoryEffect:
                transition = census_.observe(
                    ShadowComputeAuthorityConsumerKind::OrderedMemoryEffect, range);
                break;
            case BoundaryKind::Capture:
                transition = census_.observe(
                    ShadowComputeAuthorityConsumerKind::Capture);
                break;
            case BoundaryKind::SubmitEnd:
                (void)submit_draw_probe_.end_submit(boundary.submit_no);
                transition = census_.end_submit();
                break;
            case BoundaryKind::Compute:
                transition = range.valid()
                    ? census_.observe(
                          ShadowComputeAuthorityConsumerKind::OrderedMemoryEffect, range)
                    : census_.observe(
                          ShadowComputeAuthorityConsumerKind::Unknown);
                break;
            case BoundaryKind::IndirectArgumentRead:
                transition = census_.observe(
                    ShadowComputeAuthorityConsumerKind::RawBuffer, range);
                break;
            case BoundaryKind::DrawResource:
            case BoundaryKind::DrawResourceEnd:
            case BoundaryKind::SubmitBegin:
                return;
        }
        record_detail_locked(compute_authority_boundary_name(boundary.kind),
                             boundary.submit_no, boundary.command_order, UINT32_MAX,
                             range, transition);
    }

    void report_summary() {
        if (!requested()) return;
        std::lock_guard lock(mutex_);
        if (!census_.claim_summary()) return;
        using BoundaryKind = prosper::gpu::ComputeAuthorityBoundaryKind;
        const ComputeAuthorityLiveSelector& selector = census_.selector();
        const ComputeAuthorityLiveCounters& c = census_.counters();
        const ShadowComputeAuthorityCounters& a = c.authority;
        const char* verdict = !selector.valid ? "INVALID-selector-not-armed" :
            c.programs_matched == 0 ? "INVALID-zero-matches" :
            c.retained_storage_outputs == 0 || a.admitted_results == 0
                ? "INVALID-zero-authority-lever" :
            census_.active_submit() ? "INVALID-unfinished-submit" :
            !submit_draw_probe_.apparatus_valid()
                ? "INVALID-full-submit-draw-probe" :
            !c.apparatus_valid ? "INVALID-apparatus" :
            c.pending_after_submit_end != 0 ? "INVALID-pending-after-submit" : "matched";
        std::fprintf(stderr,
                     "[compute-authority] summary producer=0x%016llx reason=%s "
                     "binding=%s%u binding-reason=%s "
                     "seen=%llu matched=%llu submits=%llu/%llu interrupted=%llu "
                     "outside-submit=%llu active=%u selected-outputs=%llu "
                     "filtered-outputs=%llu retained=%llu "
                     "synchronous=%llu pending-before-end=%llu pending-after-end=%llu "
                     "verdict=%s\n",
                     static_cast<unsigned long long>(selector.producer_hash),
                     compute_timing_selector_parse_error_name(selector.error),
                     selector.binding_requested ? "" : "any:",
                     selector.binding_requested ? selector.binding : 0u,
                     compute_timing_selector_parse_error_name(selector.binding_error),
                     static_cast<unsigned long long>(c.programs_seen),
                     static_cast<unsigned long long>(c.programs_matched),
                     static_cast<unsigned long long>(c.submits_completed),
                     static_cast<unsigned long long>(c.submits_started),
                     static_cast<unsigned long long>(c.interrupted_submits),
                     static_cast<unsigned long long>(c.observations_without_submit),
                     census_.active_submit() ? 1u : 0u,
                     static_cast<unsigned long long>(c.selected_storage_outputs),
                     static_cast<unsigned long long>(c.filtered_storage_outputs),
                     static_cast<unsigned long long>(c.retained_storage_outputs),
                     static_cast<unsigned long long>(c.synchronous_storage_outputs),
                     static_cast<unsigned long long>(c.pending_before_submit_end),
                     static_cast<unsigned long long>(c.pending_after_submit_end), verdict);
        std::fprintf(stderr,
                     "[compute-authority] summary results candidates=%llu admitted=%llu "
                     "replaced=%llu rejected=%llu observations=%llu gpu-keeps=%llu "
                     "unrelated-keeps=%llu materializations=%llu overlap=%llu "
                     "guest-image=%llu raw-buffer=%llu draw=%llu dma=%llu memory-effect=%llu "
                     "capture=%llu unknown=%llu submit-end=%llu unknown-range=%llu\n",
                     static_cast<unsigned long long>(a.result_candidates),
                     static_cast<unsigned long long>(a.admitted_results),
                     static_cast<unsigned long long>(a.replaced_results),
                     static_cast<unsigned long long>(a.rejected_results),
                     static_cast<unsigned long long>(a.consumer_observations),
                     static_cast<unsigned long long>(a.proven_gpu_keeps),
                     static_cast<unsigned long long>(a.unrelated_keeps),
                     static_cast<unsigned long long>(a.materializations),
                     static_cast<unsigned long long>(a.overlap_materializations),
                     static_cast<unsigned long long>(a.guest_image_materializations),
                     static_cast<unsigned long long>(a.raw_buffer_materializations),
                     static_cast<unsigned long long>(a.draw_materializations),
                     static_cast<unsigned long long>(a.dma_materializations),
                     static_cast<unsigned long long>(
                         a.ordered_memory_effect_materializations),
                     static_cast<unsigned long long>(a.capture_materializations),
                     static_cast<unsigned long long>(a.unknown_consumer_materializations),
                     static_cast<unsigned long long>(a.submit_end_materializations),
                     static_cast<unsigned long long>(a.unknown_range_materializations));
        std::fprintf(stderr,
                     "[compute-authority] summary boundaries begin=%llu draw=%llu "
                     "draw-resource=%llu draw-resource-end=%llu dma=%llu "
                     "memory-effect=%llu capture=%llu end=%llu compute=%llu "
                     "indirect-argument-read=%llu "
                     "detail-events=%llu\n",
                     static_cast<unsigned long long>(boundary_counts_[
                         static_cast<size_t>(BoundaryKind::SubmitBegin)]),
                     static_cast<unsigned long long>(boundary_counts_[
                         static_cast<size_t>(BoundaryKind::Draw)]),
                     static_cast<unsigned long long>(boundary_counts_[
                         static_cast<size_t>(BoundaryKind::DrawResource)]),
                     static_cast<unsigned long long>(boundary_counts_[
                         static_cast<size_t>(BoundaryKind::DrawResourceEnd)]),
                     static_cast<unsigned long long>(boundary_counts_[
                         static_cast<size_t>(BoundaryKind::Dma)]),
                     static_cast<unsigned long long>(boundary_counts_[
                         static_cast<size_t>(BoundaryKind::OrderedMemoryEffect)]),
                     static_cast<unsigned long long>(boundary_counts_[
                         static_cast<size_t>(BoundaryKind::Capture)]),
                     static_cast<unsigned long long>(boundary_counts_[
                         static_cast<size_t>(BoundaryKind::SubmitEnd)]),
                     static_cast<unsigned long long>(boundary_counts_[
                         static_cast<size_t>(BoundaryKind::Compute)]),
                     static_cast<unsigned long long>(boundary_counts_[
                         static_cast<size_t>(BoundaryKind::IndirectArgumentRead)]),
                     static_cast<unsigned long long>(detail_events_));
        const ShadowComputeAuthorityDrawProbeCounters& draw_probe =
            draw_probe_.counters();
        std::fprintf(stderr,
                     "[compute-authority] summary draw-probe armed=%llu completed=%llu "
                     "with-overlap=%llu without-overlap=%llu unrealized=%llu "
                     "resources=%llu overlaps=%llu unrelated=%llu invalid=%llu "
                     "superseded=%llu active=%u detail-lines=%llu\n",
                     static_cast<unsigned long long>(draw_probe.armed),
                     static_cast<unsigned long long>(draw_probe.completed),
                     static_cast<unsigned long long>(
                         draw_probe.completed_with_overlap),
                     static_cast<unsigned long long>(
                         draw_probe.completed_without_overlap),
                     static_cast<unsigned long long>(draw_probe.unrealized),
                     static_cast<unsigned long long>(
                         draw_probe.resource_observations),
                     static_cast<unsigned long long>(draw_probe.overlapping_ranges),
                     static_cast<unsigned long long>(draw_probe.unrelated_ranges),
                     static_cast<unsigned long long>(draw_probe.invalid_ranges),
                     static_cast<unsigned long long>(draw_probe.superseded),
                     draw_probe_.active() ? 1u : 0u,
                     static_cast<unsigned long long>(
                         draw_probe_overlap_detail_lines_));
        const ShadowComputeAuthoritySubmitDrawProbeCounters& submit_draw_probe =
            submit_draw_probe_.counters();
        std::fprintf(stderr,
                     "[compute-authority] summary submit-draw-probe armed=%llu "
                     "epochs=%llu with-overlap=%llu without-overlap=%llu "
                     "draws=%llu later-draws=%llu realized=%llu unrealized=%llu "
                     "resources=%llu overlaps=%llu unrealized-resources=%llu "
                     "unrealized-overlaps=%llu first-overlaps=%llu later-overlaps=%llu "
                     "unrelated=%llu invalid=%llu superseded=%llu interrupted=%llu "
                     "active=%u detail-lines=%llu\n",
                     static_cast<unsigned long long>(submit_draw_probe.armed),
                     static_cast<unsigned long long>(
                         submit_draw_probe.epochs_completed),
                     static_cast<unsigned long long>(
                         submit_draw_probe.epochs_with_overlap),
                     static_cast<unsigned long long>(
                         submit_draw_probe.epochs_without_overlap),
                     static_cast<unsigned long long>(
                         submit_draw_probe.draws_completed),
                     static_cast<unsigned long long>(
                         submit_draw_probe.later_draws_completed),
                     static_cast<unsigned long long>(
                         submit_draw_probe.realized_draws),
                     static_cast<unsigned long long>(
                         submit_draw_probe.unrealized_draws),
                     static_cast<unsigned long long>(
                         submit_draw_probe.resource_observations),
                     static_cast<unsigned long long>(
                         submit_draw_probe.overlapping_ranges),
                     static_cast<unsigned long long>(
                         submit_draw_probe.unrealized_resource_observations),
                     static_cast<unsigned long long>(
                         submit_draw_probe.unrealized_overlapping_ranges),
                     static_cast<unsigned long long>(
                         submit_draw_probe.first_draw_overlapping_ranges),
                     static_cast<unsigned long long>(
                         submit_draw_probe.later_draw_overlapping_ranges),
                     static_cast<unsigned long long>(
                         submit_draw_probe.unrelated_ranges),
                     static_cast<unsigned long long>(
                         submit_draw_probe.invalid_ranges),
                     static_cast<unsigned long long>(
                         submit_draw_probe.superseded),
                     static_cast<unsigned long long>(
                         submit_draw_probe.interrupted),
                     submit_draw_probe_.active() ? 1u : 0u,
                     static_cast<unsigned long long>(
                         submit_draw_probe_overlap_detail_lines_));
        std::fprintf(stderr,
                     "[compute-authority] summary image-sources selected-events=%llu "
                     "aliases=%llu direct-borrow=%llu owner-borrow=%llu "
                     "direct-persistent=%llu owner-persistent=%llu "
                     "direct-upload-skipped=%llu owner-upload-skipped=%llu "
                     "same-image=%llu same-view=%llu gpu=%llu guest=%llu detail-lines=%llu\n",
                     static_cast<unsigned long long>(image_sources_.observations),
                     static_cast<unsigned long long>(image_sources_.aliases),
                     static_cast<unsigned long long>(
                         image_sources_.direct_transfer_borrows),
                     static_cast<unsigned long long>(
                         image_sources_.owner_transfer_borrows),
                     static_cast<unsigned long long>(image_sources_.direct_persistent),
                     static_cast<unsigned long long>(image_sources_.owner_persistent),
                     static_cast<unsigned long long>(image_sources_.direct_upload_skips),
                     static_cast<unsigned long long>(image_sources_.owner_upload_skips),
                     static_cast<unsigned long long>(image_sources_.same_images),
                     static_cast<unsigned long long>(image_sources_.same_views),
                     static_cast<unsigned long long>(image_sources_.proven_gpu),
                     static_cast<unsigned long long>(image_sources_.guest),
                     static_cast<unsigned long long>(image_source_detail_lines_));
    }

private:
    void verify_submit_locked(uint64_t submit_no, const char* stage) {
        if (!census_.active_submit() || census_.submit_no() == submit_no) return;
        census_.invalidate_apparatus(true);
        if (!submit_mismatch_reported_) {
            submit_mismatch_reported_ = true;
            std::fprintf(stderr,
                         "[compute-authority] apparatus-invalid stage=%s active-submit=%llu "
                         "observed-submit=%llu; pending authority closed as unknown\n",
                         stage,
                         static_cast<unsigned long long>(census_.submit_no()),
                         static_cast<unsigned long long>(submit_no));
        }
    }

    void record_detail_locked(const char* stage, uint64_t submit_no,
                              uint64_t command_order, uint32_t binding,
                              const ShadowComputeAuthorityRange& range,
                              const ShadowComputeAuthorityTransition& transition) {
        if (!transition.pending_before && !transition.pending_after &&
            transition.action == ShadowComputeAuthorityAction::NoPendingResult)
            return;
        detail_events_ = shadow_compute_authority_increment(detail_events_);
        if (detail_events_ > 16 && (detail_events_ & (detail_events_ - 1)) != 0) return;
        std::fprintf(stderr,
                     "[compute-authority] detail n=%llu stage=%s submit=%llu order=%llu "
                     "binding=%s%u range=%s0x%llx+%llu action=%s reason=%s pending=%u->%u\n",
                     static_cast<unsigned long long>(detail_events_), stage,
                     static_cast<unsigned long long>(submit_no),
                     static_cast<unsigned long long>(command_order),
                     binding == UINT32_MAX ? "-" : "",
                     binding == UINT32_MAX ? 0u : binding,
                     range.valid() ? "" : "unknown:",
                     static_cast<unsigned long long>(range.address),
                     static_cast<unsigned long long>(range.bytes),
                     compute_authority_action_name(transition.action),
                     compute_authority_reason_name(transition.reason),
                     transition.pending_before ? 1u : 0u,
                     transition.pending_after ? 1u : 0u);
    }

    void record_image_source_detail_locked(
            const prosper::gpu::ComputeItem& item,
            const ComputeAuthorityImageSourceFacts& facts,
            const ComputeAuthorityImageSourceDecision& decision,
            const ShadowComputeAuthorityTransition& transition) {
        if (!transition.pending_before && !transition.pending_after &&
            transition.action == ShadowComputeAuthorityAction::NoPendingResult)
            return;
        record_compute_authority_image_source(image_sources_, facts, decision);
        const uint64_t n = image_sources_.observations;
        if (n > 16 && (n & (n - 1)) != 0) return;
        image_source_detail_lines_ = shadow_compute_authority_increment(
            image_source_detail_lines_);
        std::fprintf(stderr,
                     "[compute-authority] image-source n=%llu submit=%llu order=%llu "
                     "binding=%u alias=%u owner-binding=%u "
                     "direct-borrow=%u owner-borrow=%u "
                     "direct-persistent=%u owner-persistent=%u "
                     "direct-upload-skipped=%u owner-upload-skipped=%u "
                     "same-image=%u same-view=%u class=%s\n",
                     static_cast<unsigned long long>(n),
                     static_cast<unsigned long long>(item.submit_no),
                     static_cast<unsigned long long>(item.command_order),
                     facts.binding, facts.alias ? 1u : 0u, facts.owner_binding,
                     facts.direct_transfer_borrowed ? 1u : 0u,
                     facts.owner_transfer_borrowed ? 1u : 0u,
                     facts.direct_persistent ? 1u : 0u,
                     facts.owner_persistent ? 1u : 0u,
                     facts.direct_upload_skipped ? 1u : 0u,
                     facts.owner_upload_skipped ? 1u : 0u,
                     facts.same_image ? 1u : 0u, facts.same_view ? 1u : 0u,
                     decision.proven_gpu ? "gpu" : "guest");
    }

    ComputeAuthorityLiveCensus census_;
    std::array<uint64_t,
               static_cast<size_t>(
                   prosper::gpu::ComputeAuthorityBoundaryKind::IndirectArgumentRead) + 1>
        boundary_counts_{};
    ShadowComputeAuthorityDrawProbe draw_probe_;
    ShadowComputeAuthoritySubmitDrawProbe submit_draw_probe_;
    ComputeAuthorityImageSourceCounters image_sources_{};
    uint64_t detail_events_ = 0;
    uint64_t draw_probe_overlap_events_ = 0;
    uint64_t draw_probe_overlap_detail_lines_ = 0;
    uint64_t submit_draw_probe_overlap_events_ = 0;
    uint64_t submit_draw_probe_overlap_detail_lines_ = 0;
    uint64_t image_source_detail_lines_ = 0;
    bool submit_mismatch_reported_ = false;
    std::mutex mutex_;
};

RuntimeComputeAuthorityCensus& runtime_compute_authority_census() {
    static RuntimeComputeAuthorityCensus census;
    return census;
}

void maybe_dump_traced_compute_spirv(const prosper::gpu::ComputeItem& item, bool trace) {
    const char* path = std::getenv("PROSPER_COMPUTELOG_SPIRV");
    if (!trace || !path || !*path || item.spirv.empty()) return;
    uint64_t module_hash = 1469598103934665603ull;
    for (uint32_t word : item.spirv) {
        module_hash ^= word;
        module_hash *= 1099511628211ull;
    }
    static std::mutex mutex;
    static std::unordered_set<uint64_t> dumped;
    std::lock_guard lock(mutex);
    if (dumped.contains(module_hash)) return;
    FILE* file = std::fopen(path, "wb");
    const size_t bytes = item.spirv.size() * sizeof(uint32_t);
    const bool ok = file && std::fwrite(item.spirv.data(), 1, bytes, file) == bytes;
    if (file) std::fclose(file);
    if (ok) dumped.insert(module_hash);
    std::fprintf(stderr,
                 "[compute]   traced SPIR-V program=0x%llx module=%016llx words=%zu "
                 "path=%s result=%s\n",
                 static_cast<unsigned long long>(item.code_addr),
                 static_cast<unsigned long long>(module_hash), item.spirv.size(), path,
                 ok ? "written" : "failed");
}

std::optional<bool> execute_cpu_broadcast_fill(const prosper::gpu::ComputeItem& item) {
    using namespace prosper::gpu;
    if (!item.resources || item.user_sgprs.size() != 12 || !item.recompile_config_available ||
        !item.recompile_config.tgid_x_en || item.recompile_config.tgid_y_en ||
        item.recompile_config.tgid_z_en || item.recompile_config.tidig_comp_cnt != 0 ||
        item.recompile_config.local_x != 64 || item.recompile_config.local_y != 1 ||
        item.recompile_config.local_z != 1 ||
        item.launch.local_x != 64 || item.launch.local_y != 1 || item.launch.local_z != 1 ||
        !item.launch.groups_x || item.launch.groups_y != 1 || item.launch.groups_z != 1 ||
        item.launch.threads_y != 1 || item.launch.threads_z != 1)
        return std::nullopt;

    // SMEM realization may retain several snapshots of one descriptor. Use each instruction's
    // actual resource, not the generic SGPR-8 binding (which need not contain captured bytes).
    const auto* count_resource = item.resources->by_fetch_pc(3);
    const auto* mask_resource = item.resources->by_fetch_pc(8);
    const auto* source = item.resources->by_fetch_pc(12);
    const auto* target = item.resources->by_fetch_pc(15);
    auto scalar_shape = [](const ShaderResource* r) {
        return r && !r->table_index_count && r->cls == ResourceClass::ConstantBuffer && r->format == DataFormat::Float32 &&
            r->num_components == 4 && r->stride == 16;
    };
    auto uint_shape = [](const ShaderResource* r, uint32_t sgpr) {
        return r && !r->table_index_count && r->cls == ResourceClass::ConstantBuffer && r->format == DataFormat::Uint32 &&
            r->num_components == 1 && r->stride == 4 && r->sgpr_base == sgpr;
    };
    if (!scalar_shape(count_resource) || !scalar_shape(mask_resource) ||
        !uint_shape(source, 0) || !uint_shape(target, 4))
        return std::nullopt;
    auto raw_shape = [&](const ShaderResource& r, uint32_t sgpr, bool typed) {
        const uint32_t* v = item.user_sgprs.data() + sgpr;
        const uint64_t base = v[0] | (static_cast<uint64_t>(v[1] & 0xffffu) << 32);
        const uint32_t stride = (v[1] >> 16) & 0x3fffu;
        const uint64_t size = static_cast<uint64_t>(v[2]) * stride;
        DataFormat format = DataFormat::Unknown;
        uint32_t components = 0;
        rdna2_buffer_format((v[3] >> 12) & 0x7fu, &format, &components);
        // Normalization drops addressing controls. Prove a linear V# from the actual user SGPRs;
        // a typed load also needs X=select-X, whereas SMEM consumes raw bytes regardless of DST_SEL.
        return !(v[1] & 0xc0000000u) && !(v[3] & 0xfff80000u) &&
            base == r.gpu_addr && stride == r.stride && size == r.size &&
            (!typed || ((v[3] & 7u) == 4u && format == r.format && components == r.num_components));
    };
    if (!raw_shape(*source, 0, true) || !raw_shape(*target, 4, true) ||
        !raw_shape(*count_resource, 8, false) || !raw_shape(*mask_resource, 8, false))
        return std::nullopt;
    auto read_pointer = [](const ShaderResource& r, uint32_t offset) -> const uint8_t* {
        const uint32_t required = offset + sizeof(uint32_t);
        if (r.size < required) return nullptr;
        if (r.host_data)
            return r.host_data_size >= required ? r.host_data + offset : nullptr;
        if (!r.gpu_addr || r.gpu_addr > UINT64_MAX - required ||
            !guest_readable(r.gpu_addr, required)) return nullptr;
        return reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(r.gpu_addr)) + offset;
    };
    const uint8_t* count_ptr = read_pointer(*count_resource, 0);
    const uint8_t* mask_ptr = read_pointer(*mask_resource, 4);
    const uint8_t* source_ptr = read_pointer(*source, 0);
    if (!count_ptr || !mask_ptr || !source_ptr) return std::nullopt;
    uint32_t count = 0, mask = 0, value = 0;
    std::memcpy(&count, count_ptr, sizeof(count));
    std::memcpy(&mask, mask_ptr, sizeof(mask));
    std::memcpy(&value, source_ptr, sizeof(value));
    if (mask != 0 || count == 0) return std::nullopt;
    const uint64_t launched = static_cast<uint64_t>(item.launch.groups_x) * 64u;
    if (launched > UINT32_MAX) return std::nullopt;
    if ((item.recompile_config.exact_thread_extent &&
         (!item.launch.threads_x || item.recompile_config.threads_x != item.launch.threads_x ||
          item.recompile_config.threads_y != 1 || item.recompile_config.threads_z != 1)) ||
        (!item.recompile_config.exact_thread_extent && item.launch.threads_x &&
         item.launch.threads_x != launched))
        return std::nullopt;
    const uint64_t threads = item.recompile_config.exact_thread_extent
        ? std::min<uint64_t>(item.launch.threads_x, launched) : launched;
    const uint64_t records = std::min<uint64_t>(count, threads);
    const uint64_t bytes = records * sizeof(uint32_t);
    if (!bytes || bytes > target->size || bytes > SIZE_MAX ||
        !target->gpu_addr || target->gpu_addr > UINT64_MAX - bytes)
        return std::nullopt;
    uint8_t* destination = nullptr;
    if (target->host_data) {
        if (target->host_data_size < bytes) return std::nullopt;
        destination = target->host_data;
    } else if (bytes <= UINT32_MAX && guest_writable(target->gpu_addr, static_cast<uint32_t>(bytes))) {
        destination = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(target->gpu_addr));
    }
    if (!destination) return std::nullopt;
    auto overlaps = [](uint64_t a, uint64_t n, uint64_t b, uint64_t m) {
        if (!a || !b || !n || !m) return false;
        return a <= b ? b - a < n : a - b < m;
    };
    // Readonly inputs may alias each other (a fill value often lives beside count/mask). A source
    // aliasing the destination would be a different operation, even if all current bytes are zero.
    const ShaderResource* reads[] = {count_resource, mask_resource, source};
    const uint8_t* pointers[] = {count_ptr, mask_ptr, source_ptr};
    const uint32_t offsets[] = {0, 4, 0};
    for (size_t n = 0; n < 3; ++n) {
        if ((reads[n]->gpu_addr &&
             (reads[n]->gpu_addr > UINT64_MAX - offsets[n] ||
              overlaps(target->gpu_addr, bytes, reads[n]->gpu_addr + offsets[n], 4))) ||
            overlaps(reinterpret_cast<uintptr_t>(destination), bytes,
                     reinterpret_cast<uintptr_t>(pointers[n]), 4))
            return std::nullopt;
    }

    notify_compute_authority_boundary({ComputeAuthorityBoundaryKind::Compute,
        item.submit_no, item.command_order, target->gpu_addr, bytes, true});
    // This fill runs now, on the CPU: the draws before it that read the bytes in place come first.
    prosper::gpu::retire_work_that_uses(reinterpret_cast<uintptr_t>(destination), bytes,
                                        prosper::gpu::RetireReason::ComputeFill);
    prosper::host::guest_write_watch_notify_host_overwrite(reinterpret_cast<uintptr_t>(destination),
                                                           static_cast<size_t>(bytes));
    if (!value) {
        std::memset(destination, 0, static_cast<size_t>(bytes));
    } else {
        for (size_t offset = 0; offset < bytes; offset += sizeof(value))
            std::memcpy(destination + offset, &value, sizeof(value));
    }
    // This writes logical contents, including a zero-to-zero HTILE clear. Byte equality must not
    // suppress invalidation of renderer-owned depth written earlier in the same present.
    const char* previous_origin = guest_gpu_write_origin();
    set_guest_gpu_write_origin("compute-writeback(cpu-broadcast)");
    notify_output_write(target, destination, bytes);
    set_guest_gpu_write_origin(previous_origin);
    if (!target->host_data && writer_provenance_enabled())
        record_guest_write(GuestWriterKind::ComputeBuffer, target->gpu_addr, bytes,
                           item.submit_no, item.dispatch_index, item.command_order, item.code_addr);
    g_cpu_fill_dispatches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// Shared semantic proof survives CPU permission refusal, but carries no memory authority.
struct KnownFillProof {
    const prosper::gpu::ShaderResource* resource = nullptr;
    uint64_t written_bytes = 0;
    std::array<uint32_t, 4> pattern{};

    bool matches(const BoundBuffer& buffer) const {
        const auto* r = buffer.resource;
        return resource && r && buffer.writable && !buffer.atomic_image &&
            buffer.alias_of == SIZE_MAX && !buffer.output_conflict &&
            !resource->table_index_count && !r->table_index_count &&
            r->binding == resource->binding && r->sgpr_base == resource->sgpr_base &&
            r->cls == resource->cls && r->format == resource->format &&
            r->num_components == resource->num_components && r->stride == resource->stride &&
            r->gpu_addr == resource->gpu_addr && r->size == resource->size &&
            r->host_data == resource->host_data && r->host_data_size == resource->host_data_size &&
            r->host_data_prefix_bytes == resource->host_data_prefix_bytes &&
            buffer.bytes == r->size && buffer.guest_bytes == r->size;
    }
    bool full_direct(const BoundBuffer& buffer) const {
        return matches(buffer) && !resource->host_data && !resource->host_data_prefix_bytes &&
            resource->gpu_addr >= 0x1000 &&
            resource->gpu_addr <= UINT64_MAX - resource->size && written_bytes == resource->size &&
            buffer.persistent && !buffer.cache_key.host_data &&
            buffer.cache_key.materialization.semantic == prosper::gpu::StorageBufferTailSemantic::None &&
            buffer.cache_key.materialization.logical_bytes == written_bytes &&
            buffer.cache_key.materialization.binding_bytes == written_bytes;
    }
};

std::optional<bool> execute_cpu_fast_path(const prosper::gpu::ComputeItem& item,
                                        KnownFillProof* known_fill = nullptr) {
    using prosper::gpu::ComputeCpuFastPath;
    using prosper::gpu::ResourceClass;
    static const bool census = std::getenv("PROSPER_COMPUTE_FAST_PATH_CENSUS") != nullptr;
    const auto report = [&](const char* reason) {
        if (census && prosper::perf::interactive_performance_capture().detailed_timing_active())
            std::fprintf(stderr,
                         "[compute-fast-path] submit=%llu dispatch=%llu order=%llu code=0x%llx "
                         "kind=%u reason=%s\n",
                         (unsigned long long)item.submit_no, (unsigned long long)item.dispatch_index,
                         (unsigned long long)item.command_order, (unsigned long long)item.code_addr,
                         static_cast<unsigned>(item.cpu_fast_path), reason);
    };
    const auto decline = [&](const char* reason) -> std::optional<bool> {
        report(reason);
        return std::nullopt;
    };
    if (item.cpu_fast_path == ComputeCpuFastPath::None) return decline("unclassified");
    if (item.cpu_fast_path == ComputeCpuFastPath::BroadcastBufferU32)
        return execute_cpu_broadcast_fill(item);
    if (item.cpu_fast_path != ComputeCpuFastPath::FillSgprUvec4 ||
        !item.resources || item.resources->resources.size() != 1 ||
        item.user_sgprs.size() != 8 || !item.recompile_config_available ||
        !item.recompile_config.tgid_x_en || item.recompile_config.tgid_y_en ||
        item.recompile_config.tgid_z_en ||
        item.launch.local_x != 64 || item.launch.local_y != 1 || item.launch.local_z != 1 ||
        !item.launch.groups_x || item.launch.groups_y != 1 || item.launch.groups_z != 1 ||
        item.launch.threads_y != 1 || item.launch.threads_z != 1)
        return decline("launch-or-config");

    const prosper::gpu::ShaderResource* resource = item.resources->by_binding(2);
    // The matched MUBUF instruction uses idxen with the direct V# in s[0:3]. Its element address and
    // store conversion therefore still depend on the live descriptor: only the observed 16-byte,
    // four-dword contract is equivalent to the raw record writes below. Similar shaders bound to a
    // different descriptor must retain the normal translator/backend semantics.
    if (!resource || !resource->size || resource->cls != ResourceClass::ConstantBuffer ||
        resource->sgpr_base != 0 || item.resources->by_sgpr_base(0) != resource ||
        resource->stride != 16 ||
        resource->num_components != 4 ||
        prosper::gpu::data_format_bytes(resource->format) != sizeof(uint32_t))
        return decline("descriptor");

    const uint64_t dispatched_records =
        static_cast<uint64_t>(item.launch.groups_x) * item.launch.local_x;
    const uint64_t records = item.launch.threads_x
        ? std::min<uint64_t>(item.launch.threads_x, dispatched_records)
        : dispatched_records;
    if (!records || records > UINT64_MAX / 16u) return decline("record-count");
    const uint64_t written_bytes = records * 16u;
    if (written_bytes > resource->size || written_bytes > SIZE_MAX) return decline("extent");

    // Match the actually emitted launch before carrying a semantic proof into Vulkan.
    // Native 32-bit formats preserve the four stored dwords without numeric conversion.
    const auto& config = item.recompile_config;
    const bool emitted_extent_matches = config.user_sgprs.size() == item.user_sgprs.size() &&
        config.local_x == item.launch.local_x &&
        config.local_y == item.launch.local_y && config.local_z == item.launch.local_z &&
        (config.exact_thread_extent
            ? item.launch.threads_x && config.threads_x == item.launch.threads_x &&
              config.threads_y == 1 && config.threads_z == 1
            : !item.launch.threads_x || item.launch.threads_x == dispatched_records);
    const bool exact_words = resource->format == prosper::gpu::DataFormat::Uint32 ||
        resource->format == prosper::gpu::DataFormat::Sint32 ||
        resource->format == prosper::gpu::DataFormat::Float32;
    if (known_fill && emitted_extent_matches && exact_words && !resource->table_index_count)
        *known_fill = {resource, written_bytes,
            {item.user_sgprs[4], item.user_sgprs[5], item.user_sgprs[6], item.user_sgprs[7]}};

    // Pair host-write preparation with completion on every admitted CPU fill.
    struct PreparedHostWrite {
        uint64_t address = 0;
        uint64_t bytes = 0;
        ~PreparedHostWrite() {
            if (address)
                prosper::host::guest_write_watch_notify_host_write_done(address, bytes);
        }
    } prepared;
    uint8_t* destination = nullptr;
    if (resource->host_data && resource->host_data_size >= written_bytes) {
        destination = resource->host_data;
    } else if (resource->gpu_addr >= 0x1000 && written_bytes <= UINT32_MAX &&
               resource->gpu_addr <= UINT64_MAX - written_bytes) {
        if (prosper::gpu::guest_writable(resource->gpu_addr, static_cast<uint32_t>(written_bytes)))
            destination = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(resource->gpu_addr));
    }
    if (!destination) return decline("destination-not-writable");

    // The CPU shortcut bypasses execute_item's reflected-resource census entirely. Publish its
    // exact write boundary before touching bytes so pending storage authority cannot survive an
    // overlapping fast fill. With the diagnostic unarmed this is the same single atomic check as
    // other executor boundaries; no hashing, lock, or callback copy occurs.
    const bool authority_range_known = resource->gpu_addr != 0 && written_bytes != 0 &&
        resource->gpu_addr <= UINT64_MAX - (written_bytes - 1);
    prosper::gpu::notify_compute_authority_boundary({
        prosper::gpu::ComputeAuthorityBoundaryKind::Compute,
        item.submit_no, item.command_order, resource->gpu_addr, written_bytes,
        authority_range_known});

    prepared.address = reinterpret_cast<uintptr_t>(destination);
    prepared.bytes = written_bytes;
    // This fill runs now, on the CPU: the draws before it that read the bytes in place come first.
    prosper::gpu::retire_work_that_uses(prepared.address, prepared.bytes,
                                        prosper::gpu::RetireReason::ComputeFill);
    prosper::host::guest_write_watch_notify_host_overwrite(prepared.address, prepared.bytes);
    const uint32_t pattern[4] = {
        item.user_sgprs[4], item.user_sgprs[5], item.user_sgprs[6], item.user_sgprs[7]};
    const bool zero_fill = !(pattern[0] | pattern[1] | pattern[2] | pattern[3]);
    if (zero_fill) {
        std::memset(destination, 0, static_cast<size_t>(written_bytes));
    } else if (records <= 4) {
        for (uint64_t record = 0; record < records; ++record)
            std::memcpy(destination + record * sizeof(pattern), pattern, sizeof(pattern));
    } else {
        alignas(64) uint8_t chunk[4096];
        for (size_t i = 0; i < sizeof(chunk); i += sizeof(pattern))
            std::memcpy(chunk + i, pattern, sizeof(pattern));
        size_t offset = 0;
        const size_t total_bytes = static_cast<size_t>(written_bytes);
        while (offset + sizeof(chunk) <= total_bytes) {
            std::memcpy(destination + offset, chunk, sizeof(chunk));
            offset += sizeof(chunk);
        }
        if (offset < total_bytes)
            std::memcpy(destination + offset, chunk, total_bytes - offset);
    }
    // Match the Vulkan path's conservative invalidation contract: padding beyond the exact launch
    // remains untouched, but every alias of the declared resource must be considered stale.
    if (resource->gpu_addr) {
        prosper::gpu::set_guest_gpu_write_origin("compute-writeback(cpu-fill)");
        if (resource->gpu_addr)
            prosper::gpu::notify_guest_gpu_write(resource->gpu_addr, resource->size);
        // Hosted storage can be bounded by the launch rather than the declared descriptor size.
        if (reinterpret_cast<uintptr_t>(destination) != resource->gpu_addr)
            prosper::gpu::notify_guest_gpu_write(
                reinterpret_cast<uintptr_t>(destination), written_bytes);
        prosper::gpu::set_guest_gpu_write_origin(nullptr);
    }
    if (!resource->host_data && prosper::gpu::writer_provenance_enabled())
        prosper::gpu::record_guest_write(
            prosper::gpu::GuestWriterKind::ComputeBuffer,
            resource->gpu_addr, resource->size, item.submit_no, item.dispatch_index,
            item.command_order, item.code_addr);
    g_cpu_fill_dispatches.fetch_add(1, std::memory_order_relaxed);
    if (trace_compute_item(item))
        std::fprintf(stderr,
                     "[compute] CPU fill program 0x%llx records=%llu bytes=%llu\n",
                     static_cast<unsigned long long>(item.code_addr),
                     static_cast<unsigned long long>(records),
                     static_cast<unsigned long long>(written_bytes));
    report("executed");
    return true;
}

// Name the reason a dispatch was refused.
//
// Every `return false` below used to be silent, trace-gated, or logged without saying which
// dispatch it belonged to. Downstream, the executor records the refusal as
// `RealizationFailureReason::Unknown` (gpu_executor.cpp) — and only when a capture trace is
// active, so on a default run a refused dispatch left no record whatsoever.
//
// On GTA V's gameplay submit that is 59 of 196 realization failures, and each one clears
// `producer_epoch_ok`, which the next `ParserStall` latches into `indirect_dependencies_ok` for
// the rest of the submit, failing every later indirect draw and dispatch untried (128 more). The
// dominant failure mode behind a black frame was unattributable by construction.
//
// The line carries a running count so the rate limit cannot be mistaken for the rate — the trap
// that made `[compute] skip unsupported program` read as a 15-program census when 16 of 20 of those
// programs recompile cleanly. On the run that motivated this, the count is what exposed a decline
// firing 128+ times that the one-line-per-program diagnostic showed once.
void report_compute_decline(const prosper::gpu::ComputeItem& item, const char* reason) {
    struct DeclineKey {
        uint64_t program;
        // String literals only. Compared by pointer, not by content: the key exists to bound log
        // volume, and if a compiler declines to pool two equal literals the effect is a split
        // counter, never a suppressed line or a wrong reason.
        const char* reason;
        bool operator<(const DeclineKey& other) const {
            // `std::less`, not raw `<`: relational comparison of pointers into different objects is
            // unspecified, and these literals are unrelated objects. `std::less` is required to be a
            // total order over any pointers of the same type, which is exactly what a map key needs.
            return program != other.program ? program < other.program
                                            : std::less<const char*>{}(reason, other.reason);
        }
    };
    prosper::gpu::set_compute_decline_reason(reason);   // the executor's dump reads it (#4808)
    static std::mutex mutex;
    static std::map<DeclineKey, uint64_t> counts;
    uint64_t count = 0;
    {
        std::lock_guard lock(mutex);
        count = ++counts[{item.code_addr, reason}];
    }
    // First 8 of each (program, reason), then every 64th. Both ends of the distribution stay visible
    // without a long submit drowning the log.
    if (count > 8 && count % 64 != 0) return;
    std::fprintf(stderr,
                 "[compute-decline] program=0x%llx reason=%s count=%llu submit=%llu "
                 "dispatch=%llu order=%llu groups=%ux%ux%u\n",
                 static_cast<unsigned long long>(item.code_addr), reason,
                 static_cast<unsigned long long>(count),
                 static_cast<unsigned long long>(item.submit_no),
                 static_cast<unsigned long long>(item.dispatch_index),
                 static_cast<unsigned long long>(item.command_order),
                 item.launch.groups_x, item.launch.groups_y, item.launch.groups_z);
}

// PROSPER_COMPUTE_SKIP_PROGRAM=0xADDR[,0xADDR...] — decline the named compute programs.
//
// A bisection instrument, not a workaround, and it is deliberately impossible to enable by accident:
// unset it and nothing changes. It exists because a single dispatch can take down everything after
// it — a GPU hang costs the whole process its compute backend, and a wrong write corrupts every
// consumer downstream — so "which dispatch is responsible?" is a question worth being able to ask
// directly instead of by rebuilding.
//
// The skip reports itself through the ordinary decline census, so a run made with it set can never
// be mistaken for a default run when the log is read later.
//
// Two limits a reader of the result has to know, because neither is visible in the output:
//   * A skip IS a decline. It clears `producer_epoch_ok` exactly as a real refusal does, which the
//     next ParserStall latches into `indirect_dependencies_ok` for the rest of the submit. What you
//     get is therefore not "the frame minus that dispatch" -- it is that frame minus the dispatch
//     minus every indirect draw and dispatch after the next parser stall.
//   * A program that takes `execute_cpu_fast_path` never reaches here, so naming one has no effect
//     and produces no line. Silence is not proof the selector matched.
const std::set<uint64_t>& compute_skip_programs() {
    static const std::set<uint64_t> programs = [] {
        std::set<uint64_t> parsed;
        const char* spec = std::getenv("PROSPER_COMPUTE_SKIP_PROGRAM");
        if (!spec) return parsed;
        for (const char* cursor = spec; *cursor;) {
            char* end = nullptr;
            const uint64_t address = std::strtoull(cursor, &end, 0);
            if (end == cursor) break;          // not a number: stop rather than guess
            if (address) parsed.insert(address);
            cursor = end;
            while (*cursor == ',' || *cursor == ' ') ++cursor;
        }
        std::fprintf(stderr,
                     "[compute] PROSPER_COMPUTE_SKIP_PROGRAM=%s -> %zu program(s) will be declined\n",
                     spec, parsed.size());
        return parsed;
    }();
    return programs;
}

// Retained pre-dispatch copies for PROSPER_COMPUTE_PARENTSCAN, keyed by guest address. Small and
// bounded: one 8 KiB array per link buffer, overwritten each dispatch.
struct ParentScanStash {
    std::vector<uint8_t> bytes;
    uint64_t submit = 0, dispatch = 0;
    uint32_t cyclic = 0;          // the pre-dispatch verdict, so the post half can prove a TRANSITION
    bool valid = false;
};
std::map<uint64_t, ParentScanStash>& parent_scan_stash_map() {
    static std::map<uint64_t, ParentScanStash> m;
    return m;
}
std::mutex& parent_scan_stash_mutex() { static std::mutex m; return m; }

void parent_scan_stash(uint64_t addr, const uint8_t* bytes, size_t count,
                       uint64_t submit, uint64_t dispatch, uint32_t cyclic) {
    if (!bytes || !count || count > (1u << 20)) return;
    std::lock_guard<std::mutex> lk(parent_scan_stash_mutex());
    auto& s = parent_scan_stash_map()[addr];
    s.bytes.assign(bytes, bytes + count);
    s.submit = submit; s.dispatch = dispatch; s.cyclic = cyclic; s.valid = true;
}

// Write the input and output of a dispatch that turned a clean link array cyclic. This is the artifact
// the whole investigation has lacked: the exact bytes that provoke the defect, captured at the moment it
// happens rather than sampled afterwards.
void parent_scan_dump_pair(uint64_t addr, const uint8_t* after, size_t count,
                           uint64_t code, uint64_t submit, uint64_t dispatch, uint32_t after_cyclic) {
    const char* dir = std::getenv("PROSPER_COMPUTE_PARENTSCAN_DUMP");
    if (!dir || !*dir) return;
    ParentScanStash before;
    {
        std::lock_guard<std::mutex> lk(parent_scan_stash_mutex());
        auto it = parent_scan_stash_map().find(addr);
        if (it != parent_scan_stash_map().end()) before = it->second;
    }
    // Only a genuine CLEAN -> CYCLIC transition, and only when the retained input belongs to THIS
    // dispatch. Firing on "the output is cyclic" instead would dump every dispatch downstream of the
    // real writer, and pairing an output with whatever input was last stashed for that address would
    // put two different dispatches in one filename that asserts a single one.
    if (!before.valid || before.cyclic != 0 || after_cyclic == 0) return;
    if (before.submit != submit || before.dispatch != dispatch) return;
    char path[512];
    for (int half = 0; half < 2; ++half) {
        const uint8_t* data = half == 0 ? before.bytes.data() : after;
        const size_t   size = half == 0 ? before.bytes.size() : count;
        if (!data || !size) continue;
        const int n = std::snprintf(path, sizeof(path), "%s/parent_%llx_s%llu_d%llu_%s.bin", dir,
                                    (unsigned long long)addr, (unsigned long long)submit,
                                    (unsigned long long)dispatch, half == 0 ? "in" : "out");
        if (n < 0 || static_cast<size_t>(n) >= sizeof(path)) {
            std::fprintf(stderr, "[parentscan-dump] path too long for %s -- not written\n", dir);
            continue;
        }
        FILE* f = std::fopen(path, "wb");
        if (!f) {
            std::fprintf(stderr, "[parentscan-dump] could not open %s -- not written\n", path);
            continue;
        }
        const size_t wrote = std::fwrite(data, 1, size, f);
        const bool closed = std::fclose(f) == 0;
        // Report what actually reached the file. An earlier revision printed the intended size
        // unconditionally, so a short or failed write announced itself as a success.
        if (wrote == size && closed)
            std::fprintf(stderr, "[parentscan-dump] program=0x%llx wrote %s (%zu bytes)\n",
                         (unsigned long long)code, path, wrote);
        else
            std::fprintf(stderr,
                         "[parentscan-dump] program=0x%llx INCOMPLETE %s (%zu of %zu bytes%s)\n",
                         (unsigned long long)code, path, wrote, size,
                         closed ? "" : ", close failed");
    }
}

// Raw SNORM conversions collapse distinct guest encodings. A real store
// must canonicalize its result, whereas an untouched texel must retain its original guest bits.
// An explicit GPU write mask distinguishes those cases without relying on poison or value equality.
bool readonly_storage_writeback_skip_enabled() {
    static const bool enabled =
        std::getenv("PROSPER_NO_READONLY_STORAGE_WRITEBACK_SKIP") == nullptr;
    return enabled;
}

bool raw_storage_needs_write_mask(prosper::gpu::DataFormat format) {
    using DF = prosper::gpu::DataFormat;
    // Exhaustive storage_float_roundtrip tests prove binary16 and F11/F10 preserve every encoding.
    return format == DF::Snorm8 || format == DF::Snorm16;
}
struct RawStorageWriteMask {
    std::vector<uint32_t> bindings;
    std::vector<uint32_t> written;
};
struct PreparedStorageWriteMasks {
    std::shared_ptr<prosper::gpu::ShaderResourceTable> resources;
    prosper::gpu::SpirvModule words;
    std::vector<RawStorageWriteMask> masks;
    std::string error;
};
PreparedStorageWriteMasks
prepare_storage_write_masks(const prosper::gpu::SpirvModule& words,
                            const std::shared_ptr<prosper::gpu::ShaderResourceTable>& resources) {
    using namespace prosper::gpu;
    PreparedStorageWriteMasks out;
    out.resources = resources;
    if (!resources || std::none_of(resources->resources.begin(), resources->resources.end(),
            [](const ShaderResource& r) { return raw_storage_needs_write_mask(r.format); }))
        return out;
    const auto report = validate_spirv_descriptor_interface(
        words, resources.get(), 0, SpirvShaderStage::Compute, false);
    if (!report.ok()) { out.error = "write-mask-descriptor-interface"; return out; }
    std::vector<SpirvDescriptorBinding> images;
    std::set<uint32_t> occupied_bindings;
    for (const auto& resource : resources->resources)
        occupied_bindings.insert(resource.binding);
    // Reflection omits unused globals, but Vulkan still reserves their declared bindings.
    // Include every Binding decoration as well as unreferenced entries in the guest table.
    for (size_t at = 5; at < words.size();) {
        const uint32_t count = words[at] >> 16;
        if (!count || count > words.size() - at) {
            out.error = "write-mask-malformed-module"; return out;
        }
        if ((words[at] & 0xffffu) == 71u && count == 4u && words[at + 2] == 33u)
            occupied_bindings.insert(words[at + 3]);
        at += count;
    }
    uint32_t next_binding = 0;
    for (const auto& descriptor : report.descriptors) {
        occupied_bindings.insert(descriptor.binding);
        if (descriptor.kind == SpirvDescriptorKind::StorageImage ||
            descriptor.kind == SpirvDescriptorKind::CombinedImageSampler)
            images.push_back(descriptor);
    }
    const auto aliases = prosper::frontend::plan_storage_image_aliases(images, *resources);
    if (!aliases.valid) {
        out.error = aliases.decline_reason ? aliases.decline_reason : "write-mask-alias-resource";
        return out;
    }
    out.masks.reserve(aliases.groups.size());
    std::vector<StorageWriteMaskTarget> targets;
    for (const auto& group : aliases.groups) {
        if (readonly_storage_writeback_skip_enabled() &&
            report.storage_image_writes_complete && group.read_only()) continue;
        std::vector<uint32_t> bindings;
        const ShaderResource* shape = nullptr;
        bool arrayed = false;
        for (const auto& image : images) {
            if (std::find(group.bindings.begin(), group.bindings.end(), image.binding) ==
                group.bindings.end()) continue;
            const auto* resource = resources->by_binding(image.binding);
            if (image.kind != SpirvDescriptorKind::StorageImage || !resource ||
                image.storage_image_format != 0 ||
                image.image_numeric_class != SpirvImageNumericClass::Uint ||
                !raw_storage_needs_write_mask(resource->format)) continue;
            shape = resource;
            arrayed = image.image_arrayed;
            bindings.push_back(image.binding);
        }
        if (bindings.empty()) continue;
        // The late materializer can fold reflection variants of the same guest view. Every
        // member's stores must contribute to one mask, including a typed writable sibling.
        bindings = group.bindings;
        while (next_binding != UINT32_MAX && occupied_bindings.count(next_binding))
            ++next_binding;
        if (!shape->width || !shape->height || !shape->depth ||
            uint64_t(shape->width) * shape->height > UINT32_MAX / 4u / shape->depth ||
            next_binding == UINT32_MAX) {
            out.error = "write-mask-size-overflow"; return out;
        }
        const uint32_t texels = shape->width * shape->height * shape->depth;
        if (texels > kMaxComputeImageBytes / 16u) {
            out.error = "write-mask-image-byte-limit"; return out;
        }
        occupied_bindings.insert(next_binding);
        out.masks.push_back({bindings, std::vector<uint32_t>(texels, 0)});
        auto& mask = out.masks.back();
        for (uint32_t binding : bindings)
            targets.push_back({0, binding, next_binding, shape->width, shape->height,
                               shape->depth, arrayed});
        if (out.resources == resources)
            out.resources = std::make_shared<ShaderResourceTable>(*resources);
        ShaderResource buffer{};
        buffer.cls = ResourceClass::ConstantBuffer;
        buffer.binding = next_binding++;
        buffer.format = DataFormat::Uint32;
        buffer.num_components = 1;
        buffer.stride = sizeof(uint32_t);
        buffer.size = texels * sizeof(uint32_t);
        buffer.host_data = reinterpret_cast<uint8_t*>(mask.written.data());
        buffer.host_data_size = buffer.size;
        out.resources->resources.push_back(buffer);
    }
    if (targets.empty()) return out;
    auto instrumented = instrument_storage_image_writes(words, targets);
    if (!instrumented) { out.error = instrumented.error; return out; }
    out.words = std::move(instrumented.words);
    return out;
}

struct CompareTarget {
    VkBuffer current = VK_NULL_HANDLE;
    VkBuffer baseline = VK_NULL_HANDLE;
    VkDeviceSize bytes = 0;
    VkAccessFlags current_src_access = 0;
    BoundBuffer* buffer = nullptr;
    BoundImage* image = nullptr;
    };

static void note_vulkan_failure(VulkanComputeContext& ctx, const prosper::gpu::ComputeItem& item,
                                bool trace, VkResult result, const char* stage) {
    if (result == VK_ERROR_DEVICE_LOST && !ctx.device_lost) {
        ctx.device_lost = true;
        prosper::host::set_gpu_completion_word(nullptr);   // nobody waits for it any more
        std::fprintf(stderr,
                     "[compute] fatal Vulkan device loss stage=%s "
                     "result=VK_ERROR_DEVICE_LOST(%d) program=0x%llx submit=%llu "
                     "dispatch=%llu order=%llu; disabling live compute for this process\n",
                     stage, static_cast<int>(result),
                     static_cast<unsigned long long>(item.code_addr),
                     static_cast<unsigned long long>(item.submit_no),
                     static_cast<unsigned long long>(item.dispatch_index),
                     static_cast<unsigned long long>(item.command_order));
        prosper::frontend::note_dispatch_loss(
            item, stage, prosper::gpu::breadcrumb_emitter().stopped_at(ctx.device, ctx.queue));
        // Where the GPU stopped; the lines above name the call that OBSERVED the loss (trap 170).
        const std::string report =
            prosper::gpu::breadcrumb_emitter().report_device_loss(ctx.device, ctx.queue);
        std::fputs(report.c_str(), stderr);
    }
    if (trace) std::fprintf(stderr, "[compute]   Vulkan failure stage=%s result=%d\n",
                            stage, static_cast<int>(result));
}

static uint8_t* resource_bytes_for(const prosper::gpu::ShaderResource* resource, size_t required) {
    if (resource->host_data && resource->host_data_size >= required)
        return resource->host_data;
    return reinterpret_cast<uint8_t*>(uintptr_t(resource->gpu_addr));
}

static void notify_unchanged_buffer_for(const KnownFillProof* known_fill, const BoundBuffer& buffer) {
    const char* previous = prosper::gpu::guest_gpu_write_origin();
    const bool clear = known_fill && known_fill->matches(buffer);
    const auto* destination = resource_bytes_for(buffer.resource, buffer.guest_bytes);
    // A partial fill proves a clear only for its written prefix. Keep the ordinary
    // unchanged-output notification for the full binding without clearing tail aliases.
    if (clear && known_fill->written_bytes < buffer.resource->size)
        notify_output_write(buffer.resource, destination, buffer.resource->size, true);
    if (clear)
        prosper::gpu::set_guest_gpu_write_origin("compute-writeback(known-fill)");
    else if (buffer.stated_anew &&
             prosper::frontend::states_cleared_tiles(destination, buffer.resource->size))
        prosper::gpu::set_guest_gpu_write_origin("compute-writeback(stated)");
    notify_output_write(buffer.resource, destination,
                        clear ? known_fill->written_bytes : buffer.resource->size, true);
    prosper::gpu::set_guest_gpu_write_origin(previous);
}

// ADR 0009 (proposed), preparatory step: everything the part of a dispatch AFTER its fence wait
// reads or writes, named explicitly so that part COULD later run at a deferred retirement point if
// the ADR is accepted. Every member is a reference to execute_item's own variable; nothing is
// copied, so behaviour is unchanged. Designated initializers at the one construction site make a
// swapped or misordered member a compile error rather than a silently re-bound reference.
// The bytes are where they belong. Says so to everyone who holds a copy of them.
static void publish_in_place_output(const prosper::gpu::ComputeItem& item,
                                    const BoundBuffer& buffer) {
    const prosper::gpu::ShaderResource& r = *buffer.resource;
    if (r.guest_table) return;   // see publish_stores_by_address
    prosper::gpu::set_guest_gpu_write_origin("compute-writeback(in-place)");
    notify_output_write(&r, reinterpret_cast<uint8_t*>(r.gpu_addr), buffer.bytes);
    prosper::gpu::set_guest_gpu_write_origin(nullptr);
    prosper::host::gpu_result_read_census_publish(r.gpu_addr, buffer.bytes,
                                                  prosper::host::GpuResultKind::Buffer);
    if (prosper::gpu::writer_provenance_enabled())
        prosper::gpu::record_guest_write(prosper::gpu::GuestWriterKind::ComputeBuffer, r.gpu_addr,
                                         buffer.bytes, item.submit_no, item.dispatch_index,
                                         item.command_order, item.code_addr);
}

// The output holds what it held before. Says so to everyone who would hear of a write.
static void publish_unchanged_output(VulkanComputeContext& ctx,
                                     const prosper::gpu::ComputeItem& item,
                                     const KnownFillProof* known_fill, BoundBuffer& buffer) {
    ComputeBufferTiming& timing = buffer.timing;
    const prosper::gpu::ShaderResource& r = *buffer.resource;
    if (r.gpu_addr || r.host_data) {
        ComputeBufferCostScope cost(timing.enabled, timing.notify_ms);
        notify_unchanged_buffer_for(known_fill, buffer);
    }
    if (buffer.persistent) {
        ComputeBufferCostScope cost(timing.enabled, timing.source_validation_ms);
        ctx.validate_cached_buffer_source(buffer.cache_key,
                                          ComputeBufferSourceProof::PublishedUnchanged);
    }
    if (!r.host_data && prosper::gpu::writer_provenance_enabled()) {
        ComputeBufferCostScope cost(timing.enabled, timing.provenance_ms);
        prosper::gpu::record_guest_write(prosper::gpu::GuestWriterKind::ComputeBuffer, r.gpu_addr,
                                         r.size, item.submit_no, item.dispatch_index,
                                         item.command_order, item.code_addr);
    }
}

struct DispatchTailState {
    VulkanComputeContext& ctx;
    const prosper::gpu::ComputeItem& item;
    // The dispatch's number while the GPU still works on it, 0 when it is complete.
    uint32_t& running;
    // Waits for it. False: it failed, and that is reported.
    const std::function<bool()>& settle;
    const KnownFillProof*& known_fill;
    bool& ok;
    const bool& trace;
    bool& completion_proven;
    const bool& device_indirect;
    const bool& cached_fill_enabled;
    std::vector<BoundBuffer>& buffers;
    std::vector<BoundImage>& images;
    std::vector<VkBuffer>& staging;
    std::vector<VkDeviceMemory>& staging_memory;
    std::vector<VkDeviceSize>& staging_bytes;
    VkDeviceMemory& compare_flags_memory;
    std::vector<CompareTarget>& compare_targets;
    const uint64_t& timing_program_hash;
    RuntimeComputeTransferGateCensus& transfer_gate_census;
    const ComputeTransferGateSelectorObservation& transfer_gate_observation;
    RuntimeComputeAuthorityCensus& authority_census;
    const ComputeAuthorityLiveObservation& authority_observation;
    const bool& image_timing;
    const bool& perf_gpu_timing;
    const bool& ledger_gpu_timing;
    uint32_t& timestamp_count;
    std::vector<std::pair<uint32_t, bool>>& storage_timestamp_spans;
    prosper::frontend::ComputePhaseMarks& phase_marks;
    double& image_cache_ms;
    double& image_map_ms;
    double& image_notify_ms;
    double& image_prepare_ms;
    double& image_watch_ms;
    double& layout_ms;
    double& pack_ms;
    double& retile_copy_ms;
    double& writeback_buffers_ms;
    double& writeback_images_ms;
    double& writeback_prepare_ms;
    double& writeback_publish_ms;
    std::optional<prosper::frontend::DispatchRepeat>& repeat;
};

// The completed-dispatch tail of execute_item: indirect-argument readback, buffer and image
// writeback, publication, cache retention and the fill proof. Moved verbatim; the only edits are
// the five `break`s that left execute_item's do/while, which are now `return`s.
static void finish_dispatch_tail(DispatchTailState& state) {
    using namespace prosper::gpu;
    using ComputeClock = std::chrono::steady_clock;
    using prosper::host::GpuResultKind;
    const prosper::host::GpuResultReaderScope result_writer(
        prosper::host::GpuResultReader::Unrecorded);
    auto& ctx = state.ctx;
    auto& item = state.item;
    auto& known_fill = state.known_fill;
    auto& ok = state.ok;
    auto& trace = state.trace;
    auto& completion_proven = state.completion_proven;
    auto& device_indirect = state.device_indirect;
    auto& cached_fill_enabled = state.cached_fill_enabled;
    auto& buffers = state.buffers;
    auto& images = state.images;
    auto& staging = state.staging;
    auto& staging_memory = state.staging_memory;
    auto& staging_bytes = state.staging_bytes;
    auto& compare_flags_memory = state.compare_flags_memory;
    auto& compare_targets = state.compare_targets;
    auto& timing_program_hash = state.timing_program_hash;
    auto& transfer_gate_census = state.transfer_gate_census;
    auto& transfer_gate_observation = state.transfer_gate_observation;
    auto& authority_census = state.authority_census;
    auto& authority_observation = state.authority_observation;
    auto& image_timing = state.image_timing;
    auto& perf_gpu_timing = state.perf_gpu_timing;
    auto& ledger_gpu_timing = state.ledger_gpu_timing;
    auto& timestamp_count = state.timestamp_count;
    auto& storage_timestamp_spans = state.storage_timestamp_spans;
    auto& phase_marks = state.phase_marks;
    auto& image_cache_ms = state.image_cache_ms;
    auto& image_map_ms = state.image_map_ms;
    auto& image_notify_ms = state.image_notify_ms;
    auto& image_prepare_ms = state.image_prepare_ms;
    auto& image_watch_ms = state.image_watch_ms;
    auto& layout_ms = state.layout_ms;
    auto& pack_ms = state.pack_ms;
    auto& retile_copy_ms = state.retile_copy_ms;
    auto& writeback_buffers_ms = state.writeback_buffers_ms;
    auto& writeback_images_ms = state.writeback_images_ms;
    auto& writeback_prepare_ms = state.writeback_prepare_ms;
    auto& writeback_publish_ms = state.writeback_publish_ms;
    auto decline = [&item](const char* reason) {
        report_compute_decline(item, reason);
        return false;
    };
    auto vk_note_failure = [&](VkResult result, const char* stage) {
        note_vulkan_failure(ctx, item, trace, result, stage);
    };
    const auto notify_unchanged_buffer = [&](const BoundBuffer& buffer) {
        notify_unchanged_buffer_for(known_fill, buffer);
    };
    auto vk_ok = [&](VkResult result, const char* stage) {
        if (result == VK_SUCCESS) return true;
        vk_note_failure(result, stage);
        return decline(stage);
    };
    completion_proven = !state.running;
    // #3656: the completed scratch result decides refusal/no-op/writeback, not just diagnostics.
    // Failure to read it cannot authorize publication or reconstruct an already-issued launch
    // from mutable guest arguments. Completion stays proven, but failure cleanup must invalidate
    // retained output authority and the caller must poison the producer epoch.
    if (device_indirect) {
        void* mapped = nullptr;
        const VkResult readback_result =
            g_fail_next_indirect_readback_for_test.exchange(false, std::memory_order_acq_rel)
                ? VK_ERROR_MEMORY_MAP_FAILED
                : ctx.map_memory(ctx.indirect_scratch_memory, 0,
                                 IndirectDispatchValidator::kRecordBytes, &mapped);
        if (vk_ok(readback_result, "indirect-argument-readback")) {
            uint32_t record[8] = {};
            std::memcpy(record, mapped, sizeof(record));
            ctx.unmap_memory(ctx.indirect_scratch_memory);
            if (record[3]) {
                prosper::frontend::indirect_dispatch_backend_stats().rejected.fetch_add(
                    1, std::memory_order_relaxed);
                static std::atomic<int> warned{0};
                if (warned.fetch_add(1) < 24)
                    std::fprintf(stderr,
                                 "[compute] program 0x%llx device-produced indirect counts "
                                 "exceed the workgroup-count limit %ux%ux%u -> dispatch not "
                                 "run\n",
                                 static_cast<unsigned long long>(item.code_addr), record[4],
                                 record[5], record[6]);
                // Exactly what the host route does for an over-limit count: a refused dispatch,
                // not a successful one that happened to launch nothing. Leaving `ok` false skips
                // the writeback (no output was produced), invalidates the retained buffers
                // instead of trusting them, and makes the caller poison the producer epoch.
                report_compute_decline(item, "workgroup-count-limit");
                return;
            } else if (!record[0] || !record[1] || !record[2]) {
                // A device-produced zero count launched no wave. The host route treats that as a
                // neutral no-op that never reaches writeback; do the same, so a zero-group
                // launch neither publishes a write nor invalidates what the cache retained.
                // Nothing ran, so every buffer is exactly as it was before the dispatch.
                if (trace)
                    std::fprintf(stderr, "[compute]   indirect groups=%ux%ux%u: no-op\n", record[0],
                                 record[1], record[2]);
                ok = true;
                phase_marks.mark_writeback();
                return;
            } else if (trace) {
                std::fprintf(stderr, "[compute]   indirect groups=%ux%ux%u (device-resolved)\n",
                             record[0], record[1], record[2]);
            }
        } else {
            return;
        }
    }
    if (ledger_gpu_timing && !state.running) ctx.note_dispatch_time(ctx);
    if (perf_gpu_timing) {
        std::vector<uint64_t> timestamps(timestamp_count);
        if (vkGetQueryPoolResults(ctx.device, ctx.dispatch_timestamp_pool, 0, timestamp_count,
                                  timestamps.size() * sizeof(uint64_t), timestamps.data(),
                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            const uint64_t mask = ctx.timestamp_valid_bits >= 64
                                      ? UINT64_MAX
                                      : ((uint64_t{1} << ctx.timestamp_valid_bits) - 1u);
            for (const auto [start, retile] : storage_timestamp_spans) {
                const double ms =
                    static_cast<double>((timestamps[start + 1] - timestamps[start]) & mask) *
                    ctx.timestamp_period_ns / 1'000'000.0;
                (retile ? g_perf_compute_gpu_retile_ms : g_perf_compute_gpu_image_transfer_ms) +=
                    ms;
            }
            const uint64_t device_ticks = (timestamps[5] - timestamps[0]) & mask;
            note_ledger_compute_device_ticks(timestamps[5] - timestamps[0],
                                             ctx.timestamp_valid_bits, ctx.timestamp_period_ns);
            const uint64_t shader_ticks = (timestamps[2] - timestamps[1]) & mask;
            ++g_perf_compute_gpu_timestamp_samples;
            g_perf_compute_gpu_device_ms +=
                static_cast<double>(device_ticks) * ctx.timestamp_period_ns / 1'000'000.0;
            g_perf_compute_gpu_shader_ms +=
                static_cast<double>(shader_ticks) * ctx.timestamp_period_ns / 1'000'000.0;
            g_perf_compute_gpu_pre_ms +=
                static_cast<double>((timestamps[1] - timestamps[0]) & mask) *
                ctx.timestamp_period_ns / 1'000'000.0;
            g_perf_compute_gpu_storage_copy_ms +=
                static_cast<double>((timestamps[3] - timestamps[2]) & mask) *
                ctx.timestamp_period_ns / 1'000'000.0;
            g_perf_compute_gpu_compare_ms +=
                static_cast<double>((timestamps[4] - timestamps[3]) & mask) *
                ctx.timestamp_period_ns / 1'000'000.0;
            g_perf_compute_gpu_restore_ms +=
                static_cast<double>((timestamps[5] - timestamps[4]) & mask) *
                ctx.timestamp_period_ns / 1'000'000.0;
        }
    }
        if (trace) std::fprintf(stderr, "[compute]   dispatch complete\n");
        const auto writeback_prepare_start = phase_marks.mark_dispatch();

        if (!compare_targets.empty()) {
            void* mapped = nullptr;
            const VkDeviceSize flag_stride = ctx.compare_flag_stride();
            for (auto& target : compare_targets)
                if (target.buffer) target.buffer->timing.gpu_compare = "no-result";
            if (ctx.map_memory(compare_flags_memory, 0,
                               compare_targets.size() * flag_stride, &mapped) == VK_SUCCESS) {
                // Step by the DESCRIPTOR stride, not by sizeof(uint32_t). Indexing a uint32_t* by
                // target would read the padding between flags on any device whose alignment exceeds
                // four, reporting every target after the first as unchanged.
                const auto* flag_bytes = static_cast<const uint8_t*>(mapped);
                for (size_t j = 0; j < compare_targets.size(); ++j) {
                    CompareTarget& target = compare_targets[j];
                    uint32_t changed = 0;
                    std::memcpy(&changed, flag_bytes + j * flag_stride, sizeof(changed));
                    if (target.buffer) {
                        prosper::frontend::note_compared_result(ctx, *target.buffer, changed == 0);
                        if (!changed) ctx.cached_buffer_kept_its_bytes(*target.buffer);
                        target.buffer->timing.gpu_compare = changed ? "changed" : "unchanged";
                    }
                    if (target.image) target.image->gpu_result_unchanged = changed == 0;
                }
                ctx.unmap_memory(compare_flags_memory);
            }
        }

        // The fence proves every upload is complete; sampled and read-only storage images are in GENERAL.
        // New entries become cache-owned only here, so an earlier Vulkan failure cannot retain an
        // uninitialized image. A dirty hit rearms its source watch after the refreshed upload.
        for (BoundImage& image : images) {
            if (image.storage_writeback || image.final_output_conflict || image.imported ||
                image.alias_of != SIZE_MAX || !image.cache_candidate)
                continue;
            // When this dispatch samples and writes the same guest view through distinct bindings,
            // the post-dispatch storage image is the cache authority. Retaining the sampled seed here
            // would occupy the identical key before storage writeback can retain the actual result.
            const bool replaced_by_storage = std::any_of(
                images.begin(), images.end(), [&](const BoundImage& candidate) {
                    return candidate.storage_writeback && candidate.cache_candidate &&
                           candidate.cache_key == image.cache_key;
                });
            if (replaced_by_storage) continue;
            if (image.persistent) {
                if (!image.upload_skipped) {
                    if (image.storage) ctx.discard_cached_image_result(image.cache_key);
                    if (image.compute_transfer_seed_borrowed)
                        ctx.validate_cached_image_source_from_compute_transfer(
                            image.cache_key);
                    else
                        ctx.validate_cached_image_source(image.cache_key);
                }
            } else if (image.image && image.memory && image.allocation_bytes &&
                       (image.cache_source_snapshot.empty()
                            ? ctx.retain_image(image.cache_key, image.image, image.memory,
                                               image.allocation_bytes,
                                               static_cast<const uint8_t*>(nullptr))
                            : ctx.retain_image(image.cache_key, image.image, image.memory,
                                               image.allocation_bytes,
                                               std::move(image.cache_source_snapshot)))) {
                image.persistent = true;
                ctx.note_cached_image_content(image.cache_key, std::move(image.input));
                if (trace)
                    std::fprintf(stderr,
                                 "[compute]   retained sampled image binding=%u addr=0x%llx "
                                 "allocation=%llu\n",
                                 image.binding,
                                 (unsigned long long)image.resource->gpu_addr,
                                 (unsigned long long)image.allocation_bytes);
            }
        }

        writeback_prepare_ms = std::chrono::duration<double, std::milli>(
            ComputeClock::now() - writeback_prepare_start).count();
        const auto writeback_buffers_start = ComputeClock::now();
        bool readback_ok = true;
        const auto note_result = [&ctx](const BoundBuffer& buffer, bool unchanged) {
            ctx.result_history.seen(buffer.resource->gpu_addr,
                                    buffer.atomic_image ? buffer.guest_bytes
                                                        : size_t{buffer.resource->size},
                                    unchanged);
        };
        for (auto& buffer : buffers) {
            if (buffer.alias_of != SIZE_MAX) continue;
            auto& timing = buffer.timing;
            if (!buffer.writable) {
                timing.writeback = "readonly";
                continue;
            }
            // Completion is established, but guest publication has not begun. A recoverable
            // readback failure must discard any old fill proof as well as source authority.
            if (g_fail_next_buffer_readback_for_test.exchange(false, std::memory_order_acq_rel)) {
                timing.writeback = "injected-readback-failure";
                readback_ok = false;
                break;
            }
            ComputeBufferCostScope writeback_cost(timing.enabled, timing.writeback_ms);
            // The exact GPU comparator saw the same bytes as the retained baseline, while source
            // validation independently proved that the guest mirror still contains that baseline.
            // Preserve architectural write notification, but avoid mapping and scanning the whole
            // host-visible buffer merely to rediscover equality.
            if (!buffer.output_conflict && buffer.gpu_result_unchanged) {
                timing.writeback = "gpu-unchanged";
                note_result(buffer, true);
                g_buffer_gpu_result_skips.fetch_add(1, std::memory_order_relaxed);
                if (trace)
                    std::fprintf(stderr,
                                 "[compute]   skipped GPU-identical buffer writeback binding=%u "
                                 "addr=0x%llx bytes=%u\n",
                                 buffer.resource->binding,
                                 (unsigned long long)buffer.resource->gpu_addr,
                                 buffer.resource->size);
                publish_unchanged_output(ctx, item, known_fill, buffer);
                continue;
            }
            if (buffer.in_place) {
                timing.writeback = "in-place";
                ComputeBufferCostScope cost(timing.enabled, timing.notify_ms);
                publish_in_place_output(item, buffer);
                continue;
            }
            if (!state.settle()) {
                readback_ok = false;
                break;
            }
            void* mapped = nullptr;
            VkResult map_result;
            {
                ComputeBufferCostScope cost(timing.enabled, timing.result_map_ms);
                map_result = ctx.map_memory(buffer.memory, 0, buffer.bytes, &mapped);
            }
            if (map_result != VK_SUCCESS) {
                timing.writeback = "map-failed";
                readback_ok = false;
                break;
            }
            // #3195: the write-back mirror of the upload's source bound, and identical for the
            // same reason -- `guest_bytes` is already per-path.
            uint8_t* destination = resource_bytes_for(buffer.resource, buffer.guest_bytes);
            const auto* result = static_cast<const uint8_t*>(mapped);
            if (buffer.atomic_image) {
                timing.writeback = "atomic";
                note_result(buffer, false);
                if (trace) {
                    buffer.after_hash = fnv1a(result, buffer.bytes);
                    for (size_t i = 0; i < buffer.bytes; ++i)
                        buffer.changed_bytes += buffer.linear_seed[i] != result[i];
                }
                if (buffer.resource->gpu_addr) {
                    ComputeBufferCostScope cost(timing.enabled, timing.result_watch_ms);
                    prosper::host::guest_write_watch_notify_host_write(
                        reinterpret_cast<uintptr_t>(destination), buffer.guest_bytes);
                }
                {
                    ComputeBufferCostScope cost(timing.enabled, timing.guest_layout_ms);
                    tile_atomic_image(destination, result, *buffer.resource,
                                      atomic_image_staging_extents(*buffer.resource));
                }
                {
                    ComputeBufferCostScope cost(timing.enabled, timing.result_map_ms);
                    ctx.unmap_memory(buffer.memory);
                }
                if (buffer.resource->gpu_addr || buffer.resource->host_data) {
                    ComputeBufferCostScope cost(timing.enabled, timing.notify_ms);
                    set_guest_gpu_write_origin("compute-writeback(buffer-guest-bytes)");
                    notify_output_write(buffer.resource, destination, buffer.guest_bytes);
                    set_guest_gpu_write_origin(nullptr);
                    prosper::host::gpu_result_read_census_publish(
                        reinterpret_cast<uintptr_t>(destination), buffer.guest_bytes,
                        GpuResultKind::Buffer);
                }
                if (!buffer.resource->host_data && writer_provenance_enabled()) {
                    ComputeBufferCostScope cost(timing.enabled, timing.provenance_ms);
                    record_guest_write(GuestWriterKind::ComputeBuffer,
                                       buffer.resource->gpu_addr, buffer.guest_bytes,
                                       item.submit_no, item.dispatch_index,
                                       item.command_order, item.code_addr);
                }
                prosper::frontend::publish_uncompressed_storage_dcc(
                    *buffer.resource, buffer.dcc, item, buffer.resource->binding, trace);
                continue;
            }
            bool changed;
            {
                ComputeBufferCostScope cost(timing.enabled, timing.result_compare_ms);
                changed = !compute_buffers_equal(destination, result, buffer.bytes);
            }
            timing.result_compared_bytes = buffer.bytes;
            timing.writeback = changed ? "changed" : "unchanged";
            note_result(buffer, !changed);
            if (trace) {
                buffer.after_hash = fnv1a(result, buffer.bytes);
                for (size_t i = 0; i < buffer.bytes; i++)
                    buffer.changed_bytes += destination[i] != result[i];
                // PROSPER_COMPUTELOG_CHANGED=N: the first N changed DWORD indices with old->new.
                //
                // `changed_bytes` says how much moved and nothing about where, which is the only
                // question that separates a wrong VALUE from a wrong INDEX. For a structure written
                // as adjacent pairs, the indices are the evidence: a head at k and its tail at k+1
                // is correct, a head at k and a tail at k+2 is not, and neither is visible in a byte
                // count or a hash.
                // How many bindings collapsed onto this one Vulkan buffer. Exact aliases are
                // merged and writability is ORed onto the first owner, so the owner's binding is
                // NOT evidence that the owner performed the store: a read-only binding followed by
                // a writable exact alias reports as though the first wrote, and with several
                // writable aliases no single store site can be named at all. The changed indices
                // below are allocation-level evidence and stand on their own; the binding is
                // reported as `owner-binding` with the alias count beside it so a reader cannot
                // mistake it for attribution.
                size_t alias_count = 0;
                for (const auto& other : buffers)
                    if (other.alias_of != SIZE_MAX &&
                        &buffers[other.alias_of] == &buffer) ++alias_count;
                if (const char* limit_env =
                        PROSPER_ENV_VALUE_PER_SUBMIT("PROSPER_COMPUTELOG_CHANGED")) {
                    char* end = nullptr;
                    const unsigned long limit = std::strtoul(limit_env, &end, 0);
                    if (end && !*end && limit) {
                        // memcpy, not a reinterpret_cast: `destination` is guest-addressed byte
                        // storage and `result` is mapped device memory, and neither contract
                        // promises uint32_t alignment or a uint32_t object lifetime there. The byte
                        // bound below deliberately ignores a partial trailing dword.
                        const size_t dwords = buffer.bytes / sizeof(uint32_t);
                        const auto load_dword = [](const uint8_t* bytes, size_t index) {
                            uint32_t value = 0;
                            std::memcpy(&value, bytes + index * sizeof(uint32_t), sizeof(value));
                            return value;
                        };
                        unsigned long shown = 0;
                        for (size_t i = 0; i < dwords && shown < limit; ++i) {
                            const uint32_t before_value = load_dword(destination, i);
                            const uint32_t after_value = load_dword(result, i);
                            if (before_value == after_value) continue;
                            // Carry submit/dispatch on EVERY line. Without them the lines from
                            // consecutive dispatches concatenate into one stream that looks like a
                            // single dispatch's writes -- and a per-dispatch structural claim built
                            // on that stream is meaningless. The first analysis run here did exactly
                            // that and reported one index changing twice in "one" dispatch.
                            std::fprintf(stderr,
                                         "[compute]     changed submit=%llu dispatch=%llu "
                                         "addr=0x%llx owner-binding=%u aliases=%zu index=%zu "
                                         "0x%08x -> 0x%08x (tag=%u bit30=%u next=%u)\n",
                                         (unsigned long long)item.submit_no,
                                         (unsigned long long)item.dispatch_index,
                                         (unsigned long long)(buffer.resource
                                             ? buffer.resource->gpu_addr : 0ull),
                                         buffer.resource ? buffer.resource->binding : 0u,
                                         alias_count, i,
                                         before_value, after_value, after_value & 7u,
                                         (after_value >> 30) & 1u,
                                         (after_value >> 3) & 0x07FFFFFFu);
                            ++shown;
                        }
                    }
                }
            }
            // Synchronous Unity maintenance kernels commonly rewrite a large persistent buffer with
            // the values it already contains. Terminator 2D's startup kernel binds 8,847,360 bytes;
            // after its first dispatch all later readbacks are identical. Avoiding the redundant host
            // write removes one full pass over both source and destination. Renderer-alias
            // invalidation and writer provenance remain unconditional: renderer-resident state can
            // differ from guest RAM even when consecutive compute readbacks contain identical bytes.
            if (changed) {
                if (buffer.resource->gpu_addr) {
                    ComputeBufferCostScope cost(timing.enabled, timing.result_watch_ms);
                    prosper::host::guest_write_watch_notify_host_write(
                        reinterpret_cast<uintptr_t>(destination), buffer.resource->size);
                }
                {
                    ComputeBufferCostScope cost(timing.enabled, timing.guest_copy_ms);
                    copy_compute_buffer(destination, result, buffer.bytes);
                }
                timing.guest_copied_bytes = buffer.bytes;
                prosper::host::note_eager_guest_writeback(buffer.bytes);
            }
            if (buffer.persistent && !buffer.result_baseline &&
                ctx.retain_cached_buffer_result(buffer.cache_key, result, timing) && trace)
                std::fprintf(stderr,
                             "[compute]   retained exact GPU buffer result baseline binding=%u "
                             "addr=0x%llx bytes=%u\n",
                             buffer.resource->binding,
                             (unsigned long long)buffer.resource->gpu_addr,
                             buffer.resource->size);
            {
                ComputeBufferCostScope cost(timing.enabled, timing.result_map_ms);
                ctx.unmap_memory(buffer.memory);
            }
            if (buffer.resource->gpu_addr || buffer.resource->host_data) {
                ComputeBufferCostScope cost(timing.enabled, timing.notify_ms);
                if (changed) {
                    set_guest_gpu_write_origin("compute-writeback(buffer-full)");
                    notify_output_write(buffer.resource, destination, buffer.resource->size);
                    set_guest_gpu_write_origin(nullptr);
                    prosper::host::gpu_result_read_census_publish(
                        reinterpret_cast<uintptr_t>(destination), buffer.bytes,
                        GpuResultKind::Buffer);
                } else {
                    notify_unchanged_buffer(buffer);
                }
            }
            if (buffer.persistent) {
                ComputeBufferCostScope cost(timing.enabled, timing.source_validation_ms);
                ctx.validate_cached_buffer_source(buffer.cache_key, changed
                    ? ComputeBufferSourceProof::Changed
                    : ComputeBufferSourceProof::PublishedUnchanged);
            }
            if (!buffer.resource->host_data && writer_provenance_enabled()) {
                ComputeBufferCostScope cost(timing.enabled, timing.provenance_ms);
                record_guest_write(GuestWriterKind::ComputeBuffer,
                                   buffer.resource->gpu_addr, buffer.resource->size,
                                   item.submit_no, item.dispatch_index,
                                   item.command_order, item.code_addr);
            }
        }
        writeback_buffers_ms = std::chrono::duration<double, std::milli>(
            ComputeClock::now() - writeback_buffers_start).count();
        if (!readback_ok) return;
        if (state.repeat) state.repeat->completed(ctx, buffers);
        const auto writeback_images_start = ComputeClock::now();
        // Storage-image writeback (#590): copy exact-width texels or pack raw uvec4 channels back
        // into the guest format, then restore its linear or 3D tiled address layout and notify the
        // render side exactly like the buffer path.
        for (size_t i = 0; i < images.size() && readback_ok; i++) {
            BoundImage& bi = images[i];
            if (!bi.storage_writeback || bi.alias_of != SIZE_MAX || bi.imported) continue;
            const auto image_writeback_start = ComputeClock::now();
            const bool image_cache_hit = bi.persistent;
            const ShaderResource* r = bi.resource;
            const uint32_t cb = data_format_bytes(r->format);
            const uint32_t nc = r->num_components ? r->num_components : 1;
            const uint32_t packed_texel = prosper::gpu::packed_image_texel_bytes(r->format);
            const size_t guest_texel = packed_texel ? packed_texel : (size_t)cb * nc;
            const size_t texels = (size_t)r->width * r->height * r->depth;
            const size_t linear_bytes = texels * guest_texel;
            uint8_t* destination = resource_bytes_for(r, bi.guest_bytes);
            // GPU comparison is an exact word-for-word equality reduction and acquire_cached_image
            // independently proved that the guest mirror still contains that baseline. This path
            // therefore needs neither a large staging mapping nor a CPU memory pass.
            if (!bi.prior_output_conflict && bi.gpu_result_unchanged && bi.upload_skipped) {
                if (trace)
                    std::fprintf(stderr,
                                 "[compute]   skipped GPU-identical storage writeback binding=%u "
                                 "addr=0x%llx bytes=%llu\n",
                                 bi.binding, (unsigned long long)r->gpu_addr,
                                 (unsigned long long)bi.exact_result_bytes);
                // A row for the skip, because this `continue` returns before the
                // [compute-image-writeback] line below and the skip is now common. #3685 made the GPU
                // comparison reachable for 4K targets on a unified-memory device, and the writebacks
                // it skips are exactly the CHEAPEST ones -- so a census that omits them no longer
                // counts writebacks, and every mean derived from its rows is biased upward by however
                // often the skip fires. Same key fields, `skipped=1`, and no timings: nothing was
                // measured here because nothing was done.
                //
                // Two residuals a census built from these rows must still account for, neither of
                // them closed by this row or its `reason=repeated-output` sibling below:
                //   * the `readback_ok = false; break` exits abort the whole loop and emit nothing,
                //     so an aborted run's row count is short by the item that failed and every item
                //     after it. Those paths already trace loudly and the run is broken anyway, so
                //     they are named here rather than instrumented.
                //   * every row in this loop, this one and the ordinary one alike, is written INSIDE
                //     `writeback_images_ms`, so an `image_timing` run pays for its own diagnostics
                //     inside the figure it reports. That was already true of the ordinary row; what
                //     is new is that the skip paths now pay it too. Ratios between the two row kinds
                //     are unaffected -- both sit under the same `image_timing` gate -- but the
                //     absolute writeback cost from such a run is an upper bound, not a measurement.
                if (image_timing)
                    std::fprintf(stderr,
                                 "[compute-image-writeback] code=0x%llx hash=0x%016llx "
                                 "binding=%u addr=0x%llx bytes=%zu skipped=1 reason=gpu-identical\n",
                                 (unsigned long long)item.code_addr,
                                 (unsigned long long)timing_program_hash, bi.binding,
                                 (unsigned long long)r->gpu_addr, bi.guest_bytes);
                if (r->gpu_addr || r->host_data)
                    notify_output_write(r, destination, bi.guest_bytes, true);
                continue;
            }
            void* mapped = nullptr;
            const auto map_start = ComputeClock::now();
            if (g_fail_next_storage_readback_for_test.exchange(
                    false, std::memory_order_acq_rel)) {
                if (trace)
                    std::fprintf(stderr,
                                 "[compute]   injected storage readback failure binding=%u\n",
                                 bi.binding);
                readback_ok = false;
                break;
            }
            // Stays null when the row-major bytes never left the device: no path below reads them.
            if (!bi.linear_on_device &&
                ctx.map_memory(staging_memory[i], 0, staging_bytes[i], &mapped) != VK_SUCCESS) {
                readback_ok = false;
                break;
            }
            const auto map_done = ComputeClock::now();
            const bool array_image = backend_uses_2d_array(*r);
            static const bool direct_tiled_writeback_disabled =
                std::getenv("PROSPER_NO_DIRECT_TILED_WRITEBACK") != nullptr;
            const bool tile_mapped_bytes = storage_writeback_can_tile_mapped_bytes(
                bi.exact_storage_bytes(), r->tile_mode, false,
                direct_tiled_writeback_disabled);
            // Pooled for the same reason as the seed above: this is a full-surface intermediate
            // allocated per writeback. Every fill below covers the whole extent (the pack loops run
            // over all `texels`), so no zero is needed.
            prosper::frontend::ScratchBuffer linear;
            uint8_t* packed = destination;
            if (!bi.retile_buffer && !bi.tail_store &&
                ((r->tile_mode && !tile_mapped_bytes) ||
                 (!r->tile_mode && array_image && r->depth > 1) || bi.guest_row_pitch)) {
                linear.reset(linear_bytes, /*zero_fill=*/false);
                packed = linear.get();
            }
            const uint32_t* channels = static_cast<const uint32_t*>(mapped);
            const uint8_t* native_texels = static_cast<const uint8_t*>(mapped);
            if (g_image_readback_observer_for_test)
                g_image_readback_observer_for_test(bi.binding, native_texels, staging_bytes[i]);
            // A retained output can avoid the expensive CPU pack/retile and renderer
            // invalidation when BOTH sides of the contract are exact: acquire_cached_image proved
            // that guest memory still contains the prior result, and this dispatch reproduced the
            // same row-major bytes. If either comparison fails, take the ordinary writeback below.
            const bool repeated_output =
                !state.running && !bi.tail_store && !bi.prior_output_conflict &&
                bi.cache_candidate && bi.persistent && bi.upload_skipped &&
                bi.exact_storage_bytes() &&
                ctx.cached_image_result_matches(bi.cache_key, native_texels, linear_bytes);
            const auto prepare_done = ComputeClock::now();
            if (repeated_output) {
                if (trace)
                    std::fprintf(stderr,
                                 "[compute]   skipped identical storage writeback binding=%u "
                                 "addr=0x%llx bytes=%llu\n",
                                 bi.binding, (unsigned long long)r->gpu_addr,
                                 (unsigned long long)bi.exact_result_bytes);
                // The SECOND skip in this loop, and it needs its own row for exactly the reason the
                // GPU-identical one above does: this `continue` returns before the
                // [compute-image-writeback] line, so a census built from those rows cannot see it.
                //
                // The two do not overlap -- they PARTITION. `retain_gpu_result_baseline` needs
                // compute_result_compare_group_count(), which refuses a byte count for any of four
                // reasons (live_compute.hpp) -- zero, not a multiple of 16, past the device's
                // storage-buffer range, or more workgroups than the dispatch limit -- and also needs
                // prepare_compare_pipeline() to have succeeded. A result refused for ANY of those
                // never takes the GPU comparison, and takes the host snapshot and this CPU
                // comparison instead. Alignment is the most common of them, not the only one.
                // Instrumenting only the GPU half would therefore have left the census biased in the
                // same direction and against the same population: the cheapest writebacks.
                if (image_timing)
                    std::fprintf(stderr,
                                 "[compute-image-writeback] code=0x%llx hash=0x%016llx "
                                 "binding=%u addr=0x%llx bytes=%zu skipped=1 reason=repeated-output\n",
                                 (unsigned long long)item.code_addr,
                                 (unsigned long long)timing_program_hash, bi.binding,
                                 (unsigned long long)r->gpu_addr, bi.guest_bytes);
                ctx.unmap_memory(staging_memory[i]);
                if (r->gpu_addr || r->host_data)
                    notify_output_write(r, destination, bi.guest_bytes, true);
                continue;
            }
            // Notify page-based dirty trackers only when bytes will actually be written. Doing this
            // before the exact repeated-output check dirtied and rearmed tens of thousands of pages
            // even on the no-write path, defeating the validation that made that path safe.
            // Private-alias mapping pays only for recurring, large, exact guest outputs. Three
            // observations of the same range admit it, so one-off large surfaces keep the old
            // copy and a title with several repeating ranges can use up to four history slots.
            // This is a per-render-thread performance hint only: HLE still proves the live
            // physical mapping and watch contract on EVERY admitted copy.
            const uint8_t* const deferred_bytes = defer_retiled_result(ctx, bi, state.running);
            if (!deferred_bytes && !bi.tail_store && !state.settle()) {
                readback_ok = false;
                break;
            }
            // Where this dispatch's guest-layout bytes can be read without opening guest pages.
            const uint8_t* const guest_layout_bytes = deferred_bytes ? deferred_bytes : destination;
            const bool large_exact_retile = !deferred_bytes && bi.retile_buffer &&
                                            !bi.storage_write_mask && !r->host_data &&
                                            r->gpu_addr && bi.guest_bytes >= (32u << 20);
            bool alias_writeback_candidate = false;
            if (large_exact_retile && !PROSPER_ENV_ON("PROSPER_NO_COMPUTE_ALIAS_WRITEBACK")) {
                struct RecentRange { uint64_t address = 0; size_t bytes = 0; unsigned seen = 0; };
                static thread_local std::array<RecentRange, 4> recent{};
                static thread_local size_t replace = 0;
                auto found = std::find_if(recent.begin(), recent.end(), [&](const RecentRange& entry) {
                    return entry.address == r->gpu_addr && entry.bytes == bi.guest_bytes;
                });
                if (found != recent.end()) {
                    alias_writeback_candidate = found->seen >= 2;
                    if (found->seen < 2) ++found->seen;
                } else {
                    recent[replace++ % recent.size()] = {r->gpu_addr, bi.guest_bytes, 1};
                }
            }
            // A tiled layout has padding that a CPU tile pass leaves alone; these two have none.
            const bool replaces_every_byte =
                bi.retile_buffer ||
                (!r->tile_mode && packed == destination && linear_bytes == bi.guest_bytes);
            if (!alias_writeback_candidate && !deferred_bytes && !bi.tail_store)
                (replaces_every_byte ? prosper::host::guest_write_watch_notify_host_overwrite
                                     : prosper::host::guest_write_watch_notify_host_write)(
                    reinterpret_cast<uintptr_t>(destination), bi.guest_bytes);
            const auto watch_done = ComputeClock::now();
            if (trace) {
                if (bi.exact_storage_bytes()) {
                    for (size_t t = 0; t < texels; ++t) {
                        const uint8_t* texel = native_texels + t * guest_texel;
                        for (size_t b = 0; b < guest_texel; ++b)
                            bi.nonzero_channels += texel[b] != 0;
                    }
                } else {
                    for (size_t t = 0; t < texels; t++)
                        for (uint32_t c = 0; c < 4; c++)
                            bi.nonzero_channels += channels[t * 4 + c] != 0;
                }
            }
            ScopedMappedMemory tiled_mapping(ctx);
            const auto pack_start = ComputeClock::now();
            static const bool pack_range_enabled = !std::getenv("PROSPER_NO_PACK_RANGE");
            if (deferred_bytes || bi.tail_store) {
                // The guest reads its bytes from the retile buffer when it reads them at all, or
                // the GPU has stored them.
            } else if (bi.retile_buffer) {
                // Packing is already complete. Map the exact tiled result here;
                // keep this map cost out of the guest write-watch timer.
                tiled_mapping.memory = bi.retile_memory;
                if (!vk_ok(ctx.map_memory(bi.retile_memory, 0, bi.retile_parameters.tiled_bytes,
                        &tiled_mapping.data), "retile-readback-map")) {
                    if (!bi.linear_on_device) ctx.unmap_memory(staging_memory[i]);
                    readback_ok = false;
                    break;
                }
            } else if (bi.exact_storage_bytes()) {
                // The typed Vulkan image has already applied the PS5 descriptor's UNORM/float
                // conversion. Its transfer bytes are the guest's exact row-major texels. A tiled
                // write can feed those bytes straight to the tiler, avoiding a second
                // full-surface allocation and memcpy (66.8 MiB for Astro Bot's 4K RGBA16F target).
                if (!tile_mapped_bytes)
                    parallel_compute_texels(texels, linear_bytes * 2,
                        [&](size_t begin, size_t end) {
                            std::memcpy(packed + begin * guest_texel,
                                        native_texels + begin * guest_texel,
                                        (end - begin) * guest_texel);
                        });
            } else if (pack_range_enabled) {
                storage_pack_range(channels, r->format, nc, texels, packed, guest_texel);
            } else {
                for (size_t t = 0; t < texels; t++)
                    storage_pack_texel(channels + t * 4, r->format, nc,
                                       packed + t * guest_texel);
            }
            if (bi.storage_write_mask) {
                if (bi.storage_write_mask->size() != texels || bi.untouched_seed.size() != linear_bytes) {
                    ctx.unmap_memory(staging_memory[i]); readback_ok = false; break;
                }
                for (size_t t = 0; t < texels; ++t)
                    if ((*bi.storage_write_mask)[t] == 0)
                        std::memcpy(packed + t * guest_texel,
                                    bi.untouched_seed.data() + t * guest_texel, guest_texel);
            }
            const auto pack_done = ComputeClock::now();
            static const bool verify_pack = std::getenv("PROSPER_VERIFY_PACK") != nullptr;
            if (verify_pack && !bi.exact_storage_bytes()) {
                // Fail-visible A/B (mirrors PROSPER_VERIFY_UNPACK): the specialized range pack must
                // be bit-identical to the per-texel path it replaces, verified against the real
                // workload's texels. Logs the clean case too, so a verified run is self-proving.
                std::vector<uint8_t> expect(guest_texel);
                size_t bad = 0, first_bad = 0;
                for (size_t t = 0; t < texels; ++t) {
                    std::memset(expect.data(), 0, expect.size());
                    if (bi.storage_write_mask && (*bi.storage_write_mask)[t] == 0) continue;
                    storage_pack_texel(channels + t * 4, r->format, nc, expect.data());
                    if (std::memcmp(expect.data(), packed + t * guest_texel,
                                    guest_texel) != 0) {
                        if (!bad) first_bad = t;
                        ++bad;
                    }
                }
                std::fprintf(stderr,
                             "[compute] pack-verify binding=%u addr=0x%llx fmt=%u nc=%u "
                             "texels=%zu mismatches=%zu%s\n",
                             bi.binding, (unsigned long long)r->gpu_addr, (unsigned)r->format,
                             nc, texels, bad, bad ? " MISMATCH" : "");
                if (bad)
                    std::fprintf(stderr, "[compute] pack-verify first mismatch texel=%zu\n",
                                 first_bad);
            }
            // A linear result that waits for its reader must not be read back from guest memory here.
            const bool linear_waits = bi.retile_buffer && bi.retile_parameters.linear_copy;
            // What the GPU stored in place may have padded rows; these are tight.
            const uint8_t* layout_source =
                tile_mapped_bytes || linear_waits || bi.tail_store ? native_texels : packed;
            bool alias_writeback_used = false;
            if (deferred_bytes || bi.tail_store) {
            } else if (bi.retile_buffer) {
                const auto retile_copy_start = ComputeClock::now();
                if (alias_writeback_candidate)
                    alias_writeback_used = prosper::guest_memory_gpu_write_alias(
                        r->gpu_addr, tiled_mapping.data, bi.guest_bytes, &copy_compute_buffer);
                // The alias path pre-dirties only guest watches. Renderer/journal publication
                // remains below, after the complete copy; a refusal takes the original path.
                if (!alias_writeback_used) {
                    if (alias_writeback_candidate)
                        prosper::host::guest_write_watch_notify_host_write(
                            reinterpret_cast<uintptr_t>(destination), bi.guest_bytes);
                    copy_compute_buffer(destination, tiled_mapping.data, bi.guest_bytes);
                }
                retile_copy_ms += std::chrono::duration<double, std::milli>(
                    ComputeClock::now() - retile_copy_start).count();
            } else if (r->tile_mode && prosper::gpu::volume_layout_applies(
                                           *r, static_cast<uint32_t>(guest_texel))) {
                if (!prosper::gpu::tile_volume_source(destination, bi.guest_bytes, layout_source,
                                                      *r, static_cast<uint32_t>(guest_texel))) {
                    readback_ok = false;
                    ctx.unmap_memory(staging_memory[i]);
                    break;
                }
            } else if (array_image && r->depth > 1) {
                const size_t linear_slice = static_cast<size_t>(r->width) * r->height * guest_texel;
                const size_t selected_slice = r->in_mip_tail
                    ? r->mip_tail_bytes
                    : (r->tile_mode
                           ? tiled_surface_bytes(r->width, r->height, r->tile_mode, 0,
                                                 static_cast<uint32_t>(guest_texel))
                           : (r->layer_stride_bytes
                                  ? linear_array_surface_bytes(
                                        *r, static_cast<uint32_t>(guest_texel))
                                  : linear_slice));
                const size_t layer_stride = r->layer_stride_bytes
                    ? r->layer_stride_bytes : selected_slice;
                for (uint32_t layer = 0; layer < r->depth; ++layer) {
                    uint8_t* layer_base = destination + layer_stride * layer;
                    if (!r->tile_mode) {
                        const size_t row_pitch = r->layer_stride_bytes
                            ? linear_array_row_pitch(
                                  *r, static_cast<uint32_t>(guest_texel))
                            : static_cast<size_t>(r->width) * guest_texel;
                        for (uint32_t y = 0; y < r->height; ++y)
                            std::memcpy(
                                layer_base + r->layer_mip_offset_bytes + y * row_pitch,
                                layout_source + linear_slice * layer +
                                    static_cast<size_t>(y) * r->width * guest_texel,
                                static_cast<size_t>(r->width) * guest_texel);
                    } else if (r->in_mip_tail) {
                        tile_surface_level(
                            layer_base, r->mip_tail_bytes,
                            layout_source + linear_slice * layer,
                            r->width, r->height, r->tile_mode,
                            static_cast<uint32_t>(guest_texel), r->mip_tail_x, r->mip_tail_y);
                    } else {
                        tile_surface(
                            layer_base + r->layer_mip_offset_bytes,
                            layout_source + linear_slice * layer,
                            r->width, r->height, r->tile_mode, 0,
                            static_cast<uint32_t>(guest_texel));
                    }
                }
            } else if (r->tile_mode && r->in_mip_tail) {
                tile_surface_level(destination, bi.guest_bytes, layout_source,
                                   r->width, r->height, r->tile_mode,
                                   static_cast<uint32_t>(guest_texel),
                                   r->mip_tail_x, r->mip_tail_y);
            } else if (r->tile_mode) {
                tile_surface(destination, layout_source, r->width, r->height, r->tile_mode, 0,
                             static_cast<uint32_t>(guest_texel));
            } else if (bi.guest_row_pitch) {
                const size_t row_bytes = static_cast<size_t>(r->width) * guest_texel;
                copy_linear_rows(destination, bi.guest_row_pitch, layout_source, row_bytes,
                                 row_bytes, r->height);   // padding keeps the guest's bytes
            }
            const auto layout_done = ComputeClock::now();
            pack_ms += std::chrono::duration<double, std::milli>(pack_done - pack_start).count();
            layout_ms += std::chrono::duration<double, std::milli>(layout_done - pack_done).count();
            if (trace) bi.after_hash = fnv1a(guest_layout_bytes, bi.guest_bytes);
            if (!deferred_bytes && !bi.tail_store) {
                prosper::host::note_eager_guest_writeback(bi.guest_bytes);
                prosper::frontend::host_image_census().note("storage-store", *r, bi.guest_bytes,
                                                            bi.retile_buffer ? "tiled-by-gpu"
                                                                             : "tiled-by-cpu");
            }
            const auto notify_start = ComputeClock::now();
            // Name the writer. "a guest write covers this surface" and "prosper's own compute
            // writeback covers this surface" are different facts, and only the second says the
            // emulator is invalidating its own caches. Everything reaching the DS invalidation path
            // used to report the default `gpu`, which cannot distinguish them.
            set_guest_gpu_write_origin("compute-writeback(image-guest-bytes)");
            notify_output_write(r, destination, bi.guest_bytes);
            set_guest_gpu_write_origin(nullptr);
            prosper::host::gpu_result_read_census_publish(
                reinterpret_cast<uintptr_t>(destination), bi.guest_bytes,
                bi.retile_buffer ? GpuResultKind::GuestLayoutImage : GpuResultKind::PackedImage);
            if (!r->host_data && writer_provenance_enabled())
                record_guest_write(GuestWriterKind::ComputeBuffer,
                                   r->gpu_addr, bi.guest_bytes,
                                   item.submit_no, item.dispatch_index,
                                   item.command_order, item.code_addr);
            if (bi.dcc_metadata && bi.dcc_metadata_bytes) {
                if (!g_leave_next_dcc_metadata_compressed_for_test.exchange(
                        false, std::memory_order_acq_rel))
                    prosper::frontend::publish_uncompressed_storage_dcc(
                        *r, {bi.dcc_metadata, bi.dcc_metadata_bytes}, item, bi.binding, trace);
                else if (trace)
                    std::fprintf(stderr,
                                 "[compute]   injected unresolved DCC writeback binding=%u\n",
                                 bi.binding);
            }
            if (bi.mirror_destination_recorded) {
                // Authority is restored after ALL image writebacks, including the unchanged-result
                // branches above that intentionally continue before reaching this point.
            } else if (bi.mirror_result_to_imported) {
                const BoundImage& mirror = images[bi.seed_from_imported];
                notify_live_render_target_image_written(
                    {.gpu_addr = r->gpu_addr,
                     .width = mirror.imported_width,
                     .height = mirror.imported_height,
                     .format = mirror.imported_pixel_format,
                     .guest_memory_current = prosper::frontend::live_target_is_wide_unorm(
                         mirror.imported_pixel_format)});
                if (trace)
                    std::fprintf(stderr,
                                 "[compute]   mirrored storage result into renderer RTT "
                                 "binding=%u addr=0x%llx extent=%ux%u\n",
                                 bi.binding, (unsigned long long)r->gpu_addr,
                                 mirror.imported_width, mirror.imported_height);
            } else if (layout_source) {
                LiveTargetPixelFormat target_format{};
                if (prosper::frontend::renderer_takes_cpu_snapshot(bi, *r, target_format)) {
                    if (!state.settle()) {
                        ctx.unmap_memory(staging_memory[i]);
                        readback_ok = false;
                        break;
                    }
                    // This snapshot is distinct from architectural guest writeback. This
                    // opt-in per-record diagnostic is intrusive: it times allocation plus copy
                    // and writes one line per snapshot. Bound its observation window externally.
                    static const bool publication_census =
                        std::getenv("PROSPER_CPU_RTT_PUBLICATION_CENSUS") != nullptr;
                    const auto publication_start = publication_census
                        ? ComputeClock::now() : ComputeClock::time_point{};
                    static const bool snapshot_pool_enabled =
                        std::getenv("PROSPER_NO_CPU_RTT_SNAPSHOT_POOL") == nullptr;
                    static CpuRttSnapshotPool snapshot_pool([] {
                        const uint64_t mib = prosper::diag::env_u64_or_default_capped(
                            "PROSPER_CPU_RTT_SNAPSHOT_POOL_MB",
                            std::getenv("PROSPER_CPU_RTT_SNAPSHOT_POOL_MB"), 128ULL,
                            SIZE_MAX / (1024ULL * 1024ULL), "MiB");
                        return static_cast<size_t>(mib * 1024ULL * 1024ULL);
                    }());
                    CpuRttSnapshot snapshot = prosper::frontend::copy_cpu_rtt_snapshot(
                        snapshot_pool, snapshot_pool_enabled, layout_source, linear_bytes);
                    if (publication_census) {
                        const auto materialize_ms = std::chrono::duration<double, std::milli>(
                            ComputeClock::now() - publication_start).count();
                        std::fprintf(stderr,
                                     "[compute-cpu-rtt-publication] code=0x%llx submit=%llu "
                                     "dispatch=%llu binding=%u addr=0x%llx fmt=%u comps=%u tile=%u "
                                     "extent=%ux%u linear-bytes=%zu guest-bytes=%zu "
                                     "gpu-retile=%u direct-retile=%u pool-enabled=%u pool-hit=%u "
                                     "materialize_ms=%.3f\n",
                                     (unsigned long long)item.code_addr,
                                     (unsigned long long)item.submit_no,
                                     (unsigned long long)item.dispatch_index, bi.binding,
                                     (unsigned long long)r->gpu_addr,
                                     (unsigned)r->format, r->num_components, r->tile_mode,
                                     r->width, r->height, linear_bytes, bi.guest_bytes,
                                     bi.retile_buffer ? 1u : 0u, bi.direct_retile ? 1u : 0u,
                                     snapshot_pool_enabled ? 1u : 0u, snapshot.reused ? 1u : 0u,
                                     materialize_ms);
                    }
                    notify_live_render_target_image_written(
                        {.gpu_addr = r->gpu_addr,
                         .width = r->width,
                         .height = r->height,
                         .format = target_format,
                         .linear_pixels = std::move(snapshot.pixels),
                         .guest_memory_current =
                             prosper::frontend::result_is_also_in_guest_memory(bi, *r)});
                    if (trace)
                        std::fprintf(
                            stderr,
                            "[compute]   published linear storage result into renderer RTT "
                            "binding=%u addr=0x%llx extent=%ux%u format=%u\n",
                            bi.binding, (unsigned long long)r->gpu_addr, r->width, r->height,
                            static_cast<unsigned>(target_format));
                }
            }
            const auto notify_done = ComputeClock::now();
            bool retain_gpu_result_baseline = false;
            bool promoted_after_writeback = false;
            bool renderer_result_retained = false;
            const bool final_dcc_cache_safe = bi.dcc_metadata && bi.dcc_metadata_bytes &&
                std::all_of(bi.dcc_metadata, bi.dcc_metadata + bi.dcc_metadata_bytes,
                            [](uint8_t value) { return value == 0xff; });
            const auto cache_scan_done = ComputeClock::now();
            auto cache_before_result = cache_scan_done;
            if (bi.renderer_seeded_result_candidate &&
                (!r->compression_enabled || final_dcc_cache_safe) &&
                bi.image && bi.memory && bi.allocation_bytes &&
                ctx.replace_or_retain_image(bi.cache_key, bi.image, bi.memory,
                                            bi.allocation_bytes, nullptr)) {
                // Publication below still waits for every writeback to succeed. Failure cleanup
                // invalidates a retained entry, and replacement refuses a pinned prior owner.
                // Linux validates through the journal/watch; Windows publication installs the
                // existing exact guest mirror before authorizing a later transfer.
                bi.cache_candidate = true;
                bi.persistent = true;
                promoted_after_writeback = true;
                renderer_result_retained = true;
            }
            if (bi.post_writeback_promotion_candidate && final_dcc_cache_safe) {
                const uint8_t* retained_source =
                    bi.deferred_version || bi.tail_store ||
                            (adaptive_storage_result_validation_enabled() &&
                             cold_storage_result_snapshot_can_defer(
                                 r->host_data != nullptr, bi.storage_write_only, bi.guest_bytes,
                                 cold_storage_result_snapshot_defer_min_bytes()))
                        ? nullptr
                        : guest_layout_bytes;
                if (bi.forced_seed_allocation_reused) {
                    // The exact cache entry was already pinned and forcibly reseeded before this
                    // dispatch. Successful writeback plus the final all-uncompressed metadata scan
                    // may now restore source/transfer authority without replacing its allocation.
                    bi.cache_candidate = true;
                    g_dcc_post_writeback_promotions.fetch_add(
                        1, std::memory_order_relaxed);
                    if (trace)
                        std::fprintf(stderr,
                                     "[compute]   promoted reused post-writeback DCC storage "
                                     "image binding=%u addr=0x%llx allocation=%llu\n",
                                     bi.binding, (unsigned long long)r->gpu_addr,
                                     (unsigned long long)bi.allocation_bytes);
                } else if (bi.image && bi.memory && bi.allocation_bytes &&
                    ctx.replace_or_retain_image(
                        bi.cache_key, bi.image, bi.memory,
                        bi.allocation_bytes, retained_source)) {
                    bi.cache_candidate = true;
                    bi.persistent = true;
                    promoted_after_writeback = true;
                    g_dcc_post_writeback_promotions.fetch_add(
                        1, std::memory_order_relaxed);
                    if (trace)
                        std::fprintf(stderr,
                                     "[compute]   promoted post-writeback DCC storage image "
                                     "binding=%u addr=0x%llx allocation=%llu\n",
                                     bi.binding, (unsigned long long)r->gpu_addr,
                                     (unsigned long long)bi.allocation_bytes);
                }
            }
            if (bi.forced_seed_allocation_reused && !final_dcc_cache_safe)
                ctx.invalidate_cached_image_source(bi.cache_key);
            if (bi.cache_candidate && !bi.final_output_conflict) {
                if (bi.persistent && !promoted_after_writeback && bi.tail_store) {
                    ctx.note_result_stored_in_place(bi.cache_key);
                } else if (bi.persistent && !promoted_after_writeback) {
                    // Successful writeback establishes the new packed-input authority. A missing
                    // optional source snapshot is safe: the next acquisition must either validate
                    // current bytes by journal/watch or upload them. It never implies full coverage.
                    const size_t linear_slice = (array_image && r->depth > 1)
                        ? (static_cast<size_t>(r->width) * r->height * guest_texel) : 0;
                    const size_t selected_slice = (array_image && r->depth > 1)
                        ? (r->in_mip_tail
                               ? r->mip_tail_bytes
                               : (r->tile_mode
                                      ? tiled_surface_bytes(r->width, r->height, r->tile_mode, 0,
                                                            static_cast<uint32_t>(guest_texel))
                                      : (r->layer_stride_bytes
                                             ? linear_array_surface_bytes(
                                                   *r, static_cast<uint32_t>(guest_texel))
                                             : linear_slice)))
                        : 0;
                    const size_t layer_stride = (array_image && r->depth > 1)
                        ? (r->layer_stride_bytes ? r->layer_stride_bytes : selected_slice) : 0;
                    static const bool watch_backed_snapshot_skip_enabled =
                        std::getenv("PROSPER_NO_DCC_WATCH_BACKED_SNAPSHOT_SKIP") == nullptr;
                    bi.watch_backed_snapshot_skip_requested =
                        bi.forced_seed_allocation_reused &&
                        watch_backed_snapshot_skip_enabled;
                    ctx.validate_cached_image_source(
                        bi.cache_key, guest_layout_bytes, bi.gpu_result_unchanged,
                        !bi.storage_write_only,
                        bi.storage_write_only && bi.native_float_storage && r->img_dim == 2 &&
                            native_3d_transfer_enabled(),
                        bi.graphics_sampled_usage && bi.exact_storage_bytes(), r->depth, ~0ULL,
                        layer_stride, selected_slice, &bi.watch_backed_snapshot_skip_requested,
                        bi.deferred_version);
                } else if (!bi.persistent && bi.image && bi.memory && bi.allocation_bytes &&
                           ctx.retain_image(
                               bi.cache_key, bi.image, bi.memory, bi.allocation_bytes,
                               bi.deferred_version || bi.tail_store ||
                                       (adaptive_storage_result_validation_enabled() &&
                                        cold_storage_result_snapshot_can_defer(
                                            r->host_data != nullptr, bi.storage_write_only,
                                            bi.guest_bytes,
                                            cold_storage_result_snapshot_defer_min_bytes()))
                                   ? nullptr
                                   : guest_layout_bytes)) {
                    bi.persistent = true;
                    if (trace)
                        std::fprintf(stderr,
                                     "[compute]   retained storage image binding=%u "
                                     "addr=0x%llx allocation=%llu\n",
                                     bi.binding, (unsigned long long)r->gpu_addr,
                                     (unsigned long long)bi.allocation_bytes);
                }
                // An aligned exact result is retained as the staging buffer immediately below.
                // Copying it into a host vector first only to clear that vector after ownership
                // transfer is pure churn (66.4 MiB for a native 4K RGBA16F target). Unavailable GPU
                // setup keeps the exact current host fallback; a failed ownership attempt invalidates
                // any older fallback so the next dispatch takes the ordinary writeback path.
                cache_before_result = ComputeClock::now();
                const bool force_host_result_fallback =
                    !renderer_result_retained && bi.persistent &&
                    !bi.result_baseline && bi.exact_result_bytes &&
                    !(bi.exact_result_bytes & 15u) &&
                    g_force_next_image_result_host_fallback_for_test.exchange(
                        false, std::memory_order_acq_rel);
                // No baseline from a dispatch that still runs: the next one could replace it while
                // the GPU has it. Such a result is not compared either.
                retain_gpu_result_baseline =
                    !renderer_result_retained && !state.running && bi.persistent &&
                    !bi.result_baseline && bi.exact_result_bytes <= max_gpu_compare_image_bytes() &&
                    ctx.result_compare_group_count(bi.exact_result_bytes) &&
                    !force_host_result_fallback && ctx.prepare_compare_pipeline();
                // This result serves later consumers; the next renderer producer still seeds a
                // private image. A second result baseline would add a full-image copy without
                // enabling repeated-output comparison on that producer.
                if (!renderer_result_retained && bi.persistent && !retain_gpu_result_baseline &&
                    !state.running &&
                    (force_host_result_fallback ||
                     bi.exact_result_bytes <= max_gpu_compare_image_bytes()))
                    ctx.remember_cached_image_result(
                        bi.cache_key, native_texels,
                        static_cast<size_t>(bi.exact_result_bytes));
            }
            if (bi.persistent) {
                if (state.running) ctx.drop_cached_image_snapshot(bi.cache_key);
                ctx.note_cached_image_content(bi.cache_key, {.version = bi.deferred_version});
            }
            const auto cache_done = ComputeClock::now();
            if (!bi.linear_on_device) ctx.unmap_memory(staging_memory[i]);
            VkBuffer& result = bi.linear_on_device ? bi.retile_device_linear.buffer : staging[i];
            VkDeviceMemory& result_memory =
                bi.linear_on_device ? bi.retile_device_linear.memory : staging_memory[i];
            const VkBuffer retained_result = result;
            if (retain_gpu_result_baseline &&
                ctx.retain_cached_image_result_buffer(bi.cache_key, result, result_memory,
                                                      bi.linear_on_device
                                                          ? bi.retile_device_linear.bytes
                                                          : bi.staging_allocation_bytes,
                                                      bi.exact_result_bytes)) {
                bi.result_baseline = retained_result;
                if (trace)
                    std::fprintf(stderr,
                                 "[compute]   retained exact GPU result baseline binding=%u "
                                 "addr=0x%llx bytes=%zu\n",
                                 bi.binding, (unsigned long long)r->gpu_addr, linear_bytes);
            }
            const auto image_writeback_done = ComputeClock::now();
            const auto image_milliseconds = [](auto begin, auto end) {
                return std::chrono::duration<double, std::milli>(end - begin).count();
            };
            image_map_ms += image_milliseconds(map_start, map_done);
            image_prepare_ms += image_milliseconds(map_done, prepare_done);
            image_watch_ms += image_milliseconds(prepare_done, watch_done);
            image_notify_ms += image_milliseconds(notify_start, notify_done);
            image_cache_ms += image_milliseconds(notify_done, cache_done);
            if (image_timing)
                std::fprintf(stderr,
                             "[compute-image-writeback] code=0x%llx hash=0x%016llx "
                             "binding=%u addr=0x%llx skipped=0 "
                             "fmt=%u comps=%u tile=%u bytes=%zu alias-admitted=%u alias-writeback=%u cache-hit=%u write-only=%u "
                             "poison=%u gpu-retile=%u direct-retile=%u dim=%u layers=%u texel-depth=%u "
                             "renderer-result-retained=%u "
                             "in-tail=%u tail-x=%u tail-y=%u tail-bytes=%llu "
                             "map_ms=%.3f prepare_ms=%.3f watch_ms=%.3f "
                             "pack_ms=%.3f layout_ms=%.3f notify_ms=%.3f cache_ms=%.3f "
                             "cache_dcc_scan_ms=%.3f cache_authority_ms=%.3f cache_result_ms=%.3f "
                             "total_ms=%.3f\n",
                             (unsigned long long)item.code_addr,
                             (unsigned long long)timing_program_hash, bi.binding,
                             (unsigned long long)r->gpu_addr, (unsigned)r->format, nc,
                             r->tile_mode, bi.guest_bytes,
                             alias_writeback_candidate ? 1u : 0u, alias_writeback_used ? 1u : 0u,
                             image_cache_hit ? 1u : 0u,
                             bi.storage_write_only ? 1u : 0u, 0u, bi.retile_buffer ? 1u : 0u, bi.direct_retile ? 1u : 0u,
                             r->img_dim, bi.array_layers, bi.texel_depth,
                             renderer_result_retained ? 1u : 0u,
                             r->in_mip_tail ? 1u : 0u, r->mip_tail_x, r->mip_tail_y,
                             (unsigned long long)r->mip_tail_bytes,
                             image_milliseconds(map_start, map_done),
                             image_milliseconds(map_done, prepare_done),
                             image_milliseconds(prepare_done, watch_done),
                             image_milliseconds(pack_start, pack_done),
                             image_milliseconds(pack_done, layout_done),
                             image_milliseconds(notify_start, notify_done),
                             image_milliseconds(notify_done, cache_done),
                             image_milliseconds(notify_done, cache_scan_done),
                             image_milliseconds(cache_scan_done, cache_before_result),
                             image_milliseconds(cache_before_result, cache_done),
                             image_milliseconds(image_writeback_start, image_writeback_done));
        }
        writeback_images_ms = std::chrono::duration<double, std::milli>(
            ComputeClock::now() - writeback_images_start).count();
        if (!readback_ok) return;
        const auto writeback_publish_start = ComputeClock::now();
        if (g_before_image_publish_observer_for_test)
            g_before_image_publish_observer_for_test();
        // Every storage image is back in GENERAL, all exact guest writebacks/notifications have
        // completed, and a failed dispatch cannot reach here. Native results may seed a later
        // sampled cache with a device-local copy; exact 2D/3D images created with SAMPLED usage may
        // also be exported directly to graphics. Raw interchange images are compatible with neither.
        for (const BoundImage& image : images) {
            if (!image.storage_writeback || image.final_output_conflict) continue;
            const auto image_publish_start = image_timing ? ComputeClock::now() : ComputeClock::time_point{};
            const bool unique = image.alias_of == SIZE_MAX;
            const bool native_exact_storage = image.native_float_storage ||
                image.native_uint_storage || image.packed_r11_storage;
            const bool publish_eligible = native_exact_storage && unique &&
                image.cache_candidate && image.persistent;
            const auto transfer_start = image_timing ? ComputeClock::now() : ComputeClock::time_point{};
            const bool graphics_export_candidate = publish_eligible && image.graphics_sampled_usage;
            if (image.watch_backed_snapshot_skip_requested && !graphics_export_candidate)
                ctx.invalidate_cached_image_source(image.cache_key);
            bool authorized = publish_eligible &&
                ctx.authorize_cached_image_compute_transfer(image.cache_key);
            const double transfer_ms = image_timing
                ? std::chrono::duration<double, std::milli>(ComputeClock::now() - transfer_start).count()
                : 0.0;
            // Renderer-result retention serves the ordered handoff to the next dispatch or draw.
            // Its entries are replaced by every dispatch, and a full guest-page watch for each cost
            // more than the conversion it avoided. So they have none: draws of the same submission
            // may borrow them on the journal's word (Kena's fog volumes: cleared by a dispatch,
            // then drawn into), and a borrower without current authority falls back to ordinary
            // guest preparation. An image that draws of later submissions ask for gets its watch then
            // (Kena's light volumes, whose result no hidden page stands for when the GPU stores it).
            const auto export_start = image_timing ? ComputeClock::now() : ComputeClock::time_point{};
            double export_watch_ms = 0.0;
            bool export_watch_had = false;
            bool export_watch_rearmed = false;
            const bool graphics_export_authorized =
                graphics_export_candidate &&
                ctx.authorize_cached_image_export(
                    image.cache_key, item.command_order, image_timing ? &export_watch_ms : nullptr,
                    image_timing ? &export_watch_had : nullptr,
                    image_timing || image.watch_backed_snapshot_skip_requested
                        ? &export_watch_rearmed
                        : nullptr,
                    image.watch_backed_snapshot_skip_requested,
                    image.renderer_seeded_result_candidate);
            if (image.watch_backed_snapshot_skip_requested && !graphics_export_authorized) {
                ctx.invalidate_cached_image_source(image.cache_key);
                authorized = false;
            }
            const double export_ms = image_timing
                ? std::chrono::duration<double, std::milli>(ComputeClock::now() - export_start).count()
                : 0.0;
            transfer_gate_census.record_storage_publish(
                transfer_gate_observation.role, native_exact_storage, unique,
                image.cache_candidate, image.persistent, authorized);
            if (authority_observation.selected && unique && image.resource) {
                authority_census.record_selected_storage_output(
                    item, image.binding,
                    ShadowComputeAuthorityRange::from(
                        image.resource->gpu_addr, image.guest_bytes),
                    authorized);
            }
            // #3307: the producer half of the borrow partition. Without it, a consumer that finds
            // no cache entry cannot tell a producer that declined to publish from a producer that
            // published under a different key.
            prosper::frontend::ComputeImagePublishInputs publish_gates;
            publish_gates.native_exact_storage = native_exact_storage;
            publish_gates.unique = unique;
            publish_gates.cache_candidate = image.cache_candidate;
            publish_gates.persistent = image.persistent;
            publish_gates.graphics_sampled_usage = image.graphics_sampled_usage;
            publish_gates.export_authorized = graphics_export_authorized;
            g_image_borrow_census.record_publish(
                prosper::frontend::classify_compute_image_publish(publish_gates));
            if (image_timing && image.resource)
                std::fprintf(stderr,
                             "[compute-publish] code=0x%llx hash=0x%016llx binding=%u "
                             "addr=0x%llx bytes=%zu eligible=%u transfer=%u export=%u "
                             "transfer_ms=%.3f export_ms=%.3f export_watch_ms=%.3f "
                             "watch-had=%u watch-rearmed=%u total_ms=%.3f\n",
                             (unsigned long long)item.code_addr,
                             (unsigned long long)timing_program_hash, image.binding,
                             (unsigned long long)image.resource->gpu_addr, image.guest_bytes,
                             publish_eligible ? 1u : 0u, authorized ? 1u : 0u,
                             graphics_export_authorized ? 1u : 0u,
                             transfer_ms, export_ms, export_watch_ms,
                             export_watch_had ? 1u : 0u,
                             export_watch_rearmed ? 1u : 0u,
                             std::chrono::duration<double, std::milli>(
                                 ComputeClock::now() - image_publish_start).count());
        }
        // Only completed architectural writebacks can authorize the destination image. This
        // includes exact GPU/CPU repeated-result branches: their guest bytes were already current,
        // but the command buffer still copied the full result into the pinned renderer allocation.
        for (const BoundImage& image : images) {
            if (!image.mirror_destination_recorded || image.final_output_conflict ||
                !image.resource) continue;
            const ShaderResource& r = *image.resource;
            if (r.compression_enabled &&
                (!image.dcc_metadata || !image.dcc_metadata_bytes ||
                 !std::all_of(image.dcc_metadata,
                              image.dcc_metadata + image.dcc_metadata_bytes,
                              [](uint8_t value) { return value == 0xff; })))
                continue;
            notify_live_render_target_image_written(
                {.gpu_addr = r.gpu_addr,
                 .width = image.mirror_destination.width,
                 .height = image.mirror_destination.height,
                 .format = image.mirror_destination.format,
                 .mirrored_image = image.mirror_destination.image,
                 .fresh_uninitialized = image.mirror_destination.fresh_uninitialized,
                 .guest_memory_current = prosper::frontend::live_target_is_wide_unorm(
                     image.mirror_destination.format)});
            rtt_destination_census().published.add();
            if (trace)
                std::fprintf(stderr,
                             "[compute]   mirrored exact staging result into renderer RTT "
                             "binding=%u addr=0x%llx extent=%ux%u format=%u\n",
                             image.binding, (unsigned long long)r.gpu_addr,
                             image.mirror_destination.width, image.mirror_destination.height,
                             static_cast<unsigned>(image.mirror_destination.format));
        }
        // #3915: the guest writeback is complete, so the display-buffer mirror now holds exactly
        // the bytes in guest memory. Same compressed-metadata rule as the destination mirror above:
        // a buffer whose DCC metadata still says compressed does not hold these linear bytes.
        for (BoundImage& image : images) {
            if (!image.scanout_mirror_recorded || image.final_output_conflict || !image.resource)
                continue;
            const ShaderResource& r = *image.resource;
            if (r.compression_enabled &&
                (!image.dcc_metadata || !image.dcc_metadata_bytes ||
                 !std::all_of(image.dcc_metadata,
                              image.dcc_metadata + image.dcc_metadata_bytes,
                              [](uint8_t value) { return value == 0xff; })))
                continue;
            prosper::frontend::compute_scanout_commit(image.scanout_mirror, image.guest_bytes,
                                                      r.tile_mode, item.submit_no);
            image.scanout_mirror_committed = true;
        }
        writeback_publish_ms = std::chrono::duration<double, std::milli>(
            ComputeClock::now() - writeback_publish_start).count();
        // Publish only after successful completion and every architectural writeback.
        // Baseline reclamation is independent: this proof describes the primary allocation.
        if (cached_fill_enabled && known_fill && buffers.size() == 1 && images.empty() &&
            known_fill->full_direct(buffers[0]))
            ctx.remember_cached_buffer_fill(buffers[0].cache_key, buffers[0].buffer, known_fill->pattern);
        ok = true;
        phase_marks.mark_writeback();
}

// Everything the GPU may still use of a dispatch, and the resources its bindings point into.
struct DispatchOwned {
    DispatchOwned(VulkanComputeContext& context,
                  std::shared_ptr<const prosper::gpu::ShaderResourceTable> table)
        : ctx(context), resources(std::move(table)) {}

    VulkanComputeContext& ctx;
    std::shared_ptr<const prosper::gpu::ShaderResourceTable> resources;
    std::vector<prosper::gpu::ShaderResource> buffer_resources;
    std::vector<BoundBuffer> buffers;
    std::vector<BoundImage> images;
    prosper::frontend::KeptGuestInputs kept_inputs;
    std::vector<std::shared_ptr<void>> copied_home;   // results the GPU copies ahead of it
    std::vector<VkBuffer> staging;
    std::vector<VkDeviceMemory> staging_memory;
    VkBuffer compare_flags = VK_NULL_HANDLE;
    VkDeviceMemory compare_flags_memory = VK_NULL_HANDLE;
    VkDescriptorPool compare_descriptor_pool = VK_NULL_HANDLE;
    bool compare_pool_owned_by_context = false;
    VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    bool descriptor_pool_reused = false;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool pipeline_cached = false;

    // Not in a destructor: after a lost submission the GPU may still own all of it, and it is kept.
    void release(bool ok) {
        using namespace prosper::gpu;
        if (compare_descriptor_pool && !compare_pool_owned_by_context)
            vkDestroyDescriptorPool(ctx.device, compare_descriptor_pool, nullptr);
        if (compare_flags) vkDestroyBuffer(ctx.device, compare_flags, nullptr);
        if (compare_flags_memory) ctx.release_memory(compare_flags_memory);
        if (!pipeline_cached) {
            if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
            if (pipeline_layout) vkDestroyPipelineLayout(ctx.device, pipeline_layout, nullptr);
            if (shader) vkDestroyShaderModule(ctx.device, shader, nullptr);
            if (descriptor_layout)
                vkDestroyDescriptorSetLayout(ctx.device, descriptor_layout, nullptr);
        }
        if (descriptor_pool && !descriptor_pool_reused)
            vkDestroyDescriptorPool(ctx.device, descriptor_pool, nullptr);
        for (auto& buffer : buffers) {
            if (buffer.alias_of != SIZE_MAX) continue;
            if (buffer.persistent) {
                // A failed command/submit/readback may have modified the retained host-visible
                // buffer without publishing matching guest bytes. Force exact source validation on
                // its next use rather than trusting the pre-dispatch write snapshot.
                if (!ok) ctx.invalidate_cached_buffer_source(buffer.cache_key);
                ctx.release_cached_buffer(buffer.cache_key);
                continue;
            }
            if (buffer.in_place) continue;
            if (buffer.buffer) vkDestroyBuffer(ctx.device, buffer.buffer, nullptr);
            if (buffer.memory) ctx.release_memory(buffer.memory);
        }
        for (size_t i = 0; i < images.size(); i++) {
            if (images[i].scanout_mirror.valid() && !images[i].scanout_mirror_committed)
                prosper::frontend::compute_scanout_abort(images[i].scanout_mirror);
            // A pin is taken per successful import, so it is released per import -- including for a
            // binding that a later alias check folded into an earlier one (#1095).
            if (images[i].mirror_destination.valid()) {
                if (!ok && images[i].mirror_destination_revoked) {
                    invalidate_live_render_target_image_destination(images[i].resource->gpu_addr,
                                                                    images[i].mirror_destination);
                    rtt_destination_census().failed.add();
                }
                release_live_render_target_image(images[i].resource->gpu_addr);
            }
            if (images[i].standalone_seed.valid())
                release_live_render_target_image(images[i].resource->gpu_addr);
            if (images[i].imported || images[i].depth_bits_source || images[i].color_bits_source)
                release_live_render_target_image(images[i].imported_addr);
            prosper::frontend::release_renderer_levels(images[i].layer_seeds);
            if (images[i].alias_of != SIZE_MAX) continue;
            if (images[i].sampler) vkDestroySampler(ctx.device, images[i].sampler, nullptr);
            if (images[i].view) vkDestroyImageView(ctx.device, images[i].view, nullptr);
            images[i].each_borrowed_seed([&](const auto& key) { ctx.release_cached_image(key); });
            if (images[i].persistent) {
                // A failed submit/readback can leave the retained VkImage and its exact-result
                // baseline newer than guest memory. Force the retry to upload and publish again;
                // otherwise it could compare against that newer baseline and skip forever.
                if (!ok) ctx.invalidate_cached_image_source(images[i].cache_key);
                ctx.release_cached_image(images[i].cache_key);
            } else {
                // An imported image belongs to the live renderer: release the pin, destroy nothing.
                if (images[i].image && !images[i].imported)
                    vkDestroyImage(ctx.device, images[i].image, nullptr);
                if (images[i].memory) ctx.release_memory(images[i].memory);
            }
            ctx.release_retile_output(images[i]);
            images[i].detile_seed.release(ctx);
            if (staging[i]) vkDestroyBuffer(ctx.device, staging[i], nullptr);
            if (staging_memory[i]) ctx.release_memory(staging_memory[i]);
        }
    }
};

bool VulkanComputeContext::prepare_completion_word() {
    if (completion_memory) return true;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = sizeof(uint32_t);
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (vkCreateBuffer(device, &info, nullptr, &completion_buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, completion_buffer, &requirements);
    completion_memory =
        allocate_memory(requirements.size, host_memory_type(requirements.memoryTypeBits), true);
    void* mapped = nullptr;
    if (!completion_memory ||
        vkBindBufferMemory(device, completion_buffer, completion_memory, 0) != VK_SUCCESS ||
        map_memory(completion_memory, 0, sizeof(uint32_t), &mapped) != VK_SUCCESS) {
        vkDestroyBuffer(device, completion_buffer, nullptr);
        completion_buffer = VK_NULL_HANDLE;
        if (completion_memory) release_memory(completion_memory);
        completion_memory = VK_NULL_HANDLE;
        return false;
    }
    completion_word = ::new (mapped) std::atomic<uint32_t>(0);
    prosper::host::set_gpu_completion_word(completion_word);
    return true;
}

uint32_t VulkanComputeContext::record_completion_number(VkCommandBuffer command) {
    const uint32_t number = ++last_dispatch_number;
    VkMemoryBarrier all{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    all.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    all.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                         &all, 0, nullptr, 0, nullptr);
    vkCmdFillBuffer(command, completion_buffer, 0, sizeof(uint32_t), number);
    prosper::gpu::record_host_read_barrier(command, completion_buffer);
    return number;
}

bool VulkanComputeContext::retire_chained(bool wait, size_t leave) {
    bool any = false;
    while (!chained.empty() && !completion_unproven) {
        ChainedDispatch& oldest = chained.front();
        VkResult result =
            prosper::gpu::queue_submitter().fence_status(device, oldest.objects.dispatch_fence);
        if (result == VK_NOT_READY) {
            if (!wait || chained.size() <= leave) break;
            const auto start = std::chrono::steady_clock::now();
            const prosper::diagnostics::perf::GpuWaitReason waits("room for the next dispatch");
            const auto stage = prosper::diagnostics::perf::SubmitStageScope::within(
                prosper::diagnostics::perf::SubmitStage::GpuWait);
            result = prosper::gpu::queue_submitter().wait_for_fence(
                device, oldest.objects.dispatch_fence, 30ull * 1000 * 1000 * 1000);
            prosper::host::note_gpu_completion_wait(
                prosper::host::GpuCompletionReader::Retire,
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now() - start)
                                          .count()));
        }
        if (result != VK_SUCCESS) {
            // The guest was already told that these ran, so nothing after them can be trusted. The
            // GPU may still use everything they hold: it stays.
            device_lost = true;
            completion_unproven = true;
            // Earlier work may still be running, and the process is about to end.
            if (prosper::gpu_submit_gate_shutting_down()) return any;
            prosper::frontend::note_dispatch_unfinished(
                oldest.program, oldest.submit_no, oldest.command_order, result, chained.size() - 1);
            prosper::host::set_gpu_completion_word(nullptr);   // nobody waits for them any more
            return any;
        }
        prosper::host::drop_pending_gpu_writes(oldest.number);
        if (oldest.timed) note_dispatch_time(oldest.objects);
        ChainedDispatch done = std::move(oldest);
        chained.pop_front();
        done.owned->release(true);
        idle_objects.push_back(done.objects);
        any = true;
    }
    return any;
}

// Whether the rest of a dispatch can be done while the GPU still works on it: nothing of the result
// is read by the CPU. Where this is wrong, the tail settles the dispatch first, so a mistake costs a
// wait and nothing else.
static bool may_be_chained(const VulkanComputeContext& ctx, const prosper::gpu::ComputeItem& item) {
    // Draws on another device cannot be ordered behind a dispatch on this one.
    return item.may_be_chained &&
           (ctx.borrowed || g_chain_on_own_device_for_test.load(std::memory_order_relaxed));
}
static prosper::frontend::WhyWaited why_not_chained(const VulkanComputeContext& ctx,
                                                    const prosper::gpu::ComputeItem& item,
                                                    const DispatchOwned& owned) {
    if (!may_be_chained(ctx, item)) return {.text = "its place in the submission"};
    if (!ctx.completion_memory) return {.text = "no completion numbers"};
    return prosper::frontend::why_results_need_a_wait(owned.buffers, owned.images);
}
static bool can_be_chained(const VulkanComputeContext& ctx, const prosper::gpu::ComputeItem& item,
                           const DispatchOwned& owned) {
    return !why_not_chained(ctx, item, owned);
}

bool execute_item(VulkanComputeContext& ctx, const prosper::gpu::ComputeItem& item,
                  const KnownFillProof* known_fill = nullptr) {
    using namespace prosper::gpu;
    using ComputeClock = std::chrono::steady_clock;
    static const bool rgba16_compute_rtt_mirror_disabled =
        std::getenv("PROSPER_NO_RGBA16_COMPUTE_RTT_MIRROR") != nullptr;
    auto decline = [&item](const char* reason) {
        report_compute_decline(item, reason);
        return false;
    };
    // #3656: a dispatch whose workgroup counts are produced on the device. Either the argument range
    // is covered by an authoritative retained GPU buffer (device route: the counts are never read on
    // the CPU) or the host resolves the triplet exactly as the executor used to and dispatches
    // directly. The pin is released on every exit, including the early declines further down.
    struct IndirectArgumentPin {
        VulkanComputeContext& ctx;
        ComputeBufferCacheKey key{};
        bool held = false;
        ~IndirectArgumentPin() { if (held) ctx.release_cached_buffer(key); }
    } indirect_pin{ctx};
    VkBuffer indirect_args_buffer = VK_NULL_HANDLE;
    VkDeviceSize indirect_args_offset = 0;
    bool device_indirect = false;
    std::optional<prosper::frontend::DispatchRepeat> repeat;
    if (item.indirect_args_addr) {
        constexpr uint64_t kArgumentBytes = 3u * sizeof(uint32_t);
        // The executor already refused an aliasing table; a replayed or hand-built item has not been
        // through it, so the backend states the same condition for itself. A dispatch that could
        // rewrite its own counts, or whose range is image-backed, takes the host route.
        const bool aliases_resource = item.resources &&
            !prosper::gpu::compute_address_window_hits(
                *item.resources, item.indirect_args_addr, kArgumentBytes).empty();
        if (!aliases_resource && ctx.prepare_indirect_dispatch() &&
            ctx.pin_authoritative_indirect_arguments(item.indirect_args_addr, kArgumentBytes,
                                                     indirect_pin.key, indirect_args_buffer,
                                                     indirect_args_offset)) {
            indirect_pin.held = true;
            device_indirect = true;
        }
        if (!device_indirect) {
            prosper::frontend::indirect_dispatch_backend_stats().host_fallbacks.fetch_add(
                1, std::memory_order_relaxed);
            if (!prosper::gpu::guest_readable(item.indirect_args_addr,
                                              static_cast<uint32_t>(kArgumentBytes)) ||
                (item.indirect_args_addr & 3u))
                return decline("indirect-arguments-unreadable");
            uint32_t counts[3] = {};
            std::memcpy(counts, reinterpret_cast<const void*>(
                                    static_cast<uintptr_t>(item.indirect_args_addr)),
                        sizeof(counts));
            if (!counts[0] || !counts[1] || !counts[2]) return true;   // zero groups: hardware no-op
            prosper::gpu::ComputeItem resolved = item;
            resolved.indirect_args_addr = 0;
            resolved.launch.groups_x = counts[0];
            resolved.launch.groups_y = counts[1];
            resolved.launch.groups_z = counts[2];
            const auto extent = [](uint32_t groups, uint32_t local) {
                return static_cast<uint32_t>(std::min<uint64_t>(
                    static_cast<uint64_t>(groups) * local, UINT32_MAX));
            };
            resolved.launch.threads_x = extent(counts[0], resolved.launch.local_x);
            resolved.launch.threads_y = extent(counts[1], resolved.launch.local_y);
            resolved.launch.threads_z = extent(counts[2], resolved.launch.local_z);
            return execute_item(ctx, resolved, known_fill);
        }
    }
    // Phase markers are set in order as execute_item() passes each boundary. A `break` out of the
    // do/while below leaves every later marker UNSET, so they are optional rather than defaulted to
    // phase_start: a defaulted marker made the interval spanning the break negative and booked the
    // whole item to cleanup, which read as "teardown is the cost" on every failed dispatch (#3461).
    // See attribute_compute_phases() for how the intervals are then formed.
    const auto phase_start = ComputeClock::now();
    prosper::frontend::ComputePhaseMarks phase_marks;
    double pack_ms = 0.0;
    double layout_ms = 0.0;
    // layout_ms covers BOTH arms of the publication branch below, and they are different work: a
    // GPU-retiled result is copied out of the retile buffer (a straight memcpy of the image), while a
    // declined one is tiled on the CPU. Reading the total as "CPU tiling cost" overstates it by
    // whatever fraction was admitted -- on the hot Sonic program the census says 60% is admitted.
    double retile_copy_ms = 0.0;
    double writeback_prepare_ms = 0.0;
    double writeback_buffers_ms = 0.0;
    double writeback_images_ms = 0.0;
    double writeback_publish_ms = 0.0;
    double image_map_ms = 0.0;
    double image_prepare_ms = 0.0;
    double image_watch_ms = 0.0;
    double image_notify_ms = 0.0;
    double image_cache_ms = 0.0;
    // PROSPER_LOAD_COMPUTE_SPIRV=[<code_addr>:]<file>: replace a recompiled module with the file's
    // contents before pipeline creation -- A/B a hand-written shader against the live game with
    // bindings and layouts exactly as the title realizes them (#2985; recovered from #2984 via
    // #3033). The descriptor layout still reflects the ORIGINAL module, so an override has to keep
    // the same interface or pipeline creation fails.
    //
    // Two changes from the form this arrived in, both because execute_item runs PER DISPATCH:
    //
    //   * The file is read ONCE. As recovered it called getenv and re-read the file from disk inside
    //     this function, so a title dispatching a few hundred times a second re-read it that often --
    //     and the instrument's own I/O would then be inside whatever it was used to measure.
    //   * The optional <code_addr>: prefix targets ONE program. Without it the override replaces
    //     EVERY compute module in the process, which is rarely what an A/B wants and silently breaks
    //     every other shader in the title. The address is the same selector PROSPER_COMPUTELOG_CODE
    //     and PROSPER_COMPUTE_TIMING_CODE already take, so a program identified with one of those can
    //     be overridden with this.
    //
    // Setting the targeted form from an MSYS/Git-Bash shell needs care, because <addr>:<path> looks
    // like a colon-separated PATH list and the shell rewrites the elements: the value arrives as
    // `/c/Users/...` instead of `C:/Users/...` and the open fails on a path that looks correct in the
    // error message. Use a Windows-style path and MSYS2_ARG_CONV_EXCL='*', or set the variable from
    // PowerShell. The untargeted form has no colon and is not affected.
    struct SpirvOverride {
        std::vector<uint32_t> words;
        uint64_t              code_addr = 0;
        bool                  targeted  = false;
        SpirvOverride() {
            const char* spec = std::getenv("PROSPER_LOAD_COMPUTE_SPIRV");
            if (!spec || !*spec) return;
            const char* path = spec;
            // A colon separates a target only when everything before it parses whole as a number;
            // otherwise it is a drive letter or part of the path.
            // A colon separates a target only when everything before it parses STRICTLY as an
            // unsigned number; otherwise it is a drive letter or part of the path. Parsed with
            // parse_compute_timing_selector_u64 (compute_timing_selector.hpp, already included at
            // the top of this file) rather than strtoull, and the difference is not cosmetic:
            // strtoull accepts a sign, leading whitespace and an EMPTY prefix, so `:/tmp/x.spv`
            // would have armed a target of 0 silently. That is the shape that header exists to
            // prevent -- its own comment says a mistyped identity must not look armed -- and it is
            // the parser both selectors this reuses already take. A non-numeric prefix (the `C` in
            // `C:/x.spv`) is simply not a target.
            if (const char* colon = std::strchr(spec, ':')) {
                const std::string prefix(spec, (size_t)(colon - spec));
                const auto parsed =
                    prosper::frontend::parse_compute_timing_selector_u64(prefix.c_str());
                if (parsed.accepted()) {
                    code_addr = parsed.value; targeted = true; path = colon + 1;
                }
            }
            FILE* fh = std::fopen(path, "rb");
            if (!fh) {
                std::fprintf(stderr, "[compute] SPIR-V override %s could not be opened\n", path);
                return;
            }
            uint32_t word;
            while (std::fread(&word, sizeof word, 1, fh) == 1) words.push_back(word);
            std::fclose(fh);
            if (words.empty()) {
                std::fprintf(stderr, "[compute] SPIR-V override %s is empty; ignored\n", path);
                return;
            }
            if (targeted)
                std::fprintf(stderr, "[compute] SPIR-V override: %zu words from %s, code=0x%llx only\n",
                             words.size(), path, (unsigned long long)code_addr);
            else
                std::fprintf(stderr, "[compute] SPIR-V override: %zu words from %s, EVERY module "
                                     "(prefix with <code_addr>: to target one)\n",
                             words.size(), path);
        }
    };
    static const SpirvOverride spirv_override;
    const bool override_applies =
        !spirv_override.words.empty() &&
        (!spirv_override.targeted || spirv_override.code_addr == item.code_addr);
    static const prosper::gpu::SpirvModule override_module(spirv_override.words);
    const auto& source_spirv = override_applies ? override_module : item.spirv;
    auto write_masks = prepare_storage_write_masks(
        source_spirv, prosper::frontend::storage_cubes_as_arrays(source_spirv, item.resources));
    if (!write_masks.error.empty()) {
        static std::atomic<uint32_t> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 24)
            std::fprintf(stderr, "[compute] storage write-mask preparation: %s\n",
                         write_masks.error.c_str());
        // The decline census retains literal pointers, never dynamically owned strings.
        return decline("storage-write-mask-preparation");
    }
    const auto& resources = write_masks.resources;
    const auto& spirv = write_masks.words.empty() ? source_spirv : write_masks.words;
    // A diagnostic replacement or shader transformation is a different program. The
    // original instruction classification cannot authorize its effects or suppress its work.
    if (override_applies || !write_masks.words.empty()) known_fill = nullptr;
    static const bool cached_fill_enabled = std::getenv("PROSPER_NO_CACHED_COMPUTE_FILL") == nullptr;
    const bool trace = trace_compute_item(item);
    const bool perf_capture_timing =
        prosper::perf::interactive_performance_capture().detailed_timing_active();
    if (trace && PROSPER_ENV_ON_PER_SUBMIT("PROSPER_COMPUTELOG_RESOURCES") && resources) {
        prosper::frontend::print_compute_resources(item, *resources);
    }
    maybe_dump_traced_compute_spirv(item, trace);
    maybe_dump_traced_compute_raw(item, trace);
    // Deliberately below the trace and SPIR-V dump: a skipped dispatch must still be observable by
    // the other instruments, so a run can answer "what would this program have been?" without also
    // running the dispatch that is under suspicion. That combination — dump the module, skip the
    // dispatch — is what lets a recompiler change be checked against a program that hangs the GPU.
    if (!compute_skip_programs().empty() && compute_skip_programs().count(item.code_addr)) {
        // #3891: an experiment, not a refusal -- skipped-dispatches must not count it.
        prosper::diagnostics::perf::note_deliberate_dispatch_decline();
        return decline("skipped-by-selector");
    }
    const uint32_t guest_wave = item.recompile_config_available ? item.recompile_config.wave_size
                                                                : item.required_subgroup_size;
    prosper::diagnostics::perf::observe_wave64_shader(guest_wave, true);
    if (item.required_subgroup_size &&
        (!ctx.borrowed || !ctx.native_subgroup_contract ||
         item.required_subgroup_size < ctx.min_native_subgroup_size ||
         item.required_subgroup_size > ctx.max_native_subgroup_size)) {
        std::fprintf(stderr,
                     "[compute] program 0x%llx requires subgroup=%u on a context without "
                     "that enabled contract -> dispatch skipped\n",
                     (unsigned long long)item.code_addr, item.required_subgroup_size);
        prosper::frontend::note_compute_wave_refusal(ctx, item, item.required_subgroup_size);
        return decline("subgroup-contract-absent");
    }
    const uint32_t dispatch_groups[3] = {item.launch.groups_x, item.launch.groups_y,
                                         item.launch.groups_z};
    // One that takes over images has to write them to guest memory all the same.
    const bool takes_images = item.takes && item.takes->outstanding();
    if (!takes_images && !ctx.left_images.empty()) ctx.forget_left_images();
    if (!device_indirect && !takes_images &&
        !(dispatch_groups[0] && dispatch_groups[1] && dispatch_groups[2]))
        return true;   // zero groups on an axis launch no wave: a hardware no-op (#4131)
    for (uint32_t axis = 0; axis < 3 && !device_indirect; ++axis) {   // #3656: bounded on the device
        if (dispatch_groups[axis] <= ctx.max_compute_workgroup_count[axis]) continue;
        static std::atomic<int> warned{0};
        if (warned.fetch_add(1) < 24)
            std::fprintf(stderr,
                         "[compute] program 0x%llx dispatch=%ux%ux%u exceeds device "
                         "workgroup-count limit=%ux%ux%u -> dispatch skipped\n",
                         (unsigned long long)item.code_addr,
                         item.launch.groups_x, item.launch.groups_y, item.launch.groups_z,
                         ctx.max_compute_workgroup_count[0],
                         ctx.max_compute_workgroup_count[1],
                         ctx.max_compute_workgroup_count[2]);
        return decline("workgroup-count-limit");
    }
    if (resources)
        for (const auto& r : resources->resources) {
            if ((r.cls != ResourceClass::ConstantBuffer && r.cls != ResourceClass::VertexBuffer) ||
                r.size <= ctx.max_storage_buffer_range)
                continue;
            std::fprintf(
                stderr,
                "[compute] skip program 0x%llx: binding %u has %llu bytes, the device binds "
                "at most %u\n",
                static_cast<unsigned long long>(item.code_addr), r.binding,
                static_cast<unsigned long long>(r.size), ctx.max_storage_buffer_range);
            return decline("buffer-larger-than-device-limit");
        }
    const uint64_t image_validation_epoch = ++ctx.image_validation_clock;
    const uint32_t min_subgroup = compute_spirv_min_subgroup_size(item.spirv);
    const uint32_t effective_subgroup = item.required_subgroup_size
        ? item.required_subgroup_size : ctx.subgroup_size;
    if (min_subgroup &&
        (effective_subgroup < min_subgroup ||
         !(ctx.subgroup_stages & VK_SHADER_STAGE_COMPUTE_BIT) ||
         !(ctx.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT))) {
        std::fprintf(stderr,
                     "[compute] skip program 0x%llx: lane operation requires a compute subgroup "
                     "of at least %u lanes (host=%u stages=0x%x operations=0x%x)\n",
                     static_cast<unsigned long long>(item.code_addr), min_subgroup,
                     effective_subgroup, ctx.subgroup_stages, ctx.subgroup_operations);
        prosper::frontend::note_compute_wave_refusal(
            ctx, item,
            item.recompile_config_available ? item.recompile_config.wave_size : min_subgroup);
        return decline("subgroup-too-narrow");
    }
    if (const char* why = prosper::frontend::exchange_limit(ctx, item)) return decline(why);
    prosper::diagnostics::perf::note_wave64_compute_native(   // ADR 0028 route= field
        item.required_subgroup_size, guest_wave);
    // Coverage observed on a previous dispatch cannot authorize discarding inputs:
    // runtime predicates, coordinates and loop bounds may change with identical code and launch.
    // Preserve current input contents instead. Exact cached images can omit the upload only after
    // their current source is validated; this also keeps partial writes resident on the GPU.
    const auto setup_validate_start = ComputeClock::now();
    auto report = validate_spirv_descriptor_interface(
        spirv, resources.get(), 0, SpirvShaderStage::Compute, false);
    if (!report.ok()) return decline("descriptor-interface-invalid");
    const bool has_conditional_noop = resources &&
        std::any_of(resources->resources.begin(), resources->resources.end(),
                    is_proven_null_guarded_raw_store);
    // The impossible-stride resource shape is serialized data, not authority. Only the live
    // compiler or replay materializer can mint this non-serialized token after checking raw bytes,
    // pc42 scalar dataflow, and the dispatch's user s2:s3.
    if (has_conditional_noop && !item.null_guarded_raw_store_validated)
        return decline("null-guarded-raw-store-unproven");
    const bool has_nullable_output = resources &&
        std::any_of(resources->resources.begin(), resources->resources.end(),
                    is_nullable_raw_buffer_marker_candidate);
    // This marker retains a mapped/captured source-table witness, but that byte range is still data,
    // not authority. Only realization or replay may mint the family-specific final-proof token.
    if (has_nullable_output &&
        (!item.nullable_output_raw_buffer_validated ||
         std::any_of(resources->resources.begin(), resources->resources.end(),
                     [](const ShaderResource& resource) {
                         return is_nullable_raw_buffer_marker_candidate(resource) &&
                                !is_proven_null_nullable_raw_buffer(resource);
                     }))) return decline("nullable-output-raw-buffer-unproven");
    const bool has_cf9200_no_backing = resources &&
        std::any_of(resources->resources.begin(), resources->resources.end(),
                    is_gta5_cf9200_no_backing_marker_candidate);
    if (has_cf9200_no_backing &&
        (!item.gta5_cf9200_no_backing_validated ||
         std::any_of(resources->resources.begin(), resources->resources.end(),
                     [](const ShaderResource& resource) {
                         return is_gta5_cf9200_no_backing_marker_candidate(resource) &&
                                !is_proven_gta5_cf9200_no_backing(resource);
                      }))) return decline("cf9200-no-backing-unproven");
    double setup_buffers_ms = 0.0;

    std::vector<SpirvDescriptorBinding> descriptors;       // storage buffers
    std::vector<SpirvDescriptorBinding> image_descriptors; // sampled + storage images (#590)
    for (const auto& descriptor : report.descriptors) {
        switch (descriptor.kind) {
            case SpirvDescriptorKind::StorageBuffer:
                descriptors.push_back(descriptor);
                break;
            case SpirvDescriptorKind::CombinedImageSampler:
            case SpirvDescriptorKind::StorageImage:
                image_descriptors.push_back(descriptor);
                break;
            default:
                std::fprintf(stderr, "[compute] program 0x%llx uses unsupported %s binding %u\n",
                             (unsigned long long)item.code_addr,
                             spirv_descriptor_kind_name(descriptor.kind), descriptor.binding);
                return decline("unsupported-descriptor-kind");
        }
    }

    // Fast pre-validation of image bindings: decline immediately if any image descriptor is
    // degenerate, has an unsupported storage numeric class, or declares an unmaterializable
    // mip chain (e.g. aliasing a live render target). This avoids burning dozens of milliseconds
    // allocating staging buffers, mapping host memory, and running CPU de-tiling for doomed dispatches.
    for (const auto& descriptor : image_descriptors) {
        const ShaderResource* r = resources ? resources->by_binding(descriptor.binding) : nullptr;
        if (r && prosper::frontend::is_null_texture(*r)) continue;   // zeros stand in for it below
        if (!r || !r->width || !r->height) {
            return decline("no/degenerate resource");
        }
        if (descriptor.kind == SpirvDescriptorKind::StorageImage) {
            if (descriptor.image_numeric_class != SpirvImageNumericClass::Float &&
                descriptor.image_numeric_class != SpirvImageNumericClass::Uint) {
                return decline("storage image has unknown or unsupported signed numeric class");
            }
        } else {
            const uint32_t declared_chain_levels =
                prosper::gpu::shader_resource_compute_mip_chain_levels(*r);
            if (declared_chain_levels > 1u && descriptor.mip_fetch) {
                if (!compute_binding_mip_chain_materializable(*r)) {
                    prosper::frontend::note_declined_mip_chain(descriptor.binding, r->gpu_addr,
                                                               declared_chain_levels);
                    return decline("declared mip chain not materializable for this binding shape");
                }
            }
        }
    }
    double setup_validate_ms = std::chrono::duration<double, std::milli>(
        ComputeClock::now() - setup_validate_start).count();
    // A compute program whose every external RAW access either has NUM_RECORDS=0 or is a proven
    // unreachable store contains no storage/image operation after recompilation. Treat only those
    // exact runtime contracts as a successful no-op: reporting failure here would publish an unknown
    // authority boundary and poison later producer ordering even though the guest operation completed
    // architecturally. A merely descriptorless module or an ordinary empty table remains a failure.
    const bool all_proven_no_backing_noop = descriptors.empty() && image_descriptors.empty() &&
        resources && !resources->resources.empty() &&
        std::all_of(resources->resources.begin(), resources->resources.end(),
                    [](const ShaderResource& resource) {
                        return is_zero_record_raw_buffer(resource) ||
                               is_proven_null_guarded_raw_store(resource) ||
                               is_proven_null_nullable_raw_buffer(resource) ||
                               is_proven_gta5_cf9200_no_backing(resource);
                    });
    // Fourth proven no-op contract, and the only one that does not reason about resources at all:
    // the guest program is a single terminating instruction. Nothing runs, so nothing can be
    // dropped, and the resource table is irrelevant to that conclusion.
    //
    // This case is why the distinction matters in practice rather than in principle. GTA V's
    // `0x413cea300` is exactly one `s_endpgm` with one declared raw buffer, dispatched 1x1x1
    // hundreds of times per frame. Declining it cleared `producer_epoch_ok`, which the next
    // `ParserStall` latched into `indirect_dependencies_ok` for the rest of the submit
    // (`gpu_executor.cpp`), after which every indirect draw and dispatch was refused untried — 128
    // of them in one gameplay submit, and the world is GPU-driven, so those were the world. An
    // empty guest kernel blackened the frame. See #2481.
    const bool terminator_only_noop = descriptors.empty() && image_descriptors.empty() &&
        item.terminator_only_program_validated;
    if (descriptors.empty() && image_descriptors.empty() &&
        !all_proven_no_backing_noop && !terminator_only_noop)
        return decline("no-bindable-descriptor");
    const bool has_storage_images = std::any_of(
        image_descriptors.begin(), image_descriptors.end(), [](const auto& descriptor) {
            return descriptor.kind == SpirvDescriptorKind::StorageImage;
        });
    const bool phase_timing_requested = PROSPER_ENV_ON_PER_SUBMIT("PROSPER_COMPUTE_PHASE_TIMING");
    const bool image_timing_requested = PROSPER_ENV_ON_PER_SUBMIT("PROSPER_COMPUTE_IMAGE_TIMING");
    const bool buffer_timing_requested = PROSPER_ENV_ON_PER_SUBMIT("PROSPER_COMPUTE_BUFFER_TIMING");
    const bool timing_capture_only =
        PROSPER_ENV_ON_PER_SUBMIT("PROSPER_COMPUTE_TIMING_CAPTURE_ONLY");
    // Preserve the cheap timing address pre-filter. The transfer gate census deliberately hashes
    // every reflected compute candidate because its two stable hashes have no address constraint.
    uint64_t timing_program_hash = 0;
    bool timing_item_selected = false;
    RuntimeComputeTransferGateCensus& transfer_gate_census =
        runtime_compute_transfer_gate_census();
    const bool transfer_gate_requested = transfer_gate_census.requested();
    RuntimeComputeAuthorityCensus& authority_census =
        runtime_compute_authority_census();
    const bool authority_requested = authority_census.requested();
    const bool timing_address_matches = time_compute_address_matches(item);
    if (transfer_gate_requested || authority_requested ||
        ((phase_timing_requested || image_timing_requested || buffer_timing_requested) &&
         timing_address_matches)) {
        timing_program_hash = gpu_capture_hash(
            reinterpret_cast<const uint8_t*>(source_spirv.data()),
            source_spirv.size() * sizeof(uint32_t));
    }
    if ((phase_timing_requested || image_timing_requested || buffer_timing_requested) &&
        timing_address_matches) {
        timing_item_selected =
            runtime_compute_timing_selector().matches(item, timing_program_hash);
    }
    const ComputeTransferGateSelectorObservation transfer_gate_observation =
        transfer_gate_requested
            ? transfer_gate_census.observe(item, timing_program_hash)
            : ComputeTransferGateSelectorObservation{};
    const ComputeAuthorityLiveObservation authority_observation =
        authority_requested
            ? authority_census.observe_program(item, timing_program_hash)
            : ComputeAuthorityLiveObservation{};
    // The phase timer is also useful for buffer-only kernels. Astro Bot's heaviest dispatcher writes
    // buffers exclusively, so the historical storage-image gate hid the actual frame bottleneck.
    const bool timing_trace_only = PROSPER_ENV_ON_PER_SUBMIT("PROSPER_COMPUTE_TIMING_TRACE_ONLY");
    const bool phase_timing =
        phase_timing_requested && timing_item_selected &&
        (!timing_capture_only || perf_capture_timing) &&
        (!timing_trace_only || trace);
    const bool buffer_timing =
        buffer_timing_requested && timing_item_selected &&
        (!timing_capture_only || perf_capture_timing) &&
        (!timing_trace_only || trace);
    // Keep timing selection and the transfer/authority censuses above this return so investigations
    // still observe the proven no-op program. No Vulkan objects or queue submission are needed.
    if (all_proven_no_backing_noop || terminator_only_noop) {
        const char* which = terminator_only_noop ? "terminator-only guest program"
                                                 : "only proven no-backing resources";
        // Announced once per program even without the trace selector. This path converts what used
        // to be a loud decline into silence, and "prosper decided this dispatch does nothing" is
        // exactly the claim a later investigation needs to see and be able to doubt — a wrong proof
        // here would silently drop real work, which is the failure mode CLAUDE.md calls fatal.
        // Once per program, so a kernel dispatched hundreds of times per frame costs one line.
        {
            static std::mutex mutex;
            static std::set<uint64_t> announced;
            bool first = false;
            {
                std::lock_guard lock(mutex);
                first = announced.insert(item.code_addr).second;
            }
            if (first)
                std::fprintf(stderr,
                             "[compute] program 0x%llx is a proven no-op (%s) -> reported executed\n",
                             static_cast<unsigned long long>(item.code_addr), which);
        }
        if (trace)
            std::fprintf(stderr,
                         "[compute] program 0x%llx is a proven no-op (%s) -> executed\n",
                         static_cast<unsigned long long>(item.code_addr), which);
        return true;
    }
    if (has_storage_images && !ctx.image_support) {
        // Name which term of the contract is missing. The two causes need different actions -- a
        // device without the format-free features cannot express the texel model at all, while one
        // without image robustness could execute the kernel and would be undefined doing it (#3531) --
        // and a message naming only the first sent a reader looking at the wrong feature.
        const bool robustness_only = ctx.storage_image_features.read_without_format &&
                                     ctx.storage_image_features.write_without_format &&
                                     !ctx.storage_image_features.robust_image_access;
        static bool warned = false;
        if (!warned) { warned = true;
            if (robustness_only)
                std::fprintf(stderr, "[compute] device lacks robustImageAccess; image-binding "
                                     "dispatches are skipped rather than executing the "
                                     "recompiler's out-of-range reads undefined (#3531)\n");
            else
                std::fprintf(stderr, "[compute] device lacks shaderStorageImageRead/WriteWithoutFormat; "
                                     "image-binding dispatches are skipped\n"); }
        return decline(robustness_only ? "device-lacks-image-robustness"
                                       : "device-lacks-storage-image");
    }
    std::sort(descriptors.begin(), descriptors.end(), [](const auto& a, const auto& b) {
        return a.binding < b.binding;
    });
    std::sort(image_descriptors.begin(), image_descriptors.end(), [](const auto& a, const auto& b) {
        return a.binding < b.binding;
    });
    const auto image_alias_plan = resources
        ? prosper::frontend::plan_storage_image_aliases(image_descriptors, *resources)
        : prosper::frontend::StorageImageAliasPlan{};
    if (!image_alias_plan.valid)
        return decline(image_alias_plan.decline_reason
                           ? image_alias_plan.decline_reason
                           : "storage-alias-resource-missing");
    const LiveComputeBufferDescriptorPlan buffer_plan =
        plan_live_compute_buffer_descriptors(
            descriptors, resources.get(), ctx.descriptor_indexing_support);
    if (!buffer_plan.valid) {
        if (trace)
            std::fprintf(stderr,
                         "[compute] program 0x%llx has an unsupported buffer-array binding "
                         "(descriptor-indexing=%u; only the guest memory table may be written)\n",
                         static_cast<unsigned long long>(item.code_addr),
                         ctx.descriptor_indexing_support ? 1u : 0u);
        return decline("buffer-array-binding-unsupported");
    }

    // Flatten each reflected binding into the exact run of concrete resources Vulkan will receive.
    // A cleared template avoids copying the parent table payload once per entry (quadratic at the
    // 4096-entry contract limit) while retaining every ordinary scalar field unchanged.
    // Explicit null V#s bind a small zero source. robustBufferAccess supplies zero for every access
    // beyond that first word, matching the guest's null-buffer read semantics without inventing a
    // guest address or making the cache believe those bytes have external authority.
    std::array<uint32_t, 4> null_buffer_seed{};
    std::deque<prosper::gpu::ShaderResource> null_textures;   // BoundImage::resource points here
    auto owned = std::make_unique<DispatchOwned>(ctx, write_masks.resources);
    auto& buffer_resources = owned->buffer_resources;
    buffer_resources.reserve(buffer_plan.total_descriptor_count);
    std::vector<size_t> buffer_descriptor_indices;
    buffer_descriptor_indices.reserve(buffer_plan.total_descriptor_count);
    for (size_t descriptor_index = 0; descriptor_index < descriptors.size(); ++descriptor_index) {
        const ShaderResource* parent =
            resources->by_binding(descriptors[descriptor_index].binding);
        // Validation and the plan above normally make this unreachable.
        if (!parent) return decline("descriptor-binding-has-no-resource");
        if (!parent->table_index_count) {
            buffer_resources.push_back(*parent);
            buffer_descriptor_indices.push_back(descriptor_index);
            continue;
        }

        ShaderResource entry_resource = *parent;
        entry_resource.table_index_count = 0;
        entry_resource.table_entry_stride = 0;
        entry_resource.table_index_sgpr = UINT32_MAX;
        entry_resource.table_selector_mode = BufferTableSelectorMode::None;
        entry_resource.table_load_pc = UINT32_MAX;
        entry_resource.table_entries.clear();
        for (const ShaderBufferTableEntry& entry : parent->table_entries) {
            const bool null_entry = entry.gpu_addr == 0u && entry.size == 0u &&
                                    entry.host_data == nullptr;
            entry_resource.gpu_addr = entry.gpu_addr;
            entry_resource.size = null_entry ? sizeof(uint32_t) : entry.size;
            entry_resource.stride = entry.stride;
            entry_resource.host_data = null_entry
                ? reinterpret_cast<uint8_t*>(null_buffer_seed.data()) : entry.host_data;
            entry_resource.host_data_size = null_entry
                ? null_buffer_seed.size() * sizeof(uint32_t) : entry.host_data_size;
            // A table entry's backing is its own allocation, so the parent's prefix does not apply.
            entry_resource.host_data_prefix_bytes = 0;
            buffer_resources.push_back(entry_resource);
            buffer_descriptor_indices.push_back(descriptor_index);
        }
    }
    if (buffer_resources.size() != buffer_plan.total_descriptor_count) return decline("buffer-descriptor-count-mismatch");

    auto& buffers = owned->buffers;
    buffers.resize(buffer_plan.total_descriptor_count);
    prosper::frontend::DispatchDeviceBuffers device_buffers;
    for (size_t i = 0; i < buffers.size(); ++i) {
        buffers[i].descriptor_index = buffer_descriptor_indices[i];
        buffers[i].timing.enabled = buffer_timing;
    }
    auto& images = owned->images;
    images.resize(image_descriptors.size());
    const auto chain_needs = prosper::frontend::chain_needs(image_descriptors, resources.get());
    auto& kept_inputs = owned->kept_inputs;
    ctx.guest_pages_needed.begin(may_be_chained(ctx, item) && ctx.prepare_completion_word());
    // #3157: this dispatch's guest seed sources and writeback targets, collected only when the
    // alias census is armed so a default run pays nothing.
    std::vector<prosper::frontend::ComputeGuestRange> alias_seeds, alias_writes;
    auto& staging = owned->staging;   // upload/readback
    staging.resize(image_descriptors.size());
    auto& staging_memory = owned->staging_memory;
    staging_memory.resize(image_descriptors.size());
    std::vector<VkDeviceSize> staging_bytes(image_descriptors.size(), 0);
    auto& compare_flags = owned->compare_flags;
    auto& compare_flags_memory = owned->compare_flags_memory;
    auto& compare_descriptor_pool = owned->compare_descriptor_pool;
    auto& compare_pool_owned_by_context = owned->compare_pool_owned_by_context;
    std::vector<VkDescriptorSet> compare_descriptor_sets;
    auto& descriptor_layout = owned->descriptor_layout;
    auto& descriptor_pool = owned->descriptor_pool;
    auto& descriptor_pool_reused = owned->descriptor_pool_reused;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    auto& shader = owned->shader;
    auto& pipeline_layout = owned->pipeline_layout;
    auto& pipeline = owned->pipeline;
    auto& pipeline_cached = owned->pipeline_cached;
    std::string pipeline_key;
    bool ok = false;
    bool submission_entered = false;
    bool completion_proven = false;
    // Shared failure handling for both the declining and the non-declining helpers below. A
    // VK_ERROR_DEVICE_LOST is fatal wherever it happens, including in optional setup, so it is
    // reported and latched here rather than in either caller.
    auto vk_note_failure = [&](VkResult result, const char* stage) {
        note_vulkan_failure(ctx, item, trace, result, stage);
    };
    // Declining forms: the dispatch cannot proceed, so the census must name the refusal.
    // `stage` is a string literal at every call site, and a Vulkan failure is already identified by
    // the stage that produced it, so the stage name is the reason.
    auto vk_ok = [&](VkResult result, const char* stage) {
        if (result == VK_SUCCESS) return true;
        vk_note_failure(result, stage);
        return decline(stage);
    };
    auto vk_handle_ok = [&](auto handle, const char* stage) {
        if (handle != VK_NULL_HANDLE) return true;
        if (trace) std::fprintf(stderr, "[compute]   Vulkan failure stage=%s result=null-handle\n", stage);
        return decline(stage);
    };
    // NON-declining forms, for setup whose failure disables an OPTIONAL feature and lets the
    // dispatch run anyway. Conversion setup can fall back to a CPU snapshot; a false
    // `compare_ready` clears `compare_targets` and drops each `compare_flag_index`.
    // Device loss remains fatal, including in these optional paths.
    //
    // Routing those through the declining form would make `[compute-decline]` fire — with a running
    // count — for a dispatch that then executed, which is precisely the class of misread instrument
    // this change exists to end. A census that names non-events is worse than no census, because the
    // count is what invites trust.
    auto vk_soft_ok = [&](VkResult result, const char* stage) {
        if (result == VK_SUCCESS) return true;
        vk_note_failure(result, stage);
        return false;
    };
    auto vk_soft_handle_ok = [&](auto handle, const char* stage) {
        if (handle != VK_NULL_HANDLE) return true;
        if (trace) std::fprintf(stderr, "[compute]   Vulkan failure stage=%s result=null-handle\n", stage);
        return false;
    };

    auto cleanup = [&] {
        if (owned) owned->release(ok);   // else the dispatch still runs, and keeps it
    };
    auto resource_bytes = [](const ShaderResource* resource) -> uint8_t* {
        if (resource->host_data && resource->host_data_size >= resource->size)
            return resource->host_data;
        return reinterpret_cast<uint8_t*>(uintptr_t(resource->gpu_addr));
    };


    do {
        std::vector<VkDescriptorSetLayoutBinding> layout_bindings(descriptors.size());
        for (size_t descriptor_index = 0; descriptor_index < descriptors.size();
             ++descriptor_index) {
            layout_bindings[descriptor_index].binding = descriptors[descriptor_index].binding;
            layout_bindings[descriptor_index].descriptorType =
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            layout_bindings[descriptor_index].descriptorCount =
                buffer_plan.bindings[descriptor_index].descriptor_count;
            layout_bindings[descriptor_index].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        bool buffer_setup_failure_reported = false;
        auto skip_buffer = [&](uint32_t binding, const ShaderResource* resource, const char* why) {
            prosper::gpu::set_compute_decline_reason(why);   // `why` is always a literal
            buffer_setup_failure_reported = true;
            static std::set<uint64_t> reported;   // under the compute lock; one line per program
            if (!reported.insert(item.code_addr).second && !trace) return;
            std::fprintf(stderr,
                         "[compute]   buffer setup failed program=0x%llx order=%llu binding=%u "
                         "pc=%d addr=0x%llx size=%u: %s\n",
                         static_cast<unsigned long long>(item.code_addr),
                         static_cast<unsigned long long>(item.command_order), binding,
                         resource ? static_cast<int>(resource->fetch_pc) : -1,
                         (unsigned long long)(resource ? resource->gpu_addr : 0),
                         resource ? resource->size : 0, why);
            if (resources) prosper::frontend::print_compute_resources(item, *resources);
        };
        // Settle which bindings alias a WRITABLE one before any arena is chosen: the loop below
        // discovers aliases one binding at a time, and a later writable alias would otherwise turn an
        // already arena-backed owner writable.
        std::vector<BufferAliasKey> alias_keys(buffers.size());
        for (size_t k = 0; k < buffers.size(); ++k) {
            const ShaderResource& r = buffer_resources[k];
            alias_keys[k] = {r.gpu_addr, r.size, reinterpret_cast<uintptr_t>(r.host_data),
                             r.host_data_size, descriptors[buffers[k].descriptor_index].writable};
        }
        // A recognised fill (a depth or metadata clear) keeps its own buffer: the proof of what it
        // holds is what tells the renderer to clear, and what skips the fill next time.
        const bool reads_all_memory =
            std::ranges::any_of(buffer_resources, [](const ShaderResource& r) {
                return prosper::gpu::guest_table_element(r).has_value();
            });
        const bool choose_windows = ctx.guest_memory.copies_only() && !reads_all_memory;
        std::vector<InPlaceBinding> in_place(
            (trace || known_fill) && !reads_all_memory ? 0 : buffers.size());
        for (size_t k = 0; k < in_place.size(); ++k)
            in_place[k] =
                in_place_binding(ctx.guest_memory, descriptors[buffers[k].descriptor_index],
                                 buffer_resources[k], reads_all_memory, !choose_windows);
        for (size_t k = 0; k < buffers.size(); ++k) {
            ShaderResource& r = buffer_resources[k];
            if ((!in_place.empty() && in_place[k].window) || r.host_data ||
                prosper::gpu::guest_table_element(r) || guest_mapped_readable(r.gpu_addr, r.size))
                continue;
            if (prosper::frontend::bind_unmapped_buffer_as_empty(r, null_buffer_seed)) {
                alias_keys[k] = {r.gpu_addr, r.size, reinterpret_cast<uintptr_t>(r.host_data),
                                 r.host_data_size, alias_keys[k].writable};
                continue;
            }
            if (!prosper::frontend::shorten_to_mapped_run(r)) continue;
            alias_keys[k].size = r.size;
            if (!in_place.empty())
                in_place[k] =
                    in_place_binding(ctx.guest_memory, descriptors[buffers[k].descriptor_index], r,
                                     reads_all_memory, !choose_windows);
        }
        for (size_t k = 0; k < in_place.size(); ++k)
            if (prosper::frontend::MissNoteBuffer::is_note(buffer_resources[k]))
                in_place[k].window =
                    ctx.miss_note.bind(ctx.device, ctx.memory, buffer_resources[k]);
        drop_overwritten_windows(in_place);
        if (choose_windows) {
            const auto awaited = [](uint64_t addr, uint64_t bytes) {
                return prosper::host::pending_gpu_write(addr, bytes) != 0;
            };
            const auto window = [&](uint64_t addr, uint64_t bytes) {
                return prosper::frontend::window_for_dispatch(ctx, compute_memory_is_discrete(),
                                                              addr, bytes);
            };
            prosper::frontend::take_windows_worth_copying(in_place, ctx.result_history, awaited,
                                                          window);
        }
        if (!reads_all_memory) {
            std::vector<prosper::frontend::BufferAccess> accesses(buffers.size());
            for (size_t k = 0; k < buffers.size(); ++k) {
                const SpirvDescriptorBinding& used = descriptors[buffers[k].descriptor_index];
                accesses[k] = {buffer_resources[k].gpu_addr, buffer_resources[k].size,
                               used.readable || used.atomic_access, used.writable};
            }
            for (size_t k = 0; k < buffers.size(); ++k)
                buffers[k].stated_anew =
                    prosper::frontend::states_output_anew(accesses, k, !image_descriptors.empty());
        }
        // What it stores into a copy, it could not load again by address.
        const InPlaceBinding* stores_elsewhere =
            reads_all_memory
                ? prosper::frontend::output_loads_would_miss(in_place, buffer_resources)
                : nullptr;
        // Any of the results that are kept elsewhere may be what the shader looks for.
        if (reads_all_memory) ctx.guest_pages_needed.add_all(ctx.guest_memory);
        for (size_t i = 0; i < buffers.size(); i++) {
            const size_t descriptor_index = buffers[i].descriptor_index;
            const SpirvDescriptorBinding& descriptor = descriptors[descriptor_index];
            const ShaderResource* resource = &buffer_resources[i];
            if (!resource) {
                skip_buffer(descriptor.binding, resource, "missing resource");
                break;
            }
            // Guest memory as a whole is only ever bound where it is.
            if (prosper::gpu::guest_table_element(*resource)) {
                if (stores_elsewhere) {
                    static std::atomic<int> reports{0};
                    if (reports.fetch_add(1) < 32)
                        std::fprintf(
                            stderr,
                            "[compute] program 0x%llx loads by address, but works on a copy "
                            "of its output 0x%llx (%llu bytes): %s\n",
                            static_cast<unsigned long long>(item.code_addr),
                            static_cast<unsigned long long>(stores_elsewhere->addr),
                            static_cast<unsigned long long>(stores_elsewhere->bytes),
                            stores_elsewhere->why_copied);
                }
                if (!in_place[i].window || stores_elsewhere) {
                    skip_buffer(descriptor.binding, resource,
                                stores_elsewhere
                                    ? "an output is a copy that loads by address would not see"
                                    : in_place[i].why_copied);
                    break;
                }
                buffers[i].resource = resource;
                buffers[i].bytes = buffers[i].guest_bytes = resource->size;
                buffers[i].bind(in_place[i].window);
                continue;
            }
            const StorageBufferMaterializationPlan materialization =
                plan_storage_buffer_materialization(descriptor, *resource);
            if (!materialization.valid || !materialization.binding_bytes ||
                materialization.logical_bytes > SIZE_MAX ||
                ((!resource->host_data ||
                  resource->host_data_size < materialization.logical_bytes) &&
                 !guest_mapped_readable(resource->gpu_addr, materialization.logical_bytes))) {
                skip_buffer(descriptor.binding, resource,
                            !materialization.valid
                                ? "invalid storage-buffer materialization contract"
                                : !materialization.binding_bytes ? "empty resource"
                                                                 : "unreadable backing");
                break;
            }
            buffers[i].resource = resource;
            buffers[i].guest_bytes = static_cast<size_t>(materialization.logical_bytes);
            buffers[i].writable = descriptor.writable;
            // #2265: one shared shape test with the lowering gate and the descriptor validator.
            buffers[i].atomic_image = descriptor.atomic_access &&
                shader_resource_supports_atomic_image_buffer(*resource);
            // #3195: the LOGICAL/PHYSICAL extent split is named and tested in
            // gpu/resources/atomic_image_staging.hpp -- read its header comment before touching
            // either byte count, because they differ only by tile padding and swapping them
            // under-bounds the readability probe rather than failing.
            AtomicImageStagingExtents staging;
            if (buffers[i].atomic_image) {
                staging = atomic_image_staging_extents(*resource);
                buffers[i].atomic_layers = staging.layers;
                buffers[i].atomic_slice_bytes = staging.slice_bytes;
                if (!staging.valid) {
                    skip_buffer(descriptor.binding, resource,
                                "invalid atomic-image buffer layout");
                    break;
                }
                if ((!resource->host_data || resource->host_data_size < staging.guest_bytes) &&
                    !guest_mapped_readable(resource->gpu_addr,
                                           static_cast<uint32_t>(staging.guest_bytes))) {
                    skip_buffer(descriptor.binding, resource,
                                "unreadable atomic-image physical backing");
                    break;
                }
                // The PHYSICAL extent, from here on. Every later guest-side question about this
                // binding -- the source pointer's bound, the write-back notification -- asks with
                // it, which is why those sites need no atomic_image special case.
                buffers[i].guest_bytes = staging.guest_bytes;
                if (const char* why =
                        prosper::frontend::resolve_storage_dcc_plane(*resource, buffers[i].dcc)) {
                    skip_buffer(descriptor.binding, resource, why);
                    break;
                }
                if (prosper::frontend::storage_dcc_plane_is_colour_clear(buffers[i].dcc)) {
                    skip_buffer(descriptor.binding, resource,
                                "atomic image is fast-cleared to a colour");
                    break;
                }
            }
            buffers[i].bytes = buffers[i].atomic_image
                                   ? static_cast<size_t>(staging.buffer_bytes())
                                   : static_cast<size_t>(materialization.binding_bytes);
            for (size_t j = 0; j < i; ++j) {
                const ShaderResource* prior = buffers[j].resource;
                if (!prior || prior->gpu_addr != resource->gpu_addr ||
                    prior->size != resource->size ||
                    buffers[j].atomic_image != buffers[i].atomic_image ||
                    // #2265: two views of one allocation that differ only in layering must not
                    // alias -- their linear staging has a different shape even when the byte
                    // totals coincide.
                    buffers[j].atomic_layers != buffers[i].atomic_layers ||
                    buffers[j].atomic_slice_bytes != buffers[i].atomic_slice_bytes ||
                    (buffers[i].atomic_image && (prior->mip_tail_x != resource->mip_tail_x ||
                                                 prior->mip_tail_y != resource->mip_tail_y)) ||
                    buffers[j].bytes != buffers[i].bytes ||
                    buffers[j].guest_bytes != buffers[i].guest_bytes ||
                    prior->host_data != resource->host_data ||
                    prior->host_data_size != resource->host_data_size)
                    continue;
                // The owner's seed and its plane speak for every alias, and its seed is already read.
                if (buffers[j].dcc != buffers[i].dcc) {
                    skip_buffer(descriptor.binding, resource,
                                "views of one atomic image disagree about its DCC metadata");
                    break;
                }
                buffers[i].alias_of = buffers[j].alias_of == SIZE_MAX ? j : buffers[j].alias_of;
                const BoundBuffer& owner = buffers[buffers[i].alias_of];
                buffers[i].buffer = owner.buffer, buffers[i].memory = owner.memory;
                buffers[i].buffer_offset = owner.buffer_offset;
                buffers[buffers[i].alias_of].writable |= buffers[i].writable;
                break;
            }
            if (buffer_setup_failure_reported) break;
            buffers[i].timing.owner_resolved = true;
            if (!in_place.empty()) buffers[i].why_copied = in_place[i].why_copied;
            const prosper::frontend::HomeCopyScope home_copies(item.code_addr, descriptor.binding,
                                                               resource, "buffer");
            if (buffers[i].alias_of == SIZE_MAX) {
                auto& timing = buffers[i].timing;
                ComputeBufferCostScope setup_cost(timing.enabled, timing.setup_ms);
                // #3195: one call, not a ternary. `guest_bytes` already holds the extent each
                // path needs -- the PHYSICAL padded footprint for an atomic image (assigned
                // above), the materialization's logical size otherwise -- so both arms of the
                // ternary that used to stand here were the same expression. The arms converged
                // when the non-atomic one adopted the bounded call in "gpu: honor scalar buffer
                // descriptor bounds"; the atomic arm was never changed, so no extent was dropped.
                if (!in_place.empty() && in_place[i].window) {
                    // The shader sees the pages themselves, not a result kept elsewhere.
                    ctx.guest_pages_needed.add(ctx.guest_memory, resource->gpu_addr,
                                               buffers[i].bytes, in_place[i].writable);
                    buffers[i].bind(in_place[i].window);
                    g_in_place_buffers.fetch_add(1, std::memory_order_relaxed);
                    timing.cache = "in-place";
                    continue;
                }
                const uint8_t* source = resource_bytes_for(resource, buffers[i].guest_bytes);
                prosper::host::await_pending_gpu_writes(reinterpret_cast<uint64_t>(source),
                                                        buffers[i].guest_bytes);
                if (buffers[i].atomic_image) {
                    buffers[i].linear_seed.resize(buffers[i].bytes);
                    if (!detile_atomic_image(buffers[i].linear_seed.data(), source, *resource,
                                             staging)) {
                        skip_buffer(descriptor.binding, resource,
                                    "atomic-image layout without a detiler");
                        break;
                    }
                    if (prosper::frontend::storage_dcc_plane_is_zero_clear(buffers[i].dcc))
                        std::fill(buffers[i].linear_seed.begin(), buffers[i].linear_seed.end(), 0);
                    else
                        prosper::frontend::announce_unproven_compressed_source(*resource,
                                                                               item.code_addr);
                    source = buffers[i].linear_seed.data();
                    if (trace)
                        std::fprintf(stderr,
                                     "[compute]   atomic-image buffer binding=%u addr=0x%llx "
                                     "extent=%ux%u tile=%u bytes=%zu\n",
                                     resource->binding,
                                     (unsigned long long)resource->gpu_addr,
                                     resource->width, resource->height,
                                     resource->tile_mode, buffers[i].bytes);
                } else if (materialization.zero_padded_tail) {
                    buffers[i].linear_seed.resize(buffers[i].bytes);
                    if (!materialize_storage_buffer_bytes(
                            materialization, source, buffers[i].guest_bytes,
                            buffers[i].linear_seed.data(), buffers[i].linear_seed.size())) {
                        skip_buffer(descriptor.binding, resource,
                                    "failed zero-padded storage-buffer materialization");
                        break;
                    }
                    source = buffers[i].linear_seed.data();
                }
                if (trace) buffers[i].before_hash = fnv1a(source, buffers[i].bytes);
                // getenv is read ONCE, not per buffer per dispatch: this half sits on the default
                // (non-trace) path, which is exactly the pattern #2214/#2228 removed from the live
                // renderer. `tools/getenv_probe` exists to catch its reappearance.
                static const uint64_t pscan_addr = []() -> uint64_t {
                    const char* e = std::getenv("PROSPER_COMPUTE_PARENTSCAN");
                    if (!e || !*e) return 0u;
                    const uint64_t v = static_cast<uint64_t>(std::strtoull(e, nullptr, 16));
                    // This switch takes a PROGRAM ADDRESS, not the =1 that arms every other
                    // PROSPER_* variable. Left silent, `=1` parses to 1, matches no program, and
                    // reports nothing -- indistinguishable from "the program never ran".
                    if (v && v < 0x1000u)
                        std::fprintf(stderr,
                                     "[parentscan] PROSPER_COMPUTE_PARENTSCAN=%s is not a program "
                                     "address; this switch expects one (e.g. 413dc6700). Nothing "
                                     "will be scanned.\n", e);
                    return v;
                }();
                static const bool pscan_dump_armed =
                    std::getenv("PROSPER_COMPUTE_PARENTSCAN_DUMP") != nullptr;
                if (pscan_addr) {
                    // Stride 4 restricts this to the per-entity u32 arrays; the 64-byte record buffer
                    // is not a link array and scanning it would report noise as structure.
                    if (pscan_addr == static_cast<uint64_t>(item.code_addr) &&
                        resource->stride == 4u) {
                        const ParentScanResult ps = scan_parent_array(source, buffers[i].bytes);
                        // Stash the input so the post-dispatch half can dump BOTH halves the instant it
                        // sees a clean->cyclic transition. Without this the corrupting dispatch is only
                        // ever observable through six sampled ring members: the array that produced it is
                        // gone by the time we know it mattered, and a capture cannot be aimed at it
                        // (arming one changes which dispatches corrupt).
                        // Only retain the input when a dump can consume it. Stashing unconditionally
                        // grew a process-wide map on the very runs this instrument claims not to
                        // perturb.
                        if (pscan_dump_armed)
                            parent_scan_stash(resource->gpu_addr, source, buffers[i].bytes,
                                              item.submit_no, item.dispatch_index, ps.cyclic);
                        std::fprintf(stderr,
                                     "[parentscan] program=0x%llx submit=%llu dispatch=%llu "
                                     "binding=%u addr=0x%llx records=%u terminating=%u cyclic=%u "
                                     "cycle-nodes=%u longest=%u enc=(w>>3)&0x7ffffff\n",
                                     (unsigned long long)item.code_addr,
                                     (unsigned long long)item.submit_no,
                                     (unsigned long long)item.dispatch_index,
                                     resource->binding,
                                     (unsigned long long)resource->gpu_addr,
                                     ps.records, ps.terminating, ps.cyclic, ps.cycle_nodes,
                                     ps.longest);
                    }
                }
                buffers[i].cache_key = {
                    resource->gpu_addr, reinterpret_cast<uintptr_t>(resource->host_data),
                    static_cast<uint32_t>(buffers[i].bytes),
                    compute_buffer_materialization_discriminator(materialization)};
                const bool cache_candidate = !buffers[i].atomic_image &&
                    persistent_compute_buffer_enabled(static_cast<uint32_t>(buffers[i].bytes));
                timing.cache = "ineligible";
                // A read-only, plain, guest-backed window that overlaps windows already seen shares one
                // resident arena with them (see buffer_arena_plan.hpp). Never when a binding of this
                // dispatch aliasing the same guest range is writable: the shader would write through
                // the shared arena while the writeback and result paths address the window at offset 0.
                size_t upload_bytes = buffers[i].bytes;
                const uint8_t* upload_source = source;
                // Read once, at first use; nothing in the process sets it.
                // NOLINTBEGIN(concurrency-mt-unsafe)
                static const bool arenas_enabled =
                    !PROSPER_ENV_ON("PROSPER_NO_COMPUTE_BUFFER_ARENA");
                // NOLINTEND(concurrency-mt-unsafe)
                if (arenas_enabled && cache_candidate && !buffers[i].writable &&
                    !buffer_alias_group_has_writer(alias_keys, i) && !resource->host_data &&
                    !materialization.zero_padded_tail &&
                    materialization.logical_bytes == materialization.binding_bytes) {
                    const uint64_t window = resource->gpu_addr, span = buffers[i].bytes;
                    const BufferArenaDecision plan =
                        select_buffer_arena(ctx.buffer_arenas, window, span,
                                            ctx.storage_buffer_offset_alignment, guest_bytes_readable);
                    if (plan.action != BufferArenaAction::Private) {
                        const ComputeBufferCacheKey window_key = buffers[i].cache_key;
                        for (const BufferArenaExtent& gone : plan.replaces)
                            ctx.drop_cached_buffer(buffer_arena_cache_key(window_key, gone));
                        upload_bytes = static_cast<size_t>(plan.arena.bytes);
                        upload_source = reinterpret_cast<const uint8_t*>(plan.arena.base);
                        buffers[i].buffer_offset = plan.offset;
                        buffers[i].cache_key = buffer_arena_cache_key(window_key, plan.arena);
                    }
                }
                if (cache_candidate &&
                    ctx.acquire_cached_buffer(
                        buffers[i].cache_key, upload_source, buffers[i].buffer, buffers[i].memory,
                        buffers[i].upload_skipped, buffers[i].dirty_watch_chunks,
                        buffers[i].total_watch_chunks, timing)) {
                    buffers[i].persistent = true;
                } else {
                    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                    bci.size = upload_bytes;
                    // A persistent buffer may later become writable through an exact alias binding
                    // and need to copy into its result baseline after an external guest update.
                    // Keep one canonical representation transfer-source capable from allocation.
                    // A result comes back from the card's memory by a copy into it.
                    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                    if (!vk_ok(vkCreateBuffer(ctx.device, &bci, nullptr, &buffers[i].buffer),
                               "buffer-create"))
                        break;
                    VkMemoryRequirements requirements{};
                    vkGetBufferMemoryRequirements(ctx.device, buffers[i].buffer, &requirements);
                    const uint32_t memory_type = ctx.host_memory_type(requirements.memoryTypeBits);
                    if (memory_type == UINT32_MAX) {
                        skip_buffer(descriptor.binding, resource,
                                    "no host-visible memory type");
                        break;
                    }
                    buffers[i].memory = ctx.allocate_memory(requirements.size, memory_type, true);
                    if (!buffers[i].memory) {
                        skip_buffer(descriptor.binding, resource,
                                    "host-visible memory allocation failed");
                        break;
                    }
                    if (!vk_ok(vkBindBufferMemory(ctx.device, buffers[i].buffer,
                                                  buffers[i].memory, 0),
                               "buffer-bind"))
                        break;
                    void* mapped = nullptr;
                    VkResult map_result;
                    {
                        ComputeBufferCostScope cost(timing.enabled, timing.upload_map_ms);
                        map_result = ctx.map_memory(buffers[i].memory, 0, upload_bytes, &mapped);
                    }
                    if (!vk_ok(map_result, "buffer-map"))
                        break;
                    // Pooled host-visible allocations retain their previous contents. Compare them
                    // with current guest memory before uploading: any mutation takes the exact copy.
                    bool equal;
                    size_t diff_first = 0, diff_last = 0;
                    timing.validation = "pooled-full";
                    {
                        ComputeBufferCostScope cost(timing.enabled, timing.upload_compare_ms);
                        equal = compute_buffers_diff_span(mapped, upload_source, upload_bytes,
                                                          &diff_first, &diff_last);
                    }
                    timing.compared_bytes += upload_bytes;
                    prosper::frontend::note_compute_compare_mapping(upload_source, upload_bytes);
                    if (!equal) {
                        // Copy ONLY the bytes that differ. The comparison above established the
                        // exact inclusive extent, so writing the bytes outside it would be a no-op
                        // and the destination ends byte-identical to a full copy either way.
                        //
                        // Read "no-op" precisely: it is a statement about the instant the
                        // comparison ran, NOT a claim that guest memory stays equal afterwards. If
                        // the guest can mutate `source` between the comparison and this copy, a
                        // full copy would race exactly as this narrowed one does -- the window is
                        // the same one that already existed, widened only by the copy being
                        // shorter. Nothing here establishes stability, and a future reader must not
                        // take this sentence as though it did; that is how the "for diagnostics
                        // only" line above the comparison came to outlive its own truth.
                        //
                        // This is worth the narrowing because a pooled host-visible allocation
                        // retains its previous tenant's contents, which for a repeatedly-bound
                        // buffer is mostly the same data. Measured on GTA V's 0x2042f47600: the
                        // difference starts at byte 0 on every one of 108 bindings but ENDS at a
                        // median 41.3 MiB, so 215 MiB of each 256 MiB upload was already correct
                        // (#3696).
                        ComputeBufferCostScope cost(timing.enabled, timing.upload_copy_ms);
                        const size_t span = diff_last - diff_first + 1;
                        copy_compute_buffer(static_cast<uint8_t*>(mapped) + diff_first,
                                            upload_source + diff_first, span);
                        timing.uploaded_bytes += span;
                        if (timing.enabled) {
                            timing.diff_observed = true;
                            timing.diff_first = diff_first;
                            timing.diff_span_bytes = span;
                        }
                    }
                    {
                        ComputeBufferCostScope cost(timing.enabled, timing.upload_map_ms);
                        ctx.unmap_memory(buffers[i].memory);
                    }
                    if (cache_candidate && ctx.retain_buffer(
                            buffers[i].cache_key, buffers[i].buffer, buffers[i].memory,
                            requirements.size))
                        buffers[i].persistent = true;
                }
                if (trace && buffers[i].persistent)
                    std::fprintf(stderr,
                                 "[compute]   persistent buffer binding=%u addr=0x%llx size=%u "
                                 "upload-skipped=%u dirty-watch-chunks=%u/%u\n",
                                 resource->binding, (unsigned long long)resource->gpu_addr,
                                 resource->size, buffers[i].upload_skipped ? 1u : 0u,
                                 buffers[i].dirty_watch_chunks,
                                 buffers[i].total_watch_chunks);
            }

        }
        for (BoundBuffer& buffer : buffers) {
            if (buffer.alias_of == SIZE_MAX && buffer.persistent && buffer.writable &&
                !buffer.result_baseline)
                ctx.cached_buffer_result_buffer(
                    buffer.cache_key, buffer.resource->size, buffer.result_baseline);
            if (buffer.result_baseline) buffer.timing.baseline = "present";
        }
        bool buffers_ready = true;
        for (const auto& buffer : buffers) buffers_ready &= buffer.resource && buffer.memory;
        if (!buffers_ready) {
            if (trace && !buffer_setup_failure_reported) {
                for (size_t i = 0; i < buffers.size(); ++i) {
                    if (buffers[i].resource && buffers[i].memory) continue;
                    const size_t descriptor_index = buffers[i].descriptor_index;
                    skip_buffer(descriptors[descriptor_index].binding, buffers[i].resource,
                                "binding was not prepared");
                    break;
                }
            }
            break;
        }
        setup_buffers_ms = std::chrono::duration<double, std::milli>(
            ComputeClock::now() - setup_validate_start).count() - setup_validate_ms;

        // --- Image bindings (#590): sampled textures use RGBA8 unless integer/packed-float semantics
        // require a native view. Storage images normally use format-free R32G32B32A32_UINT channels;
        // exact native-width paths are selected from reflected SPIR-V. Everything not provably correct
        // skips LOUDLY. ---
        bool images_ready = !ctx.device ? false : true;
        // The SHADER-declared side of every image decision below, reported alongside the guest
        // resource whenever a binding declines. Without it a decline prints only the resource --
        // and most accept conditions here are a conjunction of the two, so the message names one
        // half of a disagreement and hides the other. "layered image deferred to #657" is the
        // worst case: it reports the guest's dim=5 while `dim_2d_array` additionally requires the
        // reflected OpTypeImage to be 2D AND arrayed, so the printed line is identical whether the
        // shader declared a plain 2D view, a cube, or a multisampled image. Set once per binding
        // so all decline sites inherit it rather than each having to pass it.
        const SpirvDescriptorBinding* skip_decl = nullptr;
        auto skip_image = [&](const prosper::gpu::ShaderResource* r, const char* why,
                              const char* detail = nullptr) {
            prosper::gpu::set_compute_decline_reason(why);   // `why` is always a literal
            report_declined_compute_image(item.code_addr, r, skip_decl, why, detail);
            images_ready = false;
        };
        const bool image_timing =
            image_timing_requested && timing_item_selected &&
            (!timing_capture_only || perf_capture_timing) &&
            (!timing_trace_only || trace);
        const auto bind_image_alias = [&](size_t i, size_t j, ComputeClock::time_point start) {
            BoundImage& bi = images[i];
            bi.alias_of = images[j].alias_of == SIZE_MAX ? j : images[j].alias_of;
            const BoundImage& owner = images[bi.alias_of];
            bi.image = owner.image; bi.memory = owner.memory; bi.view = owner.view;
            bi.sampler = owner.sampler; bi.guest_bytes = owner.guest_bytes;
            bi.texel_depth = owner.texel_depth;
            bi.array_layers = owner.array_layers;
            bi.mip_levels = owner.mip_levels;
            bi.mip_staging_offsets = owner.mip_staging_offsets;
            bi.dcc_metadata = owner.dcc_metadata;
            bi.dcc_metadata_bytes = owner.dcc_metadata_bytes;
            staging_bytes[i] = staging_bytes[bi.alias_of];
            const ShaderResource& r = *bi.resource;
            if (trace)
                std::fprintf(stderr, "[compute]   image-alias binding=%u -> binding=%u addr=0x%llx\n",
                             bi.binding, owner.binding, (unsigned long long)r.gpu_addr);
            if (image_timing)
                std::fprintf(stderr,
                             "[compute-image] code=0x%llx hash=0x%016llx "
                             "binding=%u class=%s alias=1 addr=0x%llx alias_of=%u "
                             "persistent=%u upload-skipped=%u "
                             "extent=%ux%ux%u ms=%.3f\n",
                             (unsigned long long)item.code_addr,
                             (unsigned long long)timing_program_hash, bi.binding,
                             bi.storage ? "storage" : "sampled",
                             (unsigned long long)r.gpu_addr, owner.binding,
                             owner.persistent ? 1u : 0u,
                             owner.upload_skipped ? 1u : 0u,
                             r.width, r.height, r.depth,
                             std::chrono::duration<double, std::milli>(
                                 ComputeClock::now() - start).count());
        };
        for (size_t i = 0; i < image_descriptors.size() && images_ready; i++) {
            // Every skip_image call below is inside this loop, so the cursor is always the binding
            // being decided.
            skip_decl = &image_descriptors[i];
            const auto image_start = ComputeClock::now();
            double import_ms = 0.0;
            double query_ms = 0.0;
            double cache_lookup_ms = 0.0;
            double staging_ms = 0.0;
            double prepare_upload_ms = 0.0;
            double image_allocation_ms = 0.0;
            double view_ms = 0.0;
            double sampler_ms = 0.0;
            const ShaderResource* r = resources->by_binding(image_descriptors[i].binding);
            if (r && prosper::frontend::is_null_texture(*r))
                r = &null_textures.emplace_back(prosper::frontend::texture_of_zeros(*r));
            if (!r || !r->width || !r->height) { skip_image(r, "no/degenerate resource"); break; }
            const prosper::frontend::HomeCopyScope home_copies(
                item.code_addr, image_descriptors[i].binding, r, "image");
            BoundImage& bi = images[i];
            bi.resource = r;
            bi.binding = image_descriptors[i].binding;
            bi.storage = image_descriptors[i].kind == SpirvDescriptorKind::StorageImage;
            if (r->heap_records) {
                const auto heap = ctx.borrowed
                                      ? prosper::frontend::submit_renderer::dispatch_heap_sampler(
                                            *r, ctx.max_sampler_lod_bias)
                                      : std::nullopt;
                if (!heap) {
                    skip_image(r, "texture heap without the renderer's device");
                    break;
                }
                bi.sampler = heap->sampler;
                bi.view = heap->view;
                bi.alias_of = i;   // neither is this dispatch's, and there is no image to prepare
                continue;
            }
            if (bi.storage &&
                image_descriptors[i].image_numeric_class != SpirvImageNumericClass::Float &&
                image_descriptors[i].image_numeric_class != SpirvImageNumericClass::Uint) {
                skip_image(r, "storage image has unknown or unsupported signed numeric class");
                break;
            }
            const uint32_t descriptor_components =
                r->num_components ? r->num_components : 1;
            const VkFormat native_storage_format =
                native_storage_vk_format(r->format, descriptor_components);
            // #3204: the SPIR-V/guest storage-format agreement lives in spirv_storage_match.hpp,
            // where the enumerated pairs are named and tested. The format operand VALUES stay here,
            // passed in, so the header never becomes a second source of truth for them.
            const prosper::gpu::SpirvStorageDeclaration storage_decl{
                image_descriptors[i].image_numeric_class == SpirvImageNumericClass::Uint,
                image_descriptors[i].image_numeric_class == SpirvImageNumericClass::Float,
                image_descriptors[i].atomic_access,
                image_descriptors[i].storage_image_format};
            const bool spirv_native_float_storage =
                bi.storage && prosper::gpu::spirv_native_float_storage(storage_decl);
            const bool spirv_native_uint_storage =
                bi.storage && prosper::gpu::spirv_native_uint_storage(storage_decl, r->format,
                                                                      descriptor_components);
            const bool spirv_native_storage =
                spirv_native_float_storage || spirv_native_uint_storage;
            bi.packed_r11_storage = bi.storage && !spirv_native_storage &&
                !image_descriptors[i].atomic_access &&
                image_descriptors[i].storage_image_format == kSpirvImageFormatR32ui &&
                r->format == DataFormat::Float10_11_11 && descriptor_components == 3;
            const bool ordinary_2d_view = shader_resource_uses_ordinary_2d_image(
                *r, image_descriptors[i].image_dim == 1u,
                image_descriptors[i].image_arrayed,
                image_descriptors[i].image_multisampled);
            const bool native_2d_storage =
                bi.storage &&
                shader_resource_uses_native_2d_storage_image(
                    *r, image_descriptors[i].image_dim == 1u, image_descriptors[i].image_arrayed,
                    image_descriptors[i].image_multisampled);
            const bool ordinary_3d_storage = r->img_dim == 2 && r->depth &&
                                             !r->depth_compare;
            const VkImageType native_storage_type = ordinary_3d_storage
                ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
            const bool native_storage_semantic =
                native_float_storage_image(r->format, descriptor_components, r->srgb) ||
                native_uint_storage_image(r->format, descriptor_components, r->srgb);
            // vkGetPhysicalDeviceImageFormatProperties is a driver query, not a cheap metadata
            // lookup. Sampled and raw-uvec4 descriptors cannot take this typed-storage path, so do
            // not repeat that query for every one of their per-frame bindings.
            const bool native_storage_device = spirv_native_storage &&
                (native_2d_storage || ordinary_3d_storage) &&
                native_storage_image_create_supported(
                    ctx.physical, native_storage_format, native_storage_type,
                    r->width, r->height,
                    ordinary_3d_storage ? r->depth : 1u,
                    native_2d_storage && image_descriptors[i].image_arrayed
                        ? r->depth : 1u);
            const bool native_storage_supported = spirv_native_storage &&
                (spirv_native_float_storage
                     ? native_float_storage_image_supported(
                           r->format, descriptor_components, r->srgb,
                           native_storage_device)
                     : native_uint_storage_image_supported(
                           r->format, descriptor_components, r->srgb,
                           native_storage_device));
            transfer_gate_census.record_reflection(
                transfer_gate_observation.role, image_descriptors[i], *r, bi.storage,
                ordinary_2d_view, native_storage_semantic, native_storage_device,
                transfer_gate_observation.first_match);
            if (spirv_native_storage && !native_storage_supported) {
                skip_image(r, "compiled typed storage format is unsupported by this device");
                break;
            }
            // SPIR-V is authoritative here: a raw-uvec4 module must keep the conversion path even
            // if this replay device supports the optional typed format, while a live module is only
            // emitted as float after the frontend's physical-device feature query.
            for (const auto& mask : write_masks.masks)
                if (std::find(mask.bindings.begin(), mask.bindings.end(), bi.binding) != mask.bindings.end())
                    bi.storage_write_mask = &mask.written;
            bi.storage_write_only = bi.storage &&
                image_alias_plan.groups[image_alias_plan.group_for_image[i]].write_only();
            bi.storage_writeback = bi.storage &&
                !(readonly_storage_writeback_skip_enabled() &&
                  report.storage_image_writes_complete &&
                  image_alias_plan.groups[image_alias_plan.group_for_image[i]].read_only());
            bi.native_float_storage = spirv_native_float_storage;
            bi.native_uint_storage = spirv_native_uint_storage;
            if (bi.storage && !spirv_native_storage && !bi.packed_r11_storage)
                prosper::frontend::report_raw_storage_image(
                    item.code_addr, item.recompile_config.wave_size, *r, image_descriptors[i],
                    native_storage_format != VK_FORMAT_UNDEFINED,
                    item.recompile_config.native_storage_format_support);
            const VkFormat query_storage_format = bi.packed_r11_storage
                ? VK_FORMAT_R32_UINT : native_storage_format;
            bi.graphics_sampled_usage =
                (bi.native_float_storage || bi.native_uint_storage ||
                 bi.packed_r11_storage) &&
                (ordinary_2d_view || ordinary_3d_storage ||
                 (native_2d_storage && image_descriptors[i].image_arrayed)) &&
                native_storage_image_create_supported(
                    ctx.physical, query_storage_format, native_storage_type,
                    r->width, r->height, ordinary_3d_storage ? r->depth : 1u,
                    native_2d_storage && image_descriptors[i].image_arrayed
                        ? r->depth : 1u,
                    VK_IMAGE_USAGE_SAMPLED_BIT);
            if (trace)
                std::fprintf(stderr,
                             "[compute]   image binding=%u class=%s addr=0x%llx "
                             "extent=%ux%ux%u format=%u components=%u tile=%u native-storage=%u\n",
                             bi.binding, bi.storage ? "storage" : "sampled",
                             (unsigned long long)r->gpu_addr, r->width, r->height, r->depth,
                             (unsigned)r->format, r->num_components, r->tile_mode,
                             bi.exact_storage_bytes() ? 1u : 0u);
            if (trace && bi.packed_r11_storage)
                std::fprintf(stderr,
                             "[compute]   image binding=%u exact packed R11G11B10 storage via R32_UINT\n",
                             bi.binding);
            // A surface whose CURRENT pixels live in the renderer's RTT cache must not be read from
            // raw guest memory (empty/stale — the Dead Cells 642x362 lesson).
            const bool dim_1d = r->img_dim == 0;
            const bool dim_3d = r->img_dim == 2;
            // Some one-layer 2D descriptors are written by a DIM=2D_ARRAY instruction.
            // The reflected module still needs a 2D-array view, while guest tiling and
            // writeback remain the ordinary one-layer 2D layout.
            const bool dim_2d_array = image_descriptors[i].image_dim == 1u &&
                                      image_descriptors[i].image_arrayed &&
                                      (r->img_dim == 5 ||
                                       (bi.storage && r->img_dim == 1 && r->depth == 1 &&
                                        !r->depth_compare &&
                                        !image_descriptors[i].image_multisampled));
            // An array of one layer has the layout, extent and pixels of the plain 2D image at the same
            // address, so the renderer's image is as good a source for it. Engines that can render
            // in stereo read every screen image this way.
            const bool one_layer_2d_array_view =
                dim_2d_array && r->depth == 1 && !image_descriptors[i].image_multisampled;
            const bool several_layers_2d = dim_2d_array && !one_layer_2d_array_view;
            // A binding whose every image access is an OpImageQuery* needs its DIMENSIONS
            // reported and none of its texels. The layered shapes this gate otherwise
            // refuses are refused because materialising their CONTENT is unsolved -- tiling,
            // layer stride, format conversion, upload. None of that applies when nothing
            // reads a texel, so a query-only binding may be admitted on its declared shape.
            // Sonic Frontiers' 0x2005a11600 binding 53 is a 64x64x18 cube array used only by
            // OpImageQuerySizeLod/OpImageQueryLevels (#657, #2790).
            const bool query_only = image_descriptors[i].query_only && !bi.storage;
            // The query is typed against the module's DECLARED image, so that is the shape the
            // view must have -- a mismatch is VUID-vkCmdDispatch-viewType-07752, measured. The
            // guest extent is still what the query must ANSWER; only the dimensionality follows
            // the declaration, and no texels are uploaded either way.
            // ONLY the 1D declaration is admitted, and the gate below keys on THIS, not on
            // `query_only`. Everything downstream -- the image type, the extent, the view type,
            // the suppressed upload -- is written for a 1D view; a query-only binding declared
            // Cube or 2D-arrayed would be admitted by a broader gate and then fall through to
            // VK_IMAGE_VIEW_TYPE_2D, which is VUID-vkCmdDispatch-viewType-07752. Widening this
            // means teaching the view/extent selection the other shapes first.
            const bool query_only_as_1d =
                query_only && image_descriptors[i].image_dim == 0u &&
                !image_descriptors[i].image_arrayed;
            const bool native_cube_sampled =
                prosper::frontend::compute_native_cube_sampled(*r, image_descriptors[i]);
            bi.arrayed_2d = dim_2d_array;
            bi.query_only_shape = query_only_as_1d;
            // The recompiler's established cube lowering converts AMD's cube-processed
            // [x, y, face] coordinates to a plain 2D sample over six vertically stacked faces.
            // Compute must expose the same w x 6h image contract as live_renderer. Astro Bot's
            // world-map irradiance kernel binds a 192-face BC6H probe atlas but this packet samples
            // its first cube, so only the six addressed faces need to be materialized here.
            const bool shader_2d_cube_view = r->img_dim == 3 && !bi.storage &&
                                             image_descriptors[i].image_dim == 1u &&
                                             !image_descriptors[i].image_arrayed &&
                                             !image_descriptors[i].image_multisampled;
            // Cube-array sampling lowers one addressed cube to six vertically stacked faces. A
            // single six-face allocation can also be deliberately viewed by a DIM=2D instruction;
            // retain that established face-zero contract instead of consuming sibling faces.
            const bool dim_cube_stacked = shader_2d_cube_view && r->depth > 6u;
            const bool cube_face_as_2d = shader_2d_cube_view && !dim_cube_stacked;
            bi.stacked_cube = dim_cube_stacked;
            // A SINGLE-LAYER 2D array (img_dim==5, depth==1, no depth-compare) is byte-identical to a
            // plain 2D image (one layer, same tiling), so it flows through the 2D path below unchanged.
            // Reflection distinguishes that fallback from a shader which retains the layer coordinate.
            const bool dim_2d_single = r->img_dim == 5 && ordinary_2d_view;
            if (!dim_1d && r->img_dim != 1 && !dim_3d && !dim_2d_array &&
                !dim_2d_single && !dim_cube_stacked && !cube_face_as_2d &&
                !native_cube_sampled && !query_only_as_1d) {
                skip_image(r, "layered image deferred to #657"); break;
            }
            if (dim_1d && r->height != 1) { skip_image(r, "1D image has non-unit height"); break; }
            if (!r->depth || (!dim_3d && !dim_2d_array && !dim_cube_stacked &&
                              !native_cube_sampled && !query_only_as_1d && r->depth != 1)) {
                if (!cube_face_as_2d) {
                    skip_image(r, "image depth does not match its dimensionality"); break;
                }
            }
            if (dim_cube_stacked && (r->depth < 6 || r->height > UINT32_MAX / 6u)) {
                skip_image(r, "cube image does not contain six valid faces"); break;
            }
            const auto alias_shape = prosper::frontend::compute_image_alias_shape(
                *r, image_descriptors[i]);
            bi.texel_depth = alias_shape.texel_depth;
            bi.array_layers = alias_shape.array_layers;
            if (cube_face_as_2d && trace)
                std::fprintf(stderr,
                             "[compute]   binding cube face zero as shader-declared 2D image "
                             "binding=%u addr=0x%llx\n",
                             bi.binding, (unsigned long long)r->gpu_addr);
            if (dim_3d && r->depth > 1 && r->tile_mode &&
                !tile_mode_supports_volume(r->tile_mode)) {
                skip_image(r, "3D tile mode has no volume address pattern"); break;
            }
            // The backend writes an ordinary tiled base allocation, not hardware-compressed blocks.
            // A compressed U# therefore also needs writable DCC metadata so successful writeback can
            // publish the hardware's 0xff (uncompressed) state before a later sampled descriptor sees it.
            if (bi.storage) {
                prosper::frontend::StorageDccPlane plane;
                if (const char* why = prosper::frontend::resolve_storage_dcc_plane(*r, plane)) {
                    skip_image(r, why);
                    break;
                }
                bi.dcc_metadata = plane.data;
                bi.dcc_metadata_bytes = plane.bytes;
            }
            // A renderer-owned target's current pixels are not in raw guest memory. Sampled
            // descriptors may borrow its Vulkan image directly; storage descriptors use the CPU
            // snapshot path below so their guest writeback keeps overlapping aliases coherent.
            LiveTargetSnapshot live_target;
            const auto query_start = ComputeClock::now();
            bool live_target_other_extent = false;
            bool renderer_owned = !r->in_mip_tail && is_live_render_target(r->gpu_addr);
            query_ms = std::chrono::duration<double, std::milli>(
                ComputeClock::now() - query_start).count();
            const uint64_t resource_bytes = std::max<uint64_t>(
                1u, gpu_capture_resource_footprint(*r));
            if (prosper::gpu::reads_several_layers_or_tail(*r))
                prosper::gpu::write_back_renderer_layers(*r);
            const bool volume_seed =
                renderer_owned &&
                (prosper::frontend::seed_from_claimed_volume(bi, *r, image_descriptors[i],
                                                             native_storage_format, ctx.device) ||
                 prosper::frontend::bind_claimed_volume(bi, *r, image_descriptors[i], ctx.device));
            const bool volume_bytes_needed =
                !volume_seed && (dim_3d || dim_2d_array || r->depth > 1u || !renderer_owned);
            const char* const gap = volume_bytes_needed ? prosper::frontend::full_overwrite_gap(
                                                              item, bi.storage, image_descriptors[i],
                                                              r->binding)
                                                        : nullptr;
            const prosper::frontend::RendererCopyReader copy_reader(
                item.code_addr, r->gpu_addr, gap ? gap : "");
            if (volume_bytes_needed && !gap &&
                overlaps_unpublished_renderer_volume(r->gpu_addr, resource_bytes)) {
                // Nobody sees these bytes of the volume again. Its other bytes stay the renderer's.
                renderer_owned = false;
            } else if (const char* why = compute_renderer_volume_refusal(
                           r->gpu_addr, resource_bytes, volume_bytes_needed)) {
                skip_image(r, why, (std::string("; no full overwrite: ") + gap).c_str());
                break;
            } else if (renderer_owned && volume_bytes_needed) {
                // A volume there may just have gone to guest memory, which owns the bytes from then
                // on. Beast of Reincarnation reuses its memory for a flat image.
                renderer_owned = is_live_render_target(r->gpu_addr);
            }
            // Exact write-only storage aliases already have a fully prepared canonical image.
            // Fold before requesting a second RTT snapshot: the owner supplies current inputs
            // and publishes the combined result, so the duplicate needs no separate preparation.
            // Keep the ownership query above: the live renderer also drains pending guest writes.
            // Sampled/imported representations and mixed-access bindings retain the late path.
            const auto& decl = image_descriptors[i];
            if (bi.storage && decl.writable && !decl.readable && !decl.atomic_access) {
                for (size_t j = 0; j < i; ++j) {
                    const BoundImage& owner = images[j];
                    const auto& owner_decl = image_descriptors[j];
                    if (!owner.storage || owner.alias_of != SIZE_MAX || !owner.resource ||
                        !owner_decl.writable || owner_decl.readable || owner_decl.atomic_access)
                        continue;
                    const bool same_representation =
                        decl.image_numeric_class == owner_decl.image_numeric_class &&
                        decl.storage_image_format == owner_decl.storage_image_format &&
                        decl.image_dim == owner_decl.image_dim &&
                        decl.image_arrayed == owner_decl.image_arrayed &&
                        decl.image_multisampled == owner_decl.image_multisampled &&
                        decl.image_depth == owner_decl.image_depth &&
                        bi.native_float_storage == owner.native_float_storage &&
                        bi.native_uint_storage == owner.native_uint_storage &&
                        bi.packed_r11_storage == owner.packed_r11_storage &&
                        bi.graphics_sampled_usage == owner.graphics_sampled_usage &&
                        !owner.imported && !owner.depth_bits_source &&
                        !owner.unorm_rtt_value_reuse;
                    const prosper::gpu::ComputeImageViewShape owner_shape{
                        owner.storage, owner.texel_depth, owner.array_layers};
                    const prosper::gpu::ComputeImageViewShape this_shape{
                        bi.storage, bi.texel_depth, bi.array_layers};
                    if (!prosper::gpu::shader_resource_same_view(
                            *owner.resource, *r, owner_shape, this_shape, same_representation))
                        continue;
                    bind_image_alias(i, j, image_start);
                    break;
                }
                if (bi.alias_of != SIZE_MAX) continue;
            }
            static const uint32_t render_scale = [] {
                const char* e = std::getenv("PROSPER_RENDER_SCALE");
                const long v = e ? std::strtol(e, nullptr, 10) : 1;
                return v > 0 ? static_cast<uint32_t>(v) : 1u;
            }();
            static const bool unorm_rtt_value_reuse_enabled =
                std::getenv("PROSPER_NO_UNORM_RTT_VALUE_REUSE") == nullptr &&
                // Preserve the recovery switch published with the normalized-sampling first step.
                std::getenv("PROSPER_NO_NORMALIZED_UNORM_RTT_BIND") == nullptr;
            if (renderer_owned && !volume_seed && (dim_3d || several_layers_2d || r->depth != 1)) {
                // The renderer cache represents one concrete 2D color image. An address match from
                // a 3D/layered descriptor is therefore a resource-lifetime alias, not that cached
                // surface: Vulkan/guest allocators routinely recycle one base across incompatible
                // views. Its canonical 2D pixels cannot seed the layered layout, while the new
                // resource's guest backing is the only representation with the requested shape.
                renderer_owned = false;
                if (trace)
                    std::fprintf(stderr,
                                 "[compute]   renderer RTT dimensional-view miss binding=%u "
                                 "addr=0x%llx requested=%ux%ux%u dim=%u -> guest backing\n",
                                 bi.binding, (unsigned long long)r->gpu_addr,
                                 r->width, r->height, r->depth, r->img_dim);
            }
            // Bind the renderer's own image when it is authoritative and either exactly matches the
            // sampled view (#1095, phase 2 of #1091) or carries proven value-equivalent UNORM data.
            // RGBA8 and RGBA16F exact views avoid a CPU snapshot entirely; a float RGBA16_UNORM view
            // may also consume canonical RGBA8 because byte*257/65535 == byte/255. The independent
            // extent check below still rejects a scaled image for texel fetch/query access. Other
            // aliases and numeric conversions keep the snapshot path below.
            using prosper::frontend::DepthPlaneRead;   // shared/rtt/depth_plane_view.hpp
            const bool plain_2d_sample = !bi.storage && !dim_1d && !dim_3d && !several_layers_2d &&
                                         r->depth == 1 &&
                                         (r->img_dim == 1 || one_layer_2d_array_view);
            const prosper::frontend::DepthPlaneView depth_view =
                plain_2d_sample ? prosper::frontend::depth_plane_view(r->format, r->num_components)
                                : prosper::frontend::DepthPlaneView{};
            const bool depth_float_import_eligible = depth_view.read == DepthPlaneRead::Float;
            const bool stencil_import_eligible = depth_view.read == DepthPlaneRead::Stencil;
            const bool depth_bits_import_eligible =
                depth_view.read == DepthPlaneRead::Bits || stencil_import_eligible;
            const bool depth_import_eligible = depth_view.read != DepthPlaneRead::None;
            // Persistent renderer images do not carry VK_IMAGE_USAGE_STORAGE_BIT, and a writable
            // storage import would also leave overlapping guest buffer aliases stale. Storage
            // descriptors therefore retain the owned-image + guest-writeback path.
            if (renderer_owned && !bi.storage && r->compression_enabled && r->metadata_addr)
                if (const uint64_t plane = prosper::gpu::gpu_capture_dcc_metadata_footprint(*r))
                    prosper::gpu::register_live_rtt_dcc_plane(r->gpu_addr, r->metadata_addr, plane);
            // The renderer's image has one level. A module that fetches another one gets an image of
            // the whole chain instead, with level zero copied from the renderer.
            const auto chain_need = chain_needs[i];
            const bool fetches_chain = chain_need == prosper::frontend::ChainNeed::Fetched &&
                                       shader_resource_compute_mip_chain_levels(*r) > 1u;
            // Where every level can be had on the GPU as it is, the image is assembled there, for a
            // module that samples other levels too.
            const prosper::gpu::MipChainPlan assembled_chain =
                !bi.storage && chain_need != prosper::frontend::ChainNeed::BaseLevel &&
                        (renderer_owned ||
                         !depth_import_eligible)   // a depth plane has its own import
                    ? prosper::frontend::assembled_chain_plan(*r)
                    : prosper::gpu::MipChainPlan{};
            if (assembled_chain.valid &&
                prosper::frontend::pin_renderer_levels(*r, assembled_chain, ctx.device,
                                                       render_scale, bi.layer_seeds))
                renderer_owned = false;   // level zero is the renderer's image or guest memory
            if (!bi.storage && (renderer_owned || depth_import_eligible) &&
                bi.layer_seeds.empty() && !(renderer_owned && fetches_chain) && !dim_1d &&
                !dim_3d && !several_layers_2d && r->depth == 1 && !r->depth_compare) {
                LiveTargetImageImport import;
                const bool scalable_normalized_sampling =
                    image_descriptors[i].normalized_sampling &&
                    !image_descriptors[i].texel_access;
                const bool format_float_sampling = image_descriptors[i].sampled_float;
                const LiveTargetImageRequest import_request{
                    .width = r->width,
                    .height = r->height,
                    .render_scale = render_scale,
                    .depth_texel_bytes = depth_view.texel_bytes,
                    .stencil_plane = stencil_import_eligible,
                    .normalized_sampling = scalable_normalized_sampling};
                const auto import_start = ComputeClock::now();
                const bool import_available = import_live_render_target_image(
                    r->gpu_addr, import_request, import);
                import_ms = std::chrono::duration<double, std::milli>(
                    ComputeClock::now() - import_start).count();
                if (trace || image_timing)
                    std::fprintf(stderr,
                                 "[compute]   direct RTT candidate binding=%u addr=0x%llx "
                                 "requested=f%u/c%u dim=%u extent=%ux%u available=%u "
                                 "refusal=%s "
                                 "imported=%ux%u/%u kind=%s native=%u "
                                 "same-device=%u transfer-src=%u layout=%u "
                                 "code=0x%llx hash=0x%016llx\n",
                                 bi.binding, (unsigned long long)r->gpu_addr,
                                 (unsigned)r->format, r->num_components, r->img_dim,
                                 r->width, r->height, import_available ? 1u : 0u,
                                 prosper::gpu::live_target_import_refusal_name(import.refusal),
                                 import.width, import.height, (unsigned)import.format,
                                 import.kind == LiveTargetImageImport::Kind::Depth
                                     ? "depth" : "color",
                                 import.native_format,
                                 import.device == static_cast<void*>(ctx.device) ? 1u : 0u,
                                 import.transfer_src ? 1u : 0u, import.layout,
                                 (unsigned long long)item.code_addr,
                                 (unsigned long long)timing_program_hash);
                if (!import_available)
                    bi.sampled_import_decision =
                        prosper::gpu::live_target_import_refusal_name(import.refusal);
                if (import_available) {
                    const bool depth_import =
                        import.kind == LiveTargetImageImport::Kind::Depth;
                    const VkFormat depth_format = static_cast<VkFormat>(import.native_format);
                    const bool compatible_format =
                        depth_import ? depth_import_eligible &&
                                           ((depth_format == VK_FORMAT_D32_SFLOAT &&
                                             !stencil_import_eligible) ||
                                            depth_format == VK_FORMAT_D32_SFLOAT_S8_UINT)
                                     : direct_sampled_rtt_compatible(
                                           r->format, r->num_components ? r->num_components : 1,
                                           import.format,
                                           format_float_sampling && unorm_rtt_value_reuse_enabled);
                    const bool compatible_device =
                        import.device == static_cast<void*>(ctx.device);
                    // #4291: a raw copy keeps the renderer's canonical RGBA order, so a BGRA
                    // target is usable here only through the swizzled in-place sampled view below.
                    const bool color_bits_copy =
                        !import.component_order_bgra && ordinary_2d_view && !depth_import &&
                        compatible_device && import.transfer_src && import.width == r->width &&
                        import.height == r->height &&
                        import.format == LiveTargetPixelFormat::Rgba8Unorm &&
                        r->format == DataFormat::Uint8 && r->num_components == 4 &&
                        prosper::frontend::live_target_holds_guest_bits(
                            static_cast<VkFormat>(import.guest_format), VK_FORMAT_R8G8B8A8_UNORM) &&
                        image_descriptors[i].image_numeric_class == SpirvImageNumericClass::Uint;
                    const bool direct_extent =
                        prosper::frontend::rtt_direct_import_compatible(
                            bi.storage, r->width, r->height, import.width, import.height,
                            render_scale, scalable_normalized_sampling);
                    // Raw bit views cannot use the normalized-sampling scale exception: the
                    // transfer below copies exact texels and deliberately performs no resampling.
                    const bool depth_bits_extent =
                        import.width == r->width && import.height == r->height;
                    if (color_bits_copy) {
                        bi.color_bits_source = true;
                        bi.color_bits_image = static_cast<VkImage>(import.image);
                        bi.color_bits_saved_layout = import.layout;
                        bi.imported_addr = r->gpu_addr;
                        bi.imported_width = import.width;
                        bi.imported_height = import.height;
                    } else if (compatible_format && direct_extent && compatible_device &&
                               (!depth_bits_import_eligible || !depth_import ||
                                depth_bits_extent)) {
                        if (depth_import && depth_bits_import_eligible) {
                            bi.depth_bits_source = true;
                            bi.depth_bits_aspect = stencil_import_eligible
                                                       ? VK_IMAGE_ASPECT_STENCIL_BIT
                                                       : VK_IMAGE_ASPECT_DEPTH_BIT;
                            bi.depth_bits_image = static_cast<VkImage>(import.image);
                            bi.depth_bits_format = depth_format;
                            bi.depth_bits_saved_layout = import.layout;
                            bi.imported_addr = r->gpu_addr;
                            bi.imported_width = import.width;
                            bi.imported_height = import.height;
                            if (trace)
                                std::fprintf(stderr,
                                             "[compute]   bridged renderer %s bits binding=%u "
                                             "addr=0x%llx extent=%ux%u depth-format=%u "
                                             "sampled-format=%s\n",
                                             stencil_import_eligible ? "stencil" : "depth",
                                             bi.binding, (unsigned long long)r->gpu_addr,
                                             import.width, import.height,
                                             static_cast<unsigned>(depth_format),
                                             stencil_import_eligible ? "R8_UINT" : "R32_UINT");
                        } else {
                            bi.imported = true;
                            bi.imported_component_order_bgra = import.component_order_bgra;
                            bi.imported_depth = depth_import;
                            bi.imported_format = depth_import ? depth_format : VK_FORMAT_UNDEFINED;
                            bi.imported_pixel_format = import.format;
                            bi.imported_transfer_dst = import.transfer_dst;
                            bi.imported_addr = r->gpu_addr;
                            bi.imported_width = import.width;
                            bi.imported_height = import.height;
                            bi.imported_saved_layout = import.layout;
                            bi.image = static_cast<VkImage>(import.image);
                            live_target.width = import.width;
                            live_target.height = import.height;
                            live_target.format = import.format;
                            if (trace)
                                std::fprintf(stderr,
                                             "[compute]   bound renderer RTT in place binding=%u "
                                             "class=%s addr=0x%llx extent=%ux%u format=%s\n",
                                             bi.binding, bi.storage ? "storage" : "sampled",
                                             (unsigned long long)r->gpu_addr,
                                             import.width, import.height,
                                             depth_import ? "depth"
                                                 : prosper::frontend::live_target_pixel_format_name(
                                                       import.format));
                        }
                    } else {
                        // Not our exact contract (a different device or a stale aliased view).
                        bi.sampled_import_decision = !compatible_format   ? "format-mismatch"
                                                     : !direct_extent     ? "extent-mismatch"
                                                     : !compatible_device ? "device-mismatch"
                                                                          : "depth-extent-mismatch";
                        release_live_render_target_image(r->gpu_addr);
                    }
                }
            }
            // A partial storage write needs the old target contents, but an exact sampled binding
            // earlier in this dispatch may already have borrowed those pixels directly from the
            // renderer. Seed the private writable image from that Vulkan image below instead of
            // materializing the complete RTT on the CPU and immediately uploading it again.
            if (renderer_owned && !volume_seed && bi.storage && bi.native_float_storage &&
                !bi.storage_write_mask) {
                for (size_t j = 0; j < i; ++j) {
                    const BoundImage& source = images[j];
                    const ShaderResource* p = source.resource;
                    if (!source.imported || source.imported_depth || source.storage || !p)
                        continue;
                    // #4291: the seed is a raw copy, and the mirror writes the result back raw. A
                    // BGRA-as-RGBA source is readable only through its swizzled sampled view.
                    if (source.imported_component_order_bgra) continue;
                    // A view may import a target of another format; its texels cannot be copied.
                    if (prosper::frontend::live_target_pixel_format_vk(
                            source.imported_pixel_format) != native_storage_format)
                        continue;
                    if (p->gpu_addr != r->gpu_addr || p->width != r->width ||
                        p->height != r->height || p->depth != r->depth ||
                        p->format != r->format || p->num_components != r->num_components)
                        continue;
                    if (!prosper::frontend::rtt_gpu_seed_import_extent_compatible(
                            r->width, r->height,
                            source.imported_width, source.imported_height))
                        continue;
                    bi.seed_from_imported = j;
                    bi.mirror_result_to_imported =
                        prosper::frontend::live_rtt_compute_mirror_eligible(
                            true, source.imported_transfer_dst,
                            PROSPER_ENV_ON_PER_SUBMIT("PROSPER_NO_COMPUTE_RTT_MIRROR"));
                    if (trace)
                        std::fprintf(stderr,
                                     "[compute]   GPU-seeded writable renderer RTT binding=%u "
                                     "from binding=%u addr=0x%llx extent=%ux%u\n",
                                     bi.binding, source.binding,
                                     (unsigned long long)r->gpu_addr, r->width, r->height);
                    break;
                }
            }
            // An exact renderer image can also seed a storage-only dispatch. Keep it a read-only
            // source: direct writable imports would bypass the guest mirror required by aliases.
            // The sampled-sibling path above remains preferred and owns its own import lifetime.
            if (renderer_owned && bi.storage && !bi.has_renderer_seed()) {
                const bool exact_rgba8 = bi.native_float_storage &&
                    r->format == DataFormat::Unorm8 && descriptor_components == 4 &&
                    native_storage_format == VK_FORMAT_R8G8B8A8_UNORM;
                const bool exact_packed_r11 = bi.packed_r11_storage &&
                    r->format == DataFormat::Float10_11_11 && descriptor_components == 3;
                const bool exact_format =
                    exact_packed_r11 || bi.native_uint_storage ||
                    (bi.native_float_storage &&
                     !(rgba16_compute_rtt_mirror_disabled &&
                       native_storage_format == VK_FORMAT_R16G16B16A16_SFLOAT));
                const bool exact_view =
                    exact_format && !bi.storage_write_mask && image_descriptors[i].image_dim == 1 &&
                    (!image_descriptors[i].image_arrayed || one_layer_2d_array_view) &&
                    !image_descriptors[i].image_multisampled && !image_descriptors[i].image_depth &&
                    r->depth == 1 && bi.array_layers == 1 && bi.texel_depth == 1 &&
                    shader_resource_compute_mip_chain_levels(*r) == 1 && !r->mip_chain_base_level &&
                    !r->layer_mip_offset_bytes && !r->in_mip_tail;
                bi.standalone_seed_decision = !bi.exact_storage_bytes() ? "view-raw-integer-module"
                                              : !exact_format           ? "view-format"
                                              : bi.storage_write_mask   ? "view-partial-write-mask"
                                                                        : "view-shape";
                if (exact_view) {
                    static const bool disabled =
                        std::getenv("PROSPER_NO_STANDALONE_RTT_SEED") != nullptr;
                    bi.standalone_seed_decision = "disabled";
                    if (!disabled) {
                        LiveTargetImageImport source;
                        // Integer texel coordinates require exact actual extents. A configured render
                        // scale does not matter when the imported Vulkan image itself matches.
                        const LiveTargetImageRequest request{
                            .width = r->width, .height = r->height, .render_scale = render_scale};
                        const bool time_seed = image_timing && perf_capture_timing;
                        const auto seed_start = time_seed
                            ? ComputeClock::now() : ComputeClock::time_point{};
                        const bool available =
                            import_live_render_target_image(r->gpu_addr, request, source);
                        if (time_seed)
                            import_ms += std::chrono::duration<double, std::milli>(
                                ComputeClock::now() - seed_start).count();
                        // Not a flat "the renderer said no": the importer now reports WHICH of its
                        // declines fired, and the consumer's fallback for any of them is a full CPU
                        // round trip of the image. A bare reason here cost a measurement pass.
                        bi.standalone_seed_decision =
                            prosper::gpu::live_target_import_refusal_name(source.refusal);
                        if (available) {
                            const char* reason =
                                !source.valid() ? "invalid-import"
                                : source.kind != LiveTargetImageImport::Kind::Color ? "not-color"
                                : source.device != static_cast<void*>(ctx.device)
                                    ? "device-mismatch"
                                : source.native_format !=
                                            static_cast<uint32_t>(
                                                live_target_pixel_format_vk(source.format)) ||
                                        !prosper::frontend::copies_renderer_texels(
                                            bi, native_storage_format, source.format)
                                    ? "format-mismatch"
                                : !source.transfer_src ? "no-transfer-src"
                                : !rtt_gpu_seed_import_extent_compatible(
                                      r->width, r->height, source.width, source.height)
                                    ? "extent-mismatch"
                                : source.layout == VK_IMAGE_LAYOUT_UNDEFINED ||
                                        source.layout == VK_IMAGE_LAYOUT_PREINITIALIZED
                                    ? "invalid-layout"
                                // A raw image copy keeps the renderer's canonical RGBA order; the
                                // identity storage view would then read a BGRA target's R and B
                                // exchanged (#4291); an RGBA8 one is seeded via BgraSeedScratch.
                                // Last, so the scratch grows only for an otherwise admitted seed.
                                : source.component_order_bgra &&
                                        !(exact_rgba8 && ctx.prepare_bgra_seed(r->width, r->height))
                                    ? "component-order"
                                    : "admitted";
                            bi.standalone_seed_decision = reason;
                            if (std::strcmp(reason, "admitted") == 0) {
                                bi.standalone_seed = source;
                                bi.standalone_seed_swap_rb = source.component_order_bgra;
                                prosper::frontend::hold_target_bytes(bi, *r, source.format);
                            } else {
                                release_live_render_target_image(r->gpu_addr);
                            }
                        }
                    }
                }
                if (trace || (image_timing && perf_capture_timing))
                    std::fprintf(stderr,
                        "[compute-rtt-seed] submit=%llu dispatch=%llu code=0x%llx "
                        "hash=0x%016llx binding=%u addr=0x%llx extent=%ux%u decision=%s\n",
                        (unsigned long long)item.submit_no, (unsigned long long)item.dispatch_index,
                        (unsigned long long)item.code_addr, (unsigned long long)timing_program_hash,
                        bi.binding, (unsigned long long)r->gpu_addr, r->width, r->height,
                        bi.standalone_seed_decision);
            }
            const auto cpu_copy_start = ComputeClock::now();
            if (renderer_owned && !bi.imported && !bi.color_bits_source &&
                !bi.has_renderer_seed()) {
                const bool flat = !dim_3d && r->depth == 1;
                const bool held =
                    flat && read_live_render_target(r->gpu_addr, live_target,
                                                    {r->width, r->height, render_scale});
                // Without pixels it has another extent, and guest memory is read below.
                const bool snapshot =
                    held && (live_target.pixels || live_target.width != r->width ||
                             live_target.height != r->height);
                // The renderer can hold a volume here whose memory this flat image reuses. The bytes
                // are then in guest memory, once the volume is published.
                const bool volume_here =
                    !snapshot && flat && overlaps_unpublished_renderer_volume(r->gpu_addr, 1);
                if (volume_here &&
                    !compute_renderer_volume_refusal(r->gpu_addr, resource_bytes, true)) {
                    renderer_owned = false;
                } else if (!snapshot) {
                    skip_image(r, "renderer-owned RTT has no readable snapshot"); break;
                }
            }
            if (renderer_owned && !bi.imported && !bi.color_bits_source &&
                !bi.has_renderer_seed()) {
                if (live_target.pixels)
                    prosper::frontend::note_renderer_image_cpu_copy(
                        *r, live_target, item.code_addr, bi.storage,
                        bi.storage ? bi.standalone_seed_decision : bi.sampled_import_decision,
                        ComputeClock::now() - cpu_copy_start);
                // #4291: the snapshot is canonical; compute decodes it as guest (BGRA) memory.
                prosper::frontend::restore_guest_component_order(live_target);
                // A target of another extent is not this view's: the check below skips it.
                bool restored_bits = false;
                if ((live_target.width == r->width && live_target.height == r->height) ||
                    prosper::frontend::rtt_scaled_extent_compatible(
                        r->width, r->height, live_target.width, live_target.height, render_scale)) {
                    using prosper::frontend::FoldedTarget;
                    const auto folded = prosper::frontend::restore_folded_target_bits(
                        live_target, r->format, r->num_components, bi.storage);
                    if (folded == FoldedTarget::Lost && bi.storage) {
                        // A store may replace every texel, so it runs; the log names the risk.
                        prosper::frontend::report_store_over_lost_bits(*r, live_target,
                                                                       item.code_addr);
                        renderer_owned = false;
                    } else if (folded == FoldedTarget::Lost) {
                        skip_image(r, "renderer-owned RTT no longer holds the guest's bits",
                                   prosper::frontend::lost_bits_detail(live_target, item.code_addr)
                                       .data());
                        break;
                    }
                    if (folded == FoldedTarget::GuestMemory) renderer_owned = false;
                    restored_bits = folded == FoldedTarget::Restored;
                }
                // A dimension mismatch is either (a) an exact PROSPER_RENDER_SCALE downscale (the renderer
                // rendered this same target at 1/scale; a compute op sampling it at native res sees e.g.
                // 480x270 cached for a 1920x1080 request), or (b) a genuine view ALIAS at a reused base
                // (Astro Bot renders 960x540 R11G11B10, then dispatches a 1216x684 R32 Z_X view at the same
                // base after a dynamic-resolution change — the snapshot is NOT this view). Only (a) upscales;
                // (b) still falls back to guest backing.
                //
                // The renderer rounds each native axis independently when it constructs a scaled target.
                // Requiring an exact integer ratio rejects legitimate non-divisible extents (for example
                // 1216x684 -> 405x228 at scale 3), so use the shared rounded-extent proof. A stale view alias
                // still fails unless BOTH cached axes equal the configured-scale result.
                if (live_target.width != r->width || live_target.height != r->height) {
                    const bool scaled_extent = prosper::frontend::rtt_scaled_extent_compatible(
                        r->width, r->height, live_target.width, live_target.height, render_scale);
                    const uint64_t bpp =
                        prosper::frontend::live_target_pixel_format_bytes(live_target.format);
                    if (bpp && scaled_extent && live_target.pixels &&
                        live_target.pixels->size() == (uint64_t)live_target.width * live_target.height * bpp) {
                        const uint32_t sw = live_target.width, sh = live_target.height;
                        auto up = std::make_shared<std::vector<uint8_t>>(
                            (size_t)r->width * r->height * (size_t)bpp);
                        const uint8_t* src = live_target.pixels->data();
                        uint8_t* dst = up->data();
                        for (uint32_t y = 0; y < r->height; y++) {
                            const uint32_t sy = std::min<uint32_t>(
                                sh - 1u, static_cast<uint32_t>(
                                    static_cast<uint64_t>(y) * sh / r->height));
                            for (uint32_t x = 0; x < r->width; x++) {
                                const uint32_t sx = std::min<uint32_t>(
                                    sw - 1u, static_cast<uint32_t>(
                                        static_cast<uint64_t>(x) * sw / r->width));
                                std::memcpy(dst + ((size_t)y * r->width + x) * bpp,
                                            src + ((size_t)sy * sw + sx) * bpp, bpp);
                            }
                        }
                        live_target.pixels = up;
                        live_target.width = r->width; live_target.height = r->height;
                        if (trace)
                            std::fprintf(stderr,
                                         "[compute]   renderer RTT upscaled binding=%u addr=0x%llx "
                                         "%ux%u -> %ux%u (RENDER_SCALE x%u)\n",
                                         bi.binding, (unsigned long long)r->gpu_addr, sw, sh,
                                         r->width, r->height, render_scale);
                    } else {
                        renderer_owned = false;
                        live_target_other_extent = true;
                        if (trace)
                            std::fprintf(stderr,
                                         "[compute]   renderer RTT view miss binding=%u addr=0x%llx "
                                         "cached=%ux%u requested=%ux%u -> guest backing\n",
                                         bi.binding, (unsigned long long)r->gpu_addr,
                                         live_target.width, live_target.height, r->width, r->height);
                    }
                }
                if (renderer_owned) {
                    const uint64_t bpp =
                        prosper::frontend::live_target_pixel_format_bytes(live_target.format);
                    if (!bpp) {
                        skip_image(r, "renderer-owned RTT snapshot has no mapped texel width"); break;
                    }
                    const uint64_t texels = static_cast<uint64_t>(r->width) * r->height;
                    if (texels > UINT64_MAX / bpp) {
                        skip_image(r, "renderer-owned RTT snapshot size overflow"); break;
                    }
                    const uint64_t expected = texels * bpp;
                    if (expected != live_target.pixels->size()) {
                        skip_image(r, "renderer-owned RTT snapshot byte count mismatch"); break;
                    }
                }
                if (renderer_owned && live_target.format == LiveTargetPixelFormat::R11G11B10Float &&
                    ((r->format != DataFormat::Float10_11_11 &&
                      (bi.storage || r->format != DataFormat::Uint10_11_11)) ||
                     (r->num_components ? r->num_components : 1u) != 3u)) {
                    // Keep native packed targets exact. Supporting a different typed view requires
                    // an explicit byte-compatible alias contract; interpreting these four bytes as
                    // RGBA8/FP16 would silently corrupt the compute input.
                    renderer_owned = false;
                    if (trace)
                        std::fprintf(stderr,
                                     "[compute]   renderer RTT packed-view miss binding=%u "
                                     "addr=0x%llx requested=f%u/c%u -> guest backing\n",
                                     bi.binding, (unsigned long long)r->gpu_addr,
                                     (unsigned)r->format,
                                     r->num_components ? r->num_components : 1u);
                }
                if (renderer_owned && !bi.storage &&
                    (r->format == DataFormat::Float32 || r->format == DataFormat::Uint16 ||
                     r->format == DataFormat::Uint32 || r->format == DataFormat::Uint2_10_10_10 ||
                     r->format == DataFormat::Unorm2_10_10_10 ||
                     r->format == DataFormat::Uint10_11_11 || r->format == DataFormat::Unorm5_6_5 ||
                     prosper::frontend::live_target_is_wide_unorm(live_target.format))) {
                    const uint64_t cached_bpp =
                        prosper::frontend::live_target_pixel_format_bytes(live_target.format);
                    const uint64_t requested_bpp =
                        prosper::frontend::guest_view_texel_bytes(r->format, r->num_components);
                    if (cached_bpp != requested_bpp) {
                        // A typed view is a bit reinterpretation of the target allocation. When the
                        // cached and requested texel widths differ, the renderer snapshot is a
                        // different alias and cannot be expanded or numerically converted safely.
                        renderer_owned = false;
                        if (trace)
                            std::fprintf(stderr,
                                         "[compute]   renderer RTT typed-view miss binding=%u "
                                         "addr=0x%llx cached-bpp=%llu requested-bpp=%llu "
                                         "-> guest backing\n",
                                         bi.binding, (unsigned long long)r->gpu_addr,
                                         (unsigned long long)cached_bpp,
                                         (unsigned long long)requested_bpp);
                    }
                }
                if (renderer_owned && bi.storage) {
                    const uint32_t nc = r->num_components ? r->num_components : 1;  // used by the trace below
                    // #3204: the compatibility rule lives in live_target_format.hpp, over the one table
                    // of handed-over formats.
                    const bool compatible =
                        prosper::frontend::live_target_format_matches_declaration(
                            live_target.format, r->format, r->num_components);
                    if (!compatible) {
                        // The same allocation can carry another target view before this compute
                        // operation (Astro Bot uses R8G8 and RGBA16F views at one base). A snapshot
                        // in the wrong storage format is not current bytes for this view.
                        renderer_owned = false;
                        if (trace)
                            std::fprintf(stderr,
                                         "[compute]   renderer RTT format miss binding=%u "
                                         "addr=0x%llx cached=%s requested=f%u/c%u -> guest backing\n",
                                         bi.binding, (unsigned long long)r->gpu_addr,
                                         prosper::frontend::live_target_pixel_format_name(
                                             live_target.format),
                                         (unsigned)r->format, nc);
                    } else if (!restored_bits) {
                        prosper::frontend::hold_target_bytes(bi, *r, live_target.format);
                    }
                }
                bi.unorm_rtt_value_reuse =
                    renderer_owned && !bi.storage && r->format == DataFormat::Unorm16 &&
                    live_target.format == LiveTargetPixelFormat::Rgba8Unorm &&
                    direct_sampled_rtt_compatible(
                        r->format, r->num_components ? r->num_components : 1u, live_target.format,
                        unorm_rtt_value_reuse_enabled && image_descriptors[i].sampled_float);
            }
            // Exact descriptor aliases share one Vulkan image. Storage aliases must observe the same
            // read/modify/write state and produce one guest writeback; sampled aliases avoid repeatedly
            // detiling and uploading Astro Bot's full-resolution source through dozens of SRT slots.
            for (size_t j = 0; j < i; j++) {
                const BoundImage& prior = images[j];
                const ShaderResource* p = prior.resource;
                // Identical guest descriptors can appear at multiple bindings with different
                // reflected access contracts. Do not fold an exact R16 upload into the value-equivalent
                // RGBA8 representation (or vice versa), and only share borrowed renderer images
                // when both bindings acquired the same concrete image/view format.
                const bool same_backing_representation =
                    // An unproven binding may read encoded bytes; a level-zero load may not.
                    (!r->compression_enabled || !p || p->proven_zero_mip == r->proven_zero_mip) &&
                    prior.imported == bi.imported &&
                    prior.depth_bits_source == bi.depth_bits_source &&
                    prior.color_bits_source == bi.color_bits_source &&
                    (!bi.color_bits_source || prior.color_bits_image == bi.color_bits_image) &&
                    prior.unorm_rtt_value_reuse == bi.unorm_rtt_value_reuse &&
                    (!bi.imported ||
                     (prior.image == bi.image && prior.imported_depth == bi.imported_depth &&
                      prior.imported_format == bi.imported_format &&
                      prior.imported_pixel_format == bi.imported_pixel_format)) &&
                    (!bi.depth_bits_source || (prior.depth_bits_image == bi.depth_bits_image &&
                                               prior.depth_bits_format == bi.depth_bits_format));
                // #3204: image identity now lives in gpu/resources/image_identity.hpp, where each
                // predicate is named and unit-tested. These were unnamed local expressions, which is
                // why #3205 could add a field that describes nothing for a single-level image and
                // break the aliasing GTA V's quadrant writes depend on, with no test able to see it.
                const prosper::gpu::ComputeImageViewShape prior_shape{
                    prior.storage, prior.texel_depth, prior.array_layers};
                const prosper::gpu::ComputeImageViewShape this_shape{
                    bi.storage, bi.texel_depth, bi.array_layers};
                const bool same_view = p && prosper::gpu::shader_resource_same_view(
                    *p, *r, prior_shape, this_shape, same_backing_representation);
                bool same_sampler = true;
                if (!bi.storage && same_view)
                    same_sampler = prosper::gpu::shader_resource_same_sampler(*p, *r);
                if (!same_view || !same_sampler) continue;
                bind_image_alias(i, j, image_start);
                break;
            }
            if (bi.alias_of != SIZE_MAX) continue;
            // native_cube_sampled counts its six faces here too. Omitting it sizes staging for
            // ONE layer while the decode packs width*height*depth texels out of it -- measured as
            // a SIGSEGV in storage_pack_float16x4_f16c before this term existed. Every guest-need
            // and decode branch below carries the SAME term for the same reason; a term present
            // here and missing there validates one slice and then reads six.
            const uint32_t sampled_layers = dim_cube_stacked      ? 6u
                                            : native_cube_sampled ? bi.array_layers
                                            : dim_2d_array        ? r->depth
                                                                  : 1u;
            const VkDeviceSize volume_texels = static_cast<VkDeviceSize>(r->width) * r->height *
                                               (dim_3d ? r->depth : sampled_layers);
            const uint32_t sampled_components = r->num_components ? r->num_components : 1;
            // ShaderResource::depth_compare describes the guest MIMG operation, not the Vulkan
            // descriptor type. Manual IMAGE_SAMPLE_C* lowering declares an ordinary color image
            // and compares its R channel in SPIR-V; only an actual Depth=1 OpTypeImage may use a
            // depth view and compare-enabled sampler here.
            const bool sampled_depth = !bi.storage && image_descriptors[i].image_depth &&
                                       dim_2d_array &&
                                       sampled_components == 1 &&
                                       (r->format == DataFormat::Float32 ||
                                        r->format == DataFormat::Unorm16);
            bi.depth_view = sampled_depth;
            if (image_descriptors[i].image_depth && !sampled_depth) {
                skip_image(r, "depth-compare image format/dimension unsupported"); break;
            }
            const bool sampled_float32 = !bi.storage && !sampled_depth &&
                                         r->format == DataFormat::Float32 &&
                                         sampled_components >= 1 && sampled_components <= 4;
            // Vulkan supplies (0, 0, 1) for missing sampled-image channels, exactly matching the
            // GCN texture result. Keep native one/two/four-channel widths instead of expanding an
            // R32 image to RGBA32F every dispatch. Three-channel optimal images are not universally
            // supported, so retain the portable four-channel expansion for that uncommon case.
            const bool sampled_float32_native = sampled_float32 && sampled_components != 3;
            // Native FP16 or the RGBA8 conversion: shared/compute/sampled_float16_view.hpp.
            const bool renderer_same_float16 =
                (live_target.format == LiveTargetPixelFormat::Rgba16Float &&
                 sampled_components == 4) ||
                (live_target.format == LiveTargetPixelFormat::R16Float &&
                 sampled_components == 1) ||
                (live_target.format == LiveTargetPixelFormat::Rg16Float &&
                 sampled_components == 2) ||
                sampled_rtt_snapshot_byte_compatible(r->format, sampled_components,
                                                     live_target.format);
            const bool sampled_float16_native = !bi.storage && r->format == DataFormat::Float16 &&
                                                prosper::frontend::sample_float16_natively(
                                                    {sampled_components, renderer_owned,
                                                     renderer_same_float16, bi.imported || dim_3d});
            const bool sampled_unorm8_native = !bi.storage && r->format == DataFormat::Unorm8 &&
                                               !r->srgb &&
                                               (sampled_components == 1 || sampled_components == 2);
            const bool sampled_unorm16_native = !bi.storage && r->format == DataFormat::Unorm16 &&
                                                (sampled_components == 1 || sampled_components == 2 ||
                                                 sampled_components == 4);
            // The guest's signed value v is read as max(v / 127, -1) or max(v / 32767, -1), as Vulkan
            // reads it, so the texels are copied. A renderer's target has no such layout: its
            // texels would need a conversion, and the format is refused below.
            const bool sampled_snorm_native =
                !bi.storage && !renderer_owned &&
                (r->format == DataFormat::Snorm8 || r->format == DataFormat::Snorm16) &&
                (sampled_components == 1 || sampled_components == 2 || sampled_components == 4);
            const bool sampled_uint8_native = !bi.storage && r->format == DataFormat::Uint8 &&
                                              (sampled_components == 1 || sampled_components == 2 ||
                                               sampled_components == 4);
            const bool sampled_uint16_native = !bi.storage && r->format == DataFormat::Uint16 &&
                                               (sampled_components == 1 || sampled_components == 2 ||
                                                sampled_components == 4);
            const bool sampled_uint32_native = !bi.storage && r->format == DataFormat::Uint32 &&
                                               (sampled_components == 1 || sampled_components == 2 ||
                                                sampled_components == 4);
            const uint32_t native_storage_bytes =
                bi.exact_storage_bytes() ? (prosper::gpu::packed_image_texel_bytes(r->format)
                                                ? prosper::gpu::packed_image_texel_bytes(r->format)
                                                : data_format_bytes(r->format) * sampled_components)
                                         : 0u;
            // The one bytes call site where 0 does NOT mean decline: zero is already this
            // expression's sentinel for "not an imported color binding", so an unmapped format would
            // silently fall through to the guest resource's texel width below rather than refuse.
            // Safe only because the importer never produces an unmapped format and -Werror=switch
            // stops a new enumerator from reaching here without a real width. Any future edit that
            // weakens either of those has to give this site its own explicit decline.
            const uint32_t imported_color_bytes = bi.imported && !bi.imported_depth
                ? prosper::frontend::live_target_pixel_format_bytes(bi.imported_pixel_format)
                : 0u;
            const bool sampled_uint10_11_11 =
                !bi.storage && r->format == DataFormat::Uint10_11_11 && sampled_components == 3;
            const bool sampled_unorm5_6_5 =
                !bi.storage && r->format == DataFormat::Unorm5_6_5 && sampled_components == 3;
            const uint32_t texel_bytes = imported_color_bytes       ? imported_color_bytes
                                         : bi.unorm_rtt_value_reuse ? 4u
                                         : bi.exact_storage_bytes() ? native_storage_bytes
                                         : bi.storage               ? 16u
                                         : sampled_float32_native   ? sampled_components * 4u
                                         : sampled_float32          ? 16u
                                         : sampled_depth            ? data_format_bytes(r->format)
                                         : sampled_float16_native   ? sampled_components * 2u
                                         : sampled_uint10_11_11     ? 8u
                                         : sampled_unorm5_6_5       ? 2u
                                         : sampled_uint32_native    ? sampled_components * 4u
                                         : sampled_uint16_native    ? sampled_components * 2u
                                         : sampled_unorm16_native   ? sampled_components * 2u
                                         : sampled_snorm_native
                                             ? sampled_components * data_format_bytes(r->format)
                                         : sampled_uint8_native  ? sampled_components
                                         : sampled_unorm8_native ? sampled_components
                                                                 : 4u;
            const bool sampled_r11g11b10 = !bi.storage &&
                r->format == DataFormat::Float10_11_11 && sampled_components == 3;
            // Fidelity GTA V feeds a full-resolution packed R10G10B10A2 scene surface into a
            // compute post-process.  Storage already supports this exact guest word, but the
            // sampled path used to fall through the generic per-component-width test (packed
            // formats deliberately report zero there) and skipped the complete dispatch.  Vulkan's
            // A2B10G10R10 layout has the same low-to-high R/G/B/A bit placement as GFX10 format 50,
            // so a detile followed by a byte copy is both sufficient and lossless.
            const bool sampled_unorm2_10_10_10 = !bi.storage &&
                r->format == DataFormat::Unorm2_10_10_10 && sampled_components == 4;
            const bool sampled_uint2_10_10_10 =
                !bi.storage && r->format == DataFormat::Uint2_10_10_10 && sampled_components == 4;
            const VkFormat native_bc_format =
                bi.storage || bi.imported || bi.depth_view || dim_1d || query_only_as_1d
                    ? VK_FORMAT_UNDEFINED
                    : ctx.bc_formats.sampled_format(*r, dim_3d, dim_cube_stacked);
            const VkFormat image_format =
                native_bc_format != VK_FORMAT_UNDEFINED ? native_bc_format
                : bi.imported_depth                     ? bi.imported_format
                : bi.imported
                    ? prosper::frontend::live_target_pixel_format_vk(bi.imported_pixel_format)
                : bi.unorm_rtt_value_reuse                          ? VK_FORMAT_R8G8B8A8_UNORM
                : bi.packed_r11_storage                             ? VK_FORMAT_R32_UINT
                : bi.native_uint_storage || bi.native_float_storage ? native_storage_format
                : bi.storage                                        ? VK_FORMAT_R32G32B32A32_UINT
                : sampled_depth ? (r->format == DataFormat::Float32 ? VK_FORMAT_D32_SFLOAT
                                                                    : VK_FORMAT_D16_UNORM)
                : sampled_float16_native
                    ? (sampled_components == 1   ? VK_FORMAT_R16_SFLOAT
                       : sampled_components == 2 ? VK_FORMAT_R16G16_SFLOAT
                                                 : VK_FORMAT_R16G16B16A16_SFLOAT)
                : sampled_uint8_native  ? (sampled_components == 1   ? VK_FORMAT_R8_UINT
                                           : sampled_components == 2 ? VK_FORMAT_R8G8_UINT
                                                                     : VK_FORMAT_R8G8B8A8_UINT)
                : sampled_uint16_native ? (sampled_components == 1   ? VK_FORMAT_R16_UINT
                                           : sampled_components == 2 ? VK_FORMAT_R16G16_UINT
                                                                     : VK_FORMAT_R16G16B16A16_UINT)
                : sampled_uint32_native ? (sampled_components == 1   ? VK_FORMAT_R32_UINT
                                           : sampled_components == 2 ? VK_FORMAT_R32G32_UINT
                                                                     : VK_FORMAT_R32G32B32A32_UINT)
                : sampled_r11g11b10     ? VK_FORMAT_B10G11R11_UFLOAT_PACK32
                : sampled_unorm5_6_5    ? VK_FORMAT_B5G6R5_UNORM_PACK16
                : sampled_unorm2_10_10_10 ? VK_FORMAT_A2B10G10R10_UNORM_PACK32
                : sampled_uint2_10_10_10  ? VK_FORMAT_A2B10G10R10_UINT_PACK32
                : sampled_uint10_11_11    ? VK_FORMAT_R16G16B16A16_UINT
                : sampled_unorm8_native
                    ? (sampled_components == 1 ? VK_FORMAT_R8_UNORM : VK_FORMAT_R8G8_UNORM)
                : sampled_unorm16_native
                    ? (sampled_components == 1   ? VK_FORMAT_R16_UNORM
                       : sampled_components == 2 ? VK_FORMAT_R16G16_UNORM
                                                 : VK_FORMAT_R16G16B16A16_UNORM)
                : sampled_snorm_native ? sampled_snorm_vk_format(r->format, sampled_components)
                : sampled_float32_native
                    ? (sampled_components == 1   ? VK_FORMAT_R32_SFLOAT
                       : sampled_components == 2 ? VK_FORMAT_R32G32_SFLOAT
                                                 : VK_FORMAT_R32G32B32A32_SFLOAT)
                : sampled_float32 ? VK_FORMAT_R32G32B32A32_SFLOAT
                                  : VK_FORMAT_R8G8B8A8_UNORM;
            bi.materialized_format = image_format;
            // Most storage images use raw uvec4 channels; reflected exact paths keep native-width
            // bytes. Most sampled formats normalize to RGBA8, while HDR/integer formats stay native.
            // #3048: the T#-declared mip chain. `shader_resource_compute_mip_chain_levels` is the
            // ONE derivation the recompiler also reads before it lowers IMAGE_LOAD_MIP with an
            // explicit LOD, so this backend must materialize exactly what that function reports.
            // A module that fetches another level is declined when its binding cannot carry the
            // chain; one that does not is served by a single level.
            const uint32_t declared_chain_levels =
                prosper::gpu::shader_resource_compute_mip_chain_levels(*r);
            uint32_t chain_levels = 1u;
            prosper::gpu::MipChainPlan mip_chain;
            VkDeviceSize mip_chain_extra_bytes = 0;
            if (declared_chain_levels > 1u) {
                mip_chain = prosper::gpu::shader_resource_compute_mip_chain_plan(*r);
                // Volume chains (#4842, #5561) carry the same independent terms, except the
                // texel count folds the depth axis and dim_3d is the admitted shape rather
                // than an exclusion. sampled_layers/array_layers are 1 for these through
                // the same alias-shape derivation every other shape uses.
                const bool volume_chain = dim_3d && r->img_dim == 2u &&
                                          prosper::gpu::mip_chain_plan_is_volume(mip_chain) &&
                                          !r->layer_stride_bytes && !r->layer_mip_offset_bytes;
                const uint64_t chain_texels =
                    volume_chain ? static_cast<uint64_t>(r->width) * r->height * r->depth
                                 : static_cast<uint64_t>(r->width) * r->height * mip_chain.layers;
                const bool chain_width_agrees =
                    volume_chain                ? prosper::gpu::volume_chain_backend_width_agrees(
                                                      mip_chain, r->mip_chain_bytes_per_block, texel_bytes, false)
                    : bc_block_bytes(r->format) ? native_bc_format != VK_FORMAT_UNDEFINED
                                                : texel_bytes == r->mip_chain_bytes_per_block;
                const bool chain_binding_shape =
                    mip_chain.valid && mip_chain.level_count == declared_chain_levels &&
                    !bi.storage && !bi.imported && !bi.depth_bits_source && !bi.color_bits_source &&
                    (!renderer_owned || fetches_chain) && !bi.unorm_rtt_value_reuse &&
                    !bi.depth_view && !dim_1d && (!dim_3d || volume_chain) && !dim_cube_stacked &&
                    !cube_face_as_2d && sampled_layers == mip_chain.layers &&
                    bi.array_layers == mip_chain.layers && !bi.stacked_cube &&
                    volume_texels == chain_texels && chain_width_agrees &&
                    (r->format != DataFormat::Float16 || sampled_float16_native);
                // A volume always gets its chain: that a base level alone is laid out right was not
                // tested for every volume layout.
                const bool other_levels =
                    volume_chain || chain_need != prosper::frontend::ChainNeed::BaseLevel;
                if ((chain_binding_shape && other_levels) || fetches_chain)
                    chain_levels = declared_chain_levels;
                if (!chain_binding_shape && chain_levels > 1u) {
                    // `skip_image` warns once per address for the whole process while this drops
                    // the dispatch EVERY frame, so a lane reading a black frame would find one
                    // line from an hour ago and nothing since. Count it and re-report on a
                    // geometric schedule: loud early, bounded later.
                    static std::atomic<uint64_t> chain_shape_declines{0};
                    const uint64_t occurrence =
                        chain_shape_declines.fetch_add(1, std::memory_order_relaxed) + 1u;
                    if ((occurrence & (occurrence - 1u)) == 0u)
                        std::fprintf(stderr,
                                     "[compute-mip-chain] declined binding=%u addr=0x%llx "
                                     "levels=%u imported=%u rtt=%u (occurrence %llu; this "
                                     "dispatch is dropped every frame)\n",
                                     bi.binding, (unsigned long long)r->gpu_addr,
                                     declared_chain_levels, bi.imported ? 1u : 0u,
                                     renderer_owned ? 1u : 0u,
                                     (unsigned long long)occurrence);
                    skip_image(r, "declared mip chain not materializable for this binding shape");
                    break;
                }
                if (chain_levels > 1u) {
                    // Vulkan requires each region's bufferOffset to be a multiple of four AND of the
                    // texel block size; every width here is a power of two, so one alignment covers both.
                    const VkDeviceSize alignment =
                        std::max({4u, texel_bytes, bc_block_bytes(r->format)});
                    const VkDeviceSize level_zero_bytes =
                        volume_chain
                            ? volume_texels * texel_bytes
                            : prosper::frontend::chain_level_bytes(*r, mip_chain.levels[0]) *
                                  mip_chain.layers;
                    bi.mip_staging_offsets.assign(mip_chain.level_count, 0);
                    VkDeviceSize offset =
                        (level_zero_bytes + alignment - 1u) / alignment * alignment;
                    if (volume_chain) {
                        // Single derivation with the uploader below: volume_chain_upload
                        // computes the same offsets the upload fills.
                        const prosper::gpu::VolumeChainStaging staging =
                            prosper::gpu::volume_chain_staging_layout(mip_chain, texel_bytes,
                                                                      alignment);
                        if (staging.offsets.size() != mip_chain.level_count ||
                            staging.total_bytes < level_zero_bytes ||
                            staging.total_bytes > SIZE_MAX) {
                            skip_image(r, "volume chain staging layout disagrees with creation");
                            break;
                        }
                        for (uint32_t level = 1; level < mip_chain.level_count; ++level)
                            bi.mip_staging_offsets[level] =
                                static_cast<VkDeviceSize>(staging.offsets[level]);
                        mip_chain_extra_bytes =
                            static_cast<VkDeviceSize>(staging.total_bytes) - level_zero_bytes;
                    } else {
                        for (uint32_t level = 1; level < mip_chain.level_count; ++level) {
                            bi.mip_staging_offsets[level] = offset;
                            const VkDeviceSize level_bytes =
                                prosper::frontend::chain_level_bytes(*r, mip_chain.levels[level]) *
                                mip_chain.layers;
                            offset =
                                (offset + level_bytes + alignment - 1u) / alignment * alignment;
                        }
                        mip_chain_extra_bytes = offset - level_zero_bytes;
                    }
                    bi.mip_levels = mip_chain.level_count;
                }
            }
            if (!bi.layer_seeds.empty() && chain_levels == 1u) {
                skip_image(r, "a mip chain in the renderer's images has no binding shape");
                break;
            }
            if (chain_levels == 1u && chain_need == prosper::frontend::ChainNeed::Sampled)
                prosper::frontend::announce_base_level_only(*r, item.code_addr,
                                                            renderer_owned || bi.imported);
            const VkDeviceSize sbytes =
                native_bc_format != VK_FORMAT_UNDEFINED
                    ? static_cast<VkDeviceSize>((r->width + 3u) / 4u) * ((r->height + 3u) / 4u) *
                              bc_block_bytes(r->format) * (dim_3d ? r->depth : sampled_layers) +
                          mip_chain_extra_bytes
                    : volume_texels * texel_bytes + mip_chain_extra_bytes;
            if (!sbytes || sbytes > kMaxComputeImageBytes) {
                skip_image(r, "expanded image exceeds the 512 MiB backend bound"); break;
            }
            staging_bytes[i] = sbytes;

            const uint32_t sampled_bpb = bc_block_bytes(r->format);
            const uint32_t sampled_cb = data_format_bytes(r->format);
            const uint32_t sampled_nc = sampled_components;
            const bool sampled_rgba8 = r->format == DataFormat::Unorm8 && sampled_nc == 4;
            const bool sampled_uint8 = r->format == DataFormat::Uint8 && sampled_nc == 4;
            // Without a two-byte sRGB image these are widened to four bytes.
            const bool sampled_r8 = r->format == DataFormat::Unorm8 &&
                                    (sampled_nc == 1 || (sampled_nc == 2 && r->srgb));
            const bool sampled_f16 = r->format == DataFormat::Float16 &&
                                     sampled_nc >= 1 && sampled_nc <= 4;
            const bool sampled_f32 = sampled_float32;
            size_t sampled_guest_need = 0;
            const uint8_t* sampled_guest_source = nullptr;
            const uint8_t* sampled_dcc_metadata = nullptr;
            size_t sampled_dcc_metadata_bytes = 0;
            bool sampled_dcc_fast_clear = false;
            static const bool imported_guest_bypass_disabled =
                std::getenv("PROSPER_NO_IMPORTED_IMAGE_GUEST_BYPASS") != nullptr;
            static const bool sampled_dcc_fast_clear_disabled =
                std::getenv("PROSPER_NO_COMPUTE_DCC_FAST_CLEAR") != nullptr;
            if (!bi.depth_bits_source && !bi.color_bits_source &&
                compute_sampled_guest_prepare_required(bi.storage, renderer_owned, bi.imported,
                                                       imported_guest_bypass_disabled)) {
                // Resolve and validate the guest source before allocating staging. A proven cache
                // hit can then avoid the staging buffer/map as well as conversion and GPU upload.
                if (sampled_bpb && dim_3d) {
                    const ShaderResource blocks = prosper::gpu::blocks_as_texels(*r);
                    if (!prosper::gpu::volume_layout_applies(blocks, sampled_bpb)) {
                        skip_image(
                            r, "block-compressed 3D texture in a layout that is not a volume's");
                        break;
                    }
                    sampled_guest_need = prosper::gpu::volume_source_bytes(blocks, sampled_bpb);
                } else if (sampled_bpb) {
                    const uint32_t bw = (r->width + 3) / 4, bh = (r->height + 3) / 4;
                    const size_t slice = r->tile_mode
                        ? tiled_elements_bytes(bw, bh, sampled_bpb, r->tile_mode)
                        : static_cast<size_t>(bw) * bh * sampled_bpb;
                    if (cube_face_as_2d && r->layer_stride_bytes) {
                        const size_t selected_slice = r->in_mip_tail
                            ? r->mip_tail_bytes
                            : (r->tile_mode
                                   ? slice
                                   : linear_sampled_row_pitch(bw, sampled_bpb) * bh);
                        const size_t level_offset = r->in_mip_tail
                            ? 0u : r->layer_mip_offset_bytes;
                        if (!selected_slice || level_offset > SIZE_MAX - selected_slice) {
                            skip_image(r, "sampled cube-face backing size overflows"); break;
                        }
                        sampled_guest_need = level_offset + selected_slice;
                    } else if ((dim_2d_array || dim_cube_stacked || native_cube_sampled) && sampled_layers > 1) {
                        const size_t selected_slice = r->in_mip_tail
                            ? r->mip_tail_bytes : slice;
                        const size_t layer_stride = r->layer_stride_bytes
                            ? r->layer_stride_bytes : selected_slice;
                        const size_t level_offset = r->in_mip_tail
                            ? 0u : r->layer_mip_offset_bytes;
                        if (!selected_slice ||
                            layer_stride > SIZE_MAX / (sampled_layers - 1u) ||
                            level_offset > SIZE_MAX - layer_stride * (sampled_layers - 1u) ||
                            selected_slice > SIZE_MAX -
                                (layer_stride * (sampled_layers - 1u) + level_offset)) {
                            skip_image(r, "sampled array backing size overflows"); break;
                        }
                        sampled_guest_need =
                            layer_stride * (sampled_layers - 1u) + level_offset + selected_slice;
                    } else {
                        sampled_guest_need = slice;
                    }
                } else if (sampled_rgba8 || sampled_uint8 || sampled_r8 || sampled_f16 ||
                           sampled_f32 || sampled_r11g11b10 || sampled_unorm8_native ||
                           sampled_unorm2_10_10_10 || sampled_uint2_10_10_10 ||
                           sampled_uint10_11_11 || sampled_unorm5_6_5 || sampled_unorm16_native ||
                           sampled_snorm_native || sampled_uint8_native || sampled_uint16_native ||
                           sampled_uint32_native || sampled_depth) {
                    const uint32_t packed_bytes = prosper::gpu::packed_image_texel_bytes(r->format);
                    const uint32_t bpt = packed_bytes ? packed_bytes : sampled_cb * sampled_nc;
                    if (cube_face_as_2d && r->layer_stride_bytes) {
                        const size_t selected_slice = r->in_mip_tail
                            ? r->mip_tail_bytes
                            : (r->tile_mode
                                   ? tiled_surface_bytes(
                                         r->width, r->height, r->tile_mode, 0, bpt)
                                   : (r->linear_row_pitch_bytes
                                          ? linear_array_surface_bytes(*r, bpt)
                                          : static_cast<size_t>(r->width) * r->height * bpt));
                        const size_t level_offset = r->in_mip_tail
                            ? 0u : r->layer_mip_offset_bytes;
                        if (!selected_slice || level_offset > SIZE_MAX - selected_slice) {
                            skip_image(r, "sampled cube-face backing size overflows"); break;
                        }
                        sampled_guest_need = level_offset + selected_slice;
                    } else if (r->tile_mode && prosper::gpu::volume_layout_applies(*r, bpt)) {
                        sampled_guest_need = prosper::gpu::volume_source_bytes(*r, bpt);
                    } else if ((dim_2d_array || dim_cube_stacked || native_cube_sampled) &&
                               sampled_layers > 1) {
                        const size_t slice = r->in_mip_tail
                            ? r->mip_tail_bytes
                            : (r->tile_mode
                                   ? tiled_surface_bytes(
                                         r->width, r->height, r->tile_mode, 0, bpt)
                                   : (r->layer_stride_bytes
                                          ? linear_array_surface_bytes(*r, bpt)
                                          : static_cast<size_t>(r->width) * r->height * bpt));
                        const size_t layer_stride = r->layer_stride_bytes
                            ? r->layer_stride_bytes : slice;
                        const size_t level_offset = r->in_mip_tail
                            ? 0u : r->layer_mip_offset_bytes;
                        if (!slice || layer_stride > SIZE_MAX / (sampled_layers - 1u) ||
                            level_offset > SIZE_MAX - layer_stride * (sampled_layers - 1u) ||
                            slice > SIZE_MAX -
                                (layer_stride * (sampled_layers - 1u) + level_offset)) {
                            skip_image(r, "sampled array backing size overflows"); break;
                        }
                        sampled_guest_need =
                            layer_stride * (sampled_layers - 1u) + level_offset + slice;
                    } else {
                        const size_t row_pitch = compute_linear_row_pitch(*r, bpt);
                        bi.guest_row_pitch = row_pitch;
                        sampled_guest_need =
                            r->tile_mode
                                ? tiled_surface_bytes(r->width, r->height, r->tile_mode, 0, bpt)
                                : (row_pitch ? row_pitch * (r->height - 1u) + size_t(r->width) * bpt
                                             : static_cast<size_t>(volume_texels) * bpt);
                    }
                } else {
                    skip_image(r, "sampled format not decodable yet"); break;
                }
                if (!sampled_guest_need || sampled_guest_need > kMaxComputeImageBytes ||
                    sampled_guest_need > UINT32_MAX) {
                    skip_image(r, "sampled backing exceeds the 512 MiB backend bound"); break;
                }
                bi.guest_bytes = sampled_guest_need;

                // A complete uniform DCC fast-clear plane is the authoritative image contents;
                // compressed base bytes are intentionally meaningless in that state. This probe
                // happens before resolving the base pointer so a valid fast clear never reads or
                // validates tens of MiB of irrelevant compressed allocation bytes (only code 0x10
                // keeps its value there; see sampled_clear_color.hpp).
                if (r->compression_enabled) {
                    const uint64_t metadata_bytes = gpu_capture_dcc_metadata_footprint(*r);
                    if (metadata_bytes && metadata_bytes <= SIZE_MAX &&
                        metadata_bytes <= UINT32_MAX) {
                        sampled_dcc_metadata_bytes = static_cast<size_t>(metadata_bytes);
                        if (r->dcc_metadata_host_data) {
                            if (r->dcc_metadata_host_data_size >= metadata_bytes)
                                sampled_dcc_metadata = r->dcc_metadata_host_data;
                        } else if (guest_readable(
                                       r->metadata_addr,
                                       static_cast<uint32_t>(metadata_bytes))) {
                            sampled_dcc_metadata = reinterpret_cast<const uint8_t*>(
                                uintptr_t(r->metadata_addr));
                        }
                    }
                }
                bi.sampled_metadata = sampled_dcc_metadata;
                bi.sampled_metadata_bytes = sampled_dcc_metadata_bytes;
                auto clear = prosper::frontend::sampled_clear_color(
                    *r, !bi.storage && !renderer_owned && !bi.imported,
                    image_descriptors[i].image_arrayed, sampled_dcc_fast_clear_disabled,
                    sampled_dcc_metadata, sampled_dcc_metadata_bytes, sampled_guest_need, [&] {
                        const bool readable =
                            r->host_data
                                ? r->host_data_size >= sampled_guest_need
                                : guest_readable(r->gpu_addr,
                                                 static_cast<uint32_t>(sampled_guest_need));
                        return readable ? resource_bytes_for(r, sampled_guest_need) : nullptr;
                    });
                // The same for a depth array, whose plane is HTILE. Not once prosper has drawn with
                // it: the plane does not show that.
                if (!clear && !bi.storage && !renderer_owned && !bi.imported &&
                    prosper::frontend::depth_array_is_cleared(*r) &&
                    !prosper::gpu::overlaps_retained_depth_metadata(r->metadata_addr, 1))
                    clear = prosper::frontend::ClearColor{0.0f, 0.0f, 0.0f, 1.0f};
                sampled_dcc_fast_clear = prosper::frontend::record_uniform_clear(bi, clear);
                if (sampled_dcc_fast_clear && live_target_other_extent)
                    prosper::frontend::announce_clear_over_live_target(*r, item.code_addr);
                if (sampled_dcc_fast_clear && trace)
                    std::fprintf(stderr,
                                 "[compute]   sampled DCC fast-clear binding=%u addr=0x%llx "
                                 "meta=0x%llx code=0x%02x -> GPU clear\n",
                                 bi.binding, (unsigned long long)r->gpu_addr,
                                 (unsigned long long)r->metadata_addr,
                                 sampled_dcc_metadata ? sampled_dcc_metadata[0] : 0);

                if (!sampled_dcc_fast_clear) {
                    // The bytes below are read as plain texels. A level-zero IMAGE_LOAD_MIP is
                    // compiled for a compressed resource only because this refuses it here, where
                    // it is known that neither the renderer nor a fast clear supplied the pixels.
                    if (r->proven_zero_mip &&
                        !prosper::frontend::compressed_base_proves_plain(*r)) {
                        skip_image(r,
                                   "compressed image_load_mip source has no authoritative pixels");
                        break;
                    }
                    prosper::frontend::announce_unproven_compressed_source(*r, item.code_addr);
                    // Further mip levels lie beside this one in the allocation, so a chain is read
                    // through the guest's address.
                    if (bi.mip_levels > 1u) {
                        sampled_guest_source = resource_bytes_for(r, sampled_guest_need);
                    } else {
                        const auto kept = kept_inputs.read(*r, sampled_guest_need);
                        sampled_guest_source = kept.data;
                        bi.input = kept.result;
                    }
                    const bool readable =
                        (r->host_data && r->host_data_size >= sampled_guest_need) ||
                        guest_mapped_readable(r->gpu_addr,
                                              static_cast<uint32_t>(sampled_guest_need));
                    if (!readable) { skip_image(r, "sampled surface unreadable"); break; }
                    // The chain's other levels live in the SAME allocation, below the selected
                    // level. Bound the whole span before any of it is dereferenced. A host-backed
                    // resource is bounded by its own span -- a capsule that owns the allocation
                    // qualifies (#3202), one that owns only the selected level does not -- and a
                    // guest-backed one by `guest_readable` over the same range. The host arm is
                    // the SAME predicate the level count used, not a second copy of it.
                    if (bi.mip_levels > 1u) {
                        if (!prosper::frontend::chain_allocation(*r, mip_chain)) {
                            skip_image(r, "declared mip chain allocation unreadable");
                            break;
                        }
                    }
                }

                static const bool dcc_cache_disabled =
                    std::getenv("PROSPER_NO_DCC_IMAGE_CACHE") != nullptr;
                // #3149: the all-0xff scan is a full pass over the metadata plane, per binding per
                // dispatch, and after this change nothing on the DEFAULT path acts on its result --
                // the gate below admits either way. Computing it anyway would add dead work to the
                // exact hot path this change exists to shorten, so it runs only when something can
                // consume it: the kill switch (which restores the old gate) or the compute trace
                // (which reports it). Skipping it leaves `dcc_cache_safe` false for a compressed
                // surface, which is what the new gate wants and what the old gate would have
                // concluded for anything that is genuinely compressed.
                bool dcc_cache_safe = !r->compression_enabled;
                if (r->compression_enabled && (dcc_cache_disabled || trace)) {
                    dcc_cache_safe = sampled_dcc_metadata && sampled_dcc_metadata_bytes &&
                        std::all_of(sampled_dcc_metadata,
                                    sampled_dcc_metadata + sampled_dcc_metadata_bytes,
                                    [](uint8_t value) { return value == 0xff; });
                }
                // Fast clears are keyed by metadata, not by the inactive base allocation. Keep
                // this first narrow path uncached rather than teaching the existing base-byte key
                // an unsafe partial identity; staging materialization is still far cheaper than
                // detiling and converting the 2x-larger FP16 base.
                // #3149: the DCC-metadata test is dropped from this gate, and the reason is that
                // it answers the wrong question. `dcc_cache_safe` asks whether the metadata plane
                // reads as all-0xff, i.e. "nothing is actually compressed"; what decides whether an
                // entry may be reused is whether the metadata can change the bytes this cache
                // serves. On the sampled path it cannot. The plane's only consumer here is
                // `sampled_clear_color`; the PROBE above runs it for every
                // compressed sampled surface, and what `!sampled_dcc_fast_clear` excludes is the
                // MATERIALIZATION that would act on its answer. The operative consequence is the
                // same and is the sentence to quote: what a cacheable entry replays is detile +
                // unpack of the BASE bytes and nothing else. (Stated precisely because the revision
                // this replaced died of a comment that asserted more than its code did.)
                // (This branch is already inside `compute_sampled_guest_prepare_required`, i.e.
                // !storage && !renderer_owned, so storage targets keep their own stricter gate.)
                // Base bytes are precisely what the validation in `acquire_cached_image` already
                // covers, so a compressed surface's cache identity was complete all along and the
                // metadata test was only ever costing hit rate -- on Stray, most of the detiling
                // work in the whole run. #3149 carries the census.
                //
                // This deliberately does NOT change how a compressed surface decodes -- only
                // whether that decode's result may be reused. If reading base bytes without
                // consulting a live DCC plane is wrong for some surface, it is equally wrong on
                // both sides of this branch, and the cache serves the same pixels the uncached path
                // would have uploaded. That is what makes the change pixel-neutral by construction,
                // and what the frame A/B on #3149 measures rather than assumes.
                //
                // `cache_candidate` gates more than the reuse the argument above covers:
                // `acquire_cached_image` (replay this decode's result), sampled RETENTION, and
                // `borrow_cached_image_for_compute_transfer` (seed from a retained STORAGE image --
                // a different source, not this decode). That borrow separately requires current
                // plain DCC metadata as well as the producer's base-range authority. Metadata can
                // change independently after storage writeback, including at a different allocation;
                // the base-byte decode cache's validation cannot authorize that retained image.
                //
                // Kill switch, and it earns its place: this admits a whole class of surface to a
                // cache it was previously excluded from, so a single variable must restore the old
                // behaviour exactly -- for bisecting a rendering report, and for that A/B. It gates
                // the entire change, because the gate below is now the entire change.
                // Designated, not positional: inserting a field into this struct must not be able
                // to silently re-bind these arguments.  #3149 lost a round to exactly that hazard
                // in ComputeImageCacheKey.
                bi.cache_candidate = compute_sampled_cache_gate_candidate({
                    .sampled_dcc_fast_clear = sampled_dcc_fast_clear,
                    .dcc_cache_safe = dcc_cache_safe,
                    .dcc_cache_disabled = dcc_cache_disabled,
                    .persistent_enabled = persistent_compute_image_enabled(
                        sbytes, ComputeImageCacheClass::sampled),
                });
                // #3048, #3291: a multi-level image's levels live throughout the same allocation.
                // When a valid, bounded mip chain plan covers the whole allocation, cache and validate
                // against the complete allocation footprint rather than level zero alone.
                const auto cache_span = compute_sampled_cache_span(
                    *r, bi.mip_levels, sampled_guest_need, mip_chain);
                if (!cache_span.eligible) bi.cache_candidate = false;
                if (bi.mip_levels > 1u && bi.layer_seeds.empty() &&
                    prosper::frontend::renderer_holds_chain_level(*r, mip_chain))
                    bi.cache_candidate = false;   // guest memory does not say when they change
                const VkFormat transfer_native_format =
                    compute_transfer_storage_vk_format(r->format, sampled_components);
                const bool float32_uint32_transfer_alias =
                    ordinary_2d_view && r->format == DataFormat::Float32 &&
                    sampled_components == 1 && image_format == VK_FORMAT_R32_SFLOAT;
                const VkFormat transfer_alias_storage_format =
                    float32_uint32_transfer_alias ? VK_FORMAT_R32_UINT : VK_FORMAT_UNDEFINED;
                const bool transfer_format_compatible =
                    compute_native_2d_transfer_format_compatible(
                        r->format, sampled_components);
                const bool native_transfer_dimension =
                    (dim_3d && native_3d_transfer_enabled()) ||
                    // One layer is the same copy whichever way the shader declares its view. Unity
                    // samples every screen texture as a one-layer array.
                    ((ordinary_2d_view || (dim_2d_array && !r->depth_compare)) &&
                     native_2d_transfer_enabled() && transfer_format_compatible);
                const bool transfer_hostless = !r->host_data;
                const bool transfer_format_match =
                    compute_transfer_vk_formats_bit_compatible(
                        r->format, sampled_components, transfer_native_format, image_format) ||
                    compute_transfer_vk_formats_bit_compatible(
                        r->format, sampled_components,
                        transfer_alias_storage_format, image_format);
                const bool transfer_validation_enabled =
                    adaptive_storage_result_validation_enabled();
                const bool transfer_native_defined =
                    transfer_native_format != VK_FORMAT_UNDEFINED;
                if (trace)
                    std::fprintf(stderr,
                                 "[compute]   native transfer gate binding=%u dimension=%u "
                                 "hostless=%u format-match=%u validation=%u defined=%u "
                                 "storage-format=%u sampled-format=%u mip-levels=%u\n",
                                 bi.binding, native_transfer_dimension ? 1u : 0u,
                                 transfer_hostless ? 1u : 0u,
                                 transfer_format_match ? 1u : 0u,
                                 transfer_validation_enabled ? 1u : 0u,
                                 transfer_native_defined ? 1u : 0u,
                                 static_cast<unsigned>(transfer_native_format),
                                 static_cast<unsigned>(image_format), bi.mip_levels);
                ComputeTransferBorrowResult transfer_borrow_result =
                    ComputeTransferBorrowResult::NotAttempted;
                if (bi.cache_candidate) {
                    const auto cache_lookup_start = ComputeClock::now();
                    const uint64_t level_zero_offset =
                        (bi.mip_levels > 1u && mip_chain.valid)
                            ? prosper::gpu::mip_chain_prefix_bytes(mip_chain)
                            : 0u;
                    const uint8_t* cache_guest_source = sampled_guest_source - level_zero_offset;
                    bi.cache_key = {
                        cache_span.gpu_addr, reinterpret_cast<uintptr_t>(r->host_data),
                        cache_span.guest_bytes, r->size,
                        r->width, r->height, r->depth,
                        static_cast<uint32_t>(r->format), sampled_components,
                        r->tile_mode, r->img_dim, r->linear_row_pitch_bytes,
                        r->layer_stride_bytes, r->layer_mip_offset_bytes,
                        r->mip_tail_offset, r->mip_tail_bytes,
                        r->mip_tail_x, r->mip_tail_y,
                        static_cast<uint32_t>(image_format), bi.storage, r->in_mip_tail,
                        r->srgb, r->depth_compare, bi.mip_levels,
                        // #657: see the field's comment. A binding that takes a CUBE view must not
                        // be handed a cached image created without CUBE_COMPATIBLE; the flag is
                        // fixed at creation, so that is a fault, not a hit. This is the SAMPLED
                        // key -- the storage key below carries the same term.
                        native_cube_sampled};
                    if (assembled_chain.valid && bi.mip_levels > 1u) {
                        auto key = bi.cache_key;
                        key.assembled = true;
                        const bool filled =
                            std::any_of(images.begin(), images.begin() + i, [&](const auto& prior) {
                                return prior.persistent && prior.has_level_seeds() &&
                                       prior.cache_key == key;
                            });
                        if (ctx.borrow_image_levels(key, filled, *r, mip_chain,
                                                    transfer_format_match ? transfer_native_format
                                                                          : VK_FORMAT_UNDEFINED,
                                                    item.code_addr, bi.layer_seeds)) {
                            bi.cache_key = key;
                            bi.compute_transfer_seed_borrowed = true;
                        }
                    }
                    // An ordinary native typed 2D image or native typed 3D volume is byte- and
                    // format-identical to the sampled upload that follows it. Borrow that retained
                    // result only as a TRANSFER source: the sampled cache remains a separate image so
                    // a read/modify/write dispatch can sample the old image while producing its
                    // replacement at the same guest address. Exact key lookup plus the ordered-submit
                    // journal (or an independently clean write watch) makes an intervening guest write
                    // fail closed to the existing upload path.
                    // A retained storage result owns exactly one mip. The transfer command below
                    // copies/transitions only level zero and bypasses every guest upload; accepting
                    // a declared chain here would leave its other levels uninitialized. Keep the
                    // complete guest-chain upload until a source proves every requested level.
                    if (bi.mip_levels == 1u && native_transfer_dimension && transfer_hostless &&
                        transfer_format_match && transfer_validation_enabled &&
                        transfer_native_defined) {
                        ComputeImageCacheKey storage_key = storage_image_cache_key(
                            *r, static_cast<uint32_t>(sampled_guest_need), transfer_native_format);
                        bool borrowed = ctx.borrow_cached_image_for_compute_transfer(
                            storage_key, *r, bi.compute_transfer_seed, trace,
                            &transfer_borrow_result);
                        // The producer identity is part of the cache key. Retry only GTA V's exact
                        // one-word numeric-view alias after the consumer's own Float32 identity
                        // misses: Uint32/R32_UINT producer -> Float32/R32_SFLOAT consumer. The
                        // retained source and sampled destination remain distinct images, so an
                        // in-place read/modify/write dispatch cannot alias itself.
                        if (!borrowed &&
                            transfer_borrow_result != ComputeTransferBorrowResult::MetadataUnproven &&
                            float32_uint32_transfer_alias &&
                            compute_transfer_vk_formats_bit_compatible(
                                r->format, sampled_components,
                                transfer_alias_storage_format, image_format)) {
                            prosper::gpu::ShaderResource storage_identity = *r;
                            storage_identity.format = DataFormat::Uint32;
                            storage_key = storage_image_cache_key(
                                storage_identity, static_cast<uint32_t>(sampled_guest_need),
                                transfer_alias_storage_format);
                            borrowed = ctx.borrow_cached_image_for_compute_transfer(
                                storage_key, *r, bi.compute_transfer_seed, trace,
                                &transfer_borrow_result);
                            if (borrowed && trace)
                                std::fprintf(stderr,
                                             "[compute]   sampled 2D binding=%u addr=0x%llx "
                                             "matched exact R32_UINT producer alias\n",
                                             bi.binding,
                                             (unsigned long long)r->gpu_addr);
                        }
                        // No kept image is the whole array: each layer may have one of its own.
                        if (!borrowed && several_layers_2d && transfer_format_compatible &&
                            ctx.borrow_image_layers(bi.cache_key, *r, transfer_native_format,
                                                    bi.layer_seeds)) {
                            bi.compute_transfer_seed_borrowed = true;
                            g_compute_storage_transfer_seeds.fetch_add(1,
                                                                       std::memory_order_relaxed);
                        } else if (!borrowed) {
                            if (transfer_borrow_result == ComputeTransferBorrowResult::NoCache) {
                                prosper::frontend::ComputeImageBorrowObservation seen;
                                ctx.scan_image_cache_for_near_miss(storage_key, seen);
                                prosper::frontend::report_image_handoff_near_miss(
                                    storage_key.gpu_addr, storage_key.width, storage_key.height,
                                    seen);
                            }
                            bi.handoff_refusal =
                                prosper::frontend::image_handoff_refusal(transfer_borrow_result);
                        }
                        if (borrowed) {
                            bi.compute_transfer_seed_key = storage_key;
                            bi.compute_transfer_seed_borrowed = true;
                            g_compute_storage_transfer_seeds.fetch_add(
                                1, std::memory_order_relaxed);
                            if (trace)
                                std::fprintf(stderr,
                                             "[compute]   sampled %s binding=%u addr=0x%llx "
                                             "seeded from retained native storage image\n",
                                             dim_3d ? "3D" : "2D", bi.binding,
                                             (unsigned long long)r->gpu_addr);
                        }
                    } else {
                        bi.handoff_refusal = prosper::frontend::image_handoff_refusal(
                            bi.mip_levels, native_transfer_dimension, transfer_format_match);
                    }
                    bi.persistent = ctx.acquire_cached_image(
                        bi.cache_key,
                        bi.compute_transfer_seed_borrowed ? nullptr : cache_guest_source,
                        image_validation_epoch, bi.image, bi.memory, bi.upload_skipped,
                        !bi.compute_transfer_seed_borrowed);
                    if (bi.has_level_seeds())   // the same chain with another sampler
                        bi.upload_skipped =
                            bi.persistent &&
                            std::any_of(images.begin(), images.begin() + i, [&](const auto& prior) {
                                return prior.persistent && prior.image == bi.image &&
                                       prior.has_level_seeds();
                            });
                    if (bi.persistent && bi.upload_skipped)
                        g_sampled_image_upload_skips.fetch_add(1, std::memory_order_relaxed);
                    // `input` was read before the watches were armed.
                    if (several_layers_2d && bi.persistent && !bi.compute_transfer_seed_borrowed &&
                        ((bi.upload_skipped && !ctx.equals_guest_memory(bi.cache_key)) ||
                         bi.input.version))
                        ctx.forget_image_layers(bi.cache_key);
                    // `compressed`/`dcc-safe` are here so this line can answer "did a surface that
                    // only #3149 admits actually reach the cache on this route?".  Without them a
                    // clean cross-title snapshot is equally consistent with the new path never
                    // executing: compressed=1 dcc-safe=0 is exactly the class the old gate rejected.
                    if (trace && bi.persistent)
                        std::fprintf(stderr,
                                     "[compute]   persistent sampled image binding=%u "
                                     "addr=0x%llx guest=%u upload-skipped=%u compressed=%u "
                                     "dcc-safe=%u\n",
                                     bi.binding, (unsigned long long)cache_span.gpu_addr,
                                     cache_span.guest_bytes, bi.upload_skipped ? 1u : 0u,
                                     r->compression_enabled ? 1u : 0u, dcc_cache_safe ? 1u : 0u);
                    if (!bi.persistent && !bi.compute_transfer_seed_borrowed && !bi.input.version &&
                        !prosper::host::pending_gpu_write(
                            reinterpret_cast<uint64_t>(cache_guest_source), cache_span.guest_bytes))
                        bi.cache_source_snapshot.assign(
                            cache_guest_source,
                            cache_guest_source + cache_span.guest_bytes);
                    cache_lookup_ms = std::chrono::duration<double, std::milli>(
                        ComputeClock::now() - cache_lookup_start).count();
                }
                if (!bi.cache_candidate && !bi.layer_seeds.empty())
                    bi.compute_transfer_seed_borrowed =
                        ctx.borrow_image_levels({}, false, *r, mip_chain, VK_FORMAT_UNDEFINED,
                                                item.code_addr, bi.layer_seeds);
                transfer_gate_census.record_sampled_gates(
                    transfer_gate_observation.role, *r, bi.binding,
                    bi.cache_candidate, bi.persistent, ordinary_2d_view,
                    transfer_format_compatible, native_transfer_dimension,
                    transfer_hostless, transfer_format_match,
                    transfer_validation_enabled, transfer_native_defined,
                    transfer_borrow_result, transfer_gate_observation.first_match);
            }

            // Allocate the host-visible staging buffer before conversion and write into its mapping
            // directly. The old path first built a heap upload and then memcpy'd the complete result
            // here -- an extra 132 MiB CPU pass for Astro Bot's 4K RGBA32 storage representation.
            ScopedMappedMemory upload_mapping(ctx);
            const size_t upload_size =
                (bi.imported || bi.depth_bits_source || bi.color_bits_source ||
                 bi.has_renderer_seed() ||
                 (bi.compute_transfer_seed_borrowed && !bi.uploads_seed_levels()))
                    ? size_t{0}
                    : (size_t)sbytes;
            // Writable storage needs an output destination even on a validated input hit.
            // Read-only storage decides after cache lookup, retaining staging only for uploads.
            auto prepare_staging = [&]() {
                const auto staging_start = ComputeClock::now();
                if (!bi.imported && !bi.color_bits_source &&
                    (bi.storage_writeback || bi.depth_bits_source ||
                     (bi.standalone_seed.valid() && bi.packed_r11_storage) ||
                     (!bi.has_renderer_seed() &&
                      (!bi.compute_transfer_seed_borrowed || bi.uploads_seed_levels()) &&
                      !(bi.persistent && bi.upload_skipped)))) {
                    VkBufferCreateInfo sci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                    sci.size = sbytes;
                    sci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
                    if (!vk_ok(vkCreateBuffer(ctx.device, &sci, nullptr, &staging[i]),
                               "image-staging-buffer")) { return false; }
                    VkMemoryRequirements sreq{};
                    vkGetBufferMemoryRequirements(ctx.device, staging[i], &sreq);
                    bi.staging_allocation_bytes = sreq.size;
                    const uint32_t staging_memory_type = ctx.host_memory_type(sreq.memoryTypeBits);
                    staging_memory[i] = ctx.allocate_memory(sreq.size, staging_memory_type, true);
                    if (!vk_handle_ok(staging_memory[i], "image-staging-memory") ||
                        !vk_ok(vkBindBufferMemory(ctx.device, staging[i], staging_memory[i], 0),
                               "image-staging-bind")) {
                        return false;
                    }
                    upload_mapping.memory = staging_memory[i];
                    if (!bi.depth_bits_source && !bi.has_renderer_seed() &&
                        (!bi.compute_transfer_seed_borrowed || bi.uploads_seed_levels()) &&
                        !(bi.persistent && bi.upload_skipped) &&
                        !vk_ok(ctx.map_memory(staging_memory[i], 0, sbytes, &upload_mapping.data),
                               "image-staging-map")) {
                        return false;
                    }
                }
                staging_ms = std::chrono::duration<double, std::milli>(
                    ComputeClock::now() - staging_start).count();
                return true;
            };
            if (!bi.storage && !prepare_staging()) { images_ready = false; break; }
            auto* upload = static_cast<uint8_t*>(upload_mapping.data);
            const auto prepare_upload_start = ComputeClock::now();
            double storage_detile_ms = 0.0;
            double storage_copy_ms = 0.0;
            if (bi.imported) {
                // The renderer's sampled image is the source, so direct imports need no transfer.
                bi.guest_bytes = 0;
            } else if (bi.color_bits_source) {
                // The command buffer copies the exact RGBA8 payload into a UINT image. Avoid
                // both the lazy renderer readback and the CPU per-channel repacking/upload.
                bi.guest_bytes = 0;
            } else if (bi.depth_bits_source) {
                // The command buffer below copies the borrowed D32 depth plane through this
                // binding's device buffer into its owned R32_UINT image. There are deliberately no
                // host upload bytes to prepare: touching sampled_guest_source here would reinstate
                // the stale guest-memory defect this bridge exists to close.
                bi.guest_bytes = 0;
            } else if (bi.storage) {
                if (r->tile_mode && !tile_mode_is_tiled(r->tile_mode)) {
                    skip_image(r, "storage tile mode has no supported address pattern"); break;
                }
                if (r->tile_mode && !dim_3d &&
                    PROSPER_ENV_ON_PER_SUBMIT("PROSPER_DISABLE_COMPUTE_TILED_2D_STORAGE")) {
                    skip_image(r, "tiled 1D/2D storage writeback disabled"); break;
                }
                if (!storage_unpack_supported(r->format) || !storage_pack_supported(r->format)) {
                    skip_image(r, "storage format has no channel pack/unpack yet"); break; }
                const uint32_t cb = data_format_bytes(r->format);
                const uint32_t nc = r->num_components ? r->num_components : 1;
                const uint32_t packed_texel = prosper::gpu::packed_image_texel_bytes(r->format);
                const size_t guest_texel = packed_texel ? packed_texel : (size_t)cb * nc;
                const size_t texels = (size_t)volume_texels;
                const uint64_t linear_guest_bytes = static_cast<uint64_t>(texels) * guest_texel;
                bi.exact_result_bytes = bi.exact_storage_bytes()
                    ? static_cast<VkDeviceSize>(linear_guest_bytes) : sbytes;
                const size_t storage_row_pitch =
                    compute_linear_row_pitch(*r, static_cast<uint32_t>(guest_texel));
                bi.guest_row_pitch = storage_row_pitch;
                size_t guest_bytes =
                    r->tile_mode
                        ? (volume_layout_applies(*r, static_cast<uint32_t>(guest_texel))
                               ? volume_source_bytes(*r, static_cast<uint32_t>(guest_texel))
                               : tiled_surface_bytes(r->width, r->height, r->tile_mode, 0,
                                                     static_cast<uint32_t>(guest_texel)))
                        : (storage_row_pitch ? storage_row_pitch * (r->height - 1u) +
                                                   size_t(r->width) * guest_texel
                                             : static_cast<size_t>(linear_guest_bytes));
                size_t array_slice_bytes = 0;
                if (dim_2d_array && r->depth > 1) {
                    array_slice_bytes = r->in_mip_tail
                        ? r->mip_tail_bytes
                        : (r->tile_mode
                               ? tiled_surface_bytes(r->width, r->height, r->tile_mode, 0,
                                                     static_cast<uint32_t>(guest_texel))
                               : (r->layer_stride_bytes
                                      ? linear_array_surface_bytes(
                                            *r, static_cast<uint32_t>(guest_texel))
                                      : static_cast<size_t>(r->width) * r->height * guest_texel));
                    const size_t layer_stride = r->layer_stride_bytes
                        ? r->layer_stride_bytes : array_slice_bytes;
                    const size_t level_offset = r->in_mip_tail
                        ? 0u : r->layer_mip_offset_bytes;
                    if (!array_slice_bytes || layer_stride > SIZE_MAX / (r->depth - 1u) ||
                        level_offset > SIZE_MAX - layer_stride * (r->depth - 1u) ||
                        array_slice_bytes > SIZE_MAX -
                            (layer_stride * (r->depth - 1u) + level_offset)) {
                        skip_image(r, "storage array backing size overflows"); break;
                    }
                    guest_bytes = layer_stride * (r->depth - 1u) + level_offset + array_slice_bytes;
                }
                if (!linear_guest_bytes || linear_guest_bytes > SIZE_MAX || !guest_bytes ||
                    guest_bytes > UINT32_MAX ||
                    // The T#'s size counts tight rows, so a padded image's span exceeds it by design.
                    (!r->tile_mode && !r->layer_stride_bytes && !storage_row_pitch &&
                     guest_bytes > r->size)) {
                    skip_image(r, "storage backing size is invalid"); break;
                }
                bi.guest_bytes = guest_bytes;
                prosper::frontend::KeptGuestInputs::Bytes kept;
                if (!renderer_owned) kept = kept_inputs.read(*r, guest_bytes);
                const uint8_t* src = kept.data;
                bi.input = kept.result;
                if (prosper::frontend::alias_census_enabled() &&
                    compute_guest_range_is_real({r->gpu_addr, guest_bytes})) {
                    // A renderer-owned input reads no guest seed here. Other storage inputs retain
                    // their guest-read obligation even when the shader is write-only. The
                    // `r->gpu_addr` guard is the same rule the buffer loop applies -- address 0 is
                    // a synthesized null binding, not a guest range.
                    if (src) alias_seeds.push_back({r->gpu_addr, guest_bytes});
                    if (bi.storage_writeback)
                        alias_writes.push_back({r->gpu_addr, guest_bytes});
                }
                // The writeback still writes up to guest_bytes at r->gpu_addr, so a guest-backed
                // target must be a valid mapped range even when the SEED read is skipped (#1122
                // review B2): keep the guard for the writeback target, not the seed source.
                const bool readable =
                    renderer_owned || (r->host_data && r->host_data_size >= guest_bytes) ||
                    guest_mapped_readable(r->gpu_addr, static_cast<uint32_t>(guest_bytes));
                if (!readable) { skip_image(r, "storage backing unreadable"); break; }
                // Native images preserve exact guest texels. A raw-uvec4 result can also preserve
                // inputs for a write-only alias group: packing untouched retained texels reproduces
                // the validated guest bytes. A readable/atomic group must upload canonical values
                // instead because unpack(pack(raw)) need not equal raw. Both paths validate current
                // contents; past shader coverage never authorizes a seed or writeback omission.
                const bool dcc_cache_safe = !r->compression_enabled ||
                    (bi.dcc_metadata && bi.dcc_metadata_bytes &&
                     std::all_of(bi.dcc_metadata, bi.dcc_metadata + bi.dcc_metadata_bytes,
                                 [](uint8_t value) { return value == 0xff; }));
                const ComputeStorageCacheGateInputs storage_cache_gates{
                    renderer_owned,
                    dcc_cache_safe,
                    false,
                    bi.exact_storage_bytes(),
                    bi.storage_write_only,
                    !bi.storage_write_mask && persistent_compute_image_enabled(
                        sbytes, ComputeImageCacheClass::storage),
                };
                // Build the same exact identity used by ordinary admission before choosing either
                // path.  A compressed target may become eligible only after successful writeback;
                // deriving a second, looser key there could replace an unrelated cached image.
                // #657: `native_cube_sampled` is a SAMPLED predicate, so it is constant false on
                // this storage arm and the term is written out deliberately rather than omitted --
                // the key is positional, and a reader comparing the two call sites should see the
                // same argument list. The term does real work only on the sampled key above, where
                // a cached image created without CUBE_COMPATIBLE must MISS rather than be handed
                // to a cube view (the flag is fixed at creation, so that is a fault, not a hit).
                bi.cache_key = storage_image_cache_key(
                    *r, static_cast<uint32_t>(guest_bytes), image_format, 1u,
                    native_cube_sampled);
                bi.cache_candidate =
                    compute_storage_cache_gate_candidate(storage_cache_gates);
                // Renderer ownership still excludes INPUT reuse. Once ordinary writeback has
                // published this private image's exact result, however, it can become a source
                // for the existing validated storage-to-sampled transfer path. The next renderer
                // producer must acquire and seed from its current renderer image again.
                static const bool renderer_seeded_result_cache_enabled =
                    std::getenv("PROSPER_NO_RENDERER_SEEDED_RESULT_CACHE") == nullptr;
                bi.renderer_seeded_result_candidate =
                    bi.storage_writeback && renderer_seeded_result_cache_enabled &&
                    renderer_owned &&
                    (bi.native_float_storage || bi.native_uint_storage || bi.packed_r11_storage) &&
                    storage_cache_gates.persistent_enabled && !bi.storage_write_mask &&
                    bi.alias_of == SIZE_MAX && !r->host_data;
                if (storage_gate_census_enabled()) {
                    // Report periodically as well as at exit: a bounded run ends in SIGTERM, whose
                    // default action skips atexit handlers entirely.
                    static uint64_t evaluations = 0;
                    static const bool once = [] {
                        std::atexit(dump_storage_gate_census); return true; }();
                    (void)once;
                    bool want_dump = false;
                    {
                        std::lock_guard<std::mutex> lk(g_storage_gate_mutex);
                        auto& c = g_storage_gate_rows[std::make_tuple(
                            r->width, r->height, static_cast<uint32_t>(guest_texel))];
                        c[0]++;
                        c[1] += storage_cache_gates.renderer_owned ? 1 : 0;
                        c[2] += storage_cache_gates.dcc_cache_safe ? 1 : 0;
                        c[3] += storage_cache_gates.poison_verify ? 1 : 0;
                        c[4] += storage_cache_gates.exact_storage ? 1 : 0;
                        c[5] += storage_cache_gates.write_only ? 1 : 0;
                        c[6] += storage_cache_gates.persistent_enabled ? 1 : 0;
                        c[7] += bi.cache_candidate ? 1 : 0;
                        want_dump = (++evaluations % 4096 == 0);
                    }
                    if (want_dump) dump_storage_gate_census();
                }
                bi.post_writeback_promotion_candidate = bi.storage_writeback &&
                    compute_storage_post_writeback_promotion_candidate({
                        storage_cache_gates,
                        bi.dcc_metadata && bi.dcc_metadata_bytes,
                        bi.alias_of == SIZE_MAX,
                    });
                if (bi.cache_candidate) {
                    const auto cache_lookup_start = ComputeClock::now();
                    bi.persistent = ctx.acquire_cached_image(
                        bi.cache_key, src ? src : resource_bytes_for(r, guest_bytes),
                        image_validation_epoch, bi.image, bi.memory, bi.upload_skipped,
                        !bi.storage_write_only || !adaptive_storage_result_validation_enabled());
                    // Diagnostic control: force a real current-input upload even when the retained
                    // image is valid. Keep allocation ownership and completed-result tracking.
                    if (ctx.left_images.empty() &&
                        PROSPER_ENV_ON_PER_SUBMIT("PROSPER_NO_SKIP_SEED"))
                        bi.upload_skipped = false;
                    if (bi.persistent && bi.exact_result_bytes <= max_gpu_compare_image_bytes())
                        ctx.cached_image_result_buffer(
                            bi.cache_key, bi.exact_result_bytes, bi.result_baseline);
                    if (trace && bi.persistent)
                        std::fprintf(stderr,
                                     "[compute]   persistent storage image binding=%u "
                                     "addr=0x%llx guest=%zu upload-skipped=%u\n",
                                     bi.binding, (unsigned long long)r->gpu_addr,
                                     guest_bytes, bi.upload_skipped ? 1u : 0u);
                    cache_lookup_ms = std::chrono::duration<double, std::milli>(
                        ComputeClock::now() - cache_lookup_start).count();
                }
                transfer_gate_census.record_storage_cache(
                    transfer_gate_observation.role, *r, bi.binding,
                    storage_cache_gates,
                    bi.cache_candidate, bi.persistent);
                if (!bi.cache_candidate && bi.post_writeback_promotion_candidate) {
                    const auto cache_lookup_start = ComputeClock::now();
                    bi.forced_seed_allocation_reused =
                        ctx.acquire_cached_image_allocation_for_forced_seed(
                            bi.cache_key, bi.image, bi.memory, bi.allocation_bytes);
                    bi.persistent = bi.forced_seed_allocation_reused;
                    if (bi.persistent && bi.exact_result_bytes <= max_gpu_compare_image_bytes())
                        ctx.cached_image_result_buffer(
                            bi.cache_key, bi.exact_result_bytes, bi.result_baseline);
                    if (trace && bi.persistent)
                        std::fprintf(stderr,
                                     "[compute]   reused exact storage allocation with forced "
                                     "seed binding=%u addr=0x%llx guest=%zu\n",
                                     bi.binding, (unsigned long long)r->gpu_addr,
                                     guest_bytes);
                    cache_lookup_ms += std::chrono::duration<double, std::milli>(
                        ComputeClock::now() - cache_lookup_start).count();
                }
                if (!bi.storage_writeback && bi.cache_candidate && !bi.persistent && src &&
                    !bi.input.version &&
                    !prosper::host::pending_gpu_write(reinterpret_cast<uint64_t>(src), guest_bytes))
                    bi.cache_source_snapshot.assign(src, src + guest_bytes);
                if (prosper::frontend::may_be_left(item, bi) && !trace &&
                    !g_image_readback_observer_for_test) {
                    bi.left_to_next = true;   // to everything below, the dispatch only reads it
                    bi.storage_writeback = false;
                }
                if (!prepare_staging()) { images_ready = false; break; }
                upload = static_cast<uint8_t*>(upload_mapping.data);
                const auto clear = prosper::frontend::record_storage_clear(
                    bi, *r,
                    renderer_owned || bi.has_renderer_seed() ||
                        (bi.persistent && bi.upload_skipped));
                if (clear != prosper::frontend::StorageClear::None && live_target_other_extent)
                    prosper::frontend::announce_clear_over_live_target(*r, item.code_addr);
                if (clear != prosper::frontend::StorageClear::Image &&
                    !(bi.persistent && bi.upload_skipped)) {
                    const bool zero_texels = clear == prosper::frontend::StorageClear::Texels;
                    const size_t linear_size = bi.has_renderer_seed()
                                                   ? size_t{0}
                                                   : static_cast<size_t>(linear_guest_bytes);
                    const bool direct_storage_detile_enabled =
                        // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
                        !PROSPER_ENV_ON("PROSPER_NO_DIRECT_STORAGE_DETILE");
                    const bool direct_storage_detile =
                        direct_storage_detile_enabled && upload && !zero_texels &&
                        !renderer_owned && !bi.has_renderer_seed() && bi.exact_storage_bytes() &&
                        !bi.storage_write_mask && r->tile_mode && !r->in_mip_tail && !dim_3d &&
                        !dim_2d_array && r->depth == 1 &&
                        prosper::gpu::detile_writes_whole_destination(
                            r->tile_mode, static_cast<uint32_t>(guest_texel));
                    // Pooled, not freshly allocated: a 4K RGBA16F seed is 63.3 MiB, which is past
                    // glibc's 32 MiB mmap threshold, so a per-dispatch allocation is an mmap, a page
                    // fault per 4 KiB as the detile touches it, and a munmap on the way out. Measured
                    // on this machine at 64 MiB: 14.4 ms fresh-allocate-and-fill against 3.1 ms into a
                    // retained buffer. Stray seeds this every dispatch for the bindings the coverage
                    // proof classified PARTIAL. Same reasoning and the same pool as #3309's texture
                    // materializer; see decode_scratch.hpp for the zero contract.
                    prosper::frontend::ScratchBuffer linear;
                    const bool on_gpu = !gpu_detile_disabled() && !trace && !zero_texels &&
                                        !renderer_owned && !bi.has_renderer_seed() &&
                                        bi.exact_storage_bytes() && !bi.storage_write_mask &&
                                        sampled_layers == (dim_2d_array ? r->depth : 1u) &&
                                        bi.detile_seed.prepare(
                                            ctx,
                                            {.resource = r,
                                             .bytes = src,
                                             .kept = &bi.input,
                                             .guest_bytes = guest_bytes,
                                             .linear_bytes = linear_guest_bytes,
                                             .bytes_per_texel = static_cast<uint32_t>(guest_texel),
                                             .row_pitch = bi.guest_row_pitch,
                                             .array = dim_2d_array && r->depth > 1,
                                             .volume = dim_3d && r->depth > 1,
                                             .discrete = compute_memory_is_discrete()},
                                            staging[i], copy_bytes_parallel);
                    if (linear_size && !renderer_owned && !direct_storage_detile && !on_gpu &&
                        (zero_texels || r->tile_mode || (dim_2d_array && r->depth > 1) ||
                         storage_row_pitch)) {
                        // Two ways the branch chain below can leave part of `linear_size` unwritten,
                        // and both must take the zero because a fresh mapping used to supply it. First,
                        // a 64 KiB detile whose element size the pattern tables do not cover falls back
                        // to a bounded memcpy that can stop short. Second, `linear_size` is
                        // `volume_texels`, which counts SIX slices for a stacked-cube shape while the
                        // only branch that shape reaches fills one.
                        const bool one_branch_fills_the_extent =
                            dim_3d || dim_2d_array || sampled_layers == 1u;
                        linear.reset(linear_size,
                                     zero_texels || !one_branch_fills_the_extent ||
                                         !prosper::gpu::detile_writes_whole_destination(
                                             r->tile_mode, static_cast<uint32_t>(guest_texel)));
                    }
                    // From here on the CPU reads them, unless they come from elsewhere.
                    if (!on_gpu && !zero_texels && !renderer_owned && !bi.has_renderer_seed())
                        bi.await_source();
                    const uint8_t* unpack_source = nullptr;
                    if (bi.has_renderer_seed()) {
                        // The command buffer copies the renderer's exact native image into this target.
                        // Staging remains allocated because the result still has to be read back below.
                    } else if (on_gpu) {
                        if (!dcc_cache_safe)
                            prosper::frontend::announce_unproven_compressed_source(*r,
                                                                                   item.code_addr);
                    } else if (renderer_owned) {
                        unpack_source = live_target.pixels->data();
                        if (trace) {
                            bi.before_hash = fnv1a(unpack_source, linear_size);
                            std::fprintf(stderr,
                                         "[compute]   imported writable renderer RTT binding=%u "
                                         "addr=0x%llx extent=%ux%u format=%s\n",
                                         bi.binding, (unsigned long long)r->gpu_addr, r->width,
                                         r->height,
                                         prosper::frontend::live_target_pixel_format_name(
                                             live_target.format));
                        }
                    } else if (zero_texels) {
                        unpack_source = linear.get();
                    } else if (r->tile_mode && prosper::gpu::volume_layout_applies(
                                                   *r, static_cast<uint32_t>(guest_texel))) {
                        if (trace) bi.before_hash = fnv1a(src, guest_bytes);
                        if (!prosper::gpu::detile_volume_source(
                                linear.get(), src, guest_bytes, *r,
                                static_cast<uint32_t>(guest_texel))) {
                            skip_image(r, "storage volume detile failed");
                            break;
                        }
                        unpack_source = linear.get();
                    } else if (dim_2d_array && r->depth > 1) {
                        if (trace) bi.before_hash = fnv1a(src, guest_bytes);
                        const size_t linear_slice =
                            static_cast<size_t>(r->width) * r->height * guest_texel;
                        const size_t layer_stride =
                            r->layer_stride_bytes ? r->layer_stride_bytes : array_slice_bytes;
                        for (uint32_t layer = 0; layer < r->depth; ++layer) {
                            const uint8_t* layer_base = src + layer_stride * layer;
                            if (!r->tile_mode) {
                                const size_t row_pitch =
                                    r->layer_stride_bytes
                                        ? linear_array_row_pitch(*r,
                                                                 static_cast<uint32_t>(guest_texel))
                                        : static_cast<size_t>(r->width) * guest_texel;
                                for (uint32_t y = 0; y < r->height; ++y)
                                    std::memcpy(linear.get() + linear_slice * layer +
                                                    static_cast<size_t>(y) * r->width * guest_texel,
                                                layer_base + r->layer_mip_offset_bytes +
                                                    y * row_pitch,
                                                static_cast<size_t>(r->width) * guest_texel);
                            } else if (r->in_mip_tail) {
                                detile_surface_level(linear.get() + linear_slice * layer,
                                                     layer_base, r->mip_tail_bytes, r->width,
                                                     r->height, r->tile_mode,
                                                     static_cast<uint32_t>(guest_texel),
                                                     r->mip_tail_x, r->mip_tail_y);
                            } else {
                                detile_surface(linear.get() + linear_slice * layer,
                                               layer_base + r->layer_mip_offset_bytes, r->width,
                                               r->height, r->tile_mode, 0,
                                               static_cast<uint32_t>(guest_texel));
                            }
                        }
                        unpack_source = linear.get();
                    } else if (r->tile_mode && r->in_mip_tail) {
                        if (trace) bi.before_hash = fnv1a(src, guest_bytes);
                        detile_surface_level(linear.get(), src, guest_bytes, r->width, r->height,
                                             r->tile_mode, static_cast<uint32_t>(guest_texel),
                                             r->mip_tail_x, r->mip_tail_y);
                        unpack_source = linear.get();
                    } else if (r->tile_mode) {
                        const prosper::gpu::TileCensusScope tcs("stor-seed");
                        if (trace) bi.before_hash = fnv1a(src, guest_bytes);
                        const auto detile_start =
                            image_timing ? ComputeClock::now() : ComputeClock::time_point{};
                        detile_surface(direct_storage_detile ? upload : linear.get(), src, r->width,
                                       r->height, r->tile_mode, 0,
                                       static_cast<uint32_t>(guest_texel));
                        if (image_timing)
                            storage_detile_ms += std::chrono::duration<double, std::milli>(
                                                     ComputeClock::now() - detile_start)
                                                     .count();
                        unpack_source = direct_storage_detile ? upload : linear.get();
                        bi.direct_storage_detile_used = direct_storage_detile;
                    } else if (storage_row_pitch) {
                        if (trace) bi.before_hash = fnv1a(src, guest_bytes);
                        const size_t row_bytes = static_cast<size_t>(r->width) * guest_texel;
                        copy_linear_rows(linear.get(), row_bytes, src, storage_row_pitch, row_bytes,
                                         r->height);   // gather out of the stated pitch
                        unpack_source = linear.get();
                    } else {
                        if (trace) bi.before_hash = fnv1a(src, guest_bytes);
                        // Linear guest storage is already in the row-major layout consumed by unpack.
                        // Decode it in place instead of copying the complete surface to a temporary first.
                        unpack_source = src;
                    }
                    if (!bi.has_renderer_seed() && !on_gpu) {
                        prosper::frontend::note_storage_load(
                            bi, *r,
                            {.guest_bytes = linear_guest_bytes,
                             .renderer_owned = renderer_owned,
                             .dcc_cache_safe = dcc_cache_safe,
                             .cache_enabled = storage_cache_gates.persistent_enabled});
                        if (!dcc_cache_safe && !zero_texels && !renderer_owned)
                            prosper::frontend::announce_unproven_compressed_source(*r,
                                                                                   item.code_addr);
                        if (bi.storage_write_mask)
                            bi.untouched_seed.assign(unpack_source,
                                                     unpack_source + linear_guest_bytes);
                        if (bi.exact_storage_bytes() && !bi.direct_storage_detile_used) {
                            const auto copy_start =
                                image_timing ? ComputeClock::now() : ComputeClock::time_point{};
                            parallel_compute_texels(
                                texels, static_cast<size_t>(linear_guest_bytes) * 2,
                                [&](size_t begin, size_t end) {
                                    std::memcpy(upload + begin * guest_texel,
                                                unpack_source + begin * guest_texel,
                                                (end - begin) * guest_texel);
                                });
                            if (image_timing)
                                storage_copy_ms += std::chrono::duration<double, std::milli>(
                                                       ComputeClock::now() - copy_start)
                                                       .count();
                        } else if (!bi.exact_storage_bytes())
                            storage_unpack_range(unpack_source, guest_texel, r->format, nc, texels,
                                                 reinterpret_cast<uint32_t*>(upload));
                    }
                    static const bool verify_unpack =
                        // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
                        std::getenv("PROSPER_VERIFY_UNPACK") != nullptr &&
                        !bi.exact_storage_bytes();
                    if (verify_unpack && !bi.has_renderer_seed()) {
                        // Fail-visible A/B: the specialized range unpack must be bit-identical to the
                        // per-texel path it replaces. Reports the whole divergence (count + first texel)
                        // and identifies the binding, and logs the clean case too so a verified run is
                        // self-proving rather than merely silent.
                        uint32_t expect[4];
                        const uint32_t* got = reinterpret_cast<const uint32_t*>(upload);
                        size_t bad = 0, first_bad = 0;
                        for (size_t t = 0; t < texels; ++t) {
                            storage_unpack_texel(unpack_source + t * guest_texel, r->format, nc,
                                                 expect);
                            if (std::memcmp(expect, got + t * 4, sizeof expect) != 0) {
                                if (!bad) first_bad = t;
                                ++bad;
                            }
                        }
                        std::fprintf(stderr,
                                     "[compute] unpack-verify binding=%u addr=0x%llx fmt=%u nc=%u "
                                     "texels=%zu mismatches=%zu%s\n",
                                     bi.binding, (unsigned long long)r->gpu_addr,
                                     (unsigned)r->format, nc, texels, bad, bad ? " MISMATCH" : "");
                        if (bad)
                            std::fprintf(stderr, "[compute]   first mismatching texel=%zu\n",
                                         first_bad);
                    }
                }
            } else {
                const uint32_t bpb = sampled_bpb;
                const uint32_t cb = sampled_cb;
                const uint32_t nc = sampled_nc;
                const bool rgba8 = sampled_rgba8;
                const bool uint8 = sampled_uint8;
                const bool f16 = sampled_f16;
                const bool f32 = sampled_f32;
                const bool r11g11b10 = sampled_r11g11b10;
                const bool unorm2_10_10_10 = sampled_unorm2_10_10_10;
                if (renderer_owned) {
                    const std::vector<uint8_t>& pixels = *live_target.pixels;
                    auto copy_snapshot_exact = [&]() {
                        const VkDeviceSize level_zero_bytes = volume_texels * texel_bytes;
                        if (pixels.size() != level_zero_bytes) return false;
                        std::memcpy(upload, pixels.data(), pixels.size());
                        return true;
                    };
                    // Classify the snapshot's texel layout once. The common conversion branches
                    // read UNORM8x4 or FLOAT16x4, packed R11G11B10 has its own reconstruction, and
                    // exact narrow layouts take only byte-identical paths. Testing the layout instead
                    // of "is it RGBA8, else assume FP16" keeps a future pixel format from silently
                    // reading eight bytes out of a smaller texel.
                    using prosper::frontend::LiveTargetSourceLayout;
                    const LiveTargetSourceLayout source_layout =
                        prosper::frontend::live_target_source_layout(live_target.format);
                    const bool source_unorm8 = source_layout == LiveTargetSourceLayout::Unorm8x4;
                    const bool source_float16 = source_layout == LiveTargetSourceLayout::Float16x4;
                    const bool source_r8 = source_layout == LiveTargetSourceLayout::Unorm8x1;
                    const bool source_rg8 = source_layout == LiveTargetSourceLayout::Unorm8x2;
                    const bool source_integer = source_layout == LiveTargetSourceLayout::Integer;
                    const bool source_f32 = source_layout == LiveTargetSourceLayout::Float32x1;
                    const bool source_f32x4 = source_layout == LiveTargetSourceLayout::Float32x4;
                    const bool source_f32x2 = source_layout == LiveTargetSourceLayout::Float32x2;
                    const bool source_f16x2 = source_layout == LiveTargetSourceLayout::Float16x2;
                    const bool source_f16x1 = source_layout == LiveTargetSourceLayout::Float16x1;
                    // A layout the numeric conversions below cannot read: byte for byte or not.
                    const bool source_exact_only = source_integer || source_f32 || source_f32x4 ||
                                                   source_f32x2 || source_f16x2 || source_f16x1;
                    const bool exact_narrow_layout =
                        (source_r8 && sampled_components == 1 &&
                         (sampled_unorm8_native || sampled_uint8_native)) ||
                        (source_rg8 && sampled_components == 2 &&
                         (sampled_unorm8_native || sampled_uint8_native)) ||
                        ((source_exact_only || sampled_uint2_10_10_10 || sampled_uint10_11_11 ||
                          sampled_unorm5_6_5) &&
                         sampled_rtt_snapshot_byte_compatible(r->format, sampled_components,
                                                              live_target.format));
                    // This is not redundant: the packed-view check above is written as
                    // `format == R11G11B10Float && <incompatible view>`, which for any NEW format
                    // is false and therefore RETAINS ownership. That predicate fails OPEN, so this
                    // guard and the `!bpp` decline above are what actually keep an unclassified
                    // layout out of the two-layout conversions below - where "not UNORM8" means
                    // "read eight bytes per texel" and a four-byte snapshot is read out of bounds.
                    if (!bi.unorm_rtt_value_reuse && !r11g11b10 && !exact_narrow_layout &&
                        !source_unorm8 && !source_float16) {
                        char target[64];
                        std::snprintf(
                            target, sizeof target, " (target held as %s %ux%u)",
                            prosper::frontend::live_target_pixel_format_name(live_target.format),
                            live_target.width, live_target.height);
                        skip_image(r, "renderer-owned RTT layout has no sampled conversion",
                                   target);
                        break;
                    }
                    if (source_integer && !sampled_uint10_11_11) {
                        // The view's texel is the target's, so it reads the guest's own bytes.
                        if (!copy_snapshot_exact()) {
                            skip_image(r, "renderer RTT exact copy byte count mismatch");
                            break;
                        }
                    } else if (sampled_uint10_11_11) {
                        // The byte count was checked against the target's extent above.
                        prosper::frontend::widen_uint10_11_11(
                            pixels.data(), static_cast<size_t>(volume_texels), upload);
                    } else if (bi.unorm_rtt_value_reuse) {
                        if (!copy_snapshot_exact()) {
                            skip_image(r, "renderer RTT direct copy byte count mismatch");
                            break;
                        }
                    } else if (r11g11b10) {
                        if (!pack_live_target_r11g11b10(live_target, upload,
                                                        volume_texels * texel_bytes)) {
                            skip_image(r, "renderer RTT R11G11B10 reconstruction failed");
                            break;
                        }
                        if (trace)
                            std::fprintf(stderr,
                                         "[compute]   reconstructed renderer RTT binding=%u "
                                         "addr=0x%llx extent=%ux%u %s -> R11G11B10\n",
                                         bi.binding, (unsigned long long)r->gpu_addr,
                                         r->width, r->height,
                                         prosper::frontend::live_target_pixel_format_name(
                                             live_target.format));
                    } else if (sampled_float16_native &&
                               ((source_float16 && sampled_components == 4) ||
                                (source_f16x2 && sampled_components == 2) ||
                                (source_f16x1 && sampled_components == 1))) {
                        if (!copy_snapshot_exact()) {
                            skip_image(r, "renderer RTT narrow FP16 byte count mismatch");
                            break;
                        }
                    } else if (sampled_float32_native || sampled_uint16_native ||
                               sampled_uint32_native || sampled_uint2_10_10_10 ||
                               sampled_unorm5_6_5 || source_exact_only) {
                        // A renderer-owned target is authoritative only when its cached texel is
                        // byte-identical to the UINT view.  Sonic aliases an RGBA16F render target
                        // as RGBA16_UINT for a compute resolve: those eight bytes must be
                        // reinterpreted, not numerically converted through float or UNORM.
                        if (!copy_snapshot_exact()) {
                            skip_image(r, "renderer RTT typed copy byte count mismatch");
                            break;
                        }
                    } else if (sampled_uint8_native) {
                        const size_t texels = static_cast<size_t>(volume_texels);
                        // #3407: per-texel and independent -- every write is upload[t*n+c],
                        // disjoint across t -- so this is the same shape as the arm below that
                        // already uses the helper. Leaving it scalar is why a 4K conversion took
                        // 25 ms on one core while 31 others idled. work_bytes is an upper bound
                        // on bytes touched per texel; the helper uses it only to size the pool.
                        parallel_compute_texels(
                            texels, texels * 16u, [&](size_t begin, size_t end) {
                        for (size_t t = begin; t < end; ++t) {
                            for (uint32_t c = 0; c < sampled_components; ++c) {
                                if (source_r8) {
                                    upload[t] = pixels[t];
                                } else if (source_rg8) {
                                    upload[t * sampled_components + c] = pixels[t * 2 + c];
                                } else if (source_unorm8) {
                                    upload[t * sampled_components + c] = pixels[t * 4 + c];
                                } else {
                                    uint16_t half = 0;
                                    std::memcpy(&half, pixels.data() + t * 8 + c * 2, sizeof(half));
                                    float value = half_to_float(half);
                                    if (!std::isfinite(value) || value <= 0.0f) value = 0.0f;
                                    else if (value >= 255.0f) value = 255.0f;
                                    upload[t * sampled_components + c] = static_cast<uint8_t>(
                                        std::lround(value));
                                }
                            }
                        }
                            });
                    } else if (sampled_unorm8_native) {
                        const size_t texels = static_cast<size_t>(volume_texels);
                        // #3407: per-texel and independent -- every write is upload[t*n+c],
                        // disjoint across t -- so this is the same shape as the arm below that
                        // already uses the helper. Leaving it scalar is why a 4K conversion took
                        // 25 ms on one core while 31 others idled. work_bytes is an upper bound
                        // on bytes touched per texel; the helper uses it only to size the pool.
                        parallel_compute_texels(
                            texels, texels * 16u, [&](size_t begin, size_t end) {
                        for (size_t t = begin; t < end; ++t) {
                            for (uint32_t c = 0; c < sampled_components; ++c) {
                                if (source_rg8 || source_r8) {
                                    upload[t * sampled_components + c] =
                                        pixels[t * sampled_components + c];
                                } else if (source_unorm8) {
                                    upload[t * sampled_components + c] = pixels[t * 4 + c];
                                } else {
                                    uint16_t half = 0;
                                    std::memcpy(&half, pixels.data() + t * 8 + c * 2, sizeof(half));
                                    float value = half_to_float(half);
                                    if (!std::isfinite(value) || value <= 0.0f) value = 0.0f;
                                    else if (value >= 1.0f) value = 1.0f;
                                    upload[t * sampled_components + c] =
                                        static_cast<uint8_t>(std::lround(value * 255.0f));
                                }
                            }
                        }
                            });
                    } else if (sampled_unorm16_native) {
                        const size_t texels = static_cast<size_t>(volume_texels);
                        // #3407: per-texel and independent -- every write is upload[t*n+c],
                        // disjoint across t -- so this is the same shape as the arm below that
                        // already uses the helper. Leaving it scalar is why a 4K conversion took
                        // 25 ms on one core while 31 others idled. work_bytes is an upper bound
                        // on bytes touched per texel; the helper uses it only to size the pool.
                        parallel_compute_texels(
                            texels, texels * 16u, [&](size_t begin, size_t end) {
                        for (size_t t = begin; t < end; ++t) {
                            for (uint32_t c = 0; c < sampled_components; ++c) {
                                uint16_t value = 0;
                                if (source_unorm8) {
                                    value = static_cast<uint16_t>(pixels[t * 4 + c]) * 257u;
                                } else {
                                    uint16_t half = 0;
                                    std::memcpy(&half, pixels.data() + t * 8 + c * 2, sizeof(half));
                                    float f = half_to_float(half);
                                    if (!std::isfinite(f) || f <= 0.0f) f = 0.0f;
                                    else if (f >= 1.0f) f = 1.0f;
                                    value = static_cast<uint16_t>(std::lround(f * 65535.0f));
                                }
                                std::memcpy(upload +
                                                (t * sampled_components + c) * sizeof(value),
                                            &value, sizeof(value));
                            }
                        }
                            });
                    } else if (f32) {
                        const size_t texels = static_cast<size_t>(volume_texels);
                        const uint32_t output_components =
                            sampled_float32_native ? sampled_components : 4u;
                        parallel_compute_texels(
                            texels,
                            texels * (output_components * sizeof(float) + 8u),
                            [&](size_t begin, size_t end) {
                                for (size_t t = begin; t < end; ++t) {
                                    for (uint32_t c = 0; c < output_components; ++c) {
                                        float value = 0.0f;
                                        if (source_unorm8) {
                                            value = pixels[t * 4 + c] / 255.0f;
                                        } else {
                                            uint16_t half = 0;
                                            std::memcpy(&half, pixels.data() + t * 8 + c * 2,
                                                        sizeof(half));
                                            value = half_to_float(half);
                                            if (std::isnan(value)) value = 0.0f;
                                        }
                                        std::memcpy(upload +
                                                        (t * output_components + c) * sizeof(float),
                                                    &value, sizeof(value));
                                    }
                                }
                            });
                    } else if (source_unorm8) {
                        if (!copy_snapshot_exact()) {
                            skip_image(r, "renderer RTT RGBA8 copy byte count mismatch");
                            break;
                        }
                    } else {
                        const size_t texels = static_cast<size_t>(volume_texels);
                        // #3407: per-texel and independent -- every write is upload[t*n+c],
                        // disjoint across t -- so this is the same shape as the arm below that
                        // already uses the helper. Leaving it scalar is why a 4K conversion took
                        // 25 ms on one core while 31 others idled. work_bytes is an upper bound
                        // on bytes touched per texel; the helper uses it only to size the pool.
                        parallel_compute_texels(
                            texels, texels * 16u, [&](size_t begin, size_t end) {
                        for (size_t t = begin; t < end; ++t) {
                            for (uint32_t c = 0; c < 4; ++c) {
                                uint16_t half = 0;
                                std::memcpy(&half, pixels.data() + t * 8 + c * 2, sizeof(half));
                                float value = half_to_float(half);
                                if (!std::isfinite(value) || value <= 0.0f) value = 0.0f;
                                else if (value >= 1.0f) value = 1.0f;
                                upload[t * 4 + c] = static_cast<uint8_t>(
                                    std::lround(value * 255.0f));
                            }
                        }
                            });
                    }
                    if (bi.mip_levels > 1u)
                        if (const char* reason = prosper::frontend::fill_chain_levels(
                                *r, mip_chain, bi.mip_staging_offsets, chain_need, upload)) {
                            skip_image(r, reason);
                            break;
                        }
                    if (trace) {
                        const uint64_t snapshot_hash = fnv1a(live_target.pixels->data(),
                                                             live_target.pixels->size());
                        const size_t nonzero_bytes = static_cast<size_t>(std::count_if(
                            live_target.pixels->begin(), live_target.pixels->end(),
                            [](uint8_t value) { return value != 0; }));
                        std::fprintf(stderr,
                                     "[compute]   imported renderer RTT binding=%u addr=0x%llx "
                                     "extent=%ux%u format=%s hash=%016llx nonzero-bytes=%zu\n",
                                     bi.binding, (unsigned long long)r->gpu_addr, r->width, r->height,
                                     prosper::frontend::live_target_pixel_format_name(
                                         live_target.format),
                                     (unsigned long long)snapshot_hash, nonzero_bytes);
                    }
                    bi.guest_bytes = 0;
                } else {
                    const size_t need = sampled_guest_need;
                    const uint8_t* src = sampled_guest_source;
                    // KNOWN GAP, recorded rather than papered over: the DCC fast-clear path is
                    // NOT covered, and it is excluded by accident rather than by argument.
                    // `sampled_guest_source` is assigned only inside `if (!sampled_dcc_fast_clear)`,
                    // so a fast-clear sample never reaches here -- yet it does read guest memory,
                    // through `r->metadata_addr`, and materializes the whole surface from it, while
                    // the writeback writes that same plane. That is a real producer->consumer
                    // channel missing from BOTH sides of the census, so the rate is a lower bound.
                    // Covering it needs the metadata range, not `gpu_addr`, which is a larger
                    // change than this instrument warrants; #3157 carries it.
                    if (prosper::frontend::alias_census_enabled() && src && need) {
                        // A SAMPLED binding reads guest memory and never writes back, so it
                        // contributes a seed range and no write range. Omitting these was the
                        // census's blind spot and it hid the archetypal case: dispatch A writes a
                        // storage image at X, dispatch B *samples* X. The storage-only census
                        // could not see B's read at all, so that pair scored as no alias.
                        alias_seeds.push_back({r->gpu_addr, need});
                    }
                    // Set only by the native straight-copy branch below, which is the only one that
                    // can produce levels 1..N-1. See the detector after the conversion chain.
                    bool mip_chain_levels_written = false;
                    const bool needs_sampled_upload = !bi.upload_skipped &&
                        !bi.compute_transfer_seed_borrowed;
                    if (bi.uploads_seed_levels() && !bi.upload_skipped) {
                        std::vector<bool> wanted(bi.layer_seeds.size());
                        std::transform(bi.layer_seeds.begin(), bi.layer_seeds.end(), wanted.begin(),
                                       [](const auto& seed) { return seed.upload; });
                        if (const char* reason = prosper::frontend::fill_guest_levels(
                                *r, mip_chain, bi.mip_staging_offsets, wanted, upload)) {
                            skip_image(r, reason);
                            break;
                        }
                    }
                    const bool native_texels =
                        rgba8 || uint8 || r11g11b10 || unorm2_10_10_10 || sampled_uint2_10_10_10 ||
                        sampled_unorm5_6_5 || sampled_unorm8_native || sampled_unorm16_native ||
                        sampled_snorm_native || sampled_uint8_native || sampled_uint16_native ||
                        sampled_uint32_native || sampled_float32_native || sampled_float16_native ||
                        sampled_depth;
                    const bool sampled_array = dim_2d_array && sampled_layers > 1;
                    const bool on_gpu =
                        needs_sampled_upload && !sampled_dcc_fast_clear && !bpb && !trace &&
                        native_texels && bi.mip_levels == 1 && !dim_cube_stacked &&
                        !native_cube_sampled && !cube_face_as_2d && !gpu_detile_disabled() &&
                        bi.detile_seed.prepare(
                            ctx,
                            {.resource = r,
                             .bytes = src,
                             .kept = &bi.input,
                             .guest_bytes = need,
                             .linear_bytes = static_cast<uint64_t>(volume_texels) * texel_bytes,
                             .bytes_per_texel = texel_bytes,
                             .row_pitch = bi.guest_row_pitch,
                             .array = sampled_array,
                             .volume = !sampled_array &&
                                       prosper::gpu::volume_layout_applies(*r, texel_bytes),
                             .discrete = compute_memory_is_discrete()},
                            staging[i], copy_bytes_parallel);
                    if (needs_sampled_upload && !sampled_dcc_fast_clear && !on_gpu)
                        prosper::frontend::host_image_census().note(
                            bpb && native_bc_format == VK_FORMAT_UNDEFINED ? "sampled-decode"
                                                                           : "sampled-load",
                            *r, need,
                            bi.persistent        ? bi.handoff_refusal
                            : bi.cache_candidate ? "not-in-cache"
                                                 : "not-cacheable");
                    if (needs_sampled_upload && !on_gpu && !sampled_dcc_fast_clear)
                        bi.await_source();
                    if (on_gpu || (needs_sampled_upload && sampled_dcc_fast_clear)) {
                        // Nothing to upload: the GPU detiles, or records `uniform_clear`.
                    } else if (needs_sampled_upload && bpb) {   // BCn: (block-detile ->) decode
                        const uint32_t bw = (r->width + 3) / 4, bh = (r->height + 3) / 4;
                        const size_t linear_slice = static_cast<size_t>(bw) * bh * bpb;
                        const uint32_t layers = dim_3d ? r->depth : sampled_layers;
                        prosper::frontend::ScratchBuffer linear;
                        const bool layered = layers > 1;
                        const size_t selected_slice = r->in_mip_tail
                            ? r->mip_tail_bytes
                            : (r->tile_mode
                                   ? tiled_elements_bytes(bw, bh, bpb, r->tile_mode)
                                   : linear_slice);
                        const size_t layer_stride = r->layer_stride_bytes
                            ? r->layer_stride_bytes : selected_slice;
                        const size_t level_offset = r->in_mip_tail
                            ? 0u : r->layer_mip_offset_bytes;
                        const bool padded_linear = !r->tile_mode &&
                            (r->layer_stride_bytes || r->linear_row_pitch_bytes);
                        const bool remap = dim_3d || r->tile_mode || padded_linear ||
                                           level_offset ||
                                           (layered && layer_stride != linear_slice);
                        const bool native_blocks = native_bc_format != VK_FORMAT_UNDEFINED;
                        const uint8_t* decode_source = src;
                        uint8_t* linear_blocks = upload;   // native: the blocks are the upload
                        if (remap && !native_blocks) {
                            linear.reset(linear_slice * layers,
                                         !prosper::gpu::detile_writes_whole_destination(
                                             r->tile_mode, bpb));
                            linear_blocks = linear.get();
                            decode_source = linear_blocks;
                        } else if (remap && !prosper::gpu::detile_writes_whole_destination(
                                                r->tile_mode, bpb)) {
                            std::memset(upload, 0, staging_bytes[i]);
                        } else if (!remap && native_blocks) {
                            std::memcpy(upload, src, linear_slice * layers);
                        }
                        if (dim_3d) {
                            if (!prosper::gpu::detile_volume_source(
                                    linear_blocks, src, need, prosper::gpu::blocks_as_texels(*r),
                                    bpb)) {
                                skip_image(r, "block-compressed volume detile failed");
                                break;
                            }
                        } else if (remap) {
                            for (uint32_t layer = 0; layer < layers; ++layer) {
                                const uint8_t* selected = src + layer_stride * layer + level_offset;
                                uint8_t* linear_layer = linear_blocks + linear_slice * layer;
                                if (r->tile_mode && r->in_mip_tail) {
                                    detile_elements_level(
                                        linear_layer, selected, selected_slice,
                                        bw, bh, bpb, r->tile_mode,
                                        r->mip_tail_x, r->mip_tail_y);
                                } else if (r->tile_mode) {
                                    detile_elements(linear_layer, selected, selected_slice,
                                                    bw, bh, bpb, r->tile_mode);
                                } else {
                                    const size_t row_pitch = linear_sampled_row_pitch(bw, bpb);
                                    for (uint32_t y = 0; y < bh; ++y)
                                        std::memcpy(
                                            linear_layer + static_cast<size_t>(y) * bw * bpb,
                                            selected + static_cast<size_t>(y) * row_pitch,
                                            static_cast<size_t>(bw) * bpb);
                                }
                            }
                        }
                        for (uint32_t layer = 0; layer < layers && !native_blocks; ++layer) {
                            if (!bc_decode_surface(
                                    upload + static_cast<size_t>(layer) * r->width * r->height * 4u,
                                    decode_source + linear_slice * layer, linear_slice,
                                    r->width, r->height, r->format)) {
                                skip_image(r, "BC decode unsupported"); break;
                            }
                        }
                        if (images_ready && bi.mip_levels > 1u)
                            if (const char* reason = prosper::frontend::fill_chain_levels(
                                    *r, mip_chain, bi.mip_staging_offsets, chain_need, upload))
                                skip_image(r, reason);
                        if (!images_ready) break;
                    } else if (needs_sampled_upload) {
                        const uint32_t packed_bytes =
                            prosper::gpu::packed_image_texel_bytes(r->format);
                        const uint32_t bpt = packed_bytes ? packed_bytes : cb * nc;
                        const size_t linear_bytes = static_cast<size_t>(volume_texels) * bpt;
                        prosper::frontend::ScratchBuffer linear;
                        const uint8_t* sampled_source = src;
                        // This predicate ALLOCATES the buffer the fill branches below write
                        // into, so it must admit every shape those branches accept. It is written
                        // to mirror the layered branch's own condition term for term: a shape the
                        // branch fills but this does not allocate writes through `linear.get()`
                        // while `linear` was never reset -- a null-pointer write. `native_cube_sampled`
                        // is here because an UNTILED native cube reaches that branch with
                        // `r->tile_mode` false and none of the other terms true (#657).
                        const size_t padded_pitch = bi.guest_row_pitch;
                        const bool remap =
                            r->tile_mode || padded_pitch ||
                            (cube_face_as_2d && r->layer_stride_bytes) ||
                            ((dim_2d_array || dim_cube_stacked || native_cube_sampled) &&
                             sampled_layers > 1);
                        if (remap) {
                            // This one always takes the zero: the branches below fill a
                            // `sampled_layers`-slice prefix, which is not always the whole
                            // `volume_texels` extent, and one of them (cube stacked, untiled) can be
                            // reached without `remap` having selected any fill at all.
                            linear.reset(linear_bytes, /*zero_fill=*/true);
                            sampled_source = linear.get();
                        }
                        if (cube_face_as_2d && r->layer_stride_bytes) {
                            const size_t level_offset = r->in_mip_tail
                                ? 0u : r->layer_mip_offset_bytes;
                            const uint8_t* selected = src + level_offset;
                            const size_t selected_bytes = need - level_offset;
                            if (r->tile_mode && r->in_mip_tail) {
                                detile_surface_level(
                                    linear.get(), selected, selected_bytes,
                                    r->width, r->height, r->tile_mode, bpt,
                                    r->mip_tail_x, r->mip_tail_y);
                            } else if (r->tile_mode) {
                                detile_surface(
                                    linear.get(), selected, r->width, r->height,
                                    r->tile_mode, 0, bpt);
                            } else {
                                const size_t row_pitch = r->linear_row_pitch_bytes
                                    ? linear_array_row_pitch(*r, bpt)
                                    : static_cast<size_t>(r->width) * bpt;
                                for (uint32_t y = 0; y < r->height; ++y)
                                    std::memcpy(
                                        linear.get() + static_cast<size_t>(y) * r->width * bpt,
                                        selected + static_cast<size_t>(y) * row_pitch,
                                        static_cast<size_t>(r->width) * bpt);
                            }
                        } else if (r->tile_mode && prosper::gpu::volume_layout_applies(*r, bpt)) {
                            // A 1^3 tail level too: never the 2D tail detile.
                            if (!prosper::gpu::detile_volume_source(linear.get(), src, need, *r,
                                                                    bpt)) {
                                skip_image(r, "sampled volume detile failed"); break;
                            }
                        } else if ((dim_2d_array || dim_cube_stacked || native_cube_sampled) &&
                                   sampled_layers > 1) {
                            const size_t selected_slice = r->in_mip_tail
                                ? r->mip_tail_bytes
                                : (r->tile_mode
                                       ? tiled_surface_bytes(
                                             r->width, r->height, r->tile_mode, 0, bpt)
                                       : (r->layer_stride_bytes
                                              ? linear_array_surface_bytes(*r, bpt)
                                              : static_cast<size_t>(r->width) * r->height * bpt));
                            const size_t layer_stride = r->layer_stride_bytes
                                ? r->layer_stride_bytes : selected_slice;
                            const size_t linear_slice = static_cast<size_t>(r->width) * r->height * bpt;
                            for (uint32_t layer = 0; layer < sampled_layers; ++layer) {
                                const uint8_t* layer_base = src + layer_stride * layer;
                                if (!r->tile_mode) {
                                    const size_t row_pitch = r->layer_stride_bytes
                                        ? linear_array_row_pitch(*r, bpt)
                                        : static_cast<size_t>(r->width) * bpt;
                                    for (uint32_t y = 0; y < r->height; ++y)
                                        std::memcpy(
                                            linear.get() + linear_slice * layer +
                                                static_cast<size_t>(y) * r->width * bpt,
                                            layer_base + r->layer_mip_offset_bytes + y * row_pitch,
                                            static_cast<size_t>(r->width) * bpt);
                                } else if (r->in_mip_tail) {
                                    detile_surface_level(
                                        linear.get() + linear_slice * layer, layer_base,
                                        r->mip_tail_bytes, r->width, r->height,
                                        r->tile_mode, bpt, r->mip_tail_x, r->mip_tail_y);
                                } else {
                                    detile_surface(
                                        linear.get() + linear_slice * layer,
                                        layer_base + r->layer_mip_offset_bytes,
                                        r->width, r->height, r->tile_mode, 0, bpt);
                                }
                            }
                        } else if (r->tile_mode && r->in_mip_tail) {
                            detile_surface_level(linear.get(), src, need, r->width, r->height,
                                                 r->tile_mode, bpt, r->mip_tail_x,
                                                 r->mip_tail_y);
                        } else if (r->tile_mode) {
                            const prosper::gpu::TileCensusScope tcs("smpl-upl");
                            detile_surface(linear.get(), src, r->width, r->height,
                                           r->tile_mode, 0, bpt);
                        } else if (padded_pitch) {
                            const size_t row_bytes = size_t(r->width) * bpt;
                            copy_linear_rows(linear.get(), row_bytes, src, padded_pitch, row_bytes,
                                             r->height);
                        }
                        const size_t texels = (size_t)volume_texels;
                        if (native_texels) {
                            std::memcpy(upload, sampled_source, linear_bytes);
                            if (bi.mip_levels > 1u) {
                                if (prosper::gpu::mip_chain_plan_is_volume(mip_chain)) {
                                    // Levels 1+ detile through their own tail origins; the
                                    // uploader repeats no conversion here (native path).
                                    mip_chain_levels_written =
                                        prosper::gpu::upload_volume_chain_levels(
                                            mip_chain, src - mip_chain.levels[0].byte_offset,
                                            mip_chain.allocation_bytes, r->tile_mode, bpt,
                                            texel_bytes, false, upload, upload_size,
                                            bi.mip_staging_offsets.data(),
                                            bi.mip_staging_offsets.size());
                                } else {
                                    if (const char* reason = prosper::frontend::fill_chain_levels(
                                            *r, mip_chain, bi.mip_staging_offsets, chain_need,
                                            upload)) {
                                        skip_image(r, reason);
                                        break;
                                    }
                                    mip_chain_levels_written = true;
                                }
                            }
                        } else if (sampled_uint10_11_11) {
                            prosper::frontend::widen_uint10_11_11(sampled_source, texels, upload);
                        } else if (f32) {   // Native float channels + default fill
                            parallel_compute_texels(texels, linear_bytes + texels * 16u,
                                [&](size_t begin, size_t end) {
                                    for (size_t t = begin; t < end; ++t) {
                                        for (uint32_t c = 0; c < 4; ++c) {
                                            float value = c == 3 ? 1.0f : 0.0f;
                                            if (c < nc)
                                                std::memcpy(
                                                    &value,
                                                    sampled_source + (t * nc + c) * sizeof(float),
                                                    sizeof(value));
                                            std::memcpy(
                                                upload + (t * 4 + c) * sizeof(float),
                                                &value, sizeof(value));
                                        }
                                    }
                                });
                        } else if (r->format == DataFormat::Unorm8) {   // sRGB of one or two bytes
                            sampled_unorm8_to_rgba8_range(sampled_source, nc, texels, upload);
                        } else if (r->format == DataFormat::Float16) {
                            sampled_float16_to_unorm8_range(sampled_source, nc, texels, upload);
                        } else {
                            skip_image(r, "no conversion of this sampled format");
                            break;
                        }
                        // Two predicates decide "is this upload a straight per-texel copy": the
                        // whitelist inside `shader_resource_compute_mip_chain_levels`, which chose
                        // the level COUNT, and the branch condition above, which does the copying.
                        // They agree today, and a one-line widening of either would leave levels
                        // 1..N-1 as whatever the staging allocation happened to contain -- copied
                        // into the image and sampled as if it were guest data. So rather than a
                        // third copy of the predicate, this is a detector: the branch that can
                        // write those levels is the only one that sets the flag, and a chain that
                        // reaches here unwritten declines instead of uploading garbage.
                        if (bi.mip_levels > 1u && !mip_chain_levels_written) {
                            skip_image(r,
                                       "declared mip chain levels not written by the sampled "
                                       "conversion that ran (straight-copy predicates disagree)");
                            break;
                        }
                    }
                }
            }

            // Host writes are complete before this allocation is consumed by vkCmdCopyBufferToImage.
            upload_mapping.unmap();
            prepare_upload_ms = std::chrono::duration<double, std::milli>(
                ComputeClock::now() - prepare_upload_start).count();

            // Device-local image.
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            // A byte is byte-identical whether the guest's producer declares UINT storage or its
            // consumer declares normalized/float sampling. The admitted UINT/UNORM and
            // UINT/SFLOAT pairs, plus packed R11's R32_UINT storage carrier, are all same-width
            // Vulkan format-compatible views. Creating only those exact storage allocations
            // mutable lets the graphics backend request the consumer view later; all resource
            // identity and write-authority checks still happen in the cache importer.
            if (bi.storage && bi.native_uint_storage && bi.graphics_sampled_usage &&
                r->format != DataFormat::Uint2_10_10_10)
                ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            if (bi.storage && bi.packed_r11_storage && bi.graphics_sampled_usage)
                ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            // Vulkan permits the flag only on a square 2D image with at least six layers; the
            // stacked-cube lowering (height x6, one layer) is not such a shape and fails
            // VUID-VkImageCreateInfo-flags-08866.
            const bool cube_capable_shape =
                !dim_3d && !dim_cube_stacked && r->width == r->height && bi.array_layers >= 6u;
            // These two conditions MUST agree, and that is the whole point of this block. The view
            // below is chosen on `native_cube_sampled` alone, so a cube-declared binding whose
            // image is not cube-capable would take a VK_IMAGE_VIEW_TYPE_CUBE view over an image
            // created without the flag -- which is exactly VUID-VkImageViewCreateInfo-image-01003,
            // the failure this PR's cache-key work exists to prevent, reintroduced at the other
            // end. A non-square cube T# is the reachable case.
            //
            // It declines rather than silently falling back to a 2D or 2D_ARRAY view: nothing here
            // establishes what a cube-declared sample means over a non-square surface, and a
            // fallback view would answer it by accident. Loud, per the charter's fail-visible rule.
            if (native_cube_sampled && !cube_capable_shape) {
                skip_image(r, "cube-declared sampled binding whose image cannot be "
                              "CUBE_COMPATIBLE (non-square, wrong layer count, or stacked)");
                break;
            }
            if (native_cube_sampled)
                ici.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
            ici.imageType = (dim_1d || query_only_as_1d) ? VK_IMAGE_TYPE_1D : (dim_3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D);
            ici.format = image_format;
            // Both trailing axes are forced for a query-only 1D view. The Vulkan rule, quoted from
            // the validation layer's own text: "If imageType is VK_IMAGE_TYPE_1D, both
            // extent.height and extent.depth must be 1". A 3D guest surface declared 1D by the
            // module would otherwise build an image that violates it.
            //
            // Deliberately no VUID number here: two reviews of this line cited two different ones
            // (00956 / 00957) and neither was checked against the registry, which is not on this
            // machine. The rule text IS verifiable in the layer binary, so that is what is cited.
            ici.extent = {r->width, query_only_as_1d ? 1u : (dim_cube_stacked ? r->height * 6u : r->height),
                          (!query_only_as_1d && dim_3d) ? bi.texel_depth : 1u};
            ici.mipLevels = bi.mip_levels;
            ici.arrayLayers = bi.array_layers;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = (bi.storage ? (VK_IMAGE_USAGE_STORAGE_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                       (bi.graphics_sampled_usage
                                            ? VK_IMAGE_USAGE_SAMPLED_BIT : 0u))
                                    : VK_IMAGE_USAGE_SAMPLED_BIT) |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            // An imported binding already holds the renderer's image; only the view/sampler below
            // are ours to create. `ici` is still filled above so the view matches its format/layers.
            const auto image_allocation_start = ComputeClock::now();
            std::optional<prosper::gpu::SrgbViewsAllowed> srgb_views;
            if (!bi.storage || bi.graphics_sampled_usage) srgb_views.emplace(ici);
            if (!bi.imported && !bi.image) {
                if (!vk_ok(vkCreateImage(ctx.device, &ici, nullptr, &bi.image),
                           "image-create")) { images_ready = false; break; }
                VkMemoryRequirements ireq{};
                vkGetImageMemoryRequirements(ctx.device, bi.image, &ireq);
                bi.allocation_bytes = ireq.size;
                // #3897: device-local first; on VK_ERROR_OUT_OF_DEVICE_MEMORY (after the pool has
                // released its cached allocations) the next type the image allows.
                VkDeviceMemory image_memory = VK_NULL_HANDLE;
                prosper::gpu::allocate_gpu_only(
                    prosper::gpu::GpuOnlyMemoryClass::ComputeImage, ctx.memory,
                    ireq.memoryTypeBits, ireq.size,
                    [&](uint32_t type) {
                        VkResult status = VK_SUCCESS;
                        image_memory = ctx.allocate_memory(ireq.size, type, false, nullptr, &status);
                        return status;
                    },
                    prosper::gpu::force_gpu_only_oom(prosper::gpu::GpuOnlyMemoryClass::ComputeImage));
                bi.memory = image_memory;
                if (!vk_handle_ok(bi.memory, "image-memory") ||
                    !vk_ok(vkBindImageMemory(ctx.device, bi.image, bi.memory, 0), "image-bind")) {
                    images_ready = false; break; }
            }
            image_allocation_ms = std::chrono::duration<double, std::milli>(
                ComputeClock::now() - image_allocation_start).count();
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vci.image = bi.image;
            vci.viewType = (dim_1d || query_only_as_1d)
                               ? VK_IMAGE_VIEW_TYPE_1D
                               : (dim_3d                ? VK_IMAGE_VIEW_TYPE_3D
                                  : native_cube_sampled ? (image_descriptors[i].image_arrayed
                                                               ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY
                                                               : VK_IMAGE_VIEW_TYPE_CUBE)
                                  : dim_2d_array        ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                        : VK_IMAGE_VIEW_TYPE_2D);
            vci.format = ici.format;
            if (!bi.storage && r->srgb) {   // decoded to linear light when it is read
                vci.format = prosper::gpu::sampled_view_format(ici.format, true);
                vci.pNext = &prosper::gpu::kSampledViewUsage;
            }
            if (!bi.storage) {
                // T# DST_SEL routing. #4291: a BGRA-as-RGBA renderer image bound in place needs the
                // selector in the host image's component order, as the graphics sampled path does.
                const bool bgra = bi.imported && bi.imported_component_order_bgra;
                auto sel = [&](uint32_t s) {
                    return prosper::frontend::compute_view_component_swizzle(
                        prosper::frontend::live_target_host_selector(s, bgra));
                };
                vci.components = {sel(r->swizzle[0]), sel(r->swizzle[1]),
                                  sel(r->swizzle[2]), sel(r->swizzle[3])};
            }
            const VkImageAspectFlags image_aspect = (sampled_depth || bi.imported_depth)
                ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
            vci.subresourceRange = {image_aspect, 0, ici.mipLevels, 0, ici.arrayLayers};
            const auto view_start = ComputeClock::now();
            if (!vk_ok(vkCreateImageView(ctx.device, &vci, nullptr, &bi.view),
                       "image-view")) { images_ready = false; break; }
            view_ms = std::chrono::duration<double, std::milli>(
                ComputeClock::now() - view_start).count();
            if (!bi.storage) {
                // Integer sampled formats cannot be linearly filtered in Vulkan. DOLL's UINT8x4
                // volume is consumed by image_load (texel fetch), so the sampler is unused there;
                // nearest also preserves integer semantics if a shader samples such a descriptor.
                const bool sampled_uint_native = sampled_uint8_native || sampled_uint16_native ||
                                                 sampled_uint32_native || sampled_uint2_10_10_10 ||
                                                 sampled_uint10_11_11;
                const VkSamplerCreateInfo smci = prosper::frontend::submit_renderer::guest_sampler(
                    *r, ctx.max_sampler_lod_bias, sampled_uint_native, sampled_depth);
                const auto sampler_start = ComputeClock::now();
                if (!vk_ok(vkCreateSampler(ctx.device, &smci, nullptr, &bi.sampler), "image-sampler")) {
                    images_ready = false; break; }
                sampler_ms = std::chrono::duration<double, std::milli>(
                    ComputeClock::now() - sampler_start).count();
            }
            if (image_timing)
                std::fprintf(
                    stderr,
                    "[compute-image] code=0x%llx hash=0x%016llx "
                    "binding=%u class=%s imported=%u color-bits-copy=%u addr=0x%llx "
                    "persistent=%u allocation-reused=%u upload-skipped=%u direct-detile=%u "
                    "extent=%ux%ux%u guest=%zu staging=%llu format=%u components=%u "
                    "normalized=%u texel=%u sampled-float=%u rgba8-reuse=%u "
                    "writeback=%u access-proof=%u host-staging=%llu "
                    "query_ms=%.3f import_ms=%.3f cache_ms=%.3f "
                    "staging_ms=%.3f prepare_ms=%.3f detile_ms=%.3f copy_ms=%.3f "
                    "allocation_ms=%.3f "
                    "view_ms=%.3f sampler_ms=%.3f ms=%.3f\n",
                    (unsigned long long)item.code_addr, (unsigned long long)timing_program_hash,
                    bi.binding, bi.storage ? "storage" : "sampled", bi.imported ? 1u : 0u,
                    bi.color_bits_source ? 1u : 0u, (unsigned long long)r->gpu_addr,
                    bi.persistent ? 1u : 0u, bi.forced_seed_allocation_reused ? 1u : 0u,
                    bi.upload_skipped ? 1u : 0u, bi.direct_storage_detile_used ? 1u : 0u, r->width,
                    r->height, r->depth, bi.guest_bytes, (unsigned long long)sbytes,
                    static_cast<unsigned>(r->format), r->num_components,
                    image_descriptors[i].normalized_sampling ? 1u : 0u,
                    image_descriptors[i].texel_access ? 1u : 0u,
                    image_descriptors[i].sampled_float ? 1u : 0u,
                    bi.unorm_rtt_value_reuse ? 1u : 0u, bi.storage_writeback ? 1u : 0u,
                    report.storage_image_writes_complete ? 1u : 0u,
                    staging[i] ? (unsigned long long)sbytes : 0ull, query_ms, import_ms,
                    cache_lookup_ms, staging_ms, prepare_upload_ms, storage_detile_ms,
                    storage_copy_ms, image_allocation_ms, view_ms, sampler_ms,
                    std::chrono::duration<double, std::milli>(ComputeClock::now() - image_start)
                        .count());
        }
        if (!images_ready) break;
        if (!prosper::frontend::holds_left_images(ctx.left_images, images)) {
            decline("image-of-previous-dispatch-not-taken");   // the executor has it written first
            break;
        }
        if (image_timing) {
            for (size_t i = 0; i < images.size(); ++i) {
                const auto& image = images[i];
                if (!image.storage || image.alias_of != SIZE_MAX) continue;
                const auto& group = image_alias_plan.groups[image_alias_plan.group_for_image[i]];
                std::fprintf(stderr,
                    "[compute-storage-access] submit=%llu dispatch=%llu order=%llu "
                    "hash=0x%016llx binding=%u aliases=%zu read=%u write=%u atomic=%u "
                    "proof=%u writeback=%u guest=%zu staging=%llu\n",
                    (unsigned long long)item.submit_no, (unsigned long long)item.dispatch_index,
                    (unsigned long long)item.command_order, (unsigned long long)timing_program_hash,
                    image.binding, group.bindings.size() - 1u, group.readable ? 1u : 0u,
                    group.writable ? 1u : 0u, group.atomic ? 1u : 0u,
                    report.storage_image_writes_complete ? 1u : 0u,
                    image.storage_writeback ? 1u : 0u, image.guest_bytes,
                    staging[i] ? (unsigned long long)staging_bytes[i] : 0ull);
            }
        }

        // Guest writeback is ordered: all unique buffers, then each unique image's pixels
        // and DCC reset. Earlier writes veto setup-time equality; later writes veto final
        // authority. The last writer can restore its complete result and retain it normally.
        const auto ranges_conflict = [](uint64_t a, uint64_t an, uint64_t b, uint64_t bn) {
            if (!an || !bn) return false;
            if (!a || !b || an > UINT64_MAX - a || bn > UINT64_MAX - b) return true;
            return a < b + bn && b < a + an;
        };
        for (auto& buffer : buffers) {
            if (!buffer.writable || buffer.alias_of != SIZE_MAX || !buffer.resource) continue;
            const uint64_t guest = buffer.resource->gpu_addr;
            const uint64_t effective = reinterpret_cast<uintptr_t>(
                resource_bytes_for(buffer.resource, buffer.guest_bytes));
            for (const auto& other : buffers) {
                if (&other == &buffer) break;
                if (!other.writable || other.alias_of != SIZE_MAX ||
                    !other.resource) continue;
                const uint64_t other_effective = reinterpret_cast<uintptr_t>(
                    resource_bytes_for(other.resource, other.guest_bytes));
                // An absent architectural address is not an unknown range: private/GDS backing
                // has only its effective host range. That range can still overlap hosted output.
                if ((guest && other.resource->gpu_addr &&
                     ranges_conflict(guest, buffer.guest_bytes, other.resource->gpu_addr, other.guest_bytes)) ||
                    (other.resource->gpu_addr &&
                     ranges_conflict(effective, buffer.guest_bytes, other.resource->gpu_addr, other.guest_bytes)) ||
                    (guest && ranges_conflict(guest, buffer.guest_bytes, other_effective, other.guest_bytes)) ||
                    ranges_conflict(effective, buffer.guest_bytes, other_effective, other.guest_bytes)) {
                    buffer.output_conflict = true;
                    break;
                }
            }
        }
        for (size_t i = 0; i < images.size(); ++i) {
            auto& image = images[i];
            if (image.alias_of != SIZE_MAX || !image.resource) continue;
            const uint64_t guest = image.resource->gpu_addr;
            const uint64_t effective = reinterpret_cast<uintptr_t>(
                resource_bytes_for(image.resource, image.guest_bytes));
            const auto pixel_conflict = [&](uint64_t address, uint64_t bytes) {
                return ranges_conflict(guest, image.guest_bytes, address, bytes) ||
                       ranges_conflict(effective, image.guest_bytes, address, bytes);
            };
            const uint64_t metadata_bytes = image.storage
                ? image.dcc_metadata_bytes : image.sampled_metadata_bytes;
            const uint64_t metadata_effective = reinterpret_cast<uintptr_t>(image.storage
                ? image.dcc_metadata : image.sampled_metadata);
            const auto conflicts = [&](uint64_t address, uint64_t bytes) {
                // Inputs are retained before guest writeback. Pixel notifications invalidate
                // their old snapshots naturally, but pixel-only watches cannot see metadata.
                return (image.storage_writeback && pixel_conflict(address, bytes)) ||
                       ranges_conflict(image.resource->metadata_addr, metadata_bytes, address, bytes) ||
                       ranges_conflict(metadata_effective, metadata_bytes, address, bytes);
            };
            for (size_t j = 0; j < images.size(); ++j) {
                const auto& other = images[j];
                if (!other.storage_writeback || other.alias_of != SIZE_MAX || !other.resource) continue;
                if (j == i) {
                    // A reset overlapping its own pixels changes the completed image's bytes.
                    const bool own_metadata =
                        pixel_conflict(other.resource->metadata_addr, other.dcc_metadata_bytes) ||
                        pixel_conflict(reinterpret_cast<uintptr_t>(other.dcc_metadata),
                                       other.dcc_metadata_bytes);
                    image.final_output_conflict |= own_metadata;
                    image.overlaps_other_output |= own_metadata;
                    continue;
                }
                if (conflicts(other.resource->gpu_addr, other.guest_bytes) ||
                    conflicts(reinterpret_cast<uintptr_t>(resource_bytes_for(
                        other.resource, other.guest_bytes)), other.guest_bytes) ||
                    conflicts(other.resource->metadata_addr, other.dcc_metadata_bytes) ||
                    conflicts(reinterpret_cast<uintptr_t>(other.dcc_metadata), other.dcc_metadata_bytes)) {
                    if (image.storage_writeback && j < i) image.prior_output_conflict = true;
                    else image.final_output_conflict = true;
                    image.overlaps_other_output |=
                        metadata_bytes || other.dcc_metadata_bytes ||
                        !prosper::frontend::separate_tail_levels(*image.resource, *other.resource);
                }
            }
            for (const auto& buffer : buffers) {
                if (!buffer.writable || buffer.alias_of != SIZE_MAX || !buffer.resource) continue;
                if ((buffer.resource->gpu_addr &&
                     conflicts(buffer.resource->gpu_addr, buffer.guest_bytes)) ||
                    conflicts(reinterpret_cast<uintptr_t>(
                                  resource_bytes_for(buffer.resource, buffer.guest_bytes)),
                              buffer.guest_bytes) ||
                    conflicts(reinterpret_cast<uintptr_t>(buffer.dcc.data), buffer.dcc.bytes)) {
                    if (image.storage_writeback) image.prior_output_conflict = true;
                    else image.final_output_conflict = true;
                    image.overlaps_other_output = true;
                }
            }
            if (image.final_output_conflict) {
                // Revoke before recording: unproven completion deliberately skips cleanup.
                // Keep handles and pins. Earlier-only writers use the ordinary pre-submit
                // export revocation and may restore source authority after successful writeback.
                ctx.invalidate_cached_image_source(image.cache_key);
                image.each_borrowed_seed(
                    [&](const auto& key) { ctx.invalidate_cached_image_source(key); });
                image.renderer_seeded_result_candidate = false;
                image.post_writeback_promotion_candidate = false;
            }
            if (image_timing && (image.prior_output_conflict || image.final_output_conflict))
                std::fprintf(stderr,
                    "[compute-output-conflict] submit=%llu dispatch=%llu order=%llu "
                    "binding=%u storage=%u writeback=%u bytes=%zu prior=%u final=%u\n",
                    (unsigned long long)item.submit_no, (unsigned long long)item.dispatch_index,
                    (unsigned long long)item.command_order, image.binding,
                    image.storage ? 1u : 0u, image.storage_writeback ? 1u : 0u, image.guest_bytes,
                    image.prior_output_conflict ? 1u : 0u, image.final_output_conflict ? 1u : 0u);
        }

        // Exact 2D and standard 3D tiling runs after image transfer in this same submission. Keep
        // the original linear result for cache comparison and publication; the
        // tiled result has its own allocation owned through completion.
        static const bool gpu_retile_disabled = std::getenv("PROSPER_NO_GPU_RETILE") != nullptr;
        // Same-binary control for the packed extension; retain the previously shipped
        // mode-24 two-byte multilayer path and all word/volume tiling.
        static const bool packed_extension_disabled =
            std::getenv("PROSPER_NO_GPU_RETILE_PACKED_EXTENSION") != nullptr;
        static const bool direct_retile_enabled = std::getenv("PROSPER_NO_DIRECT_IMAGE_RETILE") == nullptr;
        static const bool fused_retile_enabled = std::getenv("PROSPER_NO_FUSED_RETILE_COMPARE") == nullptr;
        const bool retile_census = gpu_retile_census_enabled();
        // `continue` keeps its meaning; this only names the branch on the way out.
        const auto decline = [&](GpuRetileDecline reason, const prosper::gpu::ShaderResource* r,
                                 uint32_t bpe) {
            if (retile_census) gpu_retile_census().record(item.code_addr, reason, r, bpe);
        };
        if (gpu_retile_disabled && retile_census) {
            for (const BoundImage& bi : images)
                if (bi.storage_writeback) decline(GpuRetileDecline::Disabled, bi.resource, 0);
        }
        if (!gpu_retile_disabled) {
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(ctx.physical, &properties);
            for (size_t i = 0; i < images.size(); ++i) {
                BoundImage& bi = images[i];
                const auto* r = bi.resource;
                if (!trace && prosper::frontend::prepare_tail_store(
                                  ctx, bi, staging[i], staging_bytes[i], properties.limits))
                    continue;
                if (!trace && prosper::frontend::prepare_linear_store(ctx, bi,
                                                                      compute_memory_is_discrete()))
                    continue;
                if (!bi.storage_writeback || bi.alias_of != SIZE_MAX || bi.imported || bi.storage_write_mask ||
                    !bi.exact_storage_bytes() || !r ||
                    r->in_mip_tail ||
                    r->layer_mip_offset_bytes || !staging[i]) {
                    // Only count images that would otherwise have been candidates: an image with no
                    // storage writeback at all never had a CPU tiling pass to avoid, and counting it
                    // would put the census's largest number on the one reason that costs nothing.
                    // Named individually: the first version of this census put all seven behind one
                    // label, which put its largest number on a bucket that cannot be acted on. The
                    // second version still merged `!r` into `no-staging`, which is the same defect one
                    // arm down -- a missing resource and a missing staging buffer are different
                    // subsystems and need different fixes.
                    if (bi.storage_writeback) {
                        decline(bi.alias_of != SIZE_MAX ? GpuRetileDecline::Aliased
                                : bi.imported          ? GpuRetileDecline::Imported
                                : bi.storage_write_mask ? GpuRetileDecline::PartialWrite
                                : !bi.exact_storage_bytes() ? GpuRetileDecline::InexactBytes
                                : !r                   ? GpuRetileDecline::NoResource
                                : (r->in_mip_tail || r->layer_mip_offset_bytes)
                                                       ? GpuRetileDecline::MipTailOrOffset
                                                       : GpuRetileDecline::NoStaging,
                                r, 0);
                    }
                    continue;
                }
                const bool volume = r->img_dim == 2 && r->depth > 1 && bi.texel_depth == r->depth;
                const bool array = r->img_dim == 5 && r->depth > 1 &&
                    bi.array_layers == r->depth && bi.texel_depth == 1;
                if (!array && (bi.array_layers != 1 || (!volume &&
                    (r->depth != 1 || (r->img_dim != 1 && r->img_dim != 5) || bi.texel_depth != 1)))) {
                    decline(GpuRetileDecline::UnsupportedShape, r, 0);
                    continue;
                }
                // A linear image needs no shader, only its own buffer: with one, the result waits
                // for a reader like a tiled one does. A result without 16 whole pages is never deferred.
                // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
                static const bool linear_disabled = PROSPER_ENV_ON("PROSPER_NO_GPU_LINEAR_RESULT");
                const bool linear = !linear_disabled && !r->tile_mode && !array &&
                                    !bi.guest_row_pitch && bi.guest_bytes >= 17 * 4096 &&
                                    bi.guest_bytes == staging_bytes[i];
                // One-layer array descriptors use the same physical 2D tiling,
                // with either an ordinary or a reflected one-layer array view.
                const uint32_t packed_bytes = prosper::gpu::packed_image_texel_bytes(r->format);
                const uint32_t bpe = packed_bytes
                                         ? packed_bytes
                                         : data_format_bytes(r->format) *
                                               (r->num_components ? r->num_components : 1u);
                // Packed byte/halfword words require tight, single-mip ordinary planes.
                // Ambiguous views/strides retain the established CPU layout path.
                const bool packed = !linear && !volume && bpe < 4;
                if (bpe < 4 && packed_extension_disabled &&
                    !(array && bpe == 2 && r->tile_mode == 24)) {
                    decline(GpuRetileDecline::PackedDisabled, r, bpe);
                    continue;
                }
                if ((packed && !gpu_retile_packed_descriptor_supported(*r, bpe, bi.mip_levels))) {
                    decline(GpuRetileDecline::PackedUnsupported, r, bpe);
                    continue;
                }
                const bool layout_ok =
                    linear ? bi.retile_parameters.initialize_linear(bi.guest_bytes)
                           : bi.retile_parameters.initialize_tiled(*r, bpe, array, volume,
                                                                   properties.limits);
                if (!layout_ok ||
                    bi.retile_parameters.tiled_bytes != bi.guest_bytes ||
                    bi.retile_parameters.linear_bytes != staging_bytes[i] ||
                    (array && r->layer_stride_bytes && r->layer_stride_bytes !=
                        bi.retile_parameters.tiled_bytes / r->depth)) {
                    decline(GpuRetileDecline::LayoutMismatch, r, bpe);
                    continue;
                }
                if (!trace && !linear &&
                    prosper::frontend::prepare_tiled_store(
                        ctx, bi, staging[i], compute_memory_is_discrete(), properties.limits))
                    continue;
                // Only typed integer reads prove exact bits here. Keep the linear output for
                // current and future baseline consumers and all existing seed/padding gates.
                const auto image_source = bi.materialized_format == VK_FORMAT_R8G8B8A8_UINT
                    ? RetileImageSource::Rgba8Uint : RetileImageSource::R32Uint;
                bi.direct_retile =
                    direct_retile_enabled && !linear && !packed && !volume && !array && bpe == 4 &&
                    bi.retile_parameters.kind == RetileShaderKind::Words2D &&
                    (bi.native_uint_storage || bi.packed_r11_storage) &&
                    (bi.materialized_format == VK_FORMAT_R32_UINT ||
                     bi.materialized_format == VK_FORMAT_R8G8B8A8_UINT) &&
                    bi.mip_levels == 1 && r->sample_count == 1 && r->declared_mip_levels == 1 &&
                    !r->mip_chain_base_level && !r->mip_chain_max_level &&
                    !r->linear_row_pitch_bytes && !r->mip_tail_bytes && !r->mip_tail_offset;
                bi.image_retile_index = (image_source == RetileImageSource::Rgba8Uint ? 2u : 0u) +
                    (bi.arrayed_2d ? 1u : 0u);
                auto& retile = bi.direct_retile
                                   ? ctx.image_retile_pipelines[bi.image_retile_index]
                                   : ctx.retile_pipelines[size_t(bi.retile_parameters.kind)];
                auto prepare = [&] {
                    // #3425: this creates a compute pipeline INTO the shared VkPipelineCache, which
                    // Vulkan externally synchronizes. Every other creator here already takes this
                    // lock (the packed-RTT conversion above, and the two dispatch pipelines); this
                    // one did not, and the shutdown snapshot is now a real concurrent reader of the
                    // same handle rather than only a destructor that runs when nothing else can.
                    bool retile_ready = linear;
                    if (!linear) {
                        std::lock_guard<std::timed_mutex> cache_lock(ctx.pipeline_cache_mutex);
                        retile_ready = vk_soft_ok(
                            retile.initialize(ctx.device, ctx.pipeline_cache,
                                              bi.retile_parameters.kind,
                                              bi.direct_retile ? image_source : RetileImageSource::LinearBuffer,
                                              bi.arrayed_2d, ctx.physical), "retile-pipeline");
                    }
                    if (!retile_ready) return false;
                    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                    ci.size = bi.retile_parameters.tiled_bytes;
                    ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                    if (!vk_soft_ok(vkCreateBuffer(ctx.device, &ci, nullptr, &bi.retile_buffer),
                                    "retile-buffer")) return false;
                    VkMemoryRequirements requirements{};
                    vkGetBufferMemoryRequirements(ctx.device, bi.retile_buffer, &requirements);
                    VkResult allocation_status = VK_SUCCESS;
                    bi.retile_memory = ctx.allocate_memory(requirements.size,
                        ctx.host_memory_type(requirements.memoryTypeBits), true, &allocation_status);
                    if (!vk_soft_ok(allocation_status, "retile-memory") ||
                        !vk_soft_handle_ok(bi.retile_memory, "retile-memory-handle") ||
                        !vk_soft_ok(vkBindBufferMemory(ctx.device, bi.retile_buffer,
                            bi.retile_memory, 0), "retile-bind")) return false;
                    if (prosper::frontend::compute_device_buffers_enabled())
                        bi.retile_device_linear.prepare(ctx, compute_memory_is_discrete(),
                                                        requirements.memoryTypeBits,
                                                        staging_bytes[i]);
                    if (linear) return true;
                    bi.retile_device_output.prepare(ctx, compute_memory_is_discrete(),
                                                    requirements.memoryTypeBits, ci.size);
                    // Delay only a potential fused binding until the shared comparison flags exist.
                    // This avoids allocating an ordinary retile descriptor pool just to replace it.
                    bi.retile_binding_pending = fused_retile_enabled &&
                        bi.retile_parameters.kind == RetileShaderKind::Words2D &&
                        !bi.prior_output_conflict && bi.cache_candidate && bi.persistent &&
                        bi.upload_skipped && bi.result_baseline &&
                        bi.exact_result_bytes == bi.retile_parameters.linear_bytes &&
                        bi.exact_result_bytes <= max_gpu_compare_image_bytes() &&
                        ctx.result_compare_group_count(bi.exact_result_bytes);
                    if (bi.retile_binding_pending) return true;
                    return vk_soft_ok(retile.bind(bi.retile_linear(staging[i]), bi.retile_output(),
                                                  bi.retile_parameters, bi.retile_pool,
                                                  bi.retile_set,
                                                  bi.direct_retile ? bi.view : VK_NULL_HANDLE),
                                      "retile-descriptors");
                };
                if (!prepare()) {
                    decline(GpuRetileDecline::PrepareFailed, r, bpe);
                    ctx.release_retile_output(bi);
                    bi.direct_retile = false;
                    if (ctx.device_lost) { images_ready = false; break; }
                } else if (!bi.retile_binding_pending) {
                    decline(GpuRetileDecline::Admitted, r, bpe);
                }
            }
        }
        if (!images_ready) break;

        // #1854 shadow census: all bindings are now finalized, including aliases, persistent-cache
        // reuse, and device-local compute-transfer seeds. Observe consumers before the dispatch can
        // execute, but do not change any upload, barrier, wait, readback, or guest writeback. Writable
        // buffers and unselected image outputs are ordered memory effects; selected storage-image
        // results are classified only on the complete success/publish path below.
        if (authority_requested) {
            for (size_t i = 0; i < buffers.size(); ++i) {
                const BoundBuffer& buffer = buffers[i];
                if (!buffer.resource) continue;
                const SpirvDescriptorBinding& descriptor =
                    descriptors[buffer.descriptor_index];
                const ShadowComputeAuthorityRange range =
                    ShadowComputeAuthorityRange::from(
                        buffer.resource->gpu_addr, buffer.guest_bytes);
                if (descriptor.readable)
                    authority_census.observe_compute_access(
                        item, descriptor.binding,
                        ShadowComputeAuthorityConsumerKind::RawBuffer,
                        range, "compute-buffer-input");
                if (buffer.writable)
                    authority_census.observe_compute_access(
                        item, descriptor.binding,
                        ShadowComputeAuthorityConsumerKind::OrderedMemoryEffect,
                        range, "compute-buffer-output");
            }
            for (size_t i = 0; i < images.size(); ++i) {
                const BoundImage& image = images[i];
                if (!image.resource) continue;
                const ShadowComputeAuthorityRange range =
                    ShadowComputeAuthorityRange::from(
                        image.resource->gpu_addr, image.guest_bytes);
                const BoundImage& owner = image.alias_of == SIZE_MAX
                    ? image : images[image.alias_of];
                authority_census.observe_compute_image_access(
                    item, range,
                    {image.binding,
                     owner.binding,
                     image_descriptors[i].readable,
                     image.storage,
                     image.alias_of != SIZE_MAX,
                     image.compute_transfer_seed_borrowed,
                     owner.compute_transfer_seed_borrowed,
                     image.persistent,
                     owner.persistent,
                     image.upload_skipped,
                     owner.upload_skipped,
                     image.image == owner.image,
                     image.view == owner.view});
                if (image.storage_writeback && !authority_observation.selected)
                    authority_census.observe_compute_access(
                        item, image.binding,
                        ShadowComputeAuthorityConsumerKind::OrderedMemoryEffect,
                        range, "compute-image-output-unselected");
            }
        }
        phase_marks.mark_setup();

        // Only a single ordinary full-fill output can finish here: all current guest
        // bytes were validated by the existing acquisition, and its pinned primary is
        // already the requested pattern. No commands have begun or handles been borrowed
        // beyond this dispatch's ordinary cleanup ownership.
        if (cached_fill_enabled && known_fill && buffers.size() == 1 && images.empty() &&
            known_fill->full_direct(buffers[0]) && buffers[0].upload_skipped &&
            ctx.cached_buffer_matches_fill(buffers[0].cache_key, buffers[0].buffer,
                                            known_fill->pattern)) {
            auto& buffer = buffers[0];
            phase_marks.mark_nothing_dispatched();
            const auto writeback_start = ComputeClock::now();
            ComputeBufferCostScope writeback_cost(buffer.timing.enabled, buffer.timing.writeback_ms);
            buffer.timing.writeback = "cached-fill";
            buffer.timing.gpu_compare = "not-recorded";
            {
                ComputeBufferCostScope cost(buffer.timing.enabled, buffer.timing.notify_ms);
                notify_compute_authority_boundary({ComputeAuthorityBoundaryKind::Compute,
                    item.submit_no, item.command_order, buffer.resource->gpu_addr,
                    known_fill->written_bytes, true});
            }
            publish_unchanged_output(ctx, item, known_fill, buffer);
            g_cached_fill_dispatches.fetch_add(1, std::memory_order_relaxed);
            writeback_buffers_ms = std::chrono::duration<double, std::milli>(
                ComputeClock::now() - writeback_start).count();
            phase_marks.mark_writeback();
            ok = true;
            break;
        }

        if (images.empty() && !buffers.empty() && !device_indirect && !report.texture_heap &&
            !trace && prosper::frontend::repeated_dispatches_are_skipped()) {
            repeat.emplace(ctx, item, spirv.id(), buffers);
            if (repeat->repeats()) {
                phase_marks.mark_nothing_dispatched();
                for (auto& buffer : buffers) {
                    if (!buffer.writable || buffer.alias_of != SIZE_MAX) continue;
                    buffer.timing.writeback = "not-run";
                    buffer.timing.gpu_compare = "not-recorded";
                    ctx.result_history.seen(buffer.resource->gpu_addr, buffer.resource->size, true);
                    notify_compute_authority_boundary(
                        {ComputeAuthorityBoundaryKind::Compute, item.submit_no, item.command_order,
                         buffer.resource->gpu_addr, buffer.resource->size, true});
                    publish_unchanged_output(ctx, item, known_fill, buffer);
                }
                phase_marks.mark_writeback();
                ok = true;
                break;
            }
        }

        // Layout: the buffer bindings (filled above) + one entry per image binding (#590).
        for (size_t i = 0; i < images.size(); i++) {
            VkDescriptorSetLayoutBinding b{};
            b.binding = images[i].binding;
            b.descriptorType = images[i].storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                 : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            b.descriptorCount = 1;
            b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            layout_bindings.push_back(b);
        }
        pipeline_key.clear();
        auto append_pipeline_key_u32 = [&](uint32_t value) {
            pipeline_key.append(reinterpret_cast<const char*>(&value), sizeof(value));
        };
        append_pipeline_key_u32(static_cast<uint32_t>(spirv.id()));
        append_pipeline_key_u32(static_cast<uint32_t>(spirv.id() >> 32u));
        append_pipeline_key_u32(static_cast<uint32_t>(item.user_sgprs.size()));
        append_pipeline_key_u32(item.required_subgroup_size);
        append_pipeline_key_u32(static_cast<uint32_t>(layout_bindings.size()));
        for (const auto& binding : layout_bindings) {
            append_pipeline_key_u32(binding.binding);
            append_pipeline_key_u32(static_cast<uint32_t>(binding.descriptorType));
            append_pipeline_key_u32(binding.descriptorCount);
            append_pipeline_key_u32(binding.stageFlags);
        }
        if (const auto found = ctx.pipelines.find(pipeline_key); found != ctx.pipelines.end()) {
            descriptor_layout = found->second.descriptor_layout;
            shader = found->second.shader;
            pipeline_layout = found->second.pipeline_layout;
            pipeline = found->second.pipeline;
            pipeline_cached = true;
        } else {
            VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            dlci.bindingCount = static_cast<uint32_t>(layout_bindings.size());
            dlci.pBindings = layout_bindings.data();
            if (!vk_ok(vkCreateDescriptorSetLayout(ctx.device, &dlci, nullptr, &descriptor_layout),
                       "descriptor-layout")) break;
        }
        uint32_t sampled_count = 0, storage_image_count = 0;
        for (const auto& im : images) (im.storage ? storage_image_count : sampled_count)++;
        VkDescriptorPoolSize pool_sizes[3]; uint32_t pool_size_count = 0;
        if (!buffers.empty())
            pool_sizes[pool_size_count++] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                             buffer_plan.total_descriptor_count};
        if (sampled_count)
            pool_sizes[pool_size_count++] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampled_count};
        if (storage_image_count)
            pool_sizes[pool_size_count++] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, storage_image_count};
        if (VulkanComputeContext::descriptor_pool_reuse_enabled()) {
            descriptor_pool = ctx.prepare_descriptor_pool(
                buffer_plan.total_descriptor_count, sampled_count, storage_image_count);
            descriptor_pool_reused = descriptor_pool != VK_NULL_HANDLE;
            if (!vk_handle_ok(descriptor_pool, "descriptor-pool-reuse")) break;
        } else {
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            dpci.maxSets = 1;
            dpci.poolSizeCount = pool_size_count;
            dpci.pPoolSizes = pool_sizes;
            if (!vk_ok(vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &descriptor_pool),
                       "descriptor-pool")) break;
        }
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = descriptor_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &descriptor_layout;
        if (!vk_ok(vkAllocateDescriptorSets(ctx.device, &dsai, &descriptor_set),
                   "descriptor-set")) break;

        thread_local std::vector<VkDescriptorBufferInfo> buffer_infos;
        thread_local std::vector<VkDescriptorImageInfo> image_infos;
        thread_local std::vector<VkWriteDescriptorSet> writes;
        buffer_infos.resize(buffers.size());
        image_infos.resize(images.size());
        writes.resize(descriptors.size() + images.size());
        if (!plan_device_buffers(ctx, buffers, compute_memory_is_discrete(), device_buffers)) {
            report_compute_decline(item, "no-device-memory");
            break;
        }
        for (size_t i = 0; i < buffers.size(); i++) {
            buffer_infos[i] = {buffers[i].shader_buffer, buffers[i].shader_offset,
                               buffers[i].bytes};
        }
        for (size_t descriptor_index = 0; descriptor_index < descriptors.size();
             ++descriptor_index) {
            const LiveComputeBufferBindingRun& run = buffer_plan.bindings[descriptor_index];
            writes[descriptor_index] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[descriptor_index].dstSet = descriptor_set;
            writes[descriptor_index].dstBinding = descriptors[descriptor_index].binding;
            writes[descriptor_index].descriptorCount = run.descriptor_count;
            writes[descriptor_index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[descriptor_index].pBufferInfo = &buffer_infos[run.first_descriptor];
        }
        for (size_t i = 0; i < images.size(); i++) {
            image_infos[i] = {images[i].sampler, images[i].view,
                              images[i].resource->heap_records
                                  ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                  : VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet& w = writes[descriptors.size() + i];
            w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = descriptor_set;
            w.dstBinding = images[i].binding;
            w.descriptorCount = 1;
            w.descriptorType = images[i].storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                 : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &image_infos[i];
        }
        vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

        if (!pipeline_cached) {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smci.codeSize = spirv.size() * sizeof(uint32_t);
            smci.pCode = spirv.data();
            // PROSPER_DUMP_COMPUTE_SPIRV=<dir>: write each newly compiled compute module's
            // SPIR-V as <dir>/<hash>.spv for offline ISA/occupancy analysis (#2985).
            static const char* const dump_dir = std::getenv("PROSPER_DUMP_COMPUTE_SPIRV");
            if (dump_dir && *dump_dir) {
                const uint64_t dump_hash = gpu_capture_hash(
                    reinterpret_cast<const uint8_t*>(spirv.data()),
                    spirv.size() * sizeof(uint32_t));
                char path[512];
                std::snprintf(path, sizeof path, "%s/%016llx.spv", dump_dir,
                              (unsigned long long)dump_hash);
                FILE* f = fopen(path, "wb");
                // Reported, not silent. Without this an unwritable or nonexistent <dir>, or a
                // path truncated by the snprintf above, produced no files AND no output -- an
                // instrument that says nothing when it fails is indistinguishable from one
                // reporting there was nothing to dump. The override half already reported its
                // failures; this half did not.
                if (!f) {
                    std::fprintf(stderr, "[compute] SPIR-V dump could not write %s\n", path);
                } else {
                    fwrite(spirv.data(), sizeof(uint32_t), spirv.size(), f);
                    fclose(f);
                    std::fprintf(stderr, "[compute] dumped SPIR-V %016llx (%zu words) -> %s\n",
                                 (unsigned long long)dump_hash, spirv.size(), path);
                }
            }
            if (!float_transport_module_supported(spirv.data(), spirv.size(), ctx.float_transport)) {
                std::fprintf(stderr, "[float-transport] compute REFUSED module: executing device "
                                     "lacks enabled explicit-nonfinite32 witness (#4066)\n");
                break;
            }
            const FloatModeAdmittedModule admitted(smci);
            if (!vk_ok(admitted.create("compute", ctx.device, &shader), "shader-module")) break;
            // #3578: the guest compute program's own address is the identity every other diagnostic
            // in this file already prints (`[compute] ... code_addr=`), so a capture and a log now
            // use the same word for the same object. No-op without VK_EXT_debug_utils.
            prosper::gpu::vk_name_objectf(
                ctx.device, VK_OBJECT_TYPE_SHADER_MODULE, (uint64_t)shader,
                "guest cs 0x%llx spv=%016llx", (unsigned long long)item.code_addr,
                (unsigned long long)prosper::gpu::vk_name_spirv_digest(spirv.data(), spirv.size()));
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            std::array<VkDescriptorSetLayout, 4> set_layouts{descriptor_layout};
            if (report.texture_heap)
                set_layouts = prosper::frontend::submit_renderer::heap_pipeline_set_layouts(
                    descriptor_layout);
            plci.setLayoutCount = report.texture_heap ? 4 : 1;
            plci.pSetLayouts = set_layouts.data();
            VkPushConstantRange push_range{};
            if (!item.user_sgprs.empty()) {
                push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                push_range.size = static_cast<uint32_t>(item.user_sgprs.size() * sizeof(uint32_t));
                plci.pushConstantRangeCount = 1;
                plci.pPushConstantRanges = &push_range;
            }
            if (!vk_ok(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &pipeline_layout),
                       "pipeline-layout")) break;
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            const bool low_latency_compile =
                compute_pipeline_is_large(spirv.size()) &&
                PROSPER_ENV_ON_PER_SUBMIT("PROSPER_COMPUTE_FAST_COMPILE_LARGE") &&
                // Retain the old affirmative switch as an override for existing launch recipes.
                !PROSPER_ENV_ON_PER_SUBMIT("PROSPER_COMPUTE_OPTIMIZE_LARGE");
            if (low_latency_compile)
                cpci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
            cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cpci.stage.module = shader;
            cpci.stage.pName = "main";
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required_subgroup{
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
            if (item.required_subgroup_size) {
                required_subgroup.requiredSubgroupSize = item.required_subgroup_size;
                cpci.stage.pNext = &required_subgroup;
                cpci.stage.flags |=
                    VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            }
            cpci.layout = pipeline_layout;
            if (trace)
                std::fprintf(stderr,
                              "[compute]   creating compute pipeline words=%zu descriptors=%zu "
                              "subgroup=%u optimization=%s\n",
                              spirv.size(), descriptors.size(), item.required_subgroup_size,
                              low_latency_compile ? "disabled-for-cold-latency" : "driver-default");
            VkResult pipeline_result = VK_SUCCESS;
            {
                // #3891 shader-compile: every pipeline that is built, retained or not.
                const prosper::diagnostics::perf::CostScope perf_pipeline(
                    prosper::diagnostics::perf::Cost::PipelineCreate);
                const prosper::frontend::SlowPipelineNote slow(item.code_addr, spirv.size());
                std::lock_guard<std::timed_mutex> cache_lock(ctx.pipeline_cache_mutex);
                pipeline_result = vkCreateComputePipelines(
                    ctx.device, ctx.pipeline_cache, 1, &cpci, nullptr, &pipeline);
            }
            if (!vk_ok(pipeline_result, "compute-pipeline")) break;
            if (ctx.pipelines.size() < kMaxCachedComputePipelines) {
                ctx.pipelines.emplace(std::move(pipeline_key),
                                      CachedComputePipeline{descriptor_layout, shader,
                                                            pipeline_layout, pipeline, spirv});
                pipeline_cached = true;
            }
        }
        phase_marks.mark_pipeline();

        // Retained writable buffers and storage images can carry an exact prior-result buffer.
        // Compare the current result against it on the GPU, reducing millions of word equalities to
        // one flag. Exact-width image bytes are canonical; raw-uvec4 image bytes enter this path
        // only for write-only alias groups. The optimization is deliberately limited to
        // whole uvec4s; unaligned byte counts retain the collision-free CPU comparison below.
        std::vector<CompareTarget> compare_targets;
        for (BoundBuffer& buffer : buffers) {
            buffer.timing.gpu_compare = "ineligible";
            if (buffer.alias_of == SIZE_MAX && buffer.writable && !buffer.output_conflict &&
                buffer.persistent && buffer.upload_skipped && buffer.result_baseline &&
                ctx.cached_result_current(buffer.cache_key) &&
                ctx.result_compare_group_count(buffer.resource->size)) {
                buffer.timing.gpu_compare = "eligible";
                compare_targets.push_back({buffer.shader_buffer, buffer.result_baseline,
                                           buffer.resource->size, VK_ACCESS_SHADER_WRITE_BIT,
                                           &buffer, nullptr});
            }
        }
        // An unchanged image saves its writeback, but to know that the CPU waits for the dispatch. Next
        // to the GPU there is no writeback when the result may stay where it is (Ninja Gaiden 4
        // waited 7 ms per frame for such answers).
        // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
        static const bool compare_always = PROSPER_ENV_ON("PROSPER_COMPARE_KEPT_RESULTS");
        if (!compare_always && !compute_memory_is_discrete() && compare_targets.empty() &&
            !device_indirect && !trace && !perf_capture_timing && !device_buffers.has_results() &&
            can_be_chained(ctx, item, *owned))
            for (BoundImage& image : images)
                if (std::exchange(image.result_baseline, VK_NULL_HANDLE))
                    ctx.discard_cached_image_result(image.cache_key);
        for (size_t i = 0; i < images.size(); ++i) {
            BoundImage& image = images[i];
            if (image.storage_writeback && !image.tail_store && !image.prior_output_conflict &&
                image.cache_candidate && image.persistent && image.upload_skipped &&
                image.result_baseline &&
                image.exact_result_bytes <= max_gpu_compare_image_bytes() &&
                ctx.result_compare_group_count(image.exact_result_bytes) && staging[i])
                compare_targets.push_back({image.retile_linear(staging[i]), image.result_baseline,
                                           image.exact_result_bytes,
                                           image.direct_retile ? VK_ACCESS_SHADER_WRITE_BIT
                                                               : VK_ACCESS_TRANSFER_WRITE_BIT,
                                           nullptr, &image});
        }
        bool compare_ready = compare_targets.empty();
        if (!compare_targets.empty() && ctx.prepare_compare_pipeline()) {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.size = compare_targets.size() * ctx.compare_flag_stride();
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            compare_ready = vk_soft_ok(vkCreateBuffer(ctx.device, &bci, nullptr, &compare_flags),
                                       "compare-flags-buffer");
            VkMemoryRequirements requirements{};
            if (compare_ready) {
                vkGetBufferMemoryRequirements(ctx.device, compare_flags, &requirements);
                compare_flags_memory =
                    allocate_compare_memory(ctx, compute_memory_is_discrete(), requirements);
                compare_ready = vk_soft_handle_ok(compare_flags_memory, "compare-flags-memory") &&
                    vk_soft_ok(vkBindBufferMemory(ctx.device, compare_flags,
                                                 compare_flags_memory, 0),
                               "compare-flags-bind");
            }
            if (compare_ready) {
                VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                          static_cast<uint32_t>(compare_targets.size() * 4)};
                VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
                dpci.maxSets = static_cast<uint32_t>(compare_targets.size());
                dpci.poolSizeCount = 1;
                dpci.pPoolSizes = &size;
                compare_descriptor_pool = ctx.prepare_compare_descriptor_pool(
                    static_cast<uint32_t>(compare_targets.size()), size.descriptorCount);
                if (compare_descriptor_pool != VK_NULL_HANDLE) {
                    compare_pool_owned_by_context = true;   // context resets it; do not destroy here
                    compare_ready = true;
                } else {
                    compare_ready = vk_soft_ok(vkCreateDescriptorPool(
                        ctx.device, &dpci, nullptr, &compare_descriptor_pool),
                        "compare-descriptor-pool");
                }
            }
            if (compare_ready) {
                compare_descriptor_sets.resize(compare_targets.size());
                std::vector<VkDescriptorSetLayout> layouts(
                    compare_targets.size(), ctx.compare_descriptor_layout);
                VkDescriptorSetAllocateInfo allocate{
                    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                allocate.descriptorPool = compare_descriptor_pool;
                allocate.descriptorSetCount = static_cast<uint32_t>(layouts.size());
                allocate.pSetLayouts = layouts.data();
                compare_ready = vk_soft_ok(vkAllocateDescriptorSets(
                    ctx.device, &allocate, compare_descriptor_sets.data()),
                    "compare-descriptor-sets");
            }
            if (compare_ready) {
                std::vector<std::array<VkDescriptorBufferInfo, 4>> infos(compare_targets.size());
                std::vector<VkWriteDescriptorSet> writes(compare_targets.size() * 4);
                for (size_t j = 0; j < compare_targets.size(); ++j) {
                    CompareTarget& target = compare_targets[j];
                    infos[j][0] = {target.current, 0, target.bytes};
                    infos[j][1] = {target.baseline, 0, target.bytes};
                    infos[j][2] = {compare_flags, j * ctx.compare_flag_stride(),
                                   sizeof(uint32_t)};
                    const VkBuffer home = target.buffer
                                              ? compared_host_buffer(ctx, *target.buffer,
                                                                     target.bytes, device_buffers)
                                              : VK_NULL_HANDLE;
                    infos[j][3] = {home ? home : target.baseline, 0, target.bytes};
                    for (uint32_t binding = 0; binding < 4; ++binding) {
                        VkWriteDescriptorSet& write = writes[j * 4 + binding];
                        write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                        write.dstSet = compare_descriptor_sets[j];
                        write.dstBinding = binding;
                        write.descriptorCount = 1;
                        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        write.pBufferInfo = &infos[j][binding];
                    }
                    if (target.buffer) {
                        target.buffer->compare_flag_index = j;
                        target.buffer->timing.gpu_compare = "prepared";
                    }
                    if (target.image) target.image->compare_flag_index = j;
                }
                vkUpdateDescriptorSets(
                    ctx.device, static_cast<uint32_t>(writes.size()), writes.data(),
                    0, nullptr);
            }
        }
        if (!compare_ready) {
            for (CompareTarget& target : compare_targets) {
                if (target.buffer) {
                    target.buffer->compare_flag_index = SIZE_MAX;
                    target.buffer->timing.gpu_compare = "setup-failed";
                }
                if (target.image) target.image->compare_flag_index = SIZE_MAX;
            }
            compare_targets.clear();
        }

        for (size_t i = 0; i < images.size(); ++i) {
            auto& bi = images[i];
            if (!bi.retile_binding_pending) continue;
            bi.retile_binding_pending = false;
            auto& fallback = bi.direct_retile
                                 ? ctx.image_retile_pipelines[bi.image_retile_index]
                                 : ctx.retile_pipelines[size_t(bi.retile_parameters.kind)];
            auto& fused = bi.direct_retile ? ctx.compare_image_retile_pipelines[bi.image_retile_index]
                                           : ctx.compare_retile_pipeline;
            bool bound = false;
            if (bi.compare_flag_index != SIZE_MAX) {
                VkResult prepared;
                {
                    std::lock_guard<std::timed_mutex> cache_lock(ctx.pipeline_cache_mutex);
                    prepared = fused.initialize(ctx.device, ctx.pipeline_cache,
                        bi.retile_parameters.kind, fallback.image_source, bi.arrayed_2d, ctx.physical, true);
                }
                if (vk_soft_ok(prepared, "retile-compare-pipeline")) {
                    bound =
                        vk_soft_ok(fused.bind(bi.retile_linear(staging[i]), bi.retile_output(),
                                              bi.retile_parameters, bi.retile_pool, bi.retile_set,
                                              bi.direct_retile ? bi.view : VK_NULL_HANDLE,
                                              bi.result_baseline, compare_flags,
                                              bi.compare_flag_index * ctx.compare_flag_stride()),
                                   "retile-compare-descriptor");
                    if (bound) bi.fused_retile = &fused;
                    else {
                        prosper::gpu::descriptor_pool_cache().release(ctx.device, bi.retile_pool);
                        bi.retile_pool = VK_NULL_HANDLE; bi.retile_set = VK_NULL_HANDLE;
                    }
                }
            }
            if (!bound && !ctx.device_lost)
                bound =
                    vk_soft_ok(fallback.bind(bi.retile_linear(staging[i]), bi.retile_output(),
                                             bi.retile_parameters, bi.retile_pool, bi.retile_set,
                                             bi.direct_retile ? bi.view : VK_NULL_HANDLE),
                               "retile-fallback-descriptor");
            decline(bound ? GpuRetileDecline::Admitted : GpuRetileDecline::PrepareFailed,
                    bi.resource, 4u << bi.retile_parameters.words[2]);
            if (!bound) {
                // Descriptor failure restores image transfer plus CPU tiling. The comparator is
                // already bound to the row-major buffer, so that one stays, but its last writer is
                // now TRANSFER.
                const auto linear = std::exchange(bi.retile_device_linear, {});
                ctx.release_retile_output(bi);
                bi.retile_device_linear = linear;
                bi.direct_retile = false;
                for (auto& target : compare_targets)
                    if (target.image == &bi) target.current_src_access = VK_ACCESS_TRANSFER_WRITE_BIT;
            }
            if (ctx.device_lost) break;
        }
        if (ctx.device_lost) break;

        // Source selection is finished. A destination lease may name an image with invalid old
        // pixels, so acquire it only now and never let it satisfy an earlier sampled/seed read.
        static const bool destination_mirror_disabled =
            std::getenv("PROSPER_NO_COMPUTE_RTT_DEST_MIRROR") != nullptr ||
            std::getenv("PROSPER_NO_STANDALONE_RTT_SEED") != nullptr;
        static const bool destination_creation_enabled =
            [] {
                const char* control = std::getenv("PROSPER_NO_COMPUTE_RTT_DEST_CREATE");
                return !control || std::strcmp(control, "0") == 0;
            }();
        static const bool read_alias_mirror_disabled =
            std::getenv("PROSPER_NO_COMPUTE_RTT_READ_ALIAS") != nullptr;
        static const bool folded_read_alias_mirror_disabled =
            std::getenv("PROSPER_NO_FOLDED_COMPUTE_RTT_READ_ALIAS") != nullptr;
        static const std::vector<uint64_t> destination_trace_targets = [] {
            std::vector<uint64_t> addresses;
            const char* spec = std::getenv("PROSPER_COMPUTE_DEST_TRACE_ADDR");
            if (spec && *spec && !prosper::gpu::parse_hex_watch_list(spec, addresses)) {
                std::fprintf(stderr, "[compute-dest-target] malformed address selector\n");
                addresses.clear();
            }
            return addresses;
        }();
        // #3929: a one-layer 2D_ARRAY T# (img_dim 5, depth 1) is the same single subresource as a
        // plain 2D surface: identical tiling, staging bytes and transfer extent (see
        // shader_resource_uses_native_2d_storage_image). The CPU snapshot publication below already
        // publishes it as an ordinary 2D renderer target; the device mirror must accept the same
        // shape or every such result is re-read to the CPU instead. Sonic Frontiers' two 4K RGBA8
        // post-process outputs are this shape: 63 MiB of CPU snapshots per flip without it.
        // `PROSPER_NO_COMPUTE_RTT_ONE_LAYER_ARRAY_DEST=1` restores the 2D-only shape rule.
        static const bool one_layer_array_destination_disabled =
            std::getenv("PROSPER_NO_COMPUTE_RTT_ONE_LAYER_ARRAY_DEST") != nullptr;
        using ExactResultDecline = prosper::diagnostics::perf::ExactResultDecline;
        const auto exact_full_result = [&](size_t i) {
            return prosper::frontend::exact_full_result(images[i], staging[i] != VK_NULL_HANDLE,
                                                        !one_layer_array_destination_disabled);
        };
        if (!destination_mirror_disabled) for (size_t i = 0; i < images.size(); ++i) {
            BoundImage& bi = images[i];
            const ShaderResource* r = bi.resource;
            const bool trace_destination = r &&
                std::find(destination_trace_targets.begin(), destination_trace_targets.end(),
                          r->gpu_addr) != destination_trace_targets.end();
            // Shape declines are counted here; the post-shape ones below count their own reason,
            // and a result that reaches the borrow counts Accepted there.
            const bool basic_candidate = prosper::frontend::exact_full_result_or_note(
                bi, staging[i] != VK_NULL_HANDLE, !one_layer_array_destination_disabled);
            if (trace_destination)
                std::fprintf(stderr,
                    "[compute-dest-target] code=0x%llx submit=%llu dispatch=%llu binding=%u "
                    "addr=0x%llx basic=%u storage-writeback=%u host=%u alias=%u "
                    "exact=%u mask=%u prior-conflict=%u final-conflict=%u "
                    "format=%u comps=%u native-float=%u packed-r11=%u staging=%zu "
                    "to-imported=%u dim=%u depth=%u layers=%u texel-depth=%u mips=%u "
                    "samples=%u mip-tail=%u mip-base=%u layer-mip-off=%llu pitch=%llu "
                    "layer-stride=%llu staged=%u\n",
                    (unsigned long long)item.code_addr,
                    (unsigned long long)item.submit_no,
                    (unsigned long long)item.dispatch_index, bi.binding,
                    (unsigned long long)r->gpu_addr, basic_candidate ? 1u : 0u,
                    bi.storage_writeback ? 1u : 0u, r->host_data ? 1u : 0u,
                    bi.alias_of == SIZE_MAX ? 0u : 1u,
                    bi.exact_storage_bytes() ? 1u : 0u,
                    bi.storage_write_mask ? 1u : 0u,
                    bi.prior_output_conflict ? 1u : 0u,
                    bi.final_output_conflict ? 1u : 0u,
                    static_cast<unsigned>(r->format), r->num_components,
                    bi.native_float_storage ? 1u : 0u,
                    bi.packed_r11_storage ? 1u : 0u, staging_bytes[i],
                    bi.mirror_result_to_imported ? 1u : 0u, r->img_dim, r->depth,
                    bi.array_layers, bi.texel_depth, bi.mip_levels, r->sample_count,
                    r->in_mip_tail ? 1u : 0u, r->mip_chain_base_level,
                    (unsigned long long)r->layer_mip_offset_bytes,
                    (unsigned long long)r->linear_row_pitch_bytes,
                    (unsigned long long)r->layer_stride_bytes, staging[i] ? 1u : 0u);
            if (image_timing && perf_capture_timing && r && bi.storage_writeback)
                std::fprintf(stderr,
                    "[compute-rtt-destination-check] code=0x%llx binding=%u "
                    "basic=%u exact=%u mask=%u prior-conflict=%u final-conflict=%u "
                    "seed=%u pitch=%llu layer-stride=%llu\n",
                    (unsigned long long)item.code_addr, bi.binding, basic_candidate ? 1u : 0u,
                    bi.exact_storage_bytes() ? 1u : 0u, bi.storage_write_mask ? 1u : 0u,
                    bi.prior_output_conflict ? 1u : 0u,
                    bi.final_output_conflict ? 1u : 0u,
                    bi.standalone_seed.valid() ? 1u : 0u,
                    (unsigned long long)r->linear_row_pitch_bytes,
                    (unsigned long long)r->layer_stride_bytes);
            if (!basic_candidate) continue;
            const auto decline = [](ExactResultDecline why) {
                prosper::diagnostics::perf::note_exact_result(why);
            };
            LiveTargetPixelFormat format{};
            bool mapped = false;
            const VkFormat storage_format =
                native_storage_vk_format(r->format, r->num_components ? r->num_components : 1u);
            if (!prosper::frontend::renderer_result_format(bi, *r, storage_format, format,
                                                           mapped)) {
                decline(mapped ? ExactResultDecline::FormatNotNative
                               : ExactResultDecline::FormatUnmapped);
                continue;
            }
            if (format == LiveTargetPixelFormat::Rgba16Float &&
                rgba16_compute_rtt_mirror_disabled) {
                decline(ExactResultDecline::FormatNotNative);
                continue;
            }
            const size_t texel_bytes = live_target_pixel_format_bytes(format);
            const uint64_t texels = static_cast<uint64_t>(r->width) * r->height;
            if (!texel_bytes || texels > SIZE_MAX / texel_bytes ||
                static_cast<size_t>(texels * texel_bytes) != staging_bytes[i]) {
                decline(ExactResultDecline::StagingSizeMismatch);
                continue;
            }
            decline(ExactResultDecline::Accepted);
            RttDestinationCensus& mirror_census = rtt_destination_census();
            const uint64_t candidates = mirror_census.candidates.add();
            if (perf_capture_timing && candidates % 16 == 0) {
                const auto totals = mirror_census.snapshot();
                std::fprintf(stderr,
                    "[compute-rtt-destination-census] candidates=%llu borrowed=%llu "
                    "recorded=%llu published=%llu failed=%llu r11-source-seed=%llu "
                    "rgba16-source-seed=%llu bgra-source-seed=%llu\n",
                    (unsigned long long)candidates,
                    (unsigned long long)totals.borrowed,
                    (unsigned long long)totals.recorded,
                    (unsigned long long)totals.published,
                    (unsigned long long)totals.failed,
                    (unsigned long long)totals.r11_source_seed_recorded,
                    (unsigned long long)totals.rgba16_source_seed_recorded,
                    (unsigned long long)totals.bgra_source_seed_recorded);
            }
            const prosper::gpu::LiveTargetImageDestinationRequest request{
                r->width, r->height, format, destination_creation_enabled,
                static_cast<void*>(ctx.device)};
            prosper::gpu::LiveTargetImageImport destination;
            if (!borrow_live_render_target_image_destination(r->gpu_addr, request, destination)) {
                if (trace_destination)
                    std::fprintf(stderr, "[compute-dest-target] binding=%u decline=%s\n",
                                 bi.binding,
                                 prosper::gpu::live_target_import_refusal_name(
                                     destination.refusal));
                // The census's `failed` counter never saw these: the old `continue` left before
                // anything was recorded, so 8,268 of 11,621 candidates on one title vanished
                // between "candidate" and "borrowed" with no reason and no count.
                destination_refusal_census().note(
                    prosper::gpu::live_target_import_refusal_name(destination.refusal),
                    static_cast<uint64_t>(staging_bytes[i]));
                // ...and per alarm window, so rtt-destination-refused names the regime live
                // rather than only in the exit line above (#3891).
                static_assert(static_cast<size_t>(prosper::gpu::LiveTargetImageImport::Refusal::Count) <=
                                  prosper::diagnostics::perf::kRttDestinationRefusalSlots,
                              "every destination refusal needs its own perf ledger slot");
                // color-target-count-ceiling matches this reason BY NAME in the window sample.
                static_assert(std::string_view(prosper::gpu::live_target_import_refusal_name(
                                  prosper::gpu::LiveTargetImageImport::Refusal::
                                      DestinationCreationRefused)) ==
                                  prosper::diagnostics::perf::kDestinationCreationRefused,
                              "the ceiling rule's refusal name must match the recorder's");
                prosper::diagnostics::perf::note_rtt_destination_refusal(
                    static_cast<size_t>(destination.refusal),
                    prosper::gpu::live_target_import_refusal_name(destination.refusal),
                    static_cast<uint64_t>(staging_bytes[i]));
                continue;
            }
            const VkFormat expected = live_target_pixel_format_vk(format);
            // One dispatch may first seed its private writable image from the current renderer
            // target, then copy its completed result back into that SAME target. Keep two leases:
            // the source pin protects old pixels until the seed copy, and the destination pin
            // protects the allocation until guest writeback and final publication complete.
            // Only the exact image that seeded this one is admitted here. Read-only
            // sampled imports, including duplicate descriptors folded onto an earlier sampled
            // import, can share the destination when they name this same allocation. Their
            // reads end with the dispatch before the result copy below; each import owns a pin.
            const bool own_seed_destination =
                bi.standalone_seed.valid() && bi.standalone_seed.image == destination.image &&
                bi.standalone_seed.device == destination.device &&
                bi.standalone_seed.width == destination.width &&
                bi.standalone_seed.height == destination.height &&
                bi.standalone_seed.format == destination.format &&
                bi.standalone_seed.native_format == destination.native_format &&
                bi.standalone_seed.layout == destination.layout;
            bool collides_with_source = false;
            size_t colliding_index = SIZE_MAX;
            bool shares_read_only_import = false;
            for (size_t other_index = 0; other_index < images.size(); ++other_index) {
                const BoundImage& other = images[other_index];
                if (other.imported && other.image == static_cast<VkImage>(destination.image)) {
                    const bool folded_read_only_import = other.alias_of == SIZE_MAX ||
                        (other.alias_of < images.size() &&
                         images[other.alias_of].imported &&
                         !images[other.alias_of].storage &&
                         images[other.alias_of].image == other.image);
                    const bool ordered_read_alias = !read_alias_mirror_disabled &&
                        own_seed_destination &&
                        !destination.fresh_uninitialized && other_index != i &&
                        folded_read_only_import &&
                        (!folded_read_alias_mirror_disabled || other.alias_of == SIZE_MAX) &&
                        !other.storage && !other.imported_depth &&
                        other.imported_addr == r->gpu_addr &&
                        other.imported_width == destination.width &&
                        other.imported_height == destination.height &&
                        other.imported_pixel_format == destination.format &&
                        other.imported_saved_layout == destination.layout;
                    if (ordered_read_alias) {
                        shares_read_only_import = true;
                        continue;
                    }
                }
                if ((other.imported && other.image == static_cast<VkImage>(destination.image)) ||
                    (other.standalone_seed.valid() &&
                     other.standalone_seed.image == destination.image &&
                     !(other_index == i && own_seed_destination)) ||
                    (other.mirror_destination.valid() &&
                     other.mirror_destination.image == destination.image)) {
                    collides_with_source = true;
                    colliding_index = other_index;
                    break;
                }
            }
            if (trace_destination)
                std::fprintf(stderr,
                    "[compute-dest-target] binding=%u borrowed=1 own-seed=%u collision=%u "
                    "other-binding=%u other-imported=%u other-seed=%u\n",
                    bi.binding, own_seed_destination ? 1u : 0u,
                    collides_with_source ? 1u : 0u,
                    colliding_index == SIZE_MAX ? UINT32_MAX : images[colliding_index].binding,
                    colliding_index != SIZE_MAX && images[colliding_index].imported ? 1u : 0u,
                    colliding_index != SIZE_MAX &&
                        images[colliding_index].standalone_seed.valid() ? 1u : 0u);
            if (image_timing && perf_capture_timing)
                std::fprintf(stderr,
                    "[compute-rtt-destination-check] code=0x%llx binding=%u "
                    "borrowed=1 own-seed=%u collision=%u layout-match=%u\n",
                    (unsigned long long)item.code_addr, bi.binding,
                    own_seed_destination ? 1u : 0u, collides_with_source ? 1u : 0u,
                    bi.standalone_seed.valid() &&
                        bi.standalone_seed.layout == destination.layout ? 1u : 0u);
            if (collides_with_source || destination.device != static_cast<void*>(ctx.device) ||
                destination.kind != prosper::gpu::LiveTargetImageImport::Kind::Color ||
                destination.width != r->width || destination.height != r->height ||
                destination.format != format || destination.native_format != expected ||
                !destination.transfer_dst || destination.layout == VK_IMAGE_LAYOUT_UNDEFINED ||
                destination.layout == VK_IMAGE_LAYOUT_PREINITIALIZED) {
                release_live_render_target_image(r->gpu_addr);
                continue;
            }
            bi.mirror_destination = destination;
            bi.mirror_destination_shared_import = shares_read_only_import;
            mirror_census.borrowed.add();
        }

        // #3915: a complete result for a registered VideoOut buffer also goes to a GPU-present
        // mirror, so its flip can be presented without reading the buffer back out of guest memory.
        // Inert unless prosper-app's GPU present is active.
        if (prosper::gpu::gpu_present_active() && prosper::frontend::compute_scanout_enabled() &&
            std::any_of(images.begin(), images.end(),
                        [](const BoundImage& image) { return image.storage_writeback; })) {
            // One registry snapshot per dispatch (each accessor takes the VideoOut mutex).
            uint64_t vo_bases[16];
            size_t vo_count = 0;
            const int registered_count = prosper_vo_buffer_count();
            for (int vo = 0; vo < registered_count && vo_count < 16; ++vo)
                if (const uint64_t base = prosper_vo_buffer_addr(vo)) vo_bases[vo_count++] = base;
            prosper::frontend::compute_scanout_retain_registered(vo_bases, vo_count);
            for (size_t i = 0; i < images.size(); ++i) {
                BoundImage& bi = images[i];
                const ShaderResource* r = bi.resource;
                if (!r || !r->gpu_addr || !bi.storage_writeback || bi.imported) continue;
                if (std::find(vo_bases, vo_bases + vo_count, r->gpu_addr) == vo_bases + vo_count)
                    continue;
                prosper::frontend::ComputeScanoutCandidate candidate;
                candidate.gpu_present_active = true;
                candidate.registered_scanout = true;
                candidate.exact_full_result = exact_full_result(i);
                candidate.width = r->width;
                candidate.height = r->height;
                candidate.linear_bytes = staging_bytes[i];
                candidate.shared_device = prosper::frontend::compute_scanout_device_shared(ctx.device);
                const auto eligibility = prosper::frontend::compute_scanout_eligible(candidate);
                if (eligibility != prosper::frontend::ComputeScanoutEligibility::Eligible) {
                    // A dispatch replacing a display buffer's bytes that cannot carry a mirror still
                    // retires any older one (its guest writeback would also dirty the watch).
                    prosper::frontend::compute_scanout_begin(VK_NULL_HANDLE, r->gpu_addr, 0, 0);
                    static std::atomic<uint64_t> declines[8]{};
                    const size_t slot = static_cast<size_t>(eligibility) & 7u;
                    if (prosper::diag_should_print(declines[slot].fetch_add(1) + 1))
                        std::fprintf(stderr,
                            "[compute-scanout] no GPU-present mirror for display buffer 0x%llx: %s "
                            "(program 0x%llx binding=%u %ux%u linear=%zu)\n",
                            (unsigned long long)r->gpu_addr,
                            prosper::frontend::compute_scanout_eligibility_name(eligibility),
                            (unsigned long long)item.code_addr, bi.binding, r->width, r->height,
                            (size_t)staging_bytes[i]);
                    continue;
                }
                bi.scanout_mirror = prosper::frontend::compute_scanout_begin(
                    ctx.device, r->gpu_addr, r->width, r->height);
            }
        }

        if (!ctx.prepare_dispatch_commands()) {
            if (trace) std::fprintf(stderr, "[compute]   Vulkan failure stage=command-reuse\n");
            break;
        }
        // Additional F8-only pairs retain the existing command order. These are children of
        // storage-copy, not additional device time. BOTTOM_OF_PIPE gives completion-point
        // intervals, not isolated execution costs: overlap and dependencies can affect attribution.
        // Never request results for unwritten queries.
        const bool perf_gpu_timing = perf_capture_timing && images.size() <= (UINT32_MAX - 6) / 4 &&
            ctx.prepare_dispatch_timestamps(6 + uint32_t(images.size()) * 4);
        // #3948 stage 0: outside an F8 capture, one timestamp pair around the whole dispatch so the
        // perf ledger can set the fence wait below against the GPU time inside it. Two writes and
        // one small query read per dispatch; the F8 path's six brackets supersede it.
        const bool ledger_gpu_timing = !perf_gpu_timing &&
            prosper::diagnostics::perf::enabled() && ctx.prepare_dispatch_timestamps(2);
        uint32_t timestamp_count = 6;
        std::vector<std::pair<uint32_t, bool>> storage_timestamp_spans;
        const VkCommandBuffer command = ctx.command_buffer;
        auto storage_timestamp = [&] {
            if (!perf_gpu_timing) return uint32_t{0};
            const uint32_t index = timestamp_count++;
            vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                ctx.dispatch_timestamp_pool, index);
            return index;
        };
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (!vk_ok(vkBeginCommandBuffer(command, &begin), "command-begin")) break;
        if (perf_gpu_timing) {
            vkCmdResetQueryPool(command, ctx.dispatch_timestamp_pool, 0,
                                6 + uint32_t(images.size()) * 4);
            vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                ctx.dispatch_timestamp_pool, 0);
        } else if (ledger_gpu_timing) {
            vkCmdResetQueryPool(command, ctx.dispatch_timestamp_pool, 0, 2);
            vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                ctx.dispatch_timestamp_pool, 0);
        }
        // From this point a submitted storage dispatch can replace a retained image even if a
        // later fence/readback step fails. Revoke its graphics authority up front; only the complete
        // success path below republishes it.
        for (const BoundImage& image : images) {
            if (image.storage && image.alias_of == SIZE_MAX && image.cache_candidate &&
                image.persistent)
                ctx.invalidate_cached_image_export(image.cache_key);
        }
        // A submitted command may overwrite this allocation before guest writeback succeeds.
        // Revoke its old GPU authority first; only the exact successful completion reauthorizes it.
        for (BoundImage& image : images) if (image.mirror_destination.valid()) {
            invalidate_live_render_target_image_destination(
                image.resource->gpu_addr, image.mirror_destination);
            image.mirror_destination_revoked = true;
        }
        // Exactly one binding emits the layout transitions for each borrowed renderer image. The
        // hazard is per-VkImage, so ownership is keyed on the handle, and it is derived over the
        // bindings that actually REACH these loops (non-aliased ones) rather than decided at import
        // time -- an owner chosen earlier could later be folded into an alias, leaving the image
        // transitioned zero times while descriptors still declare GENERAL.
        auto imported_barrier_owner = [&](size_t index) {
            const BoundImage& self = images[index];
            for (size_t prior = 0; prior < index; prior++)
                if (images[prior].imported && images[prior].alias_of == SIZE_MAX &&
                    images[prior].image == self.image)
                    return false;
            return true;
        };
        auto imported_image_is_writable = [&](VkImage image) {
            return std::any_of(images.begin(), images.end(), [&](const BoundImage& candidate) {
                return candidate.imported && candidate.alias_of == SIZE_MAX &&
                       candidate.image == image && candidate.storage;
            });
        };
        auto imported_aspects = [](const BoundImage& image) {
            if (!image.imported_depth) return VkImageAspectFlags{VK_IMAGE_ASPECT_COLOR_BIT};
            return VkImageAspectFlags{VK_IMAGE_ASPECT_DEPTH_BIT |
                (image.imported_format == VK_FORMAT_D32_SFLOAT_S8_UINT
                     ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u)};
        };
        // Upload every image: UNDEFINED -> TRANSFER_DST, copy the staged texels in, -> GENERAL.
        for (size_t i = 0; i < images.size(); i++) {
            const BoundImage& bi = images[i];
            if (bi.alias_of != SIZE_MAX) continue;
            const ShaderResource* r = bi.resource;
            if (bi.imported) {
                if (!imported_barrier_owner(i)) continue;   // another binding transitions this image
                // Borrowed renderer image: nothing to upload. Include shader-write access when an
                // exact native storage binding aliases the sampled view in this dispatch.
                VkImageMemoryBarrier to_general{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                to_general.srcAccessMask = bi.imported_depth
                    ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                    : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                to_general.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                    (imported_image_is_writable(bi.image) ? VK_ACCESS_SHADER_WRITE_BIT : 0u);
                to_general.oldLayout = static_cast<VkImageLayout>(bi.imported_saved_layout);
                to_general.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                to_general.srcQueueFamilyIndex = to_general.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                to_general.image = bi.image;
                to_general.subresourceRange = {imported_aspects(bi), 0, 1, 0, 1};
                vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                                     1, &to_general);
                continue;
            }
            if (bi.color_bits_source) {
                // Preserve GENERAL while an earlier direct borrower owns the source.
                bool source_already_general = false;
                for (size_t prior = 0; prior < i; ++prior) {
                    const BoundImage& candidate = images[prior];
                    if (candidate.imported && candidate.alias_of == SIZE_MAX &&
                        candidate.image == bi.color_bits_image && imported_barrier_owner(prior))
                        source_already_general = true;
                }
                const VkImageLayout source_saved = source_already_general
                    ? VK_IMAGE_LAYOUT_GENERAL
                    : static_cast<VkImageLayout>(bi.color_bits_saved_layout);
                // This preserves bytes between size-compatible color formats.
                VkImageMemoryBarrier barriers[2]{};
                for (auto& barrier : barriers) {
                    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
                        VK_QUEUE_FAMILY_IGNORED;
                    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                }
                barriers[0].image = bi.color_bits_image;
                barriers[0].oldLayout = source_saved;
                barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                barriers[0].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                barriers[1].image = bi.image;
                barriers[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                barriers[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                barriers[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                                     2, barriers);
                VkImageCopy copy{};
                copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.extent = {r->width, r->height, 1};
                vkCmdCopyImage(command, bi.color_bits_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               bi.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
                barriers[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                barriers[0].newLayout = source_saved;
                barriers[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                barriers[0].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                barriers[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                barriers[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                barriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                barriers[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                                     2, barriers);
                continue;
            }
            if (bi.depth_bits_source) {
                // D32 and R32_UINT have the same four-byte texel payload but are not Vulkan
                // view-compatible (nor are S8 and R8_UINT, for a stencil read). Preserve the guest's
                // raw-bit alias with two transfer copies: plane -> buffer -> integer image.
                const bool source_already_general = [&] {
                    for (size_t prior = 0; prior < i; ++prior) {
                        const BoundImage& candidate = images[prior];
                        if (candidate.imported && candidate.alias_of == SIZE_MAX &&
                            candidate.image == bi.depth_bits_image &&
                            imported_barrier_owner(prior))
                            return true;
                    }
                    return false;
                }();
                const VkImageLayout source_saved = source_already_general
                    ? VK_IMAGE_LAYOUT_GENERAL
                    : static_cast<VkImageLayout>(bi.depth_bits_saved_layout);
                const VkImageAspectFlags source_aspects = VK_IMAGE_ASPECT_DEPTH_BIT |
                    (bi.depth_bits_format == VK_FORMAT_D32_SFLOAT_S8_UINT
                         ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u);

                VkImageMemoryBarrier source_to_copy{
                    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                source_to_copy.srcAccessMask = source_already_general
                    ? VK_ACCESS_SHADER_READ_BIT
                    : VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                source_to_copy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                source_to_copy.oldLayout = source_saved;
                source_to_copy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                source_to_copy.srcQueueFamilyIndex = source_to_copy.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                source_to_copy.image = bi.depth_bits_image;
                source_to_copy.subresourceRange = {source_aspects, 0, 1, 0, 1};

                VkImageMemoryBarrier target_to_copy{
                    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                target_to_copy.srcAccessMask = 0;
                target_to_copy.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                target_to_copy.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                target_to_copy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                target_to_copy.srcQueueFamilyIndex = target_to_copy.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                target_to_copy.image = bi.image;
                target_to_copy.subresourceRange = {
                    VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VkImageMemoryBarrier to_copy[2]{source_to_copy, target_to_copy};
                vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                                     nullptr, 2, to_copy);

                // No texels for a query-only binding -- see BoundImage::query_only_shape.
                if (!bi.query_only_shape)
                    prosper::frontend::record_bridged_image_copy(
                        ctx, compute_memory_is_discrete(), command, bi.depth_bits_image,
                        bi.depth_bits_aspect, bi.image, {r->width, r->height, 1}, staging[i],
                        staging_bytes[i], images[i].bridge);

                VkImageMemoryBarrier ready[2]{source_to_copy, target_to_copy};
                ready[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                ready[0].dstAccessMask = source_already_general
                    ? VK_ACCESS_SHADER_READ_BIT
                    : VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                ready[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                ready[0].newLayout = source_saved;
                ready[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                ready[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                ready[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                ready[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                                     nullptr, 2, ready);
                continue;
            }
            if (bi.persistent && bi.upload_skipped) {
                // The previous synchronous dispatch left this read-only sampled image in GENERAL,
                // and current source validation authorizes preserving its contents. No upload or
                // layout transition is needed, including for input-dependent partial writes.
                continue;
            }
            if (bi.compute_transfer_seed_borrowed) {
                prosper::frontend::record_borrowed_seed_copy(
                    command, bi,
                    {r->width, bi.stacked_cube ? r->height * 6u : r->height,
                     bi.array_layers > 1 ? 1u : bi.texel_depth},
                    staging[i], [&](VkImage source) {
                        return std::any_of(
                            images.begin(), images.begin() + i, [&](const auto& prior) {
                                return prior.imported && prior.alias_of == SIZE_MAX &&
                                       prior.image == source;
                            });
                    });
                continue;
            }
            if (bi.has_renderer_seed()) {
                const bool standalone = bi.standalone_seed.valid();
                const VkImage source_image = standalone
                    ? static_cast<VkImage>(bi.standalone_seed.image)
                    : images[bi.seed_from_imported].image;
                VkImageLayout source_layout = standalone
                    ? static_cast<VkImageLayout>(bi.standalone_seed.layout) : VK_IMAGE_LAYOUT_GENERAL;
                // Earlier sampled imports already transitioned their shared image. Preserve their
                // GENERAL ownership; later imports still expect the renderer's original layout.
                if (standalone)
                    for (size_t prior = 0; prior < i; ++prior)
                        if (images[prior].imported && images[prior].alias_of == SIZE_MAX &&
                            images[prior].image == source_image && imported_barrier_owner(prior))
                            source_layout = VK_IMAGE_LAYOUT_GENERAL;
                VkImageMemoryBarrier source_to_copy{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                source_to_copy.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                source_to_copy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                source_to_copy.oldLayout = source_layout;
                source_to_copy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                source_to_copy.srcQueueFamilyIndex = source_to_copy.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                source_to_copy.image = source_image;
                source_to_copy.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                                     1, &source_to_copy);

                VkImageMemoryBarrier target_to_copy{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                target_to_copy.srcAccessMask = 0;
                target_to_copy.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                target_to_copy.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                target_to_copy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                target_to_copy.srcQueueFamilyIndex = target_to_copy.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                target_to_copy.image = bi.image;
                target_to_copy.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                                     1, &target_to_copy);

                if (standalone && bi.packed_r11_storage) {
                    // The renderer image is packed R11G11B10F while the shader writes R32_UINT.
                    // Copy through a buffer so the partial writer sees the exact old 32-bit words,
                    // including untouched texels.
                    prosper::frontend::record_bridged_image_copy(
                        ctx, compute_memory_is_discrete(), command, source_image,
                        VK_IMAGE_ASPECT_COLOR_BIT, bi.image, {r->width, r->height, 1}, staging[i],
                        staging_bytes[i], images[i].bridge);
                    rtt_destination_census().r11_source_seed_recorded.add();
                } else if (standalone && bi.standalone_seed_swap_rb) {
                    ctx.bgra_seed_scratch.record(command, source_image, bi.image, r->width, r->height);
                    rtt_destination_census().bgra_source_seed_recorded.add();
                } else {
                    VkImageCopy copy{};
                    copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    copy.extent = {r->width, r->height, r->depth};
                    vkCmdCopyImage(command, source_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   bi.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
                    if (standalone) rtt_destination_census().raw_source_seed_recorded.add();
                    if (standalone &&
                        bi.standalone_seed.format == LiveTargetPixelFormat::Rgba16Float)
                        rtt_destination_census().rgba16_source_seed_recorded.add();
                    else if (standalone &&
                             bi.standalone_seed.format == LiveTargetPixelFormat::R8Unorm)
                        rtt_destination_census().r8_source_seed_recorded.add();
                }

                VkImageMemoryBarrier ready[2]{};
                ready[0] = source_to_copy;
                ready[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                ready[0].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                ready[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                ready[0].newLayout = source_layout;
                ready[1] = target_to_copy;
                ready[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                ready[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                         VK_ACCESS_SHADER_WRITE_BIT;
                ready[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                ready[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                                     nullptr, 2, ready);
                if (standalone && (trace || (image_timing_requested && timing_item_selected &&
                                             perf_capture_timing)))
                    std::fprintf(stderr,
                        "[compute-rtt-seed] submit=%llu dispatch=%llu code=0x%llx "
                        "hash=0x%016llx binding=%u recorded=1 bytes=%llu\n",
                        (unsigned long long)item.submit_no, (unsigned long long)item.dispatch_index,
                        (unsigned long long)item.code_addr, (unsigned long long)timing_program_hash,
                        bi.binding, (unsigned long long)r->width * r->height *
                            live_target_pixel_format_bytes(bi.standalone_seed.format));
                continue;
            }
            if (bi.detile_seed.ready) bi.detile_seed.record(command);
            VkImageMemoryBarrier to_dst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            to_dst.srcAccessMask = bi.persistent ? VK_ACCESS_SHADER_READ_BIT : 0;
            to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_dst.oldLayout = bi.persistent ? VK_IMAGE_LAYOUT_GENERAL
                                             : VK_IMAGE_LAYOUT_UNDEFINED;
            to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_dst.srcQueueFamilyIndex = to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_dst.image = bi.image;
            const VkImageAspectFlags aspect = bi.depth_view
                ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
            to_dst.subresourceRange = {aspect, 0, bi.mip_levels, 0, bi.array_layers};
            vkCmdPipelineBarrier(command,
                                 bi.persistent ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                               : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
            // One region per materialized level. Level zero keeps the exact extent and offset the
            // single-level path always used; levels above it read the staging offsets computed
            // beside the chain plan (#3048).
            std::vector<VkBufferImageCopy> mip_regions(bi.mip_levels);
            for (uint32_t level = 0; level < bi.mip_levels; ++level) {
                VkBufferImageCopy& region = mip_regions[level];
                region = {};
                region.bufferOffset = level ? bi.mip_staging_offsets[level] : VkDeviceSize{0};
                region.imageSubresource = {aspect, level, 0, bi.array_layers};
                // Levels above zero of a 2D chain are one slice deep by construction; a
                // volume chain's shrink on all three axes (plan per-level depths).
                const uint32_t copy_depth =
                    r->img_dim == 2u ? (r->depth >> level ? r->depth >> level : 1u) : 1u;
                region.imageExtent =
                    level ? VkExtent3D{r->width >> level ? r->width >> level : 1u,
                                       r->height >> level ? r->height >> level : 1u, copy_depth}
                          : VkExtent3D{r->width, bi.stacked_cube ? r->height * 6u : r->height,
                                       bi.array_layers > 1 ? 1u : bi.texel_depth};
            }
            if (bi.detile_seed.ready) {
                mip_regions[0].bufferOffset = bi.detile_seed.offset();
                mip_regions[0].bufferRowLength = bi.detile_seed.row_texels();
            }
            // No texels for a query-only binding -- see BoundImage::query_only_shape.
            if (const VkClearColorValue* cleared = bi.cleared_value()) {
                vkCmdClearColorImage(command, bi.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                     cleared, 1, &to_dst.subresourceRange);
            } else if (!bi.query_only_shape) {
                vkCmdCopyBufferToImage(
                    command, bi.detile_seed.ready ? bi.detile_seed.linear : staging[i], bi.image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<uint32_t>(mip_regions.size()),
                    mip_regions.data());
            }
            VkImageMemoryBarrier to_general = to_dst;
            to_general.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_general.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                       (bi.storage ? VK_ACCESS_SHADER_WRITE_BIT : 0u);
            to_general.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_general.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                                 1, &to_general);
        }
        device_buffers.record_fill(command);
        // #3656: copy the device-produced counts into the scratch record and bound them before the
        // shader's own pipeline, descriptor set and push constants are bound below.
        if (device_indirect)
            ctx.indirect_validator.record(command, indirect_args_buffer, indirect_args_offset,
                                          ctx.indirect_scratch, ctx.indirect_group_count_limit());
        if (perf_gpu_timing) {
            vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                ctx.dispatch_timestamp_pool, 1);
        }
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                0, 1, &descriptor_set, 0, nullptr);
        if (report.texture_heap)
            prosper::frontend::submit_renderer::bind_dispatch_texture_heap(command,
                                                                           pipeline_layout);
        if (!item.user_sgprs.empty())
            vkCmdPushConstants(command, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               static_cast<uint32_t>(item.user_sgprs.size() * sizeof(uint32_t)),
                               item.user_sgprs.data());
        for (auto& buffer : buffers)
            if (buffer.alias_of == SIZE_MAX && buffer.persistent && buffer.writable)
                ctx.forget_cached_buffer_proofs(buffer);
        // PROSPER_GPU_BREADCRUMBS: a marker before and after the dispatch, so a device loss names the
        // window the GPU stopped inside rather than the submission that observed it (trap 170). The
        // site is built only when armed.
        auto& breadcrumbs = prosper::gpu::breadcrumb_emitter();
        uint32_t breadcrumb = 0;
        bool labelled = false;
        if (breadcrumbs.armed_for(ctx.device) || prosper::gpu::gpu_labels_requested()) {
            prosper::gpu::BreadcrumbSite site;
            site.kind = prosper::gpu::BreadcrumbKind::dispatch;
            site.submit_no = item.submit_no;
            site.draw_index = static_cast<uint32_t>(item.dispatch_index);
            site.program_addr = item.code_addr;
            site.pipeline_hash = prosper::gpu::vk_name_spirv_digest(spirv.data(), spirv.size());
            if (prosper::gpu::gpu_labels_requested())
                labelled = prosper::gpu::gpu_label_begin(ctx.device, command, site);
            breadcrumb = breadcrumbs.begin(ctx.device, command, site);
        }
        if (device_indirect) {
            vkCmdDispatchIndirect(command, ctx.indirect_scratch, 0);
            prosper::frontend::indirect_dispatch_backend_stats().device_dispatches.fetch_add(
                1, std::memory_order_relaxed);
        } else {
            vkCmdDispatch(command, item.launch.groups_x, item.launch.groups_y,
                          item.launch.groups_z);
        }
        breadcrumbs.end(command, breadcrumb);
        if (labelled) prosper::gpu::gpu_label_end(ctx.device, command);
        if (perf_gpu_timing)
            vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                ctx.dispatch_timestamp_pool, 2);
        // #3249: the guest writeback below maps every writable buffer and READS it. The fence
        // proves the shader finished; it does not make those writes available to the host domain.
        // Recorded here because the dispatch is the last device WRITE to these buffers -- the
        // comparator and the baseline copy that follow only read them. Nothing later in this
        // command buffer invalidates that, so the dependency is correct at this point.
        for (const BoundBuffer& buffer : buffers) {
            if (buffer.alias_of != SIZE_MAX || !buffer.writable ||
                buffer.shader_buffer != buffer.buffer)
                continue;
            prosper::gpu::record_host_read_barrier(command, buffer.buffer,
                                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                   VK_ACCESS_SHADER_WRITE_BIT);
        }
        device_buffers.record_return(command);
        // Fused comparisons write flags during retile, before the separate comparison loop.
        if (!compare_targets.empty())
            vkCmdFillBuffer(command, compare_flags, 0,
                            compare_targets.size() * ctx.compare_flag_stride(), 0);
        // Storage images: copy the written texels back into the staging buffer for guest writeback.
        // When this private image was seeded from an exact borrowed renderer target, copy the final
        // result back to that same image as well. The CPU writeback below remains mandatory for
        // overlapping guest aliases; this second device-local copy prevents graphics from having to
        // detile those identical bytes again on the next pass.
        for (size_t i = 0; i < images.size(); i++) {
            BoundImage& bi = images[i];
            if (!bi.storage_writeback || bi.alias_of != SIZE_MAX || bi.imported) continue;
            // Future partial writers and guest readers need completed architectural bytes,
            // independently of which texels this dispatch happened to store (#3455).
            const ShaderResource* r = bi.resource;
            bi.linear_on_device =
                bi.retile_device_linear.buffer && bi.retile_buffer &&
                !ctx.host_reads_row_major_result(
                    bi, trace || g_image_readback_observer_for_test ||
                            g_force_next_image_result_host_fallback_for_test.load());
            if (bi.linear_on_device)
                prosper::frontend::row_major_results_left_on_device().fetch_add(
                    1, std::memory_order_relaxed);
            if (bi.direct_retile) {
                const uint32_t retile_start = storage_timestamp();
                (bi.fused_retile ? *bi.fused_retile
                                 : ctx.image_retile_pipelines[bi.image_retile_index])
                    .record(command, bi.retile_linear(staging[i]), bi.retile_buffer, bi.retile_set,
                            bi.retile_parameters, bi.image, bi.result_baseline, compare_flags,
                            bi.compare_flag_offset(ctx.compare_flag_stride()),
                            bi.retile_device_output, !bi.retile_device_linear.buffer);
                if (!bi.linear_on_device)
                    bi.retile_device_linear.record_copy_to(command, staging[i], staging_bytes[i]);
                storage_timestamp();
                if (perf_gpu_timing) storage_timestamp_spans.emplace_back(retile_start, true);
            }
            const bool transfer_image = !bi.direct_retile || bi.mirror_result_to_imported;
            VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            to_src.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
            to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            to_src.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            to_src.srcQueueFamilyIndex = to_src.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_src.image = bi.image;
            to_src.subresourceRange = {
                VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, bi.array_layers};
            if (transfer_image)
                vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
            if (!bi.direct_retile) {
                VkBufferImageCopy region{};
                region.imageSubresource = {
                    VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, bi.array_layers};
                region.imageExtent = {r->width, r->height,
                                      bi.array_layers > 1 ? 1u : bi.texel_depth};
                const uint32_t transfer_start = storage_timestamp();
                if (bi.retile_device_linear.buffer)
                    prosper::frontend::record_recycled_output_barrier(
                        command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                vkCmdCopyImageToBuffer(command, bi.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       bi.retile_linear(staging[i]), 1, &region);
                // #3249: the storage-image writeback maps this staging buffer and reads every texel.
                // TRANSFER, not COMPUTE_SHADER: the shader wrote the IMAGE, the copy above wrote this
                // buffer, and the source scope has to name the write that actually produced the bytes.
                if (!bi.retile_device_linear.buffer)
                    prosper::gpu::record_host_read_barrier(command, staging[i]);
                else if (!bi.linear_on_device)
                    bi.retile_device_linear.record_copy_to(command, staging[i], staging_bytes[i]);
                storage_timestamp();
                if (perf_gpu_timing) storage_timestamp_spans.emplace_back(transfer_start, false);
                if (bi.retile_parameters.linear_copy && bi.retile_buffer) {
                    prosper::frontend::record_linear_result(command, bi.image, bi.retile_buffer,
                                                            region);
                } else if (bi.linear_store.imageExtent.width) {
                    prosper::frontend::record_linear_store(command, bi);
                } else if (bi.tail_store) {
                    ctx.retile_pipelines[size_t(bi.retile_parameters.kind)].record(
                        command, staging[i], bi.tail_store, bi.retile_set, bi.retile_parameters);
                } else if (bi.retile_buffer) {
                    const uint32_t retile_start = storage_timestamp();
                    (bi.fused_retile ? *bi.fused_retile
                                     : ctx.retile_pipelines[size_t(bi.retile_parameters.kind)])
                        .record(command, bi.retile_linear(staging[i]), bi.retile_buffer,
                                bi.retile_set, bi.retile_parameters, VK_NULL_HANDLE,
                                bi.result_baseline, compare_flags,
                                bi.compare_flag_offset(ctx.compare_flag_stride()),
                                bi.retile_device_output);
                    storage_timestamp();
                    if (perf_gpu_timing) storage_timestamp_spans.emplace_back(retile_start, true);
                }
            }
            if (bi.mirror_result_to_imported)
                prosper::frontend::record_result_to_imported_copy(
                    command, bi.image, images[bi.seed_from_imported].image, r->width, r->height,
                    r->depth);
            if (bi.mirror_destination.valid()) {
                // staging[i] holds canonical row-major guest texels (staging_mirror_copy.hpp).
                prosper::frontend::record_staging_ready_for_transfer(
                    command, bi.retile_linear(staging[i]), staging_bytes[i]);
                VkImageMemoryBarrier to_dst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                to_dst.srcAccessMask = bi.mirror_destination.fresh_uninitialized
                    ? 0u : VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                to_dst.oldLayout = bi.mirror_destination.fresh_uninitialized
                    ? VK_IMAGE_LAYOUT_UNDEFINED
                    : bi.mirror_destination_shared_import
                        ? VK_IMAGE_LAYOUT_GENERAL
                        : static_cast<VkImageLayout>(bi.mirror_destination.layout);
                to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_dst.srcQueueFamilyIndex = to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                to_dst.image = static_cast<VkImage>(bi.mirror_destination.image);
                to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdPipelineBarrier(command,
                                     bi.mirror_destination.fresh_uninitialized
                                         ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                         : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                                     1, &to_dst);
                prosper::frontend::record_staging_to_image_copy(
                    command, bi.retile_linear(staging[i]),
                    static_cast<VkImage>(bi.mirror_destination.image), r->width, r->height);
                VkImageMemoryBarrier restore = to_dst;
                restore.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                restore.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                restore.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                restore.newLayout = bi.mirror_destination_shared_import
                    ? VK_IMAGE_LAYOUT_GENERAL
                    : static_cast<VkImageLayout>(bi.mirror_destination.layout);
                vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                                     1, &restore);
                bi.mirror_destination_recorded = true;
                rtt_destination_census().recorded.add();
            }
            if (bi.scanout_mirror.valid()) {
                // staging[i] holds the canonical row-major result, the same bytes the writeback
                // below retiles into guest memory (#3915).
                prosper::frontend::compute_scanout_record_copy(
                    command, bi.retile_linear(staging[i]), bi.scanout_mirror);
                bi.scanout_mirror_recorded = true;
            }
            // Promotion is decided after host writeback, but a possible retained result must
            // already have the GENERAL layout promised to both compute and graphics consumers.
            if (transfer_image && (bi.cache_candidate || bi.persistent || bi.renderer_seeded_result_candidate ||
                bi.post_writeback_promotion_candidate)) {
                VkImageMemoryBarrier to_general = to_src;
                to_general.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                to_general.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                           VK_ACCESS_SHADER_WRITE_BIT;
                to_general.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                to_general.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                                     0, nullptr, 1, &to_general);
            }
        }
        if (perf_gpu_timing)
            // Include the optional compute retile after the image transfer.
            vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                ctx.dispatch_timestamp_pool, 3);
        // Compare retained exact results before replacing their baselines. Guest-buffer shader
        // writes and image transfer writes become comparator reads; one atomic flag per target then
        // becomes a four-byte host read after the fence.
        if (!compare_targets.empty()) {
            for (auto& target : compare_targets)
                if (target.buffer) target.buffer->timing.gpu_compare = "recorded";
            std::vector<VkBufferMemoryBarrier> before_compare;
            before_compare.reserve(compare_targets.size() * 2 + 1);
            for (const CompareTarget& target : compare_targets) {
                if (target.image && target.image->fused_retile) continue;
                VkBufferMemoryBarrier current{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                current.srcAccessMask = target.current_src_access;
                current.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                current.srcQueueFamilyIndex = current.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                current.buffer = target.current;
                current.size = target.bytes;
                before_compare.push_back(current);
                VkBufferMemoryBarrier prior = current;
                prior.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT |
                                      VK_ACCESS_TRANSFER_WRITE_BIT |
                                      VK_ACCESS_SHADER_WRITE_BIT;
                prior.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                      VK_ACCESS_SHADER_WRITE_BIT;
                prior.buffer = target.baseline;
                before_compare.push_back(prior);
            }
            VkBufferMemoryBarrier flags{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            flags.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            flags.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            flags.srcQueueFamilyIndex = flags.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            flags.buffer = compare_flags;
            flags.size = compare_targets.size() * ctx.compare_flag_stride();
            before_compare.push_back(flags);
            vkCmdPipelineBarrier(command,
                                 VK_PIPELINE_STAGE_HOST_BIT |
                                 VK_PIPELINE_STAGE_TRANSFER_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                                 static_cast<uint32_t>(before_compare.size()),
                                 before_compare.data(), 0, nullptr);
            vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                              ctx.compare_pipeline);
            for (size_t j = 0; j < compare_targets.size(); ++j) {
                const CompareTarget& target = compare_targets[j];
                if (target.image && target.image->fused_retile) continue;
                vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        ctx.compare_pipeline_layout, 0, 1,
                                        &compare_descriptor_sets[j], 0, nullptr);
                const uint32_t vectors =
                    static_cast<uint32_t>(target.bytes / 16u);
                vkCmdPushConstants(command, ctx.compare_pipeline_layout,
                                   VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(vectors), &vectors);
                vkCmdDispatch(command, ctx.result_compare_group_count(target.bytes), 1, 1);
                if (target.image)
                    gpu_separate_image_compare_recordings().fetch_add(1, std::memory_order_relaxed);
            }
        }
        // If source validation found an external guest change, the exact comparator is not allowed
        // to suppress guest repair. Still advance the retained baseline to this dispatch's result so
        // the next unchanged use compares against the right bytes. The same fallback handles any
        // target whose comparator setup failed.
        auto copy_result_baseline = [&](VkBuffer current, VkBuffer baseline, VkDeviceSize bytes,
                                        VkAccessFlags current_src_access) {
            VkBufferMemoryBarrier barriers[2]{};
            for (auto& barrier : barriers) {
                barrier = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                barrier.size = bytes;
            }
            barriers[0].srcAccessMask = current_src_access;
            barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            barriers[0].buffer = current;
            barriers[1].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT |
                                        VK_ACCESS_TRANSFER_WRITE_BIT |
                                        VK_ACCESS_SHADER_WRITE_BIT;
            barriers[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barriers[1].buffer = baseline;
            vkCmdPipelineBarrier(
                command,
                VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 2, barriers, 0, nullptr);
            VkBufferCopy copy{0, 0, bytes};
            vkCmdCopyBuffer(command, current, baseline, 1, &copy);
            // #3249: a retained baseline is compared on the GPU and never mapped through THIS
            // binding, but its allocation is pooled and recycled into buffers that the host does
            // map and read. Every device write into pooled host-visible memory is made available
            // before the submit ends, so no later reader can see it stale.
            prosper::gpu::record_host_read_barrier(command, baseline);
        };
        for (BoundBuffer& buffer : buffers) {
            if (buffer.alias_of != SIZE_MAX || !buffer.writable || !buffer.result_baseline ||
                buffer.compare_flag_index != SIZE_MAX)
                continue;
            copy_result_baseline(buffer.shader_buffer, buffer.result_baseline,
                                 buffer.resource->size, VK_ACCESS_SHADER_WRITE_BIT);
        }
        for (size_t i = 0; i < images.size(); ++i) {
            BoundImage& image = images[i];
            if (!image.storage_writeback || !image.result_baseline || !staging[i]) continue;
            // Compared words update the baseline in the comparator only when they differ. An
            // identical result therefore has no redundant 66 MiB baseline copy at all.
            if (image.compare_flag_index != SIZE_MAX) continue;
            copy_result_baseline(
                image.retile_linear(staging[i]), image.result_baseline, image.exact_result_bytes,
                image.direct_retile ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT);
        }
        if (!compare_targets.empty()) {
            // The comparator's flag word is the one host read on this path that always had its
            // availability operation (it is the site #2944 cited as correct). Routed through the
            // shared helper since #3249 so the file has ONE spelling of the rule; whole-buffer
            // scope replaces the exact flag span, which is wider and equally valid.
            prosper::gpu::record_host_read_barrier(command, compare_flags,
                                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                   VK_ACCESS_SHADER_WRITE_BIT);
            // The comparator also REWRITES each differing baseline in place, so that shader write
            // is the last device write to those buffers. Same pooled-recycling reason as the
            // transfer-written baselines above.
            for (const CompareTarget& target : compare_targets)
                prosper::gpu::record_host_read_barrier(command, target.baseline,
                                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                       VK_ACCESS_SHADER_WRITE_BIT);
            device_buffers.record_compared(command);
        }
        if (perf_gpu_timing)
            vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                ctx.dispatch_timestamp_pool, 4);
        // Hand every borrowed renderer image back in the layout its owner left it in (#1095), so the
        // renderer's own layout tracking stays true whether the dispatch only sampled it or the
        // device-local mirror above replaced its pixels. Include transfer writes in the source scope.
        for (size_t i = 0; i < images.size(); i++) {
            const BoundImage& bi = images[i];
            if (!bi.imported || bi.alias_of != SIZE_MAX || !imported_barrier_owner(i)) continue;
            VkImageMemoryBarrier restore{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            restore.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                (imported_image_is_writable(bi.image) ? VK_ACCESS_SHADER_WRITE_BIT : 0u);
            // The renderer's next use of a persistent target is frequently vkCmdCopyImageToBuffer
            // or a scanout blit, so make the transition visible to transfer access as well.
            restore.dstAccessMask = bi.imported_depth
                ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                      VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                : VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                      VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            restore.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            restore.newLayout = static_cast<VkImageLayout>(bi.imported_saved_layout);
            restore.srcQueueFamilyIndex = restore.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            restore.image = bi.image;
            restore.subresourceRange = {imported_aspects(bi), 0, 1, 0, 1};
            vkCmdPipelineBarrier(command,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                                 1, &restore);
        }
        if (perf_gpu_timing)
            vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                ctx.dispatch_timestamp_pool, 5);
        else if (ledger_gpu_timing)
            vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                ctx.dispatch_timestamp_pool, 1);
        // What follows on the queue, and any reader on the host, sees everything this wrote.
        uint32_t running = 0;
        if (compare_targets.empty() && !device_indirect && !trace && !perf_gpu_timing &&
            !device_buffers.has_results() &&
            (!item.may_be_chained || ctx.prepare_completion_word()) &&
            can_be_chained(ctx, item, *owned)) {
            running = ctx.record_completion_number(command);
        } else {
            prosper::frontend::make_left_images_visible(command, images);
        }
        if (!vk_ok(vkEndCommandBuffer(command), "command-end")) break;
        if (prosper::frontend::alias_census_enabled()) {
            // Storage buffers alias through guest memory exactly as images do, so a guard that
            // saw only the image path would be a correctness hole rather than a tradeoff. An
            // `alias_of` entry shares an earlier entry's guest range and would double-count.
            for (const auto& b : buffers) {
                // Address 0 is not a guest address. An explicit null V# entry is bound as a
                // 4-byte zero source backed by a STACK-LOCAL array (see `null_buffer_seed`), and
                // that synthesis deliberately keeps `gpu_addr == 0` -- its own comment says the
                // point is to bind a null buffer "without inventing a guest address". Letting it
                // through here would invent one anyway: two consecutive dispatches that each hold
                // a writable null array entry both produce {0, 4}, which overlaps itself, and the
                // census would report a FABRICATED alias at a non-address. Not a bias -- a false
                // positive, and a systematic one on descriptor-array titles.
                if (!b.resource ||
                    !prosper::frontend::compute_guest_range_is_real({b.resource->gpu_addr, b.guest_bytes}))
                    continue;
                if (b.guest_bytes == 0 || b.alias_of != SIZE_MAX) continue;
                // NOT `!b.upload_skipped`. That flag means "the cached GPU copy still matches
                // guest memory" (see its assignment: `submit_unchanged || (watches_complete &&
                // dirty_chunks.empty())`), not "this binding does not read guest bytes". A bound
                // buffer with a guest range reads that range whether or not the copy needed
                // refreshing -- and under a deferred writeback the watch reports CLEAN precisely
                // because the writeback has not landed yet, so gating on it would score the exact
                // hazard being measured as "not a seed" and bias the rate down.
                alias_seeds.push_back({b.resource->gpu_addr, b.guest_bytes});
                if (b.writable)
                    alias_writes.push_back({b.resource->gpu_addr, b.guest_bytes});
            }
        }
        if (prosper::frontend::alias_census_enabled())
            prosper::frontend::note_dispatch_aliases(alias_seeds, alias_writes);
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        std::array<VkCommandBuffer, 2> commands{ctx.home_copies, command};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commands[1];
        // #1270: when prosper-app presents on this same (shared) queue, serialize the submit CALL against
        // its present submits. No-op relaxed atomic load until the app adopts the shared queue.
        // #3225: the GPU submit gate refuses a NEW dispatch once prosper-app has begun shutting
        // down, so its bounded drain can reach zero before std::_Exit — a thread caught inside an
        // amdgpu submission at exit_group() parks in __drm_exec_lock_obj and freezes the host
        // compositor. The gate is open for the whole life of a running title, so this is one
        // uncontended CAS per dispatch. On a refusal nothing reaches the driver and
        // `submission_entered` deliberately stays false: no submission happened, so the ordinary
        // cleanup() below is correct rather than the retain-everything device-lost path.
        VkResult compute_submit_rc = VK_SUCCESS;
        bool submit_gate_refused = false;
        uint32_t promised = running;   // what the readers of results wait for
        const auto number = [&](VkCommandBuffer copies) {
            return running ? running : promised = ctx.record_completion_number(copies);
        };
        {
            prosper::GpuSubmitRegion submit_gate;
            if (!submit_gate.admitted()) {
                submit_gate_refused = true;
            } else {
                const bool on_its_thread = running && prosper::gpu::submit_thread_enabled();
                std::optional<prosper::gpu::SharedQueueLock> lk;
                if (!on_its_thread) lk.emplace();
                g_live_compute_queue_submit_attempts.fetch_add(1, std::memory_order_relaxed);
                submission_entered = true;
                prosper::frontend::note_dispatch_submitted(item, running);
                if (!ctx.guest_pages_needed.empty() &&
                    ctx.guest_pages_needed.record(ctx.home_copies, number, owned->copied_home)) {
                    if (!running) prosper::host::note_gpu_work_submitted(promised);
                    submit.commandBufferCount = 2, submit.pCommandBuffers = commands.data();
                }
                compute_submit_rc = VkResult(g_forced_queue_submit_result_for_test.exchange(
                    VK_SUCCESS, std::memory_order_acq_rel));
                if (compute_submit_rc == VK_SUCCESS)
                    compute_submit_rc =
                        on_its_thread
                            ? prosper::gpu::queue_submitter().submit(
                                  ctx.queue, {submit.pCommandBuffers, submit.commandBufferCount},
                                  ctx.dispatch_fence)
                            : lk->submit(ctx.queue, 1, &submit, ctx.dispatch_fence);
            }
        }
        if (promised && !submit_gate_refused && compute_submit_rc != VK_SUCCESS) {
            // The CPU does what was promised, then says that the dispatch is over.
            ctx.retire_chained(true);
            if (compute_submit_rc != VK_ERROR_DEVICE_LOST)
                prosper::host::wait_for_gpu_completion(promised - 1,
                                                       prosper::host::GpuCompletionReader::Retire);
            ctx.guest_pages_needed.submitted(false);
            prosper::host::gpu_work_never_ran(*ctx.completion_word, promised);
        }
        ctx.guest_pages_needed.submitted(true);
        if (submit_gate_refused) {
            // Leave the loop WITHOUT routing this through vk_ok(). A refusal is not a device loss
            // and must not be reported as one: vk_note_failure would latch ctx.device_lost and print
            // "fatal Vulkan device loss stage=queue-submit ... disabling live compute for this
            // process", and decline() would add a `reason=queue-submit` row to the decline census --
            // a census whose counts are quoted as evidence elsewhere in this project. Manufacturing
            // one of those at every shutdown would be exactly the phantom-defect instrument the
            // charter warns about. `submission_entered` stays false, so the ordinary cleanup() below
            // runs, which is correct: nothing was submitted.
            if (trace) std::fprintf(stderr, "[compute]   dispatch not submitted: shutting down\n");
            break;
        }
        if (!vk_ok(compute_submit_rc, "queue-submit")) break;
        if (!ctx.left_images.empty()) {
            ctx.left_images_taken();
            if (item.takes) item.takes->taken = true;
        }
        if (trace) std::fprintf(stderr, "[compute]   waiting for dispatch\n");
        const auto wait_for_dispatch = [&]() -> bool {
            const prosper::diagnostics::perf::GpuWaitReason waits("a dispatch's results");
            const auto stage = prosper::diagnostics::perf::SubmitStageScope::within(
                prosper::diagnostics::perf::SubmitStage::GpuWait);
            const auto fence_wait_start = ComputeClock::now();
            const VkResult wait_result = prosper::gpu::queue_submitter().wait_for_fence(
                ctx.device, ctx.dispatch_fence, 30ull * 1000 * 1000 * 1000);
            const auto fence_waited = ComputeClock::now() - fence_wait_start;
            prosper::frontend::note_compute_fence_wait(item, fence_waited, wait_result);
            prosper::frontend::compute_wait_census().add(
                prosper::frontend::dispatch_result_kind(buffers, images, !compare_targets.empty()),
                fence_waited, item.code_addr,
                !compare_targets.empty() && can_be_chained(ctx, item, *owned)
                    ? prosper::frontend::WhyWaited{.text = "only to see whether it changed"}
                    : why_not_chained(ctx, item, *owned));
            if (!vk_ok(wait_result, "queue-wait")) {
                // cleanup() releases resources referenced by the command buffer, including a borrowed
                // renderer image's pin. With that image bound, in-flight work still references it and
                // its layout transitions, so drain the queue first rather than freeing it underneath
                // the GPU.
                // readback_persistent_color_target uses the same drain but PROMOTES a successful drain
                // to success; this item stays failed either way, which is the conservative choice for a
                // dispatch whose results we can no longer trust.
                // #3225: gated like the submit above, and for a second reason as well as the first.
                // This is a guest-thread queue call, so the frontend's drain must be able to see it and
                // wait for it; and vkDeviceWaitIdle (which the frontend runs after that drain) requires
                // host access to every VkQueue to be externally synchronized, which an ungated
                // vkQueueWaitIdle here would break. Refused, we simply do not drain — `completion_proven`
                // stays false, which is the same conservative outcome this path already takes when the
                // device is lost.
                prosper::GpuSubmitRegion drain_gate;
                if (!ctx.device_lost && drain_gate.admitted()) {
                    const prosper::gpu::SharedQueueLock queue_lock;
                    const VkResult drain_result = vkQueueWaitIdle(ctx.queue);
                    completion_proven = drain_result == VK_SUCCESS;
                    // Soft: this drain runs INSIDE the queue-wait failure path, which has already
                    // declined. Declining again would report one fence timeout as two refusals.
                    if (!vk_soft_ok(drain_result, "queue-drain") && trace)
                        std::fprintf(stderr,
                                     "[compute]   queue drain after fence timeout failed\n");
                }
                return false;
            }
            return true;
        };
        const std::function<bool()> settle = [&] {
            if (!running) return true;
            const uint32_t number = std::exchange(running, 0);
            completion_proven = wait_for_dispatch();
            if (completion_proven) prosper::host::drop_pending_gpu_writes(number);
            return completion_proven;
        };
        if (running) {
            // Before anything of this dispatch is announced: a reader waits from here on.
            for (const BoundBuffer& buffer : buffers)
                if (running && buffer.in_place && buffer.writable &&
                    !buffer.resource->guest_table && buffer.alias_of == SIZE_MAX &&
                    !prosper::host::add_pending_gpu_write_in_all_views(buffer.resource->gpu_addr,
                                                                       buffer.bytes, running) &&
                    !settle())
                    break;
            for (const BoundImage& image : images)
                if (running && image.tail_store &&
                    !prosper::host::add_pending_gpu_write_in_all_views(
                        image.resource->gpu_addr, image.guest_bytes, running) &&
                    !settle())
                    break;
            if (ctx.completion_unproven || ctx.device_lost) break;
        } else if (!wait_for_dispatch()) {
            break;
        }
        DispatchTailState tail_state{.ctx = ctx,
                                     .item = item,
                                     .running = running,
                                     .settle = settle,
                                     .known_fill = known_fill,
                                     .ok = ok,
                                     .trace = trace,
                                     .completion_proven = completion_proven,
                                     .device_indirect = device_indirect,
                                     .cached_fill_enabled = cached_fill_enabled,
                                     .buffers = buffers,
                                     .images = images,
                                     .staging = staging,
                                     .staging_memory = staging_memory,
                                     .staging_bytes = staging_bytes,
                                     .compare_flags_memory = compare_flags_memory,
                                     .compare_targets = compare_targets,
                                     .timing_program_hash = timing_program_hash,
                                     .transfer_gate_census = transfer_gate_census,
                                     .transfer_gate_observation = transfer_gate_observation,
                                     .authority_census = authority_census,
                                     .authority_observation = authority_observation,
                                     .image_timing = image_timing,
                                     .perf_gpu_timing = perf_gpu_timing,
                                     .ledger_gpu_timing = ledger_gpu_timing,
                                     .timestamp_count = timestamp_count,
                                     .storage_timestamp_spans = storage_timestamp_spans,
                                     .phase_marks = phase_marks,
                                     .image_cache_ms = image_cache_ms,
                                     .image_map_ms = image_map_ms,
                                     .image_notify_ms = image_notify_ms,
                                     .image_prepare_ms = image_prepare_ms,
                                     .image_watch_ms = image_watch_ms,
                                     .layout_ms = layout_ms,
                                     .pack_ms = pack_ms,
                                     .retile_copy_ms = retile_copy_ms,
                                     .writeback_buffers_ms = writeback_buffers_ms,
                                     .writeback_images_ms = writeback_images_ms,
                                     .writeback_prepare_ms = writeback_prepare_ms,
                                     .writeback_publish_ms = writeback_publish_ms,
                                     .repeat = repeat};
        device_buffers.completed();
        ctx.results_refreshed(buffers);
        finish_dispatch_tail(tail_state);
        if (running && !ok) settle();
        if (ok) prosper::frontend::leave_images(ctx, item, images);
        if (running) {
            ctx.chained.push_back({ctx.hand_over_objects(), std::move(owned), running,
                                   ledger_gpu_timing, item.code_addr, item.submit_no,
                                   item.command_order});
            prosper::frontend::compute_wait_census().add_chained();
        }
    } while (false);
    // A dispatch that failed after it reached the GPU has written its in-place outputs all the same.
    if (submission_entered) prosper::frontend::publish_stores_by_address(item, ok);
    if (submission_entered && !ok)
        for (const BoundBuffer& buffer : buffers)
            if (buffer.in_place && buffer.writable) publish_in_place_output(item, buffer);
    if (submission_entered && !ok)
        for (const BoundImage& image : images)
            if (image.tail_store)
                notify_output_write(image.resource,
                                    reinterpret_cast<const uint8_t*>(image.resource->gpu_addr),
                                    image.guest_bytes);
    // Where the phase chain stopped: equal to the writeback mark (to the clock's resolution) on both
    // success paths, and the end of the truncated phase on every early break.
    const auto phase_loop_exit = ComputeClock::now();
    if (ok && pipeline_observe_enabled())
        pipeline_observe_dispatch(item, buffers, images, phase_start, phase_marks.pipeline,
                                  phase_marks.dispatch, phase_loop_exit);

    if (trace) {
        // #2790: dump this dispatch's SPIR-V when asked, INCLUDING when it failed. The existing
        // PROSPER_DUMP_COMPUTE_SPIRV path only writes modules that reach VkShaderModule creation,
        // and gpu_replay's --dump-compute rejects --bundle, so a dispatch that is refused at image
        // binding leaves nothing to read -- which is exactly the dispatch anyone needs to inspect.
        if (const char* dump_dir = PROSPER_ENV_VALUE_PER_SUBMIT("PROSPER_DUMP_DISPATCH_SPIRV")) {
            if (*dump_dir && !spirv.empty()) {
                char path[512];
                std::snprintf(path, sizeof path, "%s/dispatch_0x%llx_%016llx.spv", dump_dir,
                              (unsigned long long)item.code_addr,
                              (unsigned long long)gpu_capture_hash(
                                  reinterpret_cast<const uint8_t*>(spirv.data()),
                                  spirv.size() * sizeof(uint32_t)));
                if (FILE* f = std::fopen(path, "wb")) {
                    std::fwrite(spirv.data(), sizeof(uint32_t), spirv.size(), f);
                    std::fclose(f);
                    std::fprintf(stderr, "[compute]   dispatch SPIR-V -> %s\n", path);
                }
            }
        }
        std::fprintf(stderr, "[compute] execute submit=%llu dispatch=%llu code=0x%llx "
                     "threads=%ux%ux%u local=%ux%ux%u groups=%ux%ux%u "
                     "buffers=%zu images=%zu spirv=%zu/%016llx result=%s\n",
                     (unsigned long long)item.submit_no, (unsigned long long)item.dispatch_index,
                     (unsigned long long)item.code_addr, item.launch.threads_x,
                     item.launch.threads_y, item.launch.threads_z, item.launch.local_x,
                     item.launch.local_y, item.launch.local_z, item.launch.groups_x,
                     item.launch.groups_y, item.launch.groups_z, buffers.size(), images.size(),
                     spirv.size(), (unsigned long long)gpu_capture_hash(
                         reinterpret_cast<const uint8_t*>(spirv.data()),
                         spirv.size() * sizeof(uint32_t)),
                     ok ? "ok" : "failed");
    }
    if (trace) {
        for (const auto& buffer : buffers) {
            if (!buffer.resource || buffer.alias_of != SIZE_MAX) continue;
            if (prosper::gpu::guest_table_element(*buffer.resource)) continue;   // no host address
            const uint8_t* bytes = resource_bytes(buffer.resource);
            // POST-dispatch half of PROSPER_COMPUTE_PARENTSCAN. The pre-dispatch scan says whether a
            // dispatch's INPUT was cyclic; this says whether its OUTPUT is. A dispatch whose input was
            // clean and whose output is cyclic is the one that INTRODUCED the cycle -- which is the
            // whole question, and neither half answers it alone.
            if (const char* pscan_after =
                    PROSPER_ENV_VALUE_PER_SUBMIT("PROSPER_COMPUTE_PARENTSCAN")) {
                if (std::strtoull(pscan_after, nullptr, 16) ==
                        static_cast<uint64_t>(item.code_addr) && buffer.resource->stride == 4u) {
                    const ParentScanResult pa = scan_parent_array(bytes, buffer.resource->size);
                    std::fprintf(stderr,
                                 "[parentscan-after] program=0x%llx submit=%llu dispatch=%llu "
                                 "binding=%u addr=0x%llx records=%u terminating=%u cyclic=%u "
                                 "cycle-nodes=%u longest=%u changed=%llu\n",
                                 (unsigned long long)item.code_addr,
                                 (unsigned long long)item.submit_no,
                                 (unsigned long long)item.dispatch_index,
                                 buffer.resource->binding,
                                 (unsigned long long)buffer.resource->gpu_addr,
                                 pa.records, pa.terminating, pa.cyclic, pa.cycle_nodes, pa.longest,
                                 (unsigned long long)buffer.changed_bytes);
                    parent_scan_dump_pair(buffer.resource->gpu_addr, bytes,
                                          buffer.resource->size, item.code_addr,
                                          item.submit_no, item.dispatch_index, pa.cyclic);
                    for (uint32_t s = 0; s < pa.sample_count; ++s)
                        std::fprintf(stderr,
                                     "[parentscan-ring]   idx=%u word=0x%08x -> next=%u%s\n",
                                     pa.sample_idx[s], pa.sample_word[s], pa.sample_next[s],
                                     pa.sample_next[s] == pa.sample_idx[s] ? "  SELF-LOOP" : "");
                }
            }
            std::fprintf(stderr,
                         "[compute]   writeback binding=%u addr=0x%llx size=%u changed=%llu "
                         "hash=%016llx->%016llx first=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
                         buffer.resource->binding, (unsigned long long)buffer.resource->gpu_addr,
                         buffer.resource->size, (unsigned long long)buffer.changed_bytes,
                         (unsigned long long)buffer.before_hash, (unsigned long long)buffer.after_hash,
                         buffer.resource->size >= 4 ? reinterpret_cast<const uint32_t*>(bytes)[0] : 0,
                         buffer.resource->size >= 8 ? reinterpret_cast<const uint32_t*>(bytes)[1] : 0,
                         buffer.resource->size >= 12 ? reinterpret_cast<const uint32_t*>(bytes)[2] : 0,
                         buffer.resource->size >= 16 ? reinterpret_cast<const uint32_t*>(bytes)[3] : 0,
                         buffer.resource->size >= 20 ? reinterpret_cast<const uint32_t*>(bytes)[4] : 0,
                         buffer.resource->size >= 24 ? reinterpret_cast<const uint32_t*>(bytes)[5] : 0,
                         buffer.resource->size >= 28 ? reinterpret_cast<const uint32_t*>(bytes)[6] : 0,
                         buffer.resource->size >= 32 ? reinterpret_cast<const uint32_t*>(bytes)[7] : 0);
        }
        for (const auto& image : images) {
            if (!image.storage || !image.resource || image.alias_of != SIZE_MAX) continue;
            const uint8_t* bytes = resource_bytes_for(image.resource, image.guest_bytes);
            std::fprintf(stderr,
                         "[compute]   image-writeback binding=%u addr=0x%llx size=%zu "
                         "hash=%016llx->%016llx nonzero-ch=%llu "
                         "first=%08x,%08x,%08x,%08x\n",
                         image.binding, (unsigned long long)image.resource->gpu_addr,
                         image.guest_bytes, (unsigned long long)image.before_hash,
                         (unsigned long long)image.after_hash,
                         (unsigned long long)image.nonzero_channels,
                         image.guest_bytes >= 4 ? reinterpret_cast<const uint32_t*>(bytes)[0] : 0,
                         image.guest_bytes >= 8 ? reinterpret_cast<const uint32_t*>(bytes)[1] : 0,
                         image.guest_bytes >= 12 ? reinterpret_cast<const uint32_t*>(bytes)[2] : 0,
                         image.guest_bytes >= 16 ? reinterpret_cast<const uint32_t*>(bytes)[3] : 0);
        }
    }
    if (ctx.device_lost && submission_entered && !completion_proven)
        ctx.completion_unproven = true;
    // VK_ERROR_DEVICE_LOST from a queue call gives no completion proof for the affected submission.
    // cleanup() would destroy/recycle command resources and release borrowed renderer-image pins
    // that the GPU may still own. Deliberately retain this raw-handle closure; the sticky entry
    // check prevents reuse and the atexit handler retains the context itself.
    // Diagnostic snapshots observe pins before cleanup releases this dispatch's owners. Copy only
    // metadata, never resource contents, and emit after the phase clocks have stopped. The copy's
    // cost remains in cleanup timing; census runs are observations, not uninstrumented throughput.
    struct BufferCacheCensusRow {
        ComputeBufferCacheKey key;
        VkDeviceSize primary_bytes, result_bytes;
        uint64_t last_use;
        uint32_t pins;
        bool content_valid;
    };
    std::vector<BufferCacheCensusRow> cache_census;
    static const bool cache_census_enabled =
        std::getenv("PROSPER_COMPUTE_BUFFER_CACHE_CENSUS") != nullptr;
    const bool collect_cache_census = buffer_timing && cache_census_enabled;
    const uint64_t cache_census_clock = ctx.buffer_cache_clock;
    const size_t cache_census_entries = ctx.buffer_cache.size();
    const VkDeviceSize cache_census_bytes = ctx.buffer_cache_bytes;
    if (collect_cache_census) {
        constexpr size_t max_rows = 256;
        cache_census.reserve(std::min(ctx.buffer_cache.size(), max_rows));
        for (const auto& [key, cached] : ctx.buffer_cache) {
            if (cache_census.size() == max_rows) break;
            cache_census.push_back({key,
                cached.allocation_bytes - cached.result_allocation_bytes,
                cached.result_allocation_bytes, cached.last_use, cached.pins,
                cached.content_valid});
        }
    }
    if (!ctx.completion_unproven) cleanup();
    const auto phase_cleanup = ComputeClock::now();
    auto phase_milliseconds = [](auto begin, auto end) {
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    const ComputePhaseMilliseconds phases = attribute_compute_phases(
        phase_start, phase_marks.setup, phase_marks.pipeline, phase_marks.dispatch,
        phase_marks.writeback, phase_loop_exit, phase_cleanup);
    if (perf_capture_timing) {
        g_perf_compute_setup_ms += phases.setup;
        g_perf_compute_pipeline_ms += phases.pipeline;
        g_perf_compute_dispatch_wait_ms += phases.dispatch;
        g_perf_compute_writeback_ms += phases.writeback;
        g_perf_compute_cleanup_ms += phases.cleanup;
    }
    if (phase_timing) {
        std::fprintf(stderr,
                     "[compute-phase] submit=%llu code=0x%llx hash=0x%016llx ok=%u "
                     "setup_ms=%.2f setup_validate_ms=%.2f setup_buffers_ms=%.2f "
                     "pipeline_ms=%.2f dispatch_ms=%.2f "
                     "writeback_ms=%.2f writeback_prepare_ms=%.2f "
                     "writeback_buffers_ms=%.2f writeback_images_ms=%.2f "
                     "writeback_publish_ms=%.2f map_ms=%.2f prepare_ms=%.2f watch_ms=%.2f "
                     "pack_ms=%.2f layout_ms=%.2f retile_copy_ms=%.2f notify_ms=%.2f cache_ms=%.2f "
                     "cleanup_ms=%.2f total_ms=%.2f subgroup=%u\n",
                     (unsigned long long)item.submit_no, (unsigned long long)item.code_addr,
                     (unsigned long long)timing_program_hash, ok ? 1u : 0u,
                     phases.setup,
                     setup_validate_ms, setup_buffers_ms,
                     phases.pipeline,
                     phases.dispatch,
                     phases.writeback,
                     writeback_prepare_ms, writeback_buffers_ms,
                     writeback_images_ms, writeback_publish_ms,
                     image_map_ms, image_prepare_ms, image_watch_ms,
                     pack_ms, layout_ms, retile_copy_ms, image_notify_ms, image_cache_ms,
                     phases.cleanup,
                     phase_milliseconds(phase_start, phase_cleanup), item.required_subgroup_size);
    }
    if (collect_cache_census) {
        std::fprintf(stderr,
                     "[compute-buffer-cache] submit=%llu dispatch=%llu order=%llu "
                     "code=0x%llx hash=0x%016llx ok=%u phase=before-cleanup "
                     "clock=%llu entries=%zu emitted=%zu complete=%u bytes=%llu limit=%llu "
                     "completion-unproven=%u\n",
                     (unsigned long long)item.submit_no, (unsigned long long)item.dispatch_index,
                     (unsigned long long)item.command_order, (unsigned long long)item.code_addr,
                     (unsigned long long)timing_program_hash, ok ? 1u : 0u,
                     (unsigned long long)cache_census_clock, cache_census_entries,
                     cache_census.size(), cache_census.size() == cache_census_entries ? 1u : 0u,
                     (unsigned long long)cache_census_bytes,
                     (unsigned long long)persistent_compute_buffer_limit(ctx.memory),
                     ctx.completion_unproven ? 1u : 0u);
        for (const auto& row : cache_census) {
            std::fprintf(stderr,
                "[compute-buffer-cache-owner] submit=%llu dispatch=%llu order=%llu "
                "code=0x%llx hash=0x%016llx addr=0x%llx host-key=0x%llx bytes=%u "
                "semantic=%u logical-bytes=%llu binding-bytes=%llu "
                "primary-allocation-bytes=%llu result-allocation-bytes=%llu "
                "last-use=%llu pins=%u content-valid=%u\n",
                (unsigned long long)item.submit_no, (unsigned long long)item.dispatch_index,
                (unsigned long long)item.command_order, (unsigned long long)item.code_addr,
                (unsigned long long)timing_program_hash, (unsigned long long)row.key.gpu_addr,
                (unsigned long long)row.key.host_data, row.key.bytes,
                static_cast<unsigned>(row.key.materialization.semantic),
                (unsigned long long)row.key.materialization.logical_bytes,
                (unsigned long long)row.key.materialization.binding_bytes,
                (unsigned long long)row.primary_bytes, (unsigned long long)row.result_bytes,
                (unsigned long long)row.last_use, row.pins, row.content_valid ? 1u : 0u);
        }
    }
    // Emit only after timers/cleanup. Resource descriptions belong to buffer_resources, whose
    // lifetime covers this report even though cleanup has released the device allocations.
    if (buffer_timing) {
        for (size_t i = 0; i < buffers.size(); ++i) {
            const auto& buffer = buffers[i];
            if (buffer.alias_of != SIZE_MAX) continue;
            const auto& t = buffer.timing;
            const auto& r = buffer_resources[i];
            const auto cached = ctx.buffer_cache.find(buffer.cache_key);
            const VkDeviceSize result_charge = cached == ctx.buffer_cache.end()
                ? 0 : cached->second.result_allocation_bytes;
            const VkDeviceSize primary_charge = cached == ctx.buffer_cache.end()
                ? 0 : cached->second.allocation_bytes - result_charge;
            size_t aliases = 0;
            std::string bindings = std::to_string(r.binding);
            for (const auto& other : buffers) {
                if (other.alias_of != i) continue;
                ++aliases;
                bindings += "," + std::to_string(other.resource->binding);
            }
            std::fprintf(
                stderr,
                "[compute-buffer-timing] submit=%llu dispatch=%llu order=%llu "
                "code=0x%llx hash=0x%016llx ok=%u owner=%u owner-index=%zu "
                "owner-resolved=%u aliases=%zu bindings=%s addr=0x%llx host-backed=%u "
                "host-key=0x%llx semantic=%u logical-bytes=%u bytes=%zu guest-bytes=%zu "
                "writable=%u atomic=%u "
                "persistent=%u upload-skipped=%u dirty-watch-chunks=%u total-watch-chunks=%u "
                "cache-bytes=%llu cache-limit=%llu primary-allocation-bytes=%llu "
                "result-allocation-bytes=%llu "
                "cache=%s validation=%s baseline=%s gpu-compare=%s writeback=%s "
                "compared-bytes=%llu uploaded-bytes=%llu result-compared-bytes=%llu "
                "guest-copied-bytes=%llu setup_ms=%.6f validation_ms=%.6f "
                "upload_compare_ms=%.6f upload_copy_ms=%.6f upload_map_ms=%.6f "
                "upload_watch_ms=%.6f writeback_ms=%.6f result_compare_ms=%.6f "
                "guest_copy_ms=%.6f guest_layout_ms=%.6f result_map_ms=%.6f result_watch_ms=%.6f "
                "baseline_ms=%.6f notify_ms=%.6f source_validation_ms=%.6f provenance_ms=%.6f "
                "diff-observed=%u diff-first=%llu diff-span-bytes=%llu\n",
                (unsigned long long)item.submit_no, (unsigned long long)item.dispatch_index,
                (unsigned long long)item.command_order, (unsigned long long)item.code_addr,
                (unsigned long long)timing_program_hash, ok ? 1u : 0u, r.binding, i,
                t.owner_resolved ? 1u : 0u, aliases, bindings.c_str(),
                (unsigned long long)r.gpu_addr,
                r.host_data && r.host_data_size >= buffer.guest_bytes ? 1u : 0u,
                (unsigned long long)buffer.cache_key.host_data,
                static_cast<unsigned>(buffer.cache_key.materialization.semantic), r.size,
                buffer.bytes, buffer.guest_bytes, buffer.writable ? 1u : 0u,
                buffer.atomic_image ? 1u : 0u, buffer.persistent ? 1u : 0u,
                buffer.upload_skipped ? 1u : 0u, buffer.dirty_watch_chunks,
                buffer.total_watch_chunks, (unsigned long long)ctx.buffer_cache_bytes,
                (unsigned long long)persistent_compute_buffer_limit(ctx.memory),
                (unsigned long long)primary_charge, (unsigned long long)result_charge, t.cache,
                t.validation, t.baseline, t.gpu_compare, t.writeback,
                (unsigned long long)t.compared_bytes, (unsigned long long)t.uploaded_bytes,
                (unsigned long long)t.result_compared_bytes,
                (unsigned long long)t.guest_copied_bytes, t.setup_ms, t.validation_ms,
                t.upload_compare_ms, t.upload_copy_ms, t.upload_map_ms, t.upload_watch_ms,
                t.writeback_ms, t.result_compare_ms, t.guest_copy_ms, t.guest_layout_ms,
                t.result_map_ms, t.result_watch_ms, t.baseline_ms, t.notify_ms,
                t.source_validation_ms, t.provenance_ms, t.diff_observed ? 1u : 0u,
                (unsigned long long)t.diff_first, (unsigned long long)t.diff_span_bytes);
        }
    }
    return ok;
}

} // namespace

bool compute_binding_mip_chain_materializable(const prosper::gpu::ShaderResource& r) {
    const uint32_t declared_chain_levels =
        prosper::gpu::shader_resource_compute_mip_chain_levels(r);
    if (declared_chain_levels <= 1u) return true;
    const auto mip_chain = prosper::gpu::shader_resource_compute_mip_chain_plan(r);
    if (!mip_chain.valid || mip_chain.level_count != declared_chain_levels) return false;
    // Placement, staging arithmetic and copy regions are driven by the plan's layer and level counts,
    // never by `img_dim`, so an array of one layer is the 2D case (#2818) and one of several is a
    // chain per layer. The plan is what bounds the layers: the image-creation guard
    // (`chain_binding_shape`) derives its own layer terms from the same `r.depth` and could not catch
    // an error this lets through. That guard is a second gate for its other terms, which come from
    // the reflected descriptor and the realized binding.
    const bool ordinary_2d = (r.img_dim == 1);
    const bool array_chain = r.img_dim == 5 && mip_chain.layers == r.depth;
    // A thick-3D chain (#4842, #5561) materializes alongside plain 2D for the same
    // reason an array does: every term below (level layout, staging arithmetic,
    // copy regions) is volume-aware through the plan's per-level depths, and the plan
    // itself refuses every shape whose levels it cannot place. As with layers, the
    // depth bound lives in the plan, not here.
    const bool volume_chain =
        (r.img_dim == 2 && !r.layer_stride_bytes && !r.layer_mip_offset_bytes);
    if ((!ordinary_2d && !array_chain && !volume_chain) || r.depth_compare) return false;
    return true;
}

ComputeSampledCacheSpan compute_sampled_cache_span(
    const prosper::gpu::ShaderResource& r,
    uint32_t mip_levels,
    uint64_t sampled_guest_need,
    const prosper::gpu::MipChainPlan& mip_chain) {
    if (mip_levels > 1u) {
        const bool chain_cache_valid =
            mip_chain.valid && mip_chain.allocation_bytes > 0 &&
            mip_chain.allocation_bytes <= UINT32_MAX &&
            prosper::gpu::mip_chain_prefix_bytes(mip_chain) <= r.gpu_addr;
        if (!chain_cache_valid) return {};
        return {
            .gpu_addr = r.gpu_addr - prosper::gpu::mip_chain_prefix_bytes(mip_chain),
            .guest_bytes = static_cast<uint32_t>(mip_chain.allocation_bytes),
            .eligible = true,
        };
    }
    return {
        .gpu_addr = r.gpu_addr,
        .guest_bytes = static_cast<uint32_t>(sampled_guest_need),
        .eligible = true,
    };
}

bool compute_native_2d_transfer_format_compatible(prosper::gpu::DataFormat format,
                                                  uint32_t components) {
    // Keep this intentionally narrower than every format the sampled uploader can materialize.
    // The caller also compares the two images' formats, which keeps out an FP16 texture the sampled
    // side converts to RGBA8. Packed R11 is the
    // one cross-format exception: exact storage uses R32_UINT and sampling uses B10G11R11, whose
    // equal four-byte texels are copied bit-for-bit. Other admitted formats use one native VkFormat.
    using prosper::gpu::DataFormat;
    const bool packed_r11 =
        format == DataFormat::Float10_11_11 && components == 3;
    const bool unorm2_10 =
        format == DataFormat::Unorm2_10_10_10 && components == 4;
    const bool float_or_unorm = format == DataFormat::Float32 || format == DataFormat::Float16 ||
                                format == DataFormat::Unorm8 || format == DataFormat::Unorm16 ||
                                packed_r11 || unorm2_10;
    const bool exact_uint = native_uint_storage_image(format, components, false);
    if (!float_or_unorm && !exact_uint) return false;
    if (!packed_r11 && !exact_uint &&
        components != 1 && components != 2 && components != 4)
        return false;
    return native_storage_vk_format(format, components) != VK_FORMAT_UNDEFINED;
}

// Import-eligibility table naming which format/component combinations the graphics backend
// can preserve when leasing an existing compute-produced image. This list governs import
// admission into graphics views (where formats are reinterpreted, e.g. Float16 <-> Uint16),
// not image creation: the underlying VkImage was already successfully created and validated
// by the compute pipeline against the device's confirmed capabilities (via add_native_storage_format).
uint32_t live_compute_graphics_import_native_format(
    prosper::gpu::DataFormat format, uint32_t components) {
    using prosper::gpu::DataFormat;
    const bool admitted =
        (format == DataFormat::Float32 &&
         (components == 1 || components == 2 || components == 4)) ||
        (format == DataFormat::Float16 &&
         (components == 1 || components == 2 || components == 4)) ||
        (format == DataFormat::Float10_11_11 && components == 3) ||
        (format == DataFormat::Unorm2_10_10_10 && components == 4) ||
        (format == DataFormat::Unorm16 && components == 1) ||
        (format == DataFormat::Unorm8 && (components == 1 || components == 4)) ||
        (format == DataFormat::Uint32 && components == 1) ||
        (format == DataFormat::Uint16 && (components == 1 || components == 2 || components == 4)) ||
        (format == DataFormat::Uint8 && (components == 1 || components == 4));
    return admitted
        ? static_cast<uint32_t>(native_storage_vk_format(format, components))
        : static_cast<uint32_t>(VK_FORMAT_UNDEFINED);
}

uint64_t live_compute_graphics_import_guest_bytes(
    const prosper::gpu::ShaderResource& sampled_resource,
    uint64_t decoded_source_bytes) {
    using prosper::gpu::DataFormat;
    const uint32_t components = sampled_resource.num_components
        ? sampled_resource.num_components : 1u;
    const bool r16_cube_array_alias = sampled_resource.img_dim == 3u &&
        sampled_resource.depth == 6u && components == 1u &&
        (sampled_resource.format == DataFormat::Uint16 ||
         sampled_resource.format == DataFormat::Unorm16 ||
         sampled_resource.format == DataFormat::Float16);
    if (r16_cube_array_alias)
        return prosper::gpu::gpu_capture_resource_footprint(sampled_resource);
    if (decoded_source_bytes) return decoded_source_bytes;
    if (live_compute_graphics_import_native_format(sampled_resource.format, components) !=
            static_cast<uint32_t>(VK_FORMAT_UNDEFINED) ||
        ((components == 1u || components == 2u || components == 4u) &&
         (sampled_resource.format == DataFormat::Uint16 ||
          sampled_resource.format == DataFormat::Unorm16 ||
          sampled_resource.format == DataFormat::Float16)))
        return prosper::gpu::gpu_capture_resource_footprint(sampled_resource);
    return 0;
}

void report_live_compute_timing_selector_summary() {
    runtime_compute_timing_selector().report_summary();
    runtime_compute_transfer_gate_census().report_summary();
    runtime_compute_authority_census().report_summary();
}

bool flush_live_compute_pipeline_cache(std::chrono::milliseconds lock_budget) {
    VulkanComputeContext* context = g_live_compute_context.load(std::memory_order_acquire);
    return context && context->persist_pipeline_cache(lock_budget);
}

LiveComputePipelineCacheStatus live_compute_pipeline_cache_status() {
    LiveComputePipelineCacheStatus status;
    const VulkanComputeContext* context =
        g_live_compute_context.load(std::memory_order_acquire);
    if (!context) return status;
    status.context_live = true;
    status.persistence_configured = !context->pipeline_cache_file.path.empty();
    status.loaded_bytes = context->pipeline_cache_loaded_bytes;
    return status;
}

bool import_live_compute_storage_image(const prosper::gpu::ShaderResource& sampled_resource,
                                       uint64_t guest_bytes,
                                       LiveComputeImageImport& import) {
    import = {};
    static const std::vector<uint64_t> borrow_trace_targets = [] {
        std::vector<uint64_t> addresses;
        const char* spec = std::getenv("PROSPER_COMPUTE_BORROW_TARGET");
        if (!spec || !*spec) return addresses;
        if (!prosper::gpu::parse_hex_watch_list(spec, addresses)) {
            std::fprintf(stderr,
                         "[compute-borrow-target] malformed selector: expected nonzero "
                         "0x-prefixed addresses; trace is NOT armed\n");
            addresses.clear();
        } else {
            std::fprintf(stderr, "[compute-borrow-target] tracing %zu address(es)\n",
                         addresses.size());
        }
        return addresses;
    }();
    const bool trace_borrow = !borrow_trace_targets.empty() &&
        std::find(borrow_trace_targets.begin(), borrow_trace_targets.end(),
                  sampled_resource.gpu_addr) != borrow_trace_targets.end();
    VulkanComputeContext* context = g_live_compute_context.load(std::memory_order_acquire);
    const bool ordinary_shape =
        ((sampled_resource.img_dim == 1 || sampled_resource.img_dim == 5) &&
         sampled_resource.depth == 1) ||
        (sampled_resource.img_dim == 2 && sampled_resource.depth != 0);
    // A compute U# writes GTA V's six R16_UINT shadow faces through DIM=2D_ARRAY, while the later
    // graphics T# names the byte-identical allocation as DIM=CUBE. Graphics lowers cube sampling to
    // a vertical 2D stack, so this is an explicit shape alias rather than a generic relaxed key.
    const bool cube_array_alias = sampled_resource.img_dim == 3 &&
        sampled_resource.depth == 6 &&
        (sampled_resource.format == prosper::gpu::DataFormat::Uint16 ||
         sampled_resource.format == prosper::gpu::DataFormat::Unorm16 ||
         sampled_resource.format == prosper::gpu::DataFormat::Float16) &&
        (sampled_resource.num_components ? sampled_resource.num_components : 1u) == 1u &&
        sampled_resource.layer_stride_bytes != 0;
    const uint32_t components = sampled_resource.num_components
        ? sampled_resource.num_components : 1u;
    // Hoisted above the precondition so the classifier below sees every term at once. It is a pure
    // switch over the guest format enum and is safe with a null context.
    const VkFormat sampled_native_format =
        native_storage_vk_format(sampled_resource.format, components);
    // #3307: one classifier instead of one `||` chain, so a decline names the term that declined.
    // `classify_compute_image_import(...) == None` is exactly the negation of the chain this
    // replaced; `test_compute_image_borrow_census` asserts that over the complete boolean product,
    // because the failure this guards against is a term silently dropped in the rewrite.
    prosper::frontend::ComputeImageImportInputs gates;
    gates.have_context = context && context->device;
    gates.have_gpu_addr = sampled_resource.gpu_addr != 0;
    gates.texture_class = sampled_resource.cls == prosper::gpu::ResourceClass::Texture;
    gates.host_data = sampled_resource.host_data != nullptr;
    gates.guest_bytes_in_range = guest_bytes != 0 && guest_bytes <= UINT32_MAX;
    gates.shape_supported = ordinary_shape || cube_array_alias;
    gates.single_mip_level = sampled_resource.declared_mip_levels == 1;
    gates.in_mip_tail = sampled_resource.in_mip_tail;
    gates.srgb = sampled_resource.srgb;
    gates.depth_compare = sampled_resource.depth_compare && !cube_array_alias;
    gates.native_format_defined = sampled_native_format != VK_FORMAT_UNDEFINED;
    const prosper::frontend::ComputeImageImportDecline decline =
        prosper::frontend::classify_compute_image_import(gates);
    g_image_borrow_census.record_import(decline);
    if (trace_borrow && decline != prosper::frontend::ComputeImageImportDecline::None)
        std::fprintf(stderr,
                     "[compute-borrow-target] addr=0x%llx bytes=%llu decline=%s\n",
                     (unsigned long long)sampled_resource.gpu_addr,
                     (unsigned long long)guest_bytes,
                     prosper::frontend::compute_image_import_decline_name(decline));
    if (decline != prosper::frontend::ComputeImageImportDecline::None) return false;
    prosper::gpu::ShaderResource storage_identity = sampled_resource;
    if (cube_array_alias) storage_identity.img_dim = 5u; // exact producer DIM=2D_ARRAY identity
    ComputeImageCacheKey key = storage_image_cache_key(
        storage_identity, static_cast<uint32_t>(guest_bytes), sampled_native_format);
    VkImage image = VK_NULL_HANDLE;
    uint64_t producer_command_order = 0;
    prosper::frontend::ComputeImageBorrowObservation observation;
    bool borrowed = context->borrow_cached_image_for_graphics(
        key, sampled_resource, image, producer_command_order, &observation, /*scan_near_miss=*/true);
    // The exact key's near-miss result is kept here and recorded once the import's fate is known.
    // Only the EXACT key is scanned: the alias retry below rewrites `format` and `vk_format` by
    // construction, so its mask would name those two on every miss whether or not they are the
    // reason -- and the obvious response to that mask is to normalise the two fields the alias
    // comment immediately below forbids normalising. #3307 review.
    const prosper::frontend::ComputeImageBorrowObservation exact_key_observation = observation;
    // GTA V writes several full-resolution transition surfaces through integer storage images, then
    // samples the same bits through normalized, Float32, or packed R11 graphics views. The geometry
    // and allocation are identical; only the view's numeric interpretation differs. Retry the exact
    // producer identity, whose image was created mutable, while returning the consumer format for
    // its VkImageView. Do not generalize this to signed, sRGB, component-count, or size aliases.
    const bool normalized_uint8_alias =
        sampled_resource.format == prosper::gpu::DataFormat::Unorm8 &&
        (components == 1 || components == 4);
    const bool normalized_uint16_alias =
        sampled_resource.format == prosper::gpu::DataFormat::Unorm16 && components == 1;
    const bool float16_uint16_alias =
        sampled_resource.format == prosper::gpu::DataFormat::Float16 &&
        (components == 1 || components == 2 || components == 4);
    const bool float32_uint32_alias =
        sampled_resource.format == prosper::gpu::DataFormat::Float32 && components == 1;
    const bool packed_r11_uint32_alias =
        sampled_resource.format == prosper::gpu::DataFormat::Float10_11_11 && components == 3;
    const bool packed_r10_uint32_alias =
        sampled_resource.format == prosper::gpu::DataFormat::Unorm2_10_10_10 && components == 4;
    // The metadata proof uses the original consumer for every producer alias. A failed proof
    // cannot be rescued by changing the producer key; preserve its reason instead of reporting
    // a later alias lookup miss as though metadata had passed.
    if (!borrowed && observation.outcome != ComputeImageBorrowOutcome::MetadataUnproven &&
        (normalized_uint8_alias || normalized_uint16_alias ||
                      float16_uint16_alias ||
                      float32_uint32_alias || packed_r11_uint32_alias ||
                      packed_r10_uint32_alias)) {
        if (normalized_uint8_alias)
            storage_identity.format = prosper::gpu::DataFormat::Uint8;
        else if (normalized_uint16_alias || float16_uint16_alias)
            storage_identity.format = prosper::gpu::DataFormat::Uint16;
        else if (float32_uint32_alias || packed_r10_uint32_alias)
            storage_identity.format = prosper::gpu::DataFormat::Uint32;
        // Packed R11/R10 retain guest format identity or alias to exact storage VkFormat R32_UINT.
        const VkFormat producer_format = native_storage_vk_format(
            float32_uint32_alias || packed_r11_uint32_alias || packed_r10_uint32_alias
                ? prosper::gpu::DataFormat::Uint32 : storage_identity.format,
            float32_uint32_alias || packed_r11_uint32_alias || packed_r10_uint32_alias
                ? 1u : components);
        key = storage_image_cache_key(
            storage_identity, static_cast<uint32_t>(guest_bytes), producer_format);
        // A fresh observation: the OUTCOME must describe the attempt that actually decided the
        // import. The near-miss scan is deliberately not requested for this key -- see above.
        observation = {};
        g_image_borrow_census.record_alias_retry();
        borrowed = context->borrow_cached_image_for_graphics(
            key, sampled_resource, image, producer_command_order, &observation, /*scan_near_miss=*/false);
    }
    g_image_borrow_census.record_outcome(observation, guest_bytes);
    if (trace_borrow)
        std::fprintf(stderr,
                     "[compute-borrow-target] addr=0x%llx bytes=%llu exact=%s final=%s "
                     "borrowed=%u journal=%u submit-query=%u watch=%u watch-query=%u\n",
                     (unsigned long long)sampled_resource.gpu_addr,
                     (unsigned long long)guest_bytes,
                     prosper::frontend::compute_image_borrow_outcome_name(
                         exact_key_observation.outcome),
                     prosper::frontend::compute_image_borrow_outcome_name(observation.outcome),
                     borrowed ? 1u : 0u, observation.journal_armed ? 1u : 0u,
                     observation.submit_query, observation.watch_present ? 1u : 0u,
                     observation.watch_query);
    // Recorded after the retry, because whether the alias RESCUED this lookup decides whether its
    // fields belong in the census's field list at all. A rescued scan's mask necessarily names
    // `format` and `vk_format` -- that is the difference the retry exists to bridge -- so counting
    // its fields would flood the list with the alias working as designed. Counted, not accumulated.
    if (exact_key_observation.no_entry_scanned)
        g_image_borrow_census.record_no_entry_scan(
            exact_key_observation.no_entry_same_addr,
            exact_key_observation.no_entry_field_diff_mask,
            /*rescued_by_alias=*/borrowed);
    if (!borrowed) return false;
    try {
        auto lease = std::make_shared<BorrowedComputeImageLease>();
        lease->context = context;
        lease->key = key;
        import.width = sampled_resource.width;
        import.height = sampled_resource.height;
        import.depth = sampled_resource.depth;
        import.vertical_stack_layers = cube_array_alias ? sampled_resource.depth : 0u;
        import.producer_command_order = producer_command_order;
        import.native_format = static_cast<uint32_t>(sampled_native_format);
        import.layout = static_cast<uint32_t>(VK_IMAGE_LAYOUT_GENERAL);
        import.image = static_cast<void*>(image);
        import.device = static_cast<void*>(context->device);
        import.lease = std::move(lease);
    } catch (...) {
        context->release_cached_image(key);
        g_image_borrow_census.record_lease_failure();
        import = {};
        return false;
    }
    return import.valid();
}

// #3307. Running totals of why a graphics sampled descriptor did or did not borrow the device image
// a compute dispatch had just produced, and -- from the producer side -- why an image was or was
// not published for borrowing at all. Always collected (per import, not per byte);
// PROSPER_COMPUTE_BORROW_CENSUS additionally prints them every 256 submits and at exit, and enables
// the O(cache) near-miss key scan that turns a lookup miss into a named field difference.
ComputeImageBorrowCensusSnapshot live_compute_image_borrow_census() {
    return g_image_borrow_census.snapshot();
}

// The renderer's own post-import check (format, extent, device) can reject an image the borrow
// handed over. That verdict is invisible from inside the compute backend, and a borrow that hits
// and is then discarded costs exactly as much as one that missed -- so the renderer reports it here
// rather than the two halves each believing the boundary worked.
void live_compute_record_image_borrow_renderer_verdict(bool accepted) {
    g_image_borrow_census.record_renderer_verdict(accepted);
}

uint64_t live_compute_buffer_gpu_result_skips() {
    return g_buffer_gpu_result_skips.load(std::memory_order_relaxed);
}

WriteWatchCensusSnapshot live_compute_write_watch_census() {
    return g_write_watch_census.snapshot();
}

LiveComputeStorageImageDevice live_compute_storage_image_device() {
    return mutable_storage_image_device();
}

std::array<uint32_t, 3> live_compute_workgroup_count_limits_for_test() {
    const auto* context = g_live_compute_context.load(std::memory_order_acquire);
    return context ? context->max_compute_workgroup_count : std::array<uint32_t, 3>{};
}

uint64_t live_compute_sampled_image_upload_skips() {
    return g_sampled_image_upload_skips.load(std::memory_order_relaxed);
}

namespace {
// Whoever numbers work for the renderer has to work on its queue.
VulkanComputeContext* numbering_context() {
    auto* context = g_live_compute_context.load(std::memory_order_acquire);
    return context && context->borrowed && !context->device_lost && !context->completion_unproven &&
                   context->prepare_completion_word()
               ? context
               : nullptr;
}
}   // namespace

bool gpu_reaches_guest_memory_for_test(uint64_t addr, uint64_t bytes) {
    auto* context = numbering_context();
    return context && context->guest_memory.window(addr, bytes);
}

bool gpu_copies_guest_memory_for_test(uint64_t addr, uint64_t bytes) {
    auto* context = g_live_compute_context.load(std::memory_order_acquire);
    return context && context->guest_memory.copies_only() &&
           context->guest_memory.copy_window(addr, bytes);
}

uint32_t record_gpu_completion_number(VkCommandBuffer command) {
    auto* context = numbering_context();
    return context ? context->record_completion_number(command) : 0;
}

void gpu_completion_number_failed(uint32_t number) {
    auto* context = g_live_compute_context.load(std::memory_order_acquire);
    if (!context || !context->completion_word) return;
    context->retire_chained(true);
    prosper::host::gpu_work_never_ran(*context->completion_word, number);
}

bool store_image_in_guest_memory(VkImage image, VkImageLayout layout, uint64_t addr, uint64_t bytes,
                                 std::span<const VkBufferImageCopy> texels) {
    auto* context = numbering_context();
    if (!context || texels.empty() || !context->prepare_dispatch_commands()) return false;
    VulkanComputeContext& ctx = *context;
    const auto window = ctx.guest_memory.window(addr, bytes);
    if (!window) return false;
    std::vector<VkBufferImageCopy> copies(texels.begin(), texels.end());
    for (VkBufferImageCopy& copy : copies) copy.bufferOffset += window.offset;

    const VkCommandBuffer command = ctx.command_buffer;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(command, &begin) != VK_SUCCESS) return false;
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.oldLayout = layout;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    // An earlier store into the same guest memory comes first, too.
    VkMemoryBarrier stores{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    stores.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    stores.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &stores, 0, nullptr, 1, &barrier);
    vkCmdCopyImageToBuffer(command, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, window.buffer,
                           static_cast<uint32_t>(copies.size()), copies.data());
    barrier.srcAccessMask = 0;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.newLayout = layout;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1,
                         &barrier);
    const uint32_t number = ctx.record_completion_number(command);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    prosper::GpuSubmitRegion submit_gate;
    bool submitted = vkEndCommandBuffer(command) == VK_SUCCESS && submit_gate.admitted();
    if (submitted) {
        const prosper::gpu::SharedQueueLock lock;
        prosper::host::note_gpu_work_submitted(number);
        submitted = lock.submit(ctx.queue, 1, &submit, ctx.dispatch_fence) == VK_SUCCESS;
    }
    if (!submitted) {
        gpu_completion_number_failed(number);
        return false;
    }
    const bool readers_wait =
        prosper::host::add_pending_gpu_write_in_all_views(addr, bytes, number);
    ctx.chained.push_back({ctx.hand_over_objects(), std::make_shared<DispatchOwned>(ctx, nullptr),
                           number, false, 0, 0, 0});
    if (!readers_wait) ctx.retire_chained(true);
    return true;
}

void retire_chained_live_compute() {
    if (auto* context = g_live_compute_context.load(std::memory_order_acquire))
        context->retire_chained(true);
}

uint64_t live_compute_chained_dispatches() {
    return compute_wait_census().chained.load(std::memory_order_relaxed);
}

void set_live_compute_chain_on_own_device_for_test(bool enabled) {
    g_chain_on_own_device_for_test.store(enabled, std::memory_order_relaxed);
}

uint64_t live_compute_in_place_buffers() {
    return g_in_place_buffers.load(std::memory_order_relaxed);
}
uint64_t live_compute_storage_transfer_seeds() {
    return g_compute_storage_transfer_seeds.load(std::memory_order_relaxed);
}

uint64_t live_compute_dcc_post_writeback_promotions() {
    return g_dcc_post_writeback_promotions.load(std::memory_order_relaxed);
}

uint64_t live_compute_dcc_forced_seed_allocation_reuses() {
    return g_dcc_forced_seed_allocation_reuses.load(std::memory_order_relaxed);
}

uint64_t live_compute_direct_storage_detile_bytes() {
    return storage_materialize_counters().direct_b.load();
}

uint64_t live_compute_dcc_post_writeback_replacements() {
    return g_dcc_post_writeback_replacements.load(std::memory_order_relaxed);
}

bool live_compute_native_storage_3d_supported(prosper::gpu::DataFormat format,
                                              uint32_t components,
                                              uint32_t width, uint32_t height,
                                              uint32_t depth) {
    VulkanComputeContext* context = g_live_compute_context.load(std::memory_order_acquire);
    if (!context || !context->physical) return false;
    const VkFormat native_format = native_storage_vk_format(format, components);
    return native_storage_image_create_supported(
        context->physical, native_format, VK_IMAGE_TYPE_3D,
        width, height, depth, 1u);
}

uint64_t live_compute_cached_fill_dispatches() {
    return g_cached_fill_dispatches.load(std::memory_order_relaxed);
}

uint64_t live_compute_cpu_fill_dispatches() {
    return g_cpu_fill_dispatches.load(std::memory_order_relaxed);
}

uint64_t live_compute_storage_result_snapshot_bytes() {
    const VulkanComputeContext* context = g_live_compute_context.load(std::memory_order_acquire);
    return context ? context->storage_result_snapshot_bytes : 0;
}

uint64_t live_compute_image_result_snapshot_bytes() {
    const VulkanComputeContext* context = g_live_compute_context.load(std::memory_order_acquire);
    return context ? context->image_result_snapshot_bytes : 0;
}

void live_compute_fail_next_buffer_readback_for_test() {
    g_fail_next_buffer_readback_for_test.store(true, std::memory_order_release);
}

void live_compute_fail_next_indirect_readback_for_test() {
    g_fail_next_indirect_readback_for_test.store(true, std::memory_order_release);
}

bool live_compute_indirect_readback_fault_pending_for_test() {
    return g_fail_next_indirect_readback_for_test.load(std::memory_order_acquire);
}

void live_compute_set_image_readback_observer_for_test(
    std::function<void(uint32_t, const uint8_t*, size_t)> observer) {
    g_image_readback_observer_for_test = std::move(observer);
}

void live_compute_set_before_image_publish_observer_for_test(
    std::function<void()> observer) {
    g_before_image_publish_observer_for_test = std::move(observer);
}

void live_compute_fail_next_storage_readback_for_test() {
    g_fail_next_storage_readback_for_test.store(true, std::memory_order_release);
}

LiveComputeRttDestinationMirrorCounters live_compute_rtt_destination_mirror_counters() {
    return rtt_destination_census().snapshot();
}

void live_compute_leave_next_dcc_metadata_compressed_for_test() {
    g_leave_next_dcc_metadata_compressed_for_test.store(
        true, std::memory_order_release);
}

void live_compute_disable_next_dcc_allocation_reuse_for_test() {
    g_disable_next_dcc_allocation_reuse_for_test.store(
        true, std::memory_order_release);
}

void live_compute_limit_next_image_replacement_for_test() {
    g_limit_next_image_replacement_for_test.store(
        true, std::memory_order_release);
}

void live_compute_zero_next_cold_storage_snapshot_minimum_for_test() {
    g_zero_next_cold_storage_snapshot_minimum_for_test.store(
        true, std::memory_order_release);
}

void live_compute_force_next_image_result_host_fallback_for_test() {
    g_force_next_image_result_host_fallback_for_test.store(true, std::memory_order_release);
}

void live_compute_fail_next_image_result_buffer_retain_for_test() {
    g_fail_next_image_result_buffer_retain_for_test.store(true, std::memory_order_release);
}

void live_compute_fail_next_retile_memory_for_test(bool mapping, bool device_lost) {
    (mapping ? g_next_retile_mapping_for_test : g_next_retile_allocation_for_test).store(
        device_lost ? VK_ERROR_DEVICE_LOST : mapping ? VK_ERROR_MEMORY_MAP_FAILED :
        VK_ERROR_OUT_OF_DEVICE_MEMORY, std::memory_order_release);
}

bool live_compute_retile_memory_fault_pending_for_test() {
    return g_next_retile_mapping_for_test.load(std::memory_order_acquire) != VK_SUCCESS ||
           g_next_retile_allocation_for_test.load(std::memory_order_acquire) != VK_SUCCESS;
}

void live_compute_force_next_queue_submit_device_lost_for_test() {
    live_compute_force_next_queue_submit_result_for_test(VK_ERROR_DEVICE_LOST);
}

void live_compute_force_next_queue_submit_result_for_test(int result) {
    g_forced_queue_submit_result_for_test.store(result, std::memory_order_release);
}

int live_compute_timestamp_support_for_test() {
    auto* context = g_live_compute_context.load(std::memory_order_acquire);
    if (!context || !context->timestamp_properties_observed) return -1;
    return context->timestamp_valid_bits != 0 && context->timestamp_period_ns > 0 ? 1 : 0;
}

void* live_compute_physical_device_for_test() {
    auto* context = g_live_compute_context.load(std::memory_order_acquire);
    return context ? context->physical : VK_NULL_HANDLE;
}

uint64_t live_compute_queue_submit_attempts() {
    return g_live_compute_queue_submit_attempts.load(std::memory_order_relaxed);
}

// TripBoundWitnessScope lives in trip_bound_witness.hpp so its save/restore contract can be
// exercised by a regression test rather than only by a routed run.

// Wall time spent executing compute items, against wall time overall.
//
// This exists because the two instruments that already measure the render path DISAGREE about how
// much of a run it accounts for, and the gap is this function. On a windowed Astro Bot run the
// per-submit report gives backend=35.30 of total=35.36 ms -- about 58% of wall -- while the
// pass-cost census puts time inside render_draw_pass_rgba at 8.5%. Both are right: roughly half
// the run is in backend code that is not drawing, and compute-item execution is the candidate.
// Nothing measured it, so the share was inferred from profile leaves (parallel_compute_texels,
// half_to_float, the retile binds) rather than counted. This counts it.
//
// Reports wall time and call count at end of run, on by default, silent when no item ever ran.
// `PROSPER_NO_COMPUTE_ITEMS_CENSUS=1` silences it.
namespace {
struct ComputeItemsCensus {
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> items{0};
    std::atomic<uint64_t> nanoseconds{0};
    std::atomic<uint64_t> first_ns{0};
    std::atomic<uint64_t> last_ns{0};
};
ComputeItemsCensus& compute_items_census() {
    static ComputeItemsCensus census;
    static const bool once = [] {
        prosper::diagnostics::register_census("PROSPER_NO_COMPUTE_ITEMS_CENSUS", [] {
            auto& c = compute_items_census();
            const uint64_t calls = c.calls.load(std::memory_order_relaxed);
            if (!calls) return false;
            const uint64_t first = c.first_ns.load(std::memory_order_relaxed);
            const uint64_t last = c.last_ns.load(std::memory_order_relaxed);
            const double busy_ms = c.nanoseconds.load(std::memory_order_relaxed) / 1e6;
            const double span_ms = last > first ? (last - first) / 1e6 : 0.0;
            std::fprintf(stderr,
                         "[compute-items] RUN TOTAL calls=%llu items=%llu in-compute=%.1fms "
                         "span=%.1fms (%.1f%% of span) mean=%.3fms/call\n",
                         static_cast<unsigned long long>(calls),
                         static_cast<unsigned long long>(c.items.load(std::memory_order_relaxed)),
                         busy_ms, span_ms, span_ms > 0 ? 100.0 * busy_ms / span_ms : 0.0,
                         busy_ms / static_cast<double>(calls));
            std::fflush(stderr);
            return true;
        });
        return true;
    }();
    (void)once;
    return census;
}
uint64_t compute_items_now_ns() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}
// Reports on every exit, including the fail-closed returns below.
struct ComputeItemsScope {
    uint64_t start = compute_items_now_ns();
    size_t count = 0;
    explicit ComputeItemsScope(size_t n) : count(n) {}
    ~ComputeItemsScope() {
        auto& c = compute_items_census();
        const uint64_t end = compute_items_now_ns();
        c.calls.fetch_add(1, std::memory_order_relaxed);
        c.items.fetch_add(count, std::memory_order_relaxed);
        c.nanoseconds.fetch_add(end - start, std::memory_order_relaxed);
        uint64_t expected = 0;
        c.first_ns.compare_exchange_strong(expected, start, std::memory_order_relaxed);
        c.last_ns.store(end, std::memory_order_relaxed);
    }
};
}  // namespace

bool execute_live_compute_items(const std::vector<prosper::gpu::ComputeItem>& items) {
    const prosper::gpu::GraphicsExecutionActivity execution;
    const auto stage = prosper::diagnostics::perf::SubmitStageScope::within(
        prosper::diagnostics::perf::SubmitStage::Dispatch);
    const ComputeItemsScope compute_items_scope(items.size());
    const prosper::host::GpuResultReaderScope result_reader(
        prosper::host::GpuResultReader::Compute);
    const prosper::gpu::TileCensusScope tile_census_scope("compute");
    auto fail_closed_items = [&]() {
        for (const auto& item : items)
            prosper::gpu::notify_compute_authority_boundary({
                prosper::gpu::ComputeAuthorityBoundaryKind::Compute,
                item.submit_no, item.command_order, 0, 0, false});
        return false;
    };
    // Keep the Vulkan device alive across dispatch spans. Constructing an instance, device, and queue for
    // every callback cost roughly 25 ms/frame on the native Windows frontend before any kernel work ran.
    // Function-local static initialization is thread-safe; AGC submit execution serializes subsequent use.
    //
    // The context is heap-allocated and torn down from a std::atexit handler registered AFTER
    // vkCreateInstance rather than from a static destructor, because ~VulkanComputeContext() calls
    // into Vulkan (#1704). Destructors of objects with static storage duration and atexit handlers
    // run in one list, in reverse order of registration ([basic.start.term]/3): a static object
    // constructed here would be registered BEFORE vkCreateInstance dlopens any enabled layer, so it
    // would be destroyed AFTER that layer's own statics, and the first vkDestroyBuffer would then
    // dereference the layer's freed dispatch map. That is a deterministic SIGSEGV at exit under
    // VK_LAYER_KHRONOS_validation (reproduced on layers 1.4.341, inside vvl::dispatch::GetData), and
    // the same hazard applies to any implicit layer a user has enabled — MangoHud, vkBasalt, an
    // overlay. Registering the teardown once the instance exists puts it ahead of the layer's in
    // that same reverse-order list.
    //
    // Three things this deliberately does NOT claim:
    //  * The guarantee covers layer state initialized up to and including init(). A layer static
    //    first constructed later — at a first vkCmdDispatch, say — would register after this handler
    //    and be destroyed before it. For VVL the dispatch map is built during instance/device
    //    creation, so that is theoretical, but it is where the argument stops.
    //  * Only statics constructed between the old registration point (completion of this object's
    //    constructor) and the new one (return from init()) change position relative to compute
    //    teardown — in practice the loader, the ICD and any layer. g_rtt, the executor caches and
    //    the renderer context keep exactly the order they had, which is why nothing observable
    //    outside teardown can move.
    //  * Not tearing down at all — what render_vk_ctx() deliberately does for the sibling device —
    //    would also remove the hazard, and is NOT what this does. Teardown is kept because it
    //    releases this context's own pipelines, pools, images and memory on a device that outlives
    //    it, which a deliberate leak would not. It additionally lets a layer report objects still
    //    outstanding at vkDestroyDevice/vkDestroyInstance, but ONLY on the private-device path:
    //    when the device is borrowed the destructor returns at `if (borrowed) return;` before
    //    either call, so that particular benefit does not apply to the live-renderer path.
    static VulkanComputeContext* context_ptr = new VulkanComputeContext();
    static const bool context_ready = [] {
        const bool ok = context_ptr->init();
        if (ok)
            prosper::gpu::idle_compute_memory_release().store(
                [](VkDevice device) -> size_t {
                    VulkanComputeContext* const context =
                        g_live_compute_context.load(std::memory_order_acquire);
                    // On a GPU without memory of its own, everything idle is in the way.
                    return !context || context->device != device ? 0
                           : compute_memory_is_discrete()
                               ? context->release_idle_memory(IdleComputeMemory::Place::Card)
                               : context->release_available_memory();
                },
                std::memory_order_release);
        // Registered even when init() failed: partially constructed Vulkan state still has to be
        // released while the loader is alive. If std::atexit itself fails there is nothing useful
        // to do but say so — the context then simply outlives the process, as RenderVkCtx does.
        if (std::atexit([] {
                VulkanComputeContext* doomed = context_ptr;
                context_ptr = nullptr;
                prosper::gpu::idle_compute_memory_release().store(nullptr,
                                                                  std::memory_order_release);
                g_live_compute_context.store(nullptr, std::memory_order_release);
                // Returning early from ~VulkanComputeContext would still destroy all of its member
                // caches after the destructor body. When a lost-device submission has no completion
                // proof, retain the object itself so no GPU-facing member ownership is released.
                if (doomed && !doomed->completion_unproven) delete doomed;
            }) != 0) {
            std::fprintf(stderr, "[compute] std::atexit refused the Vulkan teardown handler — "
                                 "the compute device will not be destroyed at exit\n");
        }
        return ok;
    }();
    if (!context_ready) {
        std::fprintf(stderr, "[compute] Vulkan initialization failed\n");
        return fail_closed_items();
    }
    // The teardown handler nulls context_ptr, so a dispatch submitted from another thread once
    // exit() has begun must decline instead of dereferencing it. Read once: the handler writes this
    // pointer without synchronization, and the narrow race it leaves (teardown landing between this
    // load and the first Vulkan call below) is not closable cheaply — but declining loudly in the
    // common case is strictly better than the old static, which left destroyed-but-addressable
    // memory here and simply used it.
    VulkanComputeContext* const live_context = context_ptr;
    if (!live_context) {
        static std::once_flag teardown_logged;
        std::call_once(teardown_logged, [] {
            std::fprintf(stderr, "[compute] dispatch after Vulkan teardown — declining\n");
        });
        return fail_closed_items();
    }
    VulkanComputeContext& context = *live_context;
    g_live_compute_context.store(&context, std::memory_order_release);
    if (context.device_lost) return fail_closed_items();
    prosper::host::release_finished_guest_results();
    const bool perf_capture_timing =
        prosper::perf::interactive_performance_capture().detailed_timing_active();
    const bool timing_log_enabled = PROSPER_ENV_ON_PER_SUBMIT("PROSPER_RENDER_TIMING");
    const prosper::frontend::PerformanceTimingMode timing_mode =
        prosper::frontend::performance_timing_mode(timing_log_enabled, perf_capture_timing);
    const bool timing_enabled = timing_mode.measure;
    const auto timing_start = timing_enabled
        ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    g_perf_compute_gpu_timestamp_samples = 0;
    g_perf_compute_gpu_device_ms = 0.0;
    g_perf_compute_gpu_shader_ms = 0.0;
    g_perf_compute_gpu_pre_ms = 0.0;
    g_perf_compute_gpu_storage_copy_ms = 0.0;
    g_perf_compute_gpu_image_transfer_ms = 0.0;
    g_perf_compute_gpu_retile_ms = 0.0;
    g_perf_compute_gpu_compare_ms = 0.0;
    g_perf_compute_gpu_restore_ms = 0.0;
    g_perf_compute_setup_ms = 0.0;
    g_perf_compute_pipeline_ms = 0.0;
    g_perf_compute_dispatch_wait_ms = 0.0;
    g_perf_compute_writeback_ms = 0.0;
    g_perf_compute_cleanup_ms = 0.0;
    context.begin_write_watch_promotions();
    context.report_image_borrow_census_periodically();
    context.report_gpu_retile_census_periodically();
    // Dispatches are independent PM4-order operations: one item failing (e.g. an image shape the
    // backend can't bind yet, #590) must not abort the rest of the batch — that would regress
    // dispatches that executed before image bindings existed. Run all; report all-succeeded.
    bool all_ok = true;
    RuntimeComputeAuthorityCensus& authority_census =
        runtime_compute_authority_census();
    const bool authority_requested = authority_census.requested();
    for (const auto& item : items) {
        // At most this many dispatches are ahead of the one that is recorded.
        constexpr size_t kMostChained = 16;
        context.retire_chained(true, kMostChained);
        if (context.device_lost) {
            all_ok = false;
            break;
        }
        KnownFillProof known_fill;
        if (const std::optional<bool> cpu_result = execute_cpu_fast_path(item, &known_fill)) {
            if (authority_requested) {
                const uint64_t program_hash = prosper::gpu::gpu_capture_hash(
                    reinterpret_cast<const uint8_t*>(item.spirv.data()),
                    item.spirv.size() * sizeof(uint32_t));
                (void)authority_census.observe_program(item, program_hash);
            }
            all_ok &= *cpu_result;
        } else {
            // Scope saves the guest's dwords, seeds ours, and restores on the way out, so the
            // buffer is byte-identical afterwards for whatever dispatch uses GDS next. It no-ops
            // entirely unless a witness was actually EMITTED for this program.
            bool item_ok = false;
            {
                prosper::frontend::TripBoundWitnessScope witness(item);
                item_ok = execute_item(context, item, known_fill.resource ? &known_fill : nullptr);
                witness.report(item);
            }
            all_ok &= item_ok;
            if (!item_ok)
                prosper::gpu::notify_compute_authority_boundary({
                    prosper::gpu::ComputeAuthorityBoundaryKind::Compute,
                    item.submit_no, item.command_order, 0, 0, false});
        }
        if (context.device_lost) break;
    }
    if (timing_enabled) {
        const double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - timing_start).count();
        if (perf_capture_timing) {
            prosper::perf::ComputeTimingRecord record;
            record.dispatches = items.size();
            for (const auto& item : items) {
                const auto same_shape = [&](const auto& shape) {
                    return shape.groups_x == item.launch.groups_x &&
                        shape.groups_y == item.launch.groups_y &&
                        shape.groups_z == item.launch.groups_z &&
                        shape.local_x == item.launch.local_x &&
                        shape.local_y == item.launch.local_y &&
                        shape.local_z == item.launch.local_z &&
                        shape.indirect == item.indirect_dispatch;
                };
                const auto found = std::find_if(record.dispatch_shapes.begin(),
                                                record.dispatch_shapes.end(), same_shape);
                if (found != record.dispatch_shapes.end()) {
                    ++found->dispatches;
                } else if (record.dispatch_shapes.size() <
                           prosper::perf::ComputeTimingRecord::kMaxDispatchShapes) {
                    record.dispatch_shapes.push_back({
                        item.launch.groups_x, item.launch.groups_y, item.launch.groups_z,
                        item.launch.local_x, item.launch.local_y, item.launch.local_z,
                        1, item.indirect_dispatch});
                } else {
                    ++record.dispatch_shape_overflow;
                }
            }
            record.cpu_fast_total = g_cpu_fill_dispatches.load(std::memory_order_relaxed);
            if (!items.empty() && items.front().code_addr && !items.front().spirv.empty()) {
                const auto& first = items.front();
                const bool homogeneous = std::all_of(
                    items.begin() + 1, items.end(), [&](const auto& item) {
                        return item.code_addr == first.code_addr && item.spirv == first.spirv;
                    });
                if (homogeneous) {
                    record.program_addr = first.code_addr;
                    record.program_hash = prosper::gpu::gpu_capture_hash(
                        reinterpret_cast<const uint8_t*>(first.spirv.data()),
                        first.spirv.size() * sizeof(uint32_t));
                }
            }
            record.total_ms = elapsed;
            record.gpu_timestamp_samples = g_perf_compute_gpu_timestamp_samples;
            record.gpu_device_ms = g_perf_compute_gpu_device_ms;
            record.gpu_shader_ms = g_perf_compute_gpu_shader_ms;
            record.gpu_pre_ms = g_perf_compute_gpu_pre_ms;
            record.gpu_storage_copy_ms = g_perf_compute_gpu_storage_copy_ms;
            record.gpu_image_transfer_ms = g_perf_compute_gpu_image_transfer_ms;
            record.gpu_retile_ms = g_perf_compute_gpu_retile_ms;
            record.gpu_compare_ms = g_perf_compute_gpu_compare_ms;
            record.gpu_restore_ms = g_perf_compute_gpu_restore_ms;
            record.setup_ms = g_perf_compute_setup_ms;
            record.pipeline_ms = g_perf_compute_pipeline_ms;
            record.dispatch_wait_ms = g_perf_compute_dispatch_wait_ms;
            record.writeback_ms = g_perf_compute_writeback_ms;
            record.cleanup_ms = g_perf_compute_cleanup_ms;
            prosper::perf::interactive_performance_capture().record_compute(record);
        }
        if (timing_mode.log) {
            struct TimingTotals { uint64_t calls = 0, dispatches = 0; double milliseconds = 0; };
            static TimingTotals totals;
            static TimingTotals window;
            auto accumulate = [&](TimingTotals& timing) {
                timing.calls++;
                timing.dispatches += items.size();
                timing.milliseconds += elapsed;
            };
            accumulate(totals);
            accumulate(window);
            if (totals.calls % 25 == 0) {
                std::fprintf(stderr,
                    "[render-timing] compute calls=%llu dispatches=%llu avg_ms=%.2f\n",
                    (unsigned long long)totals.calls,
                    (unsigned long long)totals.dispatches,
                    totals.milliseconds / static_cast<double>(totals.calls));
                std::fprintf(stderr,
                    "[render-timing] compute_cpu_fast fills=%llu\n",
                    (unsigned long long)g_cpu_fill_dispatches.load(
                        std::memory_order_relaxed));
                std::fprintf(stderr,
                    "[render-timing] compute_retile recorded=%llu fused_compare_recorded=%llu\n",
                    (unsigned long long)gpu_retile_recordings().load(std::memory_order_relaxed),
                    (unsigned long long)gpu_retile_compare_recordings().load(std::memory_order_relaxed));
                const ComputeMemoryPoolStats pool = context.memory_pool_stats();
                std::fprintf(stderr,
                             "[render-timing] compute_memory_pool hits=%llu misses=%llu cached=%zu "
                             "card %.1f MiB host %.1f MiB discarded=%llu\n",
                             (unsigned long long)pool.hits, (unsigned long long)pool.misses,
                             pool.cached_allocations,
                             static_cast<double>(pool.card_bytes) / (1024.0 * 1024.0),
                             static_cast<double>(pool.host_bytes) / (1024.0 * 1024.0),
                             (unsigned long long)pool.discarded);
                std::fprintf(stderr,
                    "[render-timing] compute_image_source snapshots=%llu %.1f MiB "
                    "storage_results=%llu %.1f MiB result_fallbacks=%llu %.1f MiB "
                    "gpu_transfer_seeds=%llu\n",
                    (unsigned long long)context.image_source_snapshot_copies,
                    static_cast<double>(context.image_source_snapshot_bytes) /
                        (1024.0 * 1024.0),
                    (unsigned long long)context.storage_result_snapshot_copies,
                    static_cast<double>(context.storage_result_snapshot_bytes) /
                        (1024.0 * 1024.0),
                    (unsigned long long)context.image_result_snapshot_copies,
                    static_cast<double>(context.image_result_snapshot_bytes) /
                        (1024.0 * 1024.0),
                    (unsigned long long)g_compute_storage_transfer_seeds.load(
                        std::memory_order_relaxed));
                // WHY those snapshots happened. `other` is the remainder and is printed SIGNED --
                // a negative value means over-attribution, and clamping it would make a broken
                // partition look like a complete one (the same rule the res_buffer leaves follow).
                {
                    const uint64_t attributed =
                        context.snapshot_reason_host_data_bytes +
                        context.snapshot_reason_rmw_bytes +
                        context.snapshot_reason_changed_bytes;
                    const double mib = 1024.0 * 1024.0;
                    std::fprintf(stderr,
                        "[render-timing] compute_snapshot_reason host_data=%llu %.1f MiB "
                        "rmw=%llu %.1f MiB changed=%llu %.1f MiB other=%+.1f MiB\n",
                        (unsigned long long)context.snapshot_reason_host_data_copies,
                        static_cast<double>(context.snapshot_reason_host_data_bytes) / mib,
                        (unsigned long long)context.snapshot_reason_rmw_copies,
                        static_cast<double>(context.snapshot_reason_rmw_bytes) / mib,
                        (unsigned long long)context.snapshot_reason_changed_copies,
                        static_cast<double>(context.snapshot_reason_changed_bytes) / mib,
                        (static_cast<double>(context.image_source_snapshot_bytes) -
                         static_cast<double>(attributed)) / mib);
                }
                std::fprintf(stderr,
                    "[render-window] compute calls=%llu dispatches=%.1f avg_ms=%.2f\n",
                    (unsigned long long)window.calls,
                    window.dispatches / static_cast<double>(window.calls),
                    window.milliseconds / static_cast<double>(window.calls));
                window = {};
            }
        }
    }
    return all_ok;
}

void register_live_compute() {
    static bool attempted = false;
    if (attempted) return;
    attempted = true;
    // Parse and announce a stable timing selector at backend registration, not at the first matching
    // dispatch. A title that never reaches compute must still prove whether the instrument armed.
    (void)runtime_compute_timing_selector();
    RuntimeComputeAuthorityCensus& authority_census =
        runtime_compute_authority_census();
    if (authority_census.requested()) {
        prosper::gpu::set_compute_authority_boundary_observer(
            [](const prosper::gpu::ComputeAuthorityBoundary& boundary) {
                runtime_compute_authority_census().observe_boundary(boundary);
            });
    }
    const char* enabled = std::getenv("PROSPER_COMPUTE");
    if (enabled && (!std::strcmp(enabled, "0") || !std::strcmp(enabled, "off"))) {
        std::fprintf(stderr, "[compute] live execution disabled by PROSPER_COMPUTE=%s\n", enabled);
        return;
    }
    prosper::gpu::set_submit_compute(execute_live_compute_items);
    prosper::gpu::set_chained_compute_retirer(retire_chained_live_compute);
    prosper::gpu::set_submit_compute_indirect_dispatch(true);   // #3656
    std::fprintf(stderr, "[compute] live Vulkan compute backend registered\n");
}

} // namespace prosper::frontend
