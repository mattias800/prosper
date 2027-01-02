#pragma once

// Types and small helpers shared between gpu_executor.cpp and the shader compile/decode/analysis
// caches being split out of it (#3516). Internal to src/gpu/execute.
//
// The large cache entry points -- decode_shader_cached, analyze_shader_code_cached,
// select_pcrel_dispatch -- are deliberately NOT here: their bodies stay in the .cpp and callers reach
// them by declaration. Promoting a 177-line function into a header parsed by every includer is the
// opposite of what this split is for.

// gpu_executor.cpp — the live-submit half of the GPU executor (Stage A of docs/gpu/GPU_EXECUTOR_DESIGN.md).
//
// Holds the process-wide live render backend and drives it on each AGC submit. This is deliberately the
// ONLY place the executor touches process-global state; execute_gpustate() itself (gpu_execute.hpp) stays
// pure. No Vulkan here — the backend is a std::function injected by whoever owns a device (the runtime
// binary at startup, or a test via render_runner.h), so prosper_core links this without Vulkan.
#include "gpu/recompiler/rdna2_address_loads.hpp"
#include "gpu/resources/fold_control_plan.hpp"
#include "gpu/capture/fold_capture.hpp"
#include "gpu/capture/fragment_compile_case.hpp"
#include "gpu/execute/compiles_in_flight.hpp"
#include "gpu/execute/constant_samplers.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/compiler_choices.hpp"
#include "gpu/recompiler/compute_dispatch_launch.hpp"
#include "gpu/execute/owned_graphics_waves.hpp"
#include "gpu/execute/graphics_user_data.hpp"
#include "gpu/execute/split_t8_proof.hpp"
#include "diagnostics/env_submit.hpp"
#include "diagnostics/watch_list.hpp"   // strict 0x-only watch parsing (shared with the RTT watch)
#include "gpu/diagnostics/refused_shader_dump.hpp"
#include "diagnostics/diag_ratelimit.hpp"   // first-N-then-powers-of-two report throttling
#include "diagnostics/env_numeric.hpp"   // #3267: a typo must not silently drop an operator-set cap
#include <cstdint>
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/timeline/gpu_timeline.hpp"
#include "gpu/capture/capture_compute_policy.hpp"
#include "gpu/diagnostics/compute_parent_walk.hpp"
#include "gpu/diagnostics/shader_dump_filter.hpp"  // PROSPER_SHADER_DUMP_PROGRAM address filter
#include "gpu/diagnostics/compute_tree_watch.hpp"
#include "gpu/present/videoout_present.hpp"   // present_write_frame
#include "gpu/agc/agc_shader_layout.hpp"  // AgcShaderHeader + build_shader_resources
#include "gpu/resources/mip_chain_plan.hpp"  // shader_resource_compute_mip_chain_levels (#3048)
#include "gpu/pm4/pm4_registers.hpp"      // SPI_SHADER_USER_DATA_* offsets
#include "gpu/recompiler/rdna2_decode.hpp"       // rdna2_walk (for the vertex-fetch const-eval)
#include "gpu/recompiler/gta5/rdna2_gta5_cf9200_contract.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_compute_contracts.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_packed_pointer.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_pointer_analysis.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"     // recompile_compute
#include "gpu/recompiler/fragment_packet_vgpr_requirements.hpp"
#include "gpu/execute/original_graphics_stage_effects.hpp"
#include "gpu/capture/writer_provenance.hpp"
#include "host/memory/guest_memory_map.hpp"
#include "host/memory/guest_memory_query.hpp"
#include "host/memory/guest_write_watch.hpp"
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <bitset>
#include <condition_variable>
#include <filesystem>
#include <iterator>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <set>
#include <tuple>
#include <thread>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
#endif

// Look up a registered AGC shader header by its bound code address (hle_agc.cpp). Layout-compatible
// with gpu::AgcShaderHeader (file_header@0, user_data@0x08, code@0x10, type@0x5a).
extern "C" const void* prosper_agc_shader_header_for_code(uint64_t code_addr);
// #305 instrument (hle_agc.cpp): every registered shader bound to one code address, oldest first.
extern "C" size_t prosper_agc_shader_headers_for_code(uint64_t code_addr, const void** out,
                                                      size_t max);
extern "C" size_t prosper_agc_shader_count();
extern "C" const void* prosper_agc_shader_at(size_t index);

namespace prosper::gpu {
// Limits of the decode cache and of the analysis cache, each. All programs of a level have to fit at
// once: a program that does not is decoded and analysed again at every draw. The Pathless' first
// shore holds 2,183 decoded programs in 142 MiB; with 64 MiB it ran at a quarter of the speed.
inline constexpr uint64_t kShaderProgramCacheBytes = 512ull * 1024 * 1024;
inline constexpr size_t kShaderProgramCacheEntries = 16384;

struct ShaderResourceCompileKey {
    uint32_t cls = 0;
    uint32_t format = 0;
    uint32_t num_components = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
    uint32_t img_dim = 0;
    bool one_row = false;   // only for a program that addresses 1D images
    bool beside_atomics = false;   // images_beside_atomics
    uint32_t sample_count = 1;
    uint32_t declared_mip_levels = 1;   // set_mip_shape
    uint32_t atomic_guest_tile_mode = 0;   // of an atomic image's texel index in the module
    // #3048: how many levels the compute backend materializes for this resource. The emitted module
    // bakes it in (the IMAGE_LOAD_MIP LOD clamp is a literal), so two descriptors that differ only
    // in their allocation-wide mip placement must not share a compiled module. 1 unless the program
    // issues it.
    uint32_t materialized_mip_levels = 1;
    bool in_mip_tail = false;
    bool compression_enabled = false;
    bool proven_zero_mip = false;
    uint32_t binding = 0;
    uint32_t stride = 0;
    uint32_t one_record_tail_semantic = 0;
    uint32_t atomic_x2_record_count = 0;
    bool scalar_buffer_bounded = false;   // by the size of its binding, which the module asks for
    bool scalar_buffer_contract_valid = true;
    uint32_t srt_offset = 0;
    uint32_t user_data_bytes = 0;   // the shell loads the words the draw supplies, and no more
    uint32_t sgpr_base = 0;
    uint32_t fetch_pc = 0;
    uint32_t nested_raw_snapshot_bytes = 0;
    uint32_t raw_register_snapshot_bytes = 0;
    uint32_t raw_offset_scalar_snapshot_bytes = 0;
    uint32_t raw_owned_wide_snapshot_bytes = 0;
    uint32_t fetch_index_mode = 0;
    uint32_t table_index_count = 0;
    uint32_t table_entry_stride = 0;
    uint32_t table_index_sgpr = UINT32_MAX;
    uint32_t table_selector_mode = 0;
    uint32_t table_load_pc = UINT32_MAX;
    bool table_contract_valid = true;
    uint32_t flat_base_sgpr = 0;
    uint32_t guest_table = 0;
    uint32_t heap_region = 0, heap_records = 0, heap_stride = 0;
    uint32_t bvh_box_grow = 0;
    bool bvh_sort_enabled = false;
    bool null_bvh = false;
    bool zero_record_raw = false;
    bool optional_null_raw_load = false;
    bool proven_null_guarded_raw_store = false;
    bool proven_null_nullable_raw_buffer = false;
    bool gta5_cf9200_no_backing = false;
    uint32_t selected_sbuffer_soffset = UINT32_MAX;
    std::array<uint32_t, 4> selected_sbuffer_words{};
    uint32_t indirect_buffer_contract_tag = 0;
    uint32_t indirect_buffer_binding_bytes = 0;
    uint32_t indirect_buffer_slot_count = 0;
    uint32_t indirect_buffer_header_bytes = 0;
    uint32_t indirect_buffer_slot_bytes = 0;
    uint32_t indirect_pointer_carrier_version = 0;
    uint32_t indirect_pointer_proof_schema = 0;
    uint32_t indirect_pointer_binding_bytes = 0;
    uint32_t indirect_pointer_record_count = 0;
    uint32_t indirect_pointer_segment_count = 0;
    uint32_t indirect_pointer_segment_directory_byte_offset = 0;
    uint64_t indirect_pointer_proof_fingerprint = 0;
    bool srgb = false;
    bool depth_compare = false;
    bool cube_image = false;   // draw_samples_cube_image
    bool cube_array = false;   // draw_samples_cube_array
    uint32_t depth_compare_func = 0;
    uint32_t mag_filter = 0;
    uint32_t addr_u = 0;
    uint32_t addr_v = 0;
    uint32_t border_color_type = 0;
    GatherLodTerms gather_lod;   // only for a program that issues IMAGE_GATHER4_L or _SAMPLE_L_O
    bool normalize_unnormalized_coordinates = false;
    // Packed T#/V# DST_SEL (3 bits per channel) for resources whose emission reads it: storage
    // image stores route VDATA through it and MUBUF format loads route returned channels. 0 for
    // every other class, so their modules stay shared.
    uint32_t emitted_dst_sel = 0;

    // The compiler asks whether an image has one level, not how many it has, unless the program
    // issues IMAGE_LOAD_MIP: a draw clamps the level to the last one the image declares, a dispatch to
    // the last of materialized_mip_levels. A streamed texture gains and loses levels all the time, and
    // Ninja Gaiden 4's materials take four seconds to translate. gather_lod is here by itself. Of a
    // sampled image it asks about the mip tail only where there is one level. A new use of either field in
    // src/gpu/recompiler has to be reflected here.
    void set_mip_shape(const ShaderResource& image, bool loads_at_mip) {
        declared_mip_levels =
            loads_at_mip ? image.declared_mip_levels : std::min(image.declared_mip_levels, 2u);
        in_mip_tail = image.in_mip_tail &&
                      (image.cls == ResourceClass::StorageImage || image.declared_mip_levels <= 1u);
    }
    bool operator==(const ShaderResourceCompileKey&) const = default;
};

// The per-resource half of a compile key: every resource-side fact the emitter's admission
// reads, never a guest address or content byte. `code` is the program the resources belong to
// (instruction-scoped snapshots are validated against it). make_shader_compile_key and the
// merged-NGG stage cache (ngg_live_draw.cpp, #3135 P5) both build their keys with it.
// `main` is the second program of a chained vertex shader; `code` is its prolog then.
void append_shader_resource_compile_keys(
    ShaderProgramStage stage, const ShaderResourceTable& resources,
    const std::shared_ptr<const std::vector<uint32_t>>& code,
    std::vector<ShaderResourceCompileKey>& out,
    const std::shared_ptr<const std::vector<uint32_t>>& main = {});

// The DST_SEL word a resource contributes to its compile key: packed selectors for the classes whose
// emitted SPIR-V reads them (storage-image stores, MUBUF format fetches), and 0 for every other
// class so a texture's view-level swizzle never splits a module.
inline uint32_t compile_key_dst_sel(const ShaderResource& resource) {
    if (resource.cls != ResourceClass::StorageImage && resource.cls != ResourceClass::VertexBuffer)
        return 0;
    return (resource.swizzle[0] & 7u) | ((resource.swizzle[1] & 7u) << 3) |
           ((resource.swizzle[2] & 7u) << 6) | ((resource.swizzle[3] & 7u) << 9);
}

struct ShaderCompileKey {
    ShaderProgramStage stage = ShaderProgramStage::Vertex;
    bool has_resource_table = false;
    bool force_position_w = false;
    bool capture_position = false;
    bool has_pixel_inputs = false;
    PixelInputMapping pixel_inputs{};
    bool has_system_inputs = false;
    PixelSystemInputMapping system_inputs{};
    bool fragment_wave32 = false;
    FragmentFloatMode fragment_float_mode{};
    GraphicsFloatMode vertex_float_mode{};
    FloatTransportConfig float_transport{};
    bool float32_rte = false;
    uint32_t float_mode_support = 0;   // which FLOAT_MODE declarations the module may carry
    FragmentFloatFlags fragment_float_flags{};
    FragmentLaunchRsrc1 fragment_launch_rsrc1{};
    // #4703: compressed-export unpack and integer outputs. Normalized, so a draw whose exports
    // compile as they always did keeps the historical key.
    FragmentExportFormats fragment_export_formats{};
    bool has_pcrel_dispatch = false;
    uint32_t pcrel_dispatch_target = UINT32_MAX;
    // Compute modules also depend on launch ABI shape. User SGPR VALUES are push constants and stay
    // runtime data; only their count changes declarations. Exact thread extents matter because a
    // partial final workgroup emits a literal invocation guard into SPIR-V.
    bool has_compute_config = false;
    uint32_t compute_user_sgpr_count = 0;
    ComputeDispatchLaunchState compute_dispatch_launch{};
    uint32_t compute_local_x = 1, compute_local_y = 1, compute_local_z = 1;
    bool compute_exact_thread_extent = false;
    uint32_t compute_threads_x = 0, compute_threads_y = 0, compute_threads_z = 0;
    uint32_t compute_wave_size = 64;
    uint32_t compute_pgm_rsrc1 = kDefaultComputePgmRsrc1;
    uint32_t compute_allocated_vgprs = 0;
    Fp16OverflowMode compute_fp16_overflow{};
    uint32_t compute_tidig_comp_cnt = 0;
    bool compute_tgid_x_en = false, compute_tgid_y_en = false, compute_tgid_z_en = false;
    bool compute_tg_size_en = false;
    uint32_t compute_lds_bytes = 0;
    uint32_t compute_native_subgroup_size = 0;
    uint32_t compute_wave64_exchange_width = 0;   // ADR 0028: a different module, same bytes
    uint32_t native_storage_format_support = 0;
    bool compute_storage_buffer_int64_atomics = false;
    bool compute_packed_r11_storage = true;
    CompilerChoiceSet compute_choices{};   // ADR 0006: request-carried switches, part of the module
    uint32_t vertex_lds_dwords = 0;
    bool numbers_invocations = false;   // the vertex module reads the pushed count
    bool vertex_wave64 = false;   // ShaderResourceTable::vertex_wave64
    // Aliases ShaderCodeAnalysis::code and keeps that immutable analysis alive. Warm lookups used to
    // copy and re-hash the complete raw program for every draw before reaching the shader cache.
    std::shared_ptr<const std::vector<uint32_t>> code;
    uint64_t code_hash = 0;
    const RefusedShaderMemo* refused_memo = nullptr;   // diagnostic only; code retains its owner
    // Optional main program reached by a separately-installed vertex-fetch prolog. It remains a
    // distinct immutable analysis so cache identity covers both allocations without constructing a
    // transient concatenated buffer on every warm draw.
    std::shared_ptr<const std::vector<uint32_t>> chain_code;
    uint64_t chain_code_hash = 0;
    // Non-semantic cache provenance: exact-byte analysis versions, never emitted module inputs.
    // Module equality/hash intentionally exclude these IDs so code-identical versions still share.
    uint64_t code_analysis_identity = 0;
    uint64_t chain_analysis_identity = 0;
    std::vector<ShaderResourceCompileKey> resources;
    // Diagnostic identity. All-default in production (PROSPER_CFG_TRIP_BOUND unset), which leaves
    // every key byte-identical to what it was before this field existed -- so caching behaviour is
    // provably unchanged unless the diagnostic is armed. When it IS armed, the emitted module depends
    // on the program's ADDRESS and on the selector state, neither of which any other key field can
    // see: the rest of the key is code bytes and launch shape, so a target and a non-target sharing
    // a body would otherwise share one compiled module and defeat the targeting.
    uint64_t trip_bound_program_address = 0;
    ComputeTripBoundSettings trip_bound{};
    size_t cached_hash = 0;

    bool operator==(const ShaderCompileKey& other) const {
        const bool same_code = code == other.code ||
            (code && other.code && *code == *other.code);
        const bool same_chain_code = chain_code == other.chain_code ||
            (chain_code && other.chain_code && *chain_code == *other.chain_code);
        return stage == other.stage &&
               trip_bound_program_address == other.trip_bound_program_address &&
               trip_bound.bound == other.trip_bound.bound &&
               trip_bound.only_program == other.trip_bound.only_program &&
               trip_bound.only_phase == other.trip_bound.only_phase &&
               trip_bound.only_ordinal == other.trip_bound.only_ordinal &&
               has_resource_table == other.has_resource_table &&
               force_position_w == other.force_position_w &&
               capture_position == other.capture_position &&
               has_pixel_inputs == other.has_pixel_inputs && pixel_inputs == other.pixel_inputs &&
               has_system_inputs == other.has_system_inputs &&
               system_inputs == other.system_inputs && fragment_wave32 == other.fragment_wave32 &&
               fragment_float_mode == other.fragment_float_mode &&
               vertex_float_mode == other.vertex_float_mode &&
               float_transport == other.float_transport && float32_rte == other.float32_rte &&
               float_mode_support == other.float_mode_support &&
               fragment_float_flags == other.fragment_float_flags &&
               fragment_launch_rsrc1 == other.fragment_launch_rsrc1 &&
               fragment_export_formats == other.fragment_export_formats &&
               has_pcrel_dispatch == other.has_pcrel_dispatch &&
               pcrel_dispatch_target == other.pcrel_dispatch_target &&
               has_compute_config == other.has_compute_config &&
               compute_user_sgpr_count == other.compute_user_sgpr_count &&
               compute_dispatch_launch == other.compute_dispatch_launch &&
               compute_local_x == other.compute_local_x &&
               compute_local_y == other.compute_local_y &&
               compute_local_z == other.compute_local_z &&
               compute_exact_thread_extent == other.compute_exact_thread_extent &&
               compute_threads_x == other.compute_threads_x &&
               compute_threads_y == other.compute_threads_y &&
               compute_threads_z == other.compute_threads_z &&
               compute_wave_size == other.compute_wave_size &&
               compute_pgm_rsrc1 == other.compute_pgm_rsrc1 &&
               compute_allocated_vgprs == other.compute_allocated_vgprs &&
               compute_fp16_overflow == other.compute_fp16_overflow &&
               compute_tidig_comp_cnt == other.compute_tidig_comp_cnt &&
               compute_tgid_x_en == other.compute_tgid_x_en &&
               compute_tgid_y_en == other.compute_tgid_y_en &&
               compute_tgid_z_en == other.compute_tgid_z_en &&
               compute_tg_size_en == other.compute_tg_size_en &&
               compute_lds_bytes == other.compute_lds_bytes &&
               compute_native_subgroup_size == other.compute_native_subgroup_size &&
               compute_wave64_exchange_width == other.compute_wave64_exchange_width &&
               native_storage_format_support == other.native_storage_format_support &&
               compute_storage_buffer_int64_atomics == other.compute_storage_buffer_int64_atomics &&
               compute_packed_r11_storage == other.compute_packed_r11_storage &&
               compute_choices == other.compute_choices &&
               vertex_lds_dwords == other.vertex_lds_dwords &&
               numbers_invocations == other.numbers_invocations &&
               vertex_wave64 == other.vertex_wave64 && resources == other.resources && same_code &&
               same_chain_code;
    }
};

void populate_compute_shader_key(ShaderCompileKey&, const ComputeShaderConfig&,
                                 const ShaderResourceTable* = nullptr);

inline uint64_t hash_mix(uint64_t hash, uint64_t value) {
    // FNV-1a over fixed-width values. Equality still compares the full key, so collisions are benign.
    for (unsigned i = 0; i < 8; ++i) {
        hash ^= static_cast<uint8_t>(value >> (i * 8));
        hash *= 1099511628211ull;
    }
    return hash;
}

inline uint64_t hash_shader_code(const std::vector<uint32_t>& code) {
    uint64_t hash = 1469598103934665603ull;
    for (uint32_t word : code) hash = hash_mix(hash, word);
    return hash;
}

struct ShaderCompileKeyHash {
    template <bool WordHash>
    static uint64_t mix(uint64_t hash, uint64_t value) {
        if constexpr (!WordHash) return hash_mix(hash, value);
        // In-process bucket selection only. Every semantic field and the full equality check
        // remain authoritative; shader-code hashes and persisted identities are unchanged.
        return hash ^ (value + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2));
    }

    template <bool WordHash>
    static size_t compute_impl(const ShaderCompileKey& key) {
        constexpr auto hash_mix = [](uint64_t state, uint64_t value) {
            return mix<WordHash>(state, value);
        };
        uint64_t hash = 1469598103934665603ull;
        hash = hash_mix(hash, static_cast<uint32_t>(key.stage));
        hash = hash_mix(hash, key.trip_bound_program_address);
        hash = hash_mix(hash, key.trip_bound.bound);
        hash = hash_mix(hash, key.trip_bound.only_program);
        hash = hash_mix(hash, key.trip_bound.only_phase);
        hash = hash_mix(hash, key.trip_bound.only_ordinal);
        hash = hash_mix(hash, key.has_resource_table);
        hash = hash_mix(hash, key.force_position_w);
        hash = hash_mix(hash, key.capture_position);
        hash = hash_mix(hash, key.has_pixel_inputs);
        if (key.has_pixel_inputs) {
            hash = hash_mix(hash, key.pixel_inputs.valid_mask);
            hash = hash_mix(hash, key.pixel_inputs.passthrough_mask);
            hash = hash_mix(hash, key.pixel_inputs.consumed_mask);   // #2945
            hash = hash_mix(hash, key.pixel_inputs.consumed_known);
            for (uint32_t control : key.pixel_inputs.controls)
                hash = hash_mix(hash, control);
        }
        hash = hash_mix(hash, key.has_system_inputs);
        if (key.has_system_inputs) {
            hash = hash_mix(hash, key.system_inputs.layout_words());
            hash = hash_mix(hash, static_cast<uint8_t>(key.system_inputs.front_face_encoding));
            hash = hash_mix(hash, key.system_inputs.parameter_launch.available);
            hash = hash_mix(hash, key.system_inputs.parameter_launch.value);
            hash = hash_mix(hash, key.system_inputs.single_sample);
            hash = hash_mix(hash, static_cast<uint8_t>(key.system_inputs.barycentrics));
        }
        hash = hash_mix(hash, key.fragment_wave32);
        hash = hash_mix(hash, key.fragment_float_mode.available);
        hash = hash_mix(hash, key.fragment_float_mode.value);
        hash = hash_mix(hash, key.vertex_float_mode.available);
        hash = hash_mix(hash, key.vertex_float_mode.value);
        hash = hash_mix(hash, key.vertex_float_mode.ieee_mode);
        hash = hash_mix(hash, key.vertex_float_mode.fp16_overflow.available);
        hash = hash_mix(hash, key.vertex_float_mode.fp16_overflow.saturate);
        hash = hash_mix(hash, static_cast<uint8_t>(key.float_transport.profile));
        hash = hash_mix(hash, key.float32_rte);
        hash = hash_mix(hash, key.float_mode_support);
        hash = hash_mix(hash, key.fragment_float_flags.available);
        hash = hash_mix(hash, key.fragment_float_flags.ieee_mode);
        hash = hash_mix(hash, key.fragment_float_flags.dx10_clamp);
        hash = hash_mix(hash, key.fragment_float_flags.fp16_overflow.available);
        hash = hash_mix(hash, key.fragment_float_flags.fp16_overflow.saturate);
        hash = hash_mix(hash, key.fragment_launch_rsrc1.available);
        hash = hash_mix(hash, key.fragment_launch_rsrc1.value);
        hash = hash_mix(hash, key.fragment_export_formats.compressed_formats);
        hash = hash_mix(hash, key.fragment_export_formats.uint_outputs);
        hash = hash_mix(hash, key.fragment_export_formats.sint_outputs);
        hash = hash_mix(hash, uint64_t(key.fragment_export_formats.stencil));
        hash = hash_mix(hash, key.has_pcrel_dispatch);
        if (key.has_pcrel_dispatch) hash = hash_mix(hash, key.pcrel_dispatch_target);
        hash = hash_mix(hash, key.has_compute_config);
        if (key.has_compute_config) {
            hash = hash_mix(hash, key.compute_user_sgpr_count);
            hash = hash_mix(hash, key.compute_dispatch_launch.known);
            hash = hash_mix(hash, key.compute_dispatch_launch.initiator);
            for (uint32_t word : key.compute_dispatch_launch.num_thread)
                hash = hash_mix(hash, word);
            for (uint32_t word : key.compute_dispatch_launch.dimensions)
                hash = hash_mix(hash, word);
            hash = hash_mix(hash, key.compute_local_x);
            hash = hash_mix(hash, key.compute_local_y);
            hash = hash_mix(hash, key.compute_local_z);
            hash = hash_mix(hash, key.compute_exact_thread_extent);
            hash = hash_mix(hash, key.compute_threads_x);
            hash = hash_mix(hash, key.compute_threads_y);
            hash = hash_mix(hash, key.compute_threads_z);
            hash = hash_mix(hash, key.compute_wave_size);
            hash = hash_mix(hash, key.compute_pgm_rsrc1);
            hash = hash_mix(hash, key.compute_allocated_vgprs);
            hash = hash_mix(hash, key.compute_fp16_overflow.available);
            hash = hash_mix(hash, key.compute_fp16_overflow.saturate);
            hash = hash_mix(hash, key.compute_tidig_comp_cnt);
            hash = hash_mix(hash, key.compute_tgid_x_en);
            hash = hash_mix(hash, key.compute_tgid_y_en);
            hash = hash_mix(hash, key.compute_tgid_z_en);
            hash = hash_mix(hash, key.compute_tg_size_en);
            hash = hash_mix(hash, key.compute_lds_bytes);
            hash = hash_mix(hash, key.compute_native_subgroup_size);
            hash = hash_mix(hash, key.compute_wave64_exchange_width);
            hash = hash_mix(hash, key.native_storage_format_support);
            hash = hash_mix(hash, key.compute_storage_buffer_int64_atomics);
            hash = hash_mix(hash, key.compute_packed_r11_storage);
            for (const auto& choice : key.compute_choices.value) {
                hash = hash_mix(hash, choice.has_value());
                hash = hash_mix(hash, choice.value_or(0));
            }
        }
        hash = hash_mix(hash, key.vertex_lds_dwords);
        hash = hash_mix(hash, key.numbers_invocations);
        hash = hash_mix(hash, key.vertex_wave64);
        hash = hash_mix(hash, key.code ? key.code->size() : 0u);
        hash = hash_mix(hash, key.code_hash);
        hash = hash_mix(hash, key.chain_code ? key.chain_code->size() : 0u);
        hash = hash_mix(hash, key.chain_code_hash);
        hash = hash_mix(hash, key.resources.size());
        for (const auto& resource : key.resources) {
            // A sum of products, so that the fields of one resource do not wait for each other: a
            // draw's keys hold two dozen resources of eighty fields, and are made anew every draw.
            uint64_t sum = 0, factor = 0x9e3779b97f4a7c15ull;
            const auto field = [&](uint64_t value) {
                if constexpr (!WordHash) {
                    hash = hash_mix(hash, value);
                } else {
                    sum += value * factor;
                    factor *= 0x2545f4914f6cdd1dull;   // odd, so the factor stays odd
                }
            };
            field(resource.cls);
            field(resource.format);
            field(resource.num_components);
            field(resource.width);
            field(resource.height);
            field(resource.depth);
            field(resource.img_dim);
            field(resource.one_row);
            field(resource.beside_atomics);
            field(resource.sample_count);
            field(resource.declared_mip_levels);
            field(resource.materialized_mip_levels);
            field(resource.in_mip_tail);
            field(resource.compression_enabled);
            field(resource.proven_zero_mip);
            field(resource.cube_image);
            field(resource.cube_array);
            field(resource.binding);
            field(resource.stride);
            field(resource.one_record_tail_semantic);
            field(resource.atomic_x2_record_count);
            field(resource.scalar_buffer_bounded);
            field(resource.scalar_buffer_contract_valid);
            field(resource.srt_offset);
            field(resource.sgpr_base);
            field(resource.fetch_pc);
            field(resource.nested_raw_snapshot_bytes);
            field(resource.raw_register_snapshot_bytes);
            field(resource.raw_offset_scalar_snapshot_bytes);
            field(resource.raw_owned_wide_snapshot_bytes);
            field(resource.fetch_index_mode);
            field(resource.table_index_count);
            field(resource.table_entry_stride);
            field(resource.table_index_sgpr);
            field(resource.table_selector_mode);
            field(resource.table_load_pc);
            field(resource.table_contract_valid);
            field(resource.flat_base_sgpr);
            field(resource.guest_table);
            field(resource.bvh_box_grow);
            field(resource.bvh_sort_enabled);
            field(resource.user_data_bytes);
            field(resource.null_bvh);
            field(resource.zero_record_raw);
            field(resource.optional_null_raw_load);
            field(resource.proven_null_guarded_raw_store);
            field(resource.proven_null_nullable_raw_buffer);
            field(resource.gta5_cf9200_no_backing);
            field(resource.selected_sbuffer_soffset);
            for (const uint32_t word : resource.selected_sbuffer_words) field(word);
            field(resource.indirect_buffer_contract_tag);
            field(resource.indirect_buffer_binding_bytes);
            field(resource.indirect_buffer_slot_count);
            field(resource.indirect_buffer_header_bytes);
            field(resource.indirect_buffer_slot_bytes);
            field(resource.indirect_pointer_carrier_version);
            field(resource.indirect_pointer_proof_schema);
            field(resource.indirect_pointer_binding_bytes);
            field(resource.indirect_pointer_record_count);
            field(resource.indirect_pointer_segment_count);
            field(resource.indirect_pointer_segment_directory_byte_offset);
            field(resource.indirect_pointer_proof_fingerprint);
            field(resource.srgb);
            field(resource.depth_compare);
            field(resource.depth_compare_func);
            field(resource.mag_filter);
            field(resource.addr_u);
            field(resource.addr_v);
            field(resource.border_color_type);
            field(std::bit_cast<uint32_t>(resource.gather_lod.bias));
            field(std::bit_cast<uint32_t>(resource.gather_lod.min_lod));
            field(std::bit_cast<uint32_t>(resource.gather_lod.max_lod));
            field(resource.normalize_unnormalized_coordinates);
            field(resource.emitted_dst_sel);
            if constexpr (WordHash) hash = hash_mix(hash, sum ^ (sum >> 32));
        }
        if constexpr (WordHash) {
            // Avalanche once after the field walk, including upper bits in bucket selection.
            hash ^= hash >> 33;
            hash *= 0xff51afd7ed558ccdull;
            hash ^= hash >> 33;
            hash *= 0xc4ceb9fe1a85ec53ull;
            hash ^= hash >> 33;
        }
        return static_cast<size_t>(hash);
    }

    static size_t compute(const ShaderCompileKey& key) {
        // A cache must use one hash policy throughout its lifetime, even if diagnostics change.
        static const bool word_hash = std::getenv("PROSPER_NO_SHADER_KEY_WORD_HASH") == nullptr;
        return word_hash ? compute_impl<true>(key) : compute_impl<false>(key);
    }

    size_t operator()(const ShaderCompileKey& key) const { return key.cached_hash; }
};

struct CachedShader {
    SharedShaderWords spirv;
    SpirvModule compute_module;   // the same words, for a compute program
    std::shared_ptr<const FragmentCompileCase> fragment_case;
    uint64_t identity = 0;
    mutable std::atomic<uint64_t> last_use{0};
    uint64_t bytes = 0;
    bool writes_trip_witness = false;

    // std::atomic is neither copyable nor movable, so every special member that would touch
    // last_use has to be written by hand. Declaring the copy pair suppresses the implicit move pair
    // (#3745), so the move pair is spelled out too: without it every `emplace(std::move(value))`
    // into ShaderCache::entries silently took the copy constructor. Moving transfers `spirv`
    // (no refcount traffic) and snapshots last_use as the copy does. The default (seq_cst) ordering
    // is deliberate rather than the copy's relaxed: a moved-from entry is exclusively owned, so the
    // ordering is irrelevant to correctness and the stronger one costs nothing measurable here.
    CachedShader() = default;
    CachedShader(CachedShader&& other) noexcept
        : spirv(std::move(other.spirv)), compute_module(std::move(other.compute_module)),
          fragment_case(std::move(other.fragment_case)), identity(other.identity),
          last_use(other.last_use.load()), bytes(other.bytes),
          writes_trip_witness(other.writes_trip_witness) {}
    CachedShader& operator=(CachedShader&& other) noexcept {
        if (this != &other) {
            spirv = std::move(other.spirv);
            compute_module = std::move(other.compute_module);
            fragment_case = std::move(other.fragment_case);
            identity = other.identity;
            last_use.store(other.last_use.load());
            bytes = other.bytes;
            writes_trip_witness = other.writes_trip_witness;
        }
        return *this;
    }
    CachedShader(const CachedShader& other)
        : spirv(other.spirv), compute_module(other.compute_module),
          fragment_case(other.fragment_case), identity(other.identity),
          last_use(other.last_use.load(std::memory_order_relaxed)), bytes(other.bytes),
          writes_trip_witness(other.writes_trip_witness) {}
    CachedShader& operator=(const CachedShader& other) {
        if (this != &other) {
            spirv = other.spirv;
            compute_module = other.compute_module;
            fragment_case = other.fragment_case;
            identity = other.identity;
            last_use.store(other.last_use.load(std::memory_order_relaxed), std::memory_order_relaxed);
            bytes = other.bytes;
            writes_trip_witness = other.writes_trip_witness;
        }
        return *this;
    }
};

struct ShaderCache {
    std::shared_mutex mutex;   // never held while a module compiles
    CompilesInFlight<ShaderCompileKey, std::shared_mutex> compiling;
    std::unordered_map<ShaderCompileKey, CachedShader, ShaderCompileKeyHash> entries;
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> bypasses{0};
    std::atomic<uint64_t> compute_witness_analyses{0};
    std::atomic<uint64_t> use_counter{0};
    ShaderRecompileCacheStats stats;
    uint64_t next_identity = 1;
};

inline bool fold_control_cache_enabled() {
    static const bool enabled = std::getenv("PROSPER_NO_FOLD_CONTROL_CACHE") == nullptr;
    return enabled;
}

struct DecodedShader {
    // Full ORIGINAL stream classification, derived cold before fold compaction: the numeric wide
    // loads that put a draw on the owned-wave path. There are three answers, because the
    // classification depends on whether a compare into a register pair writes one word or both
    // (#4555) and a mask operand reads one or both: the default, for a launch of unknown width, and one
    // for each known width (LaunchWidth). Those are always subsets of the default.
    // Ask through requires_owned_waves(); every site deciding this for one draw must agree.
    std::vector<uint32_t> raw_wave_wide_data_load_pcs;
    std::vector<uint32_t> raw_wave_wide_data_load_pcs_wave64;
    std::vector<uint32_t> raw_wave_wide_data_load_pcs_wave32;
    bool fragment_compiles_wave64 = false;   // rdna2_fragment_compiles_wave64 of this version
    bool runs_wave64(LaunchWidth width) const {
        return width == LaunchWidth::Vertex64 ||
               (width == LaunchWidth::Fragment64 && fragment_compiles_wave64);
    }
    const std::vector<uint32_t>& wave_wide_loads(LaunchWidth width) const {
        return runs_wave64(width)             ? raw_wave_wide_data_load_pcs_wave64
               : width == LaunchWidth::Wave32 ? raw_wave_wide_data_load_pcs_wave32
                                              : raw_wave_wide_data_load_pcs;
    }
    bool requires_owned_waves(LaunchWidth width) const { return !wave_wide_loads(width).empty(); }
    FoldControlPlan control_plan;
    FoldControlPlan shader_constant_control_plan;
    // Code-only split-T# proof results for this byte version (split_t8_proof.hpp).
    std::shared_ptr<SplitT8ProofCache> split_t8_cache = make_split_t8_proof_cache();
    // Which user SGPRs a graphics stage of this program reads as values, solved at its first draw.
    std::shared_ptr<GraphicsValueWordsMemo> value_words = make_graphics_value_words_memo();
    // Where the decoded stream ends and whether the code past it is proven closed; both control
    // plans and any invocation-local plan are built against it (fold_control_plan.hpp).
    FoldStreamTail fold_tail;
    std::vector<uint32_t> code;
    // Canonical original-packet facts belong to this SAME immutable byte version. They are
    // derived cold from the full stream, never from compact/normalized native instructions.
    FragmentPacketVgprRequirements packet_requirements;
    std::array<OriginalGraphicsStageEffects, 2> original_effects;
    std::vector<Rdna2Inst> instructions;
    std::vector<Rdna2Inst> shader_constant_instructions;
    // Code-byte-only proof, computed on the full decoded stream before fold compaction.
    std::vector<uint32_t> raw_data_load_pcs;
    std::vector<uint32_t> raw_x2_data_load_pcs;
    std::vector<uint32_t> raw_immediate_wide_data_load_pcs;
    std::vector<uint32_t> raw_register_wide_data_load_pcs;
    std::vector<uint32_t> raw_offset_scalar_source_pcs;
    std::vector<uint32_t> raw_owned_wide_data_load_pcs;
    std::vector<uint32_t> raw_nested_wide_data_load_pcs;
    // Full-stream inventory: specialization may remove a spill but cannot introduce one.
    std::bitset<256> scalar_spill_written_vgprs;
    std::vector<ConstantSampler> constant_samplers;   // full stream, in program order
    std::vector<AddressLoad> address_loads;   // of the full stream
    std::vector<uint32_t> looped_descriptor_loads;   // likewise, ascending
    size_t source_dwords = 0;
    bool shader_constant_specialized = false;
    bool gathers_at_lod = false;   // issues IMAGE_GATHER4_L
    bool addresses_1d = false;   // has an image instruction of a 1D image or 1D array
    bool loads_at_mip = false;   // issues IMAGE_LOAD_MIP
    std::vector<uint32_t> image_atomic_pcs;
    bool terminated = false;
    uint64_t bytes = 0;
};

// The registered graphics program at `address` as decoded now, or null: no header, unreadable, or
// without words. What a per-draw question about a program needs; it copies nothing.
std::shared_ptr<const DecodedShader> registered_graphics_program(uint64_t address);
bool graphics_program_requires_owned_waves(const DecodedShader& program, LaunchWidth width);

struct DecodedShaderEntry {
    std::shared_ptr<const DecodedShader> shader;
    std::atomic<uint64_t> last_use{0};   // set by readers that share the lock
};

// Internal cold decoder entry only; cache storage stays private in its companion.
std::shared_ptr<const DecodedShader> decode_shader_cached(const uint32_t* code, size_t dwords);

struct ShaderCodeAnalysis {
    std::vector<uint32_t> code;
    std::vector<uint32_t> terminal_tail_validation;
    bool terminal_tail_limit_required = false;
    RefusedShaderMemo refused_shader_memo;
    uint64_t code_hash = 0;
    PcrelDispatchInfo pcrel_dispatch;
    uint32_t fragment_color_export_mask = 0;
    FragmentPacketVgprRequirements packet_vgpr_requirements;
    uint64_t identity = 0;
    size_t source_dwords = 0;
    bool bounded_span = false;
    uint64_t bytes = 0;
};

struct ShaderCodeAnalysisEntry {
    std::shared_ptr<const ShaderCodeAnalysis> analysis;
    uint64_t last_use = 0;
};

// Cold derivation from an already owned immutable source. This never inserts an owned-copy
// address into the guest-address analysis cache or retains its decoder control block.
SharedShaderAnalysis derive_owned_shader_analysis(const std::vector<uint32_t>& words);

struct PcrelDispatchSelection {
    PcrelDispatchInfo dispatch;
    const ShaderResource* resource = nullptr;
    uint32_t raw_selector = 0;
    uint32_t target = UINT32_MAX;
    bool readable = false;
};

// Reuse only allocation storage: all resource semantics are reconstructed on every lookup.
// Moving the slot out gives each active call its own vector, including nested construction.
// Cached keys never return storage here; their ownership remains with the cache.
class ShaderKeyResourceScratch {
public:
    explicit ShaderKeyResourceScratch(ShaderCompileKey& key) : key_(key) {}
    ShaderKeyResourceScratch(const ShaderKeyResourceScratch&) = delete;
    ShaderKeyResourceScratch& operator=(const ShaderKeyResourceScratch&) = delete;
    ~ShaderKeyResourceScratch() { recycle(key_.resources); }

    static std::vector<ShaderResourceCompileKey> acquire() {
        return enabled() ? std::move(slot()) : std::vector<ShaderResourceCompileKey>{};
    }

    void prepare_for_cache() {
        // A smaller miss must not transfer an oversized scratch allocation into the cache,
        // whose existing byte ledger charges resource elements, not spare scratch capacity.
        // Do this potentially throwing allocation before any eviction/accounting mutation.
        if (key_.resources.capacity() > key_.resources.size()) {
            std::vector<ShaderResourceCompileKey> compact(key_.resources.begin(),
                                                        key_.resources.end());
            recycle(key_.resources);
            key_.resources = std::move(compact);
        }
    }

private:
    static bool enabled() {
        static const bool value = std::getenv("PROSPER_NO_SHADER_KEY_SCRATCH") == nullptr;
        return value;
    }
    static std::vector<ShaderResourceCompileKey>& slot() {
        thread_local std::vector<ShaderResourceCompileKey> storage;
        return storage;
    }
    static void recycle(std::vector<ShaderResourceCompileKey>& resources) {
        // Limit idle storage per thread, independently of cache and active-call allocations.
        constexpr size_t max_capacity = 65536 / sizeof(ShaderResourceCompileKey);
        if (!enabled() || resources.capacity() > max_capacity) return;
        auto& storage = slot();
        if (resources.capacity() > storage.capacity()) {
            resources.clear();
            storage = std::move(resources);
        }
    }
    ShaderCompileKey& key_;
};
struct ConsumedAttributeMaskCache {
    std::mutex mutex;
    std::unordered_map<uint64_t, uint32_t> masks;
};

}  // namespace prosper::gpu
