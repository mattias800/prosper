// The compile key as bytes. Every structured binding below names all members of its struct, so a new
// member does not compile until somebody decides here whether the module depends on it.
#include "gpu/execute/translation_store.hpp"

#include "gpu/execute/shader_cache_internal.hpp"

#include <array>
#include <bit>
#include <concepts>
#include <type_traits>

namespace prosper::gpu {
namespace {

class KeyBytes {
public:
    std::vector<uint8_t> take() { return std::move(bytes_); }

    template <typename... Values>
    void all(const Values&... values) {
        (one(values), ...);
    }

    void words(const std::shared_ptr<const std::vector<uint32_t>>& code) {
        one(code != nullptr);
        if (!code) return;
        one(code->size());
        const auto raw = std::as_bytes(std::span(*code));
        const auto* const first = reinterpret_cast<const uint8_t*>(raw.data());
        bytes_.insert(bytes_.end(), first, first + raw.size());
    }

    template <typename T>
        requires std::integral<T> || std::is_enum_v<T>
    void one(T value) {
        auto rest = static_cast<uint64_t>(value);
        // Most fields are small: seven bits at a time, like LEB128.
        do {
            bytes_.push_back(static_cast<uint8_t>((rest & 0x7fu) | (rest > 0x7fu ? 0x80u : 0u)));
            rest >>= 7;
        } while (rest);
    }
    void one(float value) { one(std::bit_cast<uint32_t>(value)); }
    template <typename T, size_t N>
    void one(const std::array<T, N>& values) {
        for (const T& value : values) one(value);
    }
    template <typename T>
    void one(const std::optional<T>& value) {
        one(value.has_value());
        if (value) one(*value);
    }

    void one(const Fp16OverflowMode& value) {
        const auto& [available, saturate] = value;
        all(available, saturate);
    }
    void one(const PixelInputMapping& value) {
        const auto& [controls, valid, passthrough, consumed, consumed_known] = value;
        all(controls, valid, passthrough, consumed, consumed_known);
    }
    void one(const PixelParameterLaunch& value) {
        const auto& [available, launch] = value;
        all(available, launch);
    }
    void one(const PixelSystemInputMapping& value) {
        const auto& [ena, addr, front_face, launch, single_sample, barycentrics] = value;
        all(ena, addr, front_face, launch, single_sample, barycentrics);
    }
    void one(const FragmentFloatMode& value) {
        const auto& [available, mode] = value;
        all(available, mode);
    }
    void one(const GraphicsFloatMode& value) {
        const auto& [available, mode, ieee, overflow] = value;
        all(available, mode, ieee, overflow);
    }
    void one(const FloatTransportConfig& value) {
        const auto& [profile] = value;
        one(profile);
    }
    void one(const FragmentFloatFlags& value) {
        const auto& [available, ieee, clamp, overflow] = value;
        all(available, ieee, clamp, overflow);
    }
    void one(const FragmentLaunchRsrc1& value) {
        const auto& [available, launch] = value;
        all(available, launch);
    }
    void one(const FragmentExportFormats& value) {
        const auto& [compressed, uints, sints, stencil] = value;
        all(compressed, uints, sints, stencil);
    }
    void one(const ComputeDispatchLaunchState& value) {
        const auto& [known, initiator, threads, dimensions] = value;
        all(known, initiator, threads, dimensions);
    }
    void one(const CompilerChoiceSet& value) {
        const auto& [choices] = value;
        one(choices);
    }
    void one(const GatherLodTerms& value) {
        const auto& [bias, least, most, blends] = value;
        all(bias, least, most, blends);
    }
    void one(const ShaderResourceCompileKey& value) {
        const auto& [cls, format, num_components, width, height, depth, img_dim, one_row,
                     beside_atomics, sample_count, declared_mip_levels, atomic_guest_tile_mode,
                     materialized_mip_levels, in_mip_tail, compression_enabled, proven_zero_mip,
                     binding, stride, one_record_tail_semantic, atomic_x2_record_count,
                     scalar_buffer_bounded, scalar_buffer_contract_valid, srt_offset,
                     user_data_bytes, sgpr_base, fetch_pc, nested_raw_snapshot_bytes,
                     raw_register_snapshot_bytes, raw_offset_scalar_snapshot_bytes,
                     raw_owned_wide_snapshot_bytes, fetch_index_mode, table_index_count,
                     table_entry_stride, table_index_sgpr, table_selector_mode, table_load_pc,
                     table_contract_valid, flat_base_sgpr, guest_table, heap_region, heap_records,
                     heap_stride, bvh_box_grow, bvh_sort_enabled, null_bvh, zero_record_raw,
                     optional_null_raw_load, proven_null_guarded_raw_store,
                     proven_null_nullable_raw_buffer, gta5_cf9200_no_backing,
                     selected_sbuffer_soffset, selected_sbuffer_words, indirect_buffer_contract_tag,
                     indirect_buffer_binding_bytes, indirect_buffer_slot_count,
                     indirect_buffer_header_bytes, indirect_buffer_slot_bytes,
                     indirect_pointer_carrier_version, indirect_pointer_proof_schema,
                     indirect_pointer_binding_bytes, indirect_pointer_record_count,
                     indirect_pointer_segment_count, indirect_pointer_segment_directory_byte_offset,
                     indirect_pointer_proof_fingerprint, srgb, depth_compare, cube_image,
                     cube_array, depth_compare_func, mag_filter, addr_u, addr_v, border_color_type,
                     gather_lod, normalize_unnormalized_coordinates, emitted_dst_sel] = value;
        all(cls, format, num_components, width, height, depth, img_dim, one_row, beside_atomics,
            sample_count, declared_mip_levels, atomic_guest_tile_mode, materialized_mip_levels,
            in_mip_tail, compression_enabled, proven_zero_mip, binding, stride,
            one_record_tail_semantic, atomic_x2_record_count, scalar_buffer_bounded,
            scalar_buffer_contract_valid, srt_offset, user_data_bytes, sgpr_base, fetch_pc,
            nested_raw_snapshot_bytes, raw_register_snapshot_bytes,
            raw_offset_scalar_snapshot_bytes, raw_owned_wide_snapshot_bytes, fetch_index_mode,
            table_index_count, table_entry_stride, table_index_sgpr, table_selector_mode,
            table_load_pc, table_contract_valid, flat_base_sgpr, guest_table, heap_region,
            heap_records, heap_stride, bvh_box_grow, bvh_sort_enabled, null_bvh, zero_record_raw,
            optional_null_raw_load, proven_null_guarded_raw_store, proven_null_nullable_raw_buffer,
            gta5_cf9200_no_backing, selected_sbuffer_soffset, selected_sbuffer_words,
            indirect_buffer_contract_tag, indirect_buffer_binding_bytes, indirect_buffer_slot_count,
            indirect_buffer_header_bytes, indirect_buffer_slot_bytes,
            indirect_pointer_carrier_version, indirect_pointer_proof_schema,
            indirect_pointer_binding_bytes, indirect_pointer_record_count,
            indirect_pointer_segment_count, indirect_pointer_segment_directory_byte_offset,
            indirect_pointer_proof_fingerprint, srgb, depth_compare, cube_image, cube_array,
            depth_compare_func, mag_filter, addr_u, addr_v, border_color_type, gather_lod,
            normalize_unnormalized_coordinates, emitted_dst_sel);
    }

private:
    std::vector<uint8_t> bytes_;
};

}   // namespace

std::vector<uint8_t> translation_key_bytes(const ShaderCompileKey& key) {
    const auto& [stage, has_resource_table, force_position_w, capture_position, has_pixel_inputs,
                 pixel_inputs, has_system_inputs, system_inputs, fragment_wave32,
                 fragment_float_mode, vertex_float_mode, float_transport, float32_rte,
                 float_mode_support, fragment_float_flags, fragment_launch_rsrc1,
                 fragment_export_formats, has_pcrel_dispatch, pcrel_dispatch_target,
                 has_compute_config, compute_user_sgpr_count, compute_dispatch_launch,
                 compute_local_x, compute_local_y, compute_local_z, compute_exact_thread_extent,
                 compute_threads_x, compute_threads_y, compute_threads_z, compute_wave_size,
                 compute_pgm_rsrc1, compute_allocated_vgprs, compute_fp16_overflow,
                 compute_tidig_comp_cnt, compute_tgid_x_en, compute_tgid_y_en, compute_tgid_z_en,
                 compute_tg_size_en, compute_lds_bytes, compute_native_subgroup_size,
                 compute_wave64_exchange_width, native_storage_format_support,
                 compute_storage_buffer_int64_atomics, compute_packed_r11_storage, compute_choices,
                 vertex_lds_dwords, numbers_invocations, vertex_wave64, code, unused_code_hash,
                 unused_memo, chain_code, unused_chain_hash, unused_code_id, unused_chain_id,
                 resources, trip_bound_program_address, trip_bound, unused_hash] = key;
    // The hashes are of what is here, and the other identities belong to this run. The diagnostic
    // that bounds loops depends on the program's address.
    (void)unused_code_hash, (void)unused_memo, (void)unused_chain_hash, (void)unused_code_id,
        (void)unused_chain_id, (void)unused_hash;
    if (trip_bound_program_address || trip_bound.bound) return {};
    KeyBytes bytes;
    bytes.all(
        stage, has_resource_table, force_position_w, capture_position, has_pixel_inputs,
        pixel_inputs, has_system_inputs, system_inputs, fragment_wave32, fragment_float_mode,
        vertex_float_mode, float_transport, float32_rte, float_mode_support, fragment_float_flags,
        fragment_launch_rsrc1, fragment_export_formats, has_pcrel_dispatch, pcrel_dispatch_target,
        has_compute_config, compute_user_sgpr_count, compute_dispatch_launch, compute_local_x,
        compute_local_y, compute_local_z, compute_exact_thread_extent, compute_threads_x,
        compute_threads_y, compute_threads_z, compute_wave_size, compute_pgm_rsrc1,
        compute_allocated_vgprs, compute_fp16_overflow, compute_tidig_comp_cnt, compute_tgid_x_en,
        compute_tgid_y_en, compute_tgid_z_en, compute_tg_size_en, compute_lds_bytes,
        compute_native_subgroup_size, compute_wave64_exchange_width, native_storage_format_support,
        compute_storage_buffer_int64_atomics, compute_packed_r11_storage, compute_choices,
        vertex_lds_dwords, numbers_invocations, vertex_wave64);
    bytes.words(code);
    bytes.words(chain_code);
    bytes.one(resources.size());
    for (const ShaderResourceCompileKey& resource : resources) bytes.one(resource);
    return bytes.take();
}

}   // namespace prosper::gpu
