// See shader_variants.hpp.
#include "gpu/execute/shader_variants.hpp"

#include "diagnostics/exit_census.hpp"

#include "diagnostics/perf/perf_ledger.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <utility>

// The semantic fields of the two key structs. A field missing here shows up as "unlisted-field".
// clang-format off: it moves these lists again on every run.
#define PROSPER_SHADER_KEY_FIELDS(X)                                                               \
    X(has_resource_table)                                                                          \
    X(force_position_w)                                                                            \
    X(capture_position)                                                                            \
    X(has_pixel_inputs)                                                                            \
    X(pixel_inputs)                                                                                \
    X(has_system_inputs)                                                                           \
    X(system_inputs)                                                                               \
    X(fragment_wave32)                                                                             \
    X(fragment_float_mode) X(vertex_float_mode) X(float_transport) X(float32_rte)                  \
        X(float_mode_support) X(fragment_float_flags) X(fragment_launch_rsrc1)                     \
            X(fragment_export_formats) X(has_pcrel_dispatch) X(pcrel_dispatch_target)              \
                X(has_compute_config) X(compute_user_sgpr_count) X(compute_dispatch_launch)        \
                    X(compute_local_x) X(compute_local_y) X(compute_local_z)                       \
                        X(compute_exact_thread_extent) X(compute_threads_x) X(compute_threads_y)   \
                            X(compute_threads_z) X(compute_wave_size) X(compute_pgm_rsrc1)         \
                                X(compute_allocated_vgprs) X(compute_fp16_overflow)                \
                                    X(compute_tidig_comp_cnt) X(compute_tgid_x_en)                 \
                                        X(compute_tgid_y_en) X(compute_tgid_z_en)                  \
                                            X(compute_tg_size_en) X(compute_lds_bytes)             \
                                                X(compute_native_subgroup_size)                    \
                                                    X(compute_wave64_exchange_width) X(            \
                                                        native_storage_format_support)     \
                                                        X(compute_storage_buffer_int64_atomics)    \
                                                            X(compute_packed_r11_storage)          \
                                                                X(compute_choices)                 \
                                                                    X(vertex_lds_dwords)           \
                                                                        X(numbers_invocations)
#define PROSPER_SHADER_RESOURCE_KEY_FIELDS(X)                                                      \
    X(cls)                                                                                         \
    X(format)                                                                                      \
    X(num_components)                                                                              \
    X(width)                                                                                       \
    X(height)                                                                                      \
    X(depth)                                                                                       \
    X(img_dim)                                                                                     \
    X(one_row)                                                                                     \
    X(beside_atomics)                                                                              \
    X(sample_count)                                                                                \
    X(declared_mip_levels) X(atomic_guest_tile_mode) X(materialized_mip_levels) X(in_mip_tail) X(compression_enabled) X(     \
        proven_zero_mip) X(cube_image) X(cube_array) X(binding) X(stride) X(one_record_tail_semantic)                          \
        X(atomic_x2_record_count) X(scalar_buffer_bounded) X(scalar_buffer_contract_valid) X(  \
            srt_offset) X(user_data_bytes) X(sgpr_base) X(fetch_pc) X(nested_raw_snapshot_bytes)   \
            X(raw_register_snapshot_bytes) X(                                                      \
                raw_offset_scalar_snapshot_bytes) X(raw_owned_wide_snapshot_bytes)                 \
                X(fetch_index_mode) X(table_index_count) X(table_entry_stride) X(table_index_sgpr) \
                    X(table_selector_mode) X(table_load_pc) X(table_contract_valid) X(             \
                        flat_base_sgpr) X(guest_table) X(heap_region) X(heap_records) X(heap_stride) X(bvh_box_grow) X(bvh_sort_enabled) X(null_bvh)            \
                        X(zero_record_raw) X(optional_null_raw_load) X(                            \
                            proven_null_guarded_raw_store) X(proven_null_nullable_raw_buffer)      \
                            X(gta5_cf9200_no_backing) X(selected_sbuffer_soffset) X(               \
                                selected_sbuffer_words) X(indirect_buffer_contract_tag)            \
                                X(indirect_buffer_binding_bytes) X(indirect_buffer_slot_count) X(  \
                                    indirect_buffer_header_bytes) X(indirect_buffer_slot_bytes)    \
                                    X(indirect_pointer_carrier_version) X(                         \
                                        indirect_pointer_proof_schema)                             \
                                        X(indirect_pointer_binding_bytes) X(                       \
                                            indirect_pointer_record_count)                         \
                                            X(indirect_pointer_segment_count) X(                   \
                                                indirect_pointer_segment_directory_byte_offset)    \
                                                X(indirect_pointer_proof_fingerprint) X(srgb)      \
                                                    X(depth_compare) X(depth_compare_func)         \
                                                        X(mag_filter) X(addr_u) X(addr_v) X(       \
                                                            border_color_type) X(gather_lod)       \
                                                            X(normalize_unnormalized_coordinates)  \
                                                                X(emitted_dst_sel)
// clang-format on

namespace prosper::gpu {
namespace {

constexpr size_t kTrackedPrograms = 4096;

struct Variants {
    ShaderCompileKey last;   // without its code: that would keep a retired analysis alive
    uint64_t count = 0;
    double compile_ms = 0;
    std::map<std::string, uint64_t> changed;
    std::map<uint64_t, ShaderCompileKey> by_module;   // the last key that gave each module
};
struct Total {
    uint64_t count = 0;
    double ms = 0;
    void add(double more) {
        ++count;
        ms += more;
    }
};
struct Inventory {
    std::mutex mutex;
    std::map<std::pair<ShaderProgramStage, uint64_t>, Variants> programs;
    Total compiles, refused, repeats, refused_repeats;
    std::map<std::string, Total> repeat_fields;   // which fields differed, as one list
};
Inventory& inventory() {
    static auto* const value = new Inventory;   // shader threads may outlive static destruction
    return *value;
}

const char* stage_name(ShaderProgramStage stage) {
    switch (stage) {
        case ShaderProgramStage::Vertex: return "vertex";
        case ShaderProgramStage::Fragment: return "fragment";
        case ShaderProgramStage::Compute: return "compute";
        default: return "other";
    }
}

std::string describe(ShaderProgramStage stage, uint64_t address, const Variants& row) {
    std::vector<std::pair<std::string, uint64_t>> fields(row.changed.begin(), row.changed.end());
    std::ranges::sort(fields, [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    char head[160];
    std::snprintf(head, sizeof head,
                  "program=0x%" PRIx64 " stage=%s variants=%" PRIu64 " compile-ms=%.0f changed=",
                  address, stage_name(stage), row.count, row.compile_ms);
    std::string line = head;
    for (size_t i = 0; i < fields.size() && i < 6; ++i)
        line += (i ? "," : "") + fields[i].first + ":" + std::to_string(fields[i].second);
    return line;
}

uint64_t module_hash(std::span<const uint32_t> words) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (const uint32_t word : words) hash = (hash ^ word) * 0x100000001b3ull;
    return hash;
}

bool print_compile_report() {
    const std::string report = shader_compile_report();
    if (!report.empty()) std::fprintf(stderr, "%s\n", report.c_str());
    return !report.empty();
}

bool same_words(const std::shared_ptr<const std::vector<uint32_t>>& a,
                const std::shared_ptr<const std::vector<uint32_t>>& b) {
    return a == b || (a && b && *a == *b);
}

}   // namespace

std::vector<std::string> shader_key_differences(const ShaderCompileKey& a,
                                                const ShaderCompileKey& b) {
    std::vector<std::string> names;
#define PROSPER_COMPARE(field)                                                                     \
    if (!(a.field == b.field)) names.emplace_back(#field);
    PROSPER_SHADER_KEY_FIELDS(PROSPER_COMPARE)
#undef PROSPER_COMPARE
    if (!same_words(a.code, b.code) || !same_words(a.chain_code, b.chain_code))
        names.emplace_back("code");
    append_resource_key_differences(a.resources, b.resources, names);
    if (names.empty() && !(a == b)) names.emplace_back("unlisted-field");
    return names;
}

void append_resource_key_differences(std::span<const ShaderResourceCompileKey> a,
                                     std::span<const ShaderResourceCompileKey> b,
                                     std::vector<std::string>& names) {
    if (a.size() != b.size()) {
        names.emplace_back("resource-count");
        return;
    }
    const auto any = [&](auto differs) {
        return !std::ranges::equal(a, b,
                                   [&](const auto& x, const auto& y) { return !differs(x, y); });
    };
    const size_t before = names.size();
#define PROSPER_COMPARE(field)                                                                     \
    if (any([](const auto& x, const auto& y) { return !(x.field == y.field); }))                   \
        names.emplace_back("resource." #field);
    PROSPER_SHADER_RESOURCE_KEY_FIELDS(PROSPER_COMPARE)
#undef PROSPER_COMPARE
    if (names.size() == before && !std::ranges::equal(a, b))
        names.emplace_back("resource.unlisted-field");
}

void note_shader_variant(uint64_t program_address, const ShaderCompileKey& key, double compile_ms,
                         std::span<const uint32_t> module) {
    if (!diagnostics::perf::enabled() || !program_address) return;
    static const bool registered = [] {
        diagnostics::register_census(nullptr, print_compile_report);
        return true;
    }();
    (void)registered;
    const uint64_t made = module_hash(module);
    std::string line;
    {
        auto& state = inventory();
        const std::scoped_lock lock(state.mutex);
        const std::pair id{key.stage, program_address};
        if (!state.programs.contains(id) && state.programs.size() >= kTrackedPrograms) return;
        auto& row = state.programs[id];
        if (row.count) {
            if (row.last.code_hash == key.code_hash) row.last.code = key.code;
            if (row.last.chain_code_hash == key.chain_code_hash)
                row.last.chain_code = key.chain_code;
            for (auto& name : shader_key_differences(row.last, key)) ++row.changed[name];
        }
        ++row.count;
        row.compile_ms += compile_ms;
        row.last = key;
        row.last.code.reset();
        row.last.chain_code.reset();
        state.compiles.add(compile_ms);
        if (module.empty()) state.refused.add(compile_ms);
        if (const auto had = row.by_module.find(made); had != row.by_module.end()) {
            // Code is compared by its hash: neither key keeps its words.
            std::string fields;
            for (const auto& name : shader_key_differences(had->second, row.last))
                fields += (fields.empty() ? "" : "+") + name;
            if (had->second.code_hash != key.code_hash) fields += "+code";
            if (fields.empty()) fields = "nothing (the module had left the cache)";
            (module.empty() ? state.refused_repeats : state.repeats).add(compile_ms);
            if (state.repeat_fields.size() < 1024 || state.repeat_fields.contains(fields))
                state.repeat_fields[fields].add(compile_ms);
        }
        if (row.by_module.size() < 64 || row.by_module.contains(made))
            row.by_module[made] = row.last;
        if (row.count == 16 || row.count == 64 || row.count == 256 || row.count == 1024)
            line = describe(key.stage, program_address, row);
    }
    if (!line.empty()) std::fprintf(stderr, "[perf-alarm] rule=shader-variants %s\n", line.c_str());
}

std::string shader_variant_line(uint64_t program_address) {
    auto& state = inventory();
    const std::scoped_lock lock(state.mutex);
    for (const auto& [id, row] : state.programs)
        if (id.second == program_address) return describe(id.first, id.second, row);
    return {};
}

std::string shader_compile_report() {
    auto& state = inventory();
    const std::scoped_lock lock(state.mutex);
    if (!state.compiles.count) return {};
    char text[400];
    std::snprintf(text, sizeof text,
                  "[shader-compiles] %" PRIu64 " compiles of %zu programs took %.0f ms; %" PRIu64
                  " (%.0f ms) gave a module the program already had; %" PRIu64
                  " (%.0f ms) were refused, %" PRIu64 " (%.0f ms) of them again",
                  state.compiles.count, state.programs.size(), state.compiles.ms,
                  state.repeats.count, state.repeats.ms, state.refused.count, state.refused.ms,
                  state.refused_repeats.count, state.refused_repeats.ms);
    std::string report = text;
    std::vector<std::pair<std::string, Total>> rows(state.repeat_fields.begin(),
                                                    state.repeat_fields.end());
    std::ranges::sort(rows, [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    for (size_t i = 0; i < rows.size() && i < 12; ++i) {
        std::snprintf(text, sizeof text,
                      "\n[shader-compiles]   repeated=%" PRIu64 " ms=%.0f only-changed=%.250s",
                      rows[i].second.count, rows[i].second.ms, rows[i].first.c_str());
        report += text;
    }
    // The programs that cost most, each with what differed between its compiles.
    std::vector<std::pair<double, std::string>> costly;
    for (const auto& [id, row] : state.programs)
        if (row.compile_ms >= 1000.0)
            costly.emplace_back(row.compile_ms, describe(id.first, id.second, row));
    std::ranges::sort(costly, std::greater{});
    for (size_t i = 0; i < costly.size() && i < 10; ++i)
        report += "\n[shader-compiles]   " + costly[i].second;
    return report;
}

void reset_shader_variants_for_test() {
    auto& state = inventory();
    const std::scoped_lock lock(state.mutex);
    state.programs.clear();
    state.compiles = state.refused = state.repeats = state.refused_repeats = {};
    state.repeat_fields.clear();
}

}   // namespace prosper::gpu
