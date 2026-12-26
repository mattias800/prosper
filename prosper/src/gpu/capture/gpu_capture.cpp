#ifndef _WIN32
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif

#include "gpu/capture/gpu_capture.hpp"
#include "diagnostics/perf/perf_ledger.hpp"  // #3891: capture re-realization is not a skip

#include <mutex>
#include "hle/fs/save_paths.hpp"   // the effective per-title /savedata0 dir (#2734)
#include "gpu/texture/bc_decode.hpp"
#include "gpu/diagnostics/diagnostic_selectors.hpp"
#include "build_revision.hpp"
#include "gpu/texture/guest_texture_layout.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_cf9200_contract.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_compute_contracts.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_packed_pointer.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_pointer_analysis.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/texture/tile.hpp"
#include "gpu/present/videoout_present.hpp"

#include "gpu/capture/capture_compute_policy.hpp"
#include "gpu/capture/capture_source_gate.hpp"   // #3807 replay placeholders

#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include <unordered_set>
#include <utility>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/uio.h>
#include <unistd.h>
#include "host/platform/posix_shim.hpp"
#endif
#include "gpu/capture/gpu_capture_internal.hpp"
#include "gpu/capture/gpu_capture_internal.hpp"
#include "gpu/capture/gpu_capture_internal.hpp"
#include "gpu/capture/gpu_capture_internal.hpp"

namespace prosper::gpu {
namespace {

CaptureRttSeedSnapshotReader g_rtt_seed_snapshot_reader;
ReplayRttSeedWriter g_rtt_seed_writer;
CaptureDsSeedSnapshotReader g_ds_seed_snapshot_reader;
ReplayDsSeedWriter g_ds_seed_writer;

const char* env_or_empty(const char* name) { const char* v = std::getenv(name); return v ? v : ""; }

using OperationIdentity = std::tuple<uint8_t, uint64_t, uint64_t>;

} // namespace

// Exported for test only (#2440): `max_blob_bytes()` caches in a `static`, so a test process can see
// exactly one value. The parse/clamp rules are the part worth asserting, so expose them purely.
uint64_t capture_blob_max_bytes_from_env_for_test(const char* env, std::string* note) {
    return blob_max_bytes_from_env(env, note);
}

void annotate_gpu_capture_scanout(GpuCaptureMetadata& metadata) {
    const uint64_t address = present_front_address();
    if (!address) return;
    char value[24];
    std::snprintf(value, sizeof(value), "0x%llx",
                  static_cast<unsigned long long>(address));
    const auto existing = std::find_if(metadata.renderer_env.begin(), metadata.renderer_env.end(),
        [](const auto& entry) { return entry.first == kGpuReplayScanoutAddressEnv; });
    if (existing == metadata.renderer_env.end())
        metadata.renderer_env.emplace_back(kGpuReplayScanoutAddressEnv, value);
    else
        existing->second = value;
}

void annotate_gpu_capture_save_roots(GpuCaptureMetadata& metadata) {
    const std::string effective = savedata0_root();
    const auto existing = std::find_if(metadata.renderer_env.begin(), metadata.renderer_env.end(),
        [](const auto& entry) { return entry.first == kGpuCaptureSave0Env; });
    if (existing == metadata.renderer_env.end())
        metadata.renderer_env.emplace_back(kGpuCaptureSave0Env, effective);
    else
        existing->second = effective;
}

uint64_t parse_gpu_replay_scanout_address(const char* value) {
    if (!value || !*value) return 0;
    char* end = nullptr;
    const uint64_t parsed = std::strtoull(value, &end, 0);
    return end && end != value && !*end ? parsed : 0;
}

uint64_t gpu_capture_resource_footprint(const ShaderResource& resource) {
    return resource_footprint(resource);
}

uint64_t gpu_capture_dcc_metadata_footprint(const ShaderResource& resource) {
    return dcc_metadata_footprint(resource);
}

// FNV-1a's prime with a basis of 1469598103934665603 (0x14650fb0739d0383) — the FNV-1a 64 offset
// basis with a digit dropped. **Do not "correct" it.** It is a sound 64-bit hash (the multiplier is
// odd, so the mixing is bijective) and nothing here claims FNV compliance, while the value is baked
// into every recorded capture, bundle manifest and `--inspect-only` seed hash in the project's
// evidence trail — changing it would invalidate all of them for a cosmetic gain. It is recorded
// here because the dropped digit reads as a typo, and because anyone verifying one of these hashes
// offline with a stock FNV-1a 64 gets a value that can never match and is liable to read the
// mismatch as "this buffer is not zero" (#1968, `docs/gpu/GRAPHICS.md` § Ruled out).
uint64_t gpu_capture_hash(const uint8_t* data, size_t size) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < size; ++i) { h ^= data[i]; h *= 1099511628211ull; }
    return h;
}

const char* shader_program_stage_name(ShaderProgramStage stage) {
    switch (stage) {
        case ShaderProgramStage::Vertex: return "vertex";
        case ShaderProgramStage::Fragment: return "fragment";
        case ShaderProgramStage::Compute: return "compute";
    }
    return "unknown";
}

const char* realization_failure_reason_name(RealizationFailureReason reason) {
    switch (reason) {
        case RealizationFailureReason::None: return "none";
        case RealizationFailureReason::Unknown: return "unknown";
        case RealizationFailureReason::MissingProgram: return "missing-program";
        case RealizationFailureReason::ShaderRecompile: return "shader-recompile";
        case RealizationFailureReason::DescriptorContract: return "descriptor-contract";
        case RealizationFailureReason::NoEffect: return "no-effect";
        case RealizationFailureReason::ZeroVertices: return "zero-vertices";
        case RealizationFailureReason::Filtered: return "filtered";
        case RealizationFailureReason::RetainedDrawNotSelected: return "retained-draw-not-selected";
        case RealizationFailureReason::IndirectArguments: return "indirect-arguments";
        case RealizationFailureReason::IndirectDependencies: return "indirect-dependencies";
        case RealizationFailureReason::ComputeBackendUnavailable:
            return "compute-backend-unavailable";
        case RealizationFailureReason::SuspiciousDispatchSkipped:
            return "suspicious-dispatch-skipped";
        case RealizationFailureReason::ComputeExecutionDeclined:
            return "compute-execution-declined";
    }
    return "unknown";
}

bool capture_draw_items(const std::vector<DrawItem>& items, const GpuCaptureMetadata& metadata,
                        const CaptureMemoryReader& reader, GpuCaptureFile& out, std::string& error,
                        const CaptureRttSeedReader& rtt_reader) {
    if (items.empty()) { error = "capture must contain at least one draw"; return false; }
    std::vector<SubmitOperation> operations;
    operations.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i)
        operations.push_back({SubmitOperationKind::Draw, static_cast<size_t>(items[i].draw_index),
                              items[i].command_order});
    return capture_submit_items(items, {}, operations, metadata, reader, out, error, rtt_reader);
}

bool capture_gpustate_selected_draw(const GpuState& state, const DrawItem& draw,
                                    const GpuCaptureMetadata& metadata,
                                    uint64_t resource_limit_bytes,
                                    GpuCaptureFile& out, std::string& error) {
    const std::vector<SubmitOperation> operations{
        {SubmitOperationKind::Draw, static_cast<size_t>(draw.draw_index), draw.command_order}};
    return capture_submit_items({draw}, {}, operations, metadata,
                                ordered_gpustate_capture_reader(state), out, error,
                                g_rtt_seed_reader, {}, {}, resource_limit_bytes);
}

bool capture_gpustate_submit(const GpuState& state, uint64_t submit_no,
                             uint32_t width, uint32_t height,
                             const GpuCaptureMetadata& metadata,
                             GpuCaptureFile& out, std::string& error,
                             uint64_t resource_limit_bytes) {
    const bool caplog = std::getenv("PROSPER_GPU_CAPTURE_LOG") != nullptr;
    std::vector<OperationRealizationFailure> failures, compute_failures;
    if (caplog) std::fprintf(stderr, "[cap] realize_gpustate_draws...\n");
    const prosper::diagnostics::perf::SuppressDrawDropCounting not_live_draws;  // #3951: re-realization
    std::vector<DrawItem> draws = realize_gpustate_draws(state, 0x10000, 1.0f, 1.0f, &failures);
    // Menu full-submit capture reconstructs the failed draws in this callback rather than using
    // the ordered executor's capture trace. Sample immediately after that realization, with a
    // distinct log label: these bytes are from capture time, not proven draw-execution time.
    if (const char* spec = std::getenv("PROSPER_CAPTURE_FAILED_INPUTS_PROGRAM")) {
        char* end = nullptr;
        errno = 0;
        const unsigned long long program = std::strtoull(spec, &end, 0);
        if (!errno && end && end != spec && !*end && program) {
            for (auto& failure : failures) {
                const bool matches = std::any_of(
                    failure.stages.begin(), failure.stages.end(),
                    [program](const auto& stage) { return stage.program_addr == program; });
                if (!matches) continue;
                const bool complete = snapshot_failed_draw_input_buffers(failure, program);
                std::fprintf(stderr,
                             "[failed-input-snapshot] capture-time submit=%llu draw=%zu "
                             "program=0x%llx %s\n",
                             static_cast<unsigned long long>(submit_no), failure.index,
                             program, complete ? "captured" : "declined");
            }
        }
    }
    if (caplog) std::fprintf(stderr, "[cap] realize draws=%zu; realize_compute_dispatches...\n", draws.size());
    const prosper::diagnostics::perf::SuppressDispatchSkipCounting not_live;  // #3891: re-realization, not a skip
    std::vector<ComputeItem> computes = realize_compute_dispatches(state, submit_no, &compute_failures);
    if (caplog) std::fprintf(stderr, "[cap] realize computes=%zu; plan_submit_operations...\n", computes.size());
    failures.insert(failures.end(), std::make_move_iterator(compute_failures.begin()),
                    std::make_move_iterator(compute_failures.end()));
    GpuCaptureMetadata actual = metadata;
    actual.width = width;
    actual.height = height;
    actual.submit_index = submit_no;
    auto ops = plan_submit_operations(state);
    if (caplog) std::fprintf(stderr, "[cap] ops=%zu; capture_submit_items...\n", ops.size());
    // Raw guest memory is normally authoritative. A live renderer-owned target is the exception:
    // ordered DMA reads its host pixels, so overlay those exact bytes into the pre-submit closure.
    CaptureMemoryReader ordered_reader = ordered_gpustate_capture_reader(state);
    return capture_submit_items(draws, computes, ops, actual, ordered_reader, out, error,
                                g_rtt_seed_reader, failures, state.dma_copies,
                                resource_limit_bytes, compute_gds_backing(),
                                compute_gds_size());
}

bool capture_gpustate_target_submit(const GpuState& state, uint64_t submit_no,
                                    uint32_t width, uint32_t height,
                                    uint32_t target_width, uint32_t target_height,
                                    const GpuCaptureMetadata& metadata,
                                    GpuCaptureFile& out, std::string& error) {
    const prosper::diagnostics::perf::SuppressDrawDropCounting not_live_draws;  // #3951: re-realization
    std::vector<DrawItem> draws = realize_gpustate_draws(state);
    draws.erase(std::remove_if(draws.begin(), draws.end(), [&](const DrawItem& draw) {
        return draw.color0_width != target_width || draw.color0_height != target_height;
    }), draws.end());
    std::vector<SubmitOperation> operations;
    operations.reserve(draws.size());
    for (const auto& draw : draws)
        operations.push_back({SubmitOperationKind::Draw, static_cast<size_t>(draw.draw_index),
                              draw.command_order});
    for (size_t i = 0; i < state.dma_copies.size(); ++i)
        operations.push_back({SubmitOperationKind::DmaCopy, i,
                              state.dma_copies[i].command_order});
    std::stable_sort(operations.begin(), operations.end(), [](const auto& a, const auto& b) {
        return a.command_order < b.command_order;
    });
    GpuCaptureMetadata actual = metadata;
    actual.width = width; actual.height = height; actual.submit_index = submit_no;
    return capture_submit_items(draws, {}, operations, actual,
                                ordered_gpustate_capture_reader(state),
                                out, error, g_rtt_seed_reader, {}, state.dma_copies, 0,
                                compute_gds_backing(), compute_gds_size());
}

bool write_gpu_capture(const std::string& path, const GpuCaptureFile& c, std::string& error) {
    std::vector<uint8_t> bytes;
    if (!serialize_gpu_capture(c, bytes, error)) return false;
    std::filesystem::path target(path), temp = target; temp += ".tmp";
    std::error_code ec; if (target.has_parent_path()) std::filesystem::create_directories(target.parent_path(), ec);
    std::ofstream f(temp, std::ios::binary | std::ios::trunc);
    if (!f || !f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        error = "cannot write capture temporary file"; return false;
    }
    f.close(); std::filesystem::rename(temp, target, ec);
    if (ec) { std::filesystem::remove(target, ec); ec.clear(); std::filesystem::rename(temp, target, ec); }
    if (ec) { error = "cannot install capture file: " + ec.message(); return false; }
    return true;
}

bool read_gpu_capture(const std::string& path, GpuCaptureFile& c, std::string& error) {
    error.clear(); std::error_code ec; uint64_t size = std::filesystem::file_size(path, ec);
    if (ec || size > kMaxFileBytes || size > std::numeric_limits<size_t>::max()) { error = "invalid capture file size"; return false; }
    std::vector<uint8_t> bytes(static_cast<size_t>(size)); std::ifstream f(path, std::ios::binary);
    if (!f || !f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        error = "cannot read capture file"; return false;
    }
    return deserialize_gpu_capture(bytes, c, error);
}

namespace {

// Shared byte/descriptor normalization. Strict admission stays interleaved at its original
// per-item positions, so later metadata errors do not hide an earlier execution refusal.
class CaptureNormalizer {
public:
    CaptureNormalizer(const GpuCaptureFile& capture, GpuReplayFrame& frame, std::string& message)
        : c(capture), out(frame), error(message) {}

    bool initialize() {
        if (!validate_dma_copies(c, error) ||
            (c.format_version >= 7u && !validate_failure_diagnostics(c, error)))
            return false;
        out.metadata = c.metadata;
        out.blobs = c.blobs;
        out.rtt_seeds = c.rtt_seeds;
        out.ds_seeds = c.ds_seeds;
        out.raw_shader_versions = c.raw_shader_versions;
        out.failure_diagnostics = c.failure_diagnostics;
        out.resource_provenance = c.resource_provenance;
        out.failure_diagnostics_available = c.failure_diagnostics_available;
        out.expected_output_valid = c.expected_output_valid;
        out.expected_output_hash = c.expected_output_hash;
        out.expected_output_bytes = c.expected_output_bytes;
        size_t resource_reference_count = 0;
        for (const auto& draw : c.draws)
            for (const GpuCapturedTable* table : {&draw.vrt, &draw.prt})
                for (const auto& resource : table->resources)
                    resource_reference_count += 1u + resource.resource.table_entries.size();
        for (const auto& compute : c.computes)
            for (const auto& resource : compute.resources.resources)
                resource_reference_count += 1u + resource.resource.table_entries.size();
        resource_reference_count += c.dma_copies.size() * 2;
        out.resource_instances.reserve(resource_reference_count * 2);
        return true;
    }
    bool bind_range(uint32_t blob_index, uint64_t blob_offset, uint64_t guest_addr, uint64_t need,
                    uint8_t*& host_data, uint64_t& host_data_size, const char* invalid_error,
                    const char* exceeds_error, const char* offset_error,
                    uint64_t* prefix_bytes = nullptr) {
        if (blob_index == 0xFFFFFFFFu) return true;
        if (blob_index >= out.blobs.size() || blob_offset > out.blobs[blob_index].bytes.size()) {
            error = invalid_error; return false;
        }
        const auto& blob = out.blobs[blob_index].bytes;
        if (need > blob.size() - blob_offset) { error = exceeds_error; return false; }
        if (blob_offset > guest_addr) { error = offset_error; return false; }
        const uint64_t logical_base = guest_addr - blob_offset;
        const auto key = std::make_pair(blob_index, logical_base);
        auto [it, inserted] = instance_by_version_and_base.emplace(key, out.resource_instances.size());
        if (inserted)
            out.resource_instances.push_back({logical_base, blob_index, blob});
        auto& instance = out.resource_instances[it->second].bytes;
        host_data = instance.data() + blob_offset;
        host_data_size = need;
        if (prefix_bytes) *prefix_bytes = blob_offset;
        return true;
    }
    bool table(const GpuCapturedTable& src, bool allow_packed_pointer,
               std::shared_ptr<ShaderResourceTable>& dst) {
        if (!src.present) { dst.reset(); return src.resources.empty(); }
        dst = std::make_shared<ShaderResourceTable>();
        for (const auto& x : src.resources) {
            ShaderResource r = x.resource; r.host_data = nullptr; r.host_data_size = 0;
            r.host_data_prefix_bytes = 0;
            for (ShaderBufferTableEntry& entry : r.table_entries) {
                entry.host_data = nullptr;
                entry.host_data_size = 0;
            }
            if (r.table_index_count) {
                if (!valid_shader_buffer_table_contract(r) ||
                    x.table_entry_blobs.size() != r.table_entries.size()) {
                    error = "invalid buffer descriptor-table replay contract";
                    return false;
                }
                for (size_t index = 0; index < r.table_entries.size(); ++index) {
                    ShaderBufferTableEntry& entry = r.table_entries[index];
                    const auto& backing = x.table_entry_blobs[index];
                    if (!bind_range(
                            backing.blob_index, backing.blob_offset, entry.gpu_addr,
                            entry.size, entry.host_data, entry.host_data_size,
                            "buffer descriptor-table entry references an invalid capture blob",
                            "buffer descriptor-table entry exceeds its capture blob",
                            "buffer descriptor-table entry blob offset exceeds its logical address"))
                        return false;
                }
                dst->resources.push_back(std::move(r));
                continue;
            }
            if (x.source_unavailable) {
                // The live renderer bound its all-zero fallback and read no guest bytes (#3807).
                // Publish exactly that: no backing, and a mark the draw path's source gate honours
                // whatever this process has mapped at the address.
                if (!valid_source_unavailable_record(x)) {
                    error = "invalid unavailable-source placeholder in replay";
                    return false;
                }
                r.replay_source_unavailable = true;
                dst->resources.push_back(std::move(r));
                continue;
            }
            const uint64_t captured_footprint = x.captured_size ? x.captured_size
                : (c.format_version >= 28 ? resource_footprint(r) : legacy_resource_footprint(r));
            if (r.scalar_buffer_dword_count) {
                const uint64_t binding_bytes = shader_resource_buffer_binding_bytes(r);
                if (!binding_bytes || x.captured_size < binding_bytes) {
                    error = "scalar-buffer replay span is shorter than its bound";
                    return false;
                }
            }
            // v1-v27 captured linear images tightly. Preserve that bounded backing so old files stay
            // readable, but derive the real guest pitch for best-effort replay of every retained row.
            if (c.format_version < 28 && r.cls == ResourceClass::Texture && r.img_dim == 1u &&
                r.tile_mode == static_cast<uint32_t>(TileMode::Linear) &&
                !r.compression_enabled && !bc_block_bytes(r.format)) {
                uint32_t bpt = data_format_bytes(r.format) *
                               (r.num_components ? r.num_components : 1u);
                const bool f16 = r.format == DataFormat::Float16 &&
                                 (bpt == 2 || bpt == 4 || bpt == 8);
                if (bpt == 0 || (bpt > 4 && !f16)) bpt = 4;
                r.linear_row_pitch_bytes = resolved_linear_row_pitch(
                    r, r.width ? r.width : 4u, bpt);
            }
            r.dcc_metadata_size = x.metadata_size;
            r.dcc_metadata_host_data = nullptr;
            r.dcc_metadata_host_data_size = 0;
            if (!x.internal_bytes.empty()) {
                const bool gds = is_compute_internal_gds(r);
                const bool packed = c.format_version >= 51u &&
                    is_gta5_packed_pointer_serialized_shadow(
                        r, x.internal_bytes.data(), x.internal_bytes.size());
                const bool relocated = c.format_version >= 53u &&
                    is_indirect_pointer_relocation_serialized(
                        r, x.internal_bytes.data(), x.internal_bytes.size());
                if ((!allow_packed_pointer && (packed || relocated)) ||
                    (!gds && !packed && !relocated)) {
                    error = "invalid compute internal replay state";
                    return false;
                }
                size_t instance_index = 0;
                if (packed || relocated) {
                    instance_index = out.resource_instances.size();
                    out.resource_instances.push_back({0, 0xFFFFFFFFu, x.internal_bytes});
                } else {
                    auto [it, inserted] = internal_instance_by_binding.emplace(
                        r.binding, out.resource_instances.size());
                    if (inserted)
                        out.resource_instances.push_back({0, 0xFFFFFFFFu, x.internal_bytes});
                    instance_index = it->second;
                    auto& instance = out.resource_instances[instance_index].bytes;
                    if (!inserted && instance != x.internal_bytes) {
                        error = "compute GDS resources disagree on initial state";
                        return false;
                    }
                }
                auto& instance = out.resource_instances[instance_index].bytes;
                r.host_data = instance.data();
                r.host_data_size = instance.size();
            } else if (!bind_range(x.blob_index, x.blob_offset, r.gpu_addr, captured_footprint,
                            r.host_data, r.host_data_size,
                            "resource references an invalid capture blob",
                            "resource footprint exceeds capture blob",
                            "resource blob offset exceeds its logical address",
                            &r.host_data_prefix_bytes)) return false;
            if (!bind_range(x.metadata_blob_index, x.metadata_blob_offset, r.metadata_addr,
                            x.metadata_size, r.dcc_metadata_host_data,
                            r.dcc_metadata_host_data_size,
                            "resource DCC metadata references an invalid capture blob",
                            "resource DCC metadata exceeds capture blob",
                            "resource DCC metadata blob offset exceeds its logical address"))
                return false;
            dst->resources.push_back(r);
        }
        return true;
    }
    bool restore_owned_raw_inputs(const std::shared_ptr<ShaderResourceTable>& resources,
                                  const GpuCapturedTable& captured_table, uint32_t raw_index) {
        const bool marked = resources && std::any_of(
            resources->resources.begin(), resources->resources.end(),
            [](const auto& resource) { return resource.owned_raw_snapshot_bytes != 0u; });
        if (raw_index >= c.raw_shader_versions.size()) {
            if (marked) {
                error = "owned wide replay lacks exact raw shader provenance";
                return false;
            }
            return true; // Older unmarked captures retain their historical stored-module route.
        }
        const auto& raw = c.raw_shader_versions[raw_index].words;
        std::vector<Rdna2Inst> decoded;
        const size_t consumed = rdna2_walk(raw.data(), raw.size(), decoded);
        // The normal compile span can include a proven constant table after END. Match that same
        // bounded span instead of treating data words as instructions or bypassing their proof.
        const bool complete = consumed &&
            rdna2_recompile_code_span(raw.data(), raw.size()) == raw.size();
        const auto required = rdna2_owned_raw_wide_data_loads(decoded);
        // Noncanonical trailing bytes cannot erase executable-prefix obligations merely by
        // removing the serialized marker. They invalidate provenance for those required PCs.
        if (((marked || !required.empty()) && !complete) || (!required.empty() && !resources)) {
            error = "owned wide replay lacks complete raw shader or resource table";
            return false;
        }
        if (!resources) return true;
        for (const auto& resource : resources->resources)
            if (resource.owned_raw_snapshot_bytes &&
                !std::binary_search(required.begin(), required.end(), resource.fetch_pc)) {
                error = std::format("owned wide replay obligation is not proven by its raw shader "
                                    "(hash {:x}, {} dwords, load at pc {}, {} proven)",
                                    c.raw_shader_versions[raw_index].content_hash, raw.size(),
                                    resource.fetch_pc, required.size());
                return false;
            }
        for (uint32_t pc : required) {
            const auto load = rdna2_decode_one(raw.data() + pc, raw.size() - pc);
            const uint32_t bytes = load.opcode == 0x2u ? 16u : 32u;
            const auto* source = owned_raw_snapshot_at(*resources, pc, bytes);
            if (!source) {
                error = "owned wide replay has missing, malformed or incomplete exact-PC backing";
                return false;
            }
            const auto index = static_cast<size_t>(source - resources->resources.data());
            const auto& captured = captured_table.resources[index];
            if (captured.blob_index >= c.blobs.size() || captured.blob_offset != 0u ||
                c.blobs[captured.blob_index].bytes_read < bytes) {
                error = "owned wide replay source exceeds the actually observed capture bytes";
                return false;
            }
            // Replay's blob owner lives outside the table. Restore a per-draw table owner too,
            // so a later capture cannot fall back to guest bytes or merge distinct observations.
            auto owner = std::make_shared<std::vector<uint8_t>>(source->host_data,
                                                               source->host_data + bytes);
            auto& resource = resources->resources[index];
            resource.host_data = owner->data();
            resource.host_data_size = owner->size();
            resource.owned_raw_snapshot_bytes = bytes;
            resources->owned_host_data.push_back(std::move(owner));
            resources->owned_raw_snapshot_requirements.emplace_back(pc, bytes);
        }
        return true;
    }
    bool restore_nested_inputs(const std::shared_ptr<ShaderResourceTable>& resources,
                               const GpuCapturedTable& captured_table, uint32_t raw_index,
                               WaveWidth width, bool compute_x2 = false) {
        const bool marked = resources && std::any_of(resources->resources.begin(),
            resources->resources.end(), [](const auto& resource) {
                return resource.owned_nested_snapshot_bytes != 0u;
            });
        if (raw_index >= c.raw_shader_versions.size()) {
            if (marked) {
                error = "owned nested replay lacks exact raw shader provenance";
                return false;
            }
            return true;
        }
        const auto& raw = c.raw_shader_versions[raw_index].words;
        std::vector<Rdna2Inst> decoded;
        const size_t consumed = rdna2_walk(raw.data(), raw.size(), decoded);
        const auto chains = compute_x2 ? rdna2_owned_raw_x2_chains(decoded)
                                       : rdna2_owned_nested_wide_chains(decoded);
        const auto numeric =
            compute_x2 ? std::vector<uint32_t>{} : rdna2_raw_nested_numeric_loads(decoded, width);
        if (std::any_of(numeric.begin(), numeric.end(), [&](uint32_t pc) {
                return std::none_of(chains.begin(), chains.end(),
                    [pc](const auto& chain) { return chain.child_pc == pc; });
            })) {
            error = "nested numeric replay lacks original one-hop no-writer authority";
            return false;
        }
        if ((marked || !chains.empty()) && (!consumed ||
                rdna2_recompile_code_span(raw.data(), raw.size()) != raw.size() || !resources)) {
            error = "owned nested replay lacks complete original shader or resource table";
            return false;
        }
        if (!resources) return true;
        std::map<uint32_t, uint32_t> widths;
        for (const auto& chain : chains)
            for (const auto [pc, width] : {std::pair{chain.parent_pc, chain.parent_bytes},
                                          std::pair{chain.child_pc, chain.child_bytes}}) {
                const auto [it, inserted] = widths.emplace(pc, width);
                if (!inserted && it->second != width) {
                    error = "owned nested replay has conflicting original widths";
                    return false;
                }
            }
        for (const auto& resource : resources->resources)
            if (resource.owned_nested_snapshot_bytes && (!widths.contains(resource.fetch_pc) ||
                    widths.at(resource.fetch_pc) != resource.owned_nested_snapshot_bytes)) {
                error = "owned nested replay obligation is not proven by original shader";
                return false;
            }
        for (const auto& [pc, width] : widths) {
            const auto* source = owned_nested_snapshot_at(*resources, pc, width);
            if (!source) {
                error = "owned nested replay lacks exact-PC owned shape";
                return false;
            }
            const size_t index = static_cast<size_t>(source - resources->resources.data());
            const auto& captured = captured_table.resources[index];
            if (captured.blob_index >= c.blobs.size() || captured.blob_offset != 0u ||
                c.blobs[captured.blob_index].bytes_read < width) {
                error = "owned nested replay exceeds actually observed bytes";
                return false;
            }
        }
        for (const auto& chain : chains) {
            const auto* parent = owned_nested_snapshot_at(*resources, chain.parent_pc, chain.parent_bytes);
            const auto* child = owned_nested_snapshot_at(*resources, chain.child_pc, chain.child_bytes);
            uint64_t pointer = 0;
            std::memcpy(&pointer, parent->host_data, sizeof(pointer));
            if (child->gpu_addr < chain.child_offset ||
                pointer != child->gpu_addr - chain.child_offset) {
                error = "owned nested replay parent and child observations disagree";
                return false;
            }
        }
        for (const auto& [pc, width] : widths) {
            auto* source = const_cast<ShaderResource*>(owned_nested_snapshot_at(*resources, pc, width));
            auto owner = std::make_shared<std::vector<uint8_t>>(source->host_data,
                                                               source->host_data + width);
            source->host_data = owner->data();
            source->host_data_size = owner->size();
            resources->owned_host_data.push_back(std::move(owner));
            resources->owned_nested_snapshot_requirements.emplace_back(pc, width);
        }
        return true;
    }
    bool normalize_draw(const GpuCapturedDraw& x, DrawItem& d) {
        if (!x.ps_launch_rsrc1.canonical()) {
            error = "invalid realized-draw RSRC1_PS evidence";
            return false;
        }
        if (!x.ps_float_flags.canonical()) {
            error = "invalid realized-draw fragment float flags";
            return false;
        }
        if (!x.vertex_float_mode.canonical()) {
            error = "invalid realized-draw graphics float mode";
            return false;
        }
        if (!x.ps_float_mode.canonical() || !x.float_transport.canonical()) {
            error = "invalid realized-draw fragment float mode";
            return false;
        }
        if (!x.fragment_wave_config_available && x.ps_wave32) {
            error = "invalid realized-draw fragment wave config";
            return false;
        }
        if (!x.ps_entry.canonical() || !x.ps_raster_launch.canonical()) {
            error = "invalid realized-draw fragment entry evidence";
            return false;
        }
        d.vs = x.vs;
        d.gs = x.gs;
        d.fs = x.fs;
        d.ps = x.ps; d.vertex_count = x.vertex_count;
        d.instance_count = x.instance_count;
        d.raw_draw_count = x.raw_draw_count; d.raw_indexed = x.raw_indexed;   // #1256
        d.raw_draw_modifier = x.raw_draw_modifier;
        d.vertex_offset = x.vertex_offset;
        d.indices = x.indices; d.color0_base = x.color0_base;
        d.color0_width = x.color0_width; d.color0_height = x.color0_height;
        d.color1_base = x.color1_base;
        d.color1_width = x.color1_width; d.color1_height = x.color1_height;
        d.color_targets = x.color_targets;
        d.color_targets[0].mirror_named_identity(d.color0_base, d.color0_width,
                                                  d.color0_height);
        d.color_targets[1].mirror_named_identity(d.color1_base, d.color1_width,
                                                  d.color1_height);
        d.draw_index = x.draw_index; d.command_order = x.command_order;
        d.vs_raw_shader_index = x.vs_raw_shader_index;
        d.fs_raw_shader_index = x.fs_raw_shader_index;
        d.vs_chain_raw_shader_index = x.vs_chain_raw_shader_index;
        d.vertex_lds_dwords = x.vertex_lds_dwords;
        d.pixel_inputs = x.pixel_inputs;
        d.system_inputs = x.system_inputs;
        d.has_pixel_inputs = x.has_pixel_inputs;
        d.has_system_inputs = x.has_system_inputs;
        d.fragment_wave_config_available = x.fragment_wave_config_available;
        d.ps_wave32 = x.ps_wave32;
        d.ps_float_mode = x.ps_float_mode;
        d.vertex_float_mode = x.vertex_float_mode;
        d.ps_float_flags = x.ps_float_flags;
        d.ps_launch_rsrc1 = x.ps_launch_rsrc1;
        d.ps_entry = x.ps_entry;
        d.ps_raster_launch = x.ps_raster_launch;
        d.float_transport = x.float_transport;
        d.ngg_subgroup = x.ngg_subgroup;   // v72 (#3135 P5)
        if (!table(x.vrt, false, d.vrt) || !table(x.prt, false, d.prt)) return false;
        return true;
    }
    bool admit_draw(const GpuCapturedDraw& x, DrawItem& d) {
        // A merged-NGG draw's vertex stage is its stored description, not a native module compiled
        // from the raw chain, so the raw vertex-stage obligations below do not apply to it.
        const bool ngg = x.ngg_subgroup != nullptr;
        if (!ngg && x.vs_chain_raw_shader_index != UINT32_MAX) {
            const auto* prolog = x.vs_raw_shader_index < c.raw_shader_versions.size()
                ? &c.raw_shader_versions[x.vs_raw_shader_index].words : nullptr;
            const auto* main = x.vs_chain_raw_shader_index < c.raw_shader_versions.size()
                ? &c.raw_shader_versions[x.vs_chain_raw_shader_index].words : nullptr;
            if (rdna2_vertex_chain_has_owned_raw_wide_inputs(
                    prolog ? prolog->data() : nullptr, prolog ? prolog->size() : 0u,
                    main ? main->data() : nullptr, main ? main->size() : 0u, d.vrt.get())) {
                error = "owned raw wide replay inputs require a direct vertex stage";
                return false;
            }
        }
        if ((!ngg && !restore_owned_raw_inputs(d.vrt, x.vrt, x.vs_raw_shader_index)) ||
            !restore_owned_raw_inputs(d.prt, x.prt, x.fs_raw_shader_index))
            return false;
        // A geometry draw records its width. A vertex launch's is not recorded (#5677): the 64-lane
        // answer demands less than the unknown one, and realization has already refused a draw that
        // needed more.
        if (!restore_nested_inputs(d.vrt, x.vrt, x.vs_raw_shader_index,
                                   ngg ? wave_width(x.ngg_subgroup->wave_lanes)
                                       : WaveWidth::Wave64) ||
            !restore_nested_inputs(d.prt, x.prt, x.fs_raw_shader_index,
                                   !x.fragment_wave_config_available ? WaveWidth::Unknown
                                   : x.ps_wave32                     ? WaveWidth::Wave32
                                                                     : WaveWidth::Wave64))
            return false;
        if (x.vs_chain_raw_shader_index != UINT32_MAX && d.vrt &&
            !d.vrt->owned_nested_snapshot_requirements.empty()) {
            error = "owned nested replay requires a direct vertex stage"; return false;
        }
        if (d.vrt) {
            d.vrt->vertices_per_instance = d.vertex_count;
            d.vrt->instances = d.instance_count;
        }
        // A stored native module or a historical format cannot replace the full logical-wave
        // observation required by this original program. Re-derive the obligation from code.
        const auto needs_wave_owner = [&](uint32_t raw_index, bool vertex, uint32_t& pc) {
            pc = UINT32_MAX;
            if (raw_index == UINT32_MAX) {
                if (vertex && x.vs_chain_raw_shader_index != UINT32_MAX) {
                    error = "logical-wave replay linked vertex provenance unavailable stage=vs";
                    return false;
                }
                return true;   // legacy stored stage has no raw observation
            }
            if (raw_index >= c.raw_shader_versions.size()) {
                error = "logical-wave replay original raw index unavailable stage=" +
                        std::string(vertex ? "vs" : "fs");
                return false;
            }
            const auto& code = c.raw_shader_versions[raw_index].words;
            std::vector<Rdna2Inst> decoded;
            const auto inventory = [&](const std::vector<uint32_t>& original, const char* stage,
                                       std::vector<Rdna2Inst>& instructions) {
                uint32_t unavailable_pc = UINT32_MAX;
                if (rdna2_recompile_executable_instructions(original.data(), original.size(),
                                                            instructions, unavailable_pc))
                    return true;
                error =
                    "logical-wave replay original decode unavailable stage=" + std::string(stage) +
                    " pc=" +
                    (unavailable_pc == UINT32_MAX ? "unavailable" : std::to_string(unavailable_pc));
                return false;
            };
            if (vertex && x.vs_chain_raw_shader_index != UINT32_MAX) {
                const auto prolog = rdna2_vertex_prolog_info(code.data(), code.size());
                if (!prolog.valid || x.vs_chain_raw_shader_index >= c.raw_shader_versions.size() ||
                    rdna2_walk(code.data(), prolog.prefix_dwords, decoded) !=
                        prolog.prefix_dwords ||
                    decoded.empty() ||
                    std::any_of(decoded.begin(), decoded.end(), [&](const auto& in) {
                        if (in.fmt == Rdna2Format::SOP1 && in.opcode >= kSop1OpcodeSetpcB64 &&
                            in.opcode <= kSop1OpcodeRfeB64)
                            return true;
                        if (in.fmt == Rdna2Format::SOPK &&
                            (in.opcode == kSopkOpcodeCallB64 ||
                             in.opcode == kSopkOpcodeSubvectorLoopBegin ||
                             in.opcode == kSopkOpcodeSubvectorLoopEnd))
                            return true;
                        if (in.fmt == Rdna2Format::SOPP &&
                            (in.opcode == 0x11 || in.opcode == kSoppOpcodeTrap ||
                             (in.opcode >= kSoppOpcodeCbranchCdbgsys &&
                              in.opcode <= kSoppOpcodeCbranchCdbgsysAndUser)))
                            return true;
                        if (in.fmt != Rdna2Format::SOPP || !sopp_opcode_is_direct_branch(in.opcode))
                            return false;
                        const int64_t target = int64_t(in.pc) + in.len_dwords + in.simm16;
                        return target != int64_t(prolog.prefix_dwords) &&
                               std::none_of(decoded.begin(), decoded.end(), [&](const auto& at) {
                                   return target == int64_t(at.pc);
                               });
                    })) {
                    error = "logical-wave replay linked vertex provenance unavailable stage=vs";
                    return false;
                }
                std::vector<Rdna2Inst> main;
                if (!inventory(c.raw_shader_versions[x.vs_chain_raw_shader_index].words, "vs-chain",
                               main))
                    return false;
                // Inventory both linked components, including cross-component READFIRST uses.
                // The recognized terminal s[6:7] transfer is replaced by fallthrough exactly as
                // in recompile_vertex_chain; never exempt an arbitrary declared chain index.
                for (auto& in : main) in.pc += static_cast<uint32_t>(prolog.prefix_dwords);
                decoded.insert(decoded.end(), main.begin(), main.end());
            } else if (!inventory(code, vertex ? "vs" : "fs", decoded))
                return false;
            // The width the live draw was routed by (realize_draw_item): a fragment launch that
            // recorded its wave configuration and asked for 64 lanes, compiled at 64. Anything
            // else, including a capture too old to have recorded it, keeps the default answer.
            // A capture does not record the vertex launch's width. The 64-lane answer is the weaker
            // demand, and realization has already refused a draw that needed the stronger one.
            bool wave64 = vertex;
            if (!vertex && x.fragment_wave_config_available && !x.ps_wave32) {
                std::vector<Rdna2Inst> walked;
                const size_t consumed = rdna2_walk(code.data(), code.size(), walked);
                wave64 = rdna2_fragment_compiles_wave64(code.data(), consumed);
            }
            const auto required = rdna2_raw_wave_wide_data_loads(
                decoded, wave64 ? WaveWidth::Wave64
                         : !vertex && x.fragment_wave_config_available && x.ps_wave32
                             ? WaveWidth::Wave32
                             : WaveWidth::Unknown);
            if (!required.empty()) pc = required.front();
            return true;
        };
        for (bool vertex : {true, false}) {
            if (vertex && ngg) continue;
            uint32_t pc = UINT32_MAX;
            if (!needs_wave_owner(vertex ? x.vs_raw_shader_index : x.fs_raw_shader_index, vertex,
                                  pc))
                return false;
            if (pc != UINT32_MAX &&
                (!x.owned_waves ||
                 !(vertex ? x.owned_waves->vertex_pending : x.owned_waves->fragment_pending))) {
                error = "logical-wave replay lacks original exact-PC window owners stage=" +
                        std::string(vertex ? "vs" : "fs") + " pc=" + std::to_string(pc);
                return false;
            }
        }
        if (x.owned_waves) {
            if (x.vs_chain_raw_shader_index != UINT32_MAX ||
                (!x.owned_waves->vertex_pending && !x.owned_waves->fragment_pending)) {
                error = "owned logical-wave replay lacks a direct stage contract";
                return false;
            }
            auto owner = std::make_shared<GraphicsOwnedWaveDraw>(*x.owned_waves);
            owner->has_pixel_inputs = d.has_pixel_inputs;
            owner->pixel_inputs = d.pixel_inputs;
            owner->fragment_float_mode = d.ps_float_mode;
            owner->fragment_float_flags = d.ps_float_flags;
            if (owner->vertex_pending) {
                if (!d.vs_words().empty() ||
                    owner->vertex.assembly != GraphicsWaveAssembly::VertexDrawOrder ||
                    owner->vertex.packets.empty() || owner->vertex.packets.size() > 64u ||
                    owner->vertex.packets.size() != owner->vertex.invocations.size() ||
                    x.vs_raw_shader_index >= c.raw_shader_versions.size()) {
                    error = "owned vertex-wave replay lacks exact raw stage provenance";
                    return false;
                }
                const uint64_t vertices = d.indices.empty() ? d.vertex_count : d.indices.size();
                if (!vertices || vertices != d.vertex_count || !d.instance_count ||
                    vertices > 4096u || d.instance_count > 64u ||
                    vertices * d.instance_count != owner->vertex.packets.size() * uint64_t(64)) {
                    error = "owned vertex-wave replay draw domain disagrees";
                    return false;
                }
                for (size_t wave = 0; wave < owner->vertex.invocations.size(); ++wave)
                    for (uint32_t lane = 0; lane < 64u; ++lane) {
                        const uint64_t ordinal = wave * uint64_t(64) + lane;
                        const uint64_t occurrence = ordinal % vertices;
                        const int64_t index =
                            int64_t(d.indices.empty() ? occurrence : d.indices[occurrence]) +
                            d.vertex_offset;
                        const auto& identity = owner->vertex.invocations[wave][lane];
                        if (index < 0 || index > UINT32_MAX ||
                            identity.vertex_index != uint32_t(index) ||
                            identity.instance_index != ordinal / vertices) {
                            error = "owned vertex-wave replay invocation identity disagrees";
                            return false;
                        }
                    }
                for (const auto& packet : owner->vertex.packets) {
                    if (packet.stage != GraphicsPacketStage::Vertex ||
                        packet.guest_code != c.raw_shader_versions[x.vs_raw_shader_index].words ||
                        packet.float_transport != d.float_transport ||
                        !complete_graphics_packet_locals(packet, error, false) ||
                        !validate_graphics_raw_wave_windows(packet.guest_code, packet.sgprs,
                                                            packet.raw_windows, error) ||
                        recompile_fragment_packet(packet).spirv.empty()) {
                        if (error.empty())
                            error = "owned vertex-wave replay input admission refused";
                        return false;
                    }
                }
            }
            if (owner->fragment_pending) {
                if (!d.fs_words().empty() || !d.fragment_wave_config_available || d.ps_wave32 ||
                    !d.ps_launch_rsrc1.available || !d.ps_entry.observed ||
                    !d.ps_entry.rsrc2_available || !owner->fragment_code ||
                    x.fs_raw_shader_index >= c.raw_shader_versions.size() ||
                    *owner->fragment_code != c.raw_shader_versions[x.fs_raw_shader_index].words ||
                    !validate_graphics_raw_wave_windows(*owner->fragment_code,
                                                        owner->fragment_scalars,
                                                        owner->fragment_windows, error)) {
                    if (error.empty())
                        error = "owned fragment-wave replay lacks exact raw stage provenance";
                    return false;
                }
                // Keep the producing PS0 loaded-prefix contract independent from mere physical
                // USER_DATA presence. Captured owners retain its actual normalized entry words.
                namespace P = prosper::agc::Pm4;
                const uint32_t loaded =
                    ((d.ps_entry.rsrc2 >> P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_SHIFT) &
                     P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MASK) |
                    (((d.ps_entry.rsrc2 >> P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MSB_SHIFT) &
                      P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MSB_MASK)
                     << 5u);
                if (loaded > d.ps_entry.user_data.size()) {
                    error = "owned fragment-wave replay user prefix count out of range";
                    return false;
                }
                std::vector<std::pair<uint32_t, uint32_t>> observed_scalars;
                for (uint32_t word = 0; word < loaded; ++word)
                    if (d.ps_entry.user_data_available & (uint32_t(1) << word))
                        observed_scalars.emplace_back(word, d.ps_entry.user_data[word]);
                if (!loaded || observed_scalars != owner->fragment_scalars) {
                    error = "owned fragment-wave replay entry observation disagrees";
                    return false;
                }
                auto inputs = std::make_shared<RasterQuadInputs>();
                inputs->source_vs = std::make_shared<const std::vector<uint32_t>>(d.vs_words());
                inputs->source_gs = std::make_shared<const std::vector<uint32_t>>(d.gs_words());
                inputs->source_fs = std::make_shared<const std::vector<uint32_t>>();
                inputs->raw_code = owner->fragment_code;
                inputs->raw_matches_producing_source = true;
                inputs->owned_wave_pending = true;
                inputs->pixel_inputs = d.pixel_inputs;
                inputs->has_pixel_inputs = d.has_pixel_inputs;
                inputs->system_inputs = d.system_inputs;
                inputs->has_system_inputs = d.has_system_inputs;
                inputs->launch = d.ps_raster_launch;
                inputs->entry = d.ps_entry;
                inputs->float_mode = d.ps_float_mode;
                inputs->float_flags = d.ps_float_flags;
                inputs->launch_rsrc1 = d.ps_launch_rsrc1;
                inputs->float_transport = d.float_transport;
                inputs->ps_resources = own_fragment_packet_resources(d.prt.get());
                inputs->interpolation = fragment_interpolation_layout(
                    owner->fragment_code->data(), owner->fragment_code->size(),
                    d.has_system_inputs ? &d.system_inputs : nullptr,
                    d.has_pixel_inputs ? &d.pixel_inputs : nullptr);
                // Geometry remains an independent producing-stage contract. Unsupported topology
                // is refused by collection instead of inferring initialization from its presence.
                inputs->generated_interpolation_geometry =
                    !d.gs.empty() && inputs->interpolation.requires_geometry;
                owner->fragment_raster_inputs = std::move(inputs);
            }
            d.owned_waves = std::move(owner);
        }
        return true;
    }
    void normalize_compute_fields(const GpuCapturedCompute& x, ComputeItem& compute) {
        compute.spirv = x.spirv;
        compute.launch = x.launch;
        compute.code_addr = x.code_addr;
        compute.dispatch_index = x.dispatch_index;
        compute.submit_no = x.submit_no;
        compute.command_order = x.command_order;
        compute.required_subgroup_size = x.required_subgroup_size;
        compute.raw_shader_index = x.raw_shader_index;
        compute.recompile_config = x.recompile_config;
        compute.recompile_config_available = x.recompile_config_available;
    }
    bool admit_compute(const GpuCapturedCompute& x, ComputeItem& compute) {
        if (!validate_captured_null_guarded_raw_store(c, x, error)) return false;
        if (!validate_captured_nullable_output_raw_buffer(c, x, error)) return false;
        if (!validate_captured_gta5_cf9200_no_backing(c, x, error)) return false;
        if (!validate_captured_indirect_pointer_relocations(c, x, error)) return false;
        normalize_compute_fields(x, compute);
        compute.null_guarded_raw_store_validated =
            captured_compute_has_null_guarded_raw_store(x);
        compute.nullable_output_raw_buffer_validated =
            captured_compute_has_nullable_output_raw_buffer(x);
        compute.gta5_cf9200_no_backing_validated = false;
        // Re-proved here from the retained raw stream rather than trusted from any serialized flag,
        // which is the same authority rule the three tokens above follow. A capture that carries no
        // raw words for this dispatch simply does not get the proof.
        compute.terminator_only_program_validated =
            x.raw_shader_index < c.raw_shader_versions.size() &&
            rdna2_program_is_terminator_only(
                c.raw_shader_versions[x.raw_shader_index].words.data(),
                c.raw_shader_versions[x.raw_shader_index].words.size());
        if (compute.recompile_config_available)
            compute.user_sgprs = compute.recompile_config.user_sgprs;
        const bool has_packed_pointer_state = c.format_version >= 51u &&
            std::any_of(x.resources.resources.begin(), x.resources.resources.end(),
                        [](const GpuCapturedResource& resource) {
                return is_gta5_packed_pointer_serialized_shadow(
                    resource.resource, resource.internal_bytes.data(),
                    resource.internal_bytes.size());
            });
        const bool has_indirect_pointer_state = c.format_version >= 53u &&
            std::any_of(x.resources.resources.begin(), x.resources.resources.end(),
                        captured_resource_has_indirect_pointer_state);
        if (!table(x.resources, true, compute.resources)) return false;
        if (!restore_owned_raw_inputs(compute.resources, x.resources, x.raw_shader_index) ||
            !restore_nested_inputs(compute.resources, x.resources, x.raw_shader_index,
                                   WaveWidth::Unknown, true))
            return false;
        const bool has_cf9200_no_backing =
            captured_compute_has_gta5_cf9200_no_backing(x);
        if (has_cf9200_no_backing &&
            (!compute.resources || !compute.recompile_config_available ||
             compute.raw_shader_index >= c.raw_shader_versions.size())) {
            error = "GTA root-record replay lacks exact raw shader or launch state";
            return false;
        }
        // The selected-SBUFFER marker is deliberately derived rather than serialized. A raw replay
        // with complete captured backing can reconstruct it from the exact shader/launch/source
        // domain; metadata-only captures retain their already-compiled SPIR-V and remain materializable.
        if (has_packed_pointer_state &&
            (!compute.resources || !compute.recompile_config_available ||
             compute.raw_shader_index >= c.raw_shader_versions.size())) {
            error = "packed-pointer replay lacks exact raw shader or launch state";
            return false;
        }
        if (has_indirect_pointer_state &&
            (!compute.resources || !compute.recompile_config_available ||
             compute.raw_shader_index >= c.raw_shader_versions.size())) {
            error = "indirect-pointer replay lacks exact raw shader or launch state";
            return false;
        }
        if (compute.resources && compute.recompile_config_available &&
            compute.raw_shader_index < c.raw_shader_versions.size()) {
            const auto& raw = c.raw_shader_versions[compute.raw_shader_index].words;
            // Rebuild this semantic proof from retained guest ISA, never from a serialized enum.
            // Replay still checks the captured descriptors, launch and owned backing at execution.
            if (classify_compute_cpu_fast_path(raw.data(), raw.size()) ==
                    ComputeCpuFastPath::BroadcastBufferU32)
                compute.cpu_fast_path = ComputeCpuFastPath::BroadcastBufferU32;
            if (has_cf9200_no_backing) {
                if (!rdna2_gta5_cf9200_no_backing_dispatch(
                        raw.data(), raw.size(), compute.recompile_config,
                        *compute.resources)) {
                    error = "GTA root-record replay failed exact dispatch validation";
                    return false;
                }
                compute.gta5_cf9200_no_backing_validated = true;
            }
            if (rdna2_gta5_selected_sbuffer_shader(raw.data(), raw.size()))
                (void)discover_rdna2_gta5_selected_sbuffer(
                    raw.data(), raw.size(), compute.recompile_config, *compute.resources);
            if (has_packed_pointer_state &&
                (!rdna2_gta5_packed_pointer_shader(raw.data(), raw.size()) ||
                 !discover_rdna2_gta5_packed_pointer(
                     raw.data(), raw.size(), compute.recompile_config, *compute.resources))) {
                error = "packed-pointer replay failed exact dispatch validation";
                return false;
            }
            if (has_indirect_pointer_state &&
                !discover_rdna2_indirect_pointer_relocations(
                    raw.data(), raw.size(), compute.recompile_config,
                    *compute.resources)) {
                error = "indirect-pointer replay failed exact dispatch validation";
                return false;
            }
        }
        return true;
    }
    bool normalize_compute(const GpuCapturedCompute& x, ComputeItem& compute) {
        // Retain pre-existing capture-provenance validation, including legacy in-memory inputs.
        // Observation omits execution proof construction, not structural carrier validation.
        if (!validate_captured_null_guarded_raw_store(c, x, error)) return false;
        if (!validate_captured_nullable_output_raw_buffer(c, x, error)) return false;
        if (!validate_captured_gta5_cf9200_no_backing(c, x, error)) return false;
        if (!validate_captured_indirect_pointer_relocations(c, x, error)) return false;
        normalize_compute_fields(x, compute);
        if (compute.recompile_config_available)
            compute.user_sgprs = compute.recompile_config.user_sgprs;
        if (!table(x.resources, true, compute.resources)) return false;
        if (!compute.resources) return true;
        // Report-only structural metadata from already-owned capture bytes. The codec omits
        // dispatch-derived markers. This private frame never reaches executable consumers:
        // no shader proof, guest read, relocation construction or live-state discovery occurs.
        for (auto& resource : compute.resources->resources) {
            if (is_gta5_packed_pointer_serialized_shadow(resource, resource.host_data,
                                                         resource.host_data_size)) {
                resource.indirect_buffer_contract_tag = kGta5PackedPointerTag;
                resource.indirect_buffer_binding_bytes = resource.host_data_size;
                resource.indirect_buffer_slot_count =
                    (resource.host_data_size - resource.size - kGta5PackedPointerHeaderBytes) /
                    kGta5PackedPointerSlotBytes;
                resource.indirect_buffer_header_bytes = kGta5PackedPointerHeaderBytes;
                resource.indirect_buffer_slot_bytes = kGta5PackedPointerSlotBytes;
            }
            if (!is_indirect_pointer_relocation_serialized(resource, resource.host_data,
                                                           resource.host_data_size))
                continue;
            for (const auto* layout :
                 {&kIndirectPointerStaticFootprintLayout, &kIndirectPointerDescriptorRangeLayout}) {
                IndirectBufferRelocationInfo info;
                if (!inspect_indirect_buffer_relocation(resource, resource.host_data,
                                                        resource.host_data_size, *layout, info))
                    continue;
                const uint64_t directory =
                    resource.size + kIndirectBufferRelocationHeaderBytes +
                    info.records.size() * kIndirectBufferRelocationRecordBytes;
                if (directory > UINT32_MAX || info.witness_words.size() != 4u) continue;
                resource.indirect_pointer_relocation = {
                    layout->version,
                    kIndirectPointerProofSchema,
                    static_cast<uint32_t>(resource.host_data_size),
                    static_cast<uint32_t>(info.records.size()),
                    static_cast<uint32_t>(info.segments.size()),
                    static_cast<uint32_t>(directory),
                    static_cast<uint64_t>(info.witness_words[1]) |
                        (static_cast<uint64_t>(info.witness_words[2]) << 32u)};
                break;
            }
        }
        return true;
    }
    // One end of a DMA in the replay's GDS, which the shaders of the frame share. Left empty when the
    // capture holds no GDS content.
    bool bind_gds_range(uint32_t blob_index, uint64_t offset, uint32_t bytes, uint8_t*& data,
                        uint64_t& size) {
        auto internal = internal_instance_by_binding.find(kComputeInternalGdsBinding);
        if (blob_index != 0xFFFFFFFFu) {
            if (blob_index >= out.blobs.size()) {
                error = "ordered DMA GDS range references an invalid capture blob";
                return false;
            }
            const auto& blob = out.blobs[blob_index];
            if (blob.bytes.size() != 65536u) {
                error = "ordered DMA GDS snapshot is unavailable";
                return false;
            }
            if (internal == internal_instance_by_binding.end()) {
                const size_t index = out.resource_instances.size();
                out.resource_instances.push_back({0, blob_index, blob.bytes});
                internal =
                    internal_instance_by_binding.emplace(kComputeInternalGdsBinding, index).first;
            } else if (out.resource_instances[internal->second].bytes != blob.bytes) {
                error = "compute GDS resources disagree with DMA pre-submit state";
                return false;
            }
        }
        if (internal == internal_instance_by_binding.end()) return true;
        auto& instance = out.resource_instances[internal->second].bytes;
        if (offset >= instance.size() || bytes > instance.size() - offset) {
            error = "ordered DMA GDS range exceeds captured internal GDS";
            return false;
        }
        data = instance.data() + offset;
        size = instance.size() - offset;
        return true;
    }
    bool normalize_dma(const GpuCapturedDmaCopy& captured, ReplayDmaCopy& copy) {
        copy.dst = captured.dst; copy.src = captured.src; copy.bytes = captured.bytes;
        copy.sels = captured.sels; copy.command_order = captured.command_order;
        copy.packet_addr = captured.packet_addr;
        uint8_t* source = nullptr;
        if (captured_dma_destination_is_gds(captured.sels)) {
            if (!bind_gds_range(captured.destination_blob_index, captured.dst, captured.bytes,
                                copy.destination_data, copy.destination_size))
                return false;
        } else if (!bind_range(
                       captured.destination_blob_index, captured.destination_blob_offset,
                       captured.dst, captured.bytes, copy.destination_data,
                       copy.destination_size,
                       "ordered DMA destination references an invalid capture blob",
                       "ordered DMA destination exceeds capture blob",
                       "ordered DMA destination blob offset exceeds its logical address")) {
            return false;
        }
        if (captured_dma_source_is_gds(captured.sels)) {
            if (!bind_gds_range(captured.source_blob_index, captured.src, captured.bytes, source,
                                copy.source_size))
                return false;
        } else if (!bind_range(captured.source_blob_index, captured.source_blob_offset,
                               captured.src, captured.bytes, source, copy.source_size,
                               "ordered DMA source references an invalid capture blob",
                               "ordered DMA source exceeds capture blob",
                               "ordered DMA source blob offset exceeds its logical address"))
            return false;
        copy.source_data = source;
        return true;
    }

private:
    const GpuCaptureFile& c;
    GpuReplayFrame& out;
    std::string& error;
    std::map<std::pair<uint32_t, uint64_t>, size_t> instance_by_version_and_base;
    std::map<uint32_t, size_t> internal_instance_by_binding;
};

}   // namespace

bool materialize_gpu_replay(const GpuCaptureFile& c, GpuReplayFrame& out, std::string& error) {
    error.clear();
    out = {};
    CaptureNormalizer normalizer(c, out, error);
    if (!normalizer.initialize()) return false;
    out.items.reserve(c.draws.size());
    for (const auto& captured : c.draws) {
        DrawItem draw;
        if (!normalizer.normalize_draw(captured, draw) || !normalizer.admit_draw(captured, draw))
            return false;
        out.items.push_back(std::move(draw));
    }
    out.computes.reserve(c.computes.size());
    for (const auto& captured : c.computes) {
        ComputeItem compute;
        if (!normalizer.admit_compute(captured, compute)) return false;
        out.computes.push_back(std::move(compute));
    }
    out.dma_copies.reserve(c.dma_copies.size());
    for (const auto& captured : c.dma_copies) {
        ReplayDmaCopy copy;
        if (!normalizer.normalize_dma(captured, copy)) return false;
        out.dma_copies.push_back(copy);
    }
    out.operations = c.operations;
    return true;
}

GpuCaptureObservation::GpuCaptureObservation(GpuCaptureObservation&& other) noexcept
    : normalized_(std::move(other.normalized_)), pending_stages_(std::move(other.pending_stages_)),
      format_version_(other.format_version_), available_(std::exchange(other.available_, false)) {}

GpuCaptureObservation& GpuCaptureObservation::operator=(GpuCaptureObservation&& other) noexcept {
    if (this != &other) {
        normalized_ = std::move(other.normalized_);
        pending_stages_ = std::move(other.pending_stages_);
        format_version_ = other.format_version_;
        available_ = std::exchange(other.available_, false);
    }
    return *this;
}

bool materialize_gpu_capture_observation(const GpuCaptureFile& c,
                                         GpuCaptureObservation& observation, std::string& error) {
    error.clear();
    observation = {};
    auto& out = observation.normalized_;
    CaptureNormalizer normalizer(c, out, error);
    if (!normalizer.initialize()) return false;
    for (const auto& captured : c.draws) {
        DrawItem draw;
        if (!normalizer.normalize_draw(captured, draw)) return false;
        if (draw.vrt) {
            draw.vrt->vertices_per_instance = draw.vertex_count;
            draw.vrt->instances = draw.instance_count;
        }
        out.items.push_back(std::move(draw));
        observation.pending_stages_.push_back(
            {captured.owned_waves && captured.owned_waves->vertex_pending,
             captured.owned_waves && captured.owned_waves->fragment_pending});
    }
    for (const auto& captured : c.computes) {
        ComputeItem compute;
        if (!normalizer.normalize_compute(captured, compute)) return false;
        out.computes.push_back(std::move(compute));
    }
    for (const auto& captured : c.dma_copies) {
        ReplayDmaCopy copy;
        if (!normalizer.normalize_dma(captured, copy)) return false;
        out.dma_copies.push_back(copy);
    }
    out.operations = c.operations;
    observation.format_version_ = c.format_version;
    observation.available_ = true;
    return true;
}

void set_gpu_capture_rtt_seed_reader(CaptureRttSeedReader reader) { g_rtt_seed_reader = std::move(reader); }
void set_gpu_capture_buffer_source_probe(CaptureBufferSourceProbe probe) {
    g_buffer_source_probe = std::move(probe);
}
bool read_gpu_capture_rtt_seed(uint64_t guest_addr, GpuCaptureRttSeed& seed, std::string& error) {
    error.clear();
    if (!g_rtt_seed_reader) { error = "live renderer has no RTT seed reader"; return false; }
    if (!g_rtt_seed_reader(guest_addr, seed)) { error = "render target is absent from live cache"; return false; }
    return validate_rtt_seed(seed, error);
}
bool capture_gpu_rtt_seed(GpuCaptureFile& capture, uint64_t guest_addr, std::string& error) {
    error.clear();
    if (!guest_addr) return true;
    if (std::any_of(capture.rtt_seeds.begin(), capture.rtt_seeds.end(),
                    [&](const GpuCaptureRttSeed& seed) {
                        return seed.guest_addr == guest_addr;
                    }))
        return true;
    GpuCaptureRttSeed seed;
    if (!read_gpu_capture_rtt_seed(guest_addr, seed, error)) return false;
    capture.rtt_seeds.push_back(std::move(seed));
    return true;
}
void set_gpu_capture_rtt_seed_snapshot_reader(CaptureRttSeedSnapshotReader reader) {
    g_rtt_seed_snapshot_reader = std::move(reader);
}
bool read_all_gpu_capture_rtt_seeds(std::vector<GpuCaptureRttSeed>& seeds, std::string& error) {
    error.clear(); seeds.clear();
    if (!g_rtt_seed_snapshot_reader) {
        error = "live renderer has no RTT seed snapshot reader"; return false;
    }
    if (!g_rtt_seed_snapshot_reader(seeds, error)) return false;
    if (seeds.size() > kMaxResources) { error = "invalid RTT seed count"; return false; }
    uint64_t total = 0;
    std::unordered_set<uint64_t> addresses;
    for (const auto& seed : seeds) {
        if (!validate_rtt_seed(seed, error)) return false;
        if (!addresses.insert(seed.guest_addr).second) {
            error = "duplicate RTT seed address"; return false;
        }
        if (seed.rgba.size() > kMaxTotalRttSeedBytes - total) {
            error = "RTT seed bytes exceed limit"; return false;
        }
        total += seed.rgba.size();
    }
    std::sort(seeds.begin(), seeds.end(), [](const auto& a, const auto& b) {
        return a.guest_addr < b.guest_addr;
    });
    return true;
}
void set_gpu_replay_rtt_seed_writer(ReplayRttSeedWriter writer) { g_rtt_seed_writer = std::move(writer); }

bool restore_gpu_replay_rtt_seeds(const std::vector<GpuCaptureRttSeed>& seeds, std::string& error) {
    error.clear();
    if (!seeds.empty() && !g_rtt_seed_writer) { error = "live renderer has no RTT seed writer"; return false; }
    for (const auto& seed : seeds) {
        if (!validate_rtt_seed(seed, error) || !g_rtt_seed_writer(seed, error)) return false;
    }
    return true;
}

void set_gpu_capture_ds_seed_snapshot_reader(CaptureDsSeedSnapshotReader reader) {
    g_ds_seed_snapshot_reader = std::move(reader);
}

bool read_all_gpu_capture_ds_seeds(std::vector<GpuCaptureDsSeed>& seeds, std::string& error) {
    error.clear(); seeds.clear();
    if (!g_ds_seed_snapshot_reader) {
        error = "live renderer has no DS seed snapshot reader"; return false;
    }
    if (!g_ds_seed_snapshot_reader(seeds, error)) return false;
    if (seeds.size() > kMaxResources) { error = "invalid DS seed count"; return false; }
    uint64_t total = 0;
    std::set<decltype(ds_seed_key(GpuCaptureDsSeed{}))> keys;
    for (const auto& seed : seeds) {
        if (!validate_ds_seed(seed, error)) return false;
        if (!keys.insert(ds_seed_key(seed)).second) {
            error = "duplicate DS seed identity"; return false;
        }
        const uint64_t plane_bytes = seed.depth.size() + seed.stencil.size();
        if (plane_bytes > kMaxTotalDsSeedBytes || total > kMaxTotalDsSeedBytes - plane_bytes) {
            error = "DS seed bytes exceed limit"; return false;
        }
        total += plane_bytes;
    }
    std::sort(seeds.begin(), seeds.end(), [](const auto& a, const auto& b) {
        return ds_seed_key(a) < ds_seed_key(b);
    });
    return true;
}

bool gpu_capture_ds_seed_snapshot_available() {
    return static_cast<bool>(g_ds_seed_snapshot_reader);
}

bool capture_referenced_gpu_ds_seeds(
    GpuCaptureFile& capture, std::string& error,
    const std::vector<GpuCaptureDsSeed>* pre_submit_seeds) {
    error.clear();
    if (!capture.ds_seeds.empty()) {
        error = "capture already contains DS checkpoints";
        return false;
    }
    const bool metadata_only = std::any_of(
        capture.metadata.renderer_env.begin(), capture.metadata.renderer_env.end(),
        [](const auto& entry) {
            return entry.first == "PROSPER_GPU_CAPTURE_METADATA_ONLY" &&
                   !entry.second.empty() && entry.second != "0" && entry.second != "off";
        });
    if (metadata_only) return true;

    // A depth/stencil checkpoint can only be consumed by a captured graphics draw that enables a
    // DS operation. Avoid draining the renderer's live DS cache for compute-only captures (and
    // graphics submits with no DS use); besides being unnecessary, that transfer must not prevent
    // an otherwise self-contained compute capsule from being written.
    const bool references_ds = std::any_of(
        capture.draws.begin(), capture.draws.end(), [](const GpuCapturedDraw& draw) {
            return uses_depth_stencil_attachment(draw.ps);
        });
    if (!references_ds) return true;

    std::vector<GpuCaptureDsSeed> live;
    if (!pre_submit_seeds && !read_all_gpu_capture_ds_seeds(live, error)) {
        return false;
    }
    const auto& candidates = pre_submit_seeds ? *pre_submit_seeds : live;
    for (const auto& seed : candidates) {
        const bool referenced = std::any_of(
            capture.draws.begin(), capture.draws.end(), [&](const GpuCapturedDraw& draw) {
                const auto& ps = draw.ps;
                const bool uses_ds = uses_depth_stencil_attachment(ps);
                return uses_ds && draw.color0_width == seed.width &&
                       draw.color0_height == seed.height &&
                       ps.depth_read_base == seed.depth_read_base &&
                       ps.depth_write_base == seed.depth_write_base &&
                       ps.stencil_read_base == seed.stencil_read_base &&
                       ps.stencil_write_base == seed.stencil_write_base &&
                       ps.htile_data_base == seed.htile_data_base;
            });
        if (referenced) capture.ds_seeds.push_back(seed);
    }
    return true;
}

void set_gpu_replay_ds_seed_writer(ReplayDsSeedWriter writer) {
    g_ds_seed_writer = std::move(writer);
}

bool restore_gpu_replay_ds_seeds(const std::vector<GpuCaptureDsSeed>& seeds, std::string& error) {
    error.clear();
    if (!seeds.empty() && !g_ds_seed_writer) {
        error = "live renderer has no DS seed writer"; return false;
    }
    std::set<decltype(ds_seed_key(GpuCaptureDsSeed{}))> keys;
    for (const auto& seed : seeds) {
        if (!validate_ds_seed(seed, error)) return false;
        if (!keys.insert(ds_seed_key(seed)).second) {
            error = "duplicate DS seed identity"; return false;
        }
        if (!g_ds_seed_writer(seed, error)) return false;
    }
    return true;
}

namespace {
// Interactive one-shot capture request (armed by the app hotkey, consumed on the render thread). A
// non-empty path means a grab is armed; the guard makes arm/consume race-free across threads.
std::mutex g_interactive_capture_mx;
std::string g_interactive_capture_path;
std::atomic<bool> g_output_capture_claimed{false};
// Environment one-shot capture window state (#3895): the AFTER invocation counter, the AFTER_MS clock
// origin (steady-clock ns; 0 = not started), and whether the one-shot has completed.
std::atomic<uint64_t> g_env_capture_invocations{0};
std::atomic<int64_t> g_env_capture_clock_start_ns{0};
std::atomic<bool> g_env_capture_finished{false};
int64_t steady_now_ns() {
    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return ns ? ns : 1;
}
std::string take_interactive_gpu_capture() {
    std::lock_guard<std::mutex> lk(g_interactive_capture_mx);
    return std::exchange(g_interactive_capture_path, std::string());
}
}  // namespace

void request_interactive_gpu_capture(const std::string& path) {
    std::lock_guard<std::mutex> lk(g_interactive_capture_mx);
    g_interactive_capture_path = path;
}
bool interactive_gpu_capture_armed() {
    std::lock_guard<std::mutex> lk(g_interactive_capture_mx);
    return !g_interactive_capture_path.empty();
}

bool gpu_capture_output_nonzero_matches(const std::vector<uint8_t>& output, size_t min_nonzero,
                                        size_t max_nonzero, size_t* observed) {
    const size_t nonzero = static_cast<size_t>(std::count_if(
        output.begin(), output.end(), [](uint8_t value) { return value != 0; }));
    if (observed) *observed = nonzero;
    return !output.empty() && nonzero >= min_nonzero &&
           (!max_nonzero || nonzero <= max_nonzero);
}

bool parse_gpu_capture_resource_selector(std::string_view text,
                                         GpuCaptureResourceSelector& selector) {
    const size_t first_colon = text.find(':');
    const size_t second_colon = first_colon == std::string_view::npos
        ? std::string_view::npos : text.find(':', first_colon + 1);
    if (first_colon == std::string_view::npos || second_colon == std::string_view::npos ||
        text.find(':', second_colon + 1) != std::string_view::npos)
        return false;
    uint64_t draw_index = 0, binding = 0;
    if (!parse_diagnostic_draw_id(text.substr(0, first_colon), draw_index) ||
        !parse_diagnostic_uint64(text.substr(second_colon + 1), binding) ||
        binding > std::numeric_limits<uint32_t>::max())
        return false;
    const std::string_view stage = text.substr(first_colon + 1,
                                               second_colon - first_colon - 1);
    if (stage != "vs" && stage != "ps") return false;
    selector.draw_index = draw_index;
    selector.stage = stage == "vs" ? ShaderProgramStage::Vertex
                                    : ShaderProgramStage::Fragment;
    selector.binding = static_cast<uint32_t>(binding);
    return true;
}

const char* gpu_capture_resource_input_unavailable_reason_name(
        GpuCaptureResourceInputUnavailableReason reason) {
    switch (reason) {
        case GpuCaptureResourceInputUnavailableReason::None: return "none";
        case GpuCaptureResourceInputUnavailableReason::CapturePredatesWitness:
            return "capture-predates-v46";
        case GpuCaptureResourceInputUnavailableReason::NoSemanticState:
            return "no-semantic-draw-state";
        case GpuCaptureResourceInputUnavailableReason::NonDirectResource:
            return "not-a-direct-vsharp";
        case GpuCaptureResourceInputUnavailableReason::InvalidSgprRange:
            return "invalid-direct-sgpr-range";
        case GpuCaptureResourceInputUnavailableReason::NoRawOrigin:
            return "no-raw-sh-origin";
        case GpuCaptureResourceInputUnavailableReason::AmbiguousRawOrigin:
            return "ambiguous-raw-sh-origin";
        case GpuCaptureResourceInputUnavailableReason::MissingWriteProvenance:
            return "missing-sh-write-provenance";
        case GpuCaptureResourceInputUnavailableReason::RawFormatUnavailable:
            return "raw-format-not-architecturally-available";
        case GpuCaptureResourceInputUnavailableReason::RawSizeUnavailable:
            return "raw-size-not-architecturally-available";
        case GpuCaptureResourceInputUnavailableReason::RawFormatAndSizeUnavailable:
            return "raw-format-and-size-not-architecturally-available";
    }
    return "invalid-unavailable-reason";
}

GpuCaptureResourceInputVerdict gpu_capture_resource_input_verdict(
        const GpuCaptureResourceProvenance& provenance,
        const ShaderResource& normalized_resource) {
    if (provenance.input_mode == GpuCaptureResourceInputMode::Unavailable)
        return GpuCaptureResourceInputVerdict::Unavailable;
    if (provenance.input_mode != GpuCaptureResourceInputMode::DirectVSharp ||
        provenance.input_write_provenance_mask != 0x0fu ||
        provenance.input_sh_register_base == 0xFFFFFFFFu)
        return GpuCaptureResourceInputVerdict::Mismatch;

    // Decode only architecturally encoded V# fields. Shader-instruction formats and compatibility
    // allocations are front-half policy, not evidence in these four raw dwords.  Compare every
    // counterpart the raw descriptor does encode before reporting a missing field as unavailable:
    // NUM_RECORDS=0 still proves format/components, and FORMAT=INVALID still proves byte size.
    const DecodedBufferDescriptor decoded =
        decode_buffer_descriptor(provenance.input_dwords.data());
    if (normalized_resource.srt_offset != 0xFFFFFFFFu ||
        normalized_resource.sgpr_base != provenance.sgpr_base ||
        normalized_resource.gpu_addr != provenance.guest_addr ||
        normalized_resource.gpu_addr != decoded.base ||
        normalized_resource.stride != decoded.stride)
        return GpuCaptureResourceInputVerdict::Mismatch;

    const auto coverage_reason = direct_vsharp_coverage_reason(provenance.input_dwords);
    if (provenance.input_unavailable_reason != coverage_reason)
        return GpuCaptureResourceInputVerdict::Mismatch;

    const bool format_available =
        coverage_reason != GpuCaptureResourceInputUnavailableReason::RawFormatUnavailable &&
        coverage_reason !=
            GpuCaptureResourceInputUnavailableReason::RawFormatAndSizeUnavailable;
    const bool size_available =
        coverage_reason != GpuCaptureResourceInputUnavailableReason::RawSizeUnavailable &&
        coverage_reason !=
            GpuCaptureResourceInputUnavailableReason::RawFormatAndSizeUnavailable;
    if (format_available &&
        (normalized_resource.format != decoded.format ||
         normalized_resource.num_components != decoded.num_components))
        return GpuCaptureResourceInputVerdict::Mismatch;
    if (size_available && normalized_resource.size != decoded.size_bytes)
        return GpuCaptureResourceInputVerdict::Mismatch;
    if (coverage_reason != GpuCaptureResourceInputUnavailableReason::None)
        return GpuCaptureResourceInputVerdict::Unavailable;
    return GpuCaptureResourceInputVerdict::FullMatch;
}

namespace {

void capture_resource_input_witness(GpuCaptureResourceProvenance& provenance,
                                    const ShaderResource& selected,
                                    const DrawItem& draw,
                                    const GpuState* semantic_state) {
    provenance.input_mode = GpuCaptureResourceInputMode::Unavailable;
    provenance.input_unavailable_reason =
        GpuCaptureResourceInputUnavailableReason::NoSemanticState;
    provenance.input_write_provenance_mask = 0;
    provenance.input_sh_register_base = 0xFFFFFFFFu;
    provenance.input_dwords = {};
    provenance.input_last_writes = {};
    provenance.input_write_sources = {};

    if (selected.srt_offset != 0xFFFFFFFFu || selected.sgpr_base == 0xFFFFFFFFu) {
        provenance.input_unavailable_reason =
            GpuCaptureResourceInputUnavailableReason::NonDirectResource;
        return;
    }
    if (selected.direct_vsharp_sh_register_base ==
        ShaderResource::kDirectVSharpOriginAmbiguous) {
        provenance.input_unavailable_reason =
            GpuCaptureResourceInputUnavailableReason::AmbiguousRawOrigin;
        return;
    }
    if (selected.direct_vsharp_sh_register_base ==
        ShaderResource::kDirectVSharpOriginUnavailable) {
        provenance.input_unavailable_reason =
            GpuCaptureResourceInputUnavailableReason::NoRawOrigin;
        return;
    }
    const uint32_t shader_user_base =
        provenance.stage == ShaderProgramStage::Fragment ? 0u : 8u;
    if (selected.sgpr_base < shader_user_base ||
        selected.sgpr_base - shader_user_base > 28u) {
        provenance.input_unavailable_reason =
            GpuCaptureResourceInputUnavailableReason::InvalidSgprRange;
        return;
    }
    if (!semantic_state || draw.draw_index >= semantic_state->draws.size()) return;
    const GpuState& draw_state = semantic_state->state_at_draw(
        static_cast<size_t>(draw.draw_index));
    provenance.input_sh_register_base = selected.direct_vsharp_sh_register_base;
    if (provenance.input_sh_register_base > GpuState::kRegOffsetLimit - 4u) {
        provenance.input_sh_register_base = 0xFFFFFFFFu;
        provenance.input_unavailable_reason =
            GpuCaptureResourceInputUnavailableReason::NoRawOrigin;
        return;
    }
    for (uint32_t i = 0; i < 4; ++i) {
        const auto value = draw_state.sh.find(provenance.input_sh_register_base + i);
        if (value == draw_state.sh.end()) {
            provenance.input_sh_register_base = 0xFFFFFFFFu;
            provenance.input_dwords = {};
            provenance.input_unavailable_reason =
                GpuCaptureResourceInputUnavailableReason::NoRawOrigin;
            return;
        }
        provenance.input_dwords[i] = value->second;
    }
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t reg = provenance.input_sh_register_base + i;
        const auto write = draw_state.sh_prov.find(reg);
        const auto source = draw_state.sh_prov_src.find(reg);
        if (write == draw_state.sh_prov.end() || source == draw_state.sh_prov_src.end()) {
            provenance.input_write_provenance_mask = 0;
            provenance.input_sh_register_base = 0xFFFFFFFFu;
            provenance.input_dwords = {};
            provenance.input_last_writes = {};
            provenance.input_write_sources = {};
            provenance.input_unavailable_reason =
                GpuCaptureResourceInputUnavailableReason::MissingWriteProvenance;
            return;
        }
        provenance.input_write_provenance_mask |= static_cast<uint8_t>(1u << i);
        provenance.input_last_writes[i] = write->second;
        provenance.input_write_sources[i] = source->second;
    }
    provenance.input_mode = GpuCaptureResourceInputMode::DirectVSharp;
    provenance.input_unavailable_reason =
        direct_vsharp_coverage_reason(provenance.input_dwords);
}

} // namespace

void snapshot_pending_gpu_capture_draw_resource(PendingGpuCapture* pending,
                                                const DrawItem& draw,
                                                const CaptureMemoryReader& reader,
                                                const GpuState* semantic_state) {
    // This check is the normal-path cost: no table walk, allocation, or guest-memory read occurs
    // unless a capture explicitly requests one semantic resource.
    if (!pending || !pending->resource_provenance_armed ||
        !pending->resource_provenance_error.empty() ||
        draw.draw_index != pending->resource_provenance_selector.draw_index)
        return;
    const auto& selector = pending->resource_provenance_selector;
    const auto& table = selector.stage == ShaderProgramStage::Vertex ? draw.vrt : draw.prt;
    if (!table) return;

    const ShaderResource* selected = nullptr;
    for (const auto& resource : table->resources) {
        if (resource.binding != selector.binding) continue;
        if (selected) {
            pending->resource_provenance_error =
                "selected draw resource binding is ambiguous";
            return;
        }
        selected = &resource;
    }
    if (!selected) return;
    if (++pending->resource_provenance_matches != 1) {
        pending->resource_provenance_error =
            "selected draw resource matched more than once";
        return;
    }

    const uint64_t bytes = gpu_capture_resource_footprint(*selected);
    if (!selected->gpu_addr || !bytes || bytes > max_blob_bytes() ||
        bytes > std::numeric_limits<size_t>::max()) {
        pending->resource_provenance_error =
            "selected draw resource has no bounded guest byte span";
        return;
    }
    GpuCaptureBlob blob;
    blob.guest_addr = selected->gpu_addr;
    blob.bytes.resize(static_cast<size_t>(bytes), 0);
    const CaptureMemoryReader exact_reader = reader ? reader : CaptureMemoryReader(
        [](uint64_t addr, uint8_t* destination, size_t size) {
            return read_capture_guest_memory(addr, destination, size);
        });
    blob.bytes_read = std::min<uint64_t>(
        exact_reader(blob.guest_addr, blob.bytes.data(), blob.bytes.size()), blob.bytes.size());
    blob.content_hash = gpu_capture_hash(blob.bytes);

    auto& provenance = pending->resource_provenance;
    provenance.draw_index = draw.draw_index;
    provenance.stage = selector.stage;
    provenance.binding = selector.binding;
    provenance.resource_class = selected->cls;
    provenance.guest_addr = selected->gpu_addr;
    provenance.requested_bytes = bytes;
    provenance.srt_offset = selected->srt_offset;
    provenance.sgpr_base = selected->sgpr_base;
    provenance.realization_content_hash = blob.content_hash;
    capture_resource_input_witness(provenance, *selected, draw, semantic_state);
    pending->resource_provenance_realization_blob = std::move(blob);
}

namespace {
CaptureMemoryReader pending_capture_reader(const PendingGpuCapture& pending) {
    return [&pending](uint64_t addr, uint8_t* destination, size_t bytes) -> size_t {
        size_t copied = read_capture_guest_memory(addr, destination, bytes);
        if (!bytes || addr > std::numeric_limits<uint64_t>::max() - bytes) return copied;
        const uint64_t end = addr + bytes;
        for (const auto& snapshot : pending.pre_submit_memory) {
            if (snapshot.guest_addr > std::numeric_limits<uint64_t>::max() -
                    snapshot.bytes.size())
                continue;
            const uint64_t snapshot_end = snapshot.guest_addr + snapshot.bytes.size();
            const uint64_t overlap_begin = std::max(addr, snapshot.guest_addr);
            const uint64_t overlap_end = std::min(end, snapshot_end);
            if (overlap_begin >= overlap_end) continue;
            const size_t destination_offset = static_cast<size_t>(overlap_begin - addr);
            const size_t snapshot_offset = static_cast<size_t>(overlap_begin - snapshot.guest_addr);
            const size_t overlap_bytes = static_cast<size_t>(overlap_end - overlap_begin);
            std::memcpy(destination + destination_offset,
                        snapshot.bytes.data() + snapshot_offset, overlap_bytes);
            const size_t readable_overlap = snapshot.bytes_read > snapshot_offset
                ? std::min(overlap_bytes, snapshot.bytes_read - snapshot_offset) : 0;
            copied = std::max(copied, destination_offset + readable_overlap);
        }
        return copied;
    };
}

const char* resource_provenance_stage_name(ShaderProgramStage stage) {
    return stage == ShaderProgramStage::Vertex ? "vs" : "ps";
}

bool validate_pending_resource_provenance(const PendingGpuCapture& pending,
                                          std::string& error) {
    if (!pending.resource_provenance_armed) return true;
    if (!pending.resource_provenance_error.empty()) {
        error = "resource provenance selector failed: " +
                pending.resource_provenance_error;
        return false;
    }
    if (pending.resource_provenance_matches != 1) {
        const auto& selector = pending.resource_provenance_selector;
        error = "resource provenance selector " + std::to_string(selector.draw_index) + ":" +
                resource_provenance_stage_name(selector.stage) + ":" +
                std::to_string(selector.binding) + " matched " +
                std::to_string(pending.resource_provenance_matches) + " resources";
        return false;
    }
    return true;
}

bool finalize_pending_resource_provenance(PendingGpuCapture& pending,
                                          std::string& error) {
    if (!pending.resource_provenance_armed) return true;
    if (!validate_pending_resource_provenance(pending, error)) return false;
    auto& provenance = pending.resource_provenance;
    const GpuCapturedDraw* selected_draw = nullptr;
    for (const auto& draw : pending.capture.draws) {
        if (draw.draw_index != provenance.draw_index) continue;
        if (selected_draw) {
            error = "captured provenance draw identity is ambiguous";
            return false;
        }
        selected_draw = &draw;
    }
    if (!selected_draw) {
        error = "captured provenance draw is absent after materialization";
        return false;
    }
    const auto& table = provenance.stage == ShaderProgramStage::Vertex
        ? selected_draw->vrt : selected_draw->prt;
    const GpuCapturedResource* selected_resource = nullptr;
    for (const auto& resource : table.resources) {
        if (resource.resource.binding != provenance.binding) continue;
        if (selected_resource) {
            error = "captured provenance resource identity is ambiguous";
            return false;
        }
        selected_resource = &resource;
    }
    if (!selected_resource ||
        selected_resource->resource.cls != provenance.resource_class ||
        selected_resource->resource.gpu_addr != provenance.guest_addr ||
        selected_resource->captured_size != provenance.requested_bytes ||
        selected_resource->resource.srt_offset != provenance.srt_offset ||
        selected_resource->resource.sgpr_base != provenance.sgpr_base) {
        error = "captured provenance descriptor changed after draw realization";
        return false;
    }
    if (selected_resource->blob_index >= pending.capture.blobs.size()) {
        error = "captured provenance resource has no post-submit blob";
        return false;
    }
    const auto& post_blob = pending.capture.blobs[selected_resource->blob_index];
    if (selected_resource->blob_offset > post_blob.bytes.size() ||
        provenance.requested_bytes > post_blob.bytes.size() - selected_resource->blob_offset) {
        error = "captured provenance post-submit span exceeds its blob";
        return false;
    }
    const auto& realization_blob = pending.resource_provenance_realization_blob;
    if (realization_blob.guest_addr != provenance.guest_addr ||
        realization_blob.bytes.size() != provenance.requested_bytes ||
        realization_blob.content_hash != gpu_capture_hash(realization_blob.bytes)) {
        error = "captured provenance realization sample is inconsistent";
        return false;
    }

    provenance.post_blob_index = selected_resource->blob_index;
    provenance.post_blob_offset = selected_resource->blob_offset;
    provenance.post_content_hash = gpu_capture_hash(
        post_blob.bytes.data() + selected_resource->blob_offset,
        static_cast<size_t>(provenance.requested_bytes));
    provenance.realization_blob_index =
        static_cast<uint32_t>(pending.capture.blobs.size());
    pending.capture.blobs.push_back(std::move(pending.resource_provenance_realization_blob));
    pending.capture.resource_provenance.push_back(provenance);
    return true;
}

std::vector<ComputeItem> with_pending_gds_snapshot(
    const PendingGpuCapture& pending, const std::vector<ComputeItem>& computes) {
    if (pending.pre_submit_compute_gds.empty()) return computes;
    std::vector<ComputeItem> exact = computes;
    for (auto& compute : exact) {
        if (!compute.resources) continue;
        const bool has_gds = std::any_of(
            compute.resources->resources.begin(), compute.resources->resources.end(),
            [](const ShaderResource& resource) { return is_compute_internal_gds(resource); });
        if (!has_gds) continue;
        compute.resources = std::make_shared<ShaderResourceTable>(*compute.resources);
        for (auto& resource : compute.resources->resources) {
            if (!is_compute_internal_gds(resource)) continue;
            resource.host_data = const_cast<uint8_t*>(pending.pre_submit_compute_gds.data());
            resource.host_data_size = pending.pre_submit_compute_gds.size();
        }
    }
    return exact;
}

bool materialize_pending_gpu_capture(PendingGpuCapture& pending,
                                     const std::vector<DrawItem>& draws,
                                     const std::vector<ComputeItem>& computes,
                                     const std::vector<SubmitOperation>& operations,
                                     const GpuState* semantic_state,
                                     const std::vector<OperationRealizationFailure>* exact_failures,
                                     std::string& error) {
    const GpuCaptureMetadata metadata = pending.capture.metadata;
    // Preserve exact realized lists while retaining diagnostics for semantic operations rejected
    // before they reached those lists. DMA-bearing deferred captures must not fall back to eager
    // semantic realization: their indirect arguments do not exist until the ordered copy executes.
    std::vector<OperationRealizationFailure> failures = exact_failures
        ? *exact_failures : std::vector<OperationRealizationFailure>{};
    if (semantic_state && !exact_failures) {
        std::vector<OperationRealizationFailure> compute_failures;
        const prosper::diagnostics::perf::SuppressDrawDropCounting not_live_draws;  // #3951
        (void)realize_gpustate_draws(*semantic_state, 0x10000, 1.0f, 1.0f,
                                     &failures, false, false);
        const prosper::diagnostics::perf::SuppressDispatchSkipCounting not_live;  // #3891: re-realization, not a skip
        (void)realize_compute_dispatches(*semantic_state, metadata.submit_index,
                                         &compute_failures);
        failures.insert(failures.end(),
                        std::make_move_iterator(compute_failures.begin()),
                        std::make_move_iterator(compute_failures.end()));
    } else if (semantic_state && exact_failures) {
        // Argument resolution can fail before execute_ordered_gpustate has enough information to
        // append an exact OperationRealizationFailure. Add those missing dispatch records here,
        // before capture_submit_items would otherwise synthesize a permanently empty Unknown.
        for (size_t index = 0; index < semantic_state->dispatches.size(); ++index) {
            const GpuState::Dispatch& dispatch = semantic_state->dispatches[index];
            // An exact ordered trace may legitimately contain no operations after zero-workgroup
            // dispatches are removed. Only the semantic fallback treats an empty plan as "all";
            // otherwise it would fabricate Unknown failures for hardware no-ops.
            const bool captured_operation = std::any_of(
                operations.begin(), operations.end(), [&](const SubmitOperation& operation) {
                    return operation.kind == SubmitOperationKind::Dispatch &&
                           operation.index == index &&
                           operation.command_order == dispatch.command_order;
                });
            if (!captured_operation) continue;
            const bool realized = std::any_of(
                computes.begin(), computes.end(), [&](const ComputeItem& item) {
                    return item.dispatch_index == index &&
                           item.command_order == dispatch.command_order;
                });
            const bool diagnosed = std::any_of(
                failures.begin(), failures.end(), [&](const OperationRealizationFailure& failure) {
                    return failure.kind == SubmitOperationKind::Dispatch &&
                           failure.index == index &&
                           failure.command_order == dispatch.command_order;
                });
            if (realized || diagnosed) continue;
            OperationRealizationFailure failure;
            failure.kind = SubmitOperationKind::Dispatch;
            failure.index = index;
            failure.command_order = dispatch.command_order;
            failure.reason = RealizationFailureReason::Unknown;
            failure.compute_launch = resolve_compute_launch(dispatch);
            failures.push_back(std::move(failure));
        }
        // Ordered execution can reject an indirect dispatch before shader realization when an
        // earlier producer leaves its argument buffer unreadable or empty. The exact trace owns the
        // operation outcome and launch facts, but its Unknown failure then has no stage at all. Use
        // the retained pre-submit register snapshot only to recover the shader diagnostic: this does
        // not resolve the arguments, mark the operation realized, or execute GPU work. Keeping the
        // raw program/resource metadata makes a COMPUTE_ADDR-selected capsule useful for offline
        // inspection even when the missing producer is the very bug under investigation.
        for (auto& failure : failures) {
            if (failure.kind != SubmitOperationKind::Dispatch || !failure.stages.empty() ||
                failure.index >= semantic_state->dispatches.size())
                continue;
            const GpuState::Dispatch& dispatch = semantic_state->dispatches[failure.index];
            if (failure.command_order != dispatch.command_order) continue;
            // The indirect producer may leave group/thread counts unresolved, but the shader
            // register snapshot still provides the exact local size. Preserve those known fields
            // (and explicit zero unknowns) so the captured config can be validated without
            // inventing dispatch arguments.
            failure.compute_launch = resolve_compute_launch(dispatch);
            GpuState diagnostic_state = dispatch.state ? *dispatch.state : *semantic_state;
            diagnostic_state.dispatches.clear();
            diagnostic_state.dispatches.push_back(dispatch);
            std::vector<OperationRealizationFailure> semantic_failures;
            const prosper::diagnostics::perf::SuppressDispatchSkipCounting not_live;  // #3891: re-realization, not a skip
            std::vector<ComputeItem> semantic_items = realize_compute_dispatches(
                diagnostic_state, metadata.submit_index, &semantic_failures);
            if (!semantic_items.empty()) {
                ShaderRealizationDiagnostic stage;
                stage.stage = ShaderProgramStage::Compute;
                stage.program_addr = semantic_items.front().code_addr;
                stage.resources = semantic_items.front().resources;
                stage.recompile_config = semantic_items.front().recompile_config;
                stage.recompile_config_available =
                    semantic_items.front().recompile_config_available;
                failure.stages.push_back(std::move(stage));
            } else if (!semantic_failures.empty() &&
                       !semantic_failures.front().stages.empty()) {
                const ShaderRealizationDiagnostic& semantic_stage =
                    semantic_failures.front().stages.front();
                ShaderRealizationDiagnostic stage;
                stage.stage = semantic_stage.stage;
                stage.program_addr = semantic_stage.program_addr;
                stage.resources = semantic_stage.resources;
                stage.recompile_config = semantic_stage.recompile_config;
                stage.recompile_config_available =
                    semantic_stage.recompile_config_available;
                failure.stages.push_back(std::move(stage));
            }
        }
    }
    const std::vector<ComputeItem> snapshot_computes =
        with_pending_gds_snapshot(pending, computes);
    const std::vector<SubmitOperation> semantic_operations =
        operations.empty() && semantic_state && !exact_failures
            ? plan_submit_operations(*semantic_state)
            : std::vector<SubmitOperation>{};
    const std::vector<SubmitOperation>& exact_operations =
        semantic_operations.empty() ? operations : semantic_operations;
    const CaptureMemoryReader reader = pending_capture_reader(pending);
    // #3908: a deferred capture reads its seeds from the pre-submit snapshot, never from the live
    // cache, which by now holds this submit's output.
    const CaptureRttSeedReader pre_submit_rtt_reader =
        [&pending](uint64_t guest_addr, GpuCaptureRttSeed& seed) {
            for (const GpuCaptureRttSeed& candidate : pending.pre_submit_rtt_seeds)
                if (candidate.guest_addr == guest_addr) { seed = candidate; return true; }
            // Written by this submit but absent before it: no pre-submit pixels exist.
            if (std::find(pending.pre_submit_rtt_absent.begin(), pending.pre_submit_rtt_absent.end(),
                          guest_addr) != pending.pre_submit_rtt_absent.end())
                return false;
            // Not written by the submit's draws: unchanged, read live.
            return g_rtt_seed_reader && g_rtt_seed_reader(guest_addr, seed);
        };
    const bool captured = capture_submit_items(
        draws, snapshot_computes, exact_operations, metadata, reader, pending.capture, error,
        pending.pre_submit_rtt_seeds_taken ? pre_submit_rtt_reader : g_rtt_seed_reader, failures,
        semantic_state ? semantic_state->dma_copies : std::vector<GpuState::DmaCopy>{}, 0,
        pending.pre_submit_compute_gds.data(), pending.pre_submit_compute_gds.size());
    if (!captured) return false;
    pending.materialized = true;
    if (!pending.pre_submit_ds_error.empty()) {
        error = pending.pre_submit_ds_error;
        return false;
    }
    if (pending.pre_submit_ds_seeds_taken)
        return capture_referenced_gpu_ds_seeds(
            pending.capture, error, &pending.pre_submit_ds_seeds);
    return !gpu_capture_ds_seed_snapshot_available() ||
           capture_referenced_gpu_ds_seeds(pending.capture, error);
}
}  // namespace

namespace {
std::atomic<uint32_t> g_capture_cpu_output_holds{0};
}  // namespace

GpuCaptureCpuOutputHold::~GpuCaptureCpuOutputHold() {
    if (active_) g_capture_cpu_output_holds.fetch_sub(1, std::memory_order_acq_rel);
}

GpuCaptureCpuOutputHold& GpuCaptureCpuOutputHold::operator=(
    GpuCaptureCpuOutputHold&& other) noexcept {
    if (this != &other) {
        if (active_) g_capture_cpu_output_holds.fetch_sub(1, std::memory_order_acq_rel);
        active_ = other.active_;
        other.active_ = false;
    }
    return *this;
}

void GpuCaptureCpuOutputHold::activate() {
    if (active_) return;
    active_ = true;
    g_capture_cpu_output_holds.fetch_add(1, std::memory_order_acq_rel);
}

bool gpu_capture_requires_cpu_output() {
    return g_capture_cpu_output_holds.load(std::memory_order_acquire) != 0;
}

uint32_t gpu_capture_cpu_output_hold_count_for_test() {
    return g_capture_cpu_output_holds.load(std::memory_order_acquire);
}

bool env_gpu_capture_requires_portable_compute() {
    static const bool requested = [] {
        const char* path = std::getenv("PROSPER_GPU_CAPTURE");
        return path && *path;
    }();
    if (!requested) return false;
    static const bool legacy = std::getenv("PROSPER_GPU_CAPTURE_READBACK") != nullptr;
    static const uint64_t after = [] {
        const char* v = std::getenv("PROSPER_GPU_CAPTURE_AFTER");
        return v ? std::strtoull(v, nullptr, 0) : 0ull;
    }();
    static const uint64_t after_ms = [] {
        const char* v = std::getenv("PROSPER_GPU_CAPTURE_AFTER_MS");
        return v ? std::strtoull(v, nullptr, 0) : 0ull;
    }();
    EnvCaptureWindow w;
    w.requested = true;
    w.legacy_readback = legacy;
    w.invocations = g_env_capture_invocations.load(std::memory_order_acquire);
    w.after = after;
    const int64_t origin = g_env_capture_clock_start_ns.load(std::memory_order_acquire);
    w.clock_started = origin != 0;
    w.elapsed_ms = origin ? static_cast<uint64_t>((steady_now_ns() - origin) / 1000000) : 0;
    w.after_ms = after_ms;
    w.finished = g_env_capture_finished.load(std::memory_order_acquire);
    return env_capture_requires_portable_compute(w);
}

void snapshot_pending_gpu_capture_compute_gds(PendingGpuCapture* pending,
                                              const uint8_t* data, size_t bytes) {
    if (!pending || pending->materialized || !data || !bytes) return;
    pending->pre_submit_compute_gds.assign(data, data + bytes);
}

std::unique_ptr<PendingGpuCapture> begin_requested_gpu_capture(
    const std::vector<DrawItem>& draws, const std::vector<ComputeItem>& computes,
    const std::vector<SubmitOperation>& operations, uint32_t width, uint32_t height,
    const GpuState* semantic_state, uint64_t submit_no, uint64_t semantic_draw_count,
    const std::vector<OperationRealizationFailure>* exact_failures,
    bool defer_materialization) {
    const uint64_t candidate_draw_count = semantic_state && semantic_draw_count != UINT64_MAX
        ? semantic_draw_count : static_cast<uint64_t>(draws.size());
    // Interactive one-shot (hotkey): consume the armed request on the first DRAWING invocation so the
    // grab lands on real frame content, and skip the env AT/AFTER/MIN selectors (a live keypress has no
    // submit index to predict). Falls through to the env PROSPER_GPU_CAPTURE path when nothing is armed.
    std::string interactive_path;
    if (candidate_draw_count > 0 && interactive_gpu_capture_armed())
        interactive_path = take_interactive_gpu_capture();
    const bool interactive = !interactive_path.empty();
    const char* env_path = std::getenv("PROSPER_GPU_CAPTURE");
    if (!interactive && (!env_path || !*env_path)) return {};
    const char* output_min_env = std::getenv("PROSPER_GPU_CAPTURE_OUTPUT_NZ_MIN");
    const bool output_triggered = !interactive && output_min_env && *output_min_env;
    if (output_triggered && g_output_capture_claimed.load(std::memory_order_acquire)) return {};
    uint64_t current = 0;
    if (!interactive) {
        const uint64_t invocation = g_env_capture_invocations.fetch_add(1);
        uint64_t after = 0;
        if (const char* v = std::getenv("PROSPER_GPU_CAPTURE_AFTER")) after = std::strtoull(v, nullptr, 0);
        if (invocation < after) return {};
        // The AFTER_MS clock starts at the first invocation past AFTER.
        int64_t expected_origin = 0;
        g_env_capture_clock_start_ns.compare_exchange_strong(expected_origin, steady_now_ns());
        if (const char* v = std::getenv("PROSPER_GPU_CAPTURE_AFTER_MS")) {
            const uint64_t after_ms = std::strtoull(v, nullptr, 0);
            const uint64_t elapsed_ms = static_cast<uint64_t>(
                (steady_now_ns() - g_env_capture_clock_start_ns.load()) / 1000000);
            if (elapsed_ms < after_ms) return {};
        }
        if (const char* value = std::getenv("PROSPER_GPU_CAPTURE_COMPUTE_ADDR")) {
            char* end = nullptr;
            errno = 0;
            const uint64_t wanted_code_addr = std::strtoull(value, &end, 0);
            if (errno || end == value || !end || *end) return {};
            const bool realized_contains_program = std::any_of(
                computes.begin(), computes.end(), [&](const ComputeItem& compute) {
                    return compute.code_addr == wanted_code_addr;
                });
            const bool semantic_contains_program = semantic_state && std::any_of(
                semantic_state->dispatches.begin(), semantic_state->dispatches.end(),
                [&](const GpuState::Dispatch& dispatch) {
                    return compute_dispatch_code_addr(*semantic_state, dispatch) == wanted_code_addr;
                });
            if (!realized_contains_program && !semantic_contains_program) return {};
        }
        if (const char* value = std::getenv("PROSPER_GPU_CAPTURE_SHADER_ADDR")) {
            char* end = nullptr;
            errno = 0;
            const uint64_t wanted_code_addr = std::strtoull(value, &end, 0);
            if (errno || end == value || !end || *end) return {};
            const bool realized_contains_program = std::any_of(
                draws.begin(), draws.end(), [&](const DrawItem& draw) {
                    return draw.vs_guest_addr == wanted_code_addr ||
                           draw.vs_chain_guest_addr == wanted_code_addr ||
                           draw.fs_guest_addr == wanted_code_addr;
                });
            const bool semantic_contains_program = semantic_state && std::any_of(
                semantic_state->draws.begin(), semantic_state->draws.end(),
                [&](const GpuState::Draw& draw) {
                    const GpuState& draw_state = draw.state ? *draw.state : *semantic_state;
                    const RenderState state = extract_render_state(draw_state);
                    return state.es_addr == wanted_code_addr || state.gs_addr == wanted_code_addr ||
                           state.hs_addr == wanted_code_addr || state.ps_addr == wanted_code_addr;
                });
            if (!realized_contains_program && !semantic_contains_program) return {};
        }
        if (const char* value = std::getenv("PROSPER_GPU_CAPTURE_TARGET_DIM")) {
            uint32_t wanted_width = 0, wanted_height = 0;
            char trailing = 0;
            if (std::sscanf(value, "%ux%u%c", &wanted_width, &wanted_height, &trailing) != 2 ||
                !wanted_width || !wanted_height)
                return {};
            const bool realized_contains_target = std::any_of(
                draws.begin(), draws.end(), [&](const DrawItem& draw) {
                    return draw.color0_width == wanted_width && draw.color0_height == wanted_height;
                });
            const bool semantic_contains_target = semantic_state && std::any_of(
                semantic_state->draws.begin(), semantic_state->draws.end(),
                [&](const GpuState::Draw& draw) {
                    const GpuState& draw_state = draw.state ? *draw.state : *semantic_state;
                    const RenderState state = extract_render_state(draw_state);
                    return state.color0_width == wanted_width &&
                           state.color0_height == wanted_height;
                });
            if (!realized_contains_target && !semantic_contains_target) return {};
        }
        uint64_t min_draws = 0, max_draws = std::numeric_limits<uint64_t>::max();
        if (const char* v = std::getenv("PROSPER_GPU_CAPTURE_MIN_DRAWS")) min_draws = std::strtoull(v, nullptr, 0);
        if (const char* v = std::getenv("PROSPER_GPU_CAPTURE_MAX_DRAWS")) max_draws = std::strtoull(v, nullptr, 0);
        if (candidate_draw_count < min_draws || candidate_draw_count > max_draws) return {};
        static std::atomic<uint64_t> sequence{0}; static std::atomic<bool> claimed{false};
        current = sequence.fetch_add(1);
        // Enumerate every submit that PASSED the selectors, so `PROSPER_GPU_CAPTURE_AT` can be aimed
        // at a specific phase instead of guessed. A title reruns one compute program across wildly
        // different populations — GTA V's `0x413dc6700` appears in an early 2,735-dispatch submit and
        // again in a later ~234-dispatch one — and `MIN_DRAWS`/`MAX_DRAWS` cannot separate them,
        // because `candidate_draw_count` is the DRAW count and a compute-only submit has none. Before
        // this line the only way to reach the later phase was to re-run with successive AT values and
        // inspect each capsule, at one routed run apiece (#2481).
        if (std::getenv("PROSPER_GPU_CAPTURE_LOG")) {
            // The widest viewport any draw in this submit uses. A draw COUNT cannot tell a main-view
            // pass from a shadow pass — shadow atlases have high draw counts and share the main
            // target's dimensions, differing only in viewport — so a census without this cannot be
            // aimed at "the submit that draws the world" (#2481).
            float widest_w = 0.0f, widest_h = 0.0f;
            for (const DrawItem& draw : draws) {
                if (!draw.ps.has_viewport) continue;
                const float w = draw.ps.viewport_w < 0.0f ? -draw.ps.viewport_w : draw.ps.viewport_w;
                const float h = draw.ps.viewport_h < 0.0f ? -draw.ps.viewport_h : draw.ps.viewport_h;
                if (w * h > widest_w * widest_h) { widest_w = w; widest_h = h; }
            }
            std::fprintf(stderr,
                         "[gpucap] candidate at=%llu submit=%llu draws=%zu computes=%zu "
                         "semantic-dispatches=%zu viewport=%.0fx%.0f%s\n",
                         static_cast<unsigned long long>(current),
                         static_cast<unsigned long long>(submit_no), draws.size(), computes.size(),
                         semantic_state ? semantic_state->dispatches.size() : size_t{0},
                         widest_w, widest_h,
                         claimed.load() ? " (already claimed)" : "");
        }
        if (!output_triggered) {
            uint64_t wanted = 0;
            if (const char* at = std::getenv("PROSPER_GPU_CAPTURE_AT")) wanted = std::strtoull(at, nullptr, 0);
            if (current != wanted || claimed.exchange(true)) return {};
        }
    }
    auto pending = std::make_unique<PendingGpuCapture>();
    pending->materialized = false;
    pending->cpu_output_hold.activate();
    pending->env_capture = !interactive;
    pending->path = interactive ? interactive_path : std::string(env_path);
    if (const char* selector = std::getenv(kGpuCaptureResourceProvenanceEnv);
        selector && *selector) {
        if (!parse_gpu_capture_resource_selector(
                selector, pending->resource_provenance_selector)) {
            std::fprintf(stderr,
                         "[gpucap] resource provenance NOT ARMED: invalid selector %s\n",
                         selector);
            return {};
        }
        pending->resource_provenance_armed = true;
        // A submit may prepare graphics eagerly yet still execute through the ordered path because
        // it contains compute. In that shape the eager DrawItem is only a realization cache: sampling
        // it here both double-matches the later ordered hook and observes bytes before an earlier
        // producer. Deferred capture therefore has exactly one temporal owner, the ordered executor.
        if (!defer_materialization)
            for (const auto& draw : draws)
                snapshot_pending_gpu_capture_draw_resource(
                    pending.get(), draw, {}, semantic_state);
    }
    pending->output_triggered = output_triggered;
    if (output_triggered) {
        pending->output_min_nonzero = static_cast<size_t>(std::strtoull(output_min_env, nullptr, 0));
        if (const char* max = std::getenv("PROSPER_GPU_CAPTURE_OUTPUT_NZ_MAX"))
            pending->output_max_nonzero = static_cast<size_t>(std::strtoull(max, nullptr, 0));
    }
    GpuCaptureMetadata m; m.width = width; m.height = height;
    m.submit_index = submit_no ? submit_no : current;
    m.revision = embedded_build_revision();
    if (const char* revision = std::getenv("PROSPER_CAPTURE_REVISION")) m.revision = revision;
    m.title_id = env_or_empty("PROSPER_CAPTURE_TITLE"); m.input_route = env_or_empty("PROSPER_PAD_SCRIPT");
    m.savedata_dir = env_or_empty("PROSPER_SAVEDATA_DIR");
    static const char* render_env[] = {
        "PROSPER_ALPHA1", "PROSPER_CLEAR_DEBUG", "PROSPER_DEPTH_ALWAYS", "PROSPER_DETILE",
        "PROSPER_DRAW_ISO", "PROSPER_FLIP_FRONT_FACE", "PROSPER_FS_SPV", "PROSPER_FS_SPV_MATCH",
        "PROSPER_ISO_AT", "PROSPER_ISO_AT2",
        "PROSPER_ISO_RGB", "PROSPER_ISO_TOL", "PROSPER_NO_BLEND", "PROSPER_NO_CULL",
        "PROSPER_NO_DEPTH", "PROSPER_NO_STENCIL", "PROSPER_STENCIL_CLEAR", "PROSPER_STENCIL_REPLACE",
        "PROSPER_NO_SWIZZLE", "PROSPER_NODETILE",
        "PROSPER_DESCRIPTOR_VALIDATE",
        "PROSPER_PITCH", "PROSPER_RENDER_NOPS", "PROSPER_RENDER_REFVS", "PROSPER_RENDER_TESTPS",
        "PROSPER_RENDER_TESTPS_MATCH",
        "PROSPER_RTT", "PROSPER_RTT_NOSEED", "PROSPER_RTT_PERTARGET", "PROSPER_RTT_SINGLE_TARGET",
        "PROSPER_DUMP_RTGROUPS", "PROSPER_DUMP_RTGROUPS_RGBA", "PROSPER_DUMP_RTGROUPS_ADDR",
        "PROSPER_DUMP_DRAWSTEPS",
        "PROSPER_TESTTEX",
        "PROSPER_TESTLUT", "PROSPER_TESTLUT32"
    };
    for (const char* name : render_env) if (const char* value = std::getenv(name)) m.renderer_env.emplace_back(name, value);
    annotate_gpu_capture_save_roots(m);
    annotate_gpu_capture_scanout(m);
    pending->capture.metadata = m;
    if ((output_triggered || defer_materialization) && semantic_state &&
        !semantic_state->dma_copies.empty()) {
        const CaptureMemoryReader reader = ordered_gpustate_capture_reader(*semantic_state);
        auto snapshot = [&](uint64_t addr, uint32_t bytes) {
            const auto duplicate = std::find_if(
                pending->pre_submit_memory.begin(), pending->pre_submit_memory.end(),
                [&](const PendingGpuCapture::MemorySnapshot& existing) {
                    return existing.guest_addr == addr && existing.bytes.size() == bytes;
                });
            if (duplicate != pending->pre_submit_memory.end()) return;
            PendingGpuCapture::MemorySnapshot range;
            range.guest_addr = addr;
            range.bytes.resize(bytes);
            range.bytes_read = reader(addr, range.bytes.data(), range.bytes.size());
            pending->pre_submit_memory.push_back(std::move(range));
        };
        for (const auto& copy : semantic_state->dma_copies) {
            snapshot(copy.dst, copy.bytes);
            snapshot(copy.src, copy.bytes);
        }
    }
    // #3908: a deferred (ordered) capture materializes after the submit has executed, so the live
    // RTT cache would hand it post-submit pixels as "seeds" for every target the submit wrote --
    // and the replay then returns its own expected output unchanged. Read those targets now, while
    // they are still pre-submit. The set is the colour targets of the submit's draws (render state
    // per draw): a target this submit's draws never write is identical before and after it, so it
    // is still read live at finish. Snapshotting the whole cache is not an option: on GTA V it
    // exceeds the 1 GiB seed limit. Output-triggered candidates are not snapshotted: most are
    // rejected, and a readback per candidate submit would change the run being captured.
    if (defer_materialization && !output_triggered && semantic_state && g_rtt_seed_reader) {
        std::vector<uint64_t> bases;
        const GpuState* last_state = nullptr;
        for (const GpuState::Draw& draw : semantic_state->draws) {
            if (!draw.state || draw.state.get() == last_state) continue;
            last_state = draw.state.get();
            const RenderState rs = extract_render_state(*draw.state);
            for (uint64_t base : {rs.color0_base, rs.color1_base})
                if (base) bases.push_back(base);
            for (const ColorTargetState& target : rs.color_targets) {
                if (target.base) bases.push_back(target.base);
                if (target.allocation_base) bases.push_back(target.allocation_base);
            }
        }
        std::sort(bases.begin(), bases.end());
        bases.erase(std::unique(bases.begin(), bases.end()), bases.end());
        uint64_t total = 0;
        bool within_limit = true;
        for (uint64_t base : bases) {
            GpuCaptureRttSeed seed;
            if (!g_rtt_seed_reader(base, seed)) {
                pending->pre_submit_rtt_absent.push_back(base);
                continue;
            }
            if (seed.rgba.size() > kMaxTotalRttSeedBytes - total) { within_limit = false; break; }
            total += seed.rgba.size();
            pending->pre_submit_rtt_seeds.push_back(std::move(seed));
        }
        if (within_limit) {
            pending->pre_submit_rtt_seeds_taken = true;
        } else {
            pending->pre_submit_rtt_seeds.clear();
            pending->pre_submit_rtt_absent.clear();
            std::fprintf(stderr,
                         "[gpucap] deferred capture: pre-submit RTT seeds exceed the seed limit; "
                         "seeds will be read after the submit and may hold its own output (#3908)\n");
        }
    }
    // The retained DS cache is read before this submit executes. The existing snapshot reader
    // exports all layers; materialization later keeps only the planes its realized draws use.
    // An empty pre-submit cache is meaningful: a new attachment must not be seeded with the
    // contents it acquired during this submit.
    if (defer_materialization && !output_triggered && semantic_state &&
        !semantic_state->draws.empty() && gpu_capture_ds_seed_snapshot_available()) {
        pending->pre_submit_ds_seeds_taken = read_all_gpu_capture_ds_seeds(
            pending->pre_submit_ds_seeds, pending->pre_submit_ds_error);
        if (!pending->pre_submit_ds_seeds_taken) {
            if (pending->pre_submit_ds_error.empty())
                pending->pre_submit_ds_error = "deferred pre-submit DS snapshot failed";
            std::fprintf(stderr, "[gpucap] deferred pre-submit DS snapshot failed: %s\n",
                         pending->pre_submit_ds_error.c_str());
        }
    }
    // Full output-candidate materialization remains deferred until its pixels match. The small
    // pre-submit snapshots above are the deliberate exception: known DMA endpoints cannot be
    // recovered after execution, while every unrelated guest resource and renderer cache remains
    // untouched for rejected candidates.
    if (output_triggered || defer_materialization || pending->resource_provenance_armed)
        return pending;
    std::string error;
    if (!materialize_pending_gpu_capture(*pending, draws, computes, operations,
                                         semantic_state, exact_failures, error)) {
        std::fprintf(stderr, "[gpucap] capture failed: %s\n", error.c_str()); return {};
    }
    // A normal one-shot capture has the same temporal DS dependency as a timeline endpoint.  The
    // renderer callback runs before this submit is executed, so these are the exact pre-submit
    // planes consumed by depth/stencil reads in the capsule.  Timeline capture has always added
    // them explicitly; omitting them here made F9/environment capsules replay a different frame
    // whenever the selected submit reused persistent depth or stencil from an earlier submit.
    std::fprintf(stderr, "[gpucap] captured %s submit %llu: %zu draws, %zu computes, "
                         "%zu DMA copies, %zu operations, %zu blobs, %zu RTT seeds, "
                         "%zu DS seeds -> %s\n",
                 interactive ? "interactive" : "match",
                 static_cast<unsigned long long>(m.submit_index),
                 pending->capture.draws.size(), pending->capture.computes.size(),
                 pending->capture.dma_copies.size(), pending->capture.operations.size(),
                 pending->capture.blobs.size(),
                 pending->capture.rtt_seeds.size(), pending->capture.ds_seeds.size(),
                 pending->path.c_str());
    return pending;
}

bool finish_requested_gpu_capture(std::unique_ptr<PendingGpuCapture> pending,
                                  const std::vector<uint8_t>& output, std::string& error,
                                  const std::vector<DrawItem>* draws,
                                  const std::vector<ComputeItem>* computes,
                                  const std::vector<SubmitOperation>* operations,
                                  const GpuState* semantic_state,
                                  const std::vector<OperationRealizationFailure>* exact_failures) {
    if (!pending) return true;
    // Close the environment capture window once its one-shot is settled, whichever way this returns:
    // an AT/selector capture is claimed before begin returns, an output-triggered one only on a match.
    struct EnvWindowCloser {
        const PendingGpuCapture& pending;
        ~EnvWindowCloser() {
            if (pending.env_capture && (!pending.output_triggered ||
                                        g_output_capture_claimed.load(std::memory_order_acquire)))
                g_env_capture_finished.store(true, std::memory_order_release);
        }
    } env_window_closer{*pending};
    if (pending->output_triggered) {
        size_t nonzero = 0;
        if (!gpu_capture_output_nonzero_matches(output, pending->output_min_nonzero,
                                                pending->output_max_nonzero, &nonzero)) {
            std::fprintf(stderr,
                         "[gpucap] output candidate submit %llu rejected: nonzero=%zu range=%zu..%zu\n",
                         static_cast<unsigned long long>(pending->capture.metadata.submit_index), nonzero,
                         pending->output_min_nonzero, pending->output_max_nonzero);
            return true;
        }
        if (g_output_capture_claimed.load(std::memory_order_acquire)) return true;
        std::fprintf(stderr,
                     "[gpucap] output trigger matched submit %llu: nonzero=%zu range=%zu..%zu\n",
                     static_cast<unsigned long long>(pending->capture.metadata.submit_index), nonzero,
                     pending->output_min_nonzero, pending->output_max_nonzero);
        if (!draws || !operations) {
            error = "output-triggered capture is missing its synchronous submit state";
            return false;
        }
        if (!validate_pending_resource_provenance(*pending, error)) return false;
        static const std::vector<ComputeItem> no_computes;
        if (!materialize_pending_gpu_capture(*pending, *draws,
                                             computes ? *computes : no_computes,
                                             *operations, semantic_state, exact_failures, error))
            return false;
        if (!finalize_pending_resource_provenance(*pending, error)) return false;
        if (g_output_capture_claimed.exchange(true, std::memory_order_acq_rel)) return true;
        std::fprintf(stderr,
                     "[gpucap] captured output match submit %llu: %zu draws, %zu computes, "
                     "%zu operations, %zu blobs, %zu RTT seeds, %zu DS seeds -> %s\n",
                     static_cast<unsigned long long>(pending->capture.metadata.submit_index),
                     pending->capture.draws.size(), pending->capture.computes.size(),
                     pending->capture.operations.size(), pending->capture.blobs.size(),
                     pending->capture.rtt_seeds.size(), pending->capture.ds_seeds.size(),
                     pending->path.c_str());
    }
    if (!pending->materialized) {
        if (!draws || !operations) {
            error = "deferred capture is missing its exact submit realization";
            return false;
        }
        if (!validate_pending_resource_provenance(*pending, error)) return false;
        static const std::vector<ComputeItem> no_computes;
        if (!materialize_pending_gpu_capture(*pending, *draws,
                                             computes ? *computes : no_computes,
                                             *operations, semantic_state, exact_failures, error))
            return false;
        if (!finalize_pending_resource_provenance(*pending, error)) return false;
        std::fprintf(stderr,
                     "[gpucap] captured deferred submit %llu: %zu draws, %zu computes, "
                     "%zu operations, %zu failures -> %s\n",
                     static_cast<unsigned long long>(pending->capture.metadata.submit_index),
                     pending->capture.draws.size(), pending->capture.computes.size(),
                     pending->capture.operations.size(),
                     pending->capture.failure_diagnostics.size(), pending->path.c_str());
    }
    const auto scanout_entry = std::find_if(
        pending->capture.metadata.renderer_env.begin(),
        pending->capture.metadata.renderer_env.end(), [](const auto& entry) {
            return entry.first == kGpuReplayScanoutAddressEnv;
        });
    const uint64_t scanout = scanout_entry == pending->capture.metadata.renderer_env.end()
        ? 0 : parse_gpu_replay_scanout_address(scanout_entry->second.c_str());
    const bool writes_scanout = scanout && std::any_of(
        pending->capture.draws.begin(), pending->capture.draws.end(),
        [scanout](const GpuCapturedDraw& draw) {
            if (draw.ps.cb_resolve)
                return (draw.color_targets[1].base ? draw.color_targets[1].base :
                        draw.color1_base) == scanout;
            for (size_t slot = 0; slot < kColorTargetCount; ++slot) {
                const auto& target = draw.color_targets[slot];
                const uint64_t base = target.base ? target.base :
                    (slot == 0 ? draw.color0_base : slot == 1 ? draw.color1_base : 0);
                const auto& ps_target = draw.ps.color_targets[slot];
                uint32_t mask = ps_target.write_mask;
                if (!ps_target.format && !target.base && slot == 0)
                    mask = draw.ps.color_write_mask;
                else if (!ps_target.format && !target.base && slot == 1)
                    mask = draw.ps.color1_write_mask;
                if (base == scanout && mask) return true;
            }
            return false;
        });
    // Presentation bytes are an oracle only when a graphics draw wrote a known scanout. A missing
    // scanout identity proves no relationship either. A compute storage alias may also write it,
    // but this capture path has no proof for that case; fail closed until it does.
    const bool no_proven_scanout_draw = !writes_scanout;
    if (no_proven_scanout_draw)
        pending->capture.metadata.renderer_env.emplace_back(kGpuReplayNoScanoutDrawEnv, "1");
    pending->capture.expected_output_valid = !output.empty() && !no_proven_scanout_draw;
    pending->capture.expected_output_bytes = pending->capture.expected_output_valid ? output.size() : 0;
    pending->capture.expected_output_hash = pending->capture.expected_output_valid
        ? gpu_capture_hash(output) : 0;
    if (!write_gpu_capture(pending->path, pending->capture, error)) return false;
    if (!pending->capture.expected_output_valid) {
        std::fprintf(stderr, "[gpucap] wrote %s without output oracle%s\n",
                     pending->path.c_str(),
                     !output.empty() && !scanout ? " (scanout identity unavailable)" :
                     !output.empty() && no_proven_scanout_draw
                         ? " (no graphics draw wrote scanout)" : "");
    } else {
        std::fprintf(stderr, "[gpucap] wrote %s output_bytes=%zu hash=%016llx\n",
                     pending->path.c_str(), output.size(),
                     static_cast<unsigned long long>(pending->capture.expected_output_hash));
    }
    return true;
}

} // namespace prosper::gpu
