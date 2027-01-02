#include "gpu/execute/looped_descriptor_loads.hpp"
#include "gpu/execute/pointer_window.hpp"
#include "gpu/execute/shader_cache_internal.hpp"
#include "diagnostics/exit_reports.hpp"
#include "diagnostics/perf/perf_ledger.hpp"
#include "gpu/execute/shader_source_window.hpp"
#include "gpu/recompiler/images_beside_atomics.hpp"
#include "gpu/recompiler/rdna2_vector_scalar_results.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <shared_mutex>

namespace prosper::gpu {
namespace {
struct ShaderDecodeCache {
    // Shared by the lookups: every draw asks several times, on all the draw workers at once.
    std::shared_mutex mutex;
    std::unordered_map<uintptr_t, DecodedShaderEntry> entries;
    ShaderDecodeCacheStats stats;   // without the hits
    std::atomic<uint64_t> hits{0}, use_counter{0};
};

ShaderDecodeCache& shader_decode_cache() {
    static ShaderDecodeCache cache;
    return cache;
}

// What the caches held at the end, and whether they had to let anything go: a program that does not
// fit is decoded and analysed again at every draw.
void report_shader_caches() {
    const auto line = [](const char* name, const auto& stats) {
        std::fprintf(stderr,
                     "[shader-caches] %s: %llu programs, %.0f MiB, %llu misses, %llu evictions\n",
                     name, static_cast<unsigned long long>(stats.entries),
                     static_cast<double>(stats.bytes) / (1024.0 * 1024.0),
                     static_cast<unsigned long long>(stats.misses),
                     static_cast<unsigned long long>(stats.evictions));
    };
    line("decode", shader_decode_cache_stats());
    line("analysis", shader_analysis_cache_stats());
}

uint64_t shader_decode_cache_limit_bytes() {
    constexpr uint64_t default_bytes = kShaderProgramCacheBytes;
    const char* value = getenv("PROSPER_SHADER_DECODE_CACHE_MB");
    if (!value || !*value) return default_bytes;
    char* end = nullptr;
    const unsigned long long mib = strtoull(value, &end, 10);
    if (end == value || *end != '\0') return default_bytes;
    return std::min<uint64_t>(mib, 1024ull) * 1024 * 1024;
}

} // namespace

std::shared_ptr<const DecodedShader> decode_shader_cached(const uint32_t* code, size_t dwords) {
    dwords = shader_source_dwords(uint64_t(uintptr_t(code)), dwords);
    auto decode = [&] {
        auto result = std::make_shared<DecodedShader>();
        result->source_dwords = dwords;
        if (!code || !dwords) return result;
        // Fold/proof share one bounded byte version; truncated encoded operands are not zeros.
        const std::vector<uint32_t> snapshot = shader_source_snapshot(code, dwords);
        std::vector<Rdna2Inst> decoded;
        const size_t consumed = rdna2_walk(snapshot.data(), snapshot.size(), decoded);
        result->code.assign(snapshot.begin(), snapshot.begin() + consumed);
        result->packet_requirements = fragment_packet_vgpr_requirements(
            result->code, decoded, FragmentPacketExportObservation::Architectural);
        for (const auto [index, stage] : {std::pair{0u, ShaderProgramStage::Vertex},
                                          std::pair{1u, ShaderProgramStage::Fragment}}) {
            result->original_effects[index] =
                original_graphics_stage_effects(result->code, decoded, stage);
            if (consumed != snapshot.size())
                result->original_effects[index].rejection =
                    "original-stage-registered-tail-unproved";
        }
        if (!decoded.empty()) {
            const Rdna2Inst& last = decoded.back();
            result->terminated =
                last.is_end || last.fmt == Rdna2Format::Unknown || last.len_dwords == 0;
        }
        // The fold ignores most vector/control/export instructions unless the decoder reports an SGPR
        // destination (the conservative unknown-value invalidation). Scalar lane spills are the exception:
        // retain their spill VGPR writes too, so an ordinary VGPR write invalidates any saved lane values.
        result->constant_samplers = constant_samplers(decoded);
        result->address_loads = address_loads(decoded);
        result->looped_descriptor_loads = looped_descriptor_loads(decoded);
        std::set<int> scalar_spill_vgprs;
        std::set<int> fetch_vaddr_vgprs;
        std::set<int> zero_mip_vgprs;
        for (const Rdna2Inst& instruction : decoded) {
            if (instruction.fmt == Rdna2Format::VOP3 && instruction.opcode == 0x361 &&
                instruction.dst.value >= 0 && instruction.dst.value < 256)
                result->scalar_spill_written_vgprs.set(static_cast<size_t>(instruction.dst.value));
            if ((instruction.fmt == Rdna2Format::MUBUF || instruction.fmt == Rdna2Format::MTBUF) &&
                instruction.src[0].kind == OperandKind::VGPR)
                fetch_vaddr_vgprs.insert(instruction.src[0].value);
            uint32_t mip_vgpr = 0;
            if (rdna2_mimg_zero_mip_shape(instruction, &mip_vgpr))
                zero_mip_vgprs.insert(static_cast<int>(mip_vgpr));
            if (instruction.fmt == Rdna2Format::VOP3) {
                if (instruction.opcode == 0x361 && instruction.dst.kind == OperandKind::VGPR)
                    scalar_spill_vgprs.insert(instruction.dst.value);   // v_writelane_b32
                else if (instruction.opcode == 0x360 &&
                         instruction.src[0].kind == OperandKind::VGPR)
                    scalar_spill_vgprs.insert(instruction.src[0].value);   // v_readlane_b32
            }
        }
        // A selector that fills an address register passes on the index of the register it picks, so
        // that register's writers count as well: `v5 += start vertex; v0 = select(v8, v5)`.
        const auto is_index_select = [](const Rdna2Inst& instruction) {
            return ((instruction.fmt == Rdna2Format::VOP3 && instruction.opcode == 0x101) ||
                    (instruction.fmt == Rdna2Format::VOP2 && instruction.opcode == 0x01)) &&
                   instruction.dst.kind == OperandKind::VGPR;
        };
        for (bool grew = true; grew;) {
            grew = false;
            for (const Rdna2Inst& instruction : decoded) {
                if (!is_index_select(instruction) ||
                    !fetch_vaddr_vgprs.contains(instruction.dst.value))
                    continue;
                for (const Operand& source : {instruction.src[0], instruction.src[1]})
                    if (source.kind == OperandKind::VGPR)
                        grew |= fetch_vaddr_vgprs.insert(source.value).second;
            }
        }
        auto retain_fold_instructions = [&](const std::vector<Rdna2Inst>& source,
                                            std::vector<Rdna2Inst>& retained) {
            retained.reserve(source.size());
            const ScalarValueRegisters values(source);
            for (const Rdna2Inst& instruction : source) {
                if (instruction.is_end) break;
                const bool scalar_spill =
                    instruction.fmt == Rdna2Format::VOP3 &&
                    (instruction.opcode == 0x360 || instruction.opcode == 0x361);
                const bool vector_index_select = is_index_select(instruction) &&
                                                 fetch_vaddr_vgprs.contains(instruction.dst.value);
                // Index provenance begins at the hardware ABI VGPRs and is killed by any later shader
                // computation of a register used as VADDR. Keep only writes to actual fetch-address
                // registers; retaining every VALU instruction would make the otherwise-small scalar fold
                // walk large UE shaders in full. This is what distinguishes DQ's first v5=vertex_id fetch
                // from its later v5=3*vertex_id+1 packed-attribute fetch.
                const bool fetch_vaddr_write = instruction.dst.kind == OperandKind::VGPR &&
                                               fetch_vaddr_vgprs.contains(instruction.dst.value);
                const bool scalar_spill_invalidation =
                    instruction.dst.kind == OperandKind::VGPR &&
                    scalar_spill_vgprs.contains(instruction.dst.value);
                // The zero-mip proof needs the unambiguous reaching definition of one exact address
                // VGPR. Retain every possible writer whose (at most four-dword) result overlaps it;
                // false-positive retention is cheap, while dropping one would accept a stale v_mov.
                bool zero_mip_write = false;
                if (instruction.dst.kind == OperandKind::VGPR) {
                    for (int reg : zero_mip_vgprs)
                        if (instruction.dst.value <= reg && instruction.dst.value + 3 >= reg) {
                            zero_mip_write = true;
                            break;
                        }
                }
                const bool zero_mip_definition =
                    zero_mip_write && instruction.fmt == Rdna2Format::VOP1 &&
                    instruction.opcode == 0x01u && instruction.len_dwords == 1u &&
                    !instruction.has_modifier && instruction.src[0].kind == OperandKind::SGPR;
                const bool zero_mip_intervening_write = zero_mip_write && !zero_mip_definition;
                const bool fold_format =
                    instruction.fmt == Rdna2Format::SOP1 || instruction.fmt == Rdna2Format::SOP2 ||
                    instruction.fmt == Rdna2Format::SOPC || instruction.fmt == Rdna2Format::SOPK ||
                    instruction.fmt == Rdna2Format::SOPP || instruction.fmt == Rdna2Format::SMEM ||
                    instruction.fmt == Rdna2Format::MIMG || instruction.fmt == Rdna2Format::MUBUF ||
                    instruction.fmt == Rdna2Format::MTBUF;
                if (fold_format || rdna2_instruction_may_change_exec(instruction) || scalar_spill ||
                    vector_index_select || fetch_vaddr_write || scalar_spill_invalidation ||
                    zero_mip_definition || zero_mip_intervening_write ||
                    instruction.dst.kind == OperandKind::SGPR || values.replaced_by(instruction) ||
                    global_load_has_scalar_base(instruction))
                    retained.push_back(instruction);
            }
        };
        // Retain only instructions that can affect fold state or emit a descriptor use, preserving
        // their original order and PCs. Prove shader-constant branches against the FULL decoded
        // stream first: the compact fold stream intentionally omits most VALU, including implicit
        // VCC writers that must invalidate a scalar-data proof through s106:s107.
        result->raw_wave_wide_data_load_pcs = rdna2_raw_wave_wide_data_loads(decoded);
        // The answer for a known width is a subset of the default one, so an empty default needs no
        // second classification, and that is nearly every program.
        if (!result->raw_wave_wide_data_load_pcs.empty()) {
            result->raw_wave_wide_data_load_pcs_wave64 =
                rdna2_raw_wave_wide_data_loads(decoded, WaveWidth::Wave64);
            result->raw_wave_wide_data_load_pcs_wave32 =
                rdna2_raw_wave_wide_data_loads(decoded, WaveWidth::Wave32);
        }
        result->fragment_compiles_wave64 =
            rdna2_fragment_compiles_wave64(result->code.data(), result->code.size());
        result->gathers_at_lod =
            std::any_of(decoded.begin(), decoded.end(), [](const Rdna2Inst& in) {
                return in.fmt == Rdna2Format::MIMG &&
                       (in.opcode == kMimgOpcodeGather4L || in.opcode == kMimgOpcodeSampleLO);
            });
        result->addresses_1d = std::ranges::any_of(decoded, [](const Rdna2Inst& in) {
            return in.fmt == Rdna2Format::MIMG && (in.mimg_dim == 0u || in.mimg_dim == 4u);
        });
        result->loads_at_mip = std::ranges::any_of(decoded, [](const Rdna2Inst& in) {
            return in.fmt == Rdna2Format::MIMG && in.opcode == kMimgOpcodeLoadMip;
        });
        result->image_atomic_pcs = image_atomic_pcs(decoded);
        result->raw_data_load_pcs = rdna2_raw_data_loads(decoded);
        result->raw_x2_data_load_pcs = rdna2_proven_raw_x2_data_loads(decoded);
        result->raw_immediate_wide_data_load_pcs =
            rdna2_proven_raw_immediate_wide_data_loads(decoded);
        // The wave size is not known here. The recompiler asks again with the real one and refuses a
        // program that needs a load this answer leaves out.
        result->raw_register_wide_data_load_pcs = rdna2_proven_raw_register_wide_data_loads(
            decoded, &result->raw_offset_scalar_source_pcs, WaveWidth::Wave64);
        result->raw_owned_wide_data_load_pcs = rdna2_owned_raw_wide_data_loads(decoded);
        result->raw_nested_wide_data_load_pcs = rdna2_proven_raw_nested_wide_data_loads(decoded);
        retain_fold_instructions(decoded, result->instructions);
        if (!decoded.empty() && decoded.back().is_end) {
            result->fold_tail.end_pc = decoded.back().pc + decoded.back().len_dwords;
            // rdna2_append_closed_tail_blocks follows only direct branches; the fold additionally
            // refuses a tail holding any transfer its plan cannot count (fold_uncounted_transfer),
            // the same set it refuses in the body.
            std::vector<Rdna2Inst> with_tail = decoded;
            result->fold_tail.closed =
                rdna2_append_closed_tail_blocks(snapshot.data(), snapshot.size(), with_tail) &&
                std::none_of(with_tail.begin() + static_cast<std::ptrdiff_t>(decoded.size()),
                             with_tail.end(), fold_uncounted_transfer);
        } else if (!decoded.empty()) {
            result->fold_tail.end_pc = decoded.back().pc + decoded.back().len_dwords;
        }
        std::vector<Rdna2Inst> shader_constant_decoded = decoded;
        result->shader_constant_specialized =
            rdna2_specialize_shader_constant_branches(shader_constant_decoded) != 0;
        if (result->shader_constant_specialized)
            retain_fold_instructions(shader_constant_decoded, result->shader_constant_instructions);
        if (fold_control_cache_enabled()) {
            result->control_plan = build_fold_control_plan(result->instructions, result->fold_tail);
            if (result->shader_constant_specialized)
                result->shader_constant_control_plan = build_fold_control_plan(
                    result->shader_constant_instructions, result->fold_tail);
        }
        result->bytes =
            static_cast<uint64_t>(result->code.size()) * sizeof(uint32_t) +
            result->packet_requirements.retained_bytes() +
            result->original_effects[0].retained_bytes() +
            result->original_effects[1].retained_bytes() +
            static_cast<uint64_t>(result->instructions.size() +
                                  result->shader_constant_instructions.size()) *
                sizeof(Rdna2Inst) +
            sizeof(result->scalar_spill_written_vgprs) + result->control_plan.allocated_bytes() +
            result->shader_constant_control_plan.allocated_bytes() +
            result->constant_samplers.capacity() * sizeof(ConstantSampler) +
            (result->looped_descriptor_loads.capacity() +
             result->raw_wave_wide_data_load_pcs.capacity() +
             result->raw_wave_wide_data_load_pcs_wave64.capacity() +
             result->raw_data_load_pcs.capacity() + result->raw_x2_data_load_pcs.capacity() +
             result->raw_immediate_wide_data_load_pcs.capacity() +
             result->raw_register_wide_data_load_pcs.capacity() +
             result->raw_offset_scalar_source_pcs.capacity() +
             result->raw_owned_wide_data_load_pcs.capacity() +
             result->raw_nested_wide_data_load_pcs.capacity()) *
                sizeof(uint32_t);
        return result;
    };

    if (!code || !dwords) return decode();
    auto& cache = shader_decode_cache();
    if (PROSPER_ENV_ON("PROSPER_NO_SHADER_DECODE_CACHE")) {
        std::lock_guard lock(cache.mutex);
        ++cache.stats.bypasses;
        return decode();
    }

    const uintptr_t address = reinterpret_cast<uintptr_t>(code);
    std::shared_ptr<const DecodedShader> cached;
    {
        const std::shared_lock lock(cache.mutex);
        if (const auto found = cache.entries.find(address); found != cache.entries.end()) {
            cached = found->second.shader;
            found->second.last_use.store(cache.use_counter.fetch_add(1, std::memory_order_relaxed) +
                                             1,
                                         std::memory_order_relaxed);
        }
    }
    {
        // The comparison with guest memory needs no lock: the decoded program never changes.
        if (cached) {
            const bool compatible_length = cached->terminated || cached->source_dwords == dwords;
            const uint64_t code_bytes =
                static_cast<uint64_t>(cached->code.size()) * sizeof(uint32_t);
            const bool readable =
                code_bytes == 0 ||
                (code_bytes <= UINT32_MAX && guest_readable(address, (uint32_t)code_bytes));
            if (compatible_length && cached->code.size() <= dwords && readable &&
                (code_bytes == 0 || memcmp(code, cached->code.data(), (size_t)code_bytes) == 0)) {
                cache.hits.fetch_add(1, std::memory_order_relaxed);
                return cached;
            }
        }
        const std::lock_guard lock(cache.mutex);
        const auto found = cached ? cache.entries.find(address) : cache.entries.end();
        if (found != cache.entries.end() && found->second.shader == cached) {
            cache.stats.bytes -= cached->bytes;
            cache.entries.erase(found);
            ++cache.stats.invalidations;
        }
        ++cache.stats.misses;
    }

    static std::once_flag reported;
    std::call_once(reported, [] { diagnostics::register_exit_report(report_shader_caches); });

    auto decoded = decode();
    std::lock_guard lock(cache.mutex);
    // Another cold worker may have populated this address while decode ran. Replace it only after
    // removing its accounted bytes; returned shared_ptrs remain valid independently of the map entry.
    auto concurrent = cache.entries.find(address);
    if (concurrent != cache.entries.end()) {
        cache.stats.bytes -= concurrent->second.shader->bytes;
        cache.entries.erase(concurrent);
    }
    constexpr size_t max_entries = kShaderProgramCacheEntries;
    const uint64_t limit = shader_decode_cache_limit_bytes();
    while (!cache.entries.empty() &&
           (cache.entries.size() >= max_entries || cache.stats.bytes + decoded->bytes > limit)) {
        auto oldest = cache.entries.begin();
        for (auto it = std::next(cache.entries.begin()); it != cache.entries.end(); ++it)
            if (it->second.last_use < oldest->second.last_use) oldest = it;
        cache.stats.bytes -= oldest->second.shader->bytes;
        cache.entries.erase(oldest);
        ++cache.stats.evictions;
        prosper::diagnostics::perf::add(prosper::diagnostics::perf::Counter::ShaderDecodeEvictions);
    }
    if (!decoded->code.empty() && decoded->bytes <= limit && max_entries != 0) {
        DecodedShaderEntry& entry = cache.entries[address];
        entry.shader = decoded;
        entry.last_use = cache.use_counter.fetch_add(1) + 1;
        cache.stats.bytes += decoded->bytes;
    }
    cache.stats.entries = cache.entries.size();
    return decoded;
}

ShaderDecodeCacheStats shader_decode_cache_stats() {
    auto& cache = shader_decode_cache();
    std::lock_guard lock(cache.mutex);
    ShaderDecodeCacheStats stats = cache.stats;
    stats.entries = cache.entries.size();
    stats.hits = cache.hits.load();
    return stats;
}

void clear_shader_decode_cache() {
    auto& cache = shader_decode_cache();
    std::lock_guard lock(cache.mutex);
    cache.entries.clear();
    cache.stats = {};
    cache.hits = 0;
    cache.use_counter = 0;
}

}   // namespace prosper::gpu
