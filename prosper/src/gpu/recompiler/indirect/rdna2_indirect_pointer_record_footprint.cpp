// The general form of the pointer-record proof: every GLOBAL access of a program loads through one
// 64-bit pointer that a structured buffer holds in each record, at constant offsets.
//
//     buffer_load_dwordx2 v[7:8], v31, s[4:7], 0 idxen     ; record v31 holds a pointer
//     ...
//     global_load_dwordx3 v[1:3], v[7:8], off offset:272   ; what the pointer points at
//
// Nothing here depends on the rest of the program: the pointer a load uses is the one the record
// load wrote, in the same lane, or the proof refuses. So the bytes any lane can ask for are
// [pointer, pointer + the farthest constant offset) of some record of the buffer.
#include "gpu/recompiler/indirect/rdna2_indirect_pointer_analysis.hpp"

#include "gpu/recompiler/compiler_resource_access.hpp"
#include "gpu/recompiler/ir/analysis/lane_sets.hpp"
#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>

namespace prosper::gpu {

bool guest_readable(uint64_t address, uint32_t bytes);

namespace {

using ir::analysis::kNoLanes;
using ir::analysis::LaneSet;
using ir::analysis::LaneSets;

struct Consumers {
    uint32_t address_vgpr = UINT32_MAX;
    uint32_t footprint_bytes = 0;   // from the pointer to the end of the farthest access
    std::vector<IndirectPointerAccessProof> accesses;
    std::vector<uint32_t> instructions;   // their indices
};

uint32_t raw_load_components(uint32_t opcode) {
    switch (opcode) {
        case kMubufOpcodeLoadDword: return 1u;
        case kMubufOpcodeLoadDwordX2: return 2u;
        case kMubufOpcodeLoadDwordX3: return 3u;
        case kMubufOpcodeLoadDwordX4: return 4u;
        default: return 0u;
    }
}

// Every FLAT-format instruction must be one of these loads: a GLOBAL store could change a record or
// what it points at, and an access through another address would stay unproved anyway.
std::optional<Consumers> find_consumers(std::span<const Rdna2Inst> ins) {
    Consumers result;
    for (uint32_t index = 0; index < ins.size(); ++index) {
        const Rdna2Inst& in = ins[index];
        if (in.fmt != Rdna2Format::FLAT) continue;
        const uint32_t components = raw_load_components(in.opcode);
        const int32_t offset = static_cast<int32_t>(in.literal);
        if (!components || in.flat_segment != 2u || in.flat_glc || in.flat_slc || in.flat_dlc ||
            in.flat_lds || in.len_dwords != 2u || offset < 0 || in.dst.kind != OperandKind::VGPR ||
            in.src[0].kind != OperandKind::VGPR || in.src[0].value < 0 || in.src[0].value >= 255 ||
            in.src[1].kind != OperandKind::Special || in.src[1].value != 125)
            return std::nullopt;
        const uint32_t address = static_cast<uint32_t>(in.src[0].value);
        if (result.address_vgpr != UINT32_MAX && result.address_vgpr != address)
            return std::nullopt;
        result.address_vgpr = address;
        const uint32_t bytes = components * sizeof(uint32_t);
        result.footprint_bytes =
            std::max(result.footprint_bytes, static_cast<uint32_t>(offset) + bytes);
        result.accesses.push_back({in.pc,
                                   {in.words[0], in.words[1]},
                                   address,
                                   static_cast<uint32_t>(offset),
                                   sizeof(uint32_t),
                                   components});
        result.instructions.push_back(index);
    }
    if (result.accesses.empty()) return std::nullopt;
    return result;
}

bool overlaps(uint32_t first, uint32_t count, uint32_t other, uint32_t other_count) {
    return count && first < other + other_count && other < first + count;
}

// An over-count: a store's VDATA, which it only reads, counts as written.
bool may_write_pair(const Rdna2Inst& in, uint32_t pair) {
    const int status = rdna2_tfe_status_vgpr(in);
    if (status >= 0 && overlaps(static_cast<uint32_t>(status), 1u, pair, 2u)) return true;
    const auto& effects = rdna2_instruction_effects(in);
    if (effects.writes_src0 && in.src[0].kind == OperandKind::VGPR) return true;
    if (effects.m0_relative != Rdna2M0Relative::None && in.dst.kind == OperandKind::VGPR)
        return true;
    return in.dst.kind == OperandKind::VGPR && in.dst.value >= 0 &&
           overlaps(static_cast<uint32_t>(in.dst.value), rdna2_vgpr_destination_span(in), pair, 2u);
}

// A record load of the whole pair: indexed, at a constant offset, straight from memory.
bool loads_record_pointer(const Rdna2Inst& in, uint32_t pair) {
    const uint32_t components = in.fmt == Rdna2Format::MUBUF ? raw_load_components(in.opcode) : 0u;
    constexpr uint32_t kOffen = 1u << 12u, kIdxen = 1u << 13u;
    return components >= 2u && in.len_dwords == 2u && in.dst.kind == OperandKind::VGPR &&
           static_cast<uint32_t>(in.dst.value) <= pair &&
           pair + 2u <= static_cast<uint32_t>(in.dst.value) + components &&
           (in.literal & (kOffen | kIdxen)) == kIdxen && in.src[2].kind == OperandKind::InlineInt &&
           in.src[2].value == 0 && !in.mubuf_glc && !in.mubuf_dlc && !in.mubuf_lds && !in.mubuf_tfe;
}

// Whether every consumer reads, in each of its lanes, the pointer that `source` loaded there in the
// current pass of every loop around it. Forward over the graph; any other write of the pair ends it.
bool pointer_comes_from(uint32_t source, std::span<const Rdna2Inst> ins, const Consumers& consumers,
                        const ir::cfg::GuestCfg& cfg, const ir::cfg::ExecValues& values,
                        const LaneSets& lanes) {
    std::vector<std::optional<LaneSet>> at_exit(cfg.blocks.size());   // unset: not reached yet
    std::vector<LaneSet> before(ins.size(), kNoLanes);
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t block : cfg.rpo) {
            std::optional<LaneSet> held;
            if (block == 0u) held = kNoLanes;
            for (uint32_t pred : cfg.preds[block]) {
                const std::optional<LaneSet>& left = at_exit[pred];
                if (cfg.reachable[pred] && left) held = held ? lanes.meet(*held, *left) : *left;
            }
            LaneSet state = held.value_or(kNoLanes);
            if (!lanes.valid_at_entry(state, block)) state = kNoLanes;
            for (uint32_t i = cfg.blocks[block].first; i <= cfg.blocks[block].last; ++i) {
                before[i] = state;
                if (i == source)
                    state = lanes.of(values.exec_before[i]);
                else if (may_write_pair(ins[i], consumers.address_vgpr))
                    state = kNoLanes;
            }
            if (at_exit[block] == state) continue;
            at_exit[block] = state;
            changed = true;
        }
    }
    return std::ranges::all_of(consumers.instructions, [&](uint32_t index) {
        const LaneSet reader = lanes.of(values.exec_before[index]);
        return before[index] != kNoLanes && reader != kNoLanes &&
               lanes.within(reader, before[index]);
    });
}

// The one instruction every consumer's pointer comes from, or none. Another load may reuse the
// registers later in the program.
std::optional<uint32_t> pointer_source(std::span<const Rdna2Inst> ins, const Consumers& consumers,
                                       uint32_t wave_size) {
    std::vector<uint32_t> candidates;
    for (uint32_t index = 0; index < ins.size(); ++index)
        if (loads_record_pointer(ins[index], consumers.address_vgpr)) candidates.push_back(index);
    if (candidates.empty()) return std::nullopt;

    const auto cfg = ir::cfg::build_guest_cfg(ins, {});
    for (uint32_t block : cfg.rpo)
        if (cfg.blocks[block].term == ir::cfg::Terminator::IndirectUnknown) return std::nullopt;
    const auto values = ir::cfg::build_exec_values(cfg, ins, {.ancestor_relations = true});
    const LaneSets lanes(cfg, ins, values, {.wave_size = wave_size});
    for (uint32_t source : candidates)
        if (pointer_comes_from(source, ins, consumers, cfg, values, lanes)) return source;
    return std::nullopt;
}

const ShaderResource* unique_resource_at(const ShaderResourceTable& resources, uint32_t pc) {
    const ShaderResource* result = nullptr;
    for (const ShaderResource& resource : resources.resources) {
        if (resource.fetch_pc != pc) continue;
        if (result) return nullptr;
        result = &resource;
    }
    return result;
}

const uint8_t* record_bytes(const ShaderResource& source) {
    if (compiler_resource_has_host_data(source) && source.host_data_size >= source.size)
        return compiler_resource_data(source, source.size);
    compiler_resource_forbid_guest_read();
    return guest_readable(source.gpu_addr, source.size)
               ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(source.gpu_addr))
               : nullptr;
}

// FLAT is find_consumers' business, and LDS and GDS are no guest memory.
bool may_write_memory(const Rdna2Inst& in) {
    const auto& effects = rdna2_instruction_effects(in);
    if (in.fmt == Rdna2Format::SMEM)
        return effects.smem == Rdna2ScalarMemory::None ||
               effects.smem == Rdna2ScalarMemory::Store ||
               effects.smem == Rdna2ScalarMemory::Atomic;
    if (in.fmt != Rdna2Format::MUBUF && in.fmt != Rdna2Format::MTBUF && in.fmt != Rdna2Format::MIMG)
        return false;
    return !effects.memory.described || (effects.memory.access != Rdna2MemoryAccess::Load &&
                                         effects.memory.access != Rdna2MemoryAccess::CacheControl);
}

// The carrier is a copy taken before the dispatch runs, so nothing the dispatch writes may be
// among the bytes it copied. A write whose target or size is not known could be.
bool writes_stay_clear(std::span<const Rdna2Inst> ins, const ShaderResourceTable& resources,
                       const ShaderResource& source,
                       std::span<const IndirectBufferRelocationRecord> records) {
    for (const Rdna2Inst& in : ins) {
        if (!may_write_memory(in)) continue;
        const ShaderResource* target = resources.by_fetch_pc(in.pc);
        if (!target || !target->gpu_addr || !target->size) return false;
        const uint64_t begin = target->gpu_addr, end = begin + target->size;
        const auto hit = [&](uint64_t first, uint64_t bytes) {
            return bytes && first < end && begin < first + bytes;
        };
        if (hit(source.gpu_addr, source.size)) return false;
        for (const auto& record : records)
            if (hit(record.guest_address, record.byte_count)) return false;
    }
    return true;
}

// A record whose bytes are only partly mapped has no copy, so its loads read 0 where the console
// would read real memory. That loses data, so it is said.
void report_partly_mapped(uint32_t load_pc, uint32_t records, uint64_t first, uint32_t bytes) {
    static std::atomic<uint32_t> reports{0};
    constexpr uint32_t kMaxReports = 16;
    const uint32_t report = reports.fetch_add(1, std::memory_order_relaxed);
    if (report >= kMaxReports) return;
    std::fprintf(stderr,
                 "[record-pointer] partly mapped: the record load at pc=%u has %u record(s) whose "
                 "%u bytes are not all mapped, first at 0x%llx; loads through them read 0%s\n",
                 load_pc, records, bytes, static_cast<unsigned long long>(first),
                 report + 1 == kMaxReports ? " (no further reports)" : "");
}

}   // namespace

bool analyze_rdna2_record_pointer_footprint(const uint32_t* code, size_t dwords,
                                            const ComputeShaderConfig& config,
                                            const ShaderResourceTable& resources,
                                            IndirectPointerRelocationProof& proof,
                                            const std::vector<Rdna2Inst>* decoded) {
    proof = {};
    if (!code || !dwords || (config.wave_size != 32u && config.wave_size != 64u)) return false;
    std::vector<Rdna2Inst> walked;
    if (!decoded) rdna2_walk(code, dwords, walked);
    const std::vector<Rdna2Inst>& ins = decoded ? *decoded : walked;
    const auto consumers = find_consumers(ins);
    if (!consumers) return false;
    const auto source_index = pointer_source(ins, *consumers, config.wave_size);
    if (!source_index) return false;
    const Rdna2Inst& load = ins[*source_index];

    const ShaderResource* source = unique_resource_at(resources, load.pc);
    const uint32_t pointer_offset =
        (load.literal & 0xfffu) +
        (consumers->address_vgpr - static_cast<uint32_t>(load.dst.value)) * sizeof(uint32_t);
    if (!source || source->cls != ResourceClass::ConstantBuffer || !source->gpu_addr ||
        source->table_index_count || !source->table_entries.empty() || !source->stride ||
        source->stride % sizeof(uint32_t) || pointer_offset % sizeof(uint32_t) ||
        pointer_offset + sizeof(uint64_t) > source->stride || source->size % source->stride ||
        source->size / source->stride > kIndirectPointerStaticFootprintLayout.max_records)
        return false;
    const uint8_t* bytes = record_bytes(*source);
    if (!bytes) return false;

    IndirectPointerRelocationProof candidate;
    candidate.schema_version = kIndirectPointerProofSchema;
    candidate.bound_kind = IndirectPointerBoundKind::StaticFootprint;
    // No guard is needed: a null pointer has no interval, so a load through it reads 0.
    candidate.guard_kind = IndirectPointerGuardKind::None;
    candidate.source_fetch_pc = load.pc;
    candidate.source_words = {load.words[0], load.words[1]};
    candidate.source_result_vgpr = consumers->address_vgpr;
    candidate.source_stride = source->stride;
    candidate.pointer_byte_offset = pointer_offset;
    candidate.record_count = source->size / source->stride;
    candidate.max_footprint_bytes = consumers->footprint_bytes;
    candidate.accesses = consumers->accesses;
    candidate.records.reserve(candidate.record_count);
    uint32_t partly_mapped = 0;
    uint64_t first_partly_mapped = 0;
    for (uint32_t record = 0; record < candidate.record_count; ++record) {
        const uint32_t offset = record * source->stride + pointer_offset;
        uint64_t pointer = 0;
        std::memcpy(&pointer, bytes + offset, sizeof(pointer));
        // A record the program skips may hold anything. Memory that is not mapped has no bytes to
        // copy; a load that did ask for it reads 0, like any unmapped address.
        const bool in_range = pointer && pointer <= UINT64_MAX - candidate.max_footprint_bytes;
        const bool mapped = in_range && guest_readable(pointer, candidate.max_footprint_bytes);
        if (in_range && !mapped &&
            (guest_readable(pointer, 1) ||
             guest_readable(pointer + candidate.max_footprint_bytes - 1, 1)) &&
            !partly_mapped++)
            first_partly_mapped = pointer;
        candidate.records.push_back({offset, pointer, mapped ? candidate.max_footprint_bytes : 0u});
    }
    if (!writes_stay_clear(ins, resources, *source, candidate.records)) return false;
    if (partly_mapped)
        report_partly_mapped(load.pc, partly_mapped, first_partly_mapped,
                             candidate.max_footprint_bytes);
    seal_static_pointer_footprint(candidate);
    proof = std::move(candidate);
    return true;
}

}   // namespace prosper::gpu
