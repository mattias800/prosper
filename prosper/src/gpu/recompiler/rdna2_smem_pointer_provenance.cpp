// The SMEM pointer/raw-data provenance seed every compute and fragment shell runs once before
// emission. Moved out of the capped CFG translation unit (rdna2_emit_cfg.cpp) unchanged.
#include "gpu/recompiler/rdna2_cfg_branch_helpers.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <bitset>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace prosper::gpu {

namespace {
using ScalarSet = std::bitset<128>;

void add_scalar_writes(const Rdna2Inst& in, ScalarSet& written) {
    for_each_scalar_write(in, [&](int first, uint32_t width) {
        for (uint32_t k = 0; k < width; ++k)
            if (first >= 0 && first + k < written.size()) written.set(first + k);
    });
}

// The registers each loop writes. A load inside one runs again after all of them.
struct LoopWrites {
    uint32_t first_pc, last_pc;
    ScalarSet written;
};
std::vector<LoopWrites> loop_writes(const std::vector<Rdna2Inst>& ins) {
    std::vector<LoopWrites> loops;
    for (const Rdna2Inst& branch : ins) {
        if (branch.fmt != Rdna2Format::SOPP || branch.simm16 >= 0 || sopp_is_noop(branch) ||
            (branch.opcode != 0x02 && (branch.opcode < 0x04 || branch.opcode > 0x09)))
            continue;
        loops.push_back({.first_pc = branch_target(branch), .last_pc = branch.pc, .written = {}});
    }
    // Overlapping ranges are one loop: a block behind the last branch back may still belong to it.
    std::ranges::sort(loops, {}, &LoopWrites::first_pc);
    size_t merged = 0;
    for (const LoopWrites& loop : loops) {
        if (merged && loop.first_pc <= loops[merged - 1].last_pc)
            loops[merged - 1].last_pc = std::max(loops[merged - 1].last_pc, loop.last_pc);
        else
            loops[merged++] = loop;
    }
    loops.resize(merged);
    for (LoopWrites& loop : loops)
        for (const Rdna2Inst& in : ins)
            if (in.pc >= loop.first_pc && in.pc <= loop.last_pc)
                add_scalar_writes(in, loop.written);
    return loops;
}

// The base register of every scalar load no instruction could have changed the base of before.
// Buffer loads take four words there and get their own values: a pointer is not a descriptor.
std::unordered_map<uint32_t, int> rdna2_launch_base_loads(const std::vector<Rdna2Inst>& ins) {
    constexpr int kBufferBase = 0x100;
    std::unordered_map<uint32_t, int> bases;
    const std::vector<LoopWrites> loops = loop_writes(ins);
    ScalarSet written;
    for (const Rdna2Inst& in : ins) {
        if (in.is_end) break;
        const bool buffer = in.opcode >= 0x8u;
        if (in.fmt == Rdna2Format::SMEM && in.opcode <= 0xCu &&
            in.src[0].kind == OperandKind::SGPR) {
            const int base = in.src[0].value, words = buffer ? 4 : 2;
            bool untouched = base >= 0 && base + words <= 106;
            ScalarSet before = written;
            for (const LoopWrites& loop : loops)
                if (in.pc >= loop.first_pc && in.pc <= loop.last_pc) before |= loop.written;
            for (int k = 0; untouched && k < words; ++k) untouched = !before.test(base + k);
            if (untouched) bases.emplace(in.pc, base | (buffer ? kBufferBase : 0));
        }
        add_scalar_writes(in, written);
    }
    return bases;
}
}   // namespace

std::vector<uint32_t> rdna2_raw_data_loads(const std::vector<Rdna2Inst>& ins) {
    std::vector<uint32_t> loads = rdna2_raw_wide_data_loads(ins);
    const auto pointers = rdna2_proven_smem_pointer_loads(ins);
    for (size_t i = 0; i < ins.size(); ++i) {
        const Rdna2Inst& in = ins[i];
        if (in.is_end || in.fmt != Rdna2Format::SMEM) continue;
        // Sixteen words are often two descriptors, but one register among them may be data.
        if (in.opcode == kSmemOpcodeLoadDwordX16 ||
            (in.opcode == kSmemOpcodeLoadDwordX2 && !pointers.contains(in.pc) &&
             !rdna2_x2_load_is_half_a_descriptor(ins, i)))
            loads.push_back(in.pc);
    }
    const auto chains = {rdna2_owned_raw_x2_chains(ins), rdna2_owned_nested_wide_chains(ins)};
    std::erase_if(loads, [&](uint32_t pc) {
        for (const auto& list : chains)
            for (const auto& chain : list)
                if (chain.parent_pc == pc || chain.child_pc == pc) return true;
        return false;
    });
    std::sort(loads.begin(), loads.end());
    return loads;
}

void seed_smem_pointer_provenance(RegState& rs, const std::vector<Rdna2Inst>& ins,
                                  uint32_t wave_size) {
    if (rs.smem_pointer_analysis_done) return;
    rs.smem_pointer_loads = rdna2_proven_smem_pointer_loads(ins);
    rs.smem_launch_bases = rdna2_launch_base_loads(ins);
    rs.smem_owned_raw_x2_chains = rdna2_owned_raw_x2_chains(ins);
    for (const auto& chain : rs.smem_owned_raw_x2_chains) {
        rs.smem_raw_x2_data_loads.insert(chain.parent_pc);
        rs.smem_raw_x2_data_loads.insert(chain.child_pc);
    }
    const auto raw_x2_data = rdna2_proven_raw_x2_data_loads(ins);
    rs.smem_raw_x2_data_loads.insert(raw_x2_data.begin(), raw_x2_data.end());
    const auto raw_immediate_wide_data = rdna2_proven_raw_immediate_wide_data_loads(ins);
    rs.smem_raw_immediate_wide_data_loads.insert(raw_immediate_wide_data.begin(),
                                                 raw_immediate_wide_data.end());
    const auto owned_wide_data = rdna2_owned_raw_wide_data_loads(ins);
    rs.smem_raw_owned_wide_data_loads.insert(owned_wide_data.begin(), owned_wide_data.end());
    std::vector<uint32_t> raw_offset_scalar_sources;
    const auto raw_register_wide_data = rdna2_proven_raw_register_wide_data_loads(
        ins, &raw_offset_scalar_sources, wave_width(wave_size));
    rs.smem_raw_offset_scalar_source_pcs.insert(raw_offset_scalar_sources.begin(),
                                                raw_offset_scalar_sources.end());
    rs.smem_raw_register_wide_data_loads.insert(raw_register_wide_data.begin(),
                                                raw_register_wide_data.end());
    const auto raw_nested_wide_data = rdna2_proven_raw_nested_wide_data_loads(ins);
    rs.smem_owned_nested_wide_chains = rdna2_owned_nested_wide_chains(ins);
    rs.smem_raw_nested_wide_data_loads.insert(raw_nested_wide_data.begin(),
                                              raw_nested_wide_data.end());
    const auto raw_wide_data = rdna2_raw_wide_data_loads(ins, wave_width(wave_size));
    rs.smem_raw_wide_data_loads.insert(raw_wide_data.begin(), raw_wide_data.end());
    rs.smem_pointer_analysis_done = true;
}

}  // namespace prosper::gpu
