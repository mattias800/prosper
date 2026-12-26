#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include <vector>
#include <cstdint>
#include <utility>
#include "gpu/recompiler/rdna2_placeholder_origin_trace.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"
#include <algorithm>
#include <memory>
#include <set>
#include <unordered_set>

namespace prosper::gpu::detail {
PlaceholderTraceShape::PlaceholderTraceShape(const PlaceholderOriginProgram& p)
    : cfg(ir::cfg::build_guest_cfg(p.instructions, {})), predecessors(p.instructions.size()),
      full_exec(p.instructions.size(), true), block_of(p.instructions.size()),
      addtid_spills_only(separate_addtid_spills(p.instructions, p.wave_size)),
      instructions_(p.instructions.data()), count_(p.instructions.size()), wave_size_(p.wave_size),
      native_interpolation_(p.native_interpolation), entry_full_exec_(p.entry_full_exec) {
    for (uint32_t i = 0; i < p.instructions.size(); ++i) at_pc.emplace(p.instructions[i].pc, i);
    for (const auto& in : p.instructions)
        if (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x361u)
            writelane_destinations.insert(in.dst.value);
    std::vector<bool> exits(cfg.blocks.size(), true);
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto block : cfg.rpo) {
            bool full = block == 0 ? p.entry_full_exec : true;
            for (auto pred : cfg.preds[block])
                if (cfg.reachable[pred]) full = full && exits[pred];
            const auto& b = cfg.blocks[block];
            for (uint32_t i = b.first; i <= b.last; ++i) {
                full_exec[i] = full;
                const auto& in = p.instructions[i];
                if (rdna2_instruction_may_change_exec(in))
                    full = vector_exec_is_full_after_write(in, full, p.wave_size);
            }
            if (exits[block] != full) {
                exits[block] = full;
                changed = true;
            }
        }
    }
    for (uint32_t block = 0; block < cfg.blocks.size(); ++block) {
        const auto& b = cfg.blocks[block];
        for (uint32_t i = b.first; i <= b.last; ++i) block_of[i] = block;
        for (uint32_t i = b.first + 1; i <= b.last; ++i) predecessors[i].push_back(i - 1);
        for (auto pred : cfg.preds[block])
            if (cfg.reachable[pred]) predecessors[b.first].push_back(cfg.blocks[pred].last);
    }
}

bool PlaceholderTraceShape::describes(const PlaceholderOriginProgram& p) const {
    return instructions_ == p.instructions.data() && count_ == p.instructions.size() &&
           wave_size_ == p.wave_size && native_interpolation_ == p.native_interpolation &&
           entry_full_exec_ == p.entry_full_exec;
}

const std::vector<uint32_t>& PlaceholderTraceShape::writers(const PlaceholderOriginTrace& trace,
                                                            PlaceholderWord word) const {
    const auto [found, fresh] = writers_.try_emplace(word);
    if (fresh)
        for (uint32_t i = 0; i < count_; ++i)
            if (trace.writes(instructions_[i], word)) found->second.push_back(i);
    return found->second;
}

namespace {
std::shared_ptr<const PlaceholderTraceShape> shape_of(const PlaceholderOriginProgram& program) {
    if (!program.trace_shape || !program.trace_shape->describes(program))
        program.trace_shape = std::make_shared<const PlaceholderTraceShape>(program);
    return program.trace_shape;
}
// An instruction or block with a word, in 64 bits: no register or ADDTID offset needs 24.
uint64_t visit(uint32_t at, bool block, PlaceholderWord word) {
    return uint64_t{at} << 36u | uint64_t{block} << 35u | uint64_t(word.file) << 32u |
           uint64_t(static_cast<uint32_t>(word.reg) & 0xffffffu) << 8u |
           (static_cast<uint32_t>(word.lane + 1) & 0xffu);
}
}   // namespace

PlaceholderOriginTrace::PlaceholderOriginTrace(const PlaceholderOriginProgram& p)
    : program(p), shape(shape_of(p)) {}

PlaceholderRoots PlaceholderOriginTrace::before(uint32_t pc,
                                                const std::vector<PlaceholderWord>& words,
                                                uint32_t work_limit, Lanes lanes) const {
    const auto& ins = program.instructions;
    const auto at = shape->at_pc.find(pc);
    PlaceholderRoots roots;
    if (at == shape->at_pc.end() || predecessors.empty()) {
        for (auto word : words) roots.insert({PlaceholderOrigin::Unreachable, word, pc});
        return roots;
    }
    struct Work {
        uint32_t index;
        bool block;   // everything up to the end of block `index`, else the writer at `index`
        PlaceholderWord word;
    };
    std::vector<Work> work;
    std::unordered_set<uint64_t> seen;
    const auto add = [&](uint32_t index, bool block, PlaceholderWord word) {
        if (seen.insert(visit(index, block, word)).second) work.push_back({index, block, word});
    };
    // The definitions of `word` that reach the point before `index` of `block`.
    const auto search = [&](uint32_t block, uint32_t index, PlaceholderWord word) {
        const auto& writers = shape->writers(*this, word);
        const uint32_t first = shape->cfg.blocks[block].first;
        const auto next = std::lower_bound(writers.begin(), writers.end(), index);
        if (next != writers.begin() && *std::prev(next) >= first)
            return add(*std::prev(next), false, word);
        if (first == 0) {
            const auto entry_roots = entry(word);
            roots.insert(entry_roots.begin(), entry_roots.end());
        }
        for (const uint32_t last : predecessors[first]) add(shape->block_of[last], true, word);
    };
    const auto enqueue_before = [&](uint32_t index, PlaceholderWord word) {
        search(shape->block_of[index], index, word);
    };
    for (auto word : words) enqueue_before(at->second, word);
    while (!work.empty()) {
        const auto [index, block, word] = work.back();
        work.pop_back();
        if (seen.size() > work_limit) {
            const uint32_t reached = block ? shape->cfg.blocks[index].last : index;
            roots.insert({PlaceholderOrigin::TraceBudget, word, ins[reached].pc});
            break;
        }
        if (block) {
            search(index, shape->cfg.blocks[index].last + 1, word);
            continue;
        }
        const auto& in = ins[index];
        if (word.file == PlaceholderFile::Spill &&
            !(in.fmt == Rdna2Format::VOP3 && in.opcode == 0x361u)) {
            roots.insert({PlaceholderOrigin::Spill, word, in.pc});
            continue;
        }
        if (word.file == PlaceholderFile::AddtidSlot) {
            enqueue_before(index, {PlaceholderFile::Vector, in.src[1].value});
            if (!full_exec[index]) enqueue_before(index, word);   // the other lanes keep theirs
            continue;
        }
        if (addtid_spills_only && word.file == PlaceholderFile::Vector &&
            in.fmt == Rdna2Format::DS && in.opcode == kDsOpcodeReadAddtidB32) {
            enqueue_before(index, {PlaceholderFile::AddtidSlot, static_cast<int>(in.literal)});
            if (lanes != Lanes::Active && !full_exec[index]) enqueue_before(index, word);
            continue;
        }
        const auto inputs = sources(in, word);
        const bool memory = in.fmt == Rdna2Format::DS || in.fmt == Rdna2Format::FLAT ||
                            in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF ||
                            in.fmt == Rdna2Format::MIMG || in.fmt == Rdna2Format::SMEM;
        const bool supplied_scalar_load = in.fmt == Rdna2Format::SMEM && program.observations &&
                                          program.observations->native_inputs.contains(in.pc);
        const auto proved = [&] {
            if (!program.observations) return false;
            const auto& results = program.observations->arbitrary_memory_results;
            if (const auto known = results.find(in.pc); known != results.end())
                return known->second;
            return assume_memory_contract(in.pc);
        };
        if (memory && !supplied_scalar_load && !proved())
            roots.insert({PlaceholderOrigin::UnprovedMemoryResult, word, in.pc});
        // The legacy read inventory intentionally declines uninventoried image forms and
        // implicit LDS/GDS sources. Name that gap instead of inventing an unloaded root.
        if ((in.fmt == Rdna2Format::MIMG && image_addresses(in).empty()) ||
            (in.fmt == Rdna2Format::DS && (in.ds_gds || inputs.empty())))
            roots.insert({PlaceholderOrigin::UnmodelledTransfer, word, in.pc});
        for (auto input : inputs) enqueue_before(index, input);
        // Which lane V_READFIRSTLANE reads is EXEC's choice: an EXEC that nothing fixed gives a value
        // that nothing fixed, even when every lane's own value is known. The analysis has judged the
        // EXEC; without its word a value that prosper lost would look the same.
        if (word.file == PlaceholderFile::Scalar && in.fmt == Rdna2Format::VOP1 &&
            in.opcode == 0x02u && !full_exec[index] && program.observations &&
            program.observations->arbitrary_first_lanes.contains(in.pc))
            roots.insert({PlaceholderOrigin::Unloaded, word, in.pc});
        if (word.file == PlaceholderFile::Vector &&
            vector_write_depends_on_old_word(in, lanes == Lanes::Active || full_exec[index]))
            enqueue_before(index, word);
        if (word.file == PlaceholderFile::Spill &&
            (word.lane < 0 || in.src[1].kind != OperandKind::InlineInt))
            enqueue_before(index, word);
    }
    if (roots.empty())
        for (auto word : words) roots.insert({PlaceholderOrigin::LostDefinition, word, pc});
    return roots;
}
} // namespace prosper::gpu::detail

namespace prosper::gpu {
PlaceholderRoots placeholder_roots_before(const PlaceholderOriginProgram& program, uint32_t pc,
                                          const std::vector<PlaceholderWord>& words) {
    return detail::PlaceholderOriginTrace(program).before(pc, words);
}
} // namespace prosper::gpu
