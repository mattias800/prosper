#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include <vector>
#include <cstdint>
#include <utility>
#include "gpu/recompiler/rdna2_placeholder_origin_trace.hpp"

#include "gpu/recompiler/rdna2_parked_mask_reloads.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"
#include "gpu/recompiler/rdna2_placeholder_trace_memo.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"
#include <memory>
#include <set>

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

bool PlaceholderTraceShape::stored_before(const PlaceholderOriginTrace& trace, PlaceholderWord slot,
                                          uint32_t index) const {
    std::vector<bool> stores(cfg.blocks.size());
    bool any = false;
    for (const uint32_t at : writers(trace, slot)) {
        const Rdna2Inst& in = instructions_[at];
        if (!writes_lane(in) || fixed_lane(in) != std::pair{slot.reg, slot.lane}) continue;
        if (block_of[at] == block_of[index] && at < index) return true;
        any = stores[block_of[at]] = true;
    }
    if (!any) return false;
    std::vector<bool> seen(cfg.blocks.size());
    std::vector<uint32_t> work = cfg.preds[block_of[index]];
    while (!work.empty()) {
        const uint32_t block = work.back();
        work.pop_back();
        if (stores[block]) return true;
        if (seen[block]) continue;
        seen[block] = true;
        work.insert(work.end(), cfg.preds[block].begin(), cfg.preds[block].end());
    }
    return false;
}

const ir::cfg::ExecValues& PlaceholderTraceShape::masks() const {
    if (!masks_)
        masks_ = ir::cfg::build_exec_values(cfg, {instructions_, count_},
                                            {.ancestor_relations = true,
                                             .mask_halves = wave_size_ == 64,
                                             .wave32_masks = wave_size_ == 32});
    return *masks_;
}

namespace {
std::shared_ptr<const PlaceholderTraceShape> shape_of(const PlaceholderOriginProgram& program) {
    if (!program.trace_shape || !program.trace_shape->describes(program))
        program.trace_shape = std::make_shared<const PlaceholderTraceShape>(program);
    return program.trace_shape;
}
}   // namespace

PlaceholderOriginTrace::PlaceholderOriginTrace(const PlaceholderOriginProgram& p)
    : program(p), shape(shape_of(p)) {}

PlaceholderRoots PlaceholderOriginTrace::before(uint32_t pc,
                                                const std::vector<PlaceholderWord>& words,
                                                uint32_t work_limit, Lanes lanes) const {
    const auto at = shape->at_pc.find(pc);
    PlaceholderRoots roots;
    if (at == shape->at_pc.end() || predecessors.empty()) {
        for (auto word : words) roots.insert({PlaceholderOrigin::Unreachable, word, pc});
        return roots;
    }
    auto& memo = program.trace_memo;
    if (!memo || !memo->belongs_to(program, shape.get()))
        memo = std::make_shared<PlaceholderTraceMemo>(&program, shape.get());
    memo->refresh(*this);
    for (auto word : words) {
        const auto found = memo->roots_before(*this, at->second, word, lanes, work_limit);
        if (found)
            roots.insert(found->begin(), found->end());
        else
            roots.insert({PlaceholderOrigin::TraceBudget, word, pc});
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
