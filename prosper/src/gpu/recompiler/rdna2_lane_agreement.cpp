// rdna2_lane_agreement.cpp -- see rdna2_lane_agreement.hpp.
#include "gpu/recompiler/rdna2_lane_agreement.hpp"

#include "gpu/recompiler/ir/analysis/value_uses.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_loaded_arbitrary.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace prosper::gpu {

using ir::analysis::kAllLanes;
using ir::analysis::kNoLanes;
using ir::analysis::kNoWord;
using ir::analysis::kUnknownWord;
using ir::analysis::kVgprWords;
using ir::analysis::LaneSet;
using ir::analysis::WordRead;
using ir::analysis::WriteRule;

LaneAgreement::LaneAgreement(std::span<const Rdna2Inst> ins, uint32_t wave_size, bool entry_full)
    : ins_(ins), cfg_(ir::cfg::build_guest_cfg(ins, {})),
      values_(ir::cfg::build_exec_values(cfg_, ins, {.ancestor_relations = true})),
      lanes_(cfg_, ins, values_, {.wave_size = wave_size, .entry_full = entry_full}),
      entered_(cfg_, ins, values_, {.wave_size = wave_size, .entry_full = true}),
      // A half written by itself is a partial write here: agreement is a fact of the whole word.
      program_(ir::analysis::build_steps(ins, {.wave_size = wave_size, .whole_vgprs = true})) {
    solve();
}

// As ir::analysis::WordFacts::solve: facts only descend, unreached predecessors are left out.
void LaneAgreement::solve() {
    const size_t blocks = cfg_.blocks.size();
    entry_.resize(blocks);
    exit_.resize(blocks);
    if (!program_.words.size()) return;
    std::vector<bool> pending(blocks, true);
    for (bool again = true; again;) {
        again = false;
        for (const uint32_t block : cfg_.rpo) {
            if (!pending[block]) continue;
            pending[block] = false;
            State state = join(block);
            if (!entry_[block].empty()) {
                for (size_t i = 0; i < state.size(); ++i)
                    state[i] = lanes_.meet(state[i], entry_[block][i]);
                if (state == entry_[block]) continue;
            }
            entry_[block] = state;
            for (uint32_t inst = cfg_.blocks[block].first; inst <= cfg_.blocks[block].last; ++inst)
                step(inst, state);
            if (state == exit_[block]) continue;
            exit_[block] = std::move(state);
            for (const uint32_t next : cfg_.blocks[block].succ)
                if (next != ir::cfg::kNone) pending[next] = again = true;
        }
    }
}

// A wave takes one edge, so what holds on every edge holds after them. A set defined inside a loop
// names the previous iteration's lanes at its header (LaneSets::valid_at_entry). Where the edges bring
// different EXEC values and each brings a word that agrees in its own, the word agrees in the EXEC
// value they join to, whichever edge that was.
LaneAgreement::State LaneAgreement::join(uint32_t block) const {
    State state(program_.words.size(), kNoLanes);
    if (block == 0) return state;   // the launch values of two lanes may differ
    bool first = true;
    for (const uint32_t pred : cfg_.preds[block]) {
        if (!cfg_.reachable[pred] || exit_[pred].empty()) continue;
        for (size_t i = 0; i < state.size(); ++i)
            state[i] = first ? exit_[pred][i] : lanes_.meet(state[i], exit_[pred][i]);
        first = false;
    }
    for (LaneSet& set : state)
        if (set != kNoLanes && set != kAllLanes && !lanes_.valid_at_entry(set, block))
            set = kNoLanes;
    const uint32_t exec = values_.exec_before[cfg_.blocks[block].first];
    if (exec == ir::cfg::kNone || values_.values[exec].kind != ir::cfg::ExecValue::Kind::Phi ||
        values_.values[exec].block != block)
        return state;
    const LaneSet joined = lanes_.of(exec);
    if (joined == kNoLanes) return state;
    for (size_t i = 0; i < state.size(); ++i) {
        const auto agrees = [&](uint32_t pred) {
            return !cfg_.reachable[pred] || exit_[pred].empty() ||
                   lanes_.within(lanes_.of(values_.exec_after[cfg_.blocks[pred].last]),
                                 exit_[pred][i]);
        };
        if (!lanes_.within(joined, state[i]) && std::ranges::all_of(cfg_.preds[block], agrees))
            state[i] = joined;
    }
    return state;
}

LaneSet LaneAgreement::exec_before(uint32_t inst) const {
    return inst < values_.exec_before.size() ? lanes_.of(values_.exec_before[inst]) : kNoLanes;
}

namespace {

// The result is a function of the operands alone. Not so for a lane mask operand (one bit per
// lane) or V_MBCNT (it counts the lanes before this one).
bool lane_blind(const Rdna2Inst& in) {
    if (in.has_dpp || in.has_modifier) return false;
    if (in.fmt == Rdna2Format::DS) return arbitrary_read_form(in);   // the plain LDS reads
    if (in.fmt == Rdna2Format::MIMG) {
        // CONFIDENCE: HIGH -- a load, or a sample or gather with its level given (_L, _LZ; ISA
        // 70648, MIMG opcode table): the others derive a level from the quad's coordinates.
        const uint32_t level = in.opcode & 7u;
        const bool given = in.opcode < 0x20u || (in.opcode < 0x60u && (level == 4u || level == 7u));
        return given && arbitrary_read_form(in);
    }
    // A buffer access can add the lane number (V# ADD_TID_ENABLE), scratch is private per lane.
    const Rdna2InstructionEffects& row = rdna2_instruction_effects(in);
    return row.describes_vector_result() && row.lane_flow == Rdna2LaneFlow::LaneWise &&
           !row.implicit_reads && !row.lane_mask_src2;
}

}   // namespace

// Every lane of `exec` computes with the same operands.
bool LaneAgreement::sources_agree(uint32_t inst, LaneSet exec, const State& state) const {
    if (!lane_blind(ins_[inst])) return false;
    const auto reads = program_.reads_of(program_.steps[inst]);
    return std::all_of(reads.begin(), reads.end(), [&](const WordRead& read) {
        if (read.word == kUnknownWord) return false;
        if (read.word < kVgprWords) return true;   // one value for the wave, EXEC included
        if (read.every_lane) return false;
        const uint16_t index = program_.words.index(read.word);
        return index != kNoWord && lanes_.within(exec, state[index]);
    });
}

void LaneAgreement::step(uint32_t inst, State& state) const {
    const ir::analysis::Step& step = program_.steps[inst];
    if (step.unknown) {
        std::ranges::fill(state, kNoLanes);
        return;
    }
    const auto writes = program_.writes_of(step);
    if (std::ranges::none_of(writes, [](const auto& w) { return w.word >= kVgprWords; })) return;
    const LaneSet exec = exec_before(inst);
    const bool agree = exec != kNoLanes && sources_agree(inst, exec, state);
    for (const ir::analysis::WordWrite& write : writes) {
        if (write.word < kVgprWords) continue;
        const uint32_t last = write.last == kNoWord ? write.word : write.last;
        for (uint32_t word = write.word; word <= last; ++word) {
            const uint16_t index = program_.words.index(static_cast<ir::analysis::WordId>(word));
            if (index == kNoWord) continue;
            // A partial write keeps bits of the old word, which must agree too.
            const bool whole = write.rule == WriteRule::LaneComplete;
            const bool kept =
                write.rule == WriteRule::LanePartial && lanes_.within(exec, state[index]);
            state[index] = agree && (whole || kept) ? exec : kNoLanes;
        }
    }
}

bool LaneAgreement::active_lanes_agree(uint32_t pc, int vgpr) const {
    const auto at = std::ranges::find(ins_, pc, &Rdna2Inst::pc);
    if (at == ins_.end()) return false;
    const auto inst = static_cast<uint32_t>(at - ins_.begin());
    const uint16_t index = program_.words.index(ir::analysis::vgpr_word(vgpr));
    const LaneSet exec = exec_before(inst);
    if (index == kNoWord || exec == kNoLanes) return false;
    for (uint32_t block = 0; block < cfg_.blocks.size(); ++block) {
        if (inst < cfg_.blocks[block].first || inst > cfg_.blocks[block].last) continue;
        if (entry_[block].empty()) return false;
        State state = entry_[block];
        for (uint32_t before = cfg_.blocks[block].first; before < inst; ++before)
            step(before, state);
        return lanes_.within(exec, state[index]);
    }
    return false;
}

bool LaneAgreement::follow(uint32_t inst, LaneSet lanes, Traces& traces) const {
    const Rdna2Inst& in = ins_[inst];
    const ir::analysis::Step& step = program_.steps[inst];
    if (std::ranges::all_of(traces, [](Trace trace) { return trace == Trace::None; })) return true;
    if (step.unknown) return false;
    Trace taken = Trace::None;
    const ir::analysis::ScalarWords reads = ir::analysis::scalar_reads(in, program_, step);
    for (size_t word = 0; word < traces.size(); ++word)
        if (reads.test(word)) taken = std::max(taken, traces[word]);
    if (taken == Trace::Stale) return false;
    // The wave takes one way; a lane that is off would take the way of its own value.
    if (taken != Trace::None && in.fmt == Rdna2Format::SOPP) return false;
    const bool scalar = in.fmt == Rdna2Format::SOP1 || in.fmt == Rdna2Format::SOP2 ||
                        in.fmt == Rdna2Format::SOPK || in.fmt == Rdna2Format::SOPC ||
                        in.fmt == Rdna2Format::SMEM;
    // Of the vector instructions, V_READLANE and V_WRITELANE do not ask EXEC who takes part.
    const Rdna2LaneFlow flow = rdna2_instruction_effects(in).lane_flow;
    const bool in_exec = flow != Rdna2LaneFlow::ReadLane && flow != Rdna2LaneFlow::WriteLane;
    if (taken != Trace::None && !scalar &&
        (!in_exec || !entered_.within(entered_.of(values_.exec_before[inst]), lanes)))
        return false;
    for (const ir::analysis::WordWrite& write : program_.writes_of(step)) {
        const uint32_t last = write.last == kNoWord ? write.word : write.last;
        for (uint32_t word = write.word; word <= last && word < traces.size(); ++word) {
            const bool exec =
                word == ir::analysis::kExecWord || word == ir::analysis::kExecWord + 1;
            if (exec && scalar && taken != Trace::None) return false;
            const Trace result = scalar ? taken : Trace::None;
            traces[word] =
                write.rule == WriteRule::MayWrite ? std::max(traces[word], result) : result;
        }
    }
    return true;
}

bool LaneAgreement::read_by_other_lanes(uint32_t pc, int sgpr) const {
    const auto at = std::ranges::find(ins_, pc, &Rdna2Inst::pc);
    if (at == ins_.end() || sgpr < 0 || sgpr >= ir::analysis::kSccWord) return true;
    const auto write = static_cast<uint32_t>(at - ins_.begin());
    if (write >= values_.exec_before.size()) return true;
    const LaneSet lanes = entered_.of(values_.exec_before[write]);
    if (lanes == kAllLanes) return false;
    if (lanes == kNoLanes) return true;
    std::vector<Traces> entry(cfg_.blocks.size());
    std::vector<uint32_t> pending;
    const auto run = [&](uint32_t block, uint32_t first, Traces traces) {
        for (uint32_t inst = first; inst <= cfg_.blocks[block].last; ++inst) {
            if (!follow(inst, lanes, traces)) return false;
            if (inst == write) traces[sgpr] = Trace::Value;
        }
        for (const uint32_t next : cfg_.blocks[block].succ) {
            if (next == ir::cfg::kNone) continue;
            const bool named = entered_.valid_at_entry(lanes, next);
            bool more = false;
            for (size_t word = 0; word < traces.size(); ++word) {
                const Trace trace =
                    traces[word] == Trace::None || named ? traces[word] : Trace::Stale;
                if (trace <= entry[next][word]) continue;
                entry[next][word] = trace;
                more = true;
            }
            if (more) pending.push_back(next);
        }
        return true;
    };
    for (uint32_t block = 0; block < cfg_.blocks.size(); ++block) {
        if (write < cfg_.blocks[block].first || write > cfg_.blocks[block].last) continue;
        Traces traces{};
        traces[sgpr] = Trace::Value;
        if (!run(block, write + 1, traces)) return true;
    }
    while (!pending.empty()) {
        const uint32_t block = pending.back();
        pending.pop_back();
        if (!run(block, cfg_.blocks[block].first, entry[block])) return true;
    }
    return false;
}

}   // namespace prosper::gpu
