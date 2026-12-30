// scanned_masks.cpp -- see scanned_masks.hpp.
#include "gpu/recompiler/ir/analysis/scanned_masks.hpp"

#include "gpu/recompiler/ir/analysis/known_lanes.hpp"

#include <algorithm>
#include <ranges>

namespace prosper::gpu::ir::analysis {

using cfg::kNone;
using cfg::Terminator;

namespace {

// S_CMP_EQ/LG of a whole mask with zero (ISA 70648 12.4). `equal` tells the two apart.
bool compares_mask_with_zero(const Rdna2Inst& in, uint32_t wave_size, bool& equal) {
    if (in.fmt != Rdna2Format::SOPC || in.src[1].kind != OperandKind::InlineInt ||
        in.src[1].value != 0)
        return false;
    const bool eq = wave_size == 64 ? in.opcode == 0x12 : in.opcode == 0x00 || in.opcode == 0x06;
    const bool lg = wave_size == 64 ? in.opcode == 0x13 : in.opcode == 0x01 || in.opcode == 0x07;
    equal = eq;
    return eq || lg;
}

// A logical operation on whole masks that sets SCC when its result is not zero (ISA 70648 12.1), or
// a S_*_SAVEEXEC, which does when the new EXEC is not (12.3).
bool tests_mask_result(const Rdna2Inst& in, uint32_t wave_size) {
    if (in.fmt == Rdna2Format::SOP2)
        return in.opcode >= 0x0e && in.opcode <= 0x1d && (in.opcode & 1u) == (wave_size == 64);
    return in.fmt == Rdna2Format::SOP1 &&
           (wave_size == 64 ? sop1_opcode_is_saveexec_b64(in.opcode)
                            : sop1_opcode_is_saveexec_b32(in.opcode));
}

class NonEmpty {
public:
    NonEmpty(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
             const cfg::ExecValues& values, uint32_t wave_size)
        : cfg_(cfg), ins_(ins), values_(values), wave_size_(wave_size) {}

    bool at(uint32_t value, uint32_t block, uint32_t assumed = kNone) const {
        if (value == kNone) return false;
        const uint32_t mask = values_.representative(value);
        if (mask == assumed || launched(mask)) return true;
        // CONFIDENCE: HIGH -- a branch on every way to `block` that has tested this value. The value
        // cannot be made anew after the last test: a way from there to `block` past the test would
        // be a way from the entry past it too.
        for (uint32_t at = block; at != 0; at = cfg_.idom[at]) {
            if (at >= cfg_.idom.size() || cfg_.idom[at] == kNone) return false;
            const auto& preds = cfg_.preds[at];
            if (preds.size() == 1 && cfg_.reachable[preds.front()] &&
                edge_tests(preds.front(), at, mask))
                return true;
        }
        if (assumed != kNone) return false;   // one loop, not those around it
        // CONFIDENCE: HIGH -- by induction over the passes: the first has the entering value, and
        // each further one what the previous one handed on.
        const auto phi = std::ranges::find_if(values_.mask_phis, [&](const auto& candidate) {
            return values_.representative(candidate.value) == mask;
        });
        return phi != values_.mask_phis.end() && !phi->incoming.empty() &&
               std::ranges::all_of(phi->incoming, [&](const auto& way) {
                   return way.second != kNone &&
                          (edge_tests(way.first, phi->block, values_.representative(way.second)) ||
                           this->at(way.second, way.first, mask));
               });
    }

private:
    bool is(uint32_t value, uint32_t mask) const {
        return value != kNone && values_.representative(value) == mask;
    }

    // CONFIDENCE: HIGH -- a wave starts with a lane, and s_wqm takes none away (ISA 70648 12.3).
    // Code that does not start the program may be entered with EXEC empty, as may its start by a jump.
    bool launched(uint32_t mask) const {
        if (ins_.empty() || ins_.front().pc != 0 || cfg_.blocks.empty() || !cfg_.preds[0].empty())
            return false;
        const uint32_t launch = values_.exec_before[cfg_.blocks.front().first];
        return is(launch, mask) ||
               (launch != kNone &&
                std::ranges::any_of(values_.whole_quads_of[values_.representative(launch)],
                                    [&](uint32_t quads) { return is(quads, mask); }));
    }

    // The branch from `from` to `to` is taken only with a lane in `mask`.
    bool edge_tests(uint32_t from, uint32_t to, uint32_t mask) const {
        const cfg::GuestBlock& block = cfg_.blocks[from];
        if (block.succ[0] == block.succ[1]) return false;
        const bool taken = block.succ[1] == to;
        switch (block.term) {
            case Terminator::CondExecz: return !taken && is(values_.exec_after[block.last], mask);
            case Terminator::CondExecnz: return taken && is(values_.exec_after[block.last], mask);
            case Terminator::CondScc0: return scc_means_lane(from, !taken, mask);
            case Terminator::CondScc1: return scc_means_lane(from, taken, mask);
            default: return false;
        }
    }

    // SCC at the end of `block` was made from `mask`, and this value of it means that it has a lane.
    bool scc_means_lane(uint32_t block, bool scc, uint32_t mask) const {
        const uint32_t made = last_scc_writer(cfg_, ins_, block, cfg_.blocks[block].last + 1);
        return made != kNone && made_from(made, scc, mask);
    }

    bool made_from(uint32_t inst, bool scc, uint32_t mask) const {
        const Rdna2Inst& in = ins_[inst];
        bool equal = false;
        if (compares_mask_with_zero(in, wave_size_, equal))
            return scc != equal && is(values_.operands[inst].left, mask);
        if (scc && tests_mask_result(in, wave_size_))
            return std::ranges::any_of(values_.defined[inst], [&](const auto& made) {
                // A saveexec also writes the EXEC it found, which SCC says nothing of.
                return is(made.second, mask) &&
                       (in.fmt == Rdna2Format::SOP2 || made.first == cfg::kExecLocation);
            });
        // CONFIDENCE: HIGH -- ISA 70648 12.3: S_BCNT1 sets SCC if the count is not zero.
        const bool counts = in.fmt == Rdna2Format::SOP1 &&
                            in.opcode == (wave_size_ == 64 ? kSop1OpcodeBcnt1I32B64 : 0x0fu);
        return counts && scc && is(values_.operands[inst].left, mask);
    }

    const cfg::GuestCfg& cfg_;
    std::span<const Rdna2Inst> ins_;
    const cfg::ExecValues& values_;
    uint32_t wave_size_;
};

}   // namespace

bool mask_has_lane(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                   const cfg::ExecValues& values, uint32_t value, uint32_t block,
                   uint32_t wave_size) {
    return NonEmpty(cfg, ins, values, wave_size).at(value, block);
}

uint32_t scanned_mask_operand(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                              const cfg::ExecValues& values, uint32_t inst, uint32_t wave_size) {
    const uint32_t scan = first_lane_scan(cfg, ins, inst, wave_size);
    if (scan == kNone) return kNone;
    const uint32_t mask = values.operands[scan].left;
    const auto holds = [&](const cfg::GuestBlock& block) {
        return block.first <= scan && scan <= block.last;
    };
    const auto block = std::ranges::find_if(cfg.blocks, holds);
    if (mask == kNone || block == cfg.blocks.end()) return kNone;
    const auto at = static_cast<uint32_t>(block - cfg.blocks.begin());
    return mask_has_lane(cfg, ins, values, mask, at, wave_size) ? mask : kNone;
}

}   // namespace prosper::gpu::ir::analysis
