// direct_loops.cpp -- see direct_loops.hpp.
#include "gpu/recompiler/direct_loops.hpp"

#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>

namespace prosper::gpu {
namespace {

using ir::cfg::kNone;
using ir::cfg::Terminator;

constexpr uint32_t kNop = 0xbf800000u, kBranchScc0 = 0xbf840000u, kBranchScc1 = 0xbf850000u;

bool plain_dwords(const Rdna2Inst& in) {
    const auto set = [](const auto& flags) {
        return std::ranges::any_of(flags, [](bool flag) { return flag; });
    };
    return !in.has_dpp && in.sdwa_dst_sel == 6 && in.sdwa_src0_sel == 6 && in.sdwa_src1_sel == 6 &&
           !in.sdwa_src0_sext && !in.sdwa_src1_sext && !set(in.src_neg) && !set(in.src_abs) &&
           !in.clamp && !in.omod;
}

std::optional<int> inline_constant(const Operand& operand) {
    if (operand.kind != OperandKind::InlineInt) return std::nullopt;
    return operand.value;
}

// The test of the head: the lanes in which `vgpr` is `value` go on.
struct Flag {
    int vgpr = -1;
    int value = 0;
};

// CONFIDENCE: HIGH -- ISA 70648 12.9: V_CMPX writes EXEC and nothing else.
std::optional<Flag> tested_flag(const Rdna2Inst& in) {
    const bool equal = in.fmt == Rdna2Format::VOPC && (in.opcode == 0xd2 || in.opcode == 0x92);
    if (!equal || !plain_dwords(in)) return std::nullopt;
    for (const uint32_t k : {0u, 1u})
        if (const auto value = inline_constant(in.src[k]);
            value && in.src[1 - k].kind == OperandKind::VGPR)
            return Flag{in.src[1 - k].value, *value};
    return std::nullopt;
}

class Loops {
public:
    Loops(std::span<const Rdna2Inst> ins, uint32_t wave_size)
        : ins_(ins), wave_size_(wave_size), cfg_(ir::cfg::build_guest_cfg(ins, {})),
          values_(ir::cfg::build_exec_values(cfg_, ins,
                                             {.ancestor_relations = true,
                                              .mask_halves = wave_size == 64,
                                              .wave32_masks = wave_size == 32})) {}

    void rewrite(std::vector<uint32_t>& code) const {
        for (uint32_t head = 1; head < cfg_.blocks.size(); ++head) {
            if (!cfg_.reachable[head]) continue;
            const ir::cfg::GuestBlock& test = cfg_.blocks[head];
            if (test.term != Terminator::CondExecz || test.last != test.first + 1 ||
                test.succ[0] == kNone || test.succ[1] == kNone || test.succ[0] == head)
                continue;
            const auto flag = tested_flag(ins_[test.first]);
            if (!flag) continue;
            const uint32_t body = ins_[cfg_.blocks[test.succ[0]].first].pc;
            uint32_t latches = 0;
            bool others_pass = true;
            for (const uint32_t way : cfg_.preds[head]) {
                if (!cfg_.reachable[way]) continue;
                if (const auto again = scc_goes_round(way, test.succ[1], *flag)) {
                    const uint32_t at = ins_[cfg_.blocks[way].last].pc;
                    code[at] = (*again ? kBranchScc1 : kBranchScc0) | ((body - at - 1) & 0xffffu);
                    ++latches;
                } else {
                    others_pass &= every_lane_passes(way, *flag);
                }
            }
            if (latches && others_pass)
                std::fill(code.begin() + ins_[test.first].pc, code.begin() + body, kNop);
        }
    }

private:
    bool same(uint32_t a, uint32_t b) const {
        return a != kNone && b != kNone && values_.representative(a) == values_.representative(b);
    }

    // The last write of the flag in `block`, if it reaches exactly the lanes of the EXEC that the
    // block ends with.
    uint32_t flag_write(uint32_t block, int vgpr) const {
        const ir::cfg::GuestBlock& in = cfg_.blocks[block];
        for (uint32_t i = in.last + 1; i-- > in.first;) {
            bool writes = false;
            for_each_possible_vector_write(ins_[i], 255, [&](int reg) { writes |= reg == vgpr; });
            if (writes)
                return same(values_.exec_before[i], values_.exec_after[in.last]) ? i : kNone;
        }
        return kNone;
    }

    // The EXEC that `block` ends with has a lane: it is the launch's, whole quads of it, or it went
    // through a branch that leaves when it is empty.
    // CONFIDENCE: HIGH -- a wave starts with a lane, and s_wqm takes none away (ISA 70648 12.3).
    bool has_lane(uint32_t block) const {
        const uint32_t exec = values_.exec_after[cfg_.blocks[block].last];
        if (exec == kNone) return false;
        // A jump back to the start brings another EXEC than the launch's.
        const uint32_t launch =
            cfg_.preds[0].empty() ? values_.exec_before[cfg_.blocks[0].first] : kNone;
        if (launch != kNone && same(exec, launch)) return true;
        if (launch != kNone)
            for (const uint32_t quads : values_.whole_quads_of[values_.representative(launch)])
                if (same(exec, quads)) return true;
        for (uint32_t at = block; at != 0 && cfg_.idom[at] != kNone; at = cfg_.idom[at]) {
            if (cfg_.preds[at].size() != 1) continue;
            const ir::cfg::GuestBlock& from = cfg_.blocks[cfg_.preds[at].front()];
            const bool taken = from.succ[1] == at;
            if (from.succ[0] != from.succ[1] &&
                from.term == (taken ? Terminator::CondExecnz : Terminator::CondExecz) &&
                same(values_.exec_after[from.last], exec))
                return true;
        }
        return false;
    }

    // `way` enters the loop with the flag set in every lane, of which there is one.
    bool every_lane_passes(uint32_t way, const Flag& flag) const {
        const uint32_t write = flag_write(way, flag.vgpr);
        if (write == kNone) return false;
        const Rdna2Inst& in = ins_[write];
        return in.fmt == Rdna2Format::VOP1 && in.opcode == 0x01 && plain_dwords(in) &&
               inline_constant(in.src[0]) == flag.value && has_lane(way);
    }

    // `exit` starts with a new EXEC, so what the old one was does not matter there.
    bool replaces_exec(uint32_t exit) const {
        const Rdna2Inst& in = ins_[cfg_.blocks[exit].first];
        const uint32_t move = wave_size_ == 64 ? kSop1OpcodeMovB64 : 0x03u;
        return in.fmt == Rdna2Format::SOP1 && in.opcode == move && in.dst.value == 126 &&
               in.src[0].kind == OperandKind::SGPR;
    }

    // `way` goes back to the head with the flag set in all its lanes or in none, by SCC: the SCC with
    // which it goes round. Its branch can then be one on SCC, with `exit` right behind it.
    std::optional<bool> scc_goes_round(uint32_t way, uint32_t exit, const Flag& flag) const {
        const ir::cfg::GuestBlock& block = cfg_.blocks[way];
        const uint32_t write = flag_write(way, flag.vgpr);
        if (block.term != Terminator::Branch || cfg_.blocks[exit].first != block.last + 1 ||
            write == kNone || !replaces_exec(exit) || !has_lane(way))
            return std::nullopt;
        const Rdna2Inst& in = ins_[write];
        const bool select = (in.fmt == Rdna2Format::VOP2 && in.opcode == 0x01) ||
                            (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x101);
        if (!select || !plain_dwords(in)) return std::nullopt;
        const auto off = inline_constant(in.src[0]), on = inline_constant(in.src[1]);
        if (!off || !on || (*off == flag.value) == (*on == flag.value)) return std::nullopt;
        const auto scc = scc_of(write, block);
        if (!scc) return std::nullopt;
        return (*on == flag.value) == *scc;
    }

    // The condition of the v_cndmask at `write` is all of EXEC with this SCC and empty with the other,
    // and SCC is still the same at the end of `block`.
    std::optional<bool> scc_of(uint32_t write, const ir::cfg::GuestBlock& block) const {
        const uint32_t mask = values_.operands[write].left;
        for (uint32_t i = write; i-- > block.first;) {
            if (std::ranges::none_of(values_.defined[i],
                                     [&](const auto& made) { return same(made.second, mask); }))
                continue;
            const Rdna2Inst& in = ins_[i];
            const uint32_t select =
                wave_size_ == 64 ? kSop2OpcodeCselectB64 : kSop2OpcodeCselectB32;
            if (in.fmt != Rdna2Format::SOP2 || in.opcode != select ||
                !same(values_.exec_before[i], values_.exec_before[write]))
                return std::nullopt;
            for (uint32_t at = i + 1; at <= block.last; ++at) {
                const auto& row = rdna2_instruction_effects(ins_[at]);
                if (!row.describes_sources() || (row.implicit_writes & kRdna2ImplicitScc))
                    return std::nullopt;
            }
            const auto exec = [](const Operand& operand) {
                return operand.kind == OperandKind::Special && operand.value == 126;
            };
            if (exec(in.src[0]) && inline_constant(in.src[1]) == 0) return true;
            if (exec(in.src[1]) && inline_constant(in.src[0]) == 0) return false;
            return std::nullopt;
        }
        return std::nullopt;
    }

    std::span<const Rdna2Inst> ins_;
    uint32_t wave_size_;
    ir::cfg::GuestCfg cfg_;
    ir::cfg::ExecValues values_;
};

}   // namespace

std::vector<uint32_t> with_direct_loops(const uint32_t* code, size_t dwords, uint32_t wave_size) {
    std::vector<Rdna2Inst> ins;
    if (code) rdna2_walk(code, dwords, ins);
    if (ins.empty() || !ins.back().is_end ||
        std::ranges::any_of(ins, rdna2_escapes_decoded_effects))
        return {};
    std::vector<uint32_t> out(code, code + dwords);
    Loops(ins, wave_size).rewrite(out);
    return std::equal(out.begin(), out.end(), code) ? std::vector<uint32_t>{} : out;
}

}   // namespace prosper::gpu
