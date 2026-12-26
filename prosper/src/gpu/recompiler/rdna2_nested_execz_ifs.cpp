#include "gpu/recompiler/rdna2_nested_execz_ifs.hpp"

#include "gpu/recompiler/rdna2_cfg_scalar_merge.hpp"
#include "gpu/recompiler/rdna2_recompile_shared.hpp"
#include "gpu/recompiler/rdna2_scalar_condition_marks.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <set>

namespace prosper::gpu {
namespace {
constexpr int kExec = 126;

bool names(const Operand& operand, int reg) {
    return (operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special) &&
           operand.value == reg;
}

// The block (`first`, `end`) executed while EXEC is zero in every lane.
class EmptyBlock {
public:
    EmptyBlock(const std::vector<Rdna2Inst>& ins, uint32_t first, uint32_t end,
               const std::unordered_set<uint32_t>& dropped)
        : ins_(ins), first_(first), end_(end), dropped_(dropped) {}

    bool leaves_nothing() {
        return std::ranges::all_of(
            ins_, [&](const Rdna2Inst& in) { return in.pc < first_ || in.pc >= end_ || step(in); });
    }

private:
    bool holds_no_lane(const Operand& source) const {
        return names(source, kExec) ||
               (source.kind == OperandKind::InlineInt && source.value == 0) ||
               ((source.kind == OperandKind::SGPR || source.kind == OperandKind::Special) &&
                empty_.contains(source.value));
    }

    bool writes_only_dead_words(const Rdna2Inst& in) {
        if (scalar_instruction_writes_scc(in) && !scc_dead_at_exit(ins_, end_)) return false;
        bool dead = true;
        for_each_scalar_write(in, [&](int base, uint32_t width) {
            for (int word = base; word < base + static_cast<int>(width); ++word) {
                empty_.erase(word);
                empty_.erase(word - 1);
                dead = dead && word >= 0 && word <= 107 && sgpr_dead_at_merge(ins_, end_, word);
            }
        });
        return dead;
    }

    // An EXEC that stays zero. Any other value would run the lanes which left.
    bool keeps_exec_empty(const Rdna2Inst& in) {
        const bool empty = (in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB64 &&
                            holds_no_lane(in.src[0])) ||
                           (in.fmt == Rdna2Format::SOP2 && in.opcode == 0x0f &&   // s_and_b64
                            (holds_no_lane(in.src[0]) || holds_no_lane(in.src[1]))) ||
                           (in.fmt == Rdna2Format::SOP2 && in.opcode == 0x15 &&   // s_andn2_b64
                            holds_no_lane(in.src[0]));
        return empty && (!scalar_instruction_writes_scc(in) || scc_dead_at_exit(ins_, end_));
    }

    bool step(const Rdna2Inst& in) {
        if (in.is_end || in.has_dpp) return false;
        switch (in.fmt) {
            case Rdna2Format::SOPP:
                return sopp_is_noop(in) || (in.opcode == 0x08 && dropped_.contains(in.pc) &&
                                            in.pc + in.len_dwords + in.simm16 <= end_);
            case Rdna2Format::SOP1:
                if (in.opcode == kSop1OpcodeAndSaveexecB64 ||
                    in.opcode == kSop1OpcodeAndn1SaveexecB64) {
                    if (names(in.dst, kExec) || !writes_only_pair_beside_exec(in)) return false;
                    empty_.insert(in.dst.value);
                    return true;
                }
                if (in.opcode != kSop1OpcodeMovB32 && in.opcode != kSop1OpcodeMovB64) return false;
                [[fallthrough]];
            case Rdna2Format::SOP2:
            case Rdna2Format::SOPC:
                if (in.dst.value == kExec && in.fmt != Rdna2Format::SOPC)
                    return keeps_exec_empty(in);
                {
                    const bool copies_empty = in.fmt == Rdna2Format::SOP1 &&
                                              in.opcode == kSop1OpcodeMovB64 &&
                                              holds_no_lane(in.src[0]);
                    if (!writes_only_dead_words(in)) return false;
                    if (copies_empty) empty_.insert(in.dst.value);
                    return true;
                }
            case Rdna2Format::SMEM:
                return rdna2_smem_load_dwords(in.opcode) != 0 && writes_only_dead_words(in);
            case Rdna2Format::VOPC:
                // A compare writes zeros for lanes that are off, so V_CMPX leaves EXEC empty.
                // The scalar writers' inventory names no VCC, whichever encoding wrote it.
                if (vopc_is_cmpx(in.opcode)) return true;
                if (writes_vcc_as_mask(in))
                    return sgpr_dead_at_merge(ins_, end_, 106) &&
                           sgpr_dead_at_merge(ins_, end_, 107) && forget_vcc();
                return in.dst.kind == OperandKind::SGPR && in.dst.value <= 105 &&
                       writes_only_dead_words(in);
            case Rdna2Format::VOP1:
            case Rdna2Format::VOP2:
            case Rdna2Format::VOP3:
            case Rdna2Format::MIMG:
            case Rdna2Format::MUBUF:
            case Rdna2Format::MTBUF: {
                if (rdna2_instruction_effects(in).lane_flow == Rdna2LaneFlow::WriteLane)
                    return false;
                bool scalar = in.fmt == Rdna2Format::VOP2 && in.opcode >= 0x28 && in.opcode <= 0x2a;
                for_each_scalar_write(in, [&](int, uint32_t) { scalar = true; });
                return !scalar;   // the rest writes through EXEC
            }
            default: return false;
        }
    }

    bool forget_vcc() {
        for (int word : {105, 106, 107}) empty_.erase(word);
        return true;
    }

    // S_*_SAVEEXEC with an empty EXEC: SDST and EXEC become zero.
    bool writes_only_pair_beside_exec(const Rdna2Inst& in) {
        if (!scc_dead_at_exit(ins_, end_)) return false;
        for (int word : {in.dst.value, in.dst.value + 1}) {
            if (word > 107 || !sgpr_dead_at_merge(ins_, end_, word)) return false;
            empty_.erase(word);
            empty_.erase(word - 1);
        }
        return true;
    }

    const std::vector<Rdna2Inst>& ins_;
    uint32_t first_, end_;
    const std::unordered_set<uint32_t>& dropped_;
    std::set<int> empty_;   // pairs that hold no lane
};
}   // namespace

std::unordered_set<uint32_t> nested_execz_ifs(const std::vector<Rdna2Inst>& ins,
                                              const std::unordered_set<uint32_t>& safe) {
    std::unordered_set<uint32_t> dropped = safe, result;
    for (auto branch = ins.rbegin(); branch != ins.rend(); ++branch) {   // the inner ones first
        if (branch->fmt != Rdna2Format::SOPP || branch->opcode != 0x08 || branch->simm16 <= 0 ||
            safe.contains(branch->pc))
            continue;
        const uint32_t first = branch->pc + branch->len_dwords;
        const uint32_t end = first + static_cast<uint32_t>(branch->simm16);
        if (std::ranges::none_of(ins, [&](const Rdna2Inst& in) { return in.pc == end; })) continue;
        if (!EmptyBlock(ins, first, end, dropped).leaves_nothing()) continue;
        dropped.insert(branch->pc);
        result.insert(branch->pc);
    }
    return result;
}

bool has_nested_execz_ifs(const uint32_t* code, size_t dwords) {
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code, dwords, ins);
    return !nested_execz_ifs(ins, safe_execz_branches(ins)).empty();
}
}   // namespace prosper::gpu
