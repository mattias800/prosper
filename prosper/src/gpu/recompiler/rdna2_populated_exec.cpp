// rdna2_populated_exec.cpp -- see rdna2_populated_exec.hpp.
#include "gpu/recompiler/rdna2_populated_exec.hpp"

#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"

#include <algorithm>
#include <bitset>
#include <vector>

namespace prosper::gpu {
namespace {

// Which 64-bit masks have a lane on, by the number of their low word.
using Populated = std::bitset<128>;
constexpr int kExec = 126;

int mask_word(const Operand& operand) {
    if (operand.kind == OperandKind::SGPR ||
        (operand.kind == OperandKind::Special && (operand.value == 106 || operand.value == kExec)))
        return operand.value;
    return 125;   // SGPR_NULL: never populated
}

// A copy of a populated mask is one, and so are its quads and its union with anything.
bool result_populated(const Rdna2Inst& in, const Populated& masks) {
    const auto source = [&](uint32_t k) { return masks.test(mask_word(in.src[k])); };
    if (in.fmt == Rdna2Format::SOP1)
        return (in.opcode == kSop1OpcodeMovB64 || in.opcode == kSop1OpcodeWqmB64) && source(0);
    return in.fmt == Rdna2Format::SOP2 && in.opcode == kSop2OpcodeOrB64 && (source(0) || source(1));
}

void step(const Rdna2Inst& in, Populated& masks) {
    const bool populated = result_populated(in, masks);
    const bool saves_exec =
        masks.test(kExec) && in.fmt == Rdna2Format::SOP1 &&
        ((in.opcode >= kSop1OpcodeAndSaveexecB64 && in.opcode <= kSop1OpcodeXnorSaveexecB64) ||
         in.opcode == kSop1OpcodeAndn1SaveexecB64 || in.opcode == kSop1OpcodeOrn1SaveexecB64);
    if (rdna2_may_write_unnamed_register_or_leave_cfg(in)) masks.reset();
    if (rdna2_instruction_may_change_exec(in)) masks.reset(kExec);
    for_each_scalar_write(in, [&](int base, uint32_t width) {
        for (int word = std::max(base - 1, 0); word < std::min(base + int(width), 128); ++word)
            masks.reset(word);
    });
    if (populated) masks.set(mask_word(in.dst));
    if (saves_exec && !rdna2_may_write_unnamed_register_or_leave_cfg(in))
        masks.set(mask_word(in.dst));
    masks.reset(125);
}

} // namespace

std::unordered_set<uint32_t> readfirst_with_a_lane_on(std::span<const Rdna2Inst> ins,
                                                      bool at_entry) {
    using ir::cfg::Terminator;
    std::unordered_set<uint32_t> found;
    const auto is_readfirst = [](const Rdna2Inst& in) {
        return in.fmt == Rdna2Format::VOP1 && in.opcode == 0x02;
    };
    if (std::ranges::none_of(ins, is_readfirst)) return found;
    const ir::cfg::GuestCfg cfg = ir::cfg::build_guest_cfg(ins, {});
    // Starts from yes everywhere and takes back, so a loop that keeps a lane on is one that does.
    std::vector<Populated> on(cfg.blocks.size(), ~Populated{});
    const auto walk = [&](uint32_t at, Populated masks, const auto& read) {
        for (uint32_t i = cfg.blocks[at].first; i <= cfg.blocks[at].last; ++i) {
            if (is_readfirst(ins[i])) read(ins[i].pc, masks.test(kExec));
            step(ins[i], masks);
        }
        return masks;
    };
    const auto ignore = [](uint32_t, bool) {};
    const auto on_entry = [&](uint32_t at) {
        Populated masks = ~Populated{};
        if (at == 0) masks = at_entry ? Populated{}.set(kExec) : Populated{};
        for (const uint32_t from : cfg.preds[at]) {
            if (!cfg.reachable[from]) continue;
            const ir::cfg::GuestBlock& block = cfg.blocks[from];
            Populated leaving = walk(from, on[from], ignore);
            if ((block.term == Terminator::CondExecz && block.succ[1] != at) ||
                (block.term == Terminator::CondExecnz && block.succ[0] != at))
                leaving.set(kExec);
            masks &= leaving;
        }
        return masks;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (const uint32_t at : cfg.rpo)
            if (const Populated now = on_entry(at); now != on[at]) {
                on[at] = now;
                changed = true;
            }
    }
    const bool escapes = std::ranges::any_of(cfg.blocks, [](const ir::cfg::GuestBlock& block) {
        return block.term == Terminator::IndirectUnknown;
    });
    if (escapes) return found;
    for (const uint32_t at : cfg.rpo)
        walk(at, on[at], [&](uint32_t pc, bool lane_on) {
            if (lane_on) found.insert(pc);
        });
    return found;
}
}   // namespace prosper::gpu
