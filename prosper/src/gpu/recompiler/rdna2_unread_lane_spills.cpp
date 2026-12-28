// rdna2_unread_lane_spills.cpp -- see rdna2_unread_lane_spills.hpp.
#include "gpu/recompiler/rdna2_unread_lane_spills.hpp"

#include "gpu/recompiler/ir/analysis/spill_slots.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_reg_state.hpp"

#include <bitset>
#include <algorithm>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

namespace prosper::gpu {
namespace {

constexpr size_t kMostSlots = 512;
using Slots = std::bitset<kMostSlots>;

bool is_lane_access(const Rdna2Inst& in, uint32_t opcode) {
    return in.fmt == Rdna2Format::VOP3 && in.opcode == opcode;
}

}   // namespace

std::unordered_set<uint32_t> lane_writes_in_left_loops(std::span<const Rdna2Inst> ins,
                                                       const std::set<int>& whole_lane_vgprs) {
    std::unordered_set<uint32_t> pcs;
    const auto within = [](const Rdna2Inst& in, const Rdna2Inst& back) {
        return in.pc >= scalar_branch_target(back) && in.pc <= back.pc;
    };
    for (const Rdna2Inst& back : ins) {
        if (back.fmt != Rdna2Format::SOPP || !sopp_opcode_is_direct_branch(back.opcode) ||
            scalar_branch_target(back) > back.pc)
            continue;
        // A loop that neither changes EXEC nor branches on a mask keeps every lane to its end.
        const bool left = std::ranges::any_of(ins, [&](const Rdna2Inst& in) {
            const bool mask_branch =
                in.fmt == Rdna2Format::SOPP && in.opcode >= 0x06 && in.opcode <= 0x09;
            return within(in, back) && (mask_branch || rdna2_instruction_may_change_exec(in));
        });
        if (!left) continue;
        for (const Rdna2Inst& in : ins)
            if (within(in, back) && is_lane_access(in, 0x361) &&
                (in.src[1].kind != OperandKind::InlineInt ||
                 whole_lane_vgprs.contains(in.dst.value)))
                pcs.insert(in.pc);
    }
    return pcs;
}

std::unordered_set<uint32_t> unread_lane_spills(std::span<const Rdna2Inst> ins, uint32_t wave_size,
                                                const std::set<int>& whole_lane_vgprs) {
    std::map<std::pair<int, int>, size_t> slots;
    std::unordered_map<uint32_t, size_t> index;
    for (size_t i = 0; i < ins.size(); ++i) {
        const Rdna2Inst& in = ins[i];
        index.emplace(in.pc, i);
        if (in.is_end) break;
        if (rdna2_escapes_decoded_effects(in)) return {};
        if (!is_lane_access(in, 0x361) || whole_lane_vgprs.contains(in.dst.value)) continue;
        if (const int lane = ir::analysis::constant_lane(in, wave_size); lane >= 0)
            slots.try_emplace({in.dst.value, lane}, slots.size());
    }
    if (slots.empty() || slots.size() > kMostSlots) return {};

    // Backwards: which slots a v_readlane may still read. Repeats until no loop adds one.
    std::vector<Slots> read_later(ins.size());
    std::unordered_set<uint32_t> unread;
    for (bool changed = true; changed;) {
        changed = false;
        unread.clear();
        for (size_t i = ins.size(); i-- > 0;) {
            const Rdna2Inst& in = ins[i];
            Slots after;
            const bool branch =
                in.fmt == Rdna2Format::SOPP && (sopp_opcode_is_direct_branch(in.opcode) ||
                                                (in.opcode >= kSoppOpcodeCbranchCdbgsys &&
                                                 in.opcode <= kSoppOpcodeCbranchCdbgsysAndUser));
            if (branch) {
                const auto target = index.find(scalar_branch_target(in));
                // A target after the program ends it; one inside an instruction is not understood.
                if (target != index.end())
                    after = read_later[target->second];
                else if (scalar_branch_target(in) <= ins.back().pc)
                    return {};
            }
            const bool falls_through =
                !in.is_end && !(in.fmt == Rdna2Format::SOPP && in.opcode == 0x02);
            if (falls_through && i + 1 < ins.size()) after |= read_later[i + 1];
            if (is_lane_access(in, 0x361)) {
                const auto slot =
                    slots.find({in.dst.value, ir::analysis::constant_lane(in, wave_size)});
                if (slot != slots.end()) {
                    if (!after.test(slot->second)) unread.insert(in.pc);
                    after.reset(slot->second);
                }
            } else if (is_lane_access(in, 0x360)) {
                const int lane = ir::analysis::constant_lane(in, wave_size);
                for (const auto& [slot, bit] : slots)
                    if (slot.first == in.src[0].value && (lane < 0 || slot.second == lane))
                        after.set(bit);
            }
            if (after != read_later[i]) {
                read_later[i] = after;
                changed = true;
            }
        }
    }
    return unread;
}

bool lane_spill_word_is_missing(const RegState& state, const Rdna2Inst& spill) {
    const Operand& source = spill.src[0];
    if (source.kind != OperandKind::SGPR) return false;
    return state.unavailable_saved_mask_words.contains(source.value) ||
           (!state.sreg.contains(source.value) && !state.sreg_input.contains(source.value));
}

}   // namespace prosper::gpu
