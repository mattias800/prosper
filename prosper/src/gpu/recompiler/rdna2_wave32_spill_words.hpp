// What a Wave32 program's VGPR spill slots hold, instruction by instruction.
#pragma once
#include "gpu/recompiler/rdna2_decode.hpp"
#include <cstdint>
#include <functional>
#include <set>
#include <utility>
#include <vector>
namespace prosper::gpu {
struct SpillWords {
    // The slots that hold data, and those that hold a one-word mask, on every path here.
    std::set<std::pair<int, int>> data_slots, mask_slots;
    std::set<int> untyped_reloads;

    // Whether `in` is a V_READLANE that brings such a mask back.
    bool reloads_mask(const Rdna2Inst& in) const {
        return in.fmt == Rdna2Format::VOP3 && in.opcode == 0x360 &&
               in.src[1].kind == OperandKind::InlineInt &&
               mask_slots.contains({in.src[0].value, in.src[1].value});
    }

    // `is_data`, `is_mask`: the scalar register holds data and no mask, or a one-word mask, on every
    // path here. Returns whether `in` is a V_WRITELANE that stores data.
    bool advance(const Rdna2Inst& in, const std::function<bool(int)>& is_data,
                 const std::function<bool(int)>& is_mask,
                 const std::vector<std::pair<int, uint32_t>>& scalar_writes,
                 const std::vector<int>& vector_writes) {
        const bool lane_op =
            in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x360 || in.opcode == 0x361);
        const bool constant_lane = lane_op && in.src[1].kind == OperandKind::InlineInt &&
                                   in.src[1].value >= 0 && in.src[1].value <= 63;
        if (lane_op && in.opcode == 0x361) {
            if (!constant_lane) {   // may replace any slot
                forget(in.dst.value);
                return false;
            }
            const Operand& source = in.src[0];
            const bool data = source.kind == OperandKind::InlineInt ||
                              source.kind == OperandKind::InlineFloat ||
                              source.kind == OperandKind::Literal ||
                              (source.kind == OperandKind::SGPR && source.value <= 105 &&
                               !untyped_reloads.contains(source.value) && is_data(source.value));
            const std::pair slot{in.dst.value, in.src[1].value};
            const bool mask =
                (source.kind == OperandKind::SGPR || source.kind == OperandKind::Special) &&
                is_mask(source.value);
            if (mask)
                mask_slots.insert(slot);
            else
                mask_slots.erase(slot);
            if (data)
                data_slots.insert(slot);
            else
                data_slots.erase(slot);
            return data;
        }
        for (int vgpr : vector_writes) forget(vgpr);
        bool untyped = lane_op && !reloads_mask(in) &&
                       !(constant_lane && data_slots.contains({in.src[0].value, in.src[1].value}));
        // A copy of such a word, or a pair with one half of it, is no better known. Arithmetic, a load
        // and a compare say themselves what their result is.
        const bool may_copy =
            in.fmt == Rdna2Format::SOP1 ||
            (in.fmt == Rdna2Format::SOP2 && in.opcode >= 0x0a && in.opcode <= 0x1d);
        // s_cmov_b32, s_cmov_b64 and s_cmovk_i32 may keep the old word.
        if ((in.fmt == Rdna2Format::SOP1 && (in.opcode == 0x05 || in.opcode == 0x06)) ||
            (in.fmt == Rdna2Format::SOPK && in.opcode == 0x02))
            for (int word = 0; word < 2; ++word)
                untyped |= untyped_reloads.contains(in.dst.value + word);
        for (uint32_t k = 0; k < in.n_src && may_copy; ++k)
            for (int word = 0; word < 2; ++word)
                untyped |= in.src[k].kind == OperandKind::SGPR &&
                           untyped_reloads.contains(in.src[k].value + word);
        for (const auto& [base, width] : scalar_writes)
            for (int reg = base; reg < base + static_cast<int>(width); ++reg)
                if (untyped)
                    untyped_reloads.insert(reg);
                else
                    untyped_reloads.erase(reg);
        return false;
    }

    void meet(const SpillWords& other) {
        std::erase_if(data_slots,
                      [&](const auto& slot) { return !other.data_slots.contains(slot); });
        std::erase_if(mask_slots,
                      [&](const auto& slot) { return !other.mask_slots.contains(slot); });
        untyped_reloads.insert(other.untyped_reloads.begin(), other.untyped_reloads.end());
    }
    bool operator==(const SpillWords&) const = default;

private:
    void forget(int vgpr) {
        for (auto* slots : {&data_slots, &mask_slots})
            std::erase_if(*slots, [&](const auto& slot) { return slot.first == vgpr; });
    }
};
} // namespace prosper::gpu
