// spill_slots.cpp -- see spill_slots.hpp.
#include "gpu/recompiler/ir/analysis/spill_slots.hpp"

#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>

namespace prosper::gpu::ir::analysis {

namespace {

// M0 at a point: not reached yet, one constant, or anything.
struct M0Value {
    enum class Kind : uint8_t { Unreached, Constant, Unknown } kind = Kind::Unreached;
    uint32_t value = 0;

    static M0Value unknown() { return {Kind::Unknown, 0}; }
    static M0Value constant(uint32_t value) { return {Kind::Constant, value}; }
    bool operator==(const M0Value&) const = default;
};

M0Value join(M0Value a, M0Value b) {
    if (a.kind == M0Value::Kind::Unreached) return b;
    return b.kind == M0Value::Kind::Unreached || a == b ? a : M0Value::unknown();
}

bool writes_m0(const Rdna2Inst& in) {
    const Rdna2InstructionEffects& row = rdna2_instruction_effects(in);
    if (row.status == Rdna2EffectsStatus::Unknown || row.status == Rdna2EffectsStatus::Reserved ||
        row.status == Rdna2EffectsStatus::Unmodeled || (row.implicit_writes & kRdna2ImplicitM0))
        return true;
    bool writes = false;
    for_each_scalar_write(in, [&](int base, uint32_t width) {
        writes |= base <= kM0Word && base + static_cast<int>(width) > kM0Word;
    });
    return writes;
}

M0Value after(const Rdna2Inst& in, M0Value before) {
    if (!writes_m0(in)) return before;
    if (in.fmt == Rdna2Format::SOPK && in.opcode == 0x00)   // s_movk_i32
        return M0Value::constant(static_cast<uint32_t>(static_cast<int32_t>(in.simm16)));
    if (in.fmt == Rdna2Format::SOP1 && in.opcode == 0x03) {   // s_mov_b32
        if (in.src[0].kind == OperandKind::InlineInt)
            return M0Value::constant(static_cast<uint32_t>(in.src[0].value));
        if (in.src[0].kind == OperandKind::Literal) return M0Value::constant(in.literal);
    }
    return M0Value::unknown();
}

// CONFIDENCE: HIGH -- LDS address = LDS_BASE + offset + M0[15:0] + TID * 4 (ISA 70648 10.4).
WordId slot_at(const Rdna2Inst& in, M0Value m0) {
    if (m0.kind != M0Value::Kind::Constant) return kUnknownWord;
    const uint32_t address = (m0.value & 0xffffu) + (in.literal & 0xffffu);
    return address % 4 || address > 0xffffu ? kUnknownWord
                                            : static_cast<WordId>(kAddtidSlots + address / 4);
}

}   // namespace

int constant_lane(const Rdna2Inst& in, uint32_t wave_size) {
    if (in.fmt != Rdna2Format::VOP3 || (in.opcode != 0x360 && in.opcode != 0x361)) return -1;
    const Operand& lane = in.src[1];
    return lane.kind == OperandKind::InlineInt && lane.value >= 0 &&
                   lane.value < static_cast<int>(wave_size)
               ? lane.value
               : -1;
}

bool is_addtid(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::DS && !in.ds_gds && (in.opcode == 0xb0 || in.opcode == 0xb1);
}

std::vector<WordId> addtid_slots(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins) {
    if (std::ranges::none_of(ins, is_addtid)) return {};
    std::vector<WordId> slots(ins.size(), kUnknownWord);
    std::vector<M0Value> exit(cfg.blocks.size());
    for (bool again = true; again;) {
        again = false;
        for (uint32_t block : cfg.rpo) {
            M0Value m0 = block == 0 ? M0Value::unknown() : M0Value{};
            for (uint32_t pred : cfg.preds[block])
                if (cfg.reachable[pred]) m0 = join(m0, exit[pred]);
            for (uint32_t i = cfg.blocks[block].first; i <= cfg.blocks[block].last; ++i) {
                if (is_addtid(ins[i])) slots[i] = slot_at(ins[i], m0);
                m0 = after(ins[i], m0);
            }
            if (m0 == exit[block]) continue;
            exit[block] = m0;
            again = true;
        }
    }
    return slots;
}

}   // namespace prosper::gpu::ir::analysis
