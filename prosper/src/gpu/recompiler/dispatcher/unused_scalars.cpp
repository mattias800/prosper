// unused_scalars.cpp -- see unused_scalars.hpp.
#include "gpu/recompiler/dispatcher/unused_scalars.hpp"

#include "gpu/recompiler/ir/analysis/value_uses.hpp"

namespace prosper::gpu::dispatcher {

std::optional<std::vector<Rdna2Inst>> without_unused_scalars(const std::vector<Rdna2Inst>& ins,
                                                             uint32_t wave_size) {
    using ir::analysis::Use;
    using ir::analysis::ValueUses;
    const auto ends = [](const Rdna2Inst& in) {
        // s_endpgm, not the end of a barrier phase
        return in.fmt == Rdna2Format::SOPP && in.opcode == 0x01 && !in.synthetic_terminator;
    };
    if (ins.empty() || !ends(ins.back())) return std::nullopt;
    const ValueUses uses(ins, {.wave_size = wave_size}, Use::ValueOrResource);
    std::optional<ValueUses> reads;
    std::optional<std::vector<Rdna2Inst>> out;
    for (uint32_t i = 0; i < ins.size(); ++i) {
        if (uses.has_effect(i)) continue;
        if (!reads)
            reads.emplace(ins, ir::analysis::StepOptions{.wave_size = wave_size}, Use::AnyRead);
        if (!reads->updates_used_word(i)) continue;
        if (!out) out = ins;
        constexpr uint32_t kNop = 0xbf800000u;
        Rdna2Inst nop = rdna2_decode_one(&kNop, 1);
        nop.pc = ins[i].pc;
        nop.len_dwords = ins[i].len_dwords;
        (*out)[i] = nop;
    }
    return out;
}

}   // namespace prosper::gpu::dispatcher
