#include "gpu/recompiler/rdna2_wave_event_flow.hpp"

#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_raw_wide_lifetime.hpp"
#include "gpu/recompiler/rdna2_scalar_condition_marks.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <bitset>
#include <cstddef>
#include <optional>
#include <unordered_map>
#include <utility>

namespace prosper::gpu {
namespace {
constexpr size_t kScalars = 128, kScc = kScalars, kFirstSlot = kScalars + 1;
constexpr uint32_t kVop1ReadFirstLane = 2, kSop1GetPc = 0x1f, kSmemFirstTimer = 0x24,
                   kSopkGetReg = 0x12;
// Scalar registers, SCC, then the lanes that hold spilled scalars: set where a word may depend on
// the wave.
using Words = std::bitset<kFirstSlot + ScalarSpillSlots::kMax>;

class WaveEventFlow {
public:
    WaveEventFlow(const std::vector<Rdna2Inst>& ins, WaveWidth width)
        : ins_(ins), slots_(ins, width, ScalarSpillSlots::Of::EveryRegister),
          one_word_masks_(width == WaveWidth::Wave32) {}

    // The state before each instruction; empty when a jump goes between instructions or cannot be named.
    std::vector<std::optional<Words>> run() const {
        std::unordered_map<uint32_t, size_t> by_pc;
        for (size_t i = 0; i < ins_.size(); ++i) by_pc.emplace(ins_[i].pc, i);
        std::vector<std::optional<Words>> before(ins_.size());
        std::vector<size_t> work;
        const auto reach = [&](size_t index, const Words& state) {
            if (index >= ins_.size()) return;
            const Words merged = before[index].value_or(Words{}) | state;
            if (before[index] && merged == *before[index]) return;
            before[index] = merged;
            work.push_back(index);
        };
        Words entry;
        for (const size_t mask : {size_t{106}, size_t{107}, size_t{126}, size_t{127}, kScc})
            entry.set(mask);
        for (size_t slot = kFirstSlot; slot < entry.size(); ++slot) entry.set(slot);
        // The counts of a merged NGG wave (s2 and s3); only such a program exports primitives.
        constexpr uint32_t kExportPrimitives = 20;
        if (std::ranges::any_of(ins_, [](const Rdna2Inst& in) {
                return in.fmt == Rdna2Format::EXP && in.exp_target == kExportPrimitives;
            }))
            entry.set(2).set(3);
        reach(0, entry);
        while (!work.empty()) {
            const size_t index = work.back();
            work.pop_back();
            const Rdna2Inst& in = ins_[index];
            if (in.fmt == Rdna2Format::Unknown || leaves_the_listing(in)) return {};
            if (in.is_end) continue;
            const Words after = apply(in, before[index].value_or(Words{}));
            if (in.fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(in.opcode)) {
                const uint32_t to = in.pc + in.len_dwords + static_cast<uint32_t>(in.simm16);
                const auto target = by_pc.find(to);
                // Behind the last instruction lies the exit of a discard. The emitter refuses
                // anything else there, and an exit that comes back.
                if (target != by_pc.end())
                    reach(target->second, after);
                else if (static_cast<int32_t>(to) <= static_cast<int32_t>(ins_.back().pc))
                    return {};
                if (in.opcode == 0x02) continue;   // s_branch
            }
            reach(index + 1, after);
        }
        return before;
    }

    // A base or an offset that may differ between two waves.
    bool address_depends(const Rdna2Inst& load, const Words& state) const {
        return reads_dependent_word(load, state);
    }

private:
    // Goes where a register says, or writes the register that M0 chooses.
    static bool leaves_the_listing(const Rdna2Inst& in) {
        const auto relative = rdna2_instruction_effects(in).m0_relative;
        if (in.fmt == Rdna2Format::SOP1 &&
            (relative == Rdna2M0Relative::Destination || relative == Rdna2M0Relative::Both))
            return true;
        constexpr uint32_t kSopkCall = 0x16;
        return (in.fmt == Rdna2Format::SOP1 && (in.opcode == 0x20 || in.opcode == 0x21)) ||
               (in.fmt == Rdna2Format::SOPK && in.opcode == kSopkCall);
    }

    static uint32_t source_words(const Rdna2Inst& in, uint32_t source) {
        if (in.fmt == Rdna2Format::SMEM) return rdna2_instruction_effects(in).ssrc_dwords[source];
        const uint32_t words = scalar_alu_source_words(in, source);
        return words == UINT32_MAX ? 2u : words;
    }

    static bool any(const Words& state, int base, uint32_t words) {
        for (uint32_t w = 0; w < words; ++w) {
            const int word = base + static_cast<int>(w);
            if (word >= 0 && word < static_cast<int>(kScalars) && state.test(size_t(word)))
                return true;
        }
        return false;
    }

    static bool reads_dependent_word(const Rdna2Inst& in, const Words& state) {
        if (scalar_reads_scc(in) && state.test(kScc)) return true;
        if (any(state, in.dst.value, scalar_implicit_destination_read_width(in))) return true;
        for (uint32_t k = 0; k < in.n_src; ++k) {
            const auto& source = in.src[k];
            if (source.kind != OperandKind::SGPR && source.kind != OperandKind::Special) continue;
            if (source.value == 125) continue;   // the null register
            // POPS_EXITING_WAVE_ID, VCCZ and EXECZ belong to the wave.
            if (source.value == 239 || source.value == 251 || source.value == 252) return true;
            if (any(state, source.value, source_words(in, k))) return true;
        }
        return false;
    }

    // The old EXEC of the SAVEEXEC group, and a register that M0 chooses.
    static bool reads_unnamed_word(const Rdna2Inst& in) {
        const auto effects = rdna2_instruction_effects(in);
        return (effects.implicit_reads & kRdna2ImplicitExec) != 0 ||
               effects.exec != Rdna2ExecEffect::None ||
               effects.m0_relative != Rdna2M0Relative::None;
    }

    // Whether the scalar words that `in` writes may depend on the wave.
    bool result_depends(const Rdna2Inst& in, const Words& state) const {
        switch (in.fmt) {
            case Rdna2Format::SOP1:
                return in.opcode != kSop1GetPc &&
                       (reads_dependent_word(in, state) || reads_unnamed_word(in));
            case Rdna2Format::SOP2:
            case Rdna2Format::SOPC: return reads_dependent_word(in, state);
            case Rdna2Format::SOPK:
                return in.opcode == kSopkGetReg || reads_dependent_word(in, state);
            // The timers name no memory.
            case Rdna2Format::SMEM:
                return in.opcode >= kSmemFirstTimer || reads_dependent_word(in, state);
            case Rdna2Format::VOP3:
                if (ScalarSpillSlots::is_reload(in))
                    if (const auto slot = slots_.slot(in)) return state.test(kFirstSlot + *slot);
                return true;
            default: return true;
        }
    }

    Words apply(const Rdna2Inst& in, Words state) const {
        if (ScalarSpillSlots::is_save(in)) {
            if (const auto slot = slots_.slot(in))
                state.set(kFirstSlot + *slot, reads_dependent_word(in, state));
            return state;
        }
        // A vector value over a spill's register replaces the lanes that held the scalars.
        for_each_possible_vector_write(in, 255, [&](int vgpr) {
            slots_.for_each_slot_of(vgpr, [&](size_t slot) { state.set(kFirstSlot + slot); });
        });
        const bool depends = result_depends(in, state);
        const auto write = [&](int base, uint32_t words) {
            for (uint32_t w = 0; w < words; ++w) {
                const int word = base + static_cast<int>(w);
                if (word >= 0 && word < static_cast<int>(kScalars))
                    state.set(size_t(word), depends);
            }
        };
        for_each_scalar_write(in, write, one_word_masks_);
        if (writes_vcc_as_mask(in)) state.set(106).set(107);
        state.set(126).set(127);   // EXEC is a lane mask, whoever wrote it
        if (scalar_instruction_writes_scc(in)) state.set(kScc, depends);
        return state;
    }

    const std::vector<Rdna2Inst>& ins_;
    ScalarSpillSlots slots_;
    bool one_word_masks_;
};
}   // namespace

std::vector<uint32_t> rdna2_wave_dependent_loads(const std::vector<Rdna2Inst>& ins,
                                                 std::vector<uint32_t> pcs, WaveWidth width) {
    if (pcs.empty()) return pcs;
    const WaveEventFlow flow(ins, width);
    const auto before = flow.run();
    if (before.empty()) return pcs;
    for (size_t i = 0; i < ins.size(); ++i) {
        const auto pc = std::ranges::find(pcs, ins[i].pc);
        if (pc == pcs.end() || ins[i].fmt != Rdna2Format::SMEM) continue;
        // A load that nothing reaches is not proven either way.
        const auto& reaching = before[i];
        if (reaching && !flow.address_depends(ins[i], *reaching)) pcs.erase(pc);
    }
    return pcs;
}
}   // namespace prosper::gpu
