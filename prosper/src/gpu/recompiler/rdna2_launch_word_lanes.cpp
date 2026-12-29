#include "gpu/recompiler/rdna2_launch_word_lanes.hpp"

#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <bitset>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace prosper::gpu {
namespace {

constexpr int kVcc = 106, kExec = 126;
constexpr uint32_t kSop1OrSaveexecB64 = 0x25, kSop1Andn1SaveexecB64 = kSop1OpcodeAndn1SaveexecB64;
constexpr uint32_t kSop1Orn2SaveexecB64 = 0x28, kSop2Andn2B64 = 0x15;

using Masks = std::bitset<128>;   // masks by their first register
constexpr uint32_t kNoMaskOperation = UINT32_MAX;

// The B64 opcode of an operation on whole masks of the program's width.
uint32_t mask_opcode(const Rdna2Inst& in, bool wave32) {
    if (in.fmt == Rdna2Format::SOP2) {
        if (in.opcode < 0x0e || in.opcode > 0x1d) return kNoMaskOperation;
        const bool one_word = (in.opcode & 1u) == 0;
        return one_word == wave32 ? in.opcode | 1u : kNoMaskOperation;
    }
    switch (in.opcode) {
        case 0x03: return wave32 ? kSop1OpcodeMovB64 : kNoMaskOperation;
        case 0x09: return wave32 ? kSop1OpcodeWqmB64 : kNoMaskOperation;
        case kSop1OpcodeMovB64:
        case kSop1OpcodeWqmB64: return wave32 ? kNoMaskOperation : in.opcode;
        default: break;
    }
    // s_and_saveexec_b32 .. s_xnor_saveexec_b32, then the ANDN1/ORN1 and WREXEC forms.
    if (in.opcode >= 0x3c && in.opcode <= 0x43) return wave32 ? in.opcode - 0x18 : kNoMaskOperation;
    if (in.opcode >= 0x44 && in.opcode <= 0x47) return wave32 ? in.opcode - 0x0d : kNoMaskOperation;
    return wave32 ? kNoMaskOperation : in.opcode;
}

// Facts proved about one mask's lanes.
struct Lanes {
    bool in_exec = false;   // all of them are in EXEC
    bool launch = false;   // they include every lane the program was launched with
    bool quads = false;   // they are whole quads
    bool replaced = false;   // none of them holds the launch word
};

// The same facts for every mask, true on every path to one instruction.
struct State {
    Masks in_exec, launch, quads, replaced;
    bool gone = false;   // no loaded lane holds the word
    bool operator==(const State&) const = default;

    Lanes lanes(size_t mask) const {
        return {mask == kExec || in_exec[mask], launch[mask], quads[mask], gone || replaced[mask]};
    }
    void set(size_t mask, const Lanes& to) {
        in_exec[mask] = to.in_exec;
        launch[mask] = to.launch;
        quads[mask] = to.quads;
        replaced[mask] = to.replaced;
    }
    void meet(const State& other) {
        in_exec &= other.in_exec;
        launch &= other.launch;
        quads &= other.quads;
        replaced &= other.replaced;
        gone = gone && other.gone;
    }
};

Lanes operand_lanes(const State& state, const Operand& operand) {
    if (operand.kind == OperandKind::InlineInt && operand.value == 0)
        return {.in_exec = true, .launch = false, .quads = true, .replaced = true};
    if (operand.kind == OperandKind::InlineInt && operand.value == -1)
        return {.in_exec = false, .launch = true, .quads = true, .replaced = state.gone};
    if ((operand.kind != OperandKind::SGPR && operand.kind != OperandKind::Special) ||
        operand.value < 0 || operand.value > kExec)
        return {};
    return state.lanes(static_cast<size_t>(operand.value));
}

Lanes all_of(const Lanes& a, const Lanes& b) {   // a & b
    return {a.in_exec || b.in_exec, a.launch && b.launch, a.quads && b.quads,
            a.replaced || b.replaced};
}
Lanes any_of(const Lanes& a, const Lanes& b) {   // a | b
    return {a.in_exec && b.in_exec, a.launch || b.launch, a.quads && b.quads,
            a.replaced && b.replaced};
}
Lanes without(const Lanes& a, const Lanes& b) {   // a & ~b
    return {a.in_exec, false, a.quads && b.quads, a.replaced};
}
Lanes whole_quads(const Lanes& a, bool exec_quads) {
    if (a.quads) return a;
    return {a.in_exec && exec_quads, a.launch, true, false};
}

struct MaskResult {
    Lanes lanes;
    bool widens_exec = false;   // written to EXEC, it keeps every lane of the old EXEC
};

std::optional<MaskResult> mask_result(const State& state, const Rdna2Inst& in, bool wave32) {
    const Lanes exec = state.lanes(kExec);
    const Lanes a = in.n_src > 0 ? operand_lanes(state, in.src[0]) : Lanes{};
    const Lanes b = in.n_src > 1 ? operand_lanes(state, in.src[1]) : Lanes{};
    const auto is_exec = [](const Operand& operand) {
        return operand.kind != OperandKind::VGPR && operand.kind != OperandKind::InlineInt &&
               operand.value == kExec;
    };
    if (in.fmt == Rdna2Format::SOP1) {
        const bool from_exec = in.n_src > 0 && is_exec(in.src[0]);
        switch (mask_opcode(in, wave32)) {
            case kSop1OpcodeMovB64: return MaskResult{a, from_exec};
            case kSop1OpcodeWqmB64: return MaskResult{whole_quads(a, exec.quads), from_exec};
            case kSop1OpcodeAndSaveexecB64: return MaskResult{all_of(a, exec)};
            case kSop1OrSaveexecB64: return MaskResult{any_of(a, exec), true};
            case kSop1Orn2SaveexecB64:   // of EXEC itself this is every lane
                if (!from_exec) return std::nullopt;
                return MaskResult{{false, true, true, state.gone}, true};
            case kSop1Andn1SaveexecB64: return MaskResult{without(exec, a)};
            default: return std::nullopt;
        }
    }
    if (in.fmt == Rdna2Format::SOP2) {
        const uint32_t opcode = mask_opcode(in, wave32);
        if (opcode == kSop2OpcodeAndB64) return MaskResult{all_of(a, b)};
        if (opcode == kSop2Andn2B64) return MaskResult{without(a, b)};
        if (opcode == kSop2OpcodeOrB64)
            return MaskResult{any_of(a, b), is_exec(in.src[0]) || is_exec(in.src[1])};
        return std::nullopt;
    }
    // A compare sets bits for active lanes only; the CMPX forms write them to EXEC.
    if (in.fmt == Rdna2Format::VOPC) return MaskResult{{true, false, false, exec.replaced}};
    return std::nullopt;
}

void retire(State& state, int base, uint32_t width, bool wave32) {
    const int last = std::min(base + static_cast<int>(width) - 1, 127);
    // A Wave64 mask that starts one register earlier overlaps the write.
    for (int mask = std::max(wave32 ? base : base - 1, 0); mask <= last; ++mask)
        state.set(static_cast<size_t>(mask), {});
}

// EXEC becomes `to`. Its sources stay inside it when it is their copy or their union.
void write_exec(State& state, const Rdna2Inst& in, const MaskResult& to, bool wave32) {
    const Masks before = to.widens_exec ? state.in_exec : Masks{};
    state.set(kExec, to.lanes);
    state.in_exec = before;
    if (in.fmt != Rdna2Format::SOP1 && in.fmt != Rdna2Format::SOP2) return;
    const uint32_t opcode = mask_opcode(in, wave32);
    const bool contains_sources = in.fmt == Rdna2Format::SOP1 ? opcode == kSop1OpcodeMovB64 ||
                                                                    opcode == kSop1OpcodeWqmB64 ||
                                                                    opcode == kSop1OrSaveexecB64 ||
                                                                    opcode == kSop1Orn2SaveexecB64
                                                              : opcode == kSop2OpcodeOrB64;
    if (!contains_sources) return;
    for (uint32_t k = 0; k < in.n_src; ++k)
        if (in.src[k].kind == OperandKind::SGPR || in.src[k].kind == OperandKind::Special)
            if (in.src[k].value >= 0 && in.src[k].value < kExec)
                state.in_exec.set(static_cast<size_t>(in.src[k].value));
}

void write_masks(State& state, const Rdna2Inst& in, bool wave32) {
    const auto result = mask_result(state, in, wave32);
    const bool saves = rdna2_instruction_effects(in).exec == Rdna2ExecEffect::SaveExec;
    const Lanes old_exec = state.lanes(kExec);
    const bool compare = in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode);
    // A saved EXEC and a source named in the same instruction are read before the write.
    if (rdna2_instruction_may_change_exec(in))
        write_exec(state, in, result.value_or(MaskResult{}), wave32);
    for_each_scalar_write(
        in,
        [&](int base, uint32_t width) {
            if (base < kExec) retire(state, base, width, wave32);
        },
        wave32);
    // A compare and a VOP2 carry name VCC only implicitly.
    if (compare || in.fmt == Rdna2Format::VOP2) retire(state, kVcc, 2, wave32);
    if (in.dst.kind == OperandKind::VGPR || in.dst.value < 0 || in.dst.value >= kExec) return;
    const auto mask = static_cast<size_t>(in.dst.value);
    if (saves) {
        Lanes saved = old_exec;
        saved.in_exec = result && result->widens_exec;
        state.set(mask, saved);
    } else if (result && (compare || in.fmt != Rdna2Format::VOPC)) {
        state.set(mask, result->lanes);
    }
}

// False when the instruction can read the launch word.
bool step(State& state, const Rdna2Inst& in, const LaunchWordAccess& access, bool wave32) {
    const Lanes exec = state.lanes(kExec);
    const bool other_lanes_replaced = access.quad_only && exec.quads && exec.replaced;
    if (access.reads && !state.gone &&
        (access.reads_other_lanes ? !other_lanes_replaced : !exec.replaced))
        return false;
    if (access.writes) {
        if (access.keeps_old && !exec.replaced) return false;
        state.replaced |= state.in_exec;
        state.replaced.set(kExec);
        state.gone = state.gone || (exec.launch && exec.quads);
    }
    write_masks(state, in, wave32);
    return true;
}

}   // namespace

bool launch_word_is_read(const std::vector<Rdna2Inst>& instructions, const ir::cfg::GuestCfg& cfg,
                         uint32_t wave_size,
                         const std::function<LaunchWordAccess(uint32_t)>& access) {
    std::vector<std::optional<State>> exits(cfg.blocks.size());   // nullopt: not reached yet
    State launch;
    // Not whole quads: the helper lanes of a covered pixel's quad are loaded but not enabled.
    launch.set(kExec, {.in_exec = true, .launch = true, .quads = false, .replaced = false});
    for (bool changed = true; changed;) {
        changed = false;
        for (const uint32_t block : cfg.rpo) {
            std::optional<State> state;
            if (block == 0) state = launch;
            for (const uint32_t pred : cfg.preds[block]) {
                const std::optional<State>& before = exits[pred];
                if (!before) continue;
                if (state)
                    state->meet(*before);
                else
                    state = before;
            }
            if (!state) continue;
            for (uint32_t i = cfg.blocks[block].first; i <= cfg.blocks[block].last; ++i)
                if (!step(*state, instructions[i], access(i), wave_size == 32)) return true;
            if (exits[block] == state) continue;
            exits[block] = state;
            changed = true;
        }
    }
    return false;
}

}   // namespace prosper::gpu
