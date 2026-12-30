// unused_scalars.cpp -- see unused_scalars.hpp.
#include "gpu/recompiler/unused_scalars.hpp"

#include "gpu/recompiler/decided_branches.hpp"
#include "gpu/recompiler/direct_loops.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <algorithm>
#include <atomic>
#include <optional>
#include <utility>

namespace prosper::gpu {
namespace {

constexpr uint32_t kNop = 0xbf800000u;

constinit std::atomic<bool> as_written{false};

// S_MOV_B64 and S_CSELECT_B64 as their B32 form. Neither writes SCC. CONFIDENCE: HIGH -- an inline
// float is a double in the B64 form, so its low word is another number there; every other source
// here has the same low word in both forms.
std::optional<uint32_t> low_word_form(const Rdna2Inst& in) {
    const bool move = in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB64;
    const bool select = in.fmt == Rdna2Format::SOP2 && in.opcode == kSop2OpcodeCselectB64;
    if (!move && !select) return std::nullopt;
    for (uint32_t k = 0; k < in.n_src; ++k) {
        const Operand& source = in.src[k];
        const bool vcc = source.kind == OperandKind::Special && source.value == 106;
        if (source.kind != OperandKind::SGPR && source.kind != OperandKind::InlineInt &&
            source.kind != OperandKind::Literal && !vcc)
            return std::nullopt;
    }
    return in.words[0] - (move ? 1u << 8 : 1u << 23);   // one less in the opcode field
}

// Whether the code at `pc` ends the program without reading a register: the exit of a discard,
// `s_mov_b64 exec, 0; exp null done; s_endpgm`.
bool ends_unread(const uint32_t* code, size_t dwords, size_t pc) {
    std::vector<Rdna2Inst> tail;
    if (pc >= dwords) return false;
    rdna2_walk(code + pc, dwords - pc, tail);
    if (tail.empty() || !tail.back().is_end) return false;
    tail.pop_back();
    return std::ranges::all_of(tail, [](const Rdna2Inst& in) {
        const bool clears_exec = in.fmt == Rdna2Format::SOP1 &&
                                 (in.opcode == 0x03 || in.opcode == kSop1OpcodeMovB64) &&
                                 in.src[0].kind == OperandKind::InlineInt;
        const bool exports_nothing = in.fmt == Rdna2Format::EXP && in.exp_en == 0;
        return clears_exec || exports_nothing || (in.fmt == Rdna2Format::SOPP && in.opcode == 0x00);
    });
}

// The walk ends at the first s_endpgm. What stands behind it can use any word.
bool leaves_the_walk(const std::vector<Rdna2Inst>& ins, const uint32_t* code, size_t dwords) {
    return std::ranges::any_of(ins, [&](const Rdna2Inst& in) {
        if (in.fmt != Rdna2Format::SOPP || in.opcode < 0x02 || in.opcode > 0x09 ||
            in.opcode == 0x03)
            return false;
        const int64_t target = int64_t{in.pc} + 1 + in.simm16;
        return target > int64_t{ins.back().pc} &&
               !ends_unread(code, dwords, static_cast<size_t>(target));
    });
}

}   // namespace

void translate_programs_as_written() noexcept {
    as_written.store(true, std::memory_order_relaxed);
}

UnreadScalarWords::UnreadScalarWords(const uint32_t* code, size_t dwords, uint32_t wave_size) {
    std::vector<Rdna2Inst> ins;
    if (code) rdna2_walk(code, dwords, ins);
    if (ins.empty() || !ins.back().is_end || leaves_the_walk(ins, code, dwords) ||
        std::ranges::any_of(ins, rdna2_escapes_decoded_effects))
        return;
    const ir::analysis::ValueUses uses(ins, {.wave_size = wave_size}, ir::analysis::Use::AnyRead);
    for (uint32_t i = 0; i < ins.size(); ++i) read_.emplace(ins[i].pc, uses.live_before(i));
}

bool UnreadScalarWords::unread_from(uint32_t pc, uint32_t word) const {
    const auto at = read_.find(pc);
    return at != read_.end() && word < at->second.size() && !at->second.test(word);
}

std::vector<uint32_t> without_unused_scalars(const uint32_t* code, size_t dwords,
                                             uint32_t wave_size) {
    if (as_written.load(std::memory_order_relaxed)) return {};
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code, dwords, ins);
    if (ins.empty() || ins.back().fmt != Rdna2Format::SOPP || ins.back().opcode != 0x01 ||
        leaves_the_walk(ins, code, dwords))
        return {};
    const ir::analysis::ValueUses uses(ins, {.wave_size = wave_size},
                                       ir::analysis::Use::ValueOrResource);
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < ins.size(); ++i) {
        const Rdna2Inst& in = ins[i];
        const bool unused = !uses.has_effect(i);
        std::optional<uint32_t> narrow;
        if (!unused && in.dst.value >= 0 && in.dst.value <= 106 &&
            !uses.live_after(i).test(static_cast<size_t>(in.dst.value) + 1))
            narrow = low_word_form(in);
        if (!unused && !narrow) continue;
        if (out.empty()) out.assign(code, code + dwords);
        if (unused)
            std::fill_n(out.begin() + in.pc, in.len_dwords, kNop);
        else
            out[in.pc] = *narrow;
    }
    return out;
}

std::vector<uint32_t> reduced_program(const uint32_t* code, size_t dwords, uint32_t wave_size) {
    if (as_written.load(std::memory_order_relaxed)) return {};
    std::vector<uint32_t> program;
    const auto apply = [&](const auto& pass) {
        std::vector<uint32_t> next =
            program.empty() ? pass(code, dwords) : pass(program.data(), program.size());
        if (!next.empty()) program = std::move(next);
    };
    apply([&](const uint32_t* from, size_t n) { return with_direct_loops(from, n, wave_size); });
    apply(with_decided_branches);
    apply(
        [&](const uint32_t* from, size_t n) { return without_unused_scalars(from, n, wave_size); });
    return program;
}

}   // namespace prosper::gpu
