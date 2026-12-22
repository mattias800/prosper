#include "gpu/recompiler/rdna2_launch_word_use.hpp"

#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_placeholder_origin_trace.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace prosper::gpu {
namespace {

constexpr uint32_t kAllBits = UINT32_MAX;
constexpr uint32_t kVop2LshrrevB32 = 0x16, kVop2AndB32 = 0x1b;
constexpr uint32_t kVop3Vop2Base = 0x100, kVop3BfeU32 = 0x148;
// The widest VDATA a store or atomic consumes: a 64-bit compare-swap pair.
constexpr int kMaxStoreDataWords = 4;

bool in_span(int reg, int first, uint32_t words) {
    return reg >= first && reg - first < static_cast<int>(words);
}

std::optional<uint32_t> constant(const Rdna2Inst& in, uint32_t source) {
    if (in.src[source].kind == OperandKind::InlineInt)
        return static_cast<uint32_t>(in.src[source].value);
    if (in.src[source].kind == OperandKind::Literal) return in.literal;
    return std::nullopt;
}

// Whether source `k` can read `vgpr`. Relative sources can read any register from the encoded one
// up, or v0 when the index leaves the register file.
bool source_reads(const Rdna2Inst& in, uint32_t k, int vgpr) {
    if (in.src[k].kind != OperandKind::VGPR) return false;
    const auto relative = rdna2_instruction_effects(in).m0_relative;
    if (relative != Rdna2M0Relative::None) return true;
    if (in.fmt == Rdna2Format::MIMG && k == 0) {
        for (uint32_t n = 0; n < rdna2_mimg_read_address_count(in); ++n) {
            const int reg = rdna2_mimg_address_vgpr(in, n);
            if (reg < 0 || reg == vgpr) return true;
        }
        return rdna2_mimg_read_address_count(in) == 0;
    }
    if (in.fmt == Rdna2Format::EXP) {
        const uint32_t enabled =
            in.exp_compr ? (k < 2 ? (in.exp_en >> (2 * k)) & 3u : 0u) : (in.exp_en >> k) & 1u;
        return enabled && in.src[k].value == vgpr;
    }
    return in_span(vgpr, in.src[k].value, rdna2_vgpr_source_span(in, k));
}

// The bits of source `k`'s word the instruction's result can depend on.
uint32_t source_bits(const Rdna2Inst& in, uint32_t k) {
    if (in.has_sdwa || in.has_dpp) return kAllBits;
    if (in.fmt == Rdna2Format::VOP3 && in.opcode == kVop3BfeU32 && k == 0) {
        const auto offset = constant(in, 1), width = constant(in, 2);
        if (!offset || !width) return kAllBits;
        const uint32_t bits = *width & 31u;
        return ((uint32_t{1} << bits) - 1u) << (*offset & 31u);
    }
    const bool vop3 = in.fmt == Rdna2Format::VOP3;
    if (!vop3 && in.fmt != Rdna2Format::VOP2) return kAllBits;
    if (vop3 && in.opcode < kVop3Vop2Base) return kAllBits;
    const uint32_t opcode = vop3 ? in.opcode - kVop3Vop2Base : in.opcode;
    if (opcode == kVop2AndB32) return constant(in, 1 - std::min(k, 1u)).value_or(kAllBits);
    if (opcode == kVop2LshrrevB32 && k == 1) {
        const auto shift = constant(in, 0);
        return shift ? kAllBits << (*shift & 31u) : kAllBits;
    }
    return kAllBits;
}

uint32_t bits_read(const Rdna2Inst& in, int vgpr) {
    uint32_t bits = 0;
    for (uint32_t k = 0; k < in.n_src; ++k)
        if (source_reads(in, k, vgpr)) bits |= source_bits(in, k);
    if (in.dst.kind != OperandKind::VGPR) return bits;
    const bool stores_data =
        rdna2_instruction_may_write_memory(in) && in_span(vgpr, in.dst.value, kMaxStoreDataWords);
    const bool swaps = rdna2_instruction_effects(in).writes_src0 && in.dst.value == vgpr;
    return stores_data || swaps ? kAllBits : bits;
}

}   // namespace

uint32_t launch_word_bits_read(const std::vector<Rdna2Inst>& instructions, uint32_t vgpr,
                               uint32_t wave_size) {
    if (instructions.empty() ||
        std::any_of(instructions.begin(), instructions.end(), rdna2_escapes_decoded_effects))
        return kAllBits;
    PlaceholderOriginProgram program;
    program.instructions = instructions;
    program.entry_full_exec = true;
    program.wave_size = wave_size;
    const detail::PlaceholderOriginTrace trace(program);
    std::vector<std::vector<uint32_t>> successors(instructions.size());
    for (uint32_t i = 0; i < trace.predecessors.size(); ++i)
        for (const uint32_t pred : trace.predecessors[i]) successors[pred].push_back(i);

    const PlaceholderWord word{PlaceholderFile::Vector, static_cast<int>(vgpr)};
    uint32_t bits = 0;
    std::vector<bool> holds_launch_word(instructions.size(), false);
    std::vector<uint32_t> work{0};
    holds_launch_word[0] = true;
    while (!work.empty() && bits != kAllBits) {
        const uint32_t i = work.back();
        work.pop_back();
        const auto& in = instructions[i];
        bits |= bits_read(in, word.reg);
        if (trace.writes(in, word)) {
            // An accumulator, a partial destination or a relative write reads or keeps the word
            // even when every lane executes.
            if (vector_write_depends_on_old_word(in, /*full_exec=*/true)) return kAllBits;
            if (trace.full_exec[i]) continue;
        }
        for (const uint32_t next : successors[i])
            if (!holds_launch_word[next]) {
                holds_launch_word[next] = true;
                work.push_back(next);
            }
    }
    return bits;
}

}   // namespace prosper::gpu
