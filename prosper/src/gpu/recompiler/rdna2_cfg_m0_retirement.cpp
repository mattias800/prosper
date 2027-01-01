#include "gpu/recompiler/rdna2_cfg_m0_retirement.hpp"
#include "gpu/recompiler/rdna2_cfg_branch_helpers.hpp"
#include "gpu/recompiler/rdna2_cfg_scalar_sources.hpp"
#include "gpu/recompiler/rdna2_cfg_scalar_merge.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <set>
#include <vector>
namespace prosper::gpu {
namespace {
bool names_word(const Operand& operand, int word) {
    return (operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special) &&
           operand.value == word;
}
bool interval_has_m0(int first, uint32_t width) {
    return first >= 0 && first <= 124 && width > static_cast<uint32_t>(124 - first);
}
bool prefix_has_no_m0_use(const Rdna2Inst& in) {
    const bool scalar = in.fmt == Rdna2Format::SOP1 || in.fmt == Rdna2Format::SOP2 ||
                        in.fmt == Rdna2Format::SOPK || in.fmt == Rdna2Format::SOPC ||
                        in.fmt == Rdna2Format::SMEM;
    const bool valu = in.fmt == Rdna2Format::VOP1 || in.fmt == Rdna2Format::VOP2 ||
                      in.fmt == Rdna2Format::VOP3 || in.fmt == Rdna2Format::VOP3P ||
                      in.fmt == Rdna2Format::VOPC;
    const auto& effects = rdna2_instruction_effects(in);
    // ISA 70648 8.2: an image instruction takes VGPRs, a T# and an S#, and neither can be M0.
    if (in.fmt == Rdna2Format::MIMG)
        return effects.memory.status && !(effects.implicit_reads & kRdna2ImplicitM0);
    const auto& memory = effects.memory;
    const bool memory_without_m0 =
        memory.access != Rdna2MemoryAccess::None &&
        !((memory.implicit_reads | effects.implicit_reads) & kRdna2ImplicitM0);
    // ISA 70648 8.1: a buffer instruction names SGPRs in groups of four for its V#, below M0, and any
    // scalar for SOFFSET. Its LDS form takes the LDS address from M0.
    if (in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF)
        return memory_without_m0 && !in.mubuf_lds && !names_word(in.src[2], 124);
    // ISA 70648 3.7: LDS instructions take VGPRs; GDS and the table's marked rows take M0 too.
    if (in.fmt == Rdna2Format::DS) return memory_without_m0 && !(in.ds_gds && memory.gds_reads_m0);
    // ISA 70648 3.7 lists what uses M0. An export is not in it, and its operands are VGPRs.
    if (in.fmt == Rdna2Format::EXP) return true;
    // Store/atomic SDATA is an implicit input outside this legacy source inventory.
    if (in.fmt == Rdna2Format::SMEM && !rdna2_smem_load_dwords(in.opcode)) return false;
    if ((!scalar && !valu) || (scalar && !effects.known()) ||
        (valu && !effects.describes_sources()) || effects.control != Rdna2ControlFlow::None ||
        (effects.implicit_reads & kRdna2ImplicitM0) ||
        effects.m0_relative != Rdna2M0Relative::None || names_word(in.dst, 124))
        return false;
    bool writes_m0 = false;
    for_each_scalar_write(
        in, [&](int first, uint32_t width) { writes_m0 |= interval_has_m0(first, width); });
    if (writes_m0 || interval_has_m0(in.dst.value, scalar_implicit_destination_read_width(in)))
        return false;
    for (uint32_t k = 0; k < in.n_src; ++k) {
        const auto& operand = in.src[k];
        if (operand.kind != OperandKind::SGPR && operand.kind != OperandKind::Special) continue;
        const uint32_t width = effects.ssrc_dwords[k];
        if (!width) continue; // known row: the decoded field is not an operand
        if (width > 128 || interval_has_m0(operand.value, width)) return false;
    }
    return true;
}

bool is_scalar_move(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB32;
}

// Whether the word that `save` copies out of M0 is only ever put back into M0. A compiler keeps M0
// around an access that needs its own, whether or not anything still wants the old one.
bool copy_only_returns_to_m0(const std::vector<Rdna2Inst>& ins, const Rdna2Inst& save) {
    std::vector<Rdna2Inst> without_returns = ins;
    for (Rdna2Inst& in : without_returns)
        if (is_scalar_move(in) && names_word(in.dst, 124) && names_word(in.src[0], save.dst.value))
            in.src[0] = {OperandKind::InlineInt, 0};
    return sgpr_dead_at_merge(without_returns, save.pc + save.len_dwords, save.dst.value);
}

// `copies`: the SGPRs that a save has put M0's old word into. The walk ends where M0 is replaced, or,
// when such a copy can still bring the word back, at the end of the program. A save that is met adds
// its register, and then the walk is to be made again.
bool m0_is_retired(const std::vector<Rdna2Inst>& ins, std::size_t first, int index,
                   std::set<int>& copies) {
    // `replaced`: the index register holds another value, which M0 may take. `in_m0`: M0 holds the
    // old word. Each instruction is seen at most once in each state.
    struct Step {
        std::size_t at;
        bool replaced, in_m0;
    };
    std::array<std::vector<bool>, 4> seen;
    seen.fill(std::vector<bool>(ins.size()));
    std::vector<Step> work;
    const auto go = [&](std::size_t at, uint32_t pc, bool replaced, bool in_m0) {
        if (at >= ins.size() || ins[at].pc != pc) return false;
        auto&& before = seen[2 * replaced + in_m0][at];
        if (!before) work.push_back({at, replaced, in_m0});
        before = true;
        return true;
    };
    go(first, ins[first].pc, false, true);
    while (!work.empty()) {
        auto [at, replaced, in_m0] = work.back();
        work.pop_back();
        const auto& in = ins[at];
        if (!in.len_dwords || in.len_dwords > std::size(in.words) || in.synthetic_terminator ||
            in.len_dwords > UINT32_MAX - in.pc || rdna2_escapes_decoded_effects(in))
            return false;
        uint32_t packet[5];
        std::copy(std::begin(in.words), std::end(in.words), std::begin(packet));
        // Trailing literals are stored separately from the encoding words.
        if (in.has_literal) {
            if (in.len_dwords < 2) return false;
            packet[in.len_dwords - 1] = in.literal;
        }
        auto decoded = rdna2_decode_one(packet, in.len_dwords);
        decoded.pc = in.pc;
        if (decoded != in) return false;
        if (in.is_end) continue;
        const bool moves = is_scalar_move(in);
        const bool returns = moves && names_word(in.dst, 124) &&
                             in.src[0].kind == OperandKind::SGPR &&
                             copies.contains(in.src[0].value);
        const bool replaces =   // s_mov_b32 m0 or s_movk_i32 m0
            !returns && names_word(in.dst, 124) &&
            (moves || (in.fmt == Rdna2Format::SOPK && in.opcode == 0x00));
        bool falls_through = true;
        if (returns) {
            in_m0 = true;
        } else if (replaces) {
            if (moves && ((in_m0 && names_word(in.src[0], 124)) ||
                          (!replaced && names_word(in.src[0], index))))
                return false;
            if (copies.empty()) continue;
            in_m0 = false;
        } else if (moves && in_m0 && names_word(in.src[0], 124) &&
                   in.dst.kind == OperandKind::SGPR && in.dst.value != index) {
            if (!copies.contains(in.dst.value) && !copy_only_returns_to_m0(ins, in)) return false;
            copies.insert(in.dst.value);
        } else if (in.fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(in.opcode)) {
            const uint32_t target = branch_target(in);
            const auto to = std::ranges::lower_bound(ins, target, {}, &Rdna2Inst::pc);
            if (!go(static_cast<std::size_t>(to - ins.begin()), target, replaced, in_m0))
                return false;
            falls_through = in.opcode != kSoppOpcodeBranch;
        } else if (in.fmt == Rdna2Format::SOPP) {
            if (!sopp_is_noop(in)) return false;
        } else if (in_m0 && !prefix_has_no_m0_use(in)) {
            return false;
        }
        // Whether the old index is read before this is sgpr_dead_at_merge's question, not this one's.
        for_each_scalar_write(in, [&](int word, uint32_t width) {
            replaced |= index >= word && index < word + static_cast<int>(width);
        });
        if (falls_through && !go(at + 1, in.pc + in.len_dwords, replaced, in_m0)) return false;
    }
    return true;
}
}   // namespace

bool deferred_waterfall_m0_retirement(const std::vector<Rdna2Inst>& ins, std::size_t first,
                                      int index) {
    if (first >= ins.size() || index < 0 || index > 105) return false;
    std::set<int> copies;
    for (;;) {
        const std::size_t known = copies.size();
        if (!m0_is_retired(ins, first, index, copies)) return false;
        if (copies.size() == known) return true;
    }
}
} // namespace prosper::gpu
