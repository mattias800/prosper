// loop_vcc_numbers.cpp -- see loop_vcc_numbers.hpp.
#include "gpu/recompiler/structured/loop_vcc_numbers.hpp"

#include "gpu/recompiler/rdna2_loop_vcc_carry.hpp"

namespace prosper::gpu::structured {
namespace {

// A dword that no join has made unavailable.
bool holds_number(const RegState& rs, int half) {
    return rs.sreg.contains(half) && !rs.unavailable_saved_mask_words.contains(half);
}

bool loop_compares_into(const std::vector<Rdna2Inst>& ins, uint32_t lo, uint32_t hi, int half,
                        bool pair) {
    for (const Rdna2Inst& in : ins)
        if (in.pc >= lo && in.pc < hi && in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode) &&
            (in.dst.value == half || (pair && in.dst.value == 106)))
            return true;
    return false;
}

// Whether an instruction uses `value`. A phi that nothing uses is no use: a join takes
// every register that an arm writes, read or not. The number of an extended instruction is no id; any
// other literal that looks like the id only refuses more.
bool value_is_used(const std::vector<uint32_t>& code, uint32_t value) {
    std::vector<uint32_t> pending{value};
    std::set<uint32_t> seen{value};
    while (!pending.empty()) {
        const uint32_t id = pending.back();
        pending.pop_back();
        for (size_t at = 0; at < code.size();) {
            const uint32_t width = code[at] >> 16u, op = code[at] & 0xffffu;
            if (width == 0) return true;
            const bool phi = op == Op_Phi;
            for (size_t word = at + (phi ? 3 : 1); word < at + width; ++word) {
                if (code[word] != id || (op == Op_ExtInst && word == at + 4)) continue;
                if (!phi) return true;
                if (seen.insert(code[at + 2]).second) pending.push_back(code[at + 2]);
            }
            at += width;
        }
    }
    return false;
}

}   // namespace

LoopVccNumbers::LoopVccNumbers(const RegState& preheader, const std::vector<Rdna2Inst>& ins,
                               uint32_t header_pc, uint32_t backedge_pc, std::set<int>& carried)
    : header_pc_(header_pc) {
    const bool pair = preheader.vector_wave_size != 32;
    for (int i : {0, 1}) {
        const int half = 106 + i;
        number_before_[i] = holds_number(preheader, half);
        if (preheader.sreg.contains(half) &&
            loop_compares_into(ins, header_pc, backedge_pc, half, pair) &&
            !sgpr_dead_at_merge(ins, header_pc, half))
            carried.insert(half);
        // VCC_HI is not part of a Wave32 mask: it is a number, or it was never written.
        carried_[i] = carried.contains(half) && (pair || half == 106);
    }
}

void LoopVccNumbers::opened(const RegState& header) {
    for (int i : {0, 1})
        if (carried_[i]) phi_[i] = header.sreg.at(106 + i);
}

// CONFIDENCE: HIGH -- a value that no instruction uses cannot change the result.
bool LoopVccNumbers::close(SpirvCompute& b, const RegState& body,
                           const std::set<int>& written_in_check, bool leaves_early,
                           LoopVccCarry& carry) const {
    for (int i : {0, 1}) {
        const int half = 106 + i;
        const bool number_after = holds_number(body, half);
        if (!carried_[i] || (number_before_[i] && number_after)) continue;
        carry.mixed_half[i] = leaves_early || !written_in_check.contains(half);
        if (!value_is_used(b.code, phi_[i])) continue;
        log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                 "s%d is no number on an edge of the loop header pc=%u, but the "
                                 "loop reads its dword (before the loop=%d back edge=%d)",
                                 half, header_pc_, number_before_[i] ? 1 : 0, number_after ? 1 : 0);
        return false;
    }
    return true;
}

}   // namespace prosper::gpu::structured
