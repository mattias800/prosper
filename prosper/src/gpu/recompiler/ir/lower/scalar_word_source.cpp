// scalar_word_source.cpp -- see the header.
#include "gpu/recompiler/ir/lower/scalar_word_source.hpp"

#include "gpu/recompiler/rdna2_alu_support.hpp"

namespace prosper::gpu::ir {

std::optional<uint32_t> scalar_source_word(SpirvCompute& b, RegState& rs, const Rdna2Inst& in,
                                           const Operand& source, int offset, bool& ok) {
    Operand word = source;
    word.value += offset;
    const int reg = word.value;
    if (rs.unavailable_saved_mask_words.contains(reg)) {
        refuse_unavailable_saved_mask_word(b, in, &ok);
        return std::nullopt;
    }
    // EXEC is held as a mask alone; a dispatcher's variable for its number holds nothing.
    const bool exec = reg == 126 || reg == 127, vcc = (reg == 106 || reg == 107) && rs.vcc;
    if (!exec) {
        if (auto it = rs.sreg.find(reg); it != rs.sreg.end()) return it->second;
        if (auto it = rs.sreg_input.find(reg); it != rs.sreg_input.end()) return it->second;
    }
    const auto pair_mask = [&](int root) {
        return rs.sreg_bool.contains(root) && !rs.sreg_bool_b32.contains(root);
    };
    if (!exec && !vcc && !rs.sreg_bool.contains(reg) && !pair_mask(reg - 1)) return std::nullopt;
    const uint32_t bits = operand_bits(b, rs, in, word, &ok);
    return ok ? std::optional(bits) : std::nullopt;
}

}   // namespace prosper::gpu::ir
