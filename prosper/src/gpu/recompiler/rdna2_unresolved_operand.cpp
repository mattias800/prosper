#include "gpu/recompiler/rdna2_unresolved_operand.hpp"

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_reg_state.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <cstdint>
#include <string>
#include <utility>

namespace prosper::gpu {
namespace {
constexpr int kVccLo = 106, kVccHi = 107, kM0 = 124, kScc = 253;

// The name of `operand` when it is a register without a tracked value, else empty.
std::string absent_register(const RegState& state, const Operand& operand) {
    const int reg = operand.value;
    if (operand.kind == OperandKind::VGPR)
        return state.vreg.contains(reg) ? "" : "v" + std::to_string(reg);
    if (operand.kind != OperandKind::SGPR && operand.kind != OperandKind::Special) return "";
    if (state.sreg.contains(reg) || state.sreg_bool.contains(reg)) return "";
    if (operand.kind == OperandKind::SGPR) return "s" + std::to_string(reg);
    if (reg == kVccLo || reg == kVccHi) return state.vcc ? "" : reg == kVccLo ? "vcc_lo" : "vcc_hi";
    if (reg == kM0) return "m0";
    if (reg == kScc) return state.scc ? "" : "scc";
    return "";   // EXEC, NULL, constants and the read-only sources always have a value
}
}   // namespace

void name_unresolved_operand(SpirvCompute& b, uint32_t pc, std::string cause) {
    b.unresolved_operand_pc = pc;
    b.unresolved_operand_cause = std::move(cause);
}

std::string unresolved_operand_text(const SpirvCompute& b, const RegState& state,
                                    const Rdna2Inst& in) {
    std::string cause;
    if (b.unresolved_operand_pc == in.pc) cause = b.unresolved_operand_cause;
    // S_BRANCH and S_CBRANCH_* are consumed by the region walk or the dispatcher. One that reaches
    // the instruction lowering belongs to no region, so the control flow is what is unresolved.
    if (cause.empty() && in.fmt == Rdna2Format::SOPP && in.opcode >= 0x02 && in.opcode <= 0x09 &&
        in.opcode != 0x03)
        cause = "branch outside every recognised region" +
                (b.dispatcher_refusal.empty() ? "" : "; dispatcher " + b.dispatcher_refusal);
    if (cause.empty()) {
        std::string absent;
        // Descriptors resolve through the resource table, not through tracked registers, and an
        // image op without a sampler still encodes SSAMP. Neither is evidence of a missing value.
        const bool image = in.fmt == Rdna2Format::MIMG;
        const bool buffer = in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF;
        for (uint32_t source = 0; source < in.n_src; ++source) {
            if (in.src[source].kind == OperandKind::SGPR && (image || (buffer && source == 1)))
                continue;
            const std::string name = absent_register(state, in.src[source]);
            if (!name.empty()) absent += " " + name;
        }
        // Only a known reader: naming SCC for an opcode nobody has classified would be a guess.
        const bool reads_scc = rdna2_operand_reads_scc(in) ||
                               rdna2_reads_scc_as_data(in.fmt, in.opcode) == Rdna2Answer::Yes;
        if (reads_scc && !state.scc && absent.find(" scc") == std::string::npos) absent += " scc";
        if (!absent.empty()) cause = "no-value" + absent;
    }
    return cause.empty() ? cause : " unresolved=[" + cause + "]";
}
}   // namespace prosper::gpu
