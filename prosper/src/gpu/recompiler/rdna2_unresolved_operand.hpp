// Names what a `mode=unresolved-operand` refusal could not resolve, on the one terminal line that is
// always recorded. The per-site [smem-reject] and [mimg-unresolved] lines need PROSPER_DBG or a
// separate search; a census reads only the terminal line (#5529).
#pragma once

#include <cstdint>
#include <string>

namespace prosper::gpu {
struct RegState;
struct Rdna2Inst;
struct SpirvCompute;

// The lowering at `pc` knows which of its inputs failed. Consumed by unresolved_operand_text for
// that pc only; it never affects admission.
void name_unresolved_operand(SpirvCompute& b, uint32_t pc, std::string cause);

// ` unresolved=[...]` for a refused instruction: the cause its lowering named, or else the source
// registers that hold no tracked value. Empty when neither is known. `state` is the register state
// at the refusal.
std::string unresolved_operand_text(const SpirvCompute& b, const RegState& state,
                                    const Rdna2Inst& in);
}   // namespace prosper::gpu
