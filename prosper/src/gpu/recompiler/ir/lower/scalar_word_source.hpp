// scalar_word_source.hpp -- one 32-bit word of a scalar source, as data (#2420).
#pragma once

#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <cstdint>
#include <optional>

namespace prosper::gpu::ir {

// The word `offset` registers above `source`: the number the register holds or, when it is a half
// of a live wave mask, that half's exact ballot word. operand_bits forms the ballot only where the
// host subgroup is the guest wave, and clears `ok` elsewhere. nullopt: the register is neither, so
// the caller must refuse rather than read a zero.
std::optional<uint32_t> scalar_source_word(SpirvCompute& b, RegState& rs, const Rdna2Inst& in,
                                           const Operand& source, int offset, bool& ok);

}   // namespace prosper::gpu::ir
