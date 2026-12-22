// vector_relative.hpp — V_MOVRELS_B32 and V_MOVRELD_B32 (AMD 70648 6.6): M0 is an unsigned offset
// added to a VGPR number.
//
// SPIR-V has no register file to index, so the value is a select per register the offset can name.
// Which registers those are, an M0 that is not tracked, and EXEC stay in lower/.
#pragma once

#include "gpu/recompiler/ir/builder.hpp"

#include <cstdint>
#include <span>

namespace prosper::gpu {
struct SpirvCompute;
}

namespace prosper::gpu::ir {

struct RelativeWord {
    uint32_t offset;   // register number minus the encoded base
    uint32_t id;       // its SPIR-V value
};
// D = the word whose offset is M0, or zero when none is. `words` and `offsets` run in parallel.
Value movrels_b32(Builder& ir, Value m0, std::span<const uint32_t> offsets,
                  std::span<const Value> words);
// The new value of the register `offset` above VDST: S0 if M0 names it, else its old value.
Value movreld_b32(Builder& ir, Value m0, uint32_t offset, Value source, Value old);

uint32_t emit_movrels_b32(SpirvCompute& b, uint32_t m0, std::span<const RelativeWord> words);
uint32_t emit_movreld_b32(SpirvCompute& b, uint32_t m0, uint32_t offset, uint32_t source,
                          uint32_t old);

}   // namespace prosper::gpu::ir
