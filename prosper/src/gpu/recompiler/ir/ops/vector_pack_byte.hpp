// V_CVT_PK_U8_F32: a rounded, saturated byte placed into one byte of a word.
#pragma once
#include "gpu/recompiler/ir/ops/vector_ternary_integer.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include <cstdint>
#include <span>
namespace prosper::gpu::ir {
std::span<const TernaryIntegerDef> vector_pack_byte_defs();
const TernaryIntegerDef* find_vector_pack_byte_op(Rdna2Format fmt, uint32_t opcode);
}   // namespace prosper::gpu::ir
