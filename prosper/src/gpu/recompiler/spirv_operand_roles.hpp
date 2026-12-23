// spirv_operand_roles.hpp -- which words of a SPIR-V instruction are ids, and which ones are atomics.
#pragma once
#include <cstdint>

namespace prosper::gpu {
// Word `i` of an instruction `op`: an id, and no literal, result type or result.
bool spirv_is_id_operand(uint32_t op, uint32_t i);
bool spirv_op_is_atomic(uint32_t op);
}   // namespace prosper::gpu
