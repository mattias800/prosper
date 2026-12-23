// scalar_alu_lowering.hpp — emit_alu's entry points for the scalar ALU formats (ADR 0012).
//
// Each lowers one decoded SOP1/SOP2/SOPC/SOPK instruction into `b`, updating `rs`, with emit_alu's
// contract: the return value is what emit_alu returns, and `ok` is cleared when the instruction is
// an ALU op this stage cannot express.
#pragma once

#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu::ir {

bool lower_sop1(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok, bool allow_wave);
// An addition that only moves the program's own address towards a table behind the program. The load
// of that table is folded by pc (detect_pcrel_tables) and s_getpc_b64 left no value to add to, so the
// sum and its carry have none either. True when `in` was one.
bool drop_program_address(RegState& rs, const Rdna2Inst& in);
bool lower_sop2(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok, bool allow_wave);
bool lower_sopc(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok, bool allow_wave);
bool lower_sopk(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok, bool allow_wave);

} // namespace prosper::gpu::ir
