// ds_subword.hpp -- LDS loads and stores of 8 and 16 bits.
#pragma once

namespace prosper::gpu {
struct Rdna2Inst;
struct RegState;
struct SpirvCompute;
}   // namespace prosper::gpu

namespace prosper::gpu::ir {

// Whether `in` is one: ds_{read,write}_{b8,b16,i8,u8,i16,u16} and their D16 forms, not of the GDS.
bool ds_is_subword(const Rdna2Inst& in);

// LDS is an array of dwords here. A store replaces its bits with two atomics, so that lanes which
// write different parts of one dword at a time keep each other's. A D16 load keeps the other half
// of its destination. CONFIDENCE: HIGH (ISA 70648 12.13); MED for a 16-bit address that is odd,
// which is taken as the even one below it.
void emit_ds_subword(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok);

}   // namespace prosper::gpu::ir
