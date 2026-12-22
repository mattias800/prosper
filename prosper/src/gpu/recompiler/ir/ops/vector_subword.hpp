// vector_subword.hpp — which byte or half of a register a VALU source reads, and how a sub-dword
// result merges into the old VDST. One definition for every encoding that names one: SDWA
// SRC_SEL/DST_SEL (AMD 70648 13.3.7), VOP3 and VOP3P OPSEL (13.3.4, 13.3.6), and the 16-bit VALU
// rule that a plain half result preserves the other half of VDST.
//
// Which field an instruction names, whether an inline constant replaces the register, and which
// destinations preserve or pad stay in lower/.
#pragma once

#include "gpu/recompiler/ir/builder.hpp"
#include "gpu/recompiler/ir/ir.hpp"

#include <cstdint>
#include <functional>

namespace prosper::gpu {
struct SpirvCompute;
}

namespace prosper::gpu::ir {

struct SubwordField {
    uint32_t offset, width;   // bits
};
// The field an SDWA select names: 0-3 BYTE_0..BYTE_3, 4 WORD_0, 5 WORD_1. 6 is DWORD, which is no
// field; ask only below it.
constexpr SubwordField sdwa_field(uint32_t sel) {
    return sel <= 3u ? SubwordField{8u * sel, 8u} : SubwordField{16u * (sel - 4u), 16u};
}
constexpr SubwordField half_field(bool high) {
    return {high ? 16u : 0u, 16u};
}

// The field as a zero- or sign-extended dword.
Value extract_field(Builder& ir, const std::function<Value()>& raw, SubwordField field,
                    bool sign_extend);
// One half, zero-extended. The same value as extract_field(half_field(high)), spelled with a shift
// and a mask as its callers' modules always were.
Value select_half(Builder& ir, Value raw, bool high);
// `half` (already 16 bits) written to one half of `old`; the other half is preserved.
Value place_half(Builder& ir, Value old, const std::function<Value()>& half, bool high);
// The low bits of `result` written to `field`: the rest of the dword is `old`, or zero without it
// (SDWA UNUSED_PRESERVE and UNUSED_PAD).
Value place_field(Builder& ir, Value old, Value result, SubwordField field, bool preserve);

using SubwordReader = std::function<uint32_t()>;
uint32_t emit_extract_field(SpirvCompute& b, uint32_t raw, SubwordField field, bool sign_extend);
// The reader is called where the old nested expression evaluated its operand.
uint32_t emit_extract_field(SpirvCompute& b, const SubwordReader& raw, SubwordField field,
                            bool sign_extend);
uint32_t emit_select_half(SpirvCompute& b, uint32_t raw, bool high);
uint32_t emit_place_half(SpirvCompute& b, uint32_t old, uint32_t half, bool high);
uint32_t emit_place_half(SpirvCompute& b, uint32_t old, const SubwordReader& half, bool high);
uint32_t emit_place_field(SpirvCompute& b, uint32_t old, uint32_t result, SubwordField field,
                          bool preserve);

}   // namespace prosper::gpu::ir
