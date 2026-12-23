// The fuzzer's program form: a flat list of RDNA2 instructions and labels, with the operand codes the
// hardware uses. Everything else (encoder, text form, reference model, generator, shrinker) works on it.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace prosper::shader_fuzz {

using Words = std::vector<uint32_t>;
constexpr uint32_t kLanes = 64;

// Operand codes, as in the ISA's SSRC/SRC tables.
constexpr uint16_t kVccLo = 106, kVccHi = 107, kM0 = 124, kExecLo = 126, kExecHi = 127;
constexpr uint16_t kLiteral = 255, kVgpr = 256;
constexpr uint16_t vgpr(uint32_t index) {
    return static_cast<uint16_t>(kVgpr + index);
}
constexpr bool is_vgpr(uint16_t code) {
    return code >= kVgpr;
}
// An inline constant, -16..64.
constexpr uint16_t inline_int(int value) {
    return static_cast<uint16_t>(value >= 0 ? 128 + value : 192 - value);
}
constexpr bool is_inline(uint16_t code) {
    return code >= 128 && code <= 208;
}
constexpr int inline_value(uint16_t code) {
    return code <= 192 ? code - 128 : 192 - code;
}

enum class Format : uint8_t {
    Label,
    Branch,   // SOPP with a label
    Sop1,
    Sop2,
    Sopc,
    Vop1,   // also v_readfirstlane, whose destination is an SGPR
    Vop2,   // two sources
    Vop2Mask,   // v_cndmask_b32_e32: reads VCC
    Vop2Carry,   // v_add_co_ci_u32_e32: reads and writes VCC
    Vop3,   // two sources
    Vop3Mask,   // v_cndmask_b32_e64: the third source is a mask
    Vopc,   // v_cmp e32: writes VCC
    Vopcx,   // v_cmpx e32: writes EXEC
    Vop3c,   // v_cmp e64: writes a pair
    Lane,   // v_readlane, v_writelane
    SdwaWord,   // v_mov_b32 of a low half into one half of the destination, the other kept
    DsWrite,   // ds_write_addtid_b32: `literal` is the byte offset
    DsRead,
    BufferWrite,   // slot `literal` of this lane in the output buffer (compute only)
    BufferRead,
};

enum class Op : uint8_t {
#define OP(id, text, format, opcode, dst, a, b) id,
#include "ops.inc"
#undef OP
    Count,
};

struct OpInfo {
    std::string_view text;
    Format format;
    uint16_t opcode;
    uint8_t dst, a, b;   // widths in words; 0 means the operand is absent
};
const OpInfo& info(Op op);

struct Inst {
    Op op = Op::Label;
    uint16_t dst = 0, a = 0, b = 0, c = 0;
    uint32_t literal = 0;   // for the one operand with code kLiteral, or an offset/slot
    int label = 0;
    bool operator==(const Inst&) const = default;
};
using Program = std::vector<Inst>;

bool writes_exec(const Inst& inst);

// Program text in the spelling of LLVM's AMDGPU assembler, one instruction a line. `parse` reads it
// back (comments start with ';' or '//') and names the first line it cannot read.
std::string to_text(const Inst& inst);
std::string to_text(const Program& program);
std::optional<Program> parse(std::string_view text, std::string& error);

// Machine words. A branch to a label the program does not have yields nullopt.
std::optional<Words> encode(const Program& program);

}   // namespace prosper::shader_fuzz
