// SOP2 opcodes, results and SCC rules: AMD RDNA 2 ISA guide (70648), section 12.1.
#include "gpu/execute/scalar_alu_fold.hpp"

#include "gpu/recompiler/rdna2_decode.hpp"

#include <algorithm>

namespace prosper::gpu {

namespace {

FoldedScalar nonzero(uint32_t value) {
    return {value, value != 0 ? 1 : 0};
}
FoldedScalar carried(uint64_t sum) {
    return {static_cast<uint32_t>(sum), sum >> 32u ? 1 : 0};
}
uint32_t low_bits(uint32_t width) {
    return width >= 32u ? ~0u : (1u << width) - 1u;
}

// S_BFE: `field` = offset in bits 4:0, width in bits 22:16.
uint32_t bit_field(uint32_t word, uint32_t field, bool is_signed) {
    const uint32_t width = (field >> 16u) & 0x7fu;
    // A signed field that reaches past bit 31 goes on with copies of it.
    const uint32_t shifted =
        is_signed ? static_cast<uint32_t>(static_cast<int32_t>(word) >> (field & 31u))
                  : word >> (field & 31u);
    const uint32_t bits = shifted & low_bits(width);
    const bool negative = is_signed && width != 0u && width < 32u && ((bits >> (width - 1u)) & 1u);
    return negative ? bits | ~low_bits(width) : bits;
}

}   // namespace

std::optional<FoldedScalar> fold_sop2_b32(uint32_t opcode, uint32_t a, uint32_t b, int scc) {
    const auto sa = static_cast<int32_t>(a);
    const auto sb = static_cast<int32_t>(b);
    switch (opcode) {
        case kSop2OpcodeAddU32: return carried(uint64_t{a} + b);
        case 0x01: return FoldedScalar{a - b, a < b ? 1 : 0};   // s_sub_u32
        case kSop2OpcodeAddI32: {
            const uint32_t r = a + b;
            return FoldedScalar{r, static_cast<int>((~(a ^ b) & (a ^ r)) >> 31u)};
        }
        case 0x03: {   // s_sub_i32
            const uint32_t r = a - b;
            return FoldedScalar{r, static_cast<int>(((a ^ b) & (a ^ r)) >> 31u)};
        }
        case kSop2OpcodeAddcU32:
            if (scc < 0) return std::nullopt;
            return carried(uint64_t{a} + b + static_cast<uint32_t>(scc));
        case 0x05: {   // s_subb_u32
            if (scc < 0) return std::nullopt;
            const uint64_t taken = uint64_t{b} + static_cast<uint32_t>(scc);
            return FoldedScalar{static_cast<uint32_t>(a - taken), taken > a ? 1 : 0};
        }
        case 0x06: return FoldedScalar{sa < sb ? a : b, sa < sb ? 1 : 0};   // s_min_i32
        case 0x07: return FoldedScalar{std::min(a, b), a < b ? 1 : 0};      // s_min_u32
        case 0x08: return FoldedScalar{sa > sb ? a : b, sa > sb ? 1 : 0};   // s_max_i32
        case 0x09: return FoldedScalar{std::max(a, b), a > b ? 1 : 0};      // s_max_u32
        case kSop2OpcodeCselectB32:
            if (scc < 0) return std::nullopt;
            return FoldedScalar{scc ? a : b, scc};
        case kSop2OpcodeAndB32: return nonzero(a & b);
        case kSop2OpcodeOrB32: return nonzero(a | b);
        case kSop2OpcodeXorB32: return nonzero(a ^ b);
        case kSop2OpcodeAndn2B32: return nonzero(a & ~b);
        case kSop2OpcodeOrn2B32: return nonzero(a | ~b);
        case kSop2OpcodeNandB32: return nonzero(~(a & b));
        case kSop2OpcodeNorB32: return nonzero(~(a | b));
        case kSop2OpcodeXnorB32: return nonzero(~(a ^ b));
        case 0x1e: return nonzero(a << (b & 31u));   // s_lshl_b32
        case 0x20: return nonzero(a >> (b & 31u));   // s_lshr_b32
        case 0x22: return nonzero(static_cast<uint32_t>(sa >> (b & 31u)));   // s_ashr_i32
        case kSop2OpcodeBfmB32: return FoldedScalar{low_bits(a & 31u) << (b & 31u), scc};
        case 0x26: return FoldedScalar{a * b, scc};   // s_mul_i32
        case 0x27: return nonzero(bit_field(a, b, false));   // s_bfe_u32
        case 0x28: return nonzero(bit_field(a, b, true));    // s_bfe_i32
        case 0x2c: {   // s_absdiff_i32: the difference wraps before its sign is read
            const uint32_t difference = a - b;
            return nonzero(difference >> 31u ? 0u - difference : difference);
        }
        case 0x2e:
        case 0x2f:
        case 0x30:
        case 0x31:   // s_lshl{1,2,3,4}_add_u32
            return carried((uint64_t{a} << (opcode - 0x2du)) + b);
        case kSop2OpcodePackLlB32B16: return FoldedScalar{(a & 0xffffu) | (b << 16u), scc};
        case 0x33: return FoldedScalar{(a & 0xffffu) | (b & 0xffff0000u), scc};   // s_pack_lh
        case 0x34: return FoldedScalar{(a >> 16u) | (b & 0xffff0000u), scc};      // s_pack_hh
        case 0x35: return FoldedScalar{static_cast<uint32_t>((uint64_t{a} * b) >> 32u), scc};
        case 0x36:   // s_mul_hi_i32 (0x35 is the unsigned one)
            return FoldedScalar{
                static_cast<uint32_t>(static_cast<uint64_t>(int64_t{sa} * sb) >> 32u), scc};
        default: return std::nullopt;
    }
}

std::optional<bool> fold_s_cmpk(uint32_t opcode, uint32_t value, int32_t simm16) {
    const auto compare = [](uint32_t which, auto a, auto b) -> std::optional<bool> {
        switch (which) {
            case 0: return a == b;
            case 1: return a != b;
            case 2: return a > b;
            case 3: return a >= b;
            case 4: return a < b;
            case 5: return a <= b;
            default: return std::nullopt;
        }
    };
    constexpr uint32_t kFirstUnsigned = kSopkOpcodeCmpkFirst + 6;
    if (opcode < kSopkOpcodeCmpkFirst || opcode > kSopkOpcodeCmpkLast) return std::nullopt;
    if (opcode < kFirstUnsigned)
        return compare(opcode - kSopkOpcodeCmpkFirst, static_cast<int32_t>(value), simm16);
    return compare(opcode - kFirstUnsigned, value, static_cast<uint32_t>(simm16) & 0xffffu);
}

}   // namespace prosper::gpu
