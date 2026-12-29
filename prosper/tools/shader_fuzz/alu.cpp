// The model's arithmetic, one instruction at a time, from the "RDNA 2" ISA reference guide.
#include "model.hpp"

#include <bit>
#include <stdexcept>

namespace prosper::shader_fuzz {
namespace {
constexpr uint64_t low(uint64_t value) {
    return value & 0xffffffffu;
}

// s_bfe: offset in bits 0..4 (0..5 for 64 bits), width in 16..22.
constexpr uint64_t bit_field(uint64_t value, uint32_t control, uint32_t bits) {
    const uint32_t width = control >> 16 & 0x7fu;
    value >>= control & (bits - 1);
    return width >= 64 ? value : value & ((uint64_t{1} << width) - 1);
}

constexpr uint64_t bit_mask(uint32_t width, uint32_t offset) {
    return ((uint64_t{1} << width) - 1) << offset;
}

uint64_t whole_quads(uint64_t mask) {
    uint64_t out = 0;
    for (uint32_t quad = 0; quad < 64; quad += 4)
        if (mask >> quad & 15) out |= uint64_t{15} << quad;
    return out;
}

uint64_t reverse32(uint64_t value) {
    uint64_t out = 0;
    for (uint32_t bit = 0; bit < 32; ++bit) out |= (value >> bit & 1) << (31 - bit);
    return out;
}

bool signed_overflow(int64_t value) {
    return value != static_cast<int32_t>(value);
}

int64_t as_signed(uint64_t value) {
    return static_cast<int32_t>(static_cast<uint32_t>(value));
}

ScalarResult eval_add(Op op, uint64_t a, uint64_t b, bool scc) {
    switch (op) {
        case Op::SAddU32: return {low(a + b), a + b > 0xffffffffu};
        case Op::SAddc: return {low(a + b + scc), a + b + scc > 0xffffffffu};
        case Op::SSubU32: return {low(a - b), b > a};
        case Op::SSubb: return {low(a - b - scc), b + scc > a};
        case Op::SAddI32: return {low(a + b), signed_overflow(as_signed(a) + as_signed(b))};
        default: return {low(a - b), signed_overflow(as_signed(a) - as_signed(b))};
    }
}

// The operations whose SCC is "the result is not zero".
std::optional<uint64_t> eval_logic(Op op, uint64_t a, uint64_t b) {
    const auto shift = static_cast<uint32_t>(b);
    switch (op) {
        case Op::SNot32: return low(~a);
        case Op::SNot64: return ~a;
        case Op::SWqm32:
        case Op::SWqm64: return whole_quads(a);
        case Op::SBcnt32:
        case Op::SBcnt64: return std::popcount(a);
        case Op::SAnd32:
        case Op::SAnd64: return a & b;
        case Op::SOr32:
        case Op::SOr64: return a | b;
        case Op::SXor32:
        case Op::SXor64: return a ^ b;
        case Op::SAndn2_32: return low(a & ~b);
        case Op::SAndn2_64: return a & ~b;
        case Op::SOrn2_32: return low(a | ~b);
        case Op::SOrn2_64: return a | ~b;
        case Op::SNand32: return low(~(a & b));
        case Op::SNand64: return ~(a & b);
        case Op::SNor32: return low(~(a | b));
        case Op::SNor64: return ~(a | b);
        case Op::SXnor32: return low(~(a ^ b));
        case Op::SXnor64: return ~(a ^ b);
        case Op::SLshl32: return low(a << (shift & 31));
        case Op::SLshl64: return a << (shift & 63);
        case Op::SLshr32: return a >> (shift & 31);
        case Op::SLshr64: return a >> (shift & 63);
        case Op::SAshr32: return low(static_cast<uint64_t>(as_signed(a) >> (shift & 31)));
        case Op::SBfeU32: return bit_field(a, shift, 32);
        case Op::SBfeU64: return bit_field(a, shift, 64);
        default: return {};
    }
}
}   // namespace

ScalarResult eval_scalar(Op op, uint64_t a, uint64_t b, bool scc) {
    if (const auto logic = eval_logic(op, a, b)) return {*logic, *logic != 0};
    switch (op) {
        case Op::SMov32:
        case Op::SMov64: return {a, {}};
        case Op::SBrev32: return {reverse32(a), {}};
        case Op::SFf1_32:
        case Op::SFf1_64: return {a ? std::countr_zero(a) : 0xffffffffu, {}};
        case Op::SFlbit32:
            return {a ? std::countl_zero(static_cast<uint32_t>(a)) : 0xffffffffu, {}};
        case Op::SFlbit64: return {a ? std::countl_zero(a) : 0xffffffffu, {}};
        case Op::SAddU32:
        case Op::SSubU32:
        case Op::SAddI32:
        case Op::SSubI32:
        case Op::SAddc:
        case Op::SSubb: return eval_add(op, a, b, scc);
        case Op::SMinU32: return {a < b ? a : b, a < b};
        case Op::SMaxU32: return {a > b ? a : b, a > b};
        case Op::SCselect32:
        case Op::SCselect64: return {scc ? a : b, {}};
        case Op::SBfm32: return {low(bit_mask(a & 31, b & 31)), {}};
        case Op::SBfm64: return {bit_mask(a & 63, b & 63), {}};
        case Op::SMul: return {low(a * b), {}};
        case Op::SCmpEqU32:
        case Op::SCmpEqU64: return {0, a == b};
        case Op::SCmpLgU32:
        case Op::SCmpLgU64: return {0, a != b};
        case Op::SCmpGtU32: return {0, a > b};
        case Op::SCmpLtU32: return {0, a < b};
        case Op::SCmpLtI32: return {0, as_signed(a) < as_signed(b)};
        case Op::SBitcmp1: return {0, (a >> (b & 31) & 1) != 0};
        default: throw std::logic_error("no scalar rule for " + std::string(info(op).text));
    }
}

uint32_t eval_vector(Op op, uint32_t a, uint32_t b, uint32_t lane) {
    const uint32_t below_low = lane >= 32 ? 0xffffffffu : (1u << lane) - 1;
    const uint32_t below_high = lane < 32 ? 0 : (1u << (lane - 32)) - 1;
    switch (op) {
        case Op::VMov: return a;
        case Op::VAnd: return a & b;
        case Op::VOr: return a | b;
        case Op::VXor: return a ^ b;
        case Op::VAdd: return a + b;
        case Op::VSub: return a - b;
        case Op::VLshr: return b >> (a & 31);
        case Op::VLshl: return b << (a & 31);
        case Op::VMbcntLo: return static_cast<uint32_t>(std::popcount(a & below_low)) + b;
        case Op::VMbcntHi: return static_cast<uint32_t>(std::popcount(a & below_high)) + b;
        default: throw std::logic_error("no vector rule for " + std::string(info(op).text));
    }
}

bool eval_compare(Op op, uint32_t a, uint32_t b) {
    switch (info(op).opcode & 7u) {
        case 1: return a < b;
        case 2: return a == b;
        case 3: return a <= b;
        case 4: return a > b;
        case 5: return a != b;
        default: throw std::logic_error("no compare rule for " + std::string(info(op).text));
    }
}

}   // namespace prosper::shader_fuzz
