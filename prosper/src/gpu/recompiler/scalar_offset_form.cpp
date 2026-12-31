#include "gpu/recompiler/scalar_offset_form.hpp"
#include "gpu/recompiler/rdna2_cfg_branch_helpers.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <algorithm>
#include <bit>
#include <numeric>
#include <optional>

namespace prosper::gpu {
namespace {
constexpr uint32_t kMulI32 = 0x26, kLshlB32 = 0x1e, kAndB32 = 0x0e, kLshl1AddU32 = 0x2e,
                   kLshl4AddU32 = 0x31;   // SOP2
constexpr uint32_t kAddkI32 = 0x0f, kMulkI32 = 0x10;   // SOPK

size_t block_start(std::span<const Rdna2Inst> ins, size_t at) {
    uint32_t first_pc = 0;
    for (const Rdna2Inst& in : ins)
        if (in.fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(in.opcode)) {
            const uint32_t next = in.pc + in.len_dwords, target = branch_target(in);
            if (target <= ins[at].pc) first_pc = std::max(first_pc, target);
            if (next <= ins[at].pc) first_pc = std::max(first_pc, next);
        }
    while (at && ins[at - 1].pc >= first_pc) --at;
    return at;
}

// Whether `in` writes VCC's word `number` as a mask. A wave of 32 has a mask in one word.
bool writes_vcc_word(const Rdna2Inst& in, int number, bool wave32) {
    if ((number != 106 && number != 107) || !writes_vcc_as_mask(in)) return false;
    return !wave32 || number == (in.fmt == Rdna2Format::VOPC ? in.dst.value : 106);
}

struct Search {
    std::span<const Rdna2Inst> ins;
    size_t first;
    bool wave32;

    ScalarOffsetForm operand(const Rdna2Inst& in, const Operand& source, size_t at,
                             int depth) const {
        if (source.kind == OperandKind::InlineInt) return {0, static_cast<uint32_t>(source.value)};
        if (source.kind == OperandKind::Literal) return {0, in.literal};
        if (source.kind != OperandKind::SGPR && source.kind != OperandKind::Special) return {};
        return reg(source.value, at, depth + 1);
    }

    static ScalarOffsetForm scaled(const ScalarOffsetForm& of, uint32_t by) {
        // A negative factor counts down in steps of its magnitude.
        const uint64_t multiple = uint64_t{of.multiple} * std::min(by, 0u - by);
        if (multiple > UINT32_MAX) return {};   // it wraps, and may divide nothing
        return {static_cast<uint32_t>(multiple), of.constant * by};
    }

    static ScalarOffsetForm sum(const ScalarOffsetForm& a, const ScalarOffsetForm& b) {
        return {std::gcd(a.multiple, b.multiple), a.constant + b.constant};
    }

    // Whichever bits the mask keeps: those that were zero stay zero.
    static ScalarOffsetForm masked(const ScalarOffsetForm& of, uint32_t mask) {
        if (of.multiple == 0) return {0, of.constant & mask};
        const int zeros = std::max(std::countr_zero(mask),
                                   std::countr_zero(of.multiple | of.constant));
        return zeros >= 32 ? ScalarOffsetForm{0, 0} : ScalarOffsetForm{1u << zeros, 0};
    }

    // CONFIDENCE: HIGH -- all of these are arithmetic modulo 2^32, and so is the form.
    ScalarOffsetForm written(const Rdna2Inst& in, size_t at, int depth) const {
        if (in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB32)
            return operand(in, in.src[0], at, depth);
        if (in.fmt == Rdna2Format::SOPK) {
            const auto by = static_cast<uint32_t>(static_cast<int16_t>(in.words[0] & 0xffffu));
            const auto old = reg(in.dst.value, at, depth + 1);
            if (in.opcode == kAddkI32) return {old.multiple, old.constant + by};
            return in.opcode == kMulkI32 ? scaled(old, by) : ScalarOffsetForm{};
        }
        if (in.fmt != Rdna2Format::SOP2) return {};
        const auto a = operand(in, in.src[0], at, depth), b = operand(in, in.src[1], at, depth);
        if (in.opcode == kSop2OpcodeAddI32 || in.opcode == kSop2OpcodeAddU32)
            return sum(a, b);
        if (in.opcode >= kLshl1AddU32 && in.opcode <= kLshl4AddU32)
            return sum(scaled(a, 2u << (in.opcode - kLshl1AddU32)), b);
        if (in.opcode == kAndB32 && b.multiple == 0) return masked(a, b.constant);
        if (in.opcode == kAndB32 && a.multiple == 0) return masked(b, a.constant);
        if (in.opcode == kMulI32 && b.multiple == 0) return scaled(a, b.constant);
        if (in.opcode == kMulI32 && a.multiple == 0) return scaled(b, a.constant);
        if (in.opcode == kLshlB32 && b.multiple == 0) return scaled(a, 1u << (b.constant & 31u));
        return {};
    }

    ScalarOffsetForm reg(int number, size_t at, int depth) const {
        constexpr int kDepth = 8;
        while (depth <= kDepth && at-- > first) {
            bool writes = writes_vcc_word(ins[at], number, wave32);
            bool whole = false;
            for_each_scalar_write(
                ins[at],
                [&](int base, uint32_t width) {
                    writes |= number >= base && number < base + static_cast<int>(width);
                    whole |= number == base && width == 1;
                },
                wave32);
            if (writes) return whole ? written(ins[at], at, depth) : ScalarOffsetForm{};
        }
        return {};
    }
};
}   // namespace

ScalarOffsetForm scalar_offset_form(std::span<const Rdna2Inst> ins, size_t at, int reg,
                                    bool wave32) {
    return Search{ins, block_start(ins, at), wave32}.reg(reg, at, 0);
}
}   // namespace prosper::gpu
