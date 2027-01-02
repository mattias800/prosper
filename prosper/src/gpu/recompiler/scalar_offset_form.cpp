#include "gpu/recompiler/scalar_offset_form.hpp"
#include "gpu/recompiler/rdna2_cfg_branch_helpers.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <algorithm>
#include <bit>
#include <numeric>
#include <iterator>
#include <optional>

namespace prosper::gpu {
namespace {
constexpr uint32_t kMulI32 = 0x26, kLshlB32 = 0x1e, kAndB32 = 0x0e, kLshl1AddU32 = 0x2e,
                   kLshl4AddU32 = 0x31;   // SOP2
constexpr uint32_t kAddkI32 = 0x0f, kMulkI32 = 0x10;   // SOPK

// Where a basic block may begin, in order.
std::vector<uint32_t> block_pcs(std::span<const Rdna2Inst> ins) {
    std::vector<uint32_t> pcs;
    for (const Rdna2Inst& in : ins)
        if (in.fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(in.opcode)) {
            pcs.push_back(in.pc + in.len_dwords);
            pcs.push_back(branch_target(in));
        }
    std::ranges::sort(pcs);
    return pcs;
}

// The offset register of a scalar load of four or eight dwords, or -1.
int load_offset_register(const Rdna2Inst& in) {
    if (in.fmt != Rdna2Format::SMEM ||
        (in.opcode != 0x02 && in.opcode != 0x03 && in.opcode != 0x0a && in.opcode != 0x0b) ||
        (in.src[1].kind != OperandKind::SGPR && in.src[1].kind != OperandKind::Special))
        return -1;
    return in.src[1].value;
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
        const int zeros =
            std::max(std::countr_zero(mask), std::countr_zero(of.multiple | of.constant));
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
        if (in.opcode == kSop2OpcodeAddI32 || in.opcode == kSop2OpcodeAddU32) return sum(a, b);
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
    const std::vector<uint32_t> blocks = block_pcs(ins);
    const auto after = std::ranges::upper_bound(blocks, ins[at].pc);
    size_t first = at;
    while (first && (after == blocks.begin() || ins[first - 1].pc >= *std::prev(after))) --first;
    return Search{ins, first, wave32}.reg(reg, at, 0);
}

ScalarLoadOffsets::ScalarLoadOffsets(std::span<const Rdna2Inst> ins) {
    const std::vector<uint32_t> blocks = block_pcs(ins);
    auto next = blocks.begin();
    size_t first = 0;
    for (size_t at = 0; at < ins.size(); ++at) {
        for (; next != blocks.end() && *next <= ins[at].pc; ++next) first = at;
        const int reg = load_offset_register(ins[at]);
        if (reg < 0) continue;
        const Load load{static_cast<uint32_t>(at),
                        {Search{ins, first, false}.reg(reg, at, 0),
                         Search{ins, first, true}.reg(reg, at, 0)}};
        if (load.forms != decltype(load.forms){}) loads_.push_back(load);
    }
}

ScalarOffsetForm ScalarLoadOffsets::at(size_t instruction, bool wave32) const {
    const auto load = std::ranges::lower_bound(loads_, instruction, {}, &Load::instruction);
    return load != loads_.end() && load->instruction == instruction ? load->forms[wave32 ? 1 : 0]
                                                                    : ScalarOffsetForm{};
}
}   // namespace prosper::gpu
