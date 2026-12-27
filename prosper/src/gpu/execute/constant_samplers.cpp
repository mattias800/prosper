#include "gpu/execute/constant_samplers.hpp"

#include <optional>
#include <unordered_set>

#include "gpu/execute/scalar_alu_fold.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/sopp_cfg.hpp"
#include "gpu/resources/shader_resources.hpp"

namespace prosper::gpu {

namespace {

constexpr int kSgprs = 106;
using Words = std::array<std::optional<uint32_t>, kSgprs>;

std::optional<uint32_t> constant(const Rdna2Inst& in, const Operand& operand, const Words& words) {
    switch (operand.kind) {
        case OperandKind::InlineInt: return static_cast<uint32_t>(operand.value);
        case OperandKind::Literal: return in.literal;
        case OperandKind::SGPR:
            if (operand.value < 0 || operand.value >= kSgprs) return std::nullopt;
            return words[static_cast<size_t>(operand.value)];
        default: return std::nullopt;
    }
}

// The word `in` puts in its first destination, when the code alone says which.
std::optional<uint32_t> result(const Rdna2Inst& in, const Words& words) {
    if (in.fmt == Rdna2Format::SOPK && in.opcode == 0u)   // s_movk_i32
        return static_cast<uint32_t>(static_cast<int32_t>(in.simm16));
    if (in.fmt == Rdna2Format::SOP1 &&
        (in.opcode == kSop1OpcodeMovB32 || in.opcode == kSop1OpcodeMovB64))
        return constant(in, in.src[0], words);
    if (in.fmt != Rdna2Format::SOP2) return std::nullopt;
    const auto a = constant(in, in.src[0], words);
    const auto b = constant(in, in.src[1], words);
    if (!a || !b) return std::nullopt;
    const auto folded = fold_sop2_b32(in.opcode, *a, *b, -1);
    return folded ? std::optional(folded->value) : std::nullopt;
}

// The high word of an S_MOV_B64 from a constant: a literal is zero-extended, an integer sign-extended.
std::optional<uint32_t> high_result(const Rdna2Inst& in) {
    if (in.fmt != Rdna2Format::SOP1 || in.opcode != kSop1OpcodeMovB64) return std::nullopt;
    if (in.src[0].kind == OperandKind::Literal) return 0u;
    if (in.src[0].kind == OperandKind::InlineInt) return in.src[0].value < 0 ? ~0u : 0u;
    return std::nullopt;
}

void step(const Rdna2Inst& in, Words& words) {
    if (rdna2_escapes_decoded_effects(in)) {
        words.fill(std::nullopt);
        return;
    }
    const auto low = result(in, words);
    const auto high = high_result(in);
    const auto clear = [&](int base, uint32_t width) {
        for (int reg = base; reg < base + static_cast<int>(width); ++reg)
            if (reg >= 0 && reg < kSgprs) words[static_cast<size_t>(reg)].reset();
    };
    for_each_scalar_write(in, clear);
    if (rdna2_lane_read_writes_sgpr(in)) clear(in.dst.value, 1);
    if (in.dst.kind != OperandKind::SGPR || in.dst.value < 0) return;
    const auto dst = static_cast<size_t>(in.dst.value);
    if (dst < kSgprs) words[dst] = low;
    if (high && dst + 1u < kSgprs) words[dst + 1u] = high;
}

}   // namespace

std::vector<ConstantSampler> constant_samplers(const std::vector<Rdna2Inst>& program) {
    std::vector<ConstantSampler> found;
    if (program.empty() || has_indirect_control_flow(program)) return found;
    std::unordered_set<int64_t> labels;
    for (const Rdna2Inst& in : program) {
        if (!sopp_is_branch(in)) continue;
        const int64_t target = sopp_branch_target(in);
        // Blocks behind the first S_ENDPGM are not in `program`, and may jump back into it.
        if (target < 0 || target > program.back().pc) return found;
        labels.insert(target);
    }
    Words words{};
    for (const Rdna2Inst& in : program) {
        if (labels.contains(in.pc)) words.fill(std::nullopt);
        if (rdna2_mimg_reads_sampler(in)) {
            const int base = in.src[2].value;
            ConstantSampler sampler{in.pc, {}};
            bool all = base >= 0 && base + 4 <= kSgprs;
            for (int k = 0; all && k < 4; ++k) {
                const auto& word = words[static_cast<size_t>(base) + static_cast<size_t>(k)];
                all = word.has_value() || (k == 3 && !sampler_reads_border(sampler.words[0]));
                sampler.words[static_cast<size_t>(k)] = word.value_or(0u);
            }
            if (all) found.push_back(sampler);
        }
        if (sopp_is_branch(in))
            words.fill(std::nullopt);
        else
            step(in, words);
    }
    return found;
}

}   // namespace prosper::gpu
