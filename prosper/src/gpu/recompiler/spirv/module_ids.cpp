// module_ids.cpp -- the check that a finished module names only ids that exist. Operand positions
// are the SPIR-V core grammar's.
#include "gpu/recompiler/spirv/module_ids.hpp"

#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu {
namespace {

// The words of one instruction that hold ids: [1, first_literal) and [ids_resume, count).
struct IdWords {
    uint32_t first_literal = UINT32_MAX;
    uint32_t ids_resume = UINT32_MAX;
};

// Operands after the entry point's name are ids; the name ends in the word with a zero last byte.
uint32_t after_string(const uint32_t* words, uint32_t from, uint32_t count) {
    while (from < count && (words[from] >> 24) != 0) ++from;
    return from + 1;
}

IdWords id_words(uint32_t opcode, const uint32_t* words, uint32_t count) {
    constexpr uint32_t kGroupArithmeticFirst = 349, kGroupArithmeticLast = 364;
    if (opcode >= kGroupArithmeticFirst && opcode <= kGroupArithmeticLast) return {4, 5};
    switch (opcode) {
        case Op_EntryPoint: return {1, after_string(words, 3, count)};
        case Op_TypeInt:
        case Op_TypeFloat:
        case Op_ExtInstImport:
        case Op_ExecutionMode:
        case Op_Decorate:
        case Op_MemberDecorate:
        case Op_SelectionMerge: return {2};
        case Op_TypeVector:
        case Op_TypeImage:
        case Op_Constant:
        case Op_Store:
        case Op_LoopMerge: return {3};
        case Op_TypePointer: return {2, 3};
        case Op_Function:
        case Op_Variable: return {3, 4};
        case Op_Load:
        case Op_CompositeExtract:
        case Op_BranchConditional:
        case 68 /*OpArrayLength*/: return {4};
        case 79 /*OpVectorShuffle*/:
        case 82 /*OpCompositeInsert*/: return {5};
        case 342 /*OpGroupNonUniformBallotBitCount*/:
        case Op_ExtInst:
        case Op_ImageWrite: return {4, 5};
        case Op_ImageSampleImplicitLod:
        case Op_ImageSampleExplicitLod:
        case Op_ImageFetch:
        case Op_ImageRead: return {5, 6};
        case Op_ImageSampleDrefImplicitLod:
        case Op_ImageSampleDrefExplicitLod:
        case Op_ImageGather:
        case 97 /*OpImageDrefGather*/: return {6, 7};
        default: return {};
    }
}

// OpSwitch alternates a one-word literal with a label after its selector and default label.
bool is_switch_literal(uint32_t opcode, uint32_t word) {
    return opcode == Op_Switch && word >= 3 && word % 2 == 1;
}

}   // namespace

std::optional<ZeroIdOperand> find_zero_id_operand(const std::vector<uint32_t>& section) {
    for (size_t at = 0; at < section.size();) {
        const uint32_t* words = section.data() + at;
        const uint32_t opcode = words[0] & 0xffffu, count = words[0] >> 16;
        if (!count || at + count > section.size()) return ZeroIdOperand{opcode, 0, at};
        for (uint32_t word = 1; word < count; ++word) {
            if (words[word]) continue;   // most words are not zero, so the opcode is not looked up
            const IdWords ids = id_words(opcode, words, count);
            const bool literal = word >= ids.first_literal && word < ids.ids_resume;
            if (!literal && !is_switch_literal(opcode, word))
                return ZeroIdOperand{opcode, word, at};
        }
        at += count;
    }
    return std::nullopt;
}

std::optional<size_t> find_stray_merge(const std::vector<uint32_t>& section) {
    std::optional<size_t> merge;
    for (size_t at = 0; at < section.size() && section[at] >> 16;) {
        const uint32_t opcode = section[at] & 0xffffu;
        if (merge && opcode != Op_Branch && opcode != Op_BranchConditional && opcode != Op_Switch)
            break;
        merge.reset();
        if (opcode == Op_SelectionMerge || opcode == Op_LoopMerge) merge = at;
        at += section[at] >> 16;
    }
    return merge;
}

// Refuses the module by name when an instruction uses an id that was never made.
bool SpirvCompute::refuse_zero_id_operand() {
    if (const auto merge = find_stray_merge(code)) {
        log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                 "mode=emitted-stray-merge reason=emitted-stray-merge pc=-1 at=%zu",
                                 *merge);
        return true;
    }
    for (const auto* section : {&extimp, &entry, &exec, &deco, &types, &code}) {
        const auto zero = find_zero_id_operand(*section);
        if (!zero) continue;
        // The last guest instruction given to emit_alu before this code. Code that a packet or the
        // dispatcher adds itself has no mark, and a declaration belongs to no instruction (-1).
        int64_t pc = -1;
        if (section == &code)
            for (const auto& [offset, mark] : guest_pc_marks) {
                if (function_var_insert + offset > zero->at) break;
                pc = mark;
            }
        log_recompile_diagnostic(
            diagnostic, "recompile-reject", "terminal",
            "mode=emitted-zero-id reason=emitted-zero-id pc=%lld spirv-op=%u operand=%u",
            static_cast<long long>(pc), zero->opcode, zero->operand);
        return true;
    }
    return false;
}

}   // namespace prosper::gpu
