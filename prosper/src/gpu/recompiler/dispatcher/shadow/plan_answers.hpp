// plan_answers.hpp -- the plan's own facts, asked the questions the validity analysis answers.
#pragma once

#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/ir/analysis/steps.hpp"

#include <cstddef>
#include <cstdint>

namespace prosper::gpu::dispatcher::shadow {

// The part of the plan an answer comes from. AGENTS.md has the question behind each.
enum class FactField : uint8_t {
    ScalarWord,   // BlockTags::scalar_words without missing_scalars
    MaskPair,   // mask_pairs, mask_words
    AmbiguousPair,   // ambiguous_pairs, ambiguous_words: any read is refused
    EntryM0,   // EntryM0Tokens
    Scc,   // scalar_scc without a missing SCC
    VectorWord,   // missing_vectors, hard_vectors, exec_vectors
    VccScalarWrite,   // PcValidity's four VCC proofs
    SccBranch,   // PcValidity::scc_branch
    WritelaneData,   // PcValidity::scalar_data_writelane
    MaskRead,   // the pcs whose mask operand is proved live
};
inline constexpr size_t kFactFields = 10;
const char* fact_field_name(FactField field);

struct PlanAnswer {
    FactField field = FactField::ScalarWord;
    ir::analysis::Validity validity = ir::analysis::Validity::Hard;
    // Defined after all for a reader whose lanes the EXEC of the block entry enables.
    bool defined_in_entry_exec = false;
    // load_state hands the word on with a placeholder mark: a reader passes the mark to its result
    // instead of finding no value.
    bool marked = false;
};

// False where the plan computed nothing (a vertex stage, or a block it never reached).
bool plan_knows_block(const DispatchPlan& plan, uint32_t block);
// What `read` finds of the values held at the entry of `block`.
PlanAnswer plan_answer(const DispatchPlan& plan, uint32_t wave_size, uint32_t block,
                       const ir::analysis::WordRead& read);

}   // namespace prosper::gpu::dispatcher::shadow
