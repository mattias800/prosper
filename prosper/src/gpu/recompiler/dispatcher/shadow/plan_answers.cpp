// plan_answers.cpp -- see plan_answers.hpp. Each rule repeats what load_state and emit_alu make of
// the field, not what its name suggests.
#include "gpu/recompiler/dispatcher/shadow/plan_answers.hpp"

namespace prosper::gpu::dispatcher::shadow {

using namespace ir::analysis;

namespace {

struct BlockView {
    const BlockTags& tags;
    const EntryValidity& entry;
    bool tracks_exec_vectors = false;
};

bool in_pair(const std::set<int>& bases, int reg) {
    return bases.contains(reg) || bases.contains(reg - 1);
}

PlanAnswer vector_answer(const BlockView& view, int reg, bool every_lane) {
    if (!view.entry.missing_vectors.contains(reg))
        return {FactField::VectorWord, Validity::Defined};
    return {FactField::VectorWord,
            view.entry.hard_vectors.contains(reg) ? Validity::Hard : Validity::Arbitrary,
            !every_lane && view.tracks_exec_vectors && view.entry.exec_vectors.contains(reg), true};
}

// load_state erases a word that is not a scalar word and re-establishes an M0 token over one a
// save may have reached; Wave64 trusts a scalar word over the token.
PlanAnswer dword_answer(const DispatchPlan& plan, uint32_t wave_size, uint32_t block,
                        const BlockView& view, int reg) {
    const bool scalar = view.tags.scalar_words.contains(reg);
    const auto& tokens = plan.entry_m0;
    if (block < tokens.in.size() && tokens.in[block].contains(reg) && !(wave_size == 64 && scalar))
        return {FactField::EntryM0, Validity::Hard};
    const bool ambiguous =
        view.tags.ambiguous_words.contains(reg) || in_pair(view.tags.ambiguous_pairs, reg);
    // Wave64 allows a scalar word written since the two domains met.
    if (ambiguous && !(wave_size == 64 && scalar))
        return {FactField::AmbiguousPair, Validity::Hard};
    if (wave_size == 32 &&
        (view.tags.mask_words.contains(reg) || in_pair(view.tags.mask_pairs, reg)))
        return {FactField::MaskPair, Validity::Defined};
    if (scalar) {
        const bool relayed = view.entry.missing_scalars.contains(reg);
        return {FactField::ScalarWord, relayed ? Validity::Hard : Validity::Defined, false,
                relayed};
    }
    return {in_pair(view.tags.mask_pairs, reg) ? FactField::MaskPair : FactField::ScalarWord,
            Validity::Hard};
}

}   // namespace

const char* fact_field_name(FactField field) {
    switch (field) {
        case FactField::ScalarWord: return "scalar-word";
        case FactField::MaskPair: return "mask-pair";
        case FactField::AmbiguousPair: return "ambiguous-pair";
        case FactField::EntryM0: return "entry-m0";
        case FactField::Scc: return "scc";
        case FactField::VectorWord: return "vector-word";
        case FactField::VccScalarWrite: return "vcc-scalar-write";
        case FactField::SccBranch: return "scc-branch";
        case FactField::WritelaneData: return "writelane-data";
        case FactField::MaskRead: return "mask-read";
    }
    return "?";
}

bool plan_knows_block(const DispatchPlan& plan, uint32_t block) {
    return plan.tags.at(block) && plan.validity.at(block);
}

PlanAnswer plan_answer(const DispatchPlan& plan, uint32_t wave_size, uint32_t block,
                       const WordRead& read) {
    const BlockView view{*plan.tags.at(block), *plan.validity.at(block),
                         plan.validity.tracks_exec_vectors};
    if (read.word >= kVgprWords && read.word < kVgprEnd)
        return vector_answer(view, read.word - kVgprWords, read.every_lane);
    if (read.word == kSccWord) {
        const bool relayed =
            view.tags.scalar_scc && view.entry.missing_scalars.contains(kRelayedScc);
        return {FactField::Scc,
                view.tags.scalar_scc && !relayed ? Validity::Defined : Validity::Hard, false,
                relayed};
    }
    if (read.word > kM0Word) return {};
    if ((read.pair_hi != kNoWord || read.any_domain) && in_pair(view.tags.mask_pairs, read.word) &&
        (read.any_domain || view.tags.mask_pairs.contains(read.word)))
        return {FactField::MaskPair, Validity::Defined};
    const PlanAnswer low = dword_answer(plan, wave_size, block, view, read.word);
    if (read.pair_hi == kNoWord || low.validity != Validity::Defined) return low;
    return dword_answer(plan, wave_size, block, view, read.pair_hi);
}

}   // namespace prosper::gpu::dispatcher::shadow
