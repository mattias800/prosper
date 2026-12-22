// plan_answers.cpp -- see plan_answers.hpp. Each rule repeats what load_state and emit_alu make of
// the field, not what its name suggests.
#include "gpu/recompiler/dispatcher/shadow/plan_answers.hpp"

namespace prosper::gpu::dispatcher::shadow {

using namespace ir::analysis;

namespace {

// One block's facts, in the form the two wave widths share.
struct BlockView {
    const std::set<int>* scalar_words = nullptr;
    const std::set<int>* mask_words = nullptr;   // Wave32: one-word masks
    const std::set<int>* mask_pairs = nullptr;
    const std::set<int>* ambiguous_words = nullptr;   // Wave32
    const std::set<int>* ambiguous_pairs = nullptr;
    const SpilledMaskHalves* marks = nullptr;
    const std::set<int>* active = nullptr;   // null: not tracked
    bool scalar_scc = false;
};

BlockView view_of(const DispatchPlan& plan, uint32_t wave_size, uint32_t block) {
    if (wave_size == 64) {
        const auto& wave64 = plan.facts.wave64;
        const auto& in = wave64.in[block];
        return {.scalar_words = &in.scalar_words,
                .mask_pairs = &in.masks,
                .ambiguous_pairs = &in.ambiguous,
                .marks = &in.halves,
                .active = wave64.track_active_vectors ? &in.halves.active_vectors.current : nullptr,
                .scalar_scc = in.scalar_scc};
    }
    const auto& words = plan.facts.wave32_words;
    return {.scalar_words = &words.scalar_words[block],
            .mask_words = &words.masks[block],
            .mask_pairs = &words.pairs[block],
            .ambiguous_words = &words.ambiguous[block],
            .ambiguous_pairs = &words.ambiguous_pairs[block],
            .marks = &words.marks[block],
            .active = words.tracks_active_data ? &words.active_data[block].current : nullptr,
            .scalar_scc = words.scalar_scc[block]};
}

bool holds(const std::set<int>* set, int reg) {
    return set && set->contains(reg);
}

bool in_pair(const std::set<int>* bases, int reg) {
    return holds(bases, reg) || holds(bases, reg - 1);
}

PlanAnswer vector_answer(const BlockView& view, int reg, bool every_lane) {
    if (!view.marks->relayed_vectors.contains(reg))
        return {FactField::VectorWord, Validity::Defined};
    return {FactField::VectorWord,
            view.marks->nonarbitrary_vectors.contains(reg) ? Validity::Hard : Validity::Arbitrary,
            !every_lane && holds(view.active, reg), true};
}

// load_state erases a word that is not a scalar word and re-establishes an M0 token over one a
// save may have reached; Wave64 trusts a scalar word over the token.
PlanAnswer dword_answer(const DispatchPlan& plan, uint32_t wave_size, uint32_t block,
                        const BlockView& view, int reg) {
    const bool scalar = holds(view.scalar_words, reg);
    const auto& tokens = plan.entry_m0;
    if (block < tokens.in.size() && tokens.in[block].contains(reg) && !(wave_size == 64 && scalar))
        return {FactField::EntryM0, Validity::Hard};
    const bool ambiguous = holds(view.ambiguous_words, reg) || in_pair(view.ambiguous_pairs, reg);
    // Wave64 allows a scalar word written since the two domains met.
    if (ambiguous && !(wave_size == 64 && scalar))
        return {FactField::AmbiguousPair, Validity::Hard};
    if (wave_size == 32 && (holds(view.mask_words, reg) || in_pair(view.mask_pairs, reg)))
        return {FactField::MaskPair, Validity::Defined};
    if (scalar) {
        const bool relayed = view.marks->relayed_words.contains(reg);
        return {FactField::ScalarWord, relayed ? Validity::Hard : Validity::Defined, false,
                relayed};
    }
    return {in_pair(view.mask_pairs, reg) ? FactField::MaskPair : FactField::ScalarWord,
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

bool plan_knows_block(const DispatchPlan& plan, uint32_t wave_size, uint32_t block) {
    const auto& reachable =
        wave_size == 64 ? plan.facts.wave64.reachable : plan.facts.wave32_words.reachable;
    return block < reachable.size() && reachable[block];
}

PlanAnswer plan_answer(const DispatchPlan& plan, uint32_t wave_size, uint32_t block,
                       const WordRead& read) {
    const BlockView view = view_of(plan, wave_size, block);
    if (read.word >= kVgprWords && read.word < kVgprEnd)
        return vector_answer(view, read.word - kVgprWords, read.every_lane);
    if (read.word == kSccWord) {
        const bool relayed = view.scalar_scc && view.marks->relayed_words.contains(kRelayedScc);
        return {FactField::Scc, view.scalar_scc && !relayed ? Validity::Defined : Validity::Hard,
                false, relayed};
    }
    if (read.word > kM0Word) return {};
    if ((read.pair_hi != kNoWord || read.any_domain) && in_pair(view.mask_pairs, read.word) &&
        (read.any_domain || holds(view.mask_pairs, read.word)))
        return {FactField::MaskPair, Validity::Defined};
    const PlanAnswer low = dword_answer(plan, wave_size, block, view, read.word);
    if (read.pair_hi == kNoWord || low.validity != Validity::Defined) return low;
    return dword_answer(plan, wave_size, block, view, read.pair_hi);
}

}   // namespace prosper::gpu::dispatcher::shadow
