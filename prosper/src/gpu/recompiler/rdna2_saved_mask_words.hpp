#pragma once

#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <utility>

namespace prosper::gpu {
struct SavedMaskDispatcherScope {
    SpirvCompute& builder;
    bool previous, previous_whole;
    // `initial_active` nonzero: only the lanes it names run the cases (a partial thread extent).
    SavedMaskDispatcherScope(SpirvCompute& b, uint32_t initial_active)
        : builder(b), previous(std::exchange(b.saved_mask_in_dispatcher, true)),
          previous_whole(
              std::exchange(b.dispatcher_holds_whole_wave,
                            initial_active == 0 &&
                                // The cases of a pixel program branch on votes, so its wave stays
                                // together as well. Only the attempt that asks relies on it.
                                (b.is_compute || (b.is_fragment && b.mask_words_by_ballot)))) {}
    ~SavedMaskDispatcherScope() {
        builder.saved_mask_in_dispatcher = previous;
        builder.dispatcher_holds_whole_wave = previous_whole;
    }
    SavedMaskDispatcherScope(const SavedMaskDispatcherScope&) = delete;
    SavedMaskDispatcherScope& operator=(const SavedMaskDispatcherScope&) = delete;
};

// Native word retention is separate from the owned packet dispatcher's synchronized masks.
bool uses_native_saved_mask_words(const SpirvCompute& b);
void initialize_saved_mask_word_proof(SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                                      const uint32_t* code, size_t dwords, uint32_t initial_active,
                                      const RegState* initial = nullptr);
bool saved_mask_producer_has_full_participation(const SpirvCompute& b, const Rdna2Inst& in);
// Whether a ballot of the VCC lane view, taken at this read, is the guest's word. Not when lanes that
// VCC may name can have left the host's control flow since the write: their bits would be missing.
bool vcc_ballot_is_guest_word(const SpirvCompute& b, const RegState& rs, const Rdna2Inst& in);
bool saved_mask_spill_uses_data(const RegState& rs, int word);
bool validate_saved_mask_copy_words(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in);
bool saved_mask_write_retains_words(const SpirvCompute& b, const Rdna2Inst& in, int root);
bool saved_mask_mov_defines_words(const SpirvCompute& b, const Rdna2Inst& in, bool scalar_result,
                                  bool source_is_mask);
bool saved_mask_logical_defines_words(const SpirvCompute& b, const Rdna2Inst& in,
                                      bool scalar_sources);
void load_missing_saved_mask_words(RegState& rs, const std::set<int>& roots,
                                   const std::set<int>& defined_words);
void retire_saved_mask_facts(const SpirvCompute& b, std::set<int>& masks, std::set<int>& ambiguous,
                             int base, uint32_t width);
void prepare_saved_mask_word_write(SpirvCompute& b, RegState& rs, const Rdna2Inst& in);
void retain_saved_mask_words(SpirvCompute& b, RegState& rs, const Rdna2Inst& in);
// In this attempt, inside a dispatcher that every lane of the wave entered: a mask has its two dwords
// too, taken by a ballot of its Bool when they are wanted.
// CONFIDENCE: HIGH -- each lane of the wave has its invocation in one subgroup and runs every case,
// with EXEC deciding only what it writes. So the Bool of a mask is current in all of them, and a
// ballot of it is the guest's word at any point of a case (Vulkan: a ballot observes the
// participating invocations).
bool mask_gives_words(const SpirvCompute& b);
// 0: `word` is no half of a mask, or the attempt has no such ballots.
uint32_t mask_word_by_ballot(SpirvCompute& b, const RegState& rs, int word);
// Before an instruction: puts the halves of a mask that it reads as dwords, or of which it overwrites
// one, into their registers.
void take_mask_words(SpirvCompute& b, RegState& rs, const Rdna2Inst& in);
// A refusal that an attempt with those ballots may answer: a mask's dword was wanted as a number.
bool refused_for_mask_words(const std::string& reason);
uint32_t refuse_unavailable_saved_mask_word(SpirvCompute& b, const Rdna2Inst& in, bool* ok);
inline bool refuse_unavailable_saved_mask_word(SpirvCompute& b, const Rdna2Inst& in, bool& ok) {
    refuse_unavailable_saved_mask_word(b, in, &ok);
    return true;   // handled
}

// Whether a ballot on `mask` here names every guest lane whose bit is set. A structured compute loop
// runs its body without the lanes that have left, and a mask from before may still hold their bits.
bool ballot_sees_every_lane(const SpirvCompute& b, const RegState& rs, uint32_t mask);

} // namespace prosper::gpu
