// dispatch_facts.hpp -- what the plan knows about the values that emission keeps between cases.
//
// Two kinds of knowledge, kept apart because they have different sources (AGENTS.md):
//   - a TAG says where a value is: which Function variable holds a pair, which half of a mask a
//     place holds. Only the dispatcher knows it, because only the dispatcher has the variables.
//   - VALIDITY says whether the value there is one the guest program wrote. It is a property of the
//     guest program, and a validity analysis can answer it.
// A value is usable when both hold: the variable a tag names can still contain a word that nothing
// wrote, and a defined word can be in a variable that the reader does not look at.
#pragma once

#include "gpu/recompiler/ir/analysis/index_ranges.hpp"
#include "gpu/recompiler/rdna2_barrier_mask_halves.hpp"
#include "gpu/recompiler/rdna2_spill_slot_domain.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace prosper::gpu {
struct RegState;
}

namespace prosper::gpu::dispatcher {

// Where the values are at one block's entry. Everything here holds on every path to the block,
// except `ambiguous_*`, which is what the paths disagree about.
struct BlockTags {
    // Roots of the pairs whose Bool variable holds the live lane mask. The variables hold values,
    // not lifetimes: without this tag load_state cannot tell a mask from a stale false.
    std::set<int> mask_pairs;
    std::set<int> mask_words;   // Wave32: the same for one-word masks
    // Pairs (Wave32: also words) that are a mask on some paths and data on others, until a definite
    // overwrite.
    std::set<int> ambiguous_pairs, ambiguous_words;
    // A mask/scalar join poisons the physical pair, but a later definite B32 write still makes the
    // addressed scalar word safe to consume. These are the words whose uint variable was written
    // last: the other half of a pair remains ambiguous until it too is definitely replaced.
    // This matters for GTA V's scalar scratch in VCC/ordinary mask pairs, where readfirstlane,
    // SMEM, or a B32 scalar ALU defines one half before a one-dword VALU/SALU consumer.
    std::set<int> scalar_words;
    // Function variables persist SCC's Boolean value but not whether that value is an architectural
    // SCC or the false placeholder stored for an unrepresentable wave-mask result.
    bool scalar_scc = false;
    SpillSlotDomains slot_domains;
    std::optional<uint32_t> addtid_m0;   // the constant in M0, which addresses every ADDTID slot
    bool operator==(const BlockTags&) const = default;
};

struct DispatchTags {
    std::vector<std::optional<BlockTags>> in;   // empty: the solver has no answer for the block
    // Which Wave64 mask half each reloaded SGPR holds (rdna2_mask_half_alias.hpp).
    std::vector<std::map<int, uint32_t>> mask_half_sregs;
    std::vector<bool> mask_half_reachable;
    std::set<int> spill_mask_keys;   // static mask keys plus every compute V_READLANE result
    std::unordered_set<uint32_t> mask_writelane_pcs;   // V_WRITELANE sites that store a Bool
    // V_READLANE sites that reload one known half of a saved mask, and the V_WRITELANE sites that
    // store one: from an SGPR that was itself reloaded, or as the high dword of a live pair.
    std::unordered_map<uint32_t, uint32_t> readlane_half_for_pc;
    std::unordered_set<uint32_t> writelane_alias_pcs;
    std::unordered_set<uint32_t> high_half_writelane_pcs;
    PhysicalMaskHalfSlots terminal_mask_half_slots;

    const BlockTags* at(uint32_t block) const {
        if (block >= in.size()) return nullptr;
        const auto& entry = in[block];
        return entry ? &*entry : nullptr;
    }
};

// What is known about the values at one block's entry. A word that is not `missing` is one the
// guest program wrote, or that hardware loaded at launch, on every path to the block.
struct EntryValidity {
    std::set<int> missing_scalars;   // SGPRs, and SCC as kSccOperand
    // SGPRs the guest defined and no variable holds. A case that has not written one reads zero.
    std::set<int> lost_scalars;
    std::set<int> missing_vectors;
    std::set<int> hard_vectors;   // of those: a missing lane may be one whose value hardware knows
    // VGPRs, and ADDTID slots (addtid_spill_word), that are genuine in every lane EXEC enables here.
    std::set<int> exec_vectors;
    // SGPRs among missing_scalars that are genuine while EXEC enables a lane here, as the result of
    // v_readfirstlane_b32 is. A reader that uses the word in EXEC's lanes alone may have it.
    std::set<int> exec_scalars;
    // SGPRs among missing_scalars whose dword prosper holds and hardware could have had.
    std::set<int> arbitrary_scalars;
    std::set<int> full_addtid_slots;   // genuine in every lane
    std::set<std::pair<int, int>> defined_slots;   // (VGPR, lane)
    // Of those: nothing says which of its two variables, if it has two, holds the value.
    std::set<std::pair<int, int>> untyped_slots;
    // Slots that are not defined, whose dword prosper holds and hardware could have had.
    std::set<std::pair<int, int>> arbitrary_slots;
    // Provenance: the value, or an operand of it, came from memory (#4787).
    std::set<int> loaded_vectors, loaded_scalars;
    std::set<std::pair<int, int>> loaded_slots;
    bool exec_full = false;   // EXEC enables every lane
};

// Proofs about one instruction: its operands hold genuine values of the kind it reads.
struct PcValidity {
    // The mask operand is a live mask.
    std::unordered_set<uint32_t> mask_zero_compare, exec_saved_compare, saved_mask_pair_compare;
    std::unordered_set<uint32_t> mask_reduction;
    std::unordered_set<uint32_t> portable_wqm;   // or it is a constant or two genuine words
    std::unordered_map<uint32_t, int> mbcnt_mask_root;   // the value is the pair's root
    std::unordered_set<uint32_t> mbcnt_word;   // Wave32: V_MBCNT whose source is a number
    // Branches whose SCC is a genuine architectural SCC on every path.
    std::unordered_set<uint32_t> scc_branch;
    // DATA at the write, including retained native words beside a Bool. Untyped READLANE cannot
    // provide this: its scalar storage may be the mask slot's uint placeholder.
    std::unordered_set<uint32_t> scalar_data_writelane;
    // B32 writes of one VCC word: both sources are scalar data; and the other VCC word is too.
    std::unordered_set<uint32_t> vcc_b32_result, vcc_b32_pair;
    std::unordered_set<uint32_t> vcc_pack_pair, vcc_bfe_u64_result;
    // ADDTID reloads whose spill slot holds a genuine word in every lane EXEC enables.
    std::unordered_set<uint32_t> addtid_reload;
    // The same, but some lane may get an arbitrary word: one that it spilled, or what an earlier wave
    // left in a slot that it never spilled to and that no other access of the program reaches.
    std::unordered_set<uint32_t> addtid_reload_arbitrary;
    // v_readfirstlane whose result is Defined for every reader: EXEC is not empty there.
    std::unordered_set<uint32_t> first_lane_defined;
    // v_readfirstlane that takes a lane nothing fixed (PlaceholderOriginObservations).
    std::unordered_set<uint32_t> first_lane_arbitrary;
    ir::analysis::IndexRanges relative_indices;   // WordFactOptions
};

// The one place emission, the services and the storage plan ask whether a value is genuine. It is
// plain data, which GuestValidity fills.
struct DispatchValidity {
    // False for a vertex program: no answers at all. An unreached block of a solved region has no
    // proven value.
    bool tracked = false;
    std::vector<std::optional<EntryValidity>> in;
    PcValidity at_pc;
    // EntryValidity::exec_vectors after an instruction, by pc.
    std::map<uint32_t, std::set<int>> exec_vectors_after;
    // EntryValidity::exec_scalars that an instruction wrote, by pc.
    std::map<uint32_t, std::set<int>> exec_scalars_after;
    // Scalar and spill words an instruction wrote that hardware could have had (EntryValidity's
    // arbitrary_scalars and arbitrary_slots), by pc.
    struct ArbitraryWrites {
        std::set<int> scalars;
        std::set<std::pair<int, int>> slots;
    };
    std::map<uint32_t, ArbitraryWrites> arbitrary_after;
    // The constant that M0 holds at every ADDTID access of the program, where there is one. M0 may
    // hold something else between them.
    std::optional<uint32_t> addtid_m0;

    const EntryValidity* at(uint32_t block) const {
        if (block >= in.size()) return nullptr;
        const auto& entry = in[block];
        return entry ? &*entry : nullptr;
    }
};

// Puts the marks of a block entry on the register file loaded for it.
void mark_missing_words(const EntryValidity& entry, RegState& state);

}   // namespace prosper::gpu::dispatcher
