// CFG MUST facts for vector words owned by the current guest EXEC. These are lane-wise DATA
// guarantees, not whole-vector initialization, a mask-type certificate or memory authority.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_complementary_exec_data.hpp"
#include "gpu/recompiler/rdna2_saved_exec_data.hpp"
#include "gpu/recompiler/rdna2_exec_spill_equality.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace prosper::gpu {

struct RegState;
struct SpirvCompute;

struct ActiveVectorWords {
    bool enabled = false;
    std::set<int> current;
    // Immutable producer ENTRY EXEC, not a full-wave or raw-launch certificate. Only actual
    // copies/logic prove equality or a subset; partial scalar overwrites retire pair lifetimes.
    bool current_is_entry = false, current_within_entry = false;
    std::set<int> entry_words, entry_masks, within_entry_masks;
    // A vector word is genuine wherever the CURRENT value of this saved B64 mask enables a lane.
    // Overwriting a vector with a possibly missing source retires it from every guarantee.
    std::map<int, std::set<int>> masks;
    // The same guarantee for a saved-mask INSTANCE (SpilledMaskHalf::def_pc, the pc that defined
    // the pair), snapshotted when a half is spilled with V_WRITELANE so it outlives the pair's own
    // registers. A destroyed word leaves it as it leaves `masks`; a new definition at that pc ends
    // it. A reload that SpilledMaskHalves proves reassembles the instance re-publishes it (#5181).
    std::map<uint32_t, std::set<int>> instances;
    // SGPRs that still hold the word hardware loaded at launch (user data and the first system
    // word). They answer only "is this T#/S# word genuine?": a direct descriptor has no value in
    // the ordinary scalar map, so these must not join the MUST scalar words, whose reload would
    // turn the storage's zero placeholder into data.
    std::set<int> launch_scalars;
    // Outside compute, DS_READ_ADDTID_B32 reloads a tracked spill slot rather than LDS, so its
    // result is only as genuine as the word spilled there. Each slot is followed as one more vector
    // word (addtid_spill_word) in `current`, `entry_words`, `masks` and `instances` (#5560). Every
    // spill of a genuine word publishes the slot for the lanes of its own EXEC; the other lanes keep
    // what they had, as with a VGPR (record_addtid_spill, and dispatcher/addtid_slots.cpp between
    // cases). A spill of a word that may be missing retires it, and so does a spill to a slot that
    // shares memory with it. The saved-EXEC equality and complement proofs name VGPRs only and never
    // publish a slot.
    bool addtid_is_spill_slot = false;
    // Slots last spilled, with a genuine word, while EXEC enabled every lane. They stay genuine
    // under any later EXEC, as a fully written VGPR leaves the relay facts.
    std::set<int> full_slots;
    // The constant M0 holds. M0 addresses every slot, so a write to it retires them all unless it
    // rewrites this value.
    std::optional<uint32_t> spill_m0;
    ComplementaryExecData complement;
    SavedExecDataEquality saved_exec;
    ExecSpillEquality exec_spill;
    bool operator==(const ActiveVectorWords&) const = default;
};

// The word id of the slot a non-GDS ds_write_addtid_b32 / ds_read_addtid_b32 names, above every
// VGPR number; -1 for any other instruction.
int addtid_spill_word(const Rdna2Inst& in);
int addtid_spill_word(uint32_t offset);

// The slot lifetimes of one instruction: an M0 write or a spill retires, and a spill of a genuine
// word publishes. advance_active_vector_words calls it; a dispatcher that does not follow active
// words calls it alone, to keep `full_slots` sound.
void advance_addtid_spill_words(ActiveVectorWords& state, const Rdna2Inst& in,
                                const std::vector<std::pair<int, uint32_t>>& scalar_writes,
                                bool genuine_active_sources);

bool tracks_active_vector_words(const SpirvCompute& builder, bool barrier_half_phase);
void seed_active_vector_words(const SpirvCompute& b, ActiveVectorWords& facts,
                              const RegState& initial, const std::set<int>& relayed_vectors);
// Whether `in` writes every bit of its result words in each EXEC lane: an ordinary complete write
// or read, or a V_INTERP the native fragment lowering publishes.
bool active_vector_write_completes(const SpirvCompute& b, const Rdna2Inst& in);
void meet_active_vector_words(ActiveVectorWords& into, const ActiveVectorWords& incoming);
// Re-anchor only an existing hard vector mark to the newly loaded actual EXEC; other provenance
// (scalar relays, spill slots, memory patterns and loop roots) retains its own obligations.
// Also the ADDTID slots `current` names.
void restore_active_vector_words(const std::set<int>& current, RegState& state);
void restore_active_vector_instruction(const std::map<uint32_t, std::set<int>>& after,
                                       const Rdna2Inst& in, RegState& state);

// Distinguish a current lane's ordinary inputs from peer-lane/slot reads. Scalar DATA must retain
// its independent MUST ownership; membership here never turns a Bool mask into physical DATA.
bool active_vector_sources_defined(const ActiveVectorWords& state, const Rdna2Inst& in,
                                   const std::set<int>& relayed_vectors, const std::set<int>& masks,
                                   const std::set<int>& scalar_words,
                                   const std::set<int>& relayed_words, bool definite_scc);

// Source validity is captured before any scalar/mask destination changes. A completed active
// write has already passed the actual lowering; this fact never authorizes an absent resource.
void advance_active_vector_words(ActiveVectorWords& state, const Rdna2Inst& in,
                                 const std::vector<std::pair<int, uint32_t>>& scalar_writes,
                                 const std::vector<int>& vector_writes, int mask_write,
                                 bool genuine_active_sources, bool complete_active_word);

}   // namespace prosper::gpu
