#pragma once
// The names of the words a loop header may assume defined until its back edge is known
// (LoopBlanketCheck), and the marks of the two kinds that are no register: a V_WRITELANE spill slot
// and SCC.
//
//      0 ..   253  a scalar register
//    256 ..   511  a vector register; + kArbitraryOutsideRootOffset for its arbitrary-outside root
// 0x8000 .. 0xbfff a spill slot, VGPR * 64 + lane
// 0xc000           SCC
#include "gpu/recompiler/loop_roots.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_reg_state.hpp"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace prosper::gpu {

using LaneSlotKey = std::pair<int, int>;   // VGPR, lane
using LaneSlotBlankets = std::map<LaneSlotKey, LoopRoots>;

inline constexpr int kVectorBlanketBase = 256;
// A confined arbitrary header word owes two things: its owner's lanes are defined (its ordinary
// root) and every other lane is arbitrary. The second is a separate root, word + this offset, so a
// read inside the owner, which sees none of those lanes, does not owe it (#5193).
inline constexpr int kArbitraryOutsideRootOffset = 1024;
inline constexpr int kSlotBlanketBase = 0x8000;
inline constexpr int kSccBlanketWord = 0xc000;

inline bool vector_blanket_word(int word) {
    return word >= kVectorBlanketBase && word < kSlotBlanketBase;
}
inline bool arbitrary_outside_root(uint64_t root) {
    const int word = static_cast<int>(root & 0xffffu);
    return vector_blanket_word(word) && word >= kVectorBlanketBase + kArbitraryOutsideRootOffset;
}
inline bool slot_blanket_word(int word) {
    return word >= kSlotBlanketBase && word < kSccBlanketWord;
}
inline int blanket_word_of_slot(LaneSlotKey slot) {
    return kSlotBlanketBase + slot.first * 64 + (slot.second & 63);
}
inline LaneSlotKey slot_of_blanket_word(int word) {
    return {(word - kSlotBlanketBase) / 64, (word - kSlotBlanketBase) % 64};
}
// The word as the origin trace names it.
PlaceholderWord blanket_word_origin(int word);
std::string blanket_word_name(int word);

// What is known of the slot a constant-lane V_READLANE reloads, or a V_WRITELANE left.
ScalarSourceMarks lane_slot_marks(const RegState& rs, LaneSlotKey slot);
void record_lane_slot_marks(RegState& rs, LaneSlotKey slot, const ScalarSourceMarks& marks);
// At a merge: a slot marked on either edge is marked after it, and keeps the loop assumptions only
// when no edge knows less.
void join_lane_slot_marks(RegState& rs, const std::set<LaneSlotKey>& other,
                          const LaneSlotBlankets& other_blanket);
ScalarSourceMarks scc_marks(const RegState& rs);

// Adds the slots and the SCC that are defined, or assumed defined, before a loop.
void assume_carried_slots_and_scc(const RegState& preheader,
                                  std::map<int, LoopRoots>& carried);
// The header's marks of SCC and of every slot the loop [lo, hi) writes.
void mark_carried_slots_and_scc(RegState& rs, const std::vector<Rdna2Inst>& ins, uint32_t lo,
                                uint32_t hi, const std::map<int, LoopRoots>& carried);

}   // namespace prosper::gpu
