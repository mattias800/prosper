// rdna2_unread_lane_spills.hpp -- v_writelane spills whose slot no v_readlane reads before the next
// spill into it. A compiler leaves some behind; the word such a spill saves need not be known.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <set>
#include <span>
#include <unordered_set>

namespace prosper::gpu {

struct RegState;

// The pcs of those spills. `whole_lane_vgprs` are the registers that something other than a
// v_readlane of a spilled lane reads (find_whole_lane_vgprs); a spill into one counts as read. Empty
// when control flow leaves the decoded instructions.
// The pcs of the lane writes, into `whole_lane_vgprs` or with a run-time lane number, that stand in a
// loop lanes can leave one by one. A structured loop runs its body without the lanes that left, and with them the one named.
std::unordered_set<uint32_t> lane_writes_in_left_loops(std::span<const Rdna2Inst> ins,
                                                       const std::set<int>& whole_lane_vgprs);
inline constexpr const char* kLaneWriteInALeftLoop = "lane-write-in-a-loop-the-lane-may-have-left";

std::unordered_set<uint32_t> unread_lane_spills(std::span<const Rdna2Inst> ins, uint32_t wave_size,
                                                const std::set<int>& whole_lane_vgprs);

// Whether `spill` saves an SGPR whose word is not known here: never written, or half of a mask that
// exists only as one Bool per lane.
bool lane_spill_word_is_missing(const RegState& state, const Rdna2Inst& spill);

}   // namespace prosper::gpu
