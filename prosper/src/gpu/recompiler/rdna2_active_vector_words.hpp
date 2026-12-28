// The words of a dispatcher case that are genuine in every lane EXEC enables: VGPRs, and the slots
// that ds_write_addtid_b32 spills to. dispatcher/guest_validity.hpp proves them; these functions put
// the proof on the marks of a register file.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <set>

namespace prosper::gpu {

struct RegState;

// The number of the slot a non-GDS ds_write_addtid_b32 / ds_read_addtid_b32 names, above every VGPR
// number; -1 for any other instruction.
int addtid_spill_word(const Rdna2Inst& in);
int addtid_spill_word(uint32_t offset);

// The constant `in` moves into M0, when it is a plain move of one. M0 addresses every ADDTID slot.
std::optional<uint32_t> constant_m0_write(const Rdna2Inst& in);

// Re-anchor only an existing hard vector mark to the newly loaded actual EXEC; other provenance
// (scalar relays, spill slots, memory patterns and loop roots) retains its own obligations.
// Also the ADDTID slots `current` names.
void restore_active_vector_words(const std::set<int>& current, RegState& state);
void restore_active_vector_instruction(const std::map<uint32_t, std::set<int>>& after,
                                       const Rdna2Inst& in, RegState& state);

}   // namespace prosper::gpu
