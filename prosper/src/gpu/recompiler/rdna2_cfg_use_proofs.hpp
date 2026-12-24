// Whole-stream CFG use queries. These preserve the emitter's existing proofs; they do not
// initialize data, grant resource authority, or change dispatcher/structured route selection.
#pragma once
#include <cstdint>
#include <unordered_set>
#include <optional>
#include <set>
#include <vector>
namespace prosper::gpu {
struct Rdna2Inst;
struct ShaderResourceTable;
struct RegState;
std::unordered_set<uint32_t>
proven_smem_x2_descriptor_fragment_loads(const std::vector<Rdna2Inst>& ins,
                                         const ShaderResourceTable* rt, uint32_t wave_size);
bool has_unpersisted_b32_mask_lifetime(const std::vector<Rdna2Inst>& ins, uint32_t lo, uint32_t hi,
                                       const RegState& entry);
// Every DS access of the program is an ADDTID spill or reload, and no two of their offsets are less
// than one wave of dwords apart. A lane's slot then holds the lane's own last spill, or what the wave
// found in its memory: an arbitrary word, like a VGPR the launch does not load.
bool separate_addtid_spills(const std::vector<Rdna2Inst>& ins, uint32_t wave_size);
// The ADDTID offsets with a spill between a backward branch and its target. Where the emitter holds
// no such slot, an earlier trip may still have spilled it, unless the loop's header carries it.
std::set<uint32_t> addtid_spills_in_loops(const std::vector<Rdna2Inst>& ins);
// Whether a backward branch leads from `pc` or later to before it.
bool loop_surrounds(const std::vector<Rdna2Inst>& ins, uint32_t pc);
// The one constant every M0 write in [lo, hi) gives it, or `entry` when there is no write.
std::optional<uint32_t> constant_m0_in(const std::vector<Rdna2Inst>& ins, uint32_t lo, uint32_t hi,
                                       std::optional<uint32_t> entry);
// `s_mov_b32 sD, sS`: carries an entry-M0 token from sS on to sD when sS holds one.
bool copies_scalar_word(const Rdna2Inst& in);
int entry_m0_save_in_range(const std::vector<Rdna2Inst>& ins, uint32_t lo, uint32_t hi);
} // namespace prosper::gpu
