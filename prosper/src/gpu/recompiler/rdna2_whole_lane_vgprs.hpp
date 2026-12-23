// rdna2_whole_lane_vgprs.hpp -- which registers of v_writelane_b32 are also read as a vector.
//
// v_writelane_b32 with a constant lane usually spills a scalar: only v_readlane_b32 of the same lane
// reads it back, so the emitter keeps one scalar for that (register, lane) and no value per lane
// (RegState::vgpr_lane_slots). The instruction changes ONE lane, though, and the other lanes keep
// what they held. A program that reads the register as a vector afterwards needs that word, so such
// a register keeps its value per lane beside the slots.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <set>
#include <span>

namespace prosper::gpu {

struct SpirvCompute;
struct RegState;

// The registers a constant-lane v_writelane_b32 writes while a later instruction may read them other
// than through a slot: an operand, stored or exported data, or a v_readlane_b32 of a lane no
// v_writelane_b32 names. An ordinary write in between ends that only for reads in lanes it covers
// (ir/cfg/exec_values): EXEC may have left the others out.
// `read_at_end` are registers the shell reads after the program.
std::set<int> find_whole_lane_vgprs(std::span<const Rdna2Inst> ins, uint32_t wave_size,
                                    const std::set<int>& read_at_end = {});

// For tests of the guards against a lost word. While one lives, find_whole_lane_vgprs finds nothing on
// this thread, so a constant-lane v_writelane_b32 loses the other lanes' words the way the vertex shell
// still does. A read of such a word must be refused.
class WholeLaneWithholdForTest {
public:
    WholeLaneWithholdForTest();
    ~WholeLaneWithholdForTest();
    WholeLaneWithholdForTest(const WholeLaneWithholdForTest&) = delete;
    WholeLaneWithholdForTest& operator=(const WholeLaneWithholdForTest&) = delete;
};

// True when `reg` holds spill slots and no value per lane, so reading it as a vector has no answer.
bool vgpr_is_only_lane_slots(const SpirvCompute& b, const RegState& rs, int reg);

// Refuses that read at `in`, with the reason the terminal reject line prints.
void refuse_lane_slot_vector_read(SpirvCompute& b, const Rdna2Inst& in, bool& ok);

// The value per lane of the register that `in`, a v_writelane_b32 with a constant lane, writes. In a
// register find_whole_lane_vgprs names, the lane named takes the word and every other lane keeps its own,
// whatever EXEC is; any other register becomes a spill array and has none. False: refused.
bool keep_whole_lane_word(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok);

}   // namespace prosper::gpu
