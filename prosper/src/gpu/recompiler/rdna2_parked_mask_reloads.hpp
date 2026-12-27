// A pixel program that runs out of scalar registers parks masks in lanes of a vector register, one
// lane per half, and reads the halves back where it needs the mask again. Or it copies a mask to
// another pair with two S_MOV_B32. The two words are that mask, even when each half came and went on
// its own.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace prosper::gpu {

// The (VGPR, lane) that a V_WRITELANE or V_READLANE of one fixed lane works on.
bool writes_lane(const Rdna2Inst& in);
bool reads_lane(const Rdna2Inst& in);
std::optional<std::pair<int, int>> fixed_lane(const Rdna2Inst& in);
// S_MOV_B32 to an SGPR. Like a lane, it can carry one half of a mask.
bool moves_word(const Rdna2Inst& in);

struct ParkedMaskReload {
    int root = -1;   // the SGPR pair that is whole again after this instruction, or -1
    // What it holds: the pair at `source` as instruction `producer` left it, or, with `joined`, as
    // it was where paths meet in front of that instruction. EXEC (126) is always a mask.
    size_t producer = 0;
    int source = -1;
    bool joined = false;
};

struct ParkedMasks {
    // For each instruction: the pair it completes on every path to it, if any. That pair is a mask
    // when the one it holds was.
    std::vector<ParkedMaskReload> reloads;
    // For a V_WRITELANE that parks one half after the other half's register got another value: the
    // instruction that overwrote it, in front of which the pair was whole. -1 for all others. The
    // two are in one straight run of instructions.
    std::vector<int> whole_before;
};

// `edges[i]` are the instructions of `program` that may follow i.
ParkedMasks parked_mask_reloads(const std::vector<Rdna2Inst>& program,
                                const std::vector<std::vector<size_t>>& edges);

}   // namespace prosper::gpu
