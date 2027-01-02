// fragment_wave_fold.hpp -- WaveActiveMin and WaveActiveBitOr of a word in a pixel program.
//
// The console's compiler gives every lane that is off the word that changes nothing, folds the lanes of
// a register with row shifts, and joins the last lane of each half: lanes 31 and 63, or 15 and 31 in a
// wave of 32. A Vulkan fragment subgroup has no invocation in a lane without a pixel, so those may hold
// anything, such as what an earlier wave left there. A light that no lane has never leaves the loop that
// waits for it, and the GPU hangs. The same instructions say what is wanted, though: the fold of the
// lanes in a mask.
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace prosper::gpu {

enum class WaveFoldOp : uint8_t { Min, Or };

struct WaveFolds {
    // The program with the two v_readlane_b32 of each fold written as
    //     s_mov exec, mask ; v_readfirstlane_b32 low, source ; s_mov exec, saved
    // and `low` joined with itself where the two were joined. Empty when it has none. The fold itself
    // stays: nothing reads its register then, or somebody reads what it always held.
    std::vector<uint32_t> code;
    // By pc, those v_readfirstlane_b32, each of which gives the fold; of no lane: all ones for Min, 0
    // for Or.
    std::unordered_map<uint32_t, WaveFoldOp> pcs;
};

// Only folds whose mask lies within EXEC, that nothing jumps into, and whose two lanes nobody reads
// apart from the join. Where the rows that the fold swaps take the source's register (Demon's Souls,
// Resident Evil Village, Astro Bot), the swap is left out, if nobody reads that or the folded register.
WaveFolds rewrite_wave_folds(const uint32_t* code, size_t dwords, uint32_t wave_size);

}   // namespace prosper::gpu
