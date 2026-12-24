// fragment_wave_minimum.hpp -- WaveActiveMin of a u32 in a Wave64 pixel program.
//
// The console's compiler gives every lane that is off all ones, folds the 64 lanes of a register with
// row shifts, and takes the smaller of lanes 31 and 63. A Vulkan fragment subgroup has no invocation
// in a lane without a pixel, so those two may hold nothing. The same instructions say what is wanted,
// though: the smallest word of the lanes in a mask.
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace prosper::gpu {

struct WaveMinimums {
    // The program with the two v_readlane_b32 and the s_min_u32 of each fold written as
    //     s_mov_b64 exec, mask ; v_readfirstlane_b32 result, source ; s_mov_b64 exec, saved
    // Empty when it has none. The fold itself stays: nothing reads its register then, or somebody
    // reads what it always held.
    std::vector<uint32_t> code;
    // Those v_readfirstlane_b32, each of which gives the smallest word, and all ones for no lane.
    std::unordered_set<uint32_t> pcs;
};

// Only folds whose mask lies within EXEC, that nothing jumps into, and whose two lanes and SCC nobody
// reads afterwards.
WaveMinimums rewrite_wave_minimums(const uint32_t* code, size_t dwords);

}   // namespace prosper::gpu
