// constant_samplers.hpp -- samplers a program builds from its own constants.
//
// Most samplers come from a table or from user data, and the front end follows those words. Some
// programs write all four words themselves right before the sample (s_movk, s_bfm, s_mov with a
// literal). Such words are a fact of the code: when the writes and the use share a basic block,
// every execution of the use sees exactly them.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "gpu/recompiler/rdna2_decode.hpp"

namespace prosper::gpu {

struct ConstantSampler {
    uint32_t pc = 0;   // the sampling instruction
    std::array<uint32_t, 4> words{};   // the last is 0 when it is unknown and cannot show
};

// Every such use, in program order. Nothing when the program can enter a block in a way the decoded
// instructions do not show.
std::vector<ConstantSampler> constant_samplers(const std::vector<Rdna2Inst>& program);

}   // namespace prosper::gpu
