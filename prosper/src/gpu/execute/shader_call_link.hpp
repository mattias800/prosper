// Joins a compute program with the functions it calls through a table in guest memory (#5721); how the
// calls are replaced is gpu/recompiler/shader_call_inline.hpp.
#pragma once

#include "gpu/execute/gpu_execute.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu {
struct Rdna2Inst;

bool program_makes_calls(std::span<const Rdna2Inst> program);
// The joined program: null when a call or its table is not understood, which is reported once per program.
// `uses` are the descriptors that the resource fold found for the program as it is. Equal text comes back
// at one address for as long as it is in use, because decoded programs are cached by address.
SharedShaderWords link_shader_calls(uint64_t program, const std::vector<uint32_t>& words,
                                    std::span<const Rdna2Inst> instructions,
                                    std::span<const SrtUse> uses);
}   // namespace prosper::gpu
