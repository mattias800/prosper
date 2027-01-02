#pragma once
#include "gpu/recompiler/fragment_wave_fold.hpp"
#include <cstdint>
#include <vector>

namespace prosper::gpu {
// SPV_KHR_maximal_reconvergence, Execution Mode table. This is a device requirement.
inline constexpr uint32_t kMaximallyReconvergesKHR = 6023;
inline constexpr uint32_t kRequireFullQuadsKHR = 5089;
enum class FragmentReconvergence { None = 0, Required = 1, FullQuads = 2, Both = 3, Malformed = 4 };
FragmentReconvergence fragment_spirv_reconvergence(const std::vector<uint32_t>& module);
struct SpirvCompute;
uint32_t fragment_collective_entry_exec(SpirvCompute&);
uint32_t fragment_collective_wqm(SpirvCompute&, uint32_t active);
uint32_t fragment_readfirst_value(SpirvCompute&, uint32_t source, uint32_t exec_mask);
// The sources of the invocations in `lanes` joined, as WaveFolds::pcs has it. Any subgroup size.
uint32_t fragment_wave_fold_value(SpirvCompute&, WaveFoldOp op, uint32_t source, uint32_t lanes);
} // namespace prosper::gpu
