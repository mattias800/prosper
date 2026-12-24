// A declared private VGPR allocation bounds runtime MOVRELS reads, never their values.
#pragma once
#include "gpu/recompiler/fragment_float_flags.hpp"
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

namespace prosper::gpu {
struct SpirvCompute;
struct RegState;
struct Rdna2Inst;
int allocated_vgpr_max(const std::vector<Rdna2Inst>&, uint32_t allocation);
void add_allocated_vgprs(std::set<int>& registers, uint32_t allocation);
void add_allocated_relative_write(const Rdna2Inst&, uint32_t allocation, std::set<int>& writes,
                                  std::set<int>& reads);
bool allocated_vgpr_inventory_fits(const std::vector<Rdna2Inst>&, uint32_t allocation);
bool allocated_relative_write_needs_dispatcher(const std::vector<Rdna2Inst>& instructions);
bool compute_vgpr_allocation_is_canonical(uint32_t words, uint32_t rsrc1, uint32_t wave_size);
// The bank of a compute program that picks a VGPR by a computed index, from its launch register; 0
// when the program does not, or the register does not say.
uint32_t compute_relative_allocation(const std::vector<Rdna2Inst>& instructions, uint32_t rsrc1,
                                     uint32_t wave_size);
// The VGPRs a pixel launch gives the program, for a program that reads one through M0; 0 when the
// launch word is unknown or nothing needs the bound. `unbounded` names why a program that needs it
// has none.
uint32_t fragment_relative_read_allocation(const std::vector<Rdna2Inst>& instructions,
                                           const FragmentLaunchRsrc1& launch, uint32_t wave_size,
                                           const char** unbounded = nullptr);
std::optional<std::set<int>> relative_vgpr_sources(const SpirvCompute&, const RegState&,
                                                   const Rdna2Inst&);
// Returns false when the caller has no allocation; the legacy lowering owns that case.
bool lower_allocated_movrels(SpirvCompute&, RegState&, const Rdna2Inst&, uint32_t& result,
                             bool& ok);
} // namespace prosper::gpu
