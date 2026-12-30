// SMEM case routes relocated mechanically from emit_alu; no IR memory semantics are added.
// Proof definitions remain with their existing owners; these callbacks retain their old call sites.
#pragma once
#include "gpu/recompiler/ir/lower/lowering_context.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <cstdint>
#include <optional>
namespace prosper::gpu::ir {
struct SmemCaseRoutes : LoweringContext {
    bool allow_smem;
    const ShaderResourceTable* rt;
    bool (*sreg_range_written)(const RegState&, int, uint32_t);
    bool (*sreg_srt_range_tag)(const RegState&, int, uint32_t, uint32_t&);
    std::optional<bool> pcrel(uint32_t n);
    std::optional<bool> resolved(uint32_t n);
    bool memory(uint32_t n);
    // A scalar buffer read whose descriptor the program loaded: the memory it names, by address.
    bool through_loaded_descriptor(uint32_t n, uint32_t byte_offset);
    // A load whose pointer the program computed, when the front half has no buffer for it.
    bool by_address(uint32_t n);
    [[nodiscard]] bool goes_by_address() const {
        return rs.loads_by_address && rs.loads_by_address->contains(in.pc);
    }
    // Where a placeholder would do for what the front half looked up: true when this load has to bring
    // the words themselves.
    bool instead_of_placeholder(uint32_t n) {
        if (!goes_by_address()) return false;
        if (!by_address(n)) ok = false;
        return true;
    }
};
}   // namespace prosper::gpu::ir
