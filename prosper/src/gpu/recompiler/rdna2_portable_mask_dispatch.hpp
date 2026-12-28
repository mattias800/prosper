// Current portable symbolic halves type the dispatcher's spill slots without publishing scalar DATA.
#pragma once

#include "gpu/recompiler/rdna2_spill_slot_domain.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include <cstdint>

namespace prosper::gpu {
struct SpirvCompute;
// A dispatcher ACTIVE entry can omit guest lanes even with a complete physical workgroup.
// Preserve the producer's stronger refusal context across nested body emission.
class PortableMaskHalfEntryScope {
public:
    PortableMaskHalfEntryScope(SpirvCompute&, uint32_t);
    ~PortableMaskHalfEntryScope();

private:
    SpirvCompute& b_;
    bool previous_;
};
// After a V_WRITELANE that stores a half the symbolic program names, the slot has that half's type.
void type_portable_mask_slot(const SpirvCompute&, const Rdna2Inst&, SpillSlotDomains&);
} // namespace prosper::gpu
