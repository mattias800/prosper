#include "gpu/recompiler/rdna2_portable_mask_dispatch.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_portable_mask_slots.hpp"
#include "gpu/recompiler/rdna2_spill_slot_domain.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <cstdint>
#include <cstddef>
#include <initializer_list>
#include <utility>

namespace prosper::gpu {
namespace {
const PortableMaskHalfTypes* before(const SpirvCompute& b, uint32_t pc) {
    if (!ordinary_portable_wave64_masks(b) || !b.portable_mask_half_program) return nullptr;
    const auto found = b.portable_mask_half_program->before.find(pc);
    return found == b.portable_mask_half_program->before.end() ? nullptr : &found->second;
}
bool static_lane(const Rdna2Inst& in) {
    return in.src[1].kind == OperandKind::InlineInt && in.src[1].value >= 0 && in.src[1].value < 64;
}
bool complete_active(const SpirvCompute& b, uint32_t value) {
    if (!value) return true; // the caller's ordinary unguarded entry
    // btrue() emits a fresh ID each time. Authenticate its actual typed declaration rather
    // than comparing IDs or folding an opaque runtime/specification-dependent predicate.
    for (size_t at = 0; at < b.types.size();) {
        const uint32_t words = b.types[at] >> 16u;
        if (!words || words > b.types.size() - at) return false;
        if ((b.types[at] & 0xffffu) == Op_ConstantTrue && words == 3 &&
            b.types[at + 1] == b.t_bool && b.types[at + 2] == value)
            return true;
        at += words;
    }
    return false;
}
SpillSlotDomain domain(uint32_t role) {
    return role == 0 ? SpillSlotDomain::MaskLo : SpillSlotDomain::MaskHi;
}
} // namespace

PortableMaskHalfEntryScope::PortableMaskHalfEntryScope(SpirvCompute& b, uint32_t active)
    : b_(b), previous_(b.portable_mask_common_partial_entry) {
    b.portable_mask_common_partial_entry = previous_ || !complete_active(b, active);
}
PortableMaskHalfEntryScope::~PortableMaskHalfEntryScope() {
    b_.portable_mask_common_partial_entry = previous_;
}

void type_portable_mask_slot(const SpirvCompute& b, const Rdna2Inst& in,
                             SpillSlotDomains& domains) {
    if (!before(b, in.pc) || in.fmt != Rdna2Format::VOP3 || in.opcode != 0x361 || !static_lane(in))
        return;
    const auto after = b.portable_mask_half_program->after.find(in.pc);
    if (after == b.portable_mask_half_program->after.end()) return;
    const std::pair<int, int> slot{in.dst.value, in.src[1].value};
    const auto role = after->second.slots.find(slot);
    if (role != after->second.slots.end() && role->second <= 1)
        domains[slot] = domain(role->second);
}
}   // namespace prosper::gpu
