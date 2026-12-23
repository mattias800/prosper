// descriptor_decline.hpp -- why the front end published no table entry for a descriptor use.
//
// A refusal that says "no image for computed descriptor s24" has several causes: the words were
// never known, they were known and are not a descriptor, or their format is unsupported. Only the
// front end knows which. It records its last decline per (program, pc) here, and the recompiler's
// refusal text reads it back. Observation only: no admission may depend on it.
//
// A write costs relaxed atomics only, because a declined use can recur on every draw.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace prosper::gpu {

struct DecodedBufferDescriptor;

// `reason` must be a string literal; nullptr does nothing. Empty `words` = they were not known.
void note_descriptor_decline(uint64_t program, uint32_t pc, std::span<const uint32_t> words,
                             const char* reason);

// " (front end: <reason>, words ...)", or that the front end has no record of this use.
std::string descriptor_decline_text(uint64_t program, uint32_t pc);

// Why the fold does not know a scalar register, where a load is the cause. Descriptor words loaded
// through a pointer that is null, or loaded from a table that was itself lost, keep the first cause.
class LostScalarWords {
public:
    // Every write of a register starts without a cause.
    void clear(int reg) { why_[static_cast<size_t>(reg)] = nullptr; }
    // The cause for the destination of a scalar load that gave no value. Ask before forgetting the
    // destination, which may overlap the base.
    const char* load_cause(int base_reg, bool base_known, bool offset_known, uint64_t base) const;
    void lost(int first, uint32_t count, const char* cause);
    // The cause of the first of these registers that has one, else "words-unknown".
    const char* reason(int first, uint32_t count) const;

private:
    static constexpr int kRegs = 128;
    std::array<const char*, kRegs> why_{};
};

// What is wrong with the base or the size of this V#, else nullptr.
const char* buffer_decline_reason(const DecodedBufferDescriptor&);

}   // namespace prosper::gpu
