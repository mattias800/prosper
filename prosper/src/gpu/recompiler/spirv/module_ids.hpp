#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace prosper::gpu {

// An id operand that is 0. SPIR-V never assigns id 0, so this names a value the emitter never made,
// and a driver may crash on it or read whatever it finds.
struct ZeroIdOperand {
    uint32_t opcode = 0;
    uint32_t operand = 0;   // word number within the instruction; the opcode word is 0
    size_t at = 0;   // first word of the instruction within the section
};

// The first zero id in a run of complete SPIR-V instructions. A literal operand may be zero, so the
// literal positions of each opcode are modelled. An opcode without a row counts as all ids: a new
// opcode whose literal is zero is then refused where its author sees it, and no opcode goes
// unchecked.
std::optional<ZeroIdOperand> find_zero_id_operand(const std::vector<uint32_t>& section);

// The first word of an OpSelectionMerge or OpLoopMerge that no branch follows at once. AMD's driver
// crashes on one.
std::optional<size_t> find_stray_merge(const std::vector<uint32_t>& section);

}   // namespace prosper::gpu
