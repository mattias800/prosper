// scalar_alu_fold.hpp -- the 32-bit scalar arithmetic the CPU front end follows while it looks for
// descriptors. Pure: words in, word out. Which registers hold known words is the caller's business.
#pragma once

#include <cstdint>
#include <optional>

namespace prosper::gpu {

struct FoldedScalar {
    uint32_t value = 0;
    int scc = -1;   // SCC afterwards: 0, 1, or -1 for not known
};

// The SOP2 `opcode` applied to two known words. `scc` is SCC before it, -1 when not known.
// Nothing for an operation that is not 32-bit arithmetic, or that reads an SCC nobody knows.
std::optional<FoldedScalar> fold_sop2_b32(uint32_t opcode, uint32_t a, uint32_t b, int scc);

// What S_CMPK_* leaves in SCC. Nothing for another SOPK instruction.
std::optional<bool> fold_s_cmpk(uint32_t opcode, uint32_t value, int32_t simm16);

}   // namespace prosper::gpu
