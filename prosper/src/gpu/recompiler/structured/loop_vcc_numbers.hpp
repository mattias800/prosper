#pragma once
// loop_vcc_numbers.hpp -- a half of VCC that is a number on one edge of a loop header and a mask on
// another. The header phi of its dword then has an invented zero for the mask edge, so no
// instruction of the loop may use the phi, and the exit may not take it either.
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <cstdint>
#include <set>
#include <vector>

namespace prosper::gpu {
struct LoopVccCarry;
}

namespace prosper::gpu::structured {

class LoopVccNumbers {
public:
    // Before the header's phis. Adds to `carried` the halves with a number that the loop only
    // compares into and may read before that: the register effects do not list a compare's VCC, and
    // without a phi the header would keep the number from before the loop.
    LoopVccNumbers(const RegState& preheader, const std::vector<Rdna2Inst>& ins, uint32_t header_pc,
                   uint32_t backedge_pc, std::set<int>& carried);
    // After the header's phis.
    void opened(const RegState& header);
    // At the back edge, `body` as the body left it. False, with the reason logged, when the loop
    // uses such a half's phi. `leaves_early`: the body also reaches the exit.
    bool close(SpirvCompute& b, const RegState& body, const std::set<int>& written_in_check,
               bool leaves_early, LoopVccCarry& carry) const;

private:
    uint32_t header_pc_;
    bool number_before_[2] = {false, false};
    bool carried_[2] = {false, false};
    uint32_t phi_[2] = {0, 0};
};

}   // namespace prosper::gpu::structured
