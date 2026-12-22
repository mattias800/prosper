#pragma once
// loop_phis.hpp -- the header phis of a structured loop: opened in the header, patched in the
// continue block. Both loop emitters (exec_loop, counted_loop) carry their registers this way.
#include "gpu/recompiler/structured/range_emitter.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <vector>

namespace prosper::gpu::structured {

// Plain integers: open_narrowing_loop_exec_phi and LoopVccCarry name domains by number as well.
enum LoopPhiDomain : int {
    kPhiVgpr = 0,
    kPhiSgpr = 1,
    kPhiScc = 2,
    kPhiVcc = 3,
    kPhiExec = 4,
    kPhiMask = 5,
};

struct LoopPhi {
    int reg;   // 0 for SCC, VCC and EXEC
    int dom;
    uint32_t phi;
    size_t patch;   // where the back-edge value goes
};

class LoopPhis {
public:
    LoopPhis(RangeEmitter& walk, uint32_t preheader) : walk_(walk), preheader_(preheader) {}

    // Each opens a phi on the register's current value and makes the phi that value.
    void open_vgprs(const std::set<int>& regs);
    void open_sgprs(const std::set<int>& regs);
    void open_scc();   // a poisoned SCC enters as false
    void open_vcc();   // only when VCC holds a mask
    void open_exec();
    // Every saved mask live at entry. Returns their registers, ascending.
    std::vector<int> open_masks();

    // Gives each phi the value its register holds now, in the continue block `cont`. `vcc_backedge`
    // supplies VCC when the body left no mask; false when it cannot.
    bool patch_backedge(uint32_t cont, const std::function<uint32_t()>& vcc_backedge) const;

    std::vector<LoopPhi>& records() { return phis_; }

private:
    uint32_t open(int dom, int reg, uint32_t type, uint32_t seed);
    uint32_t backedge_value(const LoopPhi& phi) const;

    RangeEmitter& walk_;
    uint32_t preheader_;
    std::vector<LoopPhi> phis_;
};

// #3133: a loop-carried entry-M0 token has no value to seed a header phi with, and `sget` would
// supply the `uconst(0)` the token exists to withhold. Unlike an if merge, "untracked after the
// join" is not expressible here: the phi is built before the body is emitted, and its back-edge
// operand is patched from whatever the body left, so both operands would have to be fabricated.
// Logs and returns true when the loop [header_pc, backedge_pc] over `carried` would need that.
bool refuse_loop_entry_m0(RangeEmitter& walk, uint32_t header_pc, uint32_t backedge_pc,
                          const std::set<int>& carried);

}   // namespace prosper::gpu::structured
