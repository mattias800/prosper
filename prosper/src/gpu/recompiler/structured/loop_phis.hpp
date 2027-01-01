#pragma once
// loop_phis.hpp -- the header phis of a structured loop: opened in the header, patched in the
// continue block. Both loop emitters (exec_loop, counted_loop) carry their registers this way.
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/structured/range_emitter.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <unordered_map>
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
    LoopPhis(RangeEmitter& walk, uint32_t preheader, uint32_t header_pc)
        : walk_(walk), preheader_(preheader), header_pc_(header_pc), entry_exec_(walk.rs.exec) {}

    // Ahead of the branch to the header. The ballot that may stand in for a lost word belongs in the
    // preheader: nothing but phis may come before the header's phis.
    void take_lost_words(const std::set<int>& sgprs);
    // Whether the phi of `sgpr` starts from such a word: from the entry mask's dword, or the program
    // is refused.
    bool starts_from_lost_word(int sgpr) const { return lost_words_.contains(sgpr); }
    // Each opens a phi on the register's current value and makes the phi that value.
    void open_vgprs(const std::set<int>& regs);
    void open_sgprs(const std::set<int>& regs);
    void open_scc();   // a lost SCC enters as its marker
    void open_vcc();   // only when VCC holds a mask
    void open_exec();
    // The saved masks live at entry. Returns their registers, ascending.
    // `only_clears` says whether the loop never adds a lane to the mask in that pair. A mask that
    // the loop cannot write gets no phi: its value is the same on every turn, and a second name for
    // it would read as a second value where two paths of the body meet.
    std::vector<int> open_masks(const std::function<bool(int)>& only_clears = {},
                                const std::function<bool(int)>& may_write = {});

    // Gives each phi the value its register holds now, in the continue block `cont`. `vcc_backedge`
    // supplies VCC when the body left no mask; false when it cannot, or when the next trip may read a
    // saved mask that the body replaced with scalar data.
    bool patch_backedge(uint32_t cont, const std::function<uint32_t()>& vcc_backedge) const;

    std::vector<LoopPhi>& records() { return phis_; }

private:
    uint32_t open(int dom, int reg, uint32_t type, uint32_t seed);
    uint32_t missing_mask_backedge(int reg) const;
    uint32_t backedge_value(const LoopPhi& phi) const;

    RangeEmitter& walk_;
    uint32_t preheader_, header_pc_;
    uint32_t entry_exec_;
    std::vector<LoopPhi> phis_;
    std::unordered_map<int, uint32_t> lost_words_;
};

// What the check block leaves behind. A canonical exit flows through that block, so these values
// dominate the merge; a register the condition region does not write leaves as its header phi.
struct LoopCheckValues {
    // `condv` and `conds`: the VGPRs and SGPRs the condition region writes.
    LoopCheckValues(const RangeEmitter& walk, const std::set<int>& condv,
                    const std::set<int>& conds);

    uint32_t vgpr(const LoopPhi& phi) const { return value_or_phi(vgprs, phi); }
    uint32_t sgpr(const LoopPhi& phi) const { return value_or_phi(sgprs, phi); }
    // 0: the register holds no mask there.
    uint32_t mask(const LoopPhi& phi) const {
        const auto known = masks.find(phi.reg);
        return known == masks.end() ? 0 : known->second;
    }
    bool writes_sgpr(int reg) const { return sgprs.contains(reg); }

    std::unordered_map<int, uint32_t> vgprs, sgprs;
    LoopCheckMarks marks;   // #4706; LoopBlanketCheck::holds settles the blanket ones
    uint32_t exec, vcc, scc;
    std::unordered_map<int, uint32_t> masks;
    bool exec_narrowed;   // the flags of `exec` and `masks`
    std::unordered_map<int, bool> narrowed;
    decltype(RegState::sreg_bool_b32) masks_b32;
    std::set<int> mask_only_words;   // halves of `masks` that no dword stood for

private:
    static uint32_t value_or_phi(const std::unordered_map<int, uint32_t>& values,
                                 const LoopPhi& phi);
};

// The registers a loop writes, by where their value goes.
struct LoopWrites {
    template <typename Loop>   // DivLoop or CountedLoop
    LoopWrites(const std::vector<Rdna2Inst>& ins, const Loop& L,
               const ir::cfg::StatePlacement& placement) {
        loop_join_regs(ins, L, placement, vgprs, sgprs, condition_vgprs, condition_sgprs);
        loop_scalar_may_writes(ins, L.header_pc, L.backedge_pc, scalar_may);
    }
    std::set<int> vgprs, sgprs;   // a header phi carries each
    // Those written before the exit test. They run on the exiting iteration too, so their value
    // after the loop is the check block's, not the phi's.
    std::set<int> condition_vgprs, condition_sgprs;
    std::set<int> scalar_may;   // mask-pair destinations included
};

// #3133: a loop-carried entry-M0 token has no value to seed a header phi with, and `sget` would
// supply the `uconst(0)` the token exists to withhold. Unlike an if merge, "untracked after the
// join" is not expressible here: the phi is built before the body is emitted, and its back-edge
// operand is patched from whatever the body left, so both operands would have to be fabricated.
// Logs and returns true when the loop [header_pc, backedge_pc] over `carried` would need that.
bool refuse_loop_entry_m0(RangeEmitter& walk, uint32_t header_pc, uint32_t backedge_pc,
                          const std::set<int>& carried);

// True, with a named reject line, for a Wave32 mask the loop overwrites as a scalar or whose
// lifetime the header cannot carry. Forgets the masks that are dead at the header.
bool refuse_loop_b32_masks(RangeEmitter& walk, uint32_t header_pc, uint32_t backedge_pc,
                           const std::set<int>& scalar_may_writes);

}   // namespace prosper::gpu::structured
