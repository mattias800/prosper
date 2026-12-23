// overwritten_numbers.hpp -- scalar registers that a region writes only as lane masks.
//
// loop_written_regs lists the registers whose dword a region may write. A compare into an SGPR pair,
// the high word of S_NOT_B64 and the like leave no dword, so a join over that list made no phi for
// them, and the code after the join went on with the number the register held before the region:
// `s14 = 9; loop { read s14; v_cmp s[14:15] }` read 9 on every trip.
//
// Such a register gets a phi when it held a number before the region. The edge that wrote the mask
// has no dword to give and says so (rdna2_lost_scalar_words.hpp). A register without a number before
// the region leaves it without one: a lowering inside may have made a number, on one path only.
#pragma once
#include "gpu/recompiler/structured/range_emitter.hpp"

#include <cstdint>
#include <set>
#include <unordered_map>

namespace prosper::gpu::structured {

class OverwrittenNumbers {
public:
    explicit OverwrittenNumbers(const RangeEmitter& walk) : walk_(walk) {}

    // Before the region, for each range [lo, hi) of it: adds what the join has to carry to
    // `carried`. A compare writes VCC too, in a nested region as well.
    void add_range(uint32_t lo, uint32_t hi, std::set<int>& carried);
    // For a loop [lo, hi) that opens a phi for each lane mask: a pair that is a mask at entry, and that
    // the loop writes as a mask only, is carried as a mask only. A read of a pair as a mask takes its
    // number first, and the back-edge may have none. Drops the number from `entry` and from the
    // registers that get a phi.
    void prefer_masks(uint32_t lo, uint32_t hi, RegState& entry, std::set<int>& carried);
    // The registers that the condition region [lo, hi) overwrites.
    void add_condition(uint32_t lo, uint32_t hi, std::set<int>& condition) const;
    // At the end of a loop's check block.
    void note_check(const RegState& check);

    // At the end of each edge into an if's join; `carried` are the registers that get a phi there.
    void note_edge(const RegState& edge, const std::set<int>& carried);
    void leave_if(RegState& joined) const;
    // `only_from_check`: the body does not reach the exit on another way.
    void leave_loop(RegState& joined, bool only_from_check) const;

private:
    template <typename Visit>
    void visit_words(uint32_t lo, uint32_t hi, Visit&& visit) const;

    const RangeEmitter& walk_;
    std::set<int> carried_;
    // Without a phi: they held no number before the region, so one made inside is on one path only.
    std::set<int> others_;
    std::set<int> lost_on_an_edge_;
    std::unordered_map<int, uint32_t> others_at_check_;
};

}   // namespace prosper::gpu::structured
