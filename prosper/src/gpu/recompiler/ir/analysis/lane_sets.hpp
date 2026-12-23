// lane_sets.hpp -- the order on lane sets, from the static EXEC relations (ir/cfg/exec_values).
//
// The subset relation gives every EXEC value at most one parent, so the sets form a tree under
// kAllLanes and the meet of two is the narrower when they are nested and none otherwise. That
// makes every law of the lattice a law of a tree.
#pragma once

#include "gpu/recompiler/ir/analysis/word_fact.hpp"
#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <map>
#include <span>
#include <vector>

namespace prosper::gpu::ir::analysis {

class LaneSets {
public:
    struct Options {
        uint32_t wave_size = 64;
        // EXEC at the region's entry enables every lane the region was entered with (it is not a
        // phase or a suffix resumed under a narrowed mask).
        bool entry_full = true;
        // WordFactAblations. Off: an EXEC that enables every lane is named like any other, and an
        // inverted EXEC is no complement.
        bool recognize_full = true, recognize_inverted = true;
    };
    LaneSets(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
             const cfg::ExecValues& values, const Options& options);

    // The set an EXEC value enables. kNone (no value known) is none: nothing is proved in it.
    LaneSet of(uint32_t exec_value) const;
    bool within(LaneSet inner, LaneSet outer) const;
    LaneSet meet(LaneSet a, LaneSet b) const;
    WordFact join(const WordFact& a, const WordFact& b) const;
    // The lanes of `old` and `exec`, or a subset of them that is at least `exec`. Recognizes the
    // second arm of a partition: exec = whole & ~part with part within old covers whole.
    LaneSet unite(LaneSet old, LaneSet exec) const;
    // {whole, part} when exec = whole & ~part and part lies within whole; both none otherwise.
    struct Partition {
        LaneSet whole = kNoLanes, part = kNoLanes;
    };
    Partition partition(LaneSet exec) const;

    // For the header of a loop whose EXEC only narrows: the lanes that have left, W & ~E, with W
    // the EXEC every way into the loop has and E the header's own. {W, that set}, or none.
    // Entering the loop nothing has left, so any fact holds there; the header's EXEC and the lanes
    // that left partition W, so writing under E a word known in the others makes it known in W.
    struct LoopLeft {
        LaneSet whole = kNoLanes, left = kNoLanes;
    };
    LoopLeft left_loop(uint32_t header) const;
    bool dominates(uint32_t block, uint32_t other) const;

    // A name is one dynamic instance of an EXEC value. It still names the same instance at the
    // entry of `block` only when its definition strictly dominates the block; round a loop, a
    // value defined in the body (or the header's own phi) is the previous iteration's.
    bool valid_at_entry(LaneSet set, uint32_t block) const;
    // Whether `set` names an EXEC that enables every lane, which only happens with
    // `recognize_full` off.
    bool enables_every_lane(LaneSet set) const { return set < full_.size() && full_[set]; }
    Validity validity(const WordFact& fact, LaneSet exec) const;

private:
    void find_full(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                   const cfg::ExecValues& values, uint32_t wave_size, bool entry_full);
    void find_inverted(std::span<const Rdna2Inst> ins, const cfg::ExecValues& values,
                       uint32_t wave_size);
    void number_dominators(const cfg::GuestCfg& cfg);
    void name_loop_left(const cfg::GuestCfg& cfg, const cfg::ExecValues& values);

    std::vector<LaneSet> set_of_;   // per ExecValue id
    std::vector<bool> full_;   // per ExecValue id: it enables every lane
    std::vector<LaneSet> parent_;   // per ExecValue id: the set it is within
    std::vector<std::vector<LaneSet>> whole_quads_;   // per ExecValue id: what s_wqm made of it
    std::vector<Partition> partition_;
    std::vector<uint32_t> block_;   // per ExecValue id: the defining block
    std::map<uint32_t, LoopLeft> left_loop_;   // by header; the sets are named past the values
    std::vector<uint32_t> dom_in_, dom_out_;   // per block: dominator-tree interval
};

}   // namespace prosper::gpu::ir::analysis
