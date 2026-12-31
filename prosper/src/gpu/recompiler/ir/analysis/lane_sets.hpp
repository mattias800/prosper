// lane_sets.hpp -- the order on lane sets, from the static EXEC relations (ir/cfg/exec_values).
//
// The subset relation gives every EXEC value at most one parent, so the sets form a tree under
// kAllLanes and the meet of two is the narrower when they are nested and none otherwise. That
// makes every law of the lattice a law of a tree. Two things add parents to a few sets, s_wqm and a
// flag kept in a VGPR (lane_flags.hpp); a meet may then be none where a common parent is known,
// which only leaves something unproved.
//
// Nested branches that each write a word cover the lanes of several sets, no one of which holds the
// others. Such a union has a name of its own: a short list of sets, none within another.
#pragma once

#include "gpu/recompiler/ir/analysis/word_fact.hpp"
#include "gpu/recompiler/ir/analysis/known_lanes.hpp"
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
        // inverted EXEC is no complement, or a flag in a VGPR says nothing about lanes.
        bool recognize_full = true, recognize_inverted = true, follow_flags = true;
        bool known_lanes = false;   // WordFactOptions::lanes_from_zero
        LaneNumberInV0 v0 = {};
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
    // The lanes of `set` that still have a name at the entry of `block` (valid_at_entry).
    LaneSet named_at(LaneSet set, uint32_t block) const;
    // The sets a union is made of; any other set alone.
    std::vector<LaneSet> members(LaneSet set) const;
    // Every known {whole, part} with exec and part together covering whole, part within whole or, at
    // a loop that narrows its own mask, part the lanes that left it.
    struct Partition {
        LaneSet whole = kNoLanes, part = kNoLanes;
    };
    std::span<const Partition> partitions(LaneSet exec) const;

    // For the header of a loop whose EXEC only narrows: the lanes that have left, W & ~E, with E the
    // header's own EXEC. W is the EXEC every way into the loop has, or a mask the loop carries that
    // holds EXEC on every way to the header (a waterfall that takes the lanes it served out of both).
    // {W, that set}, or none.
    // Entering the loop nothing has left, so any fact holds there; the header's EXEC and the lanes
    // that left partition W, so writing under E a word known in the others makes it known in W.
    struct LoopLeft {
        LaneSet whole = kNoLanes, left = kNoLanes;
        std::map<uint32_t, LaneSet> incoming;   // W at the end of each predecessor
        std::vector<std::pair<LaneSet, LaneSet>>
            narrowed;   // {X, Y}: E and W after losing the same lanes
        LaneSet whole_on(uint32_t pred) const {
            const auto found = incoming.find(pred);
            return found == incoming.end() ? kNoLanes : found->second;
        }
    };
    // Every one of a header, the widest first: a word written before any lane leaves is known in all
    // of them, one written later only in those the loop's own mask still has.
    std::span<const LoopLeft> left_loops(uint32_t header) const;
    bool dominates(uint32_t block, uint32_t other) const;

    // A name is one dynamic instance of an EXEC value. It still names the same instance at the
    // entry of `block` only when its definition strictly dominates the block; round a loop, a
    // value defined in the body (or the header's own phi) is the previous iteration's.
    bool valid_at_entry(LaneSet set, uint32_t block) const;
    // Whether `set` names an EXEC that enables every lane, which only happens with
    // `recognize_full` off.
    bool enables_every_lane(LaneSet set) const { return set < full_.size() && full_[set]; }
    Validity validity(const WordFact& fact, LaneSet exec) const;
    // The lane of this number is in `set` whenever the wave has one (known_lanes.hpp).
    bool holds_lane(LaneSet set, int lane) const;
    // The number of the first lane of `set`, or -1 where that is not known.
    int first_lane(LaneSet set) const;

private:
    static constexpr LaneSet kFirstUnion = 1u << 30;
    static constexpr size_t kMaxMembers = 6;
    bool is_union(LaneSet set) const {
        return set >= kFirstUnion && set - kFirstUnion < unions_.size();
    }
    // within() for two sets that are neither equal nor unions nor all or none.
    bool named_within(LaneSet inner, LaneSet outer) const;
    const std::vector<bool>& wider_than(LaneSet set) const;   // its row of wider_
    // The name of the union of `sets`: the widest alone where it holds the others.
    LaneSet name_union(std::vector<LaneSet> sets) const;
    void find_full(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                   const cfg::ExecValues& values, uint32_t wave_size, bool entry_full);
    void find_inverted(std::span<const Rdna2Inst> ins, const cfg::ExecValues& values,
                       uint32_t wave_size);
    void follow_flags(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                      const cfg::ExecValues& values, uint32_t wave_size);
    void number_dominators(const cfg::GuestCfg& cfg);
    void name_loop_left(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                        const cfg::ExecValues& values, uint32_t wave_size);
    LoopLeft entered_mask(const cfg::GuestCfg& cfg, const cfg::ExecValues& values,
                          uint32_t header) const;
    LoopLeft carried_mask(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                          const cfg::ExecValues& values, uint32_t header, uint32_t wave_size) const;
    bool find_narrowed(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                       const cfg::ExecValues& values, uint32_t header, uint32_t wave_size,
                       LoopLeft& loop) const;

    std::vector<LaneSet> set_of_;   // per ExecValue id
    std::vector<bool> full_;   // per ExecValue id: it enables every lane
    std::vector<KnownLanes> known_;   // per ExecValue id
    std::vector<LaneSet> parent_;   // per ExecValue id: the set it is within
    std::vector<std::vector<LaneSet>> whole_quads_;   // per ExecValue id: what s_wqm made of it
    std::map<LaneSet, std::vector<LaneSet>> also_within_;   // lane_flags.hpp; no cycles
    std::vector<std::vector<Partition>> partitions_;
    std::vector<uint32_t> block_;   // per ExecValue id: the defining block
    std::map<uint32_t, std::vector<LoopLeft>>
        left_loops_;   // by header; the sets are named past the values
    // Per set, a bit for each set it lies in, made when it is first asked for. The solvers ask millions
    // of times, and the relation is final once the constructor is done.
    bool final_ = false;
    mutable std::vector<std::vector<bool>> wider_;
    // Named as the facts need them. Sorted, no member within another, each list once.
    mutable std::vector<std::vector<LaneSet>> unions_;
    mutable std::map<std::vector<LaneSet>, LaneSet> union_names_;
    std::vector<uint32_t> dom_in_, dom_out_;   // per block: dominator-tree interval
};

}   // namespace prosper::gpu::ir::analysis
