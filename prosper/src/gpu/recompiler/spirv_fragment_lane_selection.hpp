#pragma once
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace prosper::gpu {

struct FragmentLaneValue {
    uint32_t opcode = 0;
    // Operand ids. A Phi lists its incoming values only, in the module's order.
    std::vector<uint32_t> operands;
    std::vector<uint32_t> phi_predecessors; // a Phi's incoming blocks, parallel to `operands`
    bool word = false; // a Boolean or Int32 scalar: a Select or Copy forwards it bit for bit
    bool boolean = false;
    bool constant = false; // an ordinary scalar constant, never a specialization constant
    uint32_t literal = 0;
    // Defined whenever its operands are. False for anything that can yield an undefined or poison
    // result by itself: Undef, variable shifts, GLSL math, a cross-float bitcast without an exact
    // transport, a load, a sample.
    bool total = false;
    uint32_t block = 0;   // the defining block, or 0 for a module-scope value
};

struct FragmentLaneBlock {
    std::vector<uint32_t> phis;
    std::vector<uint32_t> uses;   // ids that anything except a Phi reads here
    std::vector<uint32_t> successors;   // a conditional branch lists its TRUE target first
    uint32_t condition = 0;   // the conditional branch's condition, or 0
    uint32_t merge = 0;   // the selection merge, or 0
    // Every instruction may become per-lane control flow: no write, exit, loop, derivative,
    // implicit-LOD sample or quad operation, and nothing with undefined BEHAVIOUR for some operand.
    bool per_lane = false;
    bool reads = false;   // it reads a buffer, an image or an Input; see the rule for reads below
};

struct FragmentLaneVote {
    uint32_t id = 0;
    uint32_t predicate = 0;
    uint32_t block = 0;
    bool only_controls_its_block = false;   // its sole use is its own block's conditional branch
};

struct FragmentLaneGraph {
    bool has_loop = false;   // any loop in the function refuses every vote
    std::unordered_map<uint32_t, FragmentLaneValue> values;
    std::unordered_map<uint32_t, FragmentLaneBlock> blocks;
    std::unordered_set<uint32_t> uniform;   // the same in every lane of the guest wave
    std::unordered_set<uint32_t> live;   // reaches a branch, store, address or output
    std::vector<FragmentLaneVote> votes;   // only those with no other certificate
};

// Certifies replacing a controlling Any(P) with the lane's OWN P (issue #5580).
//
// A lane with P true agrees with its wave's vote, so nothing changes for it. A lane with P false may
// now take the other side, so every live value at the merge must be the same on every path when P is
// false. Unlike the neutral certificate (Any -> TRUE), no lane is added to the TRUE side.
//
// When P is `mask AND u` with `u` uniform, mask true implies P == Any(P), so only mask false has to be
// compared. A vote inside the TRUE side of another certified vote is reached only by lanes whose
// outer predicate is true; if that contradicts "mask false" there is nothing to compare.
//
// Reads (ADR 0039): no lane may run a read that the guest would have skipped. A one-arm skip on the
// TRUE side only loses lanes, so it may hold them. The FALSE side gains the lanes compared above, so a
// two-sided selection may hold them only when there are no such lanes.
//
// Returns the certified vote ids. Each certificate holds whatever the other votes evaluate to,
// except the nesting argument, which uses only votes certified before it.
std::unordered_set<uint32_t> prove_fragment_lane_selections(const FragmentLaneGraph& graph);

}   // namespace prosper::gpu
