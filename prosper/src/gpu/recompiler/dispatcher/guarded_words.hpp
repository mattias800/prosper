// guarded_words.hpp -- which scalar words are missing only when a tested register is zero.
//
//     s_and_b32 s38, s36, 0x2000
//     s_cbranch_scc0 L              // s38 == 0 on this edge
//     s_lshr_b32 s41, s15, 16
//  L: s_cmp_lg_u32 s38, 0
//     s_cselect_b32 s34, s41, 7     // reads s41 only when s38 != 0, so only when it was written
//
// At L nothing wrote s41 on one path, so the word is arbitrary there. The guard records that this
// is only so when s38 is zero, and a select under the same test then has a defined result
// (PPSA08709 0x4900f01600 and six programs of its family).
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <functional>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace prosper::gpu::dispatcher {

struct GuardedWords {
    // The word may be missing, but then every register of the set is zero. Never an empty set.
    std::map<int, std::set<int>> zero_when_missing;
    std::set<int> zero;   // registers that hold zero here
    // SCC == (reg != 0), or its inverse. It lives inside one block.
    struct Test {
        int reg;
        bool set_when_nonzero;
        bool operator==(const Test&) const = default;
    };
    std::optional<Test> test;
    bool operator==(const GuardedWords&) const = default;
};

// What the solver knows about the words before the instruction.
struct GuardWordFacts {
    std::function<bool(int)> stored;    // the variable holds what the last writer wrote
    std::function<bool(int)> genuine;   // stored, and written on every path
    bool definite_scc = false;
};

// What one instruction does to the guards, decided on the state before it.
struct GuardStep {
    bool selects_defined = false;   // an s_cselect_b32 whose missing source is never the result
    std::set<int> result;           // the guard of the result; empty: none
    std::optional<GuardedWords::Test> test;
};
GuardStep plan_guard_step(const GuardedWords& guards, const Rdna2Inst& in,
                          const GuardWordFacts& facts);
// `writes` are the scalar ranges the instruction writes, `written` answers for the state after it.
void apply_guard_step(GuardedWords& guards, const Rdna2Inst& in, const GuardStep& step,
                      const std::vector<std::pair<int, uint32_t>>& writes,
                      const GuardWordFacts& written);
// The state on the edge from the block that ends in `terminator` to `successor`.
GuardedWords guards_on_edge(const GuardedWords& guards, const Rdna2Inst* terminator,
                            uint32_t successor);

// One side of a control-flow join.
struct GuardJoinSide {
    const GuardedWords& guards;
    std::function<bool(int)> stored, genuine;
};
// Meets two sides. `keep` receives the words that only one side stored and whose guard survived.
GuardedWords join_guards(const GuardJoinSide& left, const GuardJoinSide& right,
                         const std::function<bool(int)>& admissible, std::set<int>& keep);

}   // namespace prosper::gpu::dispatcher
