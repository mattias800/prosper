// See rdna2_loop_arbitrary_carry.hpp.
#include "gpu/recompiler/rdna2_loop_blanket_words.hpp"
#include "gpu/recompiler/rdna2_loop_arbitrary_carry.hpp"

#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

namespace prosper::gpu {
namespace {

bool any_in(const std::set<uint64_t>& roots, const std::set<uint64_t>& set) {
    return std::any_of(roots.begin(), roots.end(),
                       [&](uint64_t root) { return set.contains(root); });
}

using OwedRoots = std::map<uint64_t, std::set<uint64_t>>;

// Reading a word reads what its assumption owes.
void add_owed_roots(std::set<uint64_t>& roots, const OwedRoots& owed) {
    std::vector<uint64_t> open(roots.begin(), roots.end());
    while (!open.empty()) {
        const auto owes = owed.find(open.back());
        open.pop_back();
        if (owes == owed.end()) continue;
        for (const uint64_t root : owes->second)
            if (roots.insert(root).second) open.push_back(root);
    }
}

// The assumptions of the loops inside this one follow what they owe: one that owes a broken
// assumption is broken, one that owes a weak one is weak, or broken where it holds a scalar or a
// strong read needed the definedness.
bool settle_inner_roots(LoopRootVerdicts& verdict, const SpirvCompute& b, uint32_t header_pc) {
    bool grew = false;
    for (const auto& [root, owes] : b.loop_blanket_roots_owed) {
        if (root >> 16u == header_pc || verdict.violated.contains(root)) continue;
        const bool weak = any_in(owes, verdict.weak);
        if (any_in(owes, verdict.violated) ||
            (weak && (!vector_blanket_word(static_cast<int>(root & 0xffffu)) ||
                      b.loop_blanket_roots_strong.contains(root)))) {
            verdict.weak.erase(root);
            grew = verdict.violated.insert(root).second || grew;
        } else if (weak) {
            grew = verdict.weak.insert(root).second || grew;
        }
    }
    return grew;
}

// What the header's promise about `word` rests on. A word it called defined inside an owner, brought
// back defined there, needs nothing that is only about lanes outside an owner: the root for those
// lanes answers for them.
std::set<uint64_t> promise_roots(const RegState& rs, const ScalarSourceMarks& back,
                                 const std::map<int, uint32_t>& confined, int word) {
    std::set<uint64_t> roots = back.blanket_roots;
    const auto owner = confined.find(word);
    if (back.hard && owner != confined.end() &&
        vector_word_defined_in_exec(rs, back, owner->second))
        std::erase_if(roots, arbitrary_outside_root);
    return roots;
}

}   // namespace

LoopRootVerdicts loop_root_verdicts(const SpirvCompute& b, const RegState& rs, uint32_t header_pc,
                                    const std::map<int, std::set<uint64_t>>& carried,
                                    const std::map<int, uint32_t>& confined,
                                    const std::set<int>& arbitrary, bool weak_allowed,
                                    const std::map<int, ScalarSourceMarks>& backedge) {
    LoopRootVerdicts verdict;
    add_owed_roots(b.loop_blanket_roots_read, b.loop_blanket_roots_owed);
    add_owed_roots(b.loop_blanket_roots_strong, b.loop_blanket_roots_owed);
    for (const auto& entry : carried) {
        const int word = entry.first;
        const uint64_t root = blanket_root(header_pc, word);
        const auto known = backedge.find(word);
        const int held = arbitrary_outside_root(root) ? word - kArbitraryOutsideRootOffset : word;
        const auto back = known != backedge.end() ? known->second : carried_word_marks(rs, held);
        auto& owed = b.loop_blanket_roots_owed[root];
        const auto roots = arbitrary_outside_root(root) ? back.blanket_roots
                                                        : promise_roots(rs, back, confined, word);
        owed.insert(roots.begin(), roots.end());
        owed.insert(back.scoped_blanket_roots.begin(), back.scoped_blanket_roots.end());
        owed.erase(root);
        if (owed.empty()) b.loop_blanket_roots_owed.erase(root);
    }
    for (bool grew = true; grew;) {
        grew = settle_inner_roots(verdict, b, header_pc);
        for (const auto& entry : carried) {
            const int word = entry.first;
            const uint64_t root = blanket_root(header_pc, word);
            if (verdict.violated.contains(root)) continue;
            if (arbitrary_outside_root(root)) {
                // CONFIDENCE: MED -- a confined arbitrary header word's other lanes: the back edge
                // keeps them arbitrary unless it brings in a hard lane (#5193).
                const auto back = carried_word_marks(rs, word - kArbitraryOutsideRootOffset);
                if (back.placeholder && ((back.hard && !back.arbitrary) ||
                                         any_in(back.blanket_roots, verdict.violated)))
                    grew = verdict.violated.insert(root).second || grew;
                continue;
            }
            const auto known = backedge.find(word);
            const auto back =
                known != backedge.end() ? known->second : carried_word_marks(rs, word);
            if (!back.placeholder) continue;
            const auto owner = confined.find(word);
            const bool defined =
                !back.hard ||
                (owner != confined.end() && vector_word_defined_in_exec(rs, back, owner->second));
            const bool arbitrary_back = vector_blanket_word(word) && back.hard && back.arbitrary;
            const auto roots = promise_roots(rs, back, confined, word);
            bool violated = any_in(roots, verdict.violated);
            bool weak = false;
            if (!violated && arbitrary.contains(word)) {
                // CONFIDENCE: MED -- the header already promised only "defined or arbitrary"
                // (#5193): a defined or arbitrary back edge keeps it, a hard lane breaks it.
                violated = !defined && !arbitrary_back;
            } else if (!violated) {
                // CONFIDENCE: MED -- the header promised DEFINED. An arbitrary back edge, or one
                // defined only under a weakly held root, keeps the weaker promise every read that
                // needed no more than "no hard lane" relied on (fresh predicates, bounded reads).
                weak = defined ? any_in(roots, verdict.weak) : arbitrary_back;
                violated = !defined && !arbitrary_back;
                // A scalar word holds no arbitrary value, and a strong read (an unbounded or
                // writing address, a vector value read into a scalar) needed the definedness.
                if (weak && (!vector_blanket_word(word) || !weak_allowed ||
                             b.loop_blanket_roots_strong.contains(root))) {
                    weak = false;
                    violated = true;
                }
            }
            if (violated) {
                verdict.weak.erase(root);
                grew = verdict.violated.insert(root).second || grew;
            } else if (weak) {
                grew = verdict.weak.insert(root).second || grew;
            }
        }
    }
    return verdict;
}

void strip_arbitrary_outside_roots(ScalarSourceMarks& marks, const std::set<uint64_t>& violated) {
    bool broken = false;
    const auto drop = [&](uint64_t root) {
        const bool hit = arbitrary_outside_root(root) && violated.contains(root);
        broken = broken || hit;
        return hit;
    };
    std::erase_if(marks.blanket_roots, drop);
    std::erase_if(marks.scoped_blanket_roots, drop);
    if (!broken) return;
    // The lanes outside an owner may be hard after all; the owner's own proof is untouched.
    marks.arbitrary = false;
    if (marks.hard && !marks.outside_exec) marks.blanket_roots.clear();
}

void weaken_vector_word_roots(ScalarSourceMarks& marks, const std::set<uint64_t>& weak) {
    if (!marks.placeholder || !any_in(marks.blanket_roots, weak)) return;
    if (marks.hard && !marks.outside_exec) return;   // already hard, or arbitrary with obligations
    // CONFIDENCE: MED -- a soft mark's lanes were defined under the roots, now defined or
    // arbitrary; a confined hard mark's active domain relied on them the same way, which its
    // confined form cannot express, so it loses the owner (its outside lanes decide arbitrary).
    // Clean data loaded at an address under such a root keeps its mark: the address read was
    // bounded (note_memory_address made every other read strong), so the value is one hardware
    // could have loaded.
    const bool arbitrary = !marks.hard || marks.arbitrary;
    marks.hard = true;
    marks.arbitrary = arbitrary;
    marks.outside_exec = 0;
    marks.scoped_complete_word = false;
    marks.blanket_roots.insert(marks.scoped_blanket_roots.begin(),
                               marks.scoped_blanket_roots.end());
    marks.scoped_blanket_roots.clear();
    if (!arbitrary) marks.blanket_roots.clear();
}

bool loop_may_hold_weakly(const std::vector<Rdna2Inst>& ins, uint32_t lo, uint32_t hi) {
    constexpr uint32_t kVop1ReadFirstLane = 0x02;
    constexpr uint32_t kVop3ReadFirstLane = 0x182;
    constexpr uint32_t kVop3ReadLane = 0x360;
    return std::none_of(ins.begin(), ins.end(), [&](const Rdna2Inst& in) {
        return in.pc >= lo && in.pc < hi &&
               ((in.fmt == Rdna2Format::VOP1 && in.opcode == kVop1ReadFirstLane) ||
                (in.fmt == Rdna2Format::VOP3 &&
                 (in.opcode == kVop3ReadFirstLane || in.opcode == kVop3ReadLane)));
    });
}

std::set<int> retry_gate(SpirvCompute& b, const std::vector<Rdna2Inst>& ins, const DivLoop& loop,
                         const LoopExecSubset& proof) {
    std::set<int> reads;
    if (!b.is_compute || proof.admitted() || loop.bottom_tested) return reads;
    // CONFIDENCE: HIGH (conservative) -- keeps the existing refusal that selects the retry.
    b.strict_loop_condition = {loop.header_pc, loop.exit_branch_pc};
    for (const auto& in : ins) {
        if (in.pc < loop.header_pc || in.pc >= loop.exit_branch_pc) continue;
        for (uint32_t source = 0; source < in.n_src; ++source)
            for (uint32_t word = 0; word < vector_provenance_source_span(in, source); ++word)
                reads.insert(in.src[source].value + static_cast<int>(word));
    }
    return reads;
}

}   // namespace prosper::gpu
