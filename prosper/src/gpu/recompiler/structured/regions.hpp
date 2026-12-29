#pragma once
// regions.hpp -- emits a program as nested structured ifs and loops.
#include "gpu/recompiler/ir/cfg/structured_if_cursor.hpp"
#include "gpu/recompiler/ir/cfg/structured_loop_cursor.hpp"
#include "gpu/recompiler/structured/loop_full_masks.hpp"
#include "gpu/recompiler/structured/routes.hpp"

#include <optional>
#include <set>
#include <unordered_set>

namespace prosper::gpu::structured {

// Structured IFs consume guarded tree preorder and one phi per write live after the merge.
// A cursor owns the branch position; recursive arm emission keeps RegState threaded
// in its existing order. CONFIDENCE: MED-HIGH, guarded by corpus/execution checks.
class RegionEmitter {
public:
    // `detector_refused`: the forward-if scan met control flow it does not model.
    // `compute_wave_votes`: compute EXEC/VCC branches may take a guest-wave vote where they stand.
    RegionEmitter(RangeEmitter& walk, const ir::cfg::StatePlacement& placement,
                  const std::vector<ForwardIf>& branches, const std::vector<DivLoop>& loops,
                  const ir::cfg::RegionPolicy& loop_policy, bool detector_refused,
                  bool compute_wave_votes);

    // `cont` = the pc control flows to after `hi` — the enclosing construct's merge chain. An
    // if/else whose merge ESCAPES the current region (the shared-outer-merge cascade) is legal
    // only when it targets exactly this continuation (no skipped instructions); anything else
    // rejects, fail-visible. Fragment EXEC/VCC branches vote over the enforced wave64; compute
    // uses its exact guest-wave reduction paths. Either may enter/leave with EXEC narrowed, and
    // EXEC is phi'd across the merge like any other value.
    bool emit(uint32_t lo, uint32_t hi, uint32_t cont);
    // Emits the whole program.
    bool emit_program();

private:
    bool emit_loop(const DivLoop& L);
    // The region before the exit test. `loop_entry_exec` is EXEC in the preheader.
    bool emit_loop_condition(const DivLoop& L, uint32_t loop_entry_exec);
    // The region after it. `wave_continue` gathers the wave votes that break out of the loop.
    bool emit_loop_body(const DivLoop& L, uint32_t& wave_continue);
    // Consumes the branch. False when its condition cannot be represented here.
    bool take_branch(const ForwardIf& F);
    uint32_t branch_condition(const ForwardIf& F);
    // The continue predicate of the enclosing loop so far, 0 outside a loop, and its value where two
    // paths of the body meet.
    uint32_t loop_continue() const;
    void join_loop_continue(uint32_t left, uint32_t left_block, uint32_t right,
                            uint32_t right_block);
    std::optional<std::set<int>> dead_one_word_masks(const std::unordered_set<int>& other,
                                                     uint32_t branch_pc, uint32_t merge_pc);
    bool emit_one_arm(const ForwardIf& F, uint32_t exec_cond);
    // `resume` is where the enclosing region continues.
    bool emit_two_arms(const ForwardIf& F, uint32_t exec_cond, uint32_t hi, uint32_t cont,
                       uint32_t& resume);

    // Whether taking F's skipped edge leaves the loop being emitted, so that its back edge is only
    // reached through F's arm.
    bool leaves_active_loop(const ForwardIf& F) const;
    void define_words_of_empty_vcc();

    // What is known about the SGPR words on the back edge of the loop being emitted, for the words
    // a break's join knows less about: the end of the arm that did not leave.
    using BackedgeWords = std::map<int, ScalarSourceMarks>;
    static void record_backedge_words(BackedgeWords& words, const RegState& rs,
                                      const std::set<int>& registers);

    RangeEmitter& walk;
    const ir::cfg::StatePlacement& placement;
    ir::cfg::StructuredIfCursor if_cursor;
    ir::cfg::StructuredLoopCursor loop_cursor;   // pc order
    const bool compute_wave_votes;
    const DivLoop* active_direct_wave_loop_ = nullptr;
    uint32_t* active_direct_wave_continue_ = nullptr;
    BackedgeWords backedge_words_;
    std::optional<BackedgeMasks> backedge_masks_;   // recorded and cleared with the words
};

// Finds fragment loop masks whose bits can be seeded before the loop, for RangeEmitter.
void find_fragment_mask_seeds(RangeEmitter& walk, const std::vector<DivLoop>& loops);

}   // namespace prosper::gpu::structured
