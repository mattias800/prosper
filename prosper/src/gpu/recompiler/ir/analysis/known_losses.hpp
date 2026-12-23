// known_losses.hpp -- the closed list of facts the older models lose, and the ablation that takes
// each away from the analysis. A verdict of the analysis that is better than an older model's is
// explained only when one of them, alone, makes it no better.
//
// ADR 0038 names the losses; two were added when step 8b's census was reviewed (AGENTS.md).
#pragma once

#include "gpu/recompiler/ir/analysis/word_facts.hpp"

#include <array>

namespace prosper::gpu::ir::analysis {

struct KnownLoss {
    const char* reason;
    WordFactAblations ablate;
    // The same loss as the dispatcher makes it, where its state crosses every block boundary.
    const char* in_dispatcher = reason;
    bool dispatcher_only = false;
};

// The first that explains a case names it, so the narrowest comes first and the widest last.
inline constexpr std::array<KnownLoss, 10> kKnownLosses{{
    {"result the old model has no rule for", {.unruled_results = true}},
    {"a VGPR is written one half at a time", {.whole_vgprs = true}},
    {"written under an EXEC that is Arbitrary", {.as_good_as_exec = true}},
    {"an inverted EXEC is not known to be the complement", {.inverted_exec_unknown = true}},
    {"owner dropped at a reload",
     {.drop_owners_at_entries = true},
     "relay coarsened to four flags"},
    {"single-pass loop check", {.loop_written_hard = true}},
    {"two-sided owner needed", {.one_sided = true}},
    {"an all-lanes EXEC given an owner and lost at a join", {.full_exec_owner_lost = true}},
    // The word lost that way decides a v_cmpx, and what is written under its EXEC is lost with it.
    {"an all-lanes EXEC lost at a join, then an EXEC that is Arbitrary",
     {.full_exec_owner_lost = true, .as_good_as_exec = true}},
    // active_vector_sources_defined wants an image address among the words it lists for the current
    // EXEC, and a word no relay ever touched is in no such list. Letting pc 315 of compute
    // cs_7ec241ad409c4d78577399ab through that check is what made its pc 353 Defined. Last:
    // it takes away every such read, listed or not, so it may only speak where nothing else does.
    {"an image read at an address the plan does not list",
     {.image_address_not_listed = true},
     "an image read at an address the plan does not list",
     /*dispatcher_only=*/true},
}};

}   // namespace prosper::gpu::ir::analysis
