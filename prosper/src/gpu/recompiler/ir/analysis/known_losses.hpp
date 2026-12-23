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
};

// The first that explains a case names it, so the narrowest comes first and the widest last.
inline constexpr std::array<KnownLoss, 5> kKnownLosses{{
    {"result the old model has no rule for", {.unruled_results = true}},
    {"owner dropped at a reload",
     {.drop_owners_at_entries = true},
     "relay coarsened to four flags"},
    {"single-pass loop check", {.loop_written_hard = true}},
    {"two-sided owner needed", {.one_sided = true}},
    {"an all-lanes EXEC given an owner and lost at a join", {.full_exec_owner_lost = true}},
}};

}   // namespace prosper::gpu::ir::analysis
