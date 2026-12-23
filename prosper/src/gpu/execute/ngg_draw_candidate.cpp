// ngg_draw_candidate.cpp -- see ngg_draw_candidate.hpp.
#include "gpu/execute/ngg_draw_candidate.hpp"

#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <utility>

namespace prosper::gpu {

NggCandidate classify_ngg_candidate(const NggCandidateFacts& facts) {
    NggCandidate out;
    const bool merged = std::strcmp(facts.ngg_class, "merged-gs") == 0;
    out.vs_alone = std::strcmp(facts.ngg_class, "ngg-vs") == 0;
    out.of_class = facts.vertex_failed && (merged || out.vs_alone);
    if (!out.of_class) return out;
    // A program without a GS may be its own primitive shader; every other shape needs both halves.
    const bool linked = facts.chained || (out.vs_alone && !facts.fused);
    if (!linked)
        out.not_tried = !facts.fused && !facts.names_back_half ? "ngg-no-back-half"
                        : facts.link_refusal                   ? facts.link_refusal
                                                               : "ngg-halves-not-linked";
    else if (facts.owned_fragment)
        out.not_tried = "ngg-owned-fragment";
    else if (facts.scalar_bank)
        out.not_tried = "ngg-scalar-bank";
    else if (facts.fragment_refused)
        out.not_tried = "ngg-fragment-refused";
    else if (facts.dcc_decompress)
        out.not_tried = "ngg-dcc-decompress";
    return out;
}

bool first_ngg_refusal_report(uint64_t program, const char* rule) {
    static std::mutex mutex;
    static std::set<std::pair<uint64_t, std::string>> reported;
    const std::lock_guard lock(mutex);
    return reported.size() < 32 && reported.emplace(program, rule).second;
}

}   // namespace prosper::gpu
