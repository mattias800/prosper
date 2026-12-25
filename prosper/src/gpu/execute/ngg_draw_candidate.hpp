// ngg_draw_candidate.hpp -- is a draw the per-vertex path just refused one for the merged-NGG
// subgroup path (#3135), and if it is of that class but cannot be tried, why not.
//
// The question is asked only for a draw that is lost otherwise. Every draw with primitive
// generation is of the class, so every one of them gets a named answer: the lost-draws census and
// the [ngg-refused] line print it. Before this, a merged program whose two halves were not linked
// was compiled as its GS half alone, refused there, and listed as a bare "recompile".
#pragma once

#include <cstddef>
#include <cstdint>

namespace prosper::gpu {

struct NggCandidateFacts {
    const char* ngg_class = "legacy";   // ngg_stage_class
    bool vertex_failed = false;   // no per-vertex module, and no owned-wave stage took it
    bool chained = false;   // front half and main are linked (a proven s_setpc prolog)
    bool fused = false;   // AGC fused another program behind the bound one
    // A continuation is recorded for the bound program, or PGM_GS names another one. PGM_GS is
    // sticky, so without a GS stage this says nothing: only `fused` makes such a program a half.
    bool names_back_half = false;
    // Why the two halves are not linked (VertexPrologInfo::refusal, or a missing source window).
    const char* link_refusal = nullptr;
    bool whole_program = false;   // ngg_program_is_whole of the bound program
    bool owned_fragment = false;
    bool scalar_bank = false;
    bool fragment_refused = false;
    bool dcc_decompress = false;
};

struct NggCandidate {
    bool of_class = false;   // a lost NGG draw: it has a reason or it is tried
    bool vs_alone = false;   // NGG without a GS (#3135 P7)
    const char* not_tried = nullptr;   // a static rule name; null when the path is tried
    bool tried() const { return of_class && !not_tried; }
};

NggCandidate classify_ngg_candidate(const NggCandidateFacts& facts);

// Both halves of a merged program compiled as one (Astro Bot's lens sprites): it allocates and exports
// its primitives itself, and any group-shared word it reads it can have written itself. A geometry half
// alone reads what an ES half stored.
bool ngg_program_is_whole(const uint32_t* code, size_t dwords);

// True the first time this (program, rule) pair is reported, at most 32 pairs per process.
bool first_ngg_refusal_report(uint64_t program, const char* rule);

}   // namespace prosper::gpu
