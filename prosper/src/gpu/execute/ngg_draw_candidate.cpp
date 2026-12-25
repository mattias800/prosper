// ngg_draw_candidate.cpp -- see ngg_draw_candidate.hpp.
#include "gpu/execute/ngg_draw_candidate.hpp"

#include "gpu/recompiler/compute_wave_route.hpp"
#include "gpu/recompiler/ngg_export_record.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace prosper::gpu {

NggCandidate classify_ngg_candidate(const NggCandidateFacts& facts) {
    NggCandidate out;
    const bool merged = std::strcmp(facts.ngg_class, "merged-gs") == 0;
    out.vs_alone = std::strcmp(facts.ngg_class, "ngg-vs") == 0;
    out.of_class = facts.vertex_failed && (merged || out.vs_alone);
    if (!out.of_class) return out;
    // A program without a GS may be its own primitive shader, and a program may hold both halves; every
    // other shape needs them linked.
    const bool linked = facts.chained || (!facts.fused && (out.vs_alone || facts.whole_program));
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

bool ngg_program_is_whole(const uint32_t* code, size_t dwords) {
    std::vector<Rdna2Inst> program;
    if (!code || !dwords || !rdna2_walk(code, dwords, program)) return false;
    constexpr uint32_t kSendMsg = 0x10, kGsAllocReq = 9;
    bool allocates = false, exports_primitive = false, stores = false, loads = false;
    for (const Rdna2Inst& in : program) {
        allocates |= in.fmt == Rdna2Format::SOPP && in.opcode == kSendMsg &&
                     (static_cast<uint16_t>(in.simm16) & 0xfu) == kGsAllocReq;
        exports_primitive |= in.fmt == Rdna2Format::EXP && in.exp_target == kExpTargetPrim;
        if (in.fmt != Rdna2Format::DS) continue;
        // A load before the first store in the text reads another program's words.
        if (ds_opcode_is_lds_write(in.opcode))
            stores = true;
        else
            loads |= !stores;
    }
    return allocates && exports_primitive && !loads;
}

bool first_ngg_refusal_report(uint64_t program, const char* rule) {
    static std::mutex mutex;
    static std::set<std::pair<uint64_t, std::string>> reported;
    const std::lock_guard lock(mutex);
    return reported.size() < 32 && reported.emplace(program, rule).second;
}

}   // namespace prosper::gpu
