#include "gpu/recompiler/rdna2_vector_word_trace.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_reg_state.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>

namespace prosper::gpu {
namespace {
std::atomic<std::FILE*> trace_out{nullptr};

// "defined", "loop" (defined once the loop proofs it names hold), or "missing"/"arbitrary" with the
// EXEC value outside which that is true ("everywhere" when no lane is known to be defined).
std::string describe(const RegState& rs, int reg) {
    std::string text = "v" + std::to_string(reg) + "=";
    const auto found = rs.vreg_source_marks.find(reg);
    if (found == rs.vreg_source_marks.end() || !found->second.placeholder) return text + "defined";
    const auto& mark = found->second;
    if (!mark.hard) return text + "loop";
    text += mark.arbitrary ? "arbitrary-" : "missing-";
    return text + (mark.outside_exec ? "outside-%" + std::to_string(mark.outside_exec)
                                     : std::string("everywhere"));
}
}   // namespace

void set_vector_word_trace(std::FILE* out) {
    trace_out.store(out);
}

void trace_vector_word_update(const RegState& rs, const Rdna2Inst& in, const char* reason) {
    if (std::FILE* out = trace_out.load())
        std::fprintf(out, "word pc=%u %s %s\n", in.pc, reason, describe(rs, in.dst.value).c_str());
}

VectorWordTrace::VectorWordTrace(const RegState& state, const Rdna2Inst& instruction)
    : rs(state), in(instruction) {
    if (!trace_out.load()) return;
    line = "word pc=" + std::to_string(in.pc) + " exec=%" + std::to_string(rs.exec);
    for (uint32_t k = 0; k < in.n_src; ++k)
        for (uint32_t word = 0; word < vector_provenance_source_span(in, k); ++word)
            line += " src " + describe(rs, in.src[k].value + static_cast<int>(word));
    for (uint32_t word = 0; word < rdna2_vgpr_write_count(in); ++word)
        line += " old " + describe(rs, in.dst.value + static_cast<int>(word));
}

VectorWordTrace::~VectorWordTrace() {
    std::FILE* out = trace_out.load();
    const uint32_t count = rdna2_vgpr_write_count(in);
    if (!out || line.empty() || !count) return;
    line += " ->";
    for (uint32_t word = 0; word < count; ++word)
        line += " " + describe(rs, in.dst.value + static_cast<int>(word));
    std::fprintf(out, "%s\n", line.c_str());
}
}   // namespace prosper::gpu
