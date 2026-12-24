#include "gpu/recompiler/rdna2_vector_word_trace.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_loop_blanket_words.hpp"
#include "gpu/recompiler/rdna2_reg_state.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>

namespace prosper::gpu {
namespace {
std::atomic<std::FILE*> trace_out{nullptr};

// "loop(v0@3877)": the loop assumptions a word rests on, each a word and its loop header's pc.
std::string describe_roots(const std::set<uint64_t>& roots) {
    std::string text = "loop(";
    for (const uint64_t root : roots) {
        if (text.back() != '(') text += ',';
        if (arbitrary_outside_root(root)) text += "outside ";
        text += blanket_word_name(static_cast<uint16_t>(root)) + "@" + std::to_string(root >> 16);
    }
    return text + ")";
}

// "defined", "loop(...)" (defined once the loop proofs it names hold), or "missing"/"arbitrary" with the
// EXEC value outside which that is true ("everywhere" when no lane is known to be defined).
std::string describe(const RegState& rs, int reg) {
    std::string text = "v" + std::to_string(reg) + "=";
    const auto found = rs.vreg_source_marks.find(reg);
    if (found == rs.vreg_source_marks.end() || !found->second.placeholder) return text + "defined";
    const auto& mark = found->second;
    // What is left of the assumptions for the lanes of one EXEC.
    const std::string scoped = mark.scoped_complete_word && !mark.scoped_blanket_roots.empty()
                                   ? "in-%" + std::to_string(mark.outside_exec) + "-" +
                                         describe_roots(mark.scoped_blanket_roots)
                                   : std::string();
    if (!mark.hard) return text + describe_roots(mark.blanket_roots) + scoped;
    text += mark.arbitrary ? "arbitrary-" : "missing-";
    text += mark.outside_exec ? "outside-%" + std::to_string(mark.outside_exec)
                              : std::string("everywhere");
    if (!mark.blanket_roots.empty()) text += "-" + describe_roots(mark.blanket_roots);
    return text + scoped;
}

std::string describe_scalar(const RegState& rs, int reg) {
    if (reg == 253) {
        if (!rs.scc) return "scc=absent";
        if (!rs.scc_merge_placeholder) return "scc=defined";
        return rs.scc_loop_blanket.empty() ? "scc=missing"
                                           : "scc=" + describe_roots(rs.scc_loop_blanket);
    }
    const std::string text = "s" + std::to_string(reg) + "=";
    if (!rs.sreg.contains(reg)) {
        const bool vcc = (reg == 106 || reg == 107) && rs.vcc;
        const bool pair = reg > 0 && rs.sreg_bool.contains(reg - 1);
        return text + (vcc || pair || rs.sreg_bool.contains(reg) ? "mask" : "absent");
    }
    if (sreg_word_blanket_only(rs, reg)) return text + describe_roots(rs.sreg_loop_blanket.at(reg));
    return text + (sreg_word_may_be_fabricated(rs, reg) ? "missing" : "defined");
}

bool scalar_operand(const Operand& operand) {
    return operand.kind == OperandKind::SGPR ||
           (operand.kind == OperandKind::Special &&
            ((operand.value >= 106 && operand.value <= 124) || operand.value == 253));
}
}   // namespace

ScalarWordTrace::ScalarWordTrace(const RegState& state, const Rdna2Inst& instruction)
    : rs(state), in(instruction) {
    if (!trace_out.load()) return;
    line = "word pc=" + std::to_string(in.pc) + " scalar";
    for (uint32_t k = 0; k < in.n_src; ++k)
        if (scalar_operand(in.src[k])) line += " src " + describe_scalar(rs, in.src[k].value);
    if (rdna2_reads_scc_implicitly(in.fmt, in.opcode) == Rdna2Answer::Yes)
        line += " src " + describe_scalar(rs, 253);
}

ScalarWordTrace::~ScalarWordTrace() {
    std::FILE* out = trace_out.load();
    if (!out || line.empty()) return;
    std::string written;
    for_each_scalar_write(in, [&](int base, uint32_t width) {
        for (uint32_t word = 0; word < width; ++word)
            written += " " + describe_scalar(rs, base + static_cast<int>(word));
    });
    if (in.fmt == Rdna2Format::VOPC && in.dst.value == 106)
        written += " " + describe_scalar(rs, 106) + " " + describe_scalar(rs, 107);
    if (rdna2_writes_scc(in.fmt, in.opcode) == Rdna2Answer::Yes)
        written += " " + describe_scalar(rs, 253);
    if (!written.empty()) std::fprintf(out, "%s ->%s\n", line.c_str(), written.c_str());
}

LoopRootTrace::LoopRootTrace(const std::set<uint64_t>& read, const Rdna2Inst& instruction)
    : roots(read), in(instruction) {
    if (trace_out.load()) before = roots;
}

LoopRootTrace::~LoopRootTrace() {
    std::FILE* out = trace_out.load();
    if (!out || roots.size() == before.size()) return;
    std::string line = "word pc=" + std::to_string(in.pc) + " relies on";
    for (const uint64_t root : roots)
        if (!before.contains(root))
            line += " " + blanket_word_name(static_cast<uint16_t>(root)) +
                    " of loop pc=" + std::to_string(root >> 16);
    std::fprintf(out, "%s\n", line.c_str());
}

std::string scalar_word_state(const RegState& rs, int reg) {
    return trace_out.load() ? describe_scalar(rs, reg) : std::string();
}

void trace_scalar_word_join(const RegState& rs, int reg, const std::string& before) {
    std::FILE* out = trace_out.load();
    if (!out || before.empty()) return;
    const std::string after = describe_scalar(rs, reg);
    if (after != before) std::fprintf(out, "word join %s -> %s\n", before.c_str(), after.c_str());
}

void trace_broken_loop_root(const RegState& rs, uint64_t root) {
    std::FILE* out = trace_out.load();
    if (!out) return;
    const int word = static_cast<uint16_t>(root);
    std::string held;
    if (arbitrary_outside_root(root))
        held = "lanes outside its owner, " +
               describe(rs, word - kArbitraryOutsideRootOffset - kVectorBlanketBase);
    else if (vector_blanket_word(word))
        held = describe(rs, word - kVectorBlanketBase);
    else if (word < 256)
        held = describe_scalar(rs, word);
    std::fprintf(out, "loop pc=%u broke %s: %s\n", static_cast<uint32_t>(root >> 16),
                 blanket_word_name(word).c_str(), held.c_str());
}

void trace_loop_exec(const RegState& rs, uint32_t header_pc, uint32_t phi, uint32_t entry,
                     uint32_t backedge) {
    if (std::FILE* out = trace_out.load())
        std::fprintf(out, "loop pc=%u exec phi %%%u of %%%u, back edge%s\n", header_pc, phi, entry,
                     describe_exec_chain(rs, backedge).c_str());
}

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
