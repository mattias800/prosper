#include "gpu/recompiler/rdna2_loop_blanket_words.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include <algorithm>
#include <string>
#include <vector>
#include <cstdint>
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_placeholder_origin_trace.hpp"
#include "gpu/recompiler/rdna2_reg_state.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

namespace prosper::gpu {
namespace {
PlaceholderRoots describe(const PlaceholderOriginProgram* program, uint32_t pc,
                          const std::vector<PlaceholderWord>& words) {
    PlaceholderRoots roots;
    if (program) {
        const detail::PlaceholderOriginTrace trace(*program);
        // A second unloaded operand cannot hide a different operand's lost definition.
        for (auto word : words) {
            const auto incoming = trace.before(pc, {word});
            roots.insert(incoming.begin(), incoming.end());
        }
        return roots;
    }
    for (auto word : words) roots.insert({PlaceholderOrigin::UnknownLaunch, word});
    return roots;
}
} // namespace

void name_arbitrary_scalars(PlaceholderRoots& roots, const PlaceholderOriginProgram& program,
                            uint32_t pc) {
    if (roots.empty() || !program.observations ||
        !program.observations->arbitrary_scalar_reads.contains(pc))
        return;
    if (!std::ranges::all_of(roots, [&](const PlaceholderRoot& root) {
            return root.origin == PlaceholderOrigin::LostDefinition && root.pc == pc &&
                   root.word.file != PlaceholderFile::Vector;
        }))
        return;
    const PlaceholderWord word = roots.begin()->word;
    roots = {{PlaceholderOrigin::Unloaded, word, pc}};
}

PlaceholderRoots fresh_placeholder_roots(const RegState& rs, const Rdna2Inst& in,
                                         const PlaceholderOriginProgram* fallback,
                                         const std::set<int>& not_hard) {
    std::vector<PlaceholderWord> words;
    PlaceholderRoots known;
    for (uint32_t k = 0; k < in.n_src; ++k) {
        const auto& source = in.src[k];
        if (source.kind == OperandKind::VGPR) {
            const auto width = vector_provenance_source_span(in, k);
            for (uint32_t n = 0; n < width; ++n) {
                const int reg = source.value + static_cast<int>(n);
                const auto mark = rs.vreg_source_marks.find(reg);
                if (!rs.vreg.contains(reg) ||
                    (mark != rs.vreg_source_marks.end() && mark->second.placeholder)) {
                    const PlaceholderWord word{PlaceholderFile::Vector, reg};
                    if (not_hard.contains(reg))
                        known.insert({PlaceholderOrigin::Unloaded, word, in.pc});
                    else
                        words.push_back(word);
                }
            }
        } else if (source.kind == OperandKind::SGPR ||
                   (source.kind == OperandKind::Special && source.value <= 124)) {
            const auto width = scalar_source_mark_words(in, k, rs.vector_wave_size);
            if (width == UINT32_MAX) continue;
            for (uint32_t n = 0; n < width; ++n) {
                const int reg = source.value + static_cast<int>(n);
                if (sreg_word_may_be_fabricated(rs, reg))
                    words.push_back({PlaceholderFile::Scalar, reg});
            }
        } else if (source.kind == OperandKind::Special && source.value == 253 &&
                   (!rs.scc || rs.scc_merge_placeholder)) {
            words.push_back({PlaceholderFile::Scc});
        }
    }
    const auto& effects = rdna2_instruction_effects(in);
    if (effects.implicit_reads & kRdna2ImplicitVcc)
        for (int reg = 106; reg < (rs.vector_wave_size == 32 ? 107 : 108); ++reg)
            if (sreg_word_may_be_fabricated(rs, reg))
                words.push_back({PlaceholderFile::Scalar, reg});
    if ((effects.implicit_reads & kRdna2ImplicitScc) && (!rs.scc || rs.scc_merge_placeholder))
        words.push_back({PlaceholderFile::Scc});
    if (words.empty() && !known.empty()) return known;
    if (words.empty())
        return {{PlaceholderOrigin::UnmodelledTransfer,
                 {PlaceholderFile::Vector, in.dst.value},
                 in.pc}};
    const auto* const program =
        rs.placeholder_origin_program ? rs.placeholder_origin_program.get() : fallback;
    auto roots = describe(program, in.pc, words);
    if (program) name_arbitrary_scalars(roots, *program, in.pc);
    roots.merge(known);
    return roots;
}

PlaceholderRoots loop_placeholder_roots(const RegState& rs, uint32_t header,
                                        const std::vector<int>& carried,
                                        const PlaceholderOriginProgram* fallback) {
    const auto* program =
        rs.placeholder_origin_program ? rs.placeholder_origin_program.get() : fallback;
    std::vector<PlaceholderWord> words;
    words.reserve(carried.size());
    for (const auto word : carried) words.push_back(blanket_word_origin(word));
    if (program) {
        const detail::PlaceholderOriginTrace trace(*program);
        PlaceholderRoots roots;
        for (const auto& [from, to] : trace.shape->cfg.back_edges) {
            if (trace.shape->cfg.blocks[to].pc != header) continue;
            const auto pc = program->instructions[trace.shape->cfg.blocks[from].last].pc;
            for (auto word : words) {
                const auto incoming = trace.before(pc, {word});
                roots.insert(incoming.begin(), incoming.end());
            }
        }
        if (!roots.empty()) return roots;
        // No matching edge means the back-edge dependency is unknown, not the header seed.
        for (auto word : words) roots.insert({PlaceholderOrigin::UnmodelledTransfer, word, header});
        return roots;
    }
    return describe(program, header, words);
}

std::string fresh_placeholder_origins(const RegState& rs, const Rdna2Inst& in,
                                      const PlaceholderOriginProgram* fallback) {
    return format_placeholder_origins(fresh_placeholder_roots(rs, in, fallback));
}

std::string loop_placeholder_origins(const RegState& rs, uint32_t header,
                                     const std::vector<int>& words,
                                     const PlaceholderOriginProgram* fallback) {
    return format_placeholder_origins(loop_placeholder_roots(rs, header, words, fallback));
}
} // namespace prosper::gpu
