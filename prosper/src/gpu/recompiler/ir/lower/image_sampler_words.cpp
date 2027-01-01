// image_sampler_words.cpp — see image_sampler_words.hpp.
#include "gpu/recompiler/ir/lower/image_sampler_words.hpp"

#include "gpu/recompiler/ir/lower/descriptor_provenance.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_launch_vgprs.hpp"
#include "gpu/recompiler/rdna2_placeholder_origin_trace.hpp"

#include <algorithm>

namespace prosper::gpu::ir {
namespace {
constexpr int kSamplerWords = 4;
constexpr int kFirstSpecialScalar = 106;   // VCC and up: not loaded, but not a plain SGPR either

constexpr uint32_t kTraceWork = 1000000;

// CONFIDENCE: HIGH -- a pixel stage is launched with at most 24 VGPRs, every other stage with fewer.
constexpr int kLaunchVectorsEnd = 32;

// Nothing says what SCC holds at launch, so it is named only where a path reads it unwritten.
bool never_written_scc(const PlaceholderRoot& root) {
    return root.word.file == PlaceholderFile::Scc &&
           root.origin == PlaceholderOrigin::UnknownLaunch;
}

bool never_loaded_vector(const PlaceholderRoot& root) {
    return root.word.file == PlaceholderFile::Vector &&
           (root.origin == PlaceholderOrigin::Unloaded ||
            (root.origin == PlaceholderOrigin::UnknownLaunch &&
             root.word.reg >= kLaunchVectorsEnd));
}

bool never_defined_scalar(const PlaceholderRoot& root) {
    if (root.word.file != PlaceholderFile::Scalar) return false;
    switch (root.origin) {
        case PlaceholderOrigin::Unloaded:
        case PlaceholderOrigin::LostDefinition: return true;
        case PlaceholderOrigin::UnknownLaunch:
            // A graphics launch names no complete scalar inventory: a word below this stays unknown.
            return root.word.reg >= kLaunchScalarsEnd && root.word.reg < kFirstSpecialScalar;
        default: return false;
    }
}

}   // namespace

bool samples_with_an_undefined_word(const SpirvCompute& b, const RegState& rs,
                                    const Rdna2Inst& in) {
    if (in.fmt != Rdna2Format::MIMG || !rdna2_instruction_effects(in).memory.image_sampler ||
        !b.placeholder_origin_program)
        return false;
    const int first = in.src[2].value;
    uint32_t tag = 0;
    if (sreg_srt_range_tag(rs, first, kSamplerWords, tag)) return false;   // one intact load
    std::vector<int> replaced;
    for (int word = first; word < first + kSamplerWords; ++word)
        if (rs.sreg_written.contains(word)) replaced.push_back(word);
    if (replaced.empty()) return false;
    const gpu::detail::PlaceholderOriginTrace trace(*b.placeholder_origin_program);
    return std::ranges::any_of(replaced, [&](int word) {
        using Lanes = gpu::detail::PlaceholderOriginTrace::Lanes;
        const auto roots = [&](Lanes lanes) {
            return trace.before(in.pc, {{PlaceholderFile::Scalar, word}}, kTraceWork, lanes);
        };
        // The lowering reads an SCC nobody wrote as false and marks nothing, so it is asked anyway.
        const bool fabricated = sreg_word_may_be_fabricated(rs, word);
        // A program under whole quads leaves the other lanes of every VGPR it writes as they were at
        // launch, and no compare or READFIRSTLANE reads those.
        // CONFIDENCE: MED -- one that reads them under a wider EXEC is not refused here.
        if (std::ranges::any_of(roots(Lanes::Active), [&](const PlaceholderRoot& root) {
                return never_written_scc(root) || (fabricated && never_loaded_vector(root));
            }))
            return true;
        // A register this program writes on some way here, and on another leaves as it was launched,
        // holds the written word whenever the sample means anything: a compiler loads a sampler only
        // in the blocks that need it. A copy of a register nobody wrote is still refused.
        // CONFIDENCE: HIGH (Ninja Gaiden 4's materials: the load and the sample stand behind two
        // tests, and the way around the load goes through the second).
        // A root with a place in the program is a word that an instruction wrote.
        const auto skipped = [&](const PlaceholderRoot& root) {
            return root.pc == UINT32_MAX && root.word.reg == word &&
                   (root.origin == PlaceholderOrigin::Unloaded ||
                    root.origin == PlaceholderOrigin::UnknownLaunch);
        };
        return fabricated && std::ranges::any_of(roots(Lanes::All), [&](const auto& root) {
                   return never_defined_scalar(root) && !skipped(root);
               });
    });
}

}   // namespace prosper::gpu::ir
