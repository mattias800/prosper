// image_sampler_words.cpp — see image_sampler_words.hpp.
#include "gpu/recompiler/ir/lower/image_sampler_words.hpp"

#include "gpu/recompiler/ir/lower/descriptor_provenance.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_placeholder_origin_trace.hpp"

#include <algorithm>

namespace prosper::gpu::ir {
namespace {
constexpr int kSamplerWords = 4;
constexpr int kFirstSpecialScalar = 106;   // VCC and up: not loaded, but not a plain SGPR either

// CONFIDENCE: HIGH -- a stage launches with at most 32 user words, and a merged geometry stage has
// eight system words before them; the pixel and compute system words come after and are fewer. A
// graphics launch names no complete scalar inventory, so an absent word below this stays unknown.
constexpr int kLaunchScalarsEnd = 40;

// CONFIDENCE: HIGH -- a pixel stage is launched with at most 24 VGPRs, every other stage with fewer.
constexpr int kLaunchVectorsEnd = 32;

bool never_defined(const PlaceholderRoot& root) {
    // Nothing says what SCC holds at launch, so it is named only where a path reads it unwritten.
    if (root.word.file == PlaceholderFile::Scc)
        return root.origin == PlaceholderOrigin::UnknownLaunch;
    if (root.word.file == PlaceholderFile::Vector)
        return root.origin == PlaceholderOrigin::Unloaded ||
               (root.origin == PlaceholderOrigin::UnknownLaunch &&
                root.word.reg >= kLaunchVectorsEnd);
    if (root.word.file != PlaceholderFile::Scalar) return false;
    switch (root.origin) {
        case PlaceholderOrigin::Unloaded:
        case PlaceholderOrigin::LostDefinition: return true;
        case PlaceholderOrigin::UnknownLaunch:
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
        // The lowering reads an SCC nobody wrote as false and marks nothing, so it is asked anyway.
        const bool fabricated = sreg_word_may_be_fabricated(rs, word);
        return std::ranges::any_of(trace.before(in.pc, {{PlaceholderFile::Scalar, word}}),
                                   [&](const PlaceholderRoot& root) {
                                       return (fabricated ||
                                               root.word.file == PlaceholderFile::Scc) &&
                                              never_defined(root);
                                   });
    });
}

}   // namespace prosper::gpu::ir
