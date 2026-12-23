// Arbitrary data cannot supply an unsafe memory read.
#include <cstdint>
#include "gpu/recompiler/rdna2_loop_blanket_words.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"
#include <vector>
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu {
void append_unproved_loop_reads(PlaceholderRoots& roots, const SpirvCompute& b, uint32_t header,
                                const std::vector<int>& words) {
    for (int word : words) {
        if (b.loop_blanket_roots_strong.contains(blanket_root(header, word)))
            roots.insert(
                {PlaceholderOrigin::UnprovedStrongRead, blanket_word_origin(word), header});
    }
}
} // namespace prosper::gpu
