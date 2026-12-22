// written_words.cpp -- see written_words.hpp.
#include "gpu/recompiler/dispatcher/written_words.hpp"

namespace prosper::gpu::dispatcher {

WrittenWords::WrittenWords(const DispatchBlocks& blocks) : in_(blocks.starts.size()) {
    std::vector<Words> writes(in_.size());
    std::vector<uint32_t> work;
    for (uint32_t block = 0; block < in_.size(); ++block) {
        for (int reg : blocks.vector_writes[block])
            if (reg >= 0 && reg < 256)
                writes[block].set(static_cast<size_t>(kScalars) + static_cast<size_t>(reg));
        for (int reg : blocks.scalar_writes[block])
            if (reg >= 0 && reg < kScalars) writes[block].set(static_cast<size_t>(reg));
        work.push_back(block);
    }
    while (!work.empty()) {
        const uint32_t block = work.back();
        work.pop_back();
        const Words out = in_[block] | writes[block];
        for (uint32_t next : blocks.successors[block]) {
            if (next >= in_.size() || (out & ~in_[next]).none()) continue;
            in_[next] |= out;
            work.push_back(next);
        }
    }
}

}   // namespace prosper::gpu::dispatcher
