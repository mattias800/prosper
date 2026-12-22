#pragma once
// written_words.hpp -- which registers some instruction may have written before a block starts.
//
// A register the region was entered without lives in a Function variable that starts as zero. Where
// no path has written it, a case that reads it reads that zero (rdna2_missing_register_reads.hpp).
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"

#include <bitset>
#include <cstdint>
#include <vector>

namespace prosper::gpu::dispatcher {

class WrittenWords {
public:
    explicit WrittenWords(const DispatchBlocks& blocks);
    bool vgpr(uint32_t block, int reg) const { return in_[block][kScalars + reg]; }
    bool sgpr(uint32_t block, int reg) const { return in_[block][reg]; }

private:
    static constexpr int kScalars = 128;
    using Words = std::bitset<kScalars + 256>;
    std::vector<Words> in_;
};

}   // namespace prosper::gpu::dispatcher
