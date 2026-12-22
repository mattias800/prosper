// entry_readers.hpp -- which instructions of a block read a value the block was entered with.
//
// Two models may differ about a word the block does not read; that changes nothing in it, and the
// next block asks for itself.
#pragma once

#include "gpu/recompiler/ir/analysis/word_facts.hpp"

#include <cstdint>
#include <vector>

namespace prosper::gpu::dispatcher::shadow {

struct EntryReader {
    uint32_t inst = 0;
    ir::analysis::WordId word = ir::analysis::kNoWord;   // the word that still has its entry value
    ir::analysis::WordRead read;
    // The read's other word is one the block wrote on the way here.
    bool half_replaced = false;
};

// Every read of an entry value, up to the word's next complete write. A VGPR stays readable in the
// lanes no write on the way enabled.
std::vector<EntryReader> entry_readers(const ir::cfg::GuestCfg& cfg,
                                       const ir::analysis::WordFacts& facts, uint32_t block);

}   // namespace prosper::gpu::dispatcher::shadow
