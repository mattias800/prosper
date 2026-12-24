// entry_readers.cpp -- see entry_readers.hpp.
#include "gpu/recompiler/dispatcher/shadow/entry_readers.hpp"

namespace prosper::gpu::dispatcher::shadow {

using namespace ir::analysis;

namespace {

class Replaced {
public:
    Replaced(const WordFacts& facts) : lanes_(facts.lanes()), covered_(kWordIds, kNoLanes) {}

    // Whether nothing the active lanes would read of `word` is left of its entry value.
    bool hidden(WordId word, LaneSet exec) const {
        if (word < kVgprWords) return covered_[word] == kAllLanes;
        return covered_[word] != kNoLanes && lanes_.within(exec, covered_[word]);
    }
    void write(const WordWrite& write, LaneSet exec) {
        if (write.rule == WriteRule::MayWrite || write.rule == WriteRule::LaneMayWrite ||
            write.word >= kWordIds)
            return;
        LaneSet& covered = covered_[write.word];
        covered = write.word < kVgprWords ? kAllLanes : lanes_.unite(covered, exec);
    }

private:
    const LaneSets& lanes_;
    std::vector<LaneSet> covered_;   // the lanes written since the entry
};

}   // namespace

std::vector<EntryReader> entry_readers(const ir::cfg::GuestCfg& cfg, const WordFacts& facts,
                                       uint32_t block) {
    const StepProgram& program = facts.program();
    Replaced replaced(facts);
    std::vector<EntryReader> readers;
    for (uint32_t inst = cfg.blocks[block].first; inst <= cfg.blocks[block].last; ++inst) {
        const LaneSet exec = facts.exec_before(inst);
        const Step& step = program.steps[inst];
        for (const WordRead& read : program.reads_of(step)) {
            // EXEC is the region's own, and no word stands for what the analysis cannot name.
            if (read.word >= kUnknownWord || (read.word | 1) == kExecWord + 1) continue;
            const bool low = !replaced.hidden(read.word, exec);
            const bool high = read.pair_hi != kNoWord && !replaced.hidden(read.pair_hi, exec);
            if (low) readers.push_back({inst, read.word, read, read.pair_hi != kNoWord && !high});
            if (high) readers.push_back({inst, read.pair_hi, read, !low});
        }
        for (const WordWrite& write : program.writes_of(step)) replaced.write(write, exec);
    }
    return readers;
}

}   // namespace prosper::gpu::dispatcher::shadow
