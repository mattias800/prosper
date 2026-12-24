// ngg_launch_vgprs.cpp -- see ngg_launch_vgprs.hpp.
#include "gpu/recompiler/ngg_launch_vgprs.hpp"

#include "gpu/recompiler/ir/analysis/memory_writes.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"

#include <algorithm>

namespace prosper::gpu {

using namespace ir::analysis;

struct NggLaunchVgprs::Solution {
    ir::cfg::GuestCfg cfg;
    ir::cfg::ExecValues values;
    std::unique_ptr<WordFacts> facts;
};

NggLaunchVgprs::NggLaunchVgprs(std::span<const Rdna2Inst> ins, bool wave32,
                               std::initializer_list<int> unsupplied)
    : ins_(ins), wave32_(wave32), unsupplied_(unsupplied.begin(), unsupplied.end()) {}
NggLaunchVgprs::~NggLaunchVgprs() = default;

bool NggLaunchVgprs::reads_written(uint32_t inst, int vgpr) {
    if (inst >= ins_.size()) return false;
    if (!solution_) {
        solution_ = std::make_unique<Solution>();
        solution_->cfg = ir::cfg::build_guest_cfg(ins_, {});
        solution_->values = ir::cfg::build_exec_values(
            solution_->cfg, ins_, {.ancestor_relations = true, .wave32_masks = wave32_});
        const auto entry = [this](WordId word) {
            const bool missing = std::ranges::any_of(
                unsupplied_, [word](int reg) { return vgpr_word(reg) == word; });
            return uniform_fact(missing ? Validity::Hard : Validity::Defined);
        };
        WordFactOptions options;
        options.wave_size = wave32_ ? 32 : 64;
        options.entry_exec_full = false;
        options.guest_words = true;
        solution_->facts =
            std::make_unique<WordFacts>(solution_->cfg, ins_, solution_->values, entry, options);
    }
    return takes_only_defined(*solution_->facts, block_of(solution_->cfg, inst), inst, ins_[inst],
                              vgpr_word(vgpr));
}

}   // namespace prosper::gpu
