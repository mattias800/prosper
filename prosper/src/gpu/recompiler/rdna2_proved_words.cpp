// rdna2_proved_words.cpp -- see rdna2_proved_words.hpp.
#include "gpu/recompiler/rdna2_proved_words.hpp"

#include "gpu/recompiler/ir/analysis/emission_facts.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_census.hpp"
#include "gpu/recompiler/rdna2_current_word_roots.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_readfirst_route.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"

#include <algorithm>
#include <memory>
#include <utility>

namespace prosper::gpu {
namespace {
// The analysis answers for the guest's word; prosper has that word where it holds an SSA value.
bool holds_guest_word(const RegState& rs, int reg) {
    const auto value = rs.vreg.find(reg);
    return value != rs.vreg.end() && value->second && !rs.vgpr_lane_slots.contains(reg) &&
           !rs.vgpr_lane_mask_slots.contains(reg);
}
}   // namespace

std::set<int> arbitrary_at_worst(const SpirvCompute& b, const RegState& rs, const Rdna2Inst& in) {
    std::set<int> found;
    const auto flow = rdna2_instruction_effects(in).lane_flow;
    const bool own_lane = flow != Rdna2LaneFlow::ReadLane && flow != Rdna2LaneFlow::WriteLane &&
                          flow != Rdna2LaneFlow::CrossLane;
    if (auto* const facts = ir::analysis::EmissionFacts::active())
        facts->read_vgprs(
            in, emitted_routes(b), [&](int reg) { return holds_guest_word(rs, reg); },
            [&](int reg, ir::analysis::EmissionFacts::Held held) {
                const auto read = own_lane ? held.in_exec : held.every_lane;
                if (read != ir::analysis::Validity::Hard) found.insert(reg);
            });
    return found;
}

void refresh_proved_words(const SpirvCompute& b, RegState& rs, const Rdna2Inst& in) {
    using ir::analysis::Validity;
    auto* const facts = ir::analysis::EmissionFacts::active();
    if (!facts || !rs.exec || std::ranges::none_of(rs.vreg_source_marks, [](const auto& mark) {
            return mark.second.placeholder;
        }))
        return;
    const auto doubted = [&](int reg) {
        const auto mark = rs.vreg_source_marks.find(reg);
        if (mark == rs.vreg_source_marks.end() || !mark->second.placeholder) return false;
        return holds_guest_word(rs, reg);
    };
    facts->read_vgprs(
        in, emitted_routes(b), doubted, [&](int reg, ir::analysis::EmissionFacts::Held held) {
            if (held.in_exec == Validity::Defined) ir::analysis::word_census_hard_read(in.pc, reg);
            if (held.every_lane == Validity::Defined) {
                rs.vreg_source_marks.erase(reg);
                return;
            }
            if (held.in_exec != Validity::Defined) return;
            auto& mark = rs.vreg_source_marks.at(reg);
            if (mark.hard && mark.outside_exec && mark.outside_exec != rs.exec &&
                exec_within(rs, rs.exec, mark.outside_exec)) {
                // Its owner names more lanes than this proof. Those keep what they owe; the lanes
                // of this EXEC owe nothing.
                if (!mark.scoped_complete_word) {
                    mark.scoped_complete_word = true;
                    mark.scoped_blanket_roots = mark.blanket_roots;
                    std::erase_if(mark.scoped_blanket_roots, arbitrary_outside_root);
                }
                auto view = std::make_shared<CurrentWordRoots>();
                view->exec = rs.exec;
                mark.current_roots = std::move(view);
                return;
            }
            ScalarSourceMarks proved;
            proved.placeholder = proved.hard = true;
            proved.outside_exec = rs.exec;
            // Either proof will do. A compute loop's condition must not rest on what other lanes hold
            // (retry_gate).
            proved.arbitrary = (mark.arbitrary && mark.blanket_roots.empty()) ||
                               (b.is_fragment && held.every_lane == Validity::Arbitrary);
            mark = std::move(proved);
        });
}

}   // namespace prosper::gpu
