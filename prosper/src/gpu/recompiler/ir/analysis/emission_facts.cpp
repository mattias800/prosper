// emission_facts.cpp -- see emission_facts.hpp.
#include "gpu/recompiler/ir/analysis/emission_facts.hpp"

#include "gpu/recompiler/ir/analysis/index_ranges.hpp"
#include "gpu/recompiler/ir/analysis/memory_writes.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

#include <algorithm>
#include <ranges>

namespace prosper::gpu::ir::analysis {
namespace {

constexpr uint32_t kVop1ReadfirstlaneB32 = 0x02;

bool holds(std::span<const uint32_t> pcs, uint32_t pc) {
    return std::ranges::find(pcs, pc) != pcs.end();
}

}   // namespace

EmissionFacts* EmissionFacts::active() {
    cfg::EmissionObserver* consumer = cfg::emission_consumer();
    return consumer ? dynamic_cast<EmissionFacts*>(consumer) : nullptr;
}

void EmissionFacts::seed(const WordLaunch& launch, bool begins_program) {
    launch_ = launch;
    launch_.options.lane_write_drops_vgpr = true;
    launch_.options.vcc_dwords_need_proof = true;
    seeded_ = true;
    resumed_ = !begins_program;
    if (begins_program) programs_.clear();
}

void EmissionFacts::program(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                            bool dispatcher) {
    if (ins.empty() || cfg.blocks.empty()) return;
    // A structured route inside a program begins with the emitter's own state, which nobody stated:
    // what it reads is answered by the program around it. A dispatcher region is kept all the same,
    // so that nothing in it is answered.
    if (!dispatcher && (!seeded_ || ins.front().pc != launch_.pc)) return;
    auto next = std::make_unique<Program>();
    next->ins.assign(ins.begin(), ins.end());
    next->cfg = cfg;
    next->launch = launch_;
    next->dispatcher = dispatcher;
    next->resumed = resumed_;
    for (const Rdna2Inst& in : ins)
        if (in.fmt == Rdna2Format::VOP1 && in.opcode == kVop1ReadfirstlaneB32)
            next->readfirsts.push_back(in.pc);
    programs_.push_back(std::move(next));
}

// The marks a resumed phase begins with call a scalar good that an earlier one read in its own lane.
bool EmissionFacts::begins_with_own_lane_scalars(const Program& program,
                                                 const EmittedRoutes& routes) {
    return program.resumed && std::ranges::any_of(routes.own_lane, [&](uint32_t pc) {
               return !holds(program.readfirsts, pc);
           });
}

const WordFacts& EmissionFacts::solved(Program& program, const EmittedRoutes& routes) const {
    std::vector<uint32_t> own, sure;
    for (const uint32_t pc : program.readfirsts)
        if (holds(routes.own_lane, pc) || !routes.first_lane || !routes.first_lane(pc))
            own.push_back(pc);
        else if (routes.never_empty && routes.never_empty->contains(pc))
            sure.push_back(pc);
    std::ranges::sort(own);
    std::ranges::sort(sure);
    // Another route may have emitted one of them since the last question.
    auto& options = program.launch.options;
    if (!program.facts || own != options.own_lane_readfirsts ||
        sure != options.never_empty_readfirsts ||
        routes.bool_vcc_halves != options.bool_vcc_halves ||
        routes.allocated_vgprs != options.allocated_vgprs) {
        options.own_lane_readfirsts = std::move(own);
        options.never_empty_readfirsts = std::move(sure);
        options.bool_vcc_halves = routes.bool_vcc_halves;
        options.allocated_vgprs = routes.allocated_vgprs;
        options.chosen_buffer_reads = routes.chosen_buffer_reads;
        options.relative_indices.clear();
        program.values =
            cfg::build_exec_values(program.cfg, program.ins,
                                   {.dispatch_reloads = program.dispatcher,
                                    .ancestor_relations = true,
                                    .mask_halves = program.launch.options.wave_size == 64,
                                    .wave32_masks = program.launch.options.wave_size == 32});
        const auto entry = [&launch = program.launch](WordId word) {
            return word < launch.words.size() ? launch.words[word] : WordFact{};
        };
        const auto solve = [&] {
            program.facts = std::make_unique<WordFacts>(program.cfg, program.ins, program.values,
                                                        entry, options);
        };
        solve();
        // The bounds follow from the EXEC relations alone, so one more solve is enough to use them.
        options.relative_indices = relative_index_ranges(program.cfg, program.ins, *program.facts,
                                                         options.allocated_vgprs);
        if (!options.relative_indices.empty()) solve();
        answer_word_questions(*program.facts, program.cfg, program.ins);
    }
    return *program.facts;
}

bool EmissionFacts::reads_defined(const Rdna2Inst& in, int vgpr, const EmittedRoutes& routes) {
    const WordId word = vgpr_word(vgpr);
    if (word == kUnknownWord) return false;
    for (const auto& held : programs_ | std::views::reverse) {
        const auto at = std::ranges::find(held->ins, in.pc, &Rdna2Inst::pc);
        if (at == held->ins.end()) continue;
        if (held->dispatcher || !(*at == in) || begins_with_own_lane_scalars(*held, routes))
            return false;
        const auto inst = static_cast<uint32_t>(at - held->ins.begin());
        const WordFacts& facts = solved(*held, routes);
        return takes_only_defined(facts, block_of(held->cfg, inst), inst, in, word);
    }
    return false;
}

void EmissionFacts::read_vgprs(const Rdna2Inst& in, const EmittedRoutes& routes,
                               const std::function<bool(int vgpr)>& wanted,
                               const std::function<void(int vgpr, Held)>& visit) {
    for (const auto& held : programs_ | std::views::reverse) {
        const auto at = std::ranges::find(held->ins, in.pc, &Rdna2Inst::pc);
        if (at == held->ins.end()) continue;
        if (held->dispatcher || !(*at == in) || begins_with_own_lane_scalars(*held, routes)) return;
        const auto inst = static_cast<uint32_t>(at - held->ins.begin());
        const WordFacts& facts = solved(*held, routes);
        const uint32_t block = block_of(held->cfg, inst);
        if (!facts.facts_at_entry(block)) return;
        std::set<WordId> words;
        for (const WordRead& read : facts.program().reads_of(facts.program().steps[inst]))
            words.insert(read.word);
        for (const WordId sent : sent_words(in)) words.insert(sent);
        // The step states a kept part of the destination as the rule of its write, not as a read.
        if (in.dst.kind == OperandKind::VGPR && vector_write_depends_on_old_word(in, true))
            for (uint32_t i = 0; i < rdna2_vgpr_write_count(in); ++i)
                words.insert(vgpr_word(in.dst.value + static_cast<int>(i)));
        std::erase_if(words, [&](WordId word) {
            return word < kVgprWords || word >= kVgprEnd || !wanted(word - kVgprWords);
        });
        if (words.empty()) return;
        const FactState state = facts.facts_at(block, inst);
        const LaneSet exec = facts.exec_before(inst);
        for (const WordId word : words) {
            const WordFact fact = facts.fact(state, word);
            visit(word - kVgprWords,
                  {facts.lanes().validity(fact, exec), facts.lanes().validity(fact, kAllLanes)});
        }
        return;
    }
}

bool EmissionFacts::counts_on_dword(const Rdna2Inst& in) const {
    for (const auto& held : programs_ | std::views::reverse) {
        const auto at = std::ranges::find(held->ins, in.pc, &Rdna2Inst::pc);
        if (at == held->ins.end()) continue;
        if (!held->facts) return false;
        const auto inst = static_cast<uint32_t>(at - held->ins.begin());
        const uint32_t block = block_of(held->cfg, inst);
        if (!held->facts->facts_at_entry(block)) return false;
        const FactState state = held->facts->facts_at(block, inst);
        return std::ranges::all_of(in.src, in.src + in.n_src, [&](const Operand& source) {
            if (source.kind != OperandKind::SGPR && source.kind != OperandKind::Special)
                return true;
            const WordFact fact = held->facts->fact(state, static_cast<WordId>(source.value));
            return holds_dword(fact.domain) && fact.defined_in != kNoLanes;
        });
    }
    return false;
}

bool hard_read_proven(const Rdna2Inst& in, int vgpr, const EmittedRoutes& routes) {
    EmissionFacts* facts = EmissionFacts::active();
    return facts && facts->reads_defined(in, vgpr, routes);
}

}   // namespace prosper::gpu::ir::analysis
