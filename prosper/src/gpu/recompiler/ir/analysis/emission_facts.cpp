// emission_facts.cpp -- see emission_facts.hpp.
#include "gpu/recompiler/ir/analysis/emission_facts.hpp"

#include "gpu/recompiler/ir/analysis/memory_writes.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"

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
                                                 const ReadfirstRoutes& routes) {
    return program.resumed && std::ranges::any_of(routes.own_lane, [&](uint32_t pc) {
               return !holds(program.readfirsts, pc);
           });
}

const WordFacts& EmissionFacts::solved(Program& program, const ReadfirstRoutes& routes) const {
    std::vector<uint32_t> own;
    for (const uint32_t pc : program.readfirsts)
        if (holds(routes.own_lane, pc) || !routes.first_lane || !routes.first_lane(pc))
            own.push_back(pc);
    std::ranges::sort(own);
    // Another route may have emitted one of them since the last question.
    if (!program.facts || own != program.launch.options.own_lane_readfirsts) {
        program.launch.options.own_lane_readfirsts = std::move(own);
        program.values =
            cfg::build_exec_values(program.cfg, program.ins,
                                   {.dispatch_reloads = program.dispatcher,
                                    .ancestor_relations = true,
                                    .wave32_masks = program.launch.options.wave_size == 32});
        const auto entry = [&launch = program.launch](WordId word) {
            return word < launch.words.size() ? launch.words[word] : WordFact{};
        };
        program.facts = std::make_unique<WordFacts>(program.cfg, program.ins, program.values, entry,
                                                    program.launch.options);
    }
    return *program.facts;
}

bool EmissionFacts::reads_defined(const Rdna2Inst& in, int vgpr, const ReadfirstRoutes& routes) {
    const WordId word = vgpr_word(vgpr);
    if (word == kUnknownWord) return false;
    for (const auto& held : programs_ | std::views::reverse) {
        const auto at = std::ranges::find(held->ins, in.pc, &Rdna2Inst::pc);
        if (at == held->ins.end()) continue;
        if (held->dispatcher || !(*at == in) || begins_with_own_lane_scalars(*held, routes))
            return false;
        const auto inst = static_cast<uint32_t>(at - held->ins.begin());
        const WordFacts& facts = solved(*held, routes);
        const uint32_t block = block_of(held->cfg, inst);
        // The step lists what decides a result, memory_write_words what a store or atomic takes.
        const auto read = facts.read_validity(block, inst, word);
        if (read && *read != Validity::Defined) return false;
        const bool stored = std::ranges::any_of(
            memory_write_words(in), [word](const MemoryWriteWord& w) { return w.word == word; });
        return stored ? facts.validity(block, inst, word) == Validity::Defined : read.has_value();
    }
    return false;
}

bool hard_read_proven(const Rdna2Inst& in, int vgpr, const ReadfirstRoutes& routes) {
    EmissionFacts* facts = EmissionFacts::active();
    return facts && facts->reads_defined(in, vgpr, routes);
}

}   // namespace prosper::gpu::ir::analysis
