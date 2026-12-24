// word_fact_census.cpp -- see word_fact_census.hpp.
#include "gpu/recompiler/ir/analysis/word_fact_census.hpp"

#include "gpu/recompiler/ir/analysis/branch_conditions.hpp"
#include "gpu/recompiler/ir/analysis/emission_facts.hpp"
#include "gpu/recompiler/ir/analysis/known_losses.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <ranges>
#include <set>
#include <algorithm>
#include <chrono>
#include <utility>

namespace prosper::gpu::ir::analysis {

namespace {

Validity old_verdict(const ScalarSourceMarks& marks, bool defined) {
    if (defined) return Validity::Defined;
    return marks.placeholder && marks.hard && marks.arbitrary ? Validity::Arbitrary
                                                              : Validity::Hard;
}

bool rests_on_a_loop(const ScalarSourceMarks& marks) {
    return !marks.blanket_roots.empty() || !marks.scoped_blanket_roots.empty();
}

class Stopwatch {
public:
    explicit Stopwatch(double& into) : into_(into) {}
    ~Stopwatch() { into_ += elapsed(); }
    double elapsed() const {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start_)
            .count();
    }

private:
    double& into_;
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
};

}   // namespace

const char* word_site_name(WordSite site) {
    switch (site) {
        case WordSite::FreshMask: return "fresh-mask";
        case WordSite::Address: return "address";
        case WordSite::ImageAddress: return "image-address";
        case WordSite::ActiveWord: return "active-word";
    }
    return "?";
}

const char* word_compare_name(WordCompare compare) {
    switch (compare) {
        case WordCompare::Equal: return "equal";
        case WordCompare::Refines: return "refines";
        case WordCompare::Unexplained: return "unexplained";
        case WordCompare::Downgrade: return "downgrade";
        case WordCompare::Contradicts: return "contradicts";
    }
    return "?";
}

WordFactCensus::WordFactCensus() : previous_(cfg::set_emission_observer(this)) {}

WordFactCensus::~WordFactCensus() {
    cfg::set_emission_observer(previous_);
}

WordFactCensus* WordFactCensus::active() {
    cfg::EmissionObserver* observer = cfg::emission_observer();
    return observer ? dynamic_cast<WordFactCensus*>(observer) : nullptr;
}

void WordFactCensus::seed(const WordLaunch& launch, bool begins_program) {
    const Stopwatch overhead(overhead_);
    launch_ = launch;
    seeded_ = true;
    if (begins_program) {
        current_.clear();
        hard_reads_.clear();
    } else {
        launch_.options.entry_exec_full |= phase_ended_full(launch.pc);
    }
}

// Whether the phase that ends where the one at `pc` begins left EXEC on in every lane. The state
// the emitter hands over calls EXEC narrowed after any dispatcher.
bool WordFactCensus::phase_ended_full(uint32_t pc) const {
    for (const Context* context : current_ | std::views::reverse) {
        if (!context->from_launch || context->launch.pc >= pc) continue;
        const Rdna2Inst& last = context->ins.back();
        // The end the emitter adds to a phase has the barrier's pc, and the next begins behind it.
        if (last.pc >= pc || pc - last.pc > std::max(1u, last.len_dwords)) continue;
        const auto inst = static_cast<uint32_t>(context->ins.size()) - 1;
        return context->facts->exec_after(inst) == kAllLanes;
    }
    return false;
}

std::unique_ptr<WordFacts> WordFactCensus::build(const Context& context,
                                                 const WordFactAblations& ablate) const {
    WordFactOptions options = context.launch.options;
    options.ablations = ablate;
    const auto entry = [&context](WordId word) { return context.launch.words[word]; };
    return std::make_unique<WordFacts>(context.cfg, context.ins, context.values, entry, options);
}

void WordFactCensus::program(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                             bool dispatcher) {
    if (ins.empty() || cfg.blocks.empty()) return;
    const Stopwatch overhead(overhead_);
    const bool from_launch = seeded_ && ins.front().pc == launch_.pc;
    // Retries recompile the same program under the same launch state many times.
    for (const auto& known : contexts_)
        if (known->dispatcher == dispatcher && known->from_launch == from_launch &&
            known->launch == launch_ && known->cfg.blocks.size() == cfg.blocks.size() &&
            std::ranges::equal(known->ins, ins)) {
            current_.push_back(known.get());
            return;
        }
    auto context = std::make_unique<Context>();
    context->ins.assign(ins.begin(), ins.end());
    context->cfg = cfg;
    double took = 0;
    {
        const Stopwatch analysis(took);
        context->values = cfg::build_exec_values(cfg, context->ins,
                                                 {.dispatch_reloads = dispatcher,
                                                  .ancestor_relations = true,
                                                  .mask_halves = launch_.options.wave_size == 64,
                                                  .wave32_masks = launch_.options.wave_size == 32});
    }
    context->launch = launch_;
    context->dispatcher = dispatcher;
    context->from_launch = from_launch;
    for (uint32_t i = 0; i < context->ins.size(); ++i)
        context->index_of_pc.emplace(context->ins[i].pc, i);
    if (from_launch) {
        {
            const Stopwatch analysis(took);
            context->facts = build(*context, {});
        }
        programs_.push_back({static_cast<uint32_t>(ins.size()),
                             static_cast<uint32_t>(cfg.blocks.size()), dispatcher, took});
    }
    contexts_.push_back(std::move(context));
    current_.push_back(contexts_.back().get());
}

WordFactCensus::Context* WordFactCensus::innermost(uint32_t pc) const {
    for (Context* context : current_ | std::views::reverse)
        if (context->from_launch && context->index_of_pc.contains(pc)) return context;
    return nullptr;
}

WordFactCensus::Context* WordFactCensus::context_at(uint32_t pc) {
    if (Context* context = innermost(pc)) return context;
    const bool held = std::ranges::any_of(
        current_, [pc](const Context* context) { return context->index_of_pc.contains(pc); });
    ++(held ? unseeded_ : misses_);
    return nullptr;
}

std::array<size_t, 3> WordFactCensus::branches(std::vector<WordCensusBranch>* undefined) const {
    std::array<size_t, 3> counts{};
    std::set<const Context*> done;
    for (const Context* context : current_) {
        if (!context->from_launch || !done.insert(context).second) continue;
        for (const BranchCondition& c : branch_conditions(
                 context->cfg, context->ins, *context->facts, context->launch.options.wave_size)) {
            if (innermost(c.pc) != context) continue;
            ++counts[static_cast<size_t>(c.validity)];
            if (undefined && c.validity != Validity::Defined)
                undefined->push_back({c.pc, c.word, c.validity,
                                      fact_origin(*context->facts, context->cfg, context->ins,
                                                  c.inst, false, c.word, Validity::Defined)});
        }
    }
    return counts;
}

WordCensusWriteCounts WordFactCensus::writes(std::vector<WordCensusWrite>* undefined) const {
    WordCensusWriteCounts counts{};
    std::set<const Context*> done;
    for (const Context* context : current_) {
        if (!context->from_launch || !done.insert(context).second) continue;
        for (const MemoryWriteInput& input :
             memory_write_inputs(context->cfg, context->ins, *context->facts)) {
            if (innermost(input.pc) != context) continue;
            ++counts[static_cast<size_t>(input.role)][static_cast<size_t>(input.validity)];
            if (undefined && input.validity != Validity::Defined)
                undefined->push_back(
                    {input, fact_origin(*context->facts, context->cfg, context->ins, input.inst,
                                        false, input.word, Validity::Defined)});
        }
    }
    return counts;
}

Validity WordFactCensus::answer(const Context& context, const WordFacts& facts,
                                const WordCensusCase& asked) const {
    const uint32_t inst = context.index_of_pc.at(asked.pc);
    const uint32_t block = block_of(context.cfg, inst);
    if (asked.word == kNoWord) return facts.source_validity(block, inst);
    return asked.after ? facts.validity_after(block, inst, asked.word)
                       : facts.validity(block, inst, asked.word);
}

void WordFactCensus::explain(Context& context, WordCensusCase& asked) {
    asked.compare = WordCompare::Unexplained;
    for (int i = 0; i < static_cast<int>(kKnownLosses.size()); ++i) {
        const KnownLoss& loss = kKnownLosses[i];
        if (loss.dispatcher_only && !context.dispatcher) continue;
        auto& facts = context.ablated[i];
        if (!facts) facts = build(context, loss.ablate);
        if (answer(context, *facts, asked) < asked.old_verdict) continue;
        asked.reason = context.dispatcher ? loss.in_dispatcher : loss.reason;
        asked.compare = WordCompare::Refines;
        return;
    }
}

void WordFactCensus::consult(WordSite site, uint32_t pc, WordId word, Validity old_verdict,
                             bool provisional) {
    const Stopwatch overhead(overhead_);
    Context* context = context_at(pc);
    if (!context) return;
    if (!context->consulted) {
        context->consulted = true;
        ++consulted_;
    }
    const bool after = after_ && site == WordSite::ActiveWord;
    const auto [at, fresh] =
        seen_.try_emplace({context, site, pc, after, word, old_verdict}, cases_.size());
    if (!fresh) {
        // Asked again without a loop assumption, the old verdict stands on its own.
        cases_[at->second].provisional = cases_[at->second].provisional && provisional;
        return;
    }
    WordCensusCase result{site,        WordCompare::Equal, pc,          word, after,
                          old_verdict, Validity::Hard,     provisional, {}};
    result.new_verdict = answer(*context, *context->facts, result);
    if (result.new_verdict < old_verdict) {
        explain(*context, result);
    } else if (result.new_verdict > old_verdict) {
        result.compare = result.new_verdict == Validity::Hard ? WordCompare::Contradicts
                                                              : WordCompare::Downgrade;
        result.reason = fact_origin(*context->facts, context->cfg, context->ins,
                                    context->index_of_pc.at(pc), after, word, old_verdict);
    }
    cases_.push_back(std::move(result));
}

size_t WordFactCensus::count(WordSite site, WordCompare compare) const {
    return static_cast<size_t>(std::ranges::count_if(
        cases_, [&](const WordCensusCase& c) { return c.site == site && c.compare == compare; }));
}

bool word_launch_wanted() {
    return WordFactCensus::active() || EmissionFacts::active();
}

void seed_word_launch(const WordLaunch& launch, bool begins_program) {
    if (auto* census = WordFactCensus::active()) census->seed(launch, begins_program);
    if (auto* facts = EmissionFacts::active()) facts->seed(launch, begins_program);
}

// The launch state, as the old model holds it once it is seeded: an input is Defined, a VGPR the
// launch inventory says hardware does not load is Arbitrary, and everything else is Hard.
void seed_word_launch(const RegState& rs, std::span<const Rdna2Inst> ins,
                      bool native_interpolation) {
    if (!word_launch_wanted()) return;
    WordLaunch launch;
    for (int reg = 0; reg < kM0Word + 1; ++reg)
        if (reg < kSgprWords ? !sreg_word_may_be_fabricated(rs, reg) : rs.sreg.contains(reg))
            launch.words[scalar_word(reg)] = uniform_fact(Validity::Defined);
    for (int reg = 0; reg < 256; ++reg) {
        const auto value = rs.vreg.find(reg);
        const auto mark = rs.vreg_source_marks.find(reg);
        WordFact& word = launch.words[vgpr_word(reg)];
        if (value != rs.vreg.end() && value->second)
            word = uniform_fact(Validity::Defined);
        else if (mark != rs.vreg_source_marks.end())
            word = uniform_fact(old_verdict(mark->second, false));
    }
    launch.options.wave_size = rs.vector_wave_size;
    launch.options.native_interpolation = native_interpolation;
    launch.options.entry_exec_full = rs.vector_full_exec;
    // Only the fragment recompiler seeds native interpolation; every other route that seeds is a
    // compute module, where ds_*_addtid_b32 is real LDS.
    launch.options.addtid_is_spill_slot = native_interpolation;
    launch.pc = ins.empty() ? 0 : ins.front().pc;
    seed_word_launch(launch, true);
}

void word_census_fresh_mask(const Rdna2Inst& in, const ScalarSourceMarks& marks, bool defined) {
    if (auto* census = WordFactCensus::active())
        census->consult(WordSite::FreshMask, in.pc, kNoWord, old_verdict(marks, defined),
                        marks.placeholder && rests_on_a_loop(marks));
}

void word_census_address(const Rdna2Inst& in, int reg, const ScalarSourceMarks& marks,
                         bool defined) {
    auto* census = WordFactCensus::active();
    if (census && reg >= 0 && reg <= 255)
        census->consult(WordSite::Address, in.pc, vgpr_word(reg), old_verdict(marks, defined),
                        rests_on_a_loop(marks));
}

void word_census_image_address(int reg, const ScalarSourceMarks& marks, bool defined) {
    auto* census = WordFactCensus::active();
    if (census && reg >= 0 && reg <= 255)
        census->consult(WordSite::ImageAddress, census->pc(), vgpr_word(reg),
                        old_verdict(marks, defined), rests_on_a_loop(marks));
}

void word_census_active_word(const RegState& rs, const ScalarSourceMarks& marks, uint32_t exec,
                             bool defined) {
    auto* census = WordFactCensus::active();
    if (!census || exec != rs.exec) return;
    for (const auto& [reg, mark] : rs.vreg_source_marks)
        if (&mark == &marks)
            census->consult(WordSite::ActiveWord, census->pc(), vgpr_word(reg),
                            old_verdict(marks, defined), rests_on_a_loop(marks));
}

void word_census_hard_read(uint32_t pc, int vgpr) {
    if (auto* census = WordFactCensus::active()) census->hard_read(pc, vgpr_word(vgpr));
}

WordCensusResult::~WordCensusResult() {
    if (auto* census = WordFactCensus::active()) census->result_recorded();
}

}   // namespace prosper::gpu::ir::analysis
