// word_fact_census.cpp -- see word_fact_census.hpp.
#include "gpu/recompiler/ir/analysis/word_fact_census.hpp"

#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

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

struct Ablation {
    const char* reason;
    WordFactAblations options;
    bool listed = true;   // on ADR 0038's closed list
};

// ADR 0038's closed list. "Relay coarsened" is the dispatcher's form of losing an owner between
// blocks, so one ablation finds both and the program's route names it.
constexpr Ablation kAblations[] = {
    {"owner dropped at a reload", {.drop_owners_at_entries = true}},
    {"single-pass loop check", {.loop_written_hard = true}},
    {"two-sided owner needed", {.one_sided = true}},
    // A hint for reading an unexplained case, not a reason: this loses most facts, so it also
    // matches a word the old model has no rule for at all.
    {"only by losing the owner of an all-lanes EXEC",
     {.drop_owners_at_entries = true, .full_exec_has_owner = true},
     false},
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

bool WordFactCensus::Launch::operator==(const Launch& other) const {
    return words == other.words && pc == other.pc && options.wave_size == other.options.wave_size &&
           options.native_interpolation == other.options.native_interpolation &&
           options.entry_exec_full == other.options.entry_exec_full;
}

// The launch state, as the old model holds it once it is seeded: an input is Defined, a VGPR the
// launch inventory says hardware does not load is Arbitrary, and everything else is Hard.
void WordFactCensus::seed(const RegState& rs, std::span<const Rdna2Inst> ins,
                          bool native_interpolation) {
    const Stopwatch overhead(overhead_);
    launch_ = {};
    launch_.words.fill(Validity::Hard);
    for (int reg = 0; reg < kM0Word + 1; ++reg)
        if (reg < kSgprWords ? !sreg_word_may_be_fabricated(rs, reg) : rs.sreg.contains(reg))
            launch_.words[scalar_word(reg)] = Validity::Defined;
    for (int reg = 0; reg < 256; ++reg) {
        const auto value = rs.vreg.find(reg);
        const auto mark = rs.vreg_source_marks.find(reg);
        Validity& word = launch_.words[vgpr_word(reg)];
        if (value != rs.vreg.end() && value->second)
            word = Validity::Defined;
        else if (mark != rs.vreg_source_marks.end())
            word = old_verdict(mark->second, false);
    }
    launch_.options.wave_size = rs.vector_wave_size;
    launch_.options.native_interpolation = native_interpolation;
    launch_.options.entry_exec_full = rs.vector_full_exec;
    launch_.pc = ins.empty() ? 0 : ins.front().pc;
    seeded_ = true;
    current_.clear();
}

std::unique_ptr<WordFacts> WordFactCensus::build(const Context& context,
                                                 const WordFactAblations& ablate) const {
    WordFactOptions options = context.launch.options;
    options.ablations = ablate;
    const auto entry = [&context](WordId word) { return uniform_fact(context.launch.words[word]); };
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
        context->values = cfg::build_exec_values(
            cfg, context->ins, {.dispatch_reloads = dispatcher, .ancestor_relations = true});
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

// The innermost program that holds the pc and was entered from its launch state.
WordFactCensus::Context* WordFactCensus::context_at(uint32_t pc) {
    bool held = false;
    for (auto it = current_.rbegin(); it != current_.rend(); ++it) {
        if (!(*it)->index_of_pc.contains(pc)) continue;
        held = true;
        if ((*it)->from_launch) return *it;
    }
    ++(held ? resumed_ : misses_);
    return nullptr;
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
    for (int i = 0; i < static_cast<int>(std::size(kAblations)); ++i) {
        auto& facts = context.ablated[i];
        if (!facts) facts = build(context, kAblations[i].options);
        if (answer(context, *facts, asked) < asked.old_verdict) continue;
        asked.reason =
            i == 0 && context.dispatcher ? "relay coarsened to four flags" : kAblations[i].reason;
        if (kAblations[i].listed) asked.compare = WordCompare::Refines;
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

void word_census_seed(const RegState& rs, std::span<const Rdna2Inst> ins,
                      bool native_interpolation) {
    if (auto* census = WordFactCensus::active()) census->seed(rs, ins, native_interpolation);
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

WordCensusResult::~WordCensusResult() {
    if (auto* census = WordFactCensus::active()) census->result_recorded();
}

}   // namespace prosper::gpu::ir::analysis
