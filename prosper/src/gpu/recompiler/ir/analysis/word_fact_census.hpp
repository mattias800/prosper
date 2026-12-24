// word_fact_census.hpp -- the shadow check of IR_CONTROL_FLOW_PLAN.md step 8b: at each point where
// the emitter consults ScalarSourceMarks about a register word, the same question is answered from
// ir/analysis and the two verdicts are compared.
//
// While a census is active on this thread the emitter's hooks report the launch state each program
// is seeded with, the program each route is about to emit, the instruction being emitted, and each
// consult with the verdict it got. Emission reads nothing here; what it does read of ir/analysis goes
// through emission_facts.hpp, and the census counts it.
#pragma once

#include "gpu/recompiler/ir/analysis/memory_writes.hpp"
#include "gpu/recompiler/ir/analysis/word_facts.hpp"
#include "gpu/recompiler/ir/cfg/exec_value_census.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace prosper::gpu {
struct RegState;
struct ScalarSourceMarks;
}   // namespace prosper::gpu

namespace prosper::gpu::ir::analysis {

enum class WordSite : uint8_t {
    FreshMask,   // fresh_mask_sources_defined: every source of a compare or carry
    Address,   // vector_source_marks: one address VGPR of a buffer, LDS or FLAT access
    ImageAddress,   // record_mimg_source_word
    ActiveWord,   // vector_word_defined_in_exec asked about a register from anywhere else
};
inline constexpr size_t kWordSites = 4;
const char* word_site_name(WordSite site);

// Equal: the same validity. Refines: the new one is lower, with a reason from the closed list.
// Unexplained: lower without one. Downgrade: Arbitrary where the old model says Defined.
// Contradicts: Hard where it does not. Only Equal and Refines let step 9 proceed.
enum class WordCompare : uint8_t { Equal, Refines, Unexplained, Downgrade, Contradicts };
inline constexpr size_t kWordCompares = 5;
const char* word_compare_name(WordCompare compare);

struct WordCensusCase {
    WordSite site = WordSite::FreshMask;
    WordCompare compare = WordCompare::Equal;
    uint32_t pc = 0;
    WordId word = kNoWord;   // kNoWord: all of the instruction's sources
    bool after = false;   // asked once the instruction's own result was recorded
    Validity old_verdict = Validity::Hard, new_verdict = Validity::Hard;
    // The old verdict rests on a loop assumption that its back edge may still refuse.
    bool provisional = false;
    // Refines: the fact the old model lost. Unexplained: empty. Otherwise where the new fact went
    // bad.
    std::string reason;
};

struct WordCensusProgram {
    uint32_t instructions = 0, blocks = 0;
    bool dispatcher = false;
    double microseconds = 0;   // the EXEC values, the lane sets, the steps and the fixpoint
};

// A condition the last program emitted branches on that hardware may see otherwise than prosper.
struct WordCensusBranch {
    uint32_t pc = 0;
    WordId word = kNoWord;
    Validity validity = Validity::Hard;
    std::string reason;   // where the fact went bad
};

// A word behind a memory write that hardware may hold otherwise than prosper.
struct WordCensusWrite {
    MemoryWriteInput input;
    std::string reason;
};
using WordCensusWriteCounts = std::array<std::array<size_t, 3>, kWriteInputs>;   // role, validity

class WordFactCensus final : public cfg::EmissionObserver {
public:
    WordFactCensus();
    ~WordFactCensus() override;
    WordFactCensus(const WordFactCensus&) = delete;
    WordFactCensus& operator=(const WordFactCensus&) = delete;
    static WordFactCensus* active();   // null inside an ExecCensusSuspend

    // One case per distinct (program, site, pc, word, old verdict).
    const std::vector<WordCensusCase>& cases() const { return cases_; }
    size_t count(WordSite site, WordCompare compare) const;
    const std::vector<WordCensusProgram>& programs() const { return programs_; }
    size_t programs_consulted() const { return consulted_; }
    // Consults that could not be answered: in a program nobody said the start state of, or about a
    // pc no program has.
    size_t unseeded() const { return unseeded_; }
    size_t misses() const { return misses_; }
    // The conditional branches of the programs begun since the last launch, by validity, and those
    // that are not Defined. A branch counts once, in the innermost program that holds it.
    std::array<size_t, 3> branches(std::vector<WordCensusBranch>* undefined = nullptr) const;
    // The same for the words behind each store and atomic.
    WordCensusWriteCounts writes(std::vector<WordCensusWrite>* undefined = nullptr) const;
    // The VGPR reads since the last launch that would have refused the program but for the facts
    // (word_census_hard_read), in pc order.
    const std::set<std::pair<uint32_t, WordId>>& hard_reads() const { return hard_reads_; }
    // Time spent in this census, to subtract from a recompile's.
    double overhead_microseconds() const { return overhead_; }

    // What the program or phase that begins at `pc` starts from. A launch forgets the programs seen
    // before it.
    void seed(const WordLaunch& launch, bool begins_program);
    void consult(WordSite site, uint32_t pc, WordId word, Validity old_verdict, bool provisional);
    uint32_t pc() const { return pc_; }
    void result_recorded() { after_ = true; }
    void hard_read(uint32_t pc, WordId word) { hard_reads_.emplace(pc, word); }

private:
    struct Context {
        std::vector<Rdna2Inst> ins;
        cfg::GuestCfg cfg;
        cfg::ExecValues values;
        WordLaunch launch;
        bool dispatcher = false, from_launch = false, consulted = false;
        std::unordered_map<uint32_t, uint32_t> index_of_pc;
        std::unique_ptr<WordFacts> facts;
        std::map<int, std::unique_ptr<WordFacts>> ablated;
    };
    void program(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                 bool dispatcher) override;
    void instruction(const Rdna2Inst& in) override {
        pc_ = in.pc;
        after_ = false;
    }

    std::unique_ptr<WordFacts> build(const Context& context, const WordFactAblations& ablate) const;
    bool phase_ended_full(uint32_t pc) const;
    Context* context_at(uint32_t pc);
    Context* innermost(uint32_t pc) const;   // of the programs entered from their launch state
    // The new model's answer to the question `asked` records.
    Validity answer(const Context& context, const WordFacts& facts,
                    const WordCensusCase& asked) const;
    // Sets compare and reason of a case whose new verdict is lower.
    void explain(Context& context, WordCensusCase& asked);

    std::vector<std::unique_ptr<Context>> contexts_;
    std::vector<Context*> current_;   // the programs begun since the last seed, in order
    WordLaunch launch_;
    bool seeded_ = false;
    uint32_t pc_ = 0;
    bool after_ = false;
    std::map<std::tuple<const Context*, WordSite, uint32_t, bool, WordId, Validity>, size_t> seen_;
    std::vector<WordCensusCase> cases_;
    std::vector<WordCensusProgram> programs_;
    std::set<std::pair<uint32_t, WordId>> hard_reads_;
    size_t consulted_ = 0, unseeded_ = 0, misses_ = 0;
    double overhead_ = 0;
    cfg::EmissionObserver* previous_ = nullptr;
};

// Tells the census and EmissionFacts, whichever listen, what the code from `launch.pc` starts from.
// `begins_program`: what was seeded before no longer counts; else a phase of the same program.
bool word_launch_wanted();
void seed_word_launch(const WordLaunch& launch, bool begins_program);
// The same from the launch state the emitter seeds its marks with.
void seed_word_launch(const RegState& rs, std::span<const Rdna2Inst> ins,
                      bool native_interpolation);

// The emitter's hooks: no-ops without an active census. `defined` is the old model's answer for
// the word in the current EXEC; `marks` say whether a refused word is Arbitrary or Hard.
void word_census_fresh_mask(const Rdna2Inst& in, const ScalarSourceMarks& marks, bool defined);
void word_census_address(const Rdna2Inst& in, int reg, const ScalarSourceMarks& marks,
                         bool defined);
void word_census_image_address(int reg, const ScalarSourceMarks& marks, bool defined);
// `marks` identifies its register by being that register's entry in rs.vreg_source_marks.
void word_census_active_word(const RegState& rs, const ScalarSourceMarks& marks, uint32_t exec,
                             bool defined);
void word_census_hard_read(uint32_t pc, int vgpr);
// Held while an instruction's result marks are recorded: a later consult sees the result.
struct WordCensusResult {
    WordCensusResult() = default;
    WordCensusResult(const WordCensusResult&) = delete;
    WordCensusResult& operator=(const WordCensusResult&) = delete;
    ~WordCensusResult();
};

}   // namespace prosper::gpu::ir::analysis
