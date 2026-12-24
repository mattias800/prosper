// Provenance of ordinary vector words relayed into scalar lane-mask consumers (#4787).
// Internal compiler facts only; these marks grant no entry/register or memory authority.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <vector>

namespace prosper::gpu {

struct LaunchVgpr;
struct RegState;
struct SpirvCompute;
struct CurrentWordRoots;

struct ScalarSourceMarks {
    bool placeholder = false;
    bool memory = false;
    bool hard = false;
    // Loop-header assumptions, including the per-iteration validity of an EXEC-confined word.
    // A hard word remains unavailable outside its owner even when these assumptions hold.
    std::set<uint64_t> blanket_roots;
    // A complete writer proved its active lanes under this immutable EXEC value. Hard marks have
    // missing lanes only outside it; soft marks also retain their global conditional proof above.
    uint32_t outside_exec = 0;
    // Audited complete arithmetic writers and ordinary buffer reads publish this independent
    // active-root proof. A historical outside_exec value alone does not establish it.
    bool scoped_complete_word = false;
    // The owner's active domain depends only on these source roots, while its
    // global blanket_roots may additionally depend on the inactive old generation. Hard marks
    // without this independent proof carry their active-domain obligations in blanket_roots.
    std::set<uint64_t> scoped_blanket_roots;
    // #5174 / #5185: no lane of this HARD mark holds a value whose hardware counterpart is real
    // but unknown to prosper. Every lane that is not defined holds an ARBITRARY value: the launch
    // value of a VGPR the stage's explicit launch inventory (rdna2_launch_vgprs) says hardware does
    // not load and nothing wrote (on hardware, an earlier wave's leftovers), or a deterministic
    // function, computed lane-wise or across lanes, of such values and defined ones. The
    // recompiler holds one value hardware could have held for each, used consistently, so a fresh
    // predicate may read them (decision on #5185: taint by hardness, not by arbitrariness).
    // seed_vector_word_definedness sets it only from the inventory; transfers keep it only when no
    // input that can reach a result lane is hard, and every transfer that cannot prove that
    // clears it (memory results, relative and scalar sources, loop headers, dropped obligations).
    bool arbitrary = false;
    // An ADDTID spill slot only: the EXEC value whose lanes have all spilled to it on this path,
    // 0 for every lane and kNoSpilledExec when none is known. The slot's value is not what the memory
    // of the other lanes holds. Whether the spilled word was itself missing is `placeholder`'s
    // question. A register reloaded from the slot does not keep this.
    static constexpr uint32_t kNoSpilledExec = UINT32_MAX;
    uint32_t spilled_exec = 0;
    // An immutable refinement of this complete word's read dependencies in a narrower EXEC.
    // The legacy coverage and root planes above remain authoritative outside that view.
    std::shared_ptr<const CurrentWordRoots> current_roots;
};
using VectorWordMarks = std::map<int, ScalarSourceMarks>;

// The successful MIMG lowering's actual active-lane reads, before any destination replacement.
// This authenticates only its new confined-word proof; it does not change image admission policy.
struct MimgSourceProof {
    uint32_t pc = UINT32_MAX;
    bool enabled = false;
    bool defined = false;
    // #5193: every address word is defined in EXEC or arbitrary (no hard lane). Independent of
    // `defined`, which this address may fail while its result is still arbitrary.
    bool no_hard = false;
    std::set<int> words;
    std::set<uint64_t> roots;
};

// One successful native Input publication, consumed by its own instruction's mark transfer.
// This is not an architectural P2 accumulator or owned-packet interpolation validity fact.
struct NativeInterpolationPublication {
    uint32_t pc = UINT32_MAX;
    int destination = -1;
    uint32_t exec = 0;
    uint32_t value = 0;
};

// Pure write effect, shared by structured provenance and current-EXEC CFG DATA facts.
bool vector_write_completes_active_word(const Rdna2Inst& in);
// The ordinary LDS and typed-buffer FORMAT reads, which complete each EXEC lane's result words.
bool vector_read_completes_active_word(const Rdna2Inst& in);
void union_source_marks(ScalarSourceMarks& into, const ScalarSourceMarks& other);
void union_operand_marks(ScalarSourceMarks& into, const ScalarSourceMarks& other);
// `phi` holds the value `entry` on every path: whatever lies within one lies within the other.
void record_exec_equal(RegState& rs, uint32_t phi, uint32_t entry);
// Called only after a genuine Bool-domain logical producer has emitted its result.
void record_exec_mask_subset(RegState& rs, uint32_t result, uint32_t left, uint32_t right,
                             uint32_t opcode, uint32_t previous_exec);
// The same for a select between two masks (S_CSELECT_B32/B64 in the mask domain).
void record_exec_select_subset(RegState& rs, uint32_t result, const Operand& first,
                               uint32_t first_mask, const Operand& second, uint32_t second_mask);
// Call only at a producing stage entry, after its actual input VGPRs have been published.
// `launch` is the stage's explicit launch-VGPR inventory (rdna2_launch_vgprs). Only with it is an
// absent word one hardware does not load (ScalarSourceMarks::arbitrary); without it, as for an
// unknown launch profile, every absent word stays a hard placeholder.
void seed_vector_word_definedness(RegState& rs, const std::vector<Rdna2Inst>& instructions,
                                  bool native_interpolation = false, uint32_t wave_size = 64,
                                  const std::vector<LaunchVgpr>* launch = nullptr,
                                  uint32_t allocated_vgprs = 0);
ScalarSourceMarks vector_source_marks(const RegState& rs, const Rdna2Inst& in);
// A graphics ds_write_addtid_b32 spill (rdna2_emit_alu.cpp's per-lane spill model): the slot keyed
// by (M0 value, offset) takes the spilled word in the lanes EXEC holds and keeps what this path
// spilled there before in the others. lds_addtid_marks takes the marks of both, and says the other
// lanes are missing when nothing was. The matching ds_read_addtid_b32 reload carries them (#5183).
// V_CNDMASK_B32 takes SRC1 only in the lanes of its condition. True when SRC1 is a word known in all
// of those lanes, whatever it misses in the rest of EXEC.
// CONFIDENCE: HIGH -- RDNA2 ISA 70648 section 12.7: D.u = VCC[threadId] ? S1.u : S0.u.
bool select_takes_known_word(const RegState& rs, const Rdna2Inst& in);
// Whether two ADDTID slots (M0 SSA id << 32 | offset) may share memory in some lane. The address is
// M0 + offset + 4 * lane, so slots less than one wave of dwords apart do; M0 values that are not
// constants compare only with themselves.
bool addtid_slots_overlap(const SpirvCompute& b, uint64_t slot, uint64_t other);
// Whether a slot the emitter holds nothing for was never spilled on the way here, and what a reload
// of one gets: whatever an earlier wave left.
bool addtid_never_spilled(const SpirvCompute& b, uint64_t key);
ScalarSourceMarks unspilled_addtid_marks();
void record_addtid_spill(SpirvCompute& b, RegState& rs, const Rdna2Inst& write, uint32_t m0);
// Whether every lane EXEC enables has spilled to the slot (addtid_slot_key) the reload at `pc` names.
// A lane that has not reads memory this model does not have.
bool addtid_reload_is_spilled(const SpirvCompute& b, const RegState& rs, uint32_t pc, uint64_t key);
ScalarSourceMarks vector_relative_source_marks(const SpirvCompute& b, const RegState& rs,
                                               const Rdna2Inst& in);
ScalarSourceMarks vector_lane_read_marks(const RegState& rs, const Rdna2Inst& in);
// A fresh comparison/carry predicate cannot authenticate fabricated input storage. Genuine memory
// data and checked loop-header assumptions remain separate from unavailable-source placeholders.
bool fresh_mask_sources_defined(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in);
// Why it is false, one clause per undefined source word: which register, and the EXEC values (SPIR-V
// ids) the word is known in and is read under, with the chain of supersets the reader is proved in.
std::string describe_exec_chain(const RegState& rs, uint32_t mask);
std::string describe_undefined_mask_sources(const RegState& rs, const Rdna2Inst& in);
// True when the EXEC value named by reader is the owner value or a subset of it, by the derivation
// facts in RegState::exec_subset_of. A placeholder confined outside owner is then also outside reader.
bool exec_within(const RegState& rs, uint32_t reader, uint32_t owner);
// `merged` is a phi of two lane masks: it is within the narrowest mask that both are proved within.
void record_exec_join(RegState& rs, uint32_t merged, uint32_t left, uint32_t right);
// A VOPC result as the architecture writes it: EXEC & comparison (ISA 70648 3.9). Under a narrowed
// EXEC the result is a fresh value, recorded as a subset of that EXEC (rdna2_loop_exec_subset.cpp).
uint32_t exec_masked_predicate(SpirvCompute& b, RegState& rs, uint32_t cmp);
// Whether the native fragment lowering writes this V_INTERP's result word in every EXEC lane. The
// emitter's publication and the dispatcher's ActiveVectorWords pre-pass share this one rule.
bool native_interpolation_publishes(const SpirvCompute& b, const Rdna2Inst& in);
void record_native_interpolation_publication(const SpirvCompute& b, RegState& rs,
                                             const Rdna2Inst& in);
void record_vector_word_marks(RegState& rs, const Rdna2Inst& in, const ScalarSourceMarks& source);
// With `current`, a nested pair of owners meets at the narrower one, by the immutable EXEC facts
// `current` holds (exec_subset_of); without it, owners must be equal.
void join_vector_word_marks(VectorWordMarks& into, const VectorWordMarks& other,
                            const RegState* current = nullptr);
// The skipped edge of a forward s_cbranch_execz is taken only when `empty_exec` holds in no lane
// it reaches. Re-express each hard mark on that edge under the owner the taken edge carries, where
// that is provable from the empty EXEC (#5174 case c), before join_vector_word_marks meets them.
void confine_execz_skip_marks(const RegState& rs, VectorWordMarks& skipped,
                              const VectorWordMarks& taken, uint32_t empty_exec);
void retire_vector_word_roots(ScalarSourceMarks& marks, const std::set<uint64_t>& violated);
bool vector_word_defined_in_exec(const RegState& rs, const ScalarSourceMarks& marks, uint32_t exec);
// The loop assumptions a word defined in `exec` owes for the lanes in it.
const std::set<uint64_t>& source_roots_in_exec(const RegState& rs, const ScalarSourceMarks& marks,
                                               uint32_t exec);
void begin_mimg_source_proof(RegState& rs, uint32_t pc);
void record_mimg_source_word(RegState& rs, int reg);
void record_mimg_address_operand(RegState& rs, const Rdna2Inst& in, uint32_t index);
uint32_t read_mimg_source_word(SpirvCompute& b, RegState& rs, int reg);
int mimg_address_vgpr(RegState& rs, const Rdna2Inst& in, uint32_t index);
// `arbitrary` receives the carried words whose header keeps the arbitrary property (#5193): an
// unconfined arbitrary preheader word, whose back edge must bring in no hard lane. No word in
// `no_arbitrary` keeps it.
void mark_vector_loop_carried(RegState& rs, const std::vector<Rdna2Inst>& ins, uint32_t lo,
                              uint32_t hi, std::map<int, std::set<uint64_t>>& carried,
                              std::map<int, uint32_t>& confined, std::set<int>* arbitrary = nullptr,
                              const std::set<int>& no_arbitrary = {});
// What a carried word (rdna2_loop_blanket_words.hpp) holds in `rs`.
ScalarSourceMarks carried_word_marks(const RegState& rs, int word);

}   // namespace prosper::gpu
