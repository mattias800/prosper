// Which saved Wave64 mask a V_WRITELANE spill slot, and the SGPR a V_READLANE reloads it into,
// holds one half of. A CFG MUST fact carried beside the CFG dispatcher's Wave64 mask analysis, so
// `s_mov_b64 dst, s[N:N+1]` over two reloaded halves of one mask can stay a mask.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_active_vector_words.hpp"

#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace prosper::gpu {

struct IndirectPointerRelocationProof;
struct RegState;

// One 32-bit half of a saved B64 mask pair. `def_pc` names the INSTANCE: the pc of the mask write
// that defined the pair. A new write at that pc ends every older fact naming it, so on any one
// path all live facts with the same `def_pc` describe the same value.
struct SpilledMaskHalf {
    int pair = -1;          // low SGPR of the saved pair
    int half = -1;          // 0 = low word, 1 = high word
    uint32_t def_pc = 0;
    bool operator==(const SpilledMaskHalf&) const = default;
};

struct SpilledMaskHalves {
    std::map<int, uint32_t> pair_def_pc;   // live MUST-mask pair -> defining pc
    std::map<std::pair<int, int>, SpilledMaskHalf> slots;   // (vgpr, lane) -> spilled half
    std::map<int, SpilledMaskHalf> sregs;   // SGPR -> reloaded half
    // (vgpr, lane) slots written on EVERY path from a word the MUST analysis proves defined (scalar
    // data, an inline constant, EXEC, a MUST mask). The dispatcher marks every reloaded slot as
    // possibly fabricated except these, so a spill/restore of defined words reads back as defined
    // while one spilled from a fabricated word still refuses (#4714). Any stage.
    std::set<std::pair<int, int>> defined_slots;
    // SGPR words, and SCC as `kRelayedScc`, that may hold a word V_READLANE read from a slot
    // outside `defined_slots`, directly or through scalar instructions reading one. A MAY fact
    // (union at joins). The MUST scalar-word analysis counts every V_READLANE result as written,
    // so without it a fabricated word relayed through one slot re-spills into another as defined,
    // or crosses a dispatcher edge as a defined SGPR (#4749 review).
    std::set<int> relayed_words;
    // The VGPRs a V_WRITELANE has written on some path here (a MAY fact, union at joins): the only
    // VGPRs whose V_READLANE can read a SPILL SLOT. A readlane of any other VGPR is an ordinary
    // vector-to-scalar read (GTA V's `v_readlane_b32 vcc_lo, v0, 0`), not a relay of a possibly
    // fabricated slot word.
    std::set<int> lane_written_vgprs;
    // MAY provenance of ordinary vector relays and memory-pattern data (#4787). Storage reload
    // does not turn their placeholder bits into genuine scalar lane-mask inputs.
    std::set<int> relayed_vectors, memory_vectors, memory_words;
    // The relayed vectors that may hold a lane which is NOT arbitrary (a MAY fact, union at joins;
    // a subset of relayed_vectors). Every other relayed word is missing only in lanes holding an
    // ARBITRARY value (ScalarSourceMarks::arbitrary, #5174 / #5185): a VGPR the launch inventory
    // says hardware never loads, or a deterministic vector function of such words and defined
    // ones. The dispatcher reload re-marks it arbitrary, as the structured walk keeps it.
    std::set<int> nonarbitrary_vectors;
    std::set<std::pair<int, int>> memory_slots;
    ActiveVectorWords active_vectors;
    bool exec_known_full = false;
    bool native_interpolation = false;
    // ds_read_addtid_b32 reloads a graphics spill slot, not LDS (!SpirvCompute::is_compute). Set at
    // the dispatcher's entry; the active words carry the proof that a slot is genuine.
    bool addtid_is_spill_slot = false;
    bool operator==(const SpilledMaskHalves&) const = default;
};
inline constexpr int kRelayedScc = 253;
struct SpilledVectorSourceMarks {
    bool vector_relay = false;
    bool scalar_relay = false;
    bool memory = false;
    // vector_relay may carry a lane that is not arbitrary: a scalar, SCC, memory or M0-relative
    // input, or a relayed vector that is itself nonarbitrary.
    bool nonarbitrary = false;
    bool active_defined = false;
    // active_defined, and the write completes every EXEC lane's result words: the result is
    // genuine in the current EXEC whatever the relay MAY facts say about its sources.
    bool active_complete = false;
};
// Snapshot before ANY scalar/mask destination fact changes, including an aliasing VOP3B SDST.
SpilledVectorSourceMarks spilled_vector_source_marks(const SpilledMaskHalves& state,
                                                     const Rdna2Inst& in,
                                                     const std::set<int>& masks,
                                                     const std::set<int>& scalar_words,
                                                     bool definite_scc, uint32_t wave_size = 64,
                                                     const IndirectPointerRelocationProof*
                                                         relocation = nullptr);

// CFG join: keep only the facts every incoming path agrees on (`relayed_words`, a MAY fact, takes
// every path's).
void meet_spilled_mask_halves(SpilledMaskHalves& into, const SpilledMaskHalves& incoming);

// The transfer of `defined_slots` and `relayed_words` for one instruction (`masks` and
// `scalar_words` are the MUST sets; `scalar_writes` the (base, width) SGPR ranges `in` writes).
void advance_defined_slots(SpilledMaskHalves& state, const Rdna2Inst& in,
                           const std::set<int>& masks, const std::set<int>& scalar_words,
                           const std::vector<std::pair<int, uint32_t>>& scalar_writes,
                           const std::vector<int>& vector_writes,
                           const SpilledVectorSourceMarks& source, bool definite_scc,
                           uint32_t wave_size = 64);

// At a dispatcher block entry: the reloaded SGPR words (and SCC) that may be relayed fabricated
// words get the emitter's merge-placeholder mark, as they carried inside the case they left.
void mark_relayed_words(const SpilledMaskHalves& entry, RegState& rs);

// A proof elsewhere owns `vgpr`'s complete result: drop its relay and memory MAY facts.
void forget_vector_relay(SpilledMaskHalves& state, int vgpr);

// True when `in` is `s_mov_b64 dst, s[N:N+1]` and sN / sN+1 hold the low / high half of the same
// saved-mask instance. Evaluated BEFORE `in`'s own transfer.
bool reassembles_spilled_mask_pair(const SpilledMaskHalves& state, const Rdna2Inst& in);

// For a constant-lane V_WRITELANE (after its transfer) or V_READLANE: which half (0 low, 1 high) of
// a saved-mask instance its slot holds; -1 when not known.
int spilled_slot_half(const SpilledMaskHalves& state, const Rdna2Inst& in);

// The transfer for one instruction. `masks` is the MUST-mask set before `in` (a V_WRITELANE never
// changes it), `mask_slot_keys` the pairs whose spills the dispatcher persists as mask slots,
// `scalar_writes` the (base, width) SGPR ranges `in` writes, `vector_writes` the VGPRs it may
// write (V_WRITELANE and V_READLANE are modelled here instead), and `mask_write` the pair `in`
// defines as a mask, or -1. With ActiveVectorWords enabled it also carries a saved mask's word set
// across the spill and reload (#5181): a spill of a slot holding a half of a live instance
// snapshots the pair's words under that instance; a reload completing sN/sN+1 (N even) as half
// 0/1 of ONE instance re-publishes them for s[N:N+1]. The words name the VALUE, not an EXEC.
void advance_spilled_mask_halves(SpilledMaskHalves& state, const Rdna2Inst& in,
                                 const std::set<int>& masks, const std::set<int>& mask_slot_keys,
                                 const std::vector<std::pair<int, uint32_t>>& scalar_writes,
                                 const std::vector<int>& vector_writes, int mask_write);

}   // namespace prosper::gpu
