// rdna2_lost_scalar_words.hpp -- scalar words the guest has written and prosper has not kept.
//
// Some lowerings keep a scalar result only as a lane mask, or not at all. Whoever asks for the dword
// afterwards (a phi of a merge or a loop, the next case of the dispatcher, an instruction) cannot be
// given one. Zero would be a value the guest never had, and nobody would notice. The reader gets a
// marker instead, an id that no instruction defines; it goes through phis, arithmetic and the
// dispatcher's register variables like any other. Before the module is finished,
// settle_lost_scalar_words looks at what each marker reaches:
// - nothing but dead values, the usual case, since a merge joins every word an arm wrote: the marker
//   becomes zero and the module is what it was;
// - a store, a branch, an export or an atomic: the word is taken from the lane mask that the edge
//   held in its place, where that mask is the whole register, and otherwise the program is refused
//   and the register is named.
//
// No lowering takes part in this. A word counts as lost when an instruction has written it
// (RegState::sreg_written) and the state holds no dword for it, whoever dropped it.
//
// A word that no instruction has written is not lost. Hardware holds leftovers there, and zero is one
// of them (rdna2_missing_register_reads.hpp).
#pragma once
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace prosper::gpu {
struct SpirvCompute;
struct RegState;

inline constexpr int kLostScc = 253;   // SCC's number as a source operand
inline constexpr int kLostVccMask = -1;   // VCC as this lane's bit, not as its two dwords

// Positions count words of `SpirvCompute::code` from `function_var_insert`, as guest_pc_marks does.
struct LostScalarWords {
    struct Word {
        int reg = 0;   // or kLostScc, or kLostVccMask
        // The lane mask that the word is the ballot of, or whose "any lane set" is the SCC; or 0.
        uint32_t mask = 0;
        size_t at = 0;   // where the ballot goes
        bool high = false;   // the word is the upper half of the mask
    };
    // One case of a dispatcher: where its code is, and the cases that may run after it.
    struct Case {
        size_t begin = 0, end = 0;
        std::vector<uint32_t> successors;
        // Register variables whose word this case lost without storing to them, and the marker.
        std::vector<std::pair<uint32_t, uint32_t>> dropped;
        // {successor, variable}: the way there stores a number that is known to be right.
        std::vector<std::pair<uint32_t, uint32_t>> settled;
    };
    struct Dispatcher {
        uint32_t entry = 0;   // the case that runs first
        uint32_t active = 0;   // the variable that a case stores to when the wave ends there
        size_t end = 0;   // where the code after the dispatcher starts
        std::vector<Case> cases;
    };
    // Loops around the current block that lanes leave one by one. No edge in there has a ballot.
    uint32_t loops_lanes_leave = 0;
    std::vector<Word> words;   // by marker
    std::vector<Dispatcher> dispatchers;
};

// Whether the guest has written `reg` on some path to here and `rs` has no dword for it.
bool scalar_word_lost(const RegState& rs, int reg);
uint32_t lost_scalar_marker(SpirvCompute&, int reg);
// The marker of an edge that leaves the current block: the word may still be half of a lane mask
// there, in VCC or in the pair of SGPRs it belongs to.
uint32_t lost_scalar_edge_marker(SpirvCompute&, const RegState&, int reg);
// The Bool marker of an edge that leaves the current block with an SCC that no lowering kept; false
// where nothing uses it. `mask`: the lane mask whose "any lane set" is that SCC, or 0.
uint32_t lost_scc_marker(SpirvCompute&, uint32_t mask = 0);
// The same for a VCC that was written as a number whose bits nobody could give to the lanes.
uint32_t lost_vcc_mask_marker(SpirvCompute&);
// False, with a terminal reject line, when a lost word reaches an effect.
bool settle_lost_scalar_words(SpirvCompute&);
}   // namespace prosper::gpu
