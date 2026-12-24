// memory_writes.hpp -- what the validity analysis says about each register word that decides a
// memory write: where a store or an atomic goes, what it writes, and in which lanes.
//
// Every answer of WordFacts takes memory for hardware's: a word loaded at a Defined address is
// Defined. That holds where each written word is Defined or Arbitrary and each address is Defined.
// A Hard one puts a value in memory that hardware could not have written there, and a later load,
// in this program or another, does not know. The census counts them (IR_CONTROL_FLOW_PLAN step 10
// rests on it).
#pragma once

#include "gpu/recompiler/ir/analysis/word_facts.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu::ir::analysis {

enum class WriteInput : uint8_t { Address, Data, Lanes };
inline constexpr size_t kWriteInputs = 3;
const char* write_input_name(WriteInput role);

// One register word a store or atomic reads.
struct MemoryWriteWord {
    WriteInput role = WriteInput::Address;
    // kUnknownWord, which is Hard, where nothing describes the operands of that shape.
    WordId word = kNoWord;
};
// Every address and data word of `in`; empty when it writes no memory. Descriptors are left out:
// the resource table answers for them. So is an ADDTID spill, whose slot carries its fact.
std::vector<MemoryWriteWord> memory_write_words(const Rdna2Inst& in);

// The words `in` sends out of the wave: those, or the VGPRs of an export. A step lists neither.
std::vector<WordId> sent_words(const Rdna2Inst& in);

struct MemoryWriteInput {
    uint32_t inst = 0, pc = 0;   // the store or atomic
    WriteInput role = WriteInput::Address;
    WordId word = kNoWord;
    Validity validity = Validity::Hard;   // in the lanes the instruction runs in
};

// Those words and the EXEC of every memory write of the reachable blocks, in pc order.
std::vector<MemoryWriteInput> memory_write_inputs(const cfg::GuestCfg& cfg,
                                                  std::span<const Rdna2Inst> ins,
                                                  const WordFacts& facts);

// Whether everything `in`, instruction `inst` of `block`, takes from `word` is Defined: what its step
// reads there and what it stores. False when it is not known to take anything from it.
bool takes_only_defined(const WordFacts& facts, uint32_t block, uint32_t inst, const Rdna2Inst& in,
                        WordId word);

}   // namespace prosper::gpu::ir::analysis
