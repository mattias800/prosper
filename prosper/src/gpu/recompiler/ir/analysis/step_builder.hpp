// step_builder.hpp -- the shared half of the step builders; internal to ir/analysis.
#pragma once

#include "gpu/recompiler/ir/analysis/steps.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"

#include <cstdint>

namespace prosper::gpu::ir::analysis {

class StepBuilder {
public:
    explicit StepBuilder(const StepOptions& options) : options_(options) {}

    void mention_slots(std::span<const Rdna2Inst> ins);   // before the first add
    void add(std::span<const Rdna2Inst> rest);   // rest.front(), with what follows it
    StepProgram finish();

private:
    // Per family. Each appends reads and writes for `in`, or calls unknown().
    void scalar(const Rdna2Inst& in, const Rdna2InstructionEffects& row);   // step_scalar.cpp
    void hold_result(const Rdna2Inst& in, const Rdna2InstructionEffects& row,
                     WordWrite& result) const;
    void scalar_memory(const Rdna2Inst& in, const Rdna2InstructionEffects& row);
    void vector(const Rdna2Inst& in, const Rdna2InstructionEffects& row);   // step_vector.cpp
    void vector_scalar_result(const Rdna2Inst& in, const Rdna2InstructionEffects& row);
    // step_spill.cpp: v_writelane, v_readlane of a constant lane, and a graphics stage's
    // ds_*_addtid_b32.
    void write_lane(const Rdna2Inst& in, const Rdna2InstructionEffects& row);
    void read_lane_slot(const Rdna2Inst& in, int lane);
    void mention_spilled_halves(std::span<const Rdna2Inst> ins);
    void addtid_spill(const Rdna2Inst& in);
    void move_halves(WordId to, WordId from);
    void forget_addtid_slots();
    // The write of a VGPR reaches the slots that are lanes of it.
    void write_lane_slots(WordId first, WordId last, WriteRule rule, bool loaded);
    void vector_sources(const Rdna2Inst& in, const Rdna2InstructionEffects& row);
    void memory(const Rdna2Inst& in, const Rdna2InstructionEffects& row);   // step_memory.cpp
    void memory_addresses(const Rdna2Inst& in, const Rdna2MemoryEffects& row, bool bounded);
    void image_addresses(const Rdna2Inst& in, const Rdna2MemoryEffects& row, bool bounded);
    void memory_data(const Rdna2Inst& in, const Rdna2MemoryEffects& row);
    void interpolate(const Rdna2Inst& in, const Rdna2MemoryEffects& row);

    std::span<const Rdna2Inst> rest_;   // the instruction being added and the ones after it
    void unknown() { program_.steps.back().unknown = true; }
    WordRead& read(WordRead read);
    void read_word(WordId word) { read({.word = word}); }
    // `count` consecutive dwords, each required to be Defined.
    void read_defined(WordId first, uint32_t count);
    void read_resource(WordId first, uint32_t count);
    // A 64-bit value or lane mask at `low`; one dword for a lane mask in Wave32.
    void read_mask(WordId low);
    void read_exec();
    // A decoded source operand in the scalar file or a constant, `words` dwords wide.
    void read_scalar_operand(const Operand& operand, uint32_t words);
    void write(WordWrite write);
    // A scalar result of `words` dwords. A 64-bit one may be a lane mask.
    void write_scalar(int number, uint32_t words, WordWrite shape);
    // One half of a VGPR (vgpr_halves.hpp), and what that makes of the whole.
    void write_half(int vgpr, int half, bool loaded = false);
    // A write of whole VGPRs reaches their halves.
    void write_halves(WordId first, WordId last, WriteRule rule, bool loaded);
    void write_vgprs(int first, uint32_t count, WriteRule rule, bool loaded = false);
    bool wave64() const { return options_.wave_size != 32; }

    StepOptions options_;
    StepProgram program_;
};

}   // namespace prosper::gpu::ir::analysis
