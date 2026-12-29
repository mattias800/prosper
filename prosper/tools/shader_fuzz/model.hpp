// Reference model: runs a program on one 64-lane wave, exactly as the published RDNA 2 instruction set
// describes it. It shares no code with the recompiler and none with the SPIR-V executor; the only
// thing the three have in common is the machine words.
//
// Every register word carries a "defined" bit. A program that reads a word nothing wrote, in a lane that
// runs, has no right answer here, even if the value does not matter in the end: it neither passes nor
// fails. The one exception is the value a v_cndmask does not choose, which real shaders leave unwritten.
#pragma once

#include "program.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace prosper::shader_fuzz {

struct ScalarResult {
    uint64_t value = 0;
    std::optional<bool> scc;   // absent: the instruction leaves SCC alone
};
// The scalar ALU: SOP1, SOP2 and SOPC (whose value is unused). `scc` is SCC before the instruction.
// The saveexec family is in the model itself, because it reads and writes EXEC.
ScalarResult eval_scalar(Op op, uint64_t a, uint64_t b, bool scc);

// One lane of a VOP2 or VOP3 instruction without a mask.
uint32_t eval_vector(Op op, uint32_t a, uint32_t b, uint32_t lane);
bool eval_compare(Op op, uint32_t a, uint32_t b);

struct WaveInput {
    uint32_t slots = 1;   // output-buffer words per lane
    uint32_t fill = 0;   // what they hold before the program
    bool lane_in_v0 = false;   // compute: v0 is the invocation's index
    // False: a branch on an empty EXEC around code without a loop is not taken. Compilers place it only
    // to save time, so a program may not depend on it; loop exits always branch.
    bool skips_empty_code = true;
    uint32_t lanes = kLanes;   // 32: a lane mask is one word
    bool exports_v3 = false;   // pixel: v3 of every lane is the result
};

struct WaveResult {
    enum class Status : uint8_t { Finished, Undefined, Endless };
    Status status = Status::Finished;
    std::string why;   // for Undefined: the instruction that needed the value
    Words memory;   // slots * 64 words
    Words exported;   // exports_v3: v3 of every lane
};

// The program ends when it runs past its last instruction.
WaveResult run_model(const Program& program, const WaveInput& input);

}   // namespace prosper::shader_fuzz
