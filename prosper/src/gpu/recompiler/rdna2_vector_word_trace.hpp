#pragma once

#include "gpu/recompiler/loop_roots.hpp"
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>

namespace prosper::gpu {
struct Rdna2Inst;
struct RegState;

// `shader_inspect --trace-words`: one line for each VGPR word an instruction writes, with what the
// recompiler then knows about that word, about the word it replaced and about each VGPR source. It
// answers "where did this register stop being defined?" by reading instead of by adding prints.
// Null (the default) keeps it off. Only the offline tool sets it, before it recompiles.
void set_vector_word_trace(std::FILE* out);

// One line after a proof that runs later than the write has improved what is known about it.
void trace_vector_word_update(const RegState& rs, const Rdna2Inst& in, const char* reason);

// Built where a write is recorded: the old states are read on construction, the new ones on
// destruction, which prints the line.
class VectorWordTrace {
public:
    VectorWordTrace(const RegState& rs, const Rdna2Inst& in);
    ~VectorWordTrace();
    VectorWordTrace(const VectorWordTrace&) = delete;
    VectorWordTrace& operator=(const VectorWordTrace&) = delete;

private:
    const RegState& rs;
    const Rdna2Inst& in;
    std::string line;   // empty while the trace is off
};

// The same for the SGPR words and SCC. A word is also `mask` (held as one Bool per lane, with no
// number to read) or `absent`.
class ScalarWordTrace {
public:
    ScalarWordTrace(const RegState& rs, const Rdna2Inst& in);
    ~ScalarWordTrace();
    ScalarWordTrace(const ScalarWordTrace&) = delete;
    ScalarWordTrace& operator=(const ScalarWordTrace&) = delete;

private:
    const RegState& rs;
    const Rdna2Inst& in;
    std::string line;   // empty while the trace is off
};

// The loop-header assumptions (blanket_root) that an instruction is the first to rely on: a refusal
// "loop-carried v1 was read as lane bits" is about one of these reads.
class LoopRootTrace {
public:
    LoopRootTrace(const LoopRoots& roots, const Rdna2Inst& in);
    ~LoopRootTrace();
    LoopRootTrace(const LoopRootTrace&) = delete;
    LoopRootTrace& operator=(const LoopRootTrace&) = delete;

private:
    const LoopRoots& roots;
    const Rdna2Inst& in;
    LoopRoots before;   // empty while the trace is off
};

// One line where two paths meet and SGPR `reg` is known less well than before. `before` is what
// scalar_word_state answered then; it is empty while the trace is off, and nothing is printed.
std::string scalar_word_state(const RegState& rs, int reg);
// "loop pc=3877 broke v0: missing-everywhere": a header's assumption the back edge does not keep, and
// the word it brings instead.
void trace_broken_loop_root(const RegState& rs, uint64_t root);
// "loop pc=5461 exec phi %3 of %1, back edge %7 < %3": the masks a loop's header joins.
void trace_loop_exec(const RegState& rs, uint32_t header_pc, uint32_t phi, uint32_t entry,
                     uint32_t backedge);
void trace_scalar_word_join(const RegState& rs, int reg, const std::string& before);
}   // namespace prosper::gpu
