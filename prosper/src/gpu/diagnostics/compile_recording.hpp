// compile_recording.hpp -- PROSPER_RECORD_COMPILES=1 keeps every program a run compiles, accepted
// or refused, with the inputs its compiler was given.
//
// The refused-shader dump keeps only what was refused, so a recompiler change could be checked
// offline against the programs that ever failed and not against the ones titles draw with. A run
// with this switch writes the others in the same format, into `recorded_compiles_*/` beside it;
// `recompile_corpus.py harvest` gathers both and `compare` replays them. One input set is kept per
// distinct program and compiler. A diagnostic: it changes nothing the guest sees, but each cold
// compile copies its resource table, so do not quote a frame rate from a recording run.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>

namespace prosper::gpu {
struct ComputeShaderConfig;
struct ShaderResourceTable;

// What a record of an accepted program holds where a refused one holds its reject.
inline constexpr const char* kLiveCompiled = "compiled";

bool compile_recording_on();

// `write_inputs` gets the program's path minus ".bin" and writes the sidecar there; it is called
// once per distinct (stage, compiler, code). Returns whether this call wrote a new program.
// Never throws.
bool record_compile(const char* stage, uint32_t compiler, uint64_t address,
                    std::span<const uint32_t> code,
                    const std::function<bool(const std::string& stem)>& write_inputs);
// A cold compute compile, after it answered. Does nothing while recording is off.
void record_compute_compile(uint64_t address, std::span<const uint32_t> code,
                            const ShaderResourceTable*, const ComputeShaderConfig&, bool produced);

// Test hooks: where this run records ("" before the first program), and a new start under `root`.
std::string compile_recording_directory();
void reset_compile_recording_for_test(const std::string& root);

}   // namespace prosper::gpu
