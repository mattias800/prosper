// shader_variants.hpp — which part of the compile key makes one guest program compile again and again.
//
// Every variant is a compile, and usually a pipeline, on the submit thread. A field that follows the
// draw instead of the program (an address, a size, a per-draw count) turns one program into hundreds.
#pragma once

#include "gpu/execute/shader_cache_internal.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace prosper::gpu {

// The key fields that differ, by name; a resource field is "resource.<name>". "code" stands for other
// program words at the same address.
std::vector<std::string> shader_key_differences(const ShaderCompileKey& a,
                                                const ShaderCompileKey& b);

// One compiled variant of `program_address`. Announces a program at 16, 64, 256 and 1024 variants
// ([perf-alarm] rule=shader-variants) with the fields that changed from one variant to the next.
void note_shader_variant(uint64_t program_address, const ShaderCompileKey& key, double compile_ms);

// The line for one program, for the test. Empty when it has no variants.
std::string shader_variant_line(uint64_t program_address);
void reset_shader_variants_for_test();

}   // namespace prosper::gpu
