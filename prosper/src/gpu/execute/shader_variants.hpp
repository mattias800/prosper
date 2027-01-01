// shader_variants.hpp — which part of the compile key makes one guest program compile again and again.
//
// Every variant is a compile, and usually a pipeline, on the submit thread. A field that follows the
// draw instead of the program (an address, a size, a per-draw count) turns one program into hundreds.
#pragma once

#include "gpu/execute/shader_cache_internal.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace prosper::gpu {

// The key fields that differ, by name; a resource field is "resource.<name>". "code" stands for other
// program words at the same address.
std::vector<std::string> shader_key_differences(const ShaderCompileKey& a,
                                                const ShaderCompileKey& b);

// The same for the resources alone: "resource.<name>" for each field, or "resource-count".
void append_resource_key_differences(std::span<const ShaderResourceCompileKey> a,
                                     std::span<const ShaderResourceCompileKey> b,
                                     std::vector<std::string>& names);

// One compiled variant of `program_address`. Announces a program at 16, 64, 256 and 1024 variants
// ([perf-alarm] rule=shader-variants) with the fields that changed from one variant to the next.
// `module` is what the compile gave (empty: refused). A module the program already had is a compile
// that a smaller key would have saved; the exit report totals those with the fields to blame.
void note_shader_variant(uint64_t program_address, const ShaderCompileKey& key, double compile_ms,
                         std::span<const uint32_t> module);

// The exit report, without a trailing newline. Empty when nothing was compiled.
std::string shader_compile_report();

// The line for one program, for the test. Empty when it has no variants.
std::string shader_variant_line(uint64_t program_address);
void reset_shader_variants_for_test();

}   // namespace prosper::gpu
