#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace prosper::gpu {
struct AgcShaderHeader;
struct ShaderCodeAnalysis;

// Bounds for raw host-side shader walkers, not shader/entry/resource authority. Callers retain
// the normal submitted-input stability contract; this observation does not exclude CPU writers
// or arbitrary native remaps. No code word is read to discover the range.
//
// With a registered header, authenticate its ENTIRE declared byte extent before returning the
// smaller caller budget. Without one, return only the actual contiguous readable dword prefix
// of that budget. A short/headerless shader therefore need not map an artificial maximum blob.
size_t shader_source_dwords(uint64_t address, size_t maximum_dwords,
                            const AgcShaderHeader* registered_header = nullptr);

// Diagnostic/native entry without an already selected header. A present but malformed or
// unreadable registration never falls back to a guessed headerless window.
size_t native_shader_source_dwords(uint64_t address, size_t maximum_dwords);

// Says once per program, in the log, why the two functions above answered 0 for it: what its header
// holds now, whether that range is readable, and what the newest registration of the address says.
// `draw` describes the draw that wanted it: one that writes no colour may only have inherited a
// pixel shader the guest already freed.
void report_unavailable_shader_source(const char* stage, uint64_t address,
                                      const AgcShaderHeader* registered_header, const char* draw);

// Cold walkers only: reject a cut-off encoded instruction rather than laundering the decoder's
// legacy clamped operand storage into a complete native program. Ordinary bounded prefixes need
// not contain END (the scalar fold also accepts such streams); unknown full words stay observable.
// The caller must first bound dwords with shader_source_dwords; these do not authorize guest VA.
size_t shader_source_code_span(const uint32_t* code, size_t dwords);
std::vector<uint32_t> shader_source_snapshot(const uint32_t* code, size_t dwords);

// Cold code-span derivation also owns any failed terminal-tail probe's validation bytes. Warm
// matching checks those separately; they never grant shader or executable-code authority.
size_t shader_analysis_source_span(ShaderCodeAnalysis&, const uint32_t* code, size_t dwords);
bool shader_analysis_source_matches(const ShaderCodeAnalysis&, const uint32_t* code, size_t dwords);
} // namespace prosper::gpu
