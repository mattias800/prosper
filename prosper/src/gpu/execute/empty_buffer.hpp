// Exact-PC zero marker from a genuinely folded use of an empty buffer (NUM_RECORDS=0): loads give zero,
// stores and atomics touch nothing.
#pragma once

#include "gpu/resources/shader_resources.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>

namespace prosper::gpu {
struct SrtUse;
struct Rdna2Inst;
// Whether this BUFFER_LOAD_FORMAT gives zeros in every component it loads.
bool reads_zero_from_empty_buffer(const Rdna2Inst& in, uint32_t descriptor_word3);
// Revalidate the observation against its exact instruction and, for a scalar one, its byte bounds.
// Reflection's normalized null resource alone never grants this marker.
std::optional<ShaderResource> empty_buffer_resource(const SrtUse& use, const uint32_t* code,
                                                    size_t dwords);
}   // namespace prosper::gpu
