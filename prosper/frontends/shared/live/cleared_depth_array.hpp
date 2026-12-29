// cleared_depth_array.hpp -- what the HTILE of a sampled array of depth layers says about each layer.
#pragma once

#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/tile.hpp"

#include <vector>

namespace prosper::frontend {
// One answer per layer; empty when the array has no HTILE that prosper reads. Layers that prosper
// itself has drawn are not part of the answer: it never updates the guest's HTILE. The answer is
// kept until something writes the plane.
std::vector<prosper::gpu::HtileLayer> depth_array_htile(const prosper::gpu::ShaderResource& r);
// Every texel of the array is 0.0, and the bytes at its base are not texels.
bool depth_array_is_cleared(const prosper::gpu::ShaderResource& r);
}   // namespace prosper::frontend
