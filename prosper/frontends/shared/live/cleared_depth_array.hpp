// cleared_depth_array.hpp -- a sampled array of depth layers that the game cleared through HTILE.
#pragma once

#include "gpu/resources/shader_resources.hpp"

namespace prosper::frontend {
// Every texel of the array is 0.0: its HTILE plane, which says so, is all zero, and the bytes at its
// base are not texels. Layers that prosper itself has drawn are not part of the answer: it never
// updates the guest's HTILE. The answer is kept until something writes the plane.
bool depth_array_is_cleared(const prosper::gpu::ShaderResource& r);
}   // namespace prosper::frontend
