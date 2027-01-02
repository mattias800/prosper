// images_beside_atomics.hpp — compute images that a program loads or stores as well as counts in.
//
// A compute program's 32-bit image atomics work on a buffer, while its plain loads and stores have a
// storage image. Two uses of one image then see two copies of it: the loads miss what the atomics
// wrote, and both copies go home. So loads and stores of such an image use the buffer too. AMD's
// single-pass downsampler counts its finished groups this way and resets the counter (007 First Light).
// An IMAGE_LOAD that the front half publishes as a sampled texture is not one of them: it still has its
// own copy.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <cstdint>
#include <set>
#include <span>
#include <vector>

namespace prosper::gpu {

std::vector<uint32_t> image_atomic_pcs(std::span<const Rdna2Inst> ins);

// The bindings of `table` with the same 32-bit texels as an image used at one of `atomic_pcs`.
std::set<uint32_t> images_beside_atomics(std::span<const uint32_t> atomic_pcs,
                                         const ShaderResourceTable& table);

}   // namespace prosper::gpu
