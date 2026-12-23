// image_sampler_words.hpp — whether an image sample names a sampler word that nothing ever defined.
#pragma once

#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu::ir {

// The module samples with the sampler the resource table resolved, whatever the four S# words hold.
// The table was resolved from the same launch words and loads, so a word that prosper holds no
// value for is harmless as long as the guest's own word had one. This is true when the program
// replaced a word of the S# by one that has none on the console either: no launch loads it and no
// instruction wrote it, or the emitter lost the write. The bound sampler is then a guess.
//
// A replaced word that comes from the launch is accepted, although prosper supplies few of those to
// the module: the word has a value on the console, and the module never uses the one it computes.
bool samples_with_an_undefined_word(const SpirvCompute& b, const RegState& rs, const Rdna2Inst& in);

}   // namespace prosper::gpu::ir
