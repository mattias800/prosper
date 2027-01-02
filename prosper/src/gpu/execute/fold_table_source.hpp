// A table of descriptors of which a scalar load takes one, at an offset only the GPU knows.
#pragma once
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/scalar_offset_form.hpp"
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace prosper::gpu {
struct DecodedBufferDescriptor;

struct FoldTableSource {
    uint32_t load_pc = 0xFFFFFFFFu;
    uint64_t base = 0;
    uint32_t stride = 0;
    uint32_t records = 0;
    uint32_t element_offset = 0;   // byte offset of the V# inside each table record
    bool textures = false;   // T#s: `base` is the first one, and `records` may be a guess
    bool counted = true;   // `records` is the guest's own bound
    uint32_t whole_records = 0;   // T#s: how many the guest's own bound allows; 0 without one
};
// A V# table that the four-dword load `in` reads through the bounded buffer `outer`, at a register
// offset of this `form`.
std::optional<FoldTableSource> fold_buffer_table(const Rdna2Inst& in, const ScalarOffsetForm& form,
                                                 const DecodedBufferDescriptor& outer);
// A T# table that the eight-dword load `in` reads, through `outer` or else from the raw pointer `base`,
// which bounds nothing.
std::optional<FoldTableSource> fold_texture_table(const Rdna2Inst& in, const ScalarOffsetForm& form,
                                                  uint64_t base,
                                                  const DecodedBufferDescriptor* outer);

using TextureWords = std::array<uint32_t, 8>;
struct TextureTableContents {
    std::vector<std::pair<uint32_t, TextureWords>> textures;   // the elements that hold one
    bool none = false;   // it was read, and no element is a T# that we merely cannot use
    std::string what;   // for a log line
};
// Reads as `read` does: nullopt where nothing is mapped. A table without a bound ends at the first
// words that are no T#.
TextureTableContents
read_texture_table(const FoldTableSource& table,
                   const std::function<std::optional<TextureWords>(uint64_t)>& read);
// Says once for each program and image instruction what its texture table held.
void note_texture_table(uint64_t program, uint32_t pc, const std::string& what);
}   // namespace prosper::gpu
