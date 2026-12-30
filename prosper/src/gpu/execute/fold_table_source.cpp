#include "gpu/execute/fold_table_source.hpp"
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/scalar_offset_form.hpp"
#include "gpu/recompiler/texture_table.hpp"
#include "host/memory/guest_memory_topology.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <set>

namespace prosper::gpu {
std::optional<FoldTableSource> fold_buffer_table(std::span<const Rdna2Inst> ins, size_t at,
                                                 const DecodedBufferDescriptor& outer,
                                                 bool wave32) {
    const Rdna2Inst& in = ins[at];
    // The register holds record * stride, and may add the V#'s place in the record.
    const ScalarOffsetForm form = scalar_offset_form(ins, at, in.src[1].value, wave32);
    // The emitter picks record SOFFSET / stride, so only the rest is a place in it.
    const bool whole_records = outer.stride && form.multiple % outer.stride == 0u;
    const uint32_t element = in.literal + (whole_records ? form.constant_in(outer.stride) : 0u);
    // Every bound here is the guest's own declaration, and an element must fit its record.
    if (outer.base <= 0x10000u || outer.stride < 16u || outer.size_bytes == 0u ||
        outer.size_bytes % outer.stride != 0u || static_cast<int32_t>(in.literal) < 0 ||
        element % 4u != 0u || static_cast<uint64_t>(element) + 16u > outer.stride)
        return {};
    const uint64_t records = outer.size_bytes / outer.stride;
    if (records > kMaxSelectedTableRecords) return {};
    return FoldTableSource{.load_pc = in.pc,
                           .base = outer.base,
                           .stride = outer.stride,
                           .records = static_cast<uint32_t>(records),
                           .element_offset = element};
}

std::optional<FoldTableSource> fold_texture_table(std::span<const Rdna2Inst> ins, size_t at,
                                                  uint64_t base,
                                                  const DecodedBufferDescriptor* outer,
                                                  bool wave32) {
    const auto shape = texture_table_shape(ins, at, wave32);
    if (!shape) return {};
    const int64_t first = shape->first + static_cast<int32_t>(ins[at].literal);
    if (first < 0 || first % 4 != 0 || base <= 0x10000u || base % 4u != 0u) return {};
    FoldTableSource table{.load_pc = ins[at].pc,
                          .base = base + static_cast<uint64_t>(first),
                          .stride = shape->stride,
                          .records = kMaxTextureTableElements,
                          .textures = true,
                          .counted = false};
    if (outer) {
        const uint64_t end = outer->size_bytes, start = static_cast<uint64_t>(first);
        if (end < start + sizeof(TextureWords)) return {};
        const uint64_t records = (end - start - sizeof(TextureWords)) / table.stride + 1u;
        table.counted = records <= table.records;
        table.records = static_cast<uint32_t>(std::min<uint64_t>(records, table.records));
        table.whole_records = static_cast<uint32_t>(std::min<uint64_t>(records, UINT32_MAX));
    }
    return table;
}

TextureTableContents
read_texture_table(const FoldTableSource& table,
                   const std::function<std::optional<TextureWords>(uint64_t)>& read) {
    TextureTableContents found;
    auto& textures = found.textures;
    uint32_t empty = 0, other = 0, unusable = 0, index = 0;
    for (; index < table.records; ++index) {
        const auto words = read(table.base + uint64_t{index} * table.stride);
        if (!words) break;
        found.none = true;   // unless something else turns up
        if (std::ranges::all_of(*words, [](uint32_t word) { return word == 0; })) {
            ++empty;
            continue;
        }
        const DecodedImageDescriptor image = decode_image_descriptor(words->data());
        // A slot of an arena may hold anything, also words that would pass for a T#.
        const char* reject = image_descriptor_reject_reason(image);
        const bool mapped =
            guest_readable(image.base, 1) || guest_virtual_address_tracked(image.base);
        if (reject || !mapped) {
            ++other;
            if (reject && !image_reject_reason_is_not_a_descriptor(reject) && mapped) ++unusable;
            if (!table.counted) break;
            continue;
        }
        textures.emplace_back(index, *words);
    }
    // Words that name memory nobody mapped are what an arena's leftovers look like, as null_texture.cpp
    // says of a single T#.
    found.none = found.none && textures.empty() && unusable == 0;
    found.what = std::to_string(textures.size()) + " textures, " + std::to_string(empty) +
                 " empty, " + std::to_string(other) + " not a texture, of " +
                 std::to_string(index) +
                 (table.counted ? " read" : " read, the program gives no bound");
    return found;
}

void note_texture_table(uint64_t program, uint32_t pc, const std::string& what) {
    using Use = std::pair<uint64_t, uint32_t>;
    thread_local std::set<Use> said_here;   // so that a program's next draws take no lock
    if (said_here.size() >= 256 || !said_here.emplace(program, pc).second) return;
    static std::mutex mutex;
    static std::set<Use> said;
    const std::scoped_lock lock(mutex);
    if (said.emplace(program, pc).second)
        std::fprintf(stderr, "[texture-table] program=0x%llx pc=%u: %s\n",
                     static_cast<unsigned long long>(program), pc, what.c_str());
}
}   // namespace prosper::gpu
