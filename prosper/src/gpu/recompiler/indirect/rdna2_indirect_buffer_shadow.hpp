// Generic dispatch-owned representation for shaders that load bounded guest pointers from a source
// buffer. A title/program contract supplies the exact pointer-record domain and witness words; this
// layer owns only snapshot layout, deduplication, bounds, lifetime, and live-state revalidation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace prosper::gpu {

struct ShaderResource;
struct ShaderResourceTable;

struct IndirectBufferShadowLayout {
    uint32_t tag = 0;
    uint32_t version = 0;
    uint32_t source_stride = 0;
    uint32_t slot_bytes = 0;
    uint32_t max_pointer_records = 0;
    uint32_t witness_word_count = 0;
};

struct IndirectBufferShadowInfo {
    uint32_t slot_count = 0;
    std::vector<uint32_t> witness_words;
};

// Program contracts identify their exact indirect instruction sites and return only this bounded
// access description. The recompiler's address validation and buffer lowering remain generic.
struct IndirectBufferShadowAccess {
    uint32_t byte_offset = 0;
    uint32_t components = 0;
};

// Relocation shadows preserve the source bytes verbatim. Each proven source record names one
// bounded guest interval; overlapping intervals are normalized into disjoint packed segments.
// Each segment starts at a dword boundary and its exact bytes are followed by deterministic zero
// padding to the next boundary. Padding is physical SSBO safety for an unaligned final dword; it is
// never included in the segment's guest interval or record authority.
//
// Version 2 stores only literal 64-bit pointers and keeps the final record dword reserved/zero.
// Version 3 types that dword so a record can derive the address from an RDNA2 buffer descriptor's
// Base48 fields without rewriting the descriptor bytes.
// The translated shader keeps computing the original guest address and relocates only at a proven
// GLOBAL consumer, so guest pointer arithmetic (including high-word canonicalization) stays intact.
struct IndirectBufferRelocationLayout {
    uint32_t tag = 0;
    uint32_t version = 2;
    uint32_t max_records = 0;
    uint32_t max_segments = 0;
    uint32_t max_binding_bytes = 0;
    uint32_t witness_word_count = 0;
};

struct IndirectBufferRelocationRecord {
    enum class SourceAddressKind : uint32_t {
        RawU64 = 0,
        BufferDescriptorBase48 = 1,
    };

    uint32_t source_byte_offset = 0;
    uint64_t guest_address = 0;
    uint32_t byte_count = 0;
    SourceAddressKind source_address_kind = SourceAddressKind::RawU64;

    bool operator==(const IndirectBufferRelocationRecord&) const = default;
};

struct IndirectBufferRelocationSegment {
    uint64_t guest_address = 0;
    uint32_t byte_count = 0;
    uint32_t packed_byte_offset = 0;
};

struct IndirectBufferRelocationInfo {
    uint32_t source_bytes = 0;
    uint32_t payload_byte_offset = 0;
    uint32_t payload_bytes = 0;
    std::vector<IndirectBufferRelocationRecord> records;
    std::vector<IndirectBufferRelocationSegment> segments;
    std::vector<uint32_t> witness_words;
};

inline constexpr uint32_t kIndirectBufferRelocationHeaderBytes = 40u;
// Where the header states how many segments the directory holds.
inline constexpr uint32_t kIndirectBufferRelocationSegmentCountOffset = 20u;
inline constexpr uint32_t kIndirectBufferRelocationRecordBytes = 24u;
inline constexpr uint32_t kIndirectBufferRelocationSegmentBytes = 24u;

size_t indirect_buffer_shadow_header_bytes(const IndirectBufferShadowLayout& layout);

bool parse_indirect_buffer_shadow(
    const ShaderResource& source, const uint8_t* bytes, size_t byte_count,
    const IndirectBufferShadowLayout& layout, std::span<const uint32_t> pointer_records,
    IndirectBufferShadowInfo& info);

bool build_indirect_buffer_shadow(
    const ShaderResource& source, const uint8_t* source_bytes,
    const IndirectBufferShadowLayout& layout, std::span<const uint32_t> pointer_records,
    std::span<const uint32_t> witness_words,
    std::shared_ptr<std::vector<uint8_t>>& owner, uint32_t& slot_count);

bool current_indirect_buffer_shadow_matches(
    const ShaderResourceTable& table, const ShaderResource& source,
    const IndirectBufferShadowLayout& layout, std::span<const uint32_t> pointer_records);

bool parse_indirect_buffer_relocation(
    const ShaderResource& source, const uint8_t* bytes, size_t byte_count,
    const IndirectBufferRelocationLayout& layout,
    std::span<const IndirectBufferRelocationRecord> expected_records,
    IndirectBufferRelocationInfo& info);

// Syntax-only inspection for backend/capture boundaries that do not own the shader proof. It
// derives the serialized record directory and still enforces source-qword identity plus the exact
// canonical segment union. A compiler/discovery boundary must additionally call the overload above
// with independently derived expected records before granting relocation authority.
bool inspect_indirect_buffer_relocation(
    const ShaderResource& source, const uint8_t* bytes, size_t byte_count,
    const IndirectBufferRelocationLayout& layout,
    IndirectBufferRelocationInfo& info);

// Resolve an exact guest interval through a previously parsed relocation directory. This grants no
// authority by itself: callers must pass `info` produced by parsing against independently derived
// expected records. The returned pointer is bounded to one canonical packed segment.
const uint8_t* indirect_buffer_relocation_payload_bytes(
    const uint8_t* carrier, size_t carrier_bytes,
    const IndirectBufferRelocationInfo& info,
    uint64_t guest_address, uint32_t byte_count);

bool build_indirect_buffer_relocation(
    const ShaderResource& source, const uint8_t* source_bytes,
    const IndirectBufferRelocationLayout& layout,
    std::span<const IndirectBufferRelocationRecord> records,
    std::span<const uint32_t> witness_words,
    std::shared_ptr<std::vector<uint8_t>>& owner,
    IndirectBufferRelocationInfo& info);

bool current_indirect_buffer_relocation_matches(
    const ShaderResourceTable& table, const ShaderResource& source,
    const IndirectBufferRelocationLayout& layout,
    std::span<const IndirectBufferRelocationRecord> expected_records);

} // namespace prosper::gpu
