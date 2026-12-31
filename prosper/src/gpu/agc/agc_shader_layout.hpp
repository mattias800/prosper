// agc_shader_layout.hpp — the guest AGC/Gen5 shader-header + V#/T#/S# descriptor layout, and the
// front-half builder that turns a shader's resource usage into a ShaderResourceTable (the contract in
// shader_resources.hpp). The bit layouts here are the FRONT-HALF's to own (see RESOURCE_BINDING.md);
// the recompiler only consumes the resulting DataFormat/binding.
//
// Layouts cross-checked against Kyty (PS5/RDNA2 gfx1030, same target): the SDK `Shader`/`ShaderUserData`
// (Shader.h:911/974) and the buffer resource descriptor V# (ShaderBufferResource getters: Base48,
// Stride[16:29], NumRecords=word2, Format[12:18]).
#pragma once
#include "gpu/resources/shader_resources.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace prosper::gpu {

// One entry of a ShaderUserData sharp array: a 16-bit {offset_dw:15, size:1}. offset_dw is the dword
// index of the descriptor within the shader's user-data SGPR block; 0x7fff = empty slot.
struct AgcShaderSharp {
    uint16_t bits = 0;
    uint32_t offset_dw() const { return bits & 0x7fffu; }
    uint32_t size()      const { return (bits >> 15) & 1u; }
    bool     empty()     const { return offset_dw() == 0x7fffu; }
};

// Shader resource-usage table (Kyty ShaderUserData, Shader.h:911). Categories (from ShaderParseUsage2):
//   direct_resource_offset[type]: type 8 = vertex buffer, type 10 = vertex attrib (value = SGPR index)
//   sharp_resource_offset[0]: read-only T#/V# resources (4-dword V# entries use size=1; some T#s do too)
//                         [1]: writable T#/V# resources (4-dword V# entries use size=1)
//                         [2]: samplers   [3]: constant/storage buffers
struct AgcShaderUserData {
    uint16_t*       direct_resource_offset;      // +0x00
    AgcShaderSharp* sharp_resource_offset[4];    // +0x08
    uint16_t        eud_size_dw;                 // +0x28
    uint16_t        srt_size_dw;                 // +0x2a
    uint16_t        direct_resource_count;       // +0x2c
    uint16_t        sharp_resource_count[4];     // +0x2e
};

// The shader "specials" block (Kyty Shader.h:947; pointed to by header +0x28) — only the user-data
// range. user_data_range_start/end give the DWORD range within the stage's SPI_SHADER_USER_DATA_*
// register block that this shader's SGPR-visible user data occupies (e.g. DOLL's UE4 Slate VS
// declares [0,8) for its {V#, ptr, ptr} block). Direct and sharp offsets are NOT relative to the start:
// The Blood of Dawnwalker's compute programs declare [4,14), set s0..s3 separately, and name the
// extended user data at direct offset 12, where s[12:13] holds the pointer.
struct AgcShaderSpecials {
    uint8_t  pad[0x14];
    uint16_t user_data_range_start;   // +0x14 (dwords, relative to USER_DATA_<stage>_0)
    uint16_t user_data_range_end;     // +0x16
};

// One packed shader input/output semantic (Kyty Shader.h:958). Keep the storage as a raw dword:
// C++ bitfield allocation is implementation-defined, while these accessors describe the SDK ABI.
struct AgcShaderSemantic {
    uint32_t bits = 0;
    uint32_t semantic()         const { return  bits        & 0xffu; }
    uint32_t hardware_mapping() const { return (bits >>  8) & 0xffu; }
    bool     is_flat_shaded()   const { return ((bits >> 22) & 1u) != 0; }
    bool     is_custom()        const { return ((bits >> 24) & 1u) != 0; }
    uint32_t default_value()    const { return (bits >> 28) & 0x3u; }
    uint32_t default_value_hi() const { return (bits >> 30) & 0x3u; }
};
static_assert(sizeof(AgcShaderSemantic) == 4, "AGC semantic is one dword");

// The SDK shader header (Kyty Shader.h:974) — only the fields the resource builder needs.
struct AgcShaderHeader {
    uint32_t           file_header;   // +0x00 '1234'
    uint32_t           version;       // +0x04
    AgcShaderUserData* user_data;     // +0x08
    const void*        code;          // +0x10
    const void*        cx_registers;  // +0x18
    const void*        sh_registers;  // +0x20
    const AgcShaderSpecials* specials;// +0x28
    const AgcShaderSemantic* input_semantics;  // +0x30
    const AgcShaderSemantic* output_semantics; // +0x38
    uint32_t           header_size;             // +0x40
    uint32_t           shader_size;             // +0x44
    uint32_t           embedded_constant_buffer_size_dqw; // +0x48
    uint32_t           target;                  // +0x4c
    uint32_t           num_input_semantics;     // +0x50
    uint16_t           scratch_size_dw_per_thread; // +0x54
    uint16_t           num_output_semantics;    // +0x56
    uint16_t           special_sizes_bytes;     // +0x58
    uint8_t            type;          // +0x5a (2=VS/ES, 1=PS, 0=CS)
    uint8_t            num_cx_registers; // +0x5b
    uint8_t            num_sh_registers; // +0x5c
};
static_assert(offsetof(AgcShaderHeader, input_semantics) == 0x30 &&
              offsetof(AgcShaderHeader, num_input_semantics) == 0x50 &&
              offsetof(AgcShaderHeader, type) == 0x5a,
              "AgcShaderHeader must match the SDK blob layout");

// Hardware SPI_PS_INPUT_CNTL values derived from an ES/GS producer and a PS consumer's semantic
// metadata. Each valid control maps one logical PS input either to the matching producer PARAM slot
// or to OFFSET=0x20 + DEFAULT_VAL when the producer does not export that semantic. Custom inputs also
// set the explicit parameter-cache pass-through mask used by the portable interpolation fallback.
struct AgcPixelInputControls {
    std::array<uint32_t, 32> controls{};
    uint32_t valid_mask = 0;
    uint32_t passthrough_mask = 0;
};
AgcPixelInputControls derive_agc_pixel_input_controls(const AgcShaderHeader* producer,
                                                      const AgcShaderHeader* pixel);

// A decoded buffer resource descriptor (V#, 4 dwords). base/stride/num_records per Kyty's getters;
// format+num_components come from gfx1030's combined seven-bit FORMAT. `size_bytes` is the backing
// region size.
struct DecodedBufferDescriptor {
    bool operator==(const DecodedBufferDescriptor&) const = default;
    uint64_t   base = 0;
    uint32_t   stride = 0;
    uint32_t   num_records = 0;
    uint32_t   size_bytes = 0;
    DataFormat format = DataFormat::Float32;
    uint32_t   num_components = 1;
    // DST_SEL_X/Y/Z/W channel routing (WORD3 [2:0]/[5:3]/[8:6]/[11:9]) — the same three-bit SQ_SEL
    // enum the T# uses: 0 = constant 0, 1 = constant 1, 4/5/6/7 = the stored R/G/B/A component
    // (2 and 3 reserved). Default = identity. This names which STORED component each RETURNED
    // channel takes, and is a separate field from FORMAT, which names how many components exist and
    // how they are encoded. Which instructions apply it is fixed by RDNA2 ISA (document 70648)
    // Table 31: **only** MUBUF `buffer_load_format_*` / `buffer_store_format_*` take it from the
    // resource. MTBUF `tbuffer_*` and every raw load/store/atomic use identity regardless of what
    // the descriptor says, so decoding the field here is not permission to apply it anywhere (#2869).
    uint8_t    dst_sel[4] = {4, 5, 6, 7};
    // True when the descriptor names a packed format whose exact semantics are known to be
    // unsupported (currently non-identity DST_SEL or scaled 2_10_10_10). Dynamic fetch recovery
    // must not reinterpret this deliberate rejection as the legacy unresolved-format Float32 fallback.
    bool       forbid_unknown_fallback = false;
};

// Decode a 4-dword V# (RDNA2/Gen5 buffer resource). Pure; exposed for reuse + testing.
DecodedBufferDescriptor decode_buffer_descriptor(const uint32_t v[4]);
// The bytes of one typed element, packed formats included.
uint32_t buffer_element_bytes(DataFormat format, uint32_t components);
// The bytes that typed loads through a V# can reach. With OOB_SELECT 1 and 2 (WORD3 [29:28]) the
// hardware checks the record index and not where the element ends, so the last record's element
// counts whole even if it is longer than the stride. The case that matters is stride 0 with one
// record: a value for the whole draw, where NUM_RECORDS alone reads as one byte. Unreal Engine 5
// passes each draw's place in the scene's instance list that way.
uint32_t buffer_bytes_with_whole_elements(const DecodedBufferDescriptor& d, uint32_t word3,
                                          uint32_t element_bytes);

// Carry a decoded V#'s DST_SEL into the ShaderResource the recompiler consumes. Every site that
// builds a buffer-class ShaderResource from a V# must call this: `ShaderResource::swizzle` defaults
// to identity, so omitting it does not fail loudly — it silently asserts a routing the descriptor
// never claimed, which is the whole of #2869. The T# sites assign the same field directly because
// their decoded struct has always carried it.
inline void apply_buffer_descriptor_swizzle(ShaderResource& r, const DecodedBufferDescriptor& d) {
    r.swizzle[0] = d.dst_sel[0]; r.swizzle[1] = d.dst_sel[1];
    r.swizzle[2] = d.dst_sel[2]; r.swizzle[3] = d.dst_sel[3];
}

// A decoded GFX10 BVH resource descriptor (4 dwords). Unlike an image T#, IMAGE_BVH_INTERSECT_RAY
// consumes a compact descriptor whose base is expressed in 256-byte units and whose size is a
// 42-bit, 64-byte-unit count-minus-one. TYPE=8 identifies the BVH descriptor class.
struct DecodedBvhDescriptor {
    uint64_t base = 0;
    uint64_t size_bytes = 0;
    uint8_t type = 0;
    uint8_t box_grow = 0;
    bool triangle_return_mode = false;
    bool box_node_64b = false;
    bool sort_enabled = false;
};

// Decode a 4-dword GFX10 BVH descriptor. Pure; exposed for reuse + testing.
DecodedBvhDescriptor decode_bvh_descriptor(const uint32_t v[4]);

// A decoded image resource descriptor (T#, 8 dwords / 256-bit). Layout = Kyty ShaderTextureResource
// Gen5 getters (Base40/Width5/Height5/Format/TileMode). `base` is the byte address of the texel data
// in unified guest memory. `tile_mode` 0 = linear (no detiling needed); non-zero = GPU-tiled. GFX10
// DCC state lives in WORD6/7 and is kept separately from the base allocation: compressed texels are
// not meaningful without the metadata surface.
struct DecodedImageDescriptor {
    uint64_t base = 0;
    uint32_t width = 0, height = 0, depth = 1;
    uint32_t base_array = 0;
    uint32_t format = 0;      // Gen5 surface-format enum (fields[1] bits 20..28)
    uint32_t tile_mode = 0;   // 0 = linear
    uint8_t  base_level = 0;  // WORD3[15:12]
    uint8_t  last_level = 0;  // WORD3[19:16]
    uint8_t  max_mip = 0;     // WORD5[7:4], total allocation's final mip level
    uint8_t  type = 0;        // SQ_RSRC_IMG dim (GFX10: 8=1D, 9=2D, 10=3D, 11=CUBE, 12=1D_ARRAY, 13=2D_ARRAY).
                              // NB: 9 = plain 2D (already handled); 2D_ARRAY is 13 — the decode code in
                              // agc_shader_layout.cpp / gpu_executor.cpp uses these correct values (#378).
    // For TYPE 14/15 (2D_MSAA[/ARRAY]), LAST_LEVEL is log2(fragment/sample count), not a mip index.
    // Keeping the decoded count explicit prevents the ordinary mip-chain logic from interpreting the
    // observed LAST_LEVEL=2 descriptor as three mips instead of four samples.
    uint32_t sample_count = 1;
    // DST_SEL_X/Y/Z/W channel swizzle (WORD3 [2:0]/[5:3]/[8:6]/[11:9]); SQ_SEL enum:
    // 0=0, 1=1, 4=X(R), 5=Y(G), 6=Z(B), 7=W(A). Default = identity (R,G,B,A).
    uint8_t  dst_sel[4] = {4, 5, 6, 7};
    uint32_t max_uncompressed_block_size = 0; // WORD6[16:15]
    uint32_t max_compressed_block_size = 0;   // WORD6[18:17]
    bool     meta_pipe_aligned = false;       // WORD6[19]
    bool     write_compress_enabled = false;  // WORD6[20]
    bool     compression_enabled = false;     // WORD6[21]
    bool     alpha_is_on_msb = false;          // WORD6[22]
    bool     color_transform = false;          // WORD6[23]
    uint64_t metadata_addr = 0;                // 40-bit META_DATA_ADDRESS, in 256-byte units
};
// Decode an 8-dword T# (RDNA2/Gen5 image resource). Pure; exposed for reuse + testing.
DecodedImageDescriptor decode_image_descriptor(const uint32_t t[8]);

// Convert SQ_RSRC_IMG TYPE (8..15) to the MIMG dim convention (0..7). Unknown values retain the
// long-standing 2D fallback.
uint32_t image_type_to_dim(uint8_t type);
// The same for a whole descriptor. A multisampled image of one sample per pixel is a plain one.
uint32_t image_descriptor_dim(const DecodedImageDescriptor& descriptor);

// GFX10 image descriptors use only SQ_RSRC_IMG TYPE values 8..15. Buffer V# tables are frequently
// eight-dword aligned too, so this discriminator is part of validating a candidate T# rather than a
// cosmetic decode detail.
inline bool valid_image_type(uint8_t type) { return type >= 8 && type <= 15; }

// The image types whose per-layer byte stride image_base_level_view() models exactly: cube faces
// (11) and 2D-array slices (13) each own a complete, independently aligned thin-2D mip chain, so a
// selected slice's byte origin is BASE + BASE_ARRAY * chain-bytes. 3D and MSAA resources have
// different slice semantics and stay fail-closed. Named once and consulted by both the view
// computation and the descriptor validator so the two can never drift apart.
// A 1D array (12) is a 2D array whose slices have one row.
inline bool image_type_has_modeled_layer_stride(uint8_t type) {
    return type == 11 || type == 12 || type == 13;
}

// Why a decoded T# cannot become a shader resource, or nullptr when it can. Returns a short stable
// reason string so a dropped texture is diagnosable rather than silently absent: a sampling draw
// whose T# never materializes is rejected by the recompiler as an unresolved descriptor, which
// looks identical to a provenance failure from the reject line alone. Shared by every
// materialization path (declared sharps and both const-fold descriptor-use paths) so one predicate
// governs them all.
const char* image_descriptor_reject_reason(const DecodedImageDescriptor& d);

// True for the reject reasons that mean "these eight words are not a T# at all" -- an encoding no
// real descriptor carries (no image type, an inverted layer range, a reserved selector, a base no
// texture can have) -- as opposed to a well-formed descriptor prosper does not model yet, such as
// `base-array-on-unmodelled-type`, which must keep refusing visibly (the fatal-gap rule). This is
// what lets a stale, never-written slot be bound null without hiding a modelling gap (#4796).
// Unknown reasons answer false, so a new reject reason is fail-visible until someone classifies it.
bool image_reject_reason_is_not_a_descriptor(const char* reason);

// The TYPE field of these T# words is a buffer's (0..7), so whatever they are, they name no image.
// CONFIDENCE: MED that sampling one reads zeros. The ISA (70648, chapter 8) says so of an all-zero
// resource and of an invalid format only. Earthion binds leftover stack bytes with type 0 in its
// afterglow pass, every frame: on the console that neither faults nor ruins the picture.
inline bool image_descriptor_names_no_image(const std::array<uint32_t, 8>& t8) {
    return t8[3] >> 28 < 8u;
}

// A Gen5/GFX10 T# IMG_FMT (the 9-bit combined format field) decoded to sizing + conversion info.
// bytes_per_block is the byte size of one block_width x block_height texel block — for uncompressed
// formats block dims are 1x1 and it equals bytes-per-texel; for BCn blocks are 4x4.
struct Gen5ImageFormatInfo {
    DataFormat format         = DataFormat::Unknown;
    uint32_t   num_components = 0;
    uint32_t   bytes_per_block = 0;
    uint32_t   block_width = 1, block_height = 1;
    bool       srgb = false;   // gamma-encoded variant (sampling it as UNORM is a gamma error only,
                               // not garbage — the numbering distinguishes e.g. 56 vs 130)
    bool       snorm = false;  // signed-normalized BCn variant (BC4/BC5_SNORM, fmt 176/178): the
                               // UNORM8 upload path can't carry signed samples, so callers keep
                               // skipping these (the UNORM decode would be numerically wrong).
};

inline constexpr uint32_t kMaxImageLevels = 16;
// Makes the T# name the one level `mip` levels above its BASE_LEVEL. False, and unchanged, when the
// chain has no such level: a store there is dropped by the hardware.
bool select_image_level(std::array<uint32_t, 8>& t8, uint32_t mip);

// The single mip level Prosper uploads for a T# view. GFX10 descriptor BASE_ADDRESS names the
// entire allocation, whose mip-tail-first layout can put BASE_LEVEL at a non-zero byte offset.
struct DecodedImageView {
    // NOT redundant, and do not delete it as noise. A user-declared default constructor makes this
    // a non-aggregate under C++20 (P1008R1), which turns every POSITIONAL braced initialization of
    // it into a compile error while `V v;`, `V v{};` and `return {};` keep working. That is the
    // point: this struct grew five fields in #3048, and the tree's one positional initializer
    // silently re-bound its last value onto a new field -- leaving `supported` at its default
    // `true` and killing a BASE_ARRAY guard with no diagnostic, because `bool -> uint32_t` is a
    // promotion rather than a narrowing. A test can pin the function that used to hold that
    // initializer; only this line stops the same shape appearing at a NEW call site. Verified on
    // gcc 16 -Wall -Wextra: named/value/`{}` initialization compiles, `DecodedImageView{a, b, ...}`
    // does not. Assign by name, or add designators.
    DecodedImageView() = default;

    uint64_t base = 0;
    uint32_t width = 0, height = 0;
    // Selected level's depth (3D views shift it by BASE_LEVEL like width/height; 2D views
    // carry the descriptor depth through). Callers sizing a backing store must use this,
    // not the descriptor's allocation-wide depth.
    uint32_t depth = 0;
    size_t mip_offset = 0;
    // Packed-tail views keep `base` at the allocation's first shared macroblock. mip_offset is the
    // byte origin inside that block and must be applied by the tail-aware detile/writeback helpers.
    bool in_mip_tail = false;
    uint32_t mip_tail_bytes = 0;
    uint32_t mip_tail_x = 0, mip_tail_y = 0;
    // A 3D chain interleaved per slab (tiled_volume_mip_layout). `base` stays at the allocation.
    bool volume_chain = false;
    // Multi-layer thin arrays and cube faces keep gpu_addr at the selected first slice's allocation
    // base. Each layer owns one complete mip chain, so backends select this view at
    // base + layer*layer_stride + layer_mip_offset (or use the tail coordinates for a packed tail).
    size_t layer_stride = 0;
    size_t layer_mip_offset = 0;
    // The exact inputs tiled_mip_level_layout needs to place ANY level of this allocation, kept
    // beside the selected level's own placement so a backend that must materialize the declared
    // chain does not have to re-decode the T#. Zero element extent = not modelled (#3048).
    uint32_t chain_element_width = 0;
    uint32_t chain_element_height = 0;
    uint32_t chain_bytes_per_block = 0;
    uint32_t chain_max_mip = 0;
    uint32_t chain_base_level = 0;
    // False when BASE_LEVEL selects a mip whose layout this helper cannot prove. Callers must reject
    // the binding instead of silently sampling the allocation's base level with the wrong dimensions.
    bool supported = true;
};
// The guard above, made self-defending: deleting the defaulted constructor to "tidy up" would make
// this an aggregate again and silently re-open positional initialization. This fails the build
// instead.
static_assert(!std::is_aggregate_v<DecodedImageView>,
              "DecodedImageView must stay a non-aggregate so positional braced initialization "
              "cannot silently re-bind its fields when the struct grows (#3048/#3197)");
// The view for a descriptor whose Gen5 format prosper cannot map. Such a binding can still
// recompile as a format-free storage image, but no mip or slice placement is derivable for it, so
// this builds the allocation base by hand and fails closed on any descriptor that selects something
// other than level zero of slice zero: an unshifted base under a selected slice binds slice ZERO's
// texels silently, and for a STORAGE image it also writes slice N's results into slice zero's guest
// bytes.
//
// This exists as a function, rather than as a braced initializer at its one call site, because that
// initializer was POSITIONAL: adding a field to DecodedImageView re-bound its last value and made
// `supported` fall back to its default `true`, killing the guard with no compiler diagnostic
// (`bool -> uint32_t` is a promotion, not a narrowing). Every field below is named. Do not convert
// this back to an aggregate initializer, and do not add a positional one elsewhere.
inline DecodedImageView unmapped_format_image_view(const DecodedImageDescriptor& d) {
    DecodedImageView view;
    view.base = d.base;
    view.width = d.width;
    view.height = d.height;
    view.depth = d.depth;
    view.supported = d.base_level == 0 && d.base_array == 0;
    // Everything else stays at its default: no mip offset, no tail, no layer stride, and no
    // allocation-wide mip placement (zero element extent = not modelled, #3048).
    return view;
}

// Copy the allocation-wide mip placement from a decoded view onto the resource it produced. Three
// separate sites build a Texture/StorageImage ShaderResource from a (descriptor, view) pair; they
// have drifted before (#2265), so the provenance travels through one function rather than three
// copies of five assignments.
// Do two descriptors agree about the MIP CHAIN they would materialize? (#3205)
//
// The five `mip_chain_*` fields describe an allocation-wide chain, and they are only part of an
// image's IDENTITY when a chain is actually materialized. A single-level image is fully described
// by its extent, format, tiling and address; its chain provenance describes nothing.
//
// That distinction is load-bearing rather than tidy, because the provenance is NOT populated
// uniformly: `image_base_level_view` fills it in, while `unmapped_format_image_view` deliberately
// leaves it at zero ("no allocation-wide mip placement -- zero element extent = not modelled").
// Comparing it unconditionally therefore made two IDENTICAL single-level descriptors for the same
// guest address compare unequal purely by which construction path built them.
//
// The cost of getting this wrong is not a cache miss. Descriptors that fail to compare equal stop
// aliasing one Vulkan image, and callers depend on that aliasing: GTA V's 4K output shader writes
// the four 8x8 quadrants of each 16x16 block through four bindings at a single address, so losing
// the alias drops three of four stores and renders a checkerboard over the frame. Measured on
// PPSA04263 before this guard: 33,615 aliasing rejections across 46 distinct addresses in under a
// minute, and EVERY ONE of them had `declared_mip_levels == 1` on both sides -- not one involved a
// chain at all.
//
// `declared_mip_levels` itself is compared by the caller and is genuinely part of identity; this
// predicate covers only the derived provenance.
inline bool shader_resource_mip_chain_provenance_matches(const ShaderResource& a,
                                                         const ShaderResource& b) {
    // No chain on either side: the provenance describes nothing, so it cannot distinguish them.
    // The levels of an interleaved volume have one address, so there it is all that does.
    if (a.declared_mip_levels < 2u && b.declared_mip_levels < 2u &&
        !shader_resource_in_volume_chain(a) && !shader_resource_in_volume_chain(b))
        return true;
    return a.mip_chain_element_width == b.mip_chain_element_width &&
           a.mip_chain_element_height == b.mip_chain_element_height &&
           a.mip_chain_bytes_per_block == b.mip_chain_bytes_per_block &&
           a.mip_chain_max_level == b.mip_chain_max_level &&
           a.mip_chain_base_level == b.mip_chain_base_level;
}


inline void shader_resource_apply_mip_chain_provenance(ShaderResource& r,
                                                       const DecodedImageView& view) {
    r.mip_chain_element_width = view.chain_element_width;
    r.mip_chain_element_height = view.chain_element_height;
    r.mip_chain_bytes_per_block = view.chain_bytes_per_block;
    r.mip_chain_max_level = view.chain_max_mip;
    r.mip_chain_base_level = view.chain_base_level;
}

DecodedImageView image_base_level_view(const DecodedImageDescriptor& descriptor,
                                       const Gen5ImageFormatInfo& format);
// Emit one diagnostic per unsupported layout signature. Callers use this immediately before
// rejecting the binding; deduplication keeps per-draw resource rebuilds from flooding stderr.
void warn_unsupported_image_view(const DecodedImageDescriptor& descriptor);
// Map a T#'s 9-bit Gen5 IMG_FMT value to format info. Returns false (out left Unknown/zero) for
// values not in the table — callers must not assume RGBA8 for those (#65). Pure; exposed for testing.
bool gen5_image_format(uint32_t fmt, Gen5ImageFormatInfo* out);
// What an image descriptor says of a resource: where its texels are, their format and order. Leaves
// the class, the size in bytes, the sampler and the provenance to the caller.
void apply_image_view(ShaderResource& r, const DecodedImageDescriptor& descriptor,
                      const Gen5ImageFormatInfo& format, const DecodedImageView& view);

// FRONT-HALF DELIVERABLE: build the resource table a shader uses. `user_sgprs` is the shader's bound
// user-data SGPR block (num_user_sgprs dwords) — the V# descriptors live there at each sharp's
// offset_dw (Kyty ShaderParseUsage2 reads them from the user_sgpr block, not the header). Descriptor
// gpu_addr is a 1:1-mapped guest pointer the pipeline binds directly.
//
// Signature takes the user-data SGPR block because the V# descriptor bytes live there (confirmed with
// agent 1). Fills constant buffers (sharp[3], INDIRECT srt_offset provenance) + vertex buffers
// (direct usage types 8/10, DIRECT sgpr_base provenance). Textures/samplers follow.
// `user_sgpr_base` = the shader SGPR the SPI loads the user-data block into (0 for PS; 8 for NGG VS/GS,
// whose s0..s7 are system SGPRs). Each resource's sgpr_base is set to that shader SGPR so the recompiler
// resolves an s_buffer_load / image_sample by its SBASE/SRSRC register (by_sgpr_base).
ShaderResourceTable build_shader_resources(const AgcShaderHeader& shdr,
                                           const uint32_t* user_sgprs, uint32_t num_user_sgprs,
                                           uint32_t user_sgpr_base = 0);

} // namespace prosper::gpu
