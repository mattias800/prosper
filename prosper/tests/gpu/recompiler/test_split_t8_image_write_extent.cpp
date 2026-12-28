// test_split_t8_image_write_extent -- an earlier image_store does not revoke a descriptor proof when
// its footprint cannot reach the descriptor bytes.
//
// THE DEFECT. The split-T# proof refuses a descriptor if ANY instruction that can write memory runs
// before its consumer, because a store could rewrite the descriptor bytes the CPU snapshot read.
// Assassin's Creed Black Flag Resynced's compute program `0x407f8ae300` loads two adjacent T#s with
// one s_load_dwordx16, stores through the first and then image_loads through the second. The store
// is to a 960x540 image megabytes away from the descriptor table, so it cannot change the second
// T#, but the proof had no way to say so and the whole program was skipped (its output never ran).
//
// WHAT EACH TEST KILLS:
//   StoreToDistantImageKeepsProof        the extent is ignored again, or computed too large
//   StoreToImageOverlappingTableRefused  a store whose footprint covers the table is admitted
//   ExtentIsASupersetOfTheSurface        the footprint drops the padding or the bytes per texel
//   ExtentCountsSlices                   the footprint drops the array-slice term
//   MipChainHasSoundExtent               a tiled chain bound includes every declared level
//   LinearMipChainHasNoDescriptorOnlyExtent / LinearMipWritebackOverlappingTableRefused
//                                        registered linear pitch is ignored when granting disjointness
//   ThreeConsecutiveStoresAfterDominatingLoads  valid x16/x8 CFG loses distant admission or grants overlap
//   StoreToMipChainRefused               end to end: an R8 1280x256 chain whose 2x bound stops short
//                                        of the table is still treated as able to reach it
//   ThreeDimensionalSurfaceHasNoExtent   a 3D surface is bounded by width*height*depth, which a thick
//                                        swizzle exceeds (its depth pads to the 3D block depth)
//   StoreToThickThreeDImageRefused       end to end: a 3D store whose naive bound stops short of the
//                                        table is still treated as able to reach it
//   CompressedSurfaceHasNoExtent         a surface with metadata is given a bound that ignores the metadata
//   SamplerPredicate                     a store's unused sampler field is read as a use of s0..s3
//   X16ProofAdmitsTwoStoresDespiteUnusedSamplerField  the unused sampler field of image_store revokes the x16 proof
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/split_t8_proof.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/smem_x16_descriptor_proof.hpp"
#include "gpu/resources/linear_row_pitch.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/guest_texture_layout.hpp"
#include "gpu/texture/tile.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

using namespace prosper::gpu;

namespace {

alignas(256) uint32_t g_table[16];

// Captured shape of a 960x540 2D image T# (base is patched per test) and a 240x136 one.
std::array<uint32_t, 8> store_t8(uint64_t base) {
    return {static_cast<uint32_t>(base >> 8),
            0xc0d00000u | static_cast<uint32_t>((base >> 40) & 0xffu),
            0x0086c0efu,
            0x90900204u,
            0,
            0x00700000u,
            0,
            0};
}
// The same surface reinterpreted with another SQ_RSRC_IMG TYPE (WORD3[31:28]) and WORD4 DEPTH field.
std::array<uint32_t, 8> with_type(std::array<uint32_t, 8> t8, uint32_t type, uint32_t depth_field) {
    t8[3] = (t8[3] & 0x0fffffffu) | (type << 28);
    t8[4] = (t8[4] & ~0x1fffu) | (depth_field & 0x1fffu);
    return t8;
}
uint64_t bytes_per_block_of(const std::array<uint32_t, 8>& t8) {
    Gen5ImageFormatInfo format;
    const DecodedImageDescriptor d = decode_image_descriptor(t8.data());
    EXPECT_TRUE(gen5_image_format(d.format, &format));
    return format.bytes_per_block;
}
std::array<uint32_t, 8> load_t8() {
    return {0x421abe00u, 0xc1400000u, 0x0021c03bu, 0x90900004u, 0, 0x00700000u, 0, 0};
}

constexpr uint32_t kNop = 0xBF800000u;

// pc0      s_cbranch_execz +0           (makes the program branchy, so the CFG proof owns the load)
// pc1-2    s_load_dwordx16 s[4:19], s[2:3], 0
// pc3      s_waitcnt
// pc4-5    image_store ... s[4:11]      (the earlier writer)
// pc6-7    image_load  ... s[12:19]     (the consumer)
// pc8-9    s_dcache_inv                 (the program may read its own stores; optional)
// pc10     s_endpgm
std::vector<uint32_t> program(uint32_t refresh = 0xF4800000u) {
    // clang-format off: one line per instruction, matching the pc table above
    return {
        0xBF880000u,
        0xF4100101u, 0xFA000000u,
        0xBF8CC07Fu,
        0xF0200108u, 0x00010604u,
        0xF0000208u, 0x00030704u,
        refresh, refresh == kNop ? kNop : 0xFA000000u,
        0xBF810000u,
    };
    // clang-format on
}

std::vector<SrtUse> uses_for(const std::array<uint32_t, 8>& first,
                             const std::array<uint32_t, 8>& second,
                             const std::vector<uint32_t>& code = program()) {
    std::copy(first.begin(), first.end(), g_table);
    std::copy(second.begin(), second.end(), g_table + 8);
    const uint64_t base = reinterpret_cast<uint64_t>(g_table);
    const uint32_t seed[4] = {0u, 0u, static_cast<uint32_t>(base),
                              static_cast<uint32_t>(base >> 32u)};
    std::vector<SrtUse> result;
    resolve_dynamic_fetch(code.data(), code.size(), seed, 4, 0, &result);
    return result;
}

bool has_use(const std::vector<SrtUse>& uses, uint32_t pc) {
    return std::any_of(uses.begin(), uses.end(),
                       [pc](const SrtUse& u) { return u.kind == 0 && u.use_pc == pc; });
}

}   // namespace

TEST(SplitT8ImageWriteExtent, StoreToDistantImageKeepsProof) {
    EXPECT_TRUE(has_use(uses_for(store_t8(0x421c4d0000ull), load_t8()), 6u))
        << "the store lands megabytes from the table, so the second T# is still what the CPU read";
}

TEST(SplitT8ImageWriteExtent, StoreToImageOverlappingTableRefused) {
    // The stored image's footprint covers the descriptor table itself.
    const uint64_t table = reinterpret_cast<uint64_t>(g_table);
    EXPECT_FALSE(has_use(uses_for(store_t8(table & ~0xffull), load_t8()), 6u))
        << "a store that can reach the descriptor bytes must still revoke the proof";
}

TEST(SplitT8ImageWriteExtent, ScalarLoadsDoNotSeeStoresWithoutAnInvalidate) {
    const uint64_t table = reinterpret_cast<uint64_t>(g_table);
    const auto writer = store_t8(table & ~0xffull);
    EXPECT_TRUE(has_use(uses_for(writer, load_t8(), program(kNop)), 6u))
        << "the scalar cache holds what was there before the dispatch";
    auto past_the_cache = program(kNop);
    past_the_cache[1] |= 1u << 16;   // s_load_dwordx16 glc
    EXPECT_FALSE(has_use(uses_for(writer, load_t8(), past_the_cache), 6u))
        << "a GLC load reads past that cache";
}

TEST(SplitT8ImageWriteExtent, ExtentIsASupersetOfTheSurface) {
    uint64_t lo = 0, hi = 0;
    ASSERT_TRUE(storage_image_write_extent(store_t8(0x421c4d0000ull), lo, hi));
    EXPECT_EQ(lo, 0x421c4d0000ull);
    // 960x540 padded to 256x256 tiles is 1024x768, one slice, one sample, no mip chain.
    const uint64_t bpb = bytes_per_block_of(store_t8(0x421c4d0000ull));
    ASSERT_GT(bpb, 1u)
        << "the captured format must have more than one byte per texel for this to bite";
    EXPECT_EQ(hi - lo, 1024ull * 768ull * bpb)
        << "the footprint is the padded surface at its texel size";
}

TEST(SplitT8ImageWriteExtent, ExtentCountsSlices) {
    // 2D_ARRAY (TYPE 13) with LAST_ARRAY 2 from BASE_ARRAY 0: three layers.
    auto t8 = with_type(store_t8(0x421c4d0000ull), 13u, 2u);
    const uint64_t layer = 1024ull * 768ull * bytes_per_block_of(t8);
    uint64_t lo = 0, hi = 0;
    ASSERT_EQ(decode_image_descriptor(t8.data()).depth, 3u);
    ASSERT_TRUE(storage_image_write_extent(t8, lo, hi));
    EXPECT_EQ(hi - lo, 3u * layer) << "every array slice is inside the footprint";
}

namespace {
// An R8 (format 1) 2D image T#, 1280x256, 64 KiB R_X swizzle (mode 27), with WORD3 LAST_LEVEL.
constexpr uint32_t kChainW = 1280, kChainH = 256, kChainTile = 27, kChainLast = 3;
std::array<uint32_t, 8> r8_chain_t8(uint64_t base, uint32_t last_level) {
    return {static_cast<uint32_t>(base >> 8),
            static_cast<uint32_t>((base >> 40) & 0xffu) | (1u << 20) |
                (((kChainW - 1u) & 3u) << 30),
            ((kChainW - 1u) >> 2) | ((kChainH - 1u) << 14),
            (9u << 28) | (kChainTile << 20) | (last_level << 16) | 0x204u,
            0,
            0x00700000u,
            0,
            0};
}
}   // namespace

TEST(SplitT8ImageWriteExtent, MipChainHasSoundExtent) {
    // Mip chains are bounded soundly using tiled_mip_chain_bytes: level 0 is stored last and ends past
    // twice its padded size, but tiled_mip_chain_bytes accounts for the full allocation.
    const auto level0 = tiled_mip_level_layout(kChainW, kChainH, 1, kChainTile, kChainLast, 0);
    ASSERT_TRUE(level0.supported && !level0.in_tail);
    const size_t chain = tiled_mip_chain_bytes(kChainW, kChainH, 1, kChainTile, kChainLast);
    EXPECT_EQ(chain, 704u * 1024u) << "5+3+2+1 64 KiB blocks";
    EXPECT_EQ(level0.byte_offset, 384u * 1024u) << "level 0 sits after levels 3, 2 and 1";
    const uint64_t padded_level0 = 1280ull * 256ull;   // pad256 in both axes, one byte per texel
    ASSERT_GT(chain, 2u * padded_level0) << "the doubled bound is not an upper bound here";

    uint64_t lo = 0, hi = 0;
    const auto single = r8_chain_t8(0x421c4d0000ull, 0);
    ASSERT_EQ(bytes_per_block_of(single), 1u);
    ASSERT_TRUE(storage_image_write_extent(single, lo, hi)) << "control: one level is bounded";
    EXPECT_EQ(hi - lo, padded_level0);
    ASSERT_TRUE(storage_image_write_extent(r8_chain_t8(0x421c4d0000ull, kChainLast), lo, hi));
    EXPECT_EQ(hi - lo, chain)
        << "a declared mip chain is bounded by its true tiled mip chain bytes";
    auto max_mip_only = single;
    max_mip_only[5] |= 3u << 4;   // WORD5 MAX_MIP 3
    ASSERT_TRUE(storage_image_write_extent(max_mip_only, lo, hi));
    EXPECT_EQ(hi - lo, chain);
}

TEST(SplitT8ImageWriteExtent, StoreToMipChainRefused) {
    // The chain's base sits 672 KiB below the table: past the old 640 KiB bound, inside the real
    // 704 KiB chain, so the store can rewrite the descriptor bytes.
    const uint64_t table = reinterpret_cast<uint64_t>(g_table) & ~0xffull;
    const uint64_t base = table - 672ull * 1024ull;
    ASSERT_LT(2ull * 1280ull * 256ull, table - base) << "the old bound stopped short of the table";
    ASSERT_GT(tiled_mip_chain_bytes(kChainW, kChainH, 1, kChainTile, kChainLast), table - base);
    EXPECT_FALSE(has_use(uses_for(r8_chain_t8(base, kChainLast), load_t8()), 6u))
        << "a store into a mip chain that reaches the table must still revoke the proof";
    EXPECT_TRUE(has_use(uses_for(r8_chain_t8(base - (16ull << 20), kChainLast), load_t8()), 6u))
        << "a mip chain store far below the table keeps the proof";
}

TEST(SplitT8ImageWriteExtent, ThreeDimensionalSurfaceHasNoExtent) {
    // The same 960x540 surface as a 3D image of depth 2 (WORD4 DEPTH is depth-1). In a thick 64 KiB
    // swizzle its depth pads to the 3D block depth (16 at 4 bytes per texel), so width*height*2 is
    // an underestimate; there is no sound bound without modelling the block depth.
    const auto t8 = with_type(store_t8(0x421c4d0000ull), 10u, 1u);
    ASSERT_EQ(decode_image_descriptor(t8.data()).depth, 2u);
    uint64_t lo = 0, hi = 0;
    EXPECT_FALSE(storage_image_write_extent(t8, lo, hi));
}

TEST(SplitT8ImageWriteExtent, StoreToThickThreeDImageRefused) {
    // A 3D store based 16 MiB below the descriptor table. The naive width*height*depth*bpp bound is
    // well under 16 MiB, so it would call the table unreachable; a thick-tiled 3D surface padded to
    // its block depth reaches it. The proof must not survive.
    const uint64_t table = reinterpret_cast<uint64_t>(g_table) & ~0xffull;
    const uint64_t base = table - (16ull << 20);
    const auto naive_t8 = with_type(store_t8(base), 9u, 0u);
    uint64_t lo = 0, hi = 0;
    ASSERT_TRUE(storage_image_write_extent(naive_t8, lo, hi));
    ASSERT_LT(2u * (hi - lo), 16ull << 20)
        << "the two-slice naive bound must stop short of the table";
    EXPECT_FALSE(has_use(uses_for(with_type(store_t8(base), 10u, 1u), load_t8()), 6u))
        << "a 3D store's footprint is unknown, so it must still revoke the proof";
}

TEST(SplitT8ImageWriteExtent, CompressedSurfaceHasNoExtent) {
    auto t8 = store_t8(0x421c4d0000ull);
    t8[6] |=
        1u << 21;   // WORD6 COMPRESSION_EN: the surface owns a metadata plane this bound ignores
    uint64_t lo = 0, hi = 0;
    EXPECT_FALSE(storage_image_write_extent(t8, lo, hi));
}

TEST(SplitT8ImageWriteExtent, SamplerPredicate) {
    auto mimg = [](uint32_t opcode) {
        Rdna2Inst in{};
        in.fmt = Rdna2Format::MIMG;
        in.opcode = opcode;
        return in;
    };
    EXPECT_FALSE(rdna2_mimg_reads_sampler(mimg(0x00))) << "image_load has no sampler";
    EXPECT_FALSE(rdna2_mimg_reads_sampler(mimg(0x08))) << "image_store has no sampler";
    EXPECT_FALSE(rdna2_mimg_reads_sampler(mimg(0x0e))) << "image_get_resinfo has no sampler";
    EXPECT_FALSE(rdna2_mimg_reads_sampler(mimg(0x11))) << "image atomics have no sampler";
    EXPECT_TRUE(rdna2_mimg_reads_sampler(mimg(0x20))) << "image_sample reads its sampler";
    EXPECT_TRUE(rdna2_mimg_reads_sampler(mimg(0x7f)))
        << "an unknown opcode fails closed to sampled";
    Rdna2Inst smem{};
    smem.fmt = Rdna2Format::SMEM;
    EXPECT_FALSE(rdna2_mimg_reads_sampler(smem));
}

// The recompiler's x16 proof, on the real shape: s_load_dwordx16 s[0:15], then image_store through
// s[0:7] and image_store through s[8:15]. Each store's SSAMP field encodes s0, which neither reads.
//   pc0-1 load   pc2 waitcnt   pc3-4 store s[0:7]   pc5-6 store s[8:15]   pc7 endpgm
TEST(SplitT8ImageWriteExtent, X16ProofAdmitsTwoStoresDespiteUnusedSamplerField) {
    // clang-format off: one line per instruction, matching the pc table above
    const std::vector<uint32_t> code = {
        0xF4100001u, 0xFA000000u,
        0xBF8CC07Fu,
        0xF0200F08u, 0x00000004u,
        0xF0200108u, 0x00020204u,
        0xBF810000u,
    };
    // clang-format on
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code.data(), code.size(), ins);
    ShaderResourceTable table;
    for (uint32_t pc : {3u, 5u}) {
        ShaderResource image;
        image.cls = ResourceClass::StorageImage;
        image.fetch_pc = pc;
        table.resources.push_back(image);
    }
    const auto loads = proven_smem_x16_descriptor_loads(ins, &table, 64);
    EXPECT_TRUE(loads.contains(0u))
        << "an image_store has no sampler, so its SSAMP field must not count as reading s0";
}

// Astro Bot's particles: one load brings a T# in s[8:15] and two V#s in s[16:19] and s[20:23].
TEST(SplitT8ImageWriteExtent, X16ProofAdmitsATextureAndTwoBuffers) {
    // clang-format off: one line per instruction
    const std::vector<uint32_t> code = {
        0xf4100200u, 0xfa000000u,   // pc0 s_load_dwordx16 s[8:23], s[0:1]
        0xf09c0f08u, 0x01020400u,   // pc2 image_sample_lz s[8:15], s[32:35]
        0xe0302000u, 0x80040800u,   // pc4 buffer_load_dword s[16:19]
        0xf4200a0au, 0xfa000000u,   // pc6 s_buffer_load_dword s[20:23]
        0xbf840000u,                // pc8 s_cbranch_scc0: the proof of a branched program
        0xbf810000u,
    };
    // clang-format on
    const auto admitted = [](const std::vector<uint32_t>& words,
                             const std::vector<uint32_t>& buffers) {
        std::vector<Rdna2Inst> ins;
        rdna2_walk(words.data(), words.size(), ins);
        ShaderResourceTable table;
        const auto add = [&](ResourceClass cls, uint32_t pc) {
            ShaderResource resource;
            resource.cls = cls;
            resource.fetch_pc = pc;
            table.resources.push_back(resource);
        };
        add(ResourceClass::Texture, 2u);
        for (uint32_t pc : buffers) add(ResourceClass::ConstantBuffer, pc);
        return proven_smem_x16_descriptor_loads(ins, &table, 64).contains(0u);
    };
    EXPECT_TRUE(admitted(code, {4u, 6u}));
    EXPECT_FALSE(admitted(code, {4u})) << "the constant read has no buffer of its own";
    EXPECT_FALSE(admitted(code, {6u})) << "the buffer load has no buffer of its own";
    auto astride = code;
    astride[6] = 0xf4200a09u;   // sbase s[18:21]: across the two V#s
    EXPECT_FALSE(admitted(astride, {4u, 6u}));
}

TEST(SplitT8ImageWriteExtent, ThreeConsecutiveStoresAfterDominatingLoads) {
    // Synthetic branchy x16/x8 fixture: the loads dominate every path that reaches a store.
    // The first mip-chain writer must preserve the second descriptor only when disjoint.
    alignas(256) static uint32_t table[24];
    auto first = store_t8(0x42432c0000ull);
    first[5] |= 3u << 4;   // MAX_MIP 3
    const auto second = store_t8(0x4244ac0000ull);
    const auto third = store_t8(0x4245ac0000ull);
    const uint64_t base = reinterpret_cast<uint64_t>(table);
    const uint32_t seed[4] = {0u, 0u, static_cast<uint32_t>(base),
                              static_cast<uint32_t>(base >> 32u)};
    // pc0: conditional branch to pc12 (end); pc1/3: descriptor loads; pc5: waitcnt;
    // pc6/8/10: stores through s[12:19], s[20:27], s[28:35]; pc12: endpgm.
    // clang-format off: one line per instruction
    const std::vector<uint32_t> code = {
        0xBF88000Bu,
        0xF4100301u, 0xFA000000u,
        0xF40C0701u, 0xFA000040u,
        0xBF8CC07Fu,
        0xF0200F08u, 0x00030005u,
        0xF0200F08u, 0x00050005u,
        0xF0200F08u, 0x00070005u,
        0xF4800000u, 0xFA000000u,   // s_dcache_inv
        0xBF810000u,
    };
    // clang-format on
    auto resolve = [&](const std::array<uint32_t, 8>& writer) {
        std::copy(writer.begin(), writer.end(), table);
        std::copy(second.begin(), second.end(), table + 8);
        std::copy(third.begin(), third.end(), table + 16);
        std::vector<SrtUse> uses;
        resolve_dynamic_fetch(code.data(), code.size(), seed, 4, 0, &uses);
        return uses;
    };
    const auto distant = resolve(first);
    EXPECT_TRUE(has_use(distant, 6u)) << "first store's descriptor reaches the writer";
    EXPECT_TRUE(has_use(distant, 8u)) << "disjoint mip-chain write preserves the second T#";
    EXPECT_TRUE(has_use(distant, 10u)) << "the separate x8 descriptor reaches the third store";
    auto overlapping = store_t8(base);
    overlapping[5] |= 3u << 4;
    const auto clobbered = resolve(overlapping);
    EXPECT_TRUE(has_use(clobbered, 6u)) << "the writer's descriptor is defined before its store";
    EXPECT_FALSE(has_use(clobbered, 8u)) << "a mip-chain write reaching the table revokes proof";
}

namespace {
std::array<uint32_t, 8> linear_r8_mip_t8(uint64_t base) {
    // LINEAR R8 8x2, BASE_LEVEL=LAST_LEVEL=0, MAX_MIP=1.
    return {static_cast<uint32_t>(base >> 8),
            static_cast<uint32_t>((base >> 40) & 0xffu) | (1u << 20) | (3u << 30),
            1u | (1u << 14),
            (9u << 28) | 0x204u,
            0u,
            0x00700010u,
            0u,
            0u};
}
}   // namespace

TEST(SplitT8ImageWriteExtent, LinearMipChainHasNoDescriptorOnlyExtent) {
    const auto t8 = linear_r8_mip_t8(0x421c4d0000ull);
    const auto d = decode_image_descriptor(t8.data());
    Gen5ImageFormatInfo format;
    ASSERT_TRUE(gen5_image_format(d.format, &format));
    const auto view = image_base_level_view(d, format);
    ASSERT_TRUE(view.supported);
    EXPECT_EQ(view.base, d.base + 256u);
    EXPECT_EQ(tiled_mip_chain_bytes(8, 2, 1, 0, 1), 768u);
    ShaderResource resource;
    resource.gpu_addr = view.base;
    register_guest_linear_texture_layout(d.base, 4096u, 1024u);
    const auto pitch = resolved_linear_row_pitch(resource, view.width, format.bytes_per_block);
    unregister_guest_linear_texture_layout(d.base);
    ASSERT_EQ(pitch, 1024u);
    EXPECT_EQ(view.base + pitch - d.base, 1280u)
        << "row 1 writeback starts beyond the descriptor-only 768-byte chain";
    uint64_t lo = 0, hi = 0;
    EXPECT_FALSE(storage_image_write_extent(t8, lo, hi))
        << "registered linear pitch is not proven by descriptor bytes";
}

TEST(SplitT8ImageWriteExtent, LinearMipWritebackOverlappingTableRefused) {
    // The descriptor table sits at row 1 of the selected level's registered 1024-byte pitch,
    // beyond tiled_mip_chain_bytes' fallback bound. No GPU write is executed in this proof test.
    const uint64_t table = reinterpret_cast<uint64_t>(g_table);
    const uint64_t base = table - 1280u;
    register_guest_linear_texture_layout(base, 4096u, 1024u);
    const auto overlapping = uses_for(linear_r8_mip_t8(base), load_t8());
    unregister_guest_linear_texture_layout(base);
    EXPECT_FALSE(has_use(overlapping, 6u)) << "unknown linear writeback must revoke the proof";
    EXPECT_TRUE(has_use(uses_for(r8_chain_t8(table - (16ull << 20), kChainLast), load_t8()), 6u))
        << "a proven distant tiled mip chain still preserves the same descriptor use";
}
