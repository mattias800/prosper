// split_t8_proof.hpp -- may the scalar const-fold publish an image descriptor assembled from two
// scalar loads? The definition explains the proof.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace prosper::gpu {

// Where the CPU snapshot read a register's word: the guest address, and the load's pc.
struct DescriptorWordSource {
    uint64_t addr = 0;
    uint32_t pc = 0;
};

// A scalar load as the fold ran it: where it read, and where its pointer pair had come from. A load
// through a buffer descriptor reads through four words, and the fold has checked it against the
// descriptor's size.
struct DescriptorLoad {
    uint32_t pc = 0;
    uint64_t addr = 0;
    std::optional<DescriptorWordSource> pointer_lo, pointer_hi;
    std::array<uint32_t, 4> buffer{};   // the descriptor's words, as they were then
    std::optional<DescriptorWordSource> size_lo, size_hi;   // where words 2 and 3 had come from
};

// A scalar the fold follows through a V_WRITELANE slot. Its source goes with it: a T# that comes back
// from its lanes is still the one that was loaded, when the proof below says so.
struct SpilledScalar {
    uint32_t value = 0;
    std::optional<DescriptorWordSource> source;
};

// Guest address range a storage-image instruction at `pc` can write, as a CONSERVATIVE superset
// derived from the image's own T#. See storage_image_write_extent.
struct ImageWriteExtent {
    uint32_t pc = 0;
    uint64_t lo = 0, hi = 0;
};

// Upper bound of the guest memory an image_store / image atomic through `t8` can touch: the base,
// plus the surface padded to 256x256 tiles, all slices and samples. Returns false when no sound bound
// is known (unknown format, compressed surface with metadata, a 3D surface whose thick tiling pads
// depth, a declared mip chain whose level 0 is stored last, a 64-bit overflow), and the caller then
// keeps treating the write as able to alias anything.
// CONFIDENCE: MED. The padding is a bound, not the layout; the layout is not needed
// to show two ranges are disjoint, only that this one does not underestimate the footprint. A linear
// surface is covered because GFX10 aligns its row pitch to 256 bytes, so a row never spans more than
// pad256(width) texels.
bool storage_image_write_extent(const std::array<uint32_t, 8>& t8, uint64_t& lo, uint64_t& hi);

// Code-only half of the proof, kept per decoded program version so the CFG analysis runs once per
// consumer instead of on every fold. Opaque; create one with make_split_t8_proof_cache().
struct SplitT8ProofCache;
std::shared_ptr<SplitT8ProofCache> make_split_t8_proof_cache();
// The largest program the proof analyses. A memory guard: with a cache the cost is paid once.
inline constexpr size_t kSplitT8MaxDwords = 65536;

// `dwords` may run past the program: only its own bytes are read.
// `image_writes` lists the earlier storage-image uses whose extents are known. A write through one of
// them that cannot reach the descriptor bytes does not revoke the proof; any other writer still does.
// `loads` lists the scalar loads the fold ran before the use, for a pointer that was itself loaded.
bool mapped_split_t8_reaches_use(
    const uint32_t* code, size_t dwords, uint32_t use_pc, int tbase,
    const std::array<uint32_t, 8>& source_pc, const std::array<uint64_t, 8>& source_addr,
    const uint32_t* user_sgprs, uint32_t nsgpr, uint32_t user_sgpr_base,
    const std::vector<ImageWriteExtent>& image_writes = {}, SplitT8ProofCache* cache = nullptr,
    std::span<const uint32_t> system_sgprs = {}, std::span<const DescriptorLoad> loads = {});

} // namespace prosper::gpu
