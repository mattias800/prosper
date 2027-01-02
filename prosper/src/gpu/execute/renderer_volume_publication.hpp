// renderer_volume_publication.hpp -- writing a renderer-produced volume back to guest memory (#4625).
//
// A volume (3D colour target) that the live renderer drew stays in a Vulkan image, and the renderer
// claims its guest footprint: guest memory is stale there, so a consumer that would read guest bytes
// is refused instead. Graphics can sample the retained image directly. Compute has no such path for
// a layered binding, so before this file every compute dispatch that bound a claimed volume was
// skipped -- Kena's translucency-lighting clear (`0x5007bc0000`, four 64x64x64 RGBA16F storage
// volumes) once per frame, which left the volume accumulating across frames.
//
// Publication is the fix: read the retained image back, tile it into the producer's own native
// layout, write it to the claimed guest footprint and release the claim. Guest memory is then the
// only authority, and the dispatch runs through the ordinary guest-byte path.
//
// Steady-state invariant P1 (no CPU wait on the GPU inside a frame unless the guest observes the
// result) permits the readback's fence wait: the dispatch reads the published bytes, and any texel
// it leaves unwritten survives in guest memory. Nothing here can prove a dispatch overwrites every
// texel, so a write-only clear pays it too. It is paid once per claimed volume, at its first
// consuming binding, over exactly the claimed footprint. Follow-ups: #4652 (cheaper routes), #4653
// (a guest write the drain never saw, overwritten by a lazy publication).
//
// Every refusal is named: a claim that cannot be published exactly keeps the dispatch skipped.
#pragma once

#include "host/memory/guest_write_watch.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace prosper::gpu {

struct ComputeItem;
struct ShaderResource;

// The guest layout a volume producer pass wrote, recorded when the renderer takes its claim.
struct VolumeGuestLayout {
    uint32_t width = 0, height = 0, depth = 0;
    uint32_t tile_mode = 0;
    uint32_t bytes_per_texel = 0;
    bool operator==(const VolumeGuestLayout&) const = default;
};

enum class VolumePublication : uint8_t {
    Published,   // guest memory holds the renderer's volume; the caller releases the claim
    NothingToPublish,   // no claimed volume overlaps the range
    NoPublisher,   // no live renderer registered a publisher
    NoRendererImage,   // the claim survives without a complete retained 3D image (a tombstone)
    UnprovenFootprint,   // the claimed extent was not derived from the native tiled layout
    UnknownLayout,   // no producer layout was recorded, or its tile mode has no volume pattern
    ExtentMismatch,   // the retained image or the native tiled size disagrees with the claim
    FormatConversion,   // the retained image's format is not the guest's byte representation
    OverlappingAlias,   // another renderer surface may overlap the footprint
    GuestUnmapped,
    ReadbackFailed,
    Count
};
const char* volume_publication_name(VolumePublication publication);
// Says, a bounded number of times, that the renderer lost the only copy of a claimed volume: from here
// every reader of those bytes is refused until something writes all of them.
void note_volume_lost(uint64_t base, const char* why);

using VolumeParts = std::vector<std::pair<uint64_t, uint64_t>>;   // {guest address, bytes}

// A few bytes of every guest page under a volume, taken when its claim outlives its image. A guest CPU
// store is seen by no drain (#4653); a page that no longer matches has newer bytes than the volume.
struct VolumePageSamples {
    uint64_t base = 0;
    std::vector<uint64_t> pages;   // by 4 KiB page from `base`
};
// Null when the footprint is not mapped. Older compute results the GPU side still keeps for it are
// dropped first: the volume replaced them.
std::shared_ptr<const VolumePageSamples> sample_volume_pages(uint64_t base, uint64_t bytes);
// `parts` without the pages whose sample changed. A page only partly in `parts` is not checked: the
// write that owns the rest of it changed the page.
VolumeParts unchanged_volume_parts(const VolumePageSamples& samples, const VolumeParts& parts);

// Tells which guest pages under a claimed volume the game has written since the volume was rendered. A
// game that frees the volume loads something else there, and a later publication would put the old volume
// over it: Little Nightmares III lost its title logo to one.
class VolumeGuestPages {
public:
    VolumeGuestPages(uint64_t base, uint64_t bytes) : base_(base), bytes_(bytes) {}
    // The tracker of this footprint; it outlives the claim, so that a volume published in every frame
    // does not register its pages in every frame.
    static std::shared_ptr<VolumeGuestPages> of(uint64_t base, uint64_t bytes);
    // The volume was rendered: from here it is newer than all of its guest memory. `every_byte_is_its`:
    // the footprint is exactly this volume's, not a bound that may also cover something else.
    void volume_is_newest(bool every_byte_is_its);
    // Whether still_the_volumes() can tell. False when the footprint was not mapped.
    bool knows() const { return samples_ != nullptr; }
    // `parts` without what the game wrote since.
    VolumeParts still_the_volumes(const VolumeParts& parts) const;

private:
    uint64_t base_, bytes_;
    host::GuestWriteWatch watch_;
    std::shared_ptr<const VolumePageSamples> samples_;   // for where no watch can answer
};

// What the renderer knows about one claimed volume.
struct VolumePublicationSource {
    uint64_t base = 0;
    uint64_t claimed_bytes = 0;
    bool footprint_proven = false;
    bool renderer_image_valid = false;
    uint32_t image_width = 0, image_height = 0, image_depth = 0;
    VolumeGuestLayout layout;
    bool exact_representation = false;   // retained image format == raw guest format
    bool overlapping_alias = false;
};

// The decision alone, before any readback.
VolumePublication plan_volume_publication(const VolumePublicationSource& source);

// Fills `linear` with the retained image, slice by slice (x fastest, then y, then z).
using VolumeReadbackFn = std::function<bool(std::vector<uint8_t>& linear)>;
// Has the GPU write these parts of the footprint, and calls `open_pages` right before it submits that.
// False: nothing was done. Opened pages count as written, so a store that is refused must not open any:
// the volume would no longer be taken for the owner of its bytes.
using VolumeGpuStoreFn =
    std::function<bool(const VolumeParts& parts, const std::function<void()>& open_pages)>;

// Plans, reads back, tiles into `guest` (the footprint's host view, `claimed_bytes` long) and
// notifies the write as a GPU write so guest-memory caches, watches and renderer aliases all see it.
// On Published the caller must release its claim before its next guest-write drain.
// `parts`, as {address, bytes} within the footprint, are what to write where later data owns the rest;
// null is all of it. `gpu_store`, if given, is asked before anything is read back.
VolumePublication publish_volume_to_guest(const VolumePublicationSource& source,
                                          const VolumeReadbackFn& readback, uint8_t* guest,
                                          const VolumeParts* parts = nullptr,
                                          const VolumeGpuStoreFn& gpu_store = {});

// The live renderer: publish every claimed volume overlapping [gpu_addr, gpu_addr + bytes).
using RendererVolumePublisherFn =
    std::function<VolumePublication(uint64_t gpu_addr, uint64_t bytes)>;
void set_renderer_volume_publisher(RendererVolumePublisherFn fn);
VolumePublication publish_renderer_volumes(uint64_t gpu_addr, uint64_t bytes);

// The live renderer: write the array slices and mip levels it drew inside `texture` to guest memory,
// for a reader that needs several of them or one that no renderer image serves. The renderer keeps
// its images.
using RendererLayerWritebackFn = std::function<void(const ShaderResource& texture)>;
void set_renderer_layer_writeback(RendererLayerWritebackFn fn);
void write_back_renderer_layers(const ShaderResource& texture);

// The live renderer: whether `view` has to take guest memory although the renderer holds a target at
// its address, because it sees that memory as other texels. Memory then has the target's bytes, unless
// the program does not read them (shared/live/target_memory_reuse.hpp).
using RendererMemoryReuseFn = std::function<bool(const ShaderResource& view, bool reads)>;
void set_renderer_memory_reuse(RendererMemoryReuseFn fn);
bool view_takes_memory_of_renderer_target(const ShaderResource& view, bool reads);

// The compute binding gate. `guest_bytes_needed` is false only for a binding the renderer can serve
// from its current 2D representation. Returns nullptr to admit the binding, else the skip reason.
const char* compute_renderer_volume_refusal(uint64_t gpu_addr, uint64_t bytes,
                                            bool guest_bytes_needed);

// The exception to that gate for a write-only image binding: a dispatch that stores every texel does
// not care what the guest bytes hold, and its own write ends the claim. nullptr when that is proved
// (gpu/recompiler/compute_full_image_store.hpp), else a literal naming what was not.
const char* compute_item_full_image_store_gap(const ComputeItem& item, uint32_t binding);

}   // namespace prosper::gpu
