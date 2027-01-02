// renderer_volume_publication.cpp -- see renderer_volume_publication.hpp (#4625).
#include "gpu/execute/renderer_volume_publication.hpp"

#include "gpu/execute/compute_program_facts.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/compute_full_image_store.hpp"
#include "gpu/texture/tile.hpp"
#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/direct_memory_export.hpp"
#include "host/memory/guest_write_watch.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace prosper::gpu {

const char* volume_publication_name(VolumePublication publication) {
    switch (publication) {
        case VolumePublication::Published: return "published";
        case VolumePublication::NothingToPublish: return "nothing-to-publish";
        case VolumePublication::NoPublisher: return "no-publisher";
        case VolumePublication::NoRendererImage: return "no-renderer-image";
        case VolumePublication::UnprovenFootprint: return "unproven-footprint";
        case VolumePublication::UnknownLayout: return "unknown-layout";
        case VolumePublication::ExtentMismatch: return "extent-mismatch";
        case VolumePublication::FormatConversion: return "format-conversion";
        case VolumePublication::OverlappingAlias: return "overlapping-alias";
        case VolumePublication::GuestUnmapped: return "guest-unmapped";
        case VolumePublication::ReadbackFailed: return "readback-failed";
        case VolumePublication::Count: break;
    }
    return "unknown";
}

void note_volume_lost(uint64_t base, const char* why) {
    static std::atomic<uint64_t> lost{0};
    const uint64_t n = lost.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 16 || std::has_single_bit(n))
        std::fprintf(
            stderr, "[render-volume] lost #%llu target=0x%llx: %s -- its readers are refused\n",
            static_cast<unsigned long long>(n), static_cast<unsigned long long>(base), why);
}

VolumePublication plan_volume_publication(const VolumePublicationSource& source) {
    const VolumeGuestLayout& layout = source.layout;
    if (!source.base || !source.claimed_bytes) return VolumePublication::NothingToPublish;
    if (!source.renderer_image_valid || !source.image_depth)
        return VolumePublication::NoRendererImage;
    if (!source.footprint_proven) return VolumePublication::UnprovenFootprint;
    if (!layout.depth || !layout.bytes_per_texel || !tile_mode_supports_volume(layout.tile_mode))
        return VolumePublication::UnknownLayout;
    // The retained image must be the native extent: a scaled or reallocated image would tile its
    // texels at the wrong addresses even when the byte counts happened to agree.
    if (source.image_width != layout.width || source.image_height != layout.height ||
        source.image_depth != layout.depth ||
        tiled_volume_bytes(layout.width, layout.height, layout.depth, layout.tile_mode,
                           layout.bytes_per_texel) != source.claimed_bytes)
        return VolumePublication::ExtentMismatch;
    if (!source.exact_representation) return VolumePublication::FormatConversion;
    if (source.overlapping_alias) return VolumePublication::OverlappingAlias;
    if (source.claimed_bytes > std::numeric_limits<uint32_t>::max())
        return VolumePublication::GuestUnmapped;
    return VolumePublication::Published;
}

namespace {
constexpr uint64_t kSamplePage = 4096;

uint64_t sample_page(uint64_t address) {
    uint64_t hash = 0x9e3779b97f4a7c15ull;
    for (uint64_t line = 0; line < kSamplePage; line += kSamplePage / 8) {
        std::array<uint64_t, 8> words{};
        std::memcpy(words.data(),
                    reinterpret_cast<const void*>(static_cast<uintptr_t>(address + line)),
                    sizeof(words));
        for (const uint64_t word : words)
            hash = (std::rotl(hash, 23) ^ word) * 0xff51afd7ed558ccdull;
    }
    return hash;
}

// Calls `each(page, hash)` for every page of [base, base + pages * kSamplePage), which is readable.
template <class Each>
void sample_pages(uint64_t base, size_t pages, Each&& each) {
    // The view below has no page faults, and so nothing else would fetch a result nobody read yet.
    host::bring_guest_bytes_home(base, pages * kSamplePage, host::GuestResultReader::Graphics);
    std::array<host::DirectMemoryRun, 64> runs;
    const size_t known =
        base % kSamplePage ? 0 : host::guest_direct_memory_pieces(base, pages * kSamplePage, runs);
    size_t page = 0;
    for (const host::DirectMemoryRun& run : std::span(runs).first(known)) {
        const size_t end = static_cast<size_t>((run.addr + run.bytes - base) / kSamplePage);
        const uint8_t* const view = host::direct_memory_view(run.phys, run.bytes);
        const uint64_t from = view ? reinterpret_cast<uint64_t>(view) : run.addr;
        for (; page < end; ++page)
            each(page, sample_page(from + (base + page * kSamplePage - run.addr)));
    }
    for (; page < pages; ++page) each(page, sample_page(base + page * kSamplePage));
}
}   // namespace

std::shared_ptr<const VolumePageSamples> sample_volume_pages(uint64_t base, uint64_t bytes) {
    if (!base || !bytes || bytes > std::numeric_limits<uint32_t>::max() ||
        !guest_readable(base, static_cast<uint32_t>(bytes)))
        return nullptr;
    auto samples = std::make_shared<VolumePageSamples>();
    samples->base = base;
    samples->pages.resize(static_cast<size_t>(bytes / kSamplePage));
    sample_pages(base, samples->pages.size(),
                 [&](size_t page, uint64_t hash) { samples->pages[page] = hash; });
    return samples;
}

VolumeParts unchanged_volume_parts(const VolumePageSamples& samples, const VolumeParts& parts) {
    // The publication refuses memory that is gone. It is not for reading here either.
    if (!guest_readable(samples.base, static_cast<uint32_t>(samples.pages.size() * kSamplePage)))
        return parts;
    VolumeParts kept;
    for (const auto& [address, bytes] : parts) {
        uint64_t from = address;
        const uint64_t end = address + bytes;
        uint64_t page = (address - samples.base + kSamplePage - 1) / kSamplePage;
        for (; page < samples.pages.size(); ++page) {
            const uint64_t at = samples.base + page * kSamplePage;
            if (at + kSamplePage > end) break;
            if (sample_page(at) == samples.pages[page]) continue;
            if (at > from) kept.emplace_back(from, at - from);
            from = at + kSamplePage;
        }
        if (from < end) kept.emplace_back(from, end - from);
    }
    return kept;
}

std::shared_ptr<VolumeGuestPages> VolumeGuestPages::of(uint64_t base, uint64_t bytes) {
    static std::mutex mutex;
    static std::map<std::pair<uint64_t, uint64_t>, std::shared_ptr<VolumeGuestPages>> trackers;
    constexpr size_t kKept = 64;
    const std::scoped_lock lock(mutex);
    if (trackers.size() >= kKept && !trackers.contains({base, bytes}))
        std::erase_if(trackers, [](const auto& entry) { return entry.second.use_count() == 1; });
    auto& tracker = trackers[{base, bytes}];
    if (!tracker) tracker = std::make_shared<VolumeGuestPages>(base, bytes);
    return tracker;
}

void VolumeGuestPages::volume_is_newest(bool every_byte_is_its) {
    // A result the GPU side still keeps for these bytes is older than the volume, and must not arrive
    // later as if the game had written it. Nobody reads it any more, so only what shares a page with
    // other data is copied.
    if (every_byte_is_its) host::drop_deferred_guest_bytes(base_, bytes_);
    host::bring_guest_bytes_home(base_, bytes_, host::GuestResultReader::Graphics);
    if (samples_ && watch_.query() == host::GuestWriteWatchQuery::Unchanged) return;
    if (!watch_.rearm()) {
        watch_ = host::GuestWriteWatch::create(base_, bytes_);
        watch_.track_each_page();
        watch_.rearm();   // a page another watch had already given up
    }
    samples_ = sample_volume_pages(base_, bytes_);
}

VolumeParts VolumeGuestPages::still_the_volumes(const VolumeParts& parts) const {
    auto written = watch_.written_pages();
    if (!written) {
        if (!samples_ || !guest_readable(base_, static_cast<uint32_t>(bytes_))) return parts;
        // Samples miss a page whose sampled words happen to be equal. What replaced the volume is one
        // run of memory, so the pages between two changed ones are its as well.
        uint64_t first = UINT64_MAX, end = 0;
        sample_pages(base_, samples_->pages.size(), [&](size_t page, uint64_t hash) {
            if (hash == samples_->pages[page]) return;
            const uint64_t at = base_ + page * kSamplePage;
            first = std::min(first, at);
            end = at + kSamplePage;
        });
        written.emplace();
        if (end) written->emplace_back(first, end - first);
    }
    VolumeParts kept = parts;
    for (const auto& [address, bytes] : *written) {
        VolumeParts rest;
        for (const auto& [from, size] : kept) {
            const uint64_t end = from + size;
            const uint64_t cut = std::clamp(address, from, end);
            const uint64_t resume = std::clamp(address + bytes, from, end);
            if (cut > from) rest.emplace_back(from, cut - from);
            if (end > resume) rest.emplace_back(resume, end - resume);
        }
        kept = std::move(rest);
    }
    return kept;
}

namespace {
// As for a store by the CPU: kept results under these bytes are forgotten, watched pages are opened, and
// afterwards every cache hears of it.
bool stored_by_gpu(const VolumeParts& parts, const VolumeGpuStoreFn& gpu_store) {
    if (parts.empty()) return true;   // all of it was replaced
    const bool stored = gpu_store(parts, [&] {
        for (const auto& [address, bytes] : parts) {
            host::guest_write_watch_notify_host_overwrite(address, bytes);
            host::guest_write_watch_notify_host_write_done(address, bytes);
        }
    });
    if (!stored) return false;
    for (const auto& [address, bytes] : parts) {
        set_guest_gpu_write_origin("renderer-volume-publication");
        notify_guest_gpu_write(address, bytes);
        set_guest_gpu_write_origin(nullptr);
    }
    return true;
}
}   // namespace

VolumePublication publish_volume_to_guest(const VolumePublicationSource& source,
                                          const VolumeReadbackFn& readback, uint8_t* guest,
                                          const VolumeParts* parts,
                                          const VolumeGpuStoreFn& gpu_store) {
    const VolumePublication plan = plan_volume_publication(source);
    if (plan != VolumePublication::Published) return plan;
    const VolumeParts whole{{source.base, source.claimed_bytes}};
    if (gpu_store && guest && guest_mapped_readable(source.base, source.claimed_bytes) &&
        stored_by_gpu(parts ? *parts : whole, gpu_store))
        return VolumePublication::Published;
    // Mapped, as the compute writeback this stands in for checks: a write-watched page is
    // read-only to the OS until the fault handler admits the write, so guest_writable() would
    // refuse exactly the GPU allocations a volume lives in.
    if (!guest || !guest_readable(source.base, static_cast<uint32_t>(source.claimed_bytes)))
        return VolumePublication::GuestUnmapped;
    if (parts && parts->empty()) return VolumePublication::Published;   // all of it was replaced
    const VolumeGuestLayout& layout = source.layout;
    const uint64_t linear_bytes =
        static_cast<uint64_t>(layout.width) * layout.height * layout.depth * layout.bytes_per_texel;
    std::vector<uint8_t> linear;
    if (!readback || !readback(linear) || linear.size() != linear_bytes)
        return VolumePublication::ReadbackFailed;
    const auto tile = [&](uint8_t* to) {
        return tile_volume(to, static_cast<size_t>(source.claimed_bytes), linear.data(),
                           layout.width, layout.height, layout.depth, layout.tile_mode,
                           layout.bytes_per_texel);
    };
    const bool all = !parts || *parts == whole;
    std::vector<uint8_t> tiled;
    if (!all) {
        tiled.resize(static_cast<size_t>(source.claimed_bytes));
        if (!tile(tiled.data())) return VolumePublication::UnknownLayout;
    }
    // A host store into guest memory: open any write-watched page first, as compute's own storage
    // writeback does, so the tile pass does not fault once per page (guest_write_watch.hpp).
    struct PreparedHostWrite {
        uint64_t address, bytes;
        ~PreparedHostWrite() { host::guest_write_watch_notify_host_write_done(address, bytes); }
    };
    for (const auto& [address, bytes] : all ? whole : *parts) {
        const uint64_t offset = address - source.base;
        if (address < source.base || offset > source.claimed_bytes ||
            bytes > source.claimed_bytes - offset)
            return VolumePublication::UnknownLayout;
        const PreparedHostWrite prepared{address, bytes};
        // Every byte is replaced, padding included, so an older compute result kept for this range
        // is forgotten instead of being copied to guest memory first.
        host::guest_write_watch_notify_host_overwrite(prepared.address, prepared.bytes);
        if (all) {
            if (!tile(guest)) return VolumePublication::UnknownLayout;
        } else {
            std::memcpy(guest + offset, tiled.data() + offset, static_cast<size_t>(bytes));
        }
        // A GPU write as far as every other cache is concerned: the journal and page watches stop
        // trusting their old view of these bytes, and renderer aliases of them are invalidated.
        set_guest_gpu_write_origin("renderer-volume-publication");
        notify_guest_gpu_write(address, bytes);
        set_guest_gpu_write_origin(nullptr);
    }
    return VolumePublication::Published;
}

namespace {
RendererVolumePublisherFn g_publisher;
RendererLayerWritebackFn g_layer_writeback;
RendererMemoryReuseFn g_memory_reuse;
}   // namespace

void set_renderer_volume_publisher(RendererVolumePublisherFn fn) {
    g_publisher = std::move(fn);
}

void set_renderer_layer_writeback(RendererLayerWritebackFn fn) {
    g_layer_writeback = std::move(fn);
}

void write_back_renderer_layers(const ShaderResource& texture) {
    if (g_layer_writeback) g_layer_writeback(texture);
}

void set_renderer_memory_reuse(RendererMemoryReuseFn fn) {
    g_memory_reuse = std::move(fn);
}

bool view_takes_memory_of_renderer_target(const ShaderResource& view, bool reads) {
    return g_memory_reuse && g_memory_reuse(view, reads);
}

VolumePublication publish_renderer_volumes(uint64_t gpu_addr, uint64_t bytes) {
    return g_publisher ? g_publisher(gpu_addr, bytes) : VolumePublication::NoPublisher;
}

const char* compute_renderer_volume_refusal(uint64_t gpu_addr, uint64_t bytes,
                                            bool guest_bytes_needed) {
    if (!guest_bytes_needed || !overlaps_unpublished_renderer_volume(gpu_addr, bytes))
        return nullptr;
    const VolumePublication result = publish_renderer_volumes(gpu_addr, bytes);
    // Re-ask rather than trusting the answer: only a claim actually released admits guest bytes.
    if (result == VolumePublication::Published &&
        !overlaps_unpublished_renderer_volume(gpu_addr, bytes))
        return nullptr;
    switch (result) {
        case VolumePublication::NoPublisher:
            return "renderer volume has no complete guest publication (no publisher)";
        case VolumePublication::NoRendererImage:
            return "renderer volume has no complete guest publication (no renderer image)";
        case VolumePublication::UnprovenFootprint:
            return "renderer volume has no complete guest publication (unproven footprint)";
        case VolumePublication::UnknownLayout:
            return "renderer volume has no complete guest publication (unknown layout)";
        case VolumePublication::ExtentMismatch:
            return "renderer volume has no complete guest publication (extent mismatch)";
        case VolumePublication::FormatConversion:
            return "renderer volume has no complete guest publication (format conversion)";
        case VolumePublication::OverlappingAlias:
            return "renderer volume has no complete guest publication (overlapping alias)";
        case VolumePublication::GuestUnmapped:
            return "renderer volume has no complete guest publication (guest unmapped)";
        case VolumePublication::ReadbackFailed:
            return "renderer volume has no complete guest publication (readback failed)";
        default: return "renderer volume has no complete guest publication (claim not released)";
    }
}

const char* compute_item_full_image_store_gap(const ComputeItem& item, uint32_t binding) {
    if (!item.resources || !item.recompile_config_available || !item.code_addr || !item.code_dwords)
        return "the dispatch's program was not recorded";
    // The backend reads these group counts from guest memory when it runs, so the recorded ones may
    // be older.
    if (item.indirect_args_addr) return "the group counts come from guest memory";
    const auto facts = compute_program_facts_peek(
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(item.code_addr)), item.code_dwords,
        item.code_addr);
    return compute_full_image_store_gap(facts->decoded, item.recompile_config, *item.resources,
                                        binding);
}

}   // namespace prosper::gpu
