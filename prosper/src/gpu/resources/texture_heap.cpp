#include "gpu/resources/texture_heap.hpp"

#include <atomic>
#include <cstdio>
#include <mutex>

namespace prosper::gpu {
namespace {
std::atomic<bool> served_now{false};

struct Regions {
    struct Region {
        TextureHeap heap;
        uint32_t start = 0;
    };
    std::mutex mutex;
    std::vector<Region> taken;
    uint32_t next = 1;   // entry 0 belongs to no heap, so a region is never 0
    bool full = false;
};
Regions& regions() {
    static Regions all;
    return all;
}
}   // namespace

uint32_t texture_heap_region(const TextureHeap& heap) {
    if (!texture_heaps_served() || !heap.records) return 0;
    Regions& all = regions();
    const std::scoped_lock lock(all.mutex);
    for (const auto& region : all.taken)
        if (region.heap == heap) return region.start;
    if (all.taken.size() >= kMaxTextureHeaps || heap.records > kTextureHeapSlotEntries - all.next) {
        if (!all.full)
            std::fprintf(stderr,
                         "[texture-heap] no room for a heap of %u at 0x%llx beside %zu others: the "
                         "textures of its shape read as zeros\n",
                         heap.records, static_cast<unsigned long long>(heap.first),
                         all.taken.size());
        all.full = true;
        return 0;
    }
    all.taken.push_back({heap, all.next});
    all.next += heap.records;
    std::fprintf(stderr, "[texture-heap] heap %zu at 0x%llx: %u elements of %u bytes, shape %u\n",
                 all.taken.size(), static_cast<unsigned long long>(heap.first), heap.records,
                 heap.stride, static_cast<uint32_t>(heap.shape));
    return all.taken.back().start;
}

std::optional<TextureHeap> texture_heap_at(uint32_t region) {
    Regions& all = regions();
    const std::scoped_lock lock(all.mutex);
    for (const auto& taken : all.taken)
        if (taken.start == region) return taken.heap;
    return std::nullopt;
}

void serve_texture_heaps(bool served) {
    served_now.store(served, std::memory_order_release);
}
bool texture_heaps_served() {
    return served_now.load(std::memory_order_acquire);
}
}   // namespace prosper::gpu
