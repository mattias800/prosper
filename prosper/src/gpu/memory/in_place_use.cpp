#include "gpu/memory/in_place_use.hpp"

#include "host/memory/gpu_completion.hpp"

#include <algorithm>
#include <array>

namespace prosper::gpu {

void InPlaceUse::note_large(uint64_t phys, uint64_t bytes) {
    const auto same = std::ranges::find_if(
        large_, [&](const Large& use) { return use.phys == phys && use.bytes == bytes; });
    if (same != large_.end()) {
        same->epoch = epoch_;
        return;
    }
    if (large_.size() >= kMostLarge)
        std::erase_if(large_, [&](const Large& use) { return use.epoch < first_; });
    if (large_.size() >= kMostLarge)
        all_ = epoch_;
    else
        large_.push_back({phys, bytes, epoch_});
}

void InPlaceUse::note(std::span<const host::DirectMemoryRun> runs) {
    const std::scoped_lock lock(mutex_);
    for (const auto& run : runs) {
        if (!run.bytes) continue;
        if (run.bytes >= kLargeBytes) {
            note_large(run.phys, run.bytes);
            continue;
        }
        const uint64_t first = run.phys >> kPageShift;
        const uint64_t end = ((run.phys + run.bytes - 1) >> kPageShift) + 1;
        if (end > pages_.size()) pages_.resize(std::max<size_t>(end, pages_.size() * 2));
        std::fill(pages_.begin() + static_cast<ptrdiff_t>(first),
                  pages_.begin() + static_cast<ptrdiff_t>(end), epoch_);
    }
    open_marks_.store(true, std::memory_order_relaxed);
}

void InPlaceUse::settle(uint64_t submitted) {
    const std::scoped_lock lock(mutex_);
    for (; !numbers_.empty() && host::gpu_completion_reached(numbers_.front()); ++first_)
        numbers_.pop_front();
    if (!open_marks_.exchange(false, std::memory_order_relaxed)) return;
    if (epoch_ == UINT32_MAX) start_over();
    numbers_.push_back(submitted);
    ++epoch_;
}

// The epochs are used up. Every page counts as used by the work of the one that ends now.
void InPlaceUse::start_over() {
    std::ranges::fill(pages_, 0u);
    large_.clear();
    numbers_.clear();
    epoch_ = first_ = all_ = 1;
}

std::optional<uint64_t> InPlaceUse::newest(std::span<const host::DirectMemoryRun> runs) {
    const std::scoped_lock lock(mutex_);
    uint32_t newest = all_;
    for (const auto& run : runs) {
        if (!run.bytes) continue;
        const uint64_t last = run.phys + run.bytes - 1;
        const auto first_page =
            static_cast<ptrdiff_t>(std::min<uint64_t>(run.phys >> kPageShift, pages_.size()));
        const auto end_page =
            static_cast<ptrdiff_t>(std::min<uint64_t>((last >> kPageShift) + 1, pages_.size()));
        for (auto page = pages_.begin() + first_page; page != pages_.begin() + end_page; ++page)
            newest = std::max(newest, *page);
        for (const Large& use : large_)
            if (use.phys <= last && run.phys < use.phys + use.bytes)
                newest = std::max(newest, use.epoch);
    }
    if (newest >= epoch_) return std::nullopt;
    return newest < first_ ? 0 : numbers_[newest - first_];
}

void InPlaceUse::set_epoch_for_test(uint32_t epoch) {
    const std::scoped_lock lock(mutex_);
    numbers_.clear();
    epoch_ = first_ = epoch;
}

InPlaceUse& in_place_use() {
    static auto* const uses = new InPlaceUse;   // never destroyed, like the devices that note here
    return *uses;
}

std::vector<host::DirectMemoryRun> direct_memory_behind(uint64_t addr, uint64_t bytes) {
    if (!bytes) return {};
    uint64_t phys = 0;
    if (host::guest_range_in_direct_memory(addr, bytes, phys)) return {{addr, bytes, phys}};
    constexpr uint64_t kPage = 16384;   // the guest maps nothing smaller
    const uint64_t begin = addr / kPage * kPage;
    std::array<host::DirectMemoryRun, 512> pieces;
    const size_t count = host::guest_direct_memory_pieces(
        begin, (addr + bytes + kPage - 1) / kPage * kPage - begin, pieces);
    return {pieces.begin(), pieces.begin() + static_cast<ptrdiff_t>(count)};
}

}   // namespace prosper::gpu
