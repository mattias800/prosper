#include "shared/live/submit_renderer/texture_heap_stale.hpp"
#include "diagnostics/exit_reports.hpp"
#include "shared/live/layer_writeback.hpp"
#include "shared/live/submit_renderer/texture_heap_contents.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <utility>

namespace prosper::frontend::submit_renderer {
namespace {
struct Seen {
    std::string what;
    uint64_t last = 0;   // the number of the draw
    uint64_t draws = 0;
};
using SeenTargets = std::map<std::pair<uint64_t, bool>, Seen>;   // by address; true for depth

SeenTargets& seen() {
    static SeenTargets& all = *new SeenTargets;   // outlives the exit report
    return all;
}

void report() {
    if (seen().empty()) return;
    uint64_t draws = 0;
    const Seen* worst = nullptr;
    for (const auto& [address, target] : seen()) {
        draws += target.draws;
        if (!worst || target.draws > worst->draws) worst = &target;
    }
    std::fprintf(stderr,
                 "[texture-heap] stale: %zu targets were in a heap while guest memory did not have "
                 "them, seen %llu times in the draws looked at; most often (%llu) %s\n",
                 seen().size(), static_cast<unsigned long long>(draws),
                 static_cast<unsigned long long>(worst->draws), worst->what.c_str());
}

void note(uint64_t address, bool depth, uint32_t width, uint32_t height, uint64_t draw) {
    static const bool registered = [] {
        prosper::diagnostics::register_exit_report(report);
        return true;
    }();
    (void)registered;
    Seen& target = seen()[{address, depth}];
    if (target.last == draw) return;
    target.last = draw;
    if (target.draws++) return;
    std::array<char, 96> text{};
    std::snprintf(text.data(), text.size(), "%s target 0x%llx %ux%u", depth ? "depth" : "colour",
                  static_cast<unsigned long long>(address), width, height);
    target.what = text.data();
    if (seen().size() <= 40)
        std::fprintf(
            stderr,
            "[texture-heap] stale: %s is a texture of a heap, which shows guest memory and "
            "not what was drawn\n",
            text.data());
}
}   // namespace

void note_stale_heap_textures(const TextureHeapContents& contents) {
    // It goes through every target, and a frame binds its heap for hundreds of draws: sample them.
    static std::atomic<uint32_t> calls{0};
    constexpr uint32_t kAll = 256, kOneOf = 16;
    const uint32_t call = calls.fetch_add(1, std::memory_order_relaxed);
    if (call >= kAll && call % kOneOf) return;
    for (const auto& [base, surface] : graphics_raw_source_rtt())
        if (may_be_written_back(surface) && contents.reads(base) &&
            !surface.drawn->overwritten_by_game())
            note(base, false, surface.w, surface.h, surface.drawn->number);
    for_each_drawn_depth([&](uint64_t base, uint32_t width, uint32_t height, uint64_t drawn) {
        if (contents.reads(base)) note(base, true, width, height, drawn);
    });
}
}   // namespace prosper::frontend::submit_renderer
