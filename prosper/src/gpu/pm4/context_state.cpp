// The guest saves, restores and resets the context registers around work that needs its own state.
#include "gpu/pm4/command_processor.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <utility>

namespace prosper::gpu {

void GpuState::apply_context_state(uint32_t op) {
    constexpr size_t kMaxDepth =
        16;   // far beyond any nesting seen; bounds a guest that never pops
    static std::atomic<uint32_t> reported{0};
    const auto kind = static_cast<ContextStateOp>(op);
    if (kind == ContextStateOp::Pop) {
        if (saved_cx.empty()) {
            if (reported.fetch_add(1) < 4)
                (void)std::fprintf(stderr,
                                   "[agc] context state restored without a save; ignored\n");
            return;
        }
        cx = std::move(saved_cx.back());
        saved_cx.pop_back();
        state_dirty_ = true;
        return;
    }
    if (kind != ContextStateOp::Clear) {
        if (saved_cx.size() == kMaxDepth) {
            saved_cx.erase(saved_cx.begin());
            if (reported.fetch_add(1) < 4)
                (void)std::fprintf(stderr, "[agc] context state saved %zu deep; oldest dropped\n",
                                   kMaxDepth);
        }
        saved_cx.push_back(cx);
    }
    // An absent register reads as the hardware's cleared value everywhere (see render_state.cpp).
    if (kind == ContextStateOp::Push) return;
    cx.clear();
    state_dirty_ = true;   // the next draw needs a snapshot of its own, with or without a write
}

}   // namespace prosper::gpu
