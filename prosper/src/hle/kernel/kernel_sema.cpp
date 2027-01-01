#include "hle/kernel/kernel_sema.hpp"

#include "hle/sync/sync_futex.hpp"

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <unordered_set>

namespace prosper {
namespace {
// Without this a call after sceKernelDeleteSema used freed memory (measured: deadlock). A later create
// can reuse the address.
std::mutex g_registry_mutex;
std::unordered_set<const Sema*> g_registry;
std::atomic<uint64_t> g_deletions{1};
}   // namespace

Sema* sema_make(int64_t count, int64_t max) {
    auto* s = static_cast<Sema*>(calloc(1, sizeof(Sema)));
    pthread_mutex_init(&s->m, nullptr);
    pthread_cond_init(&s->c, nullptr);
    s->count = count;
    s->max = max;
    const std::lock_guard<std::mutex> lock(g_registry_mutex);
    g_registry.insert(s);
    return s;
}

void sema_destroy(Sema* s) {
    pthread_mutex_destroy(&s->m);
    pthread_cond_destroy(&s->c);
    interruptible_cond_forget(&s->c);
    free(s);
}

// Job systems wait and signal hundreds of thousands of times per second from every worker, so a handle
// this thread has already checked is not looked up again until some semaphore is deleted.
Sema* sema_find(uint64_t handle) {
    struct Checked {
        uint64_t handle, deletions;
    };
    static thread_local Checked checked[8];
    Checked& entry = checked[(handle >> 6) & 7u];
    auto* s = reinterpret_cast<Sema*>(static_cast<uintptr_t>(handle));
    const uint64_t deletions = g_deletions.load(std::memory_order_acquire);
    if (handle && entry.handle == handle && entry.deletions == deletions) return s;
    const std::lock_guard<std::mutex> lock(g_registry_mutex);
    if (!g_registry.contains(s)) return nullptr;
    entry = {handle, deletions};
    return s;
}

Sema* sema_take(uint64_t handle) {
    auto* s = reinterpret_cast<Sema*>(static_cast<uintptr_t>(handle));
    const std::lock_guard<std::mutex> lock(g_registry_mutex);
    g_deletions.fetch_add(1, std::memory_order_release);
    return g_registry.erase(s) ? s : nullptr;
}

}   // namespace prosper
