#include "host/abi/guest_key_destructors.hpp"

#include "host/abi/guest_callback.hpp"

#include <array>
#include <atomic>
#include <climits>

namespace prosper::host::abi {
namespace {
std::array<std::atomic<uint64_t>, PTHREAD_KEYS_MAX> g_destructors{};
}   // namespace

void set_guest_key_destructor(pthread_key_t key, uint64_t destructor) {
    if (key < g_destructors.size()) g_destructors[key] = destructor;
}

void run_guest_key_destructors() {
    for (int round = 0; round < PTHREAD_DESTRUCTOR_ITERATIONS; ++round) {
        bool any = false;
        for (pthread_key_t key = 0; key < g_destructors.size(); ++key) {
            const uint64_t destructor = g_destructors[key];
            void* value = destructor ? pthread_getspecific(key) : nullptr;
            if (!value) continue;
            pthread_setspecific(key, nullptr);
            call_guest(destructor, reinterpret_cast<uintptr_t>(value));
            any = true;
        }
        if (!any) return;
    }
}

}   // namespace prosper::host::abi
