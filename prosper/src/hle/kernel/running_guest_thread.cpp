// Whether a guest thread handle still names a thread that runs.
#include "hle/kernel/guest_thread_handle.hpp"
#include "host/image/exec_image.hpp"

#include <cstdint>

namespace prosper::hle {

bool running_guest_thread(uint64_t handle, uint64_t* host_key) {
    pthread_t host{};
    if (!guest_thread_handle_resolve(handle, &host)) return false;
    *host_key = (uint64_t)(uintptr_t)host;
    return pthread_equal(host, pthread_self()) || !guest_thread_ended(*host_key);
}

}   // namespace prosper::hle
