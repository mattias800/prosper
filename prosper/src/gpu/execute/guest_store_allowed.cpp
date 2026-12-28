#include "gpu/execute/gpu_execute.hpp"
#include "host/memory/guest_write_watch.hpp"

namespace prosper::gpu {

bool guest_store_allowed(uint64_t addr, uint32_t bytes) {
    return guest_writable(addr, bytes) || host::guest_write_watch_guest_may_write(addr, bytes);
}

bool open_for_guest_store(uint64_t addr, uint32_t bytes) {
    if (guest_writable(addr, bytes)) return true;
    if (!guest_store_allowed(addr, bytes)) return false;
    host::guest_write_watch_notify_host_write(addr, bytes);
    return true;
}

}   // namespace prosper::gpu
