#include "gpu/execute/gpu_execute.hpp"
#include "host/memory/guest_write_watch.hpp"

namespace prosper::gpu {

bool guest_store_allowed(uint64_t addr, uint32_t bytes) {
    return guest_writable(addr, bytes) || host::guest_write_watch_guest_may_write(addr, bytes);
}

}   // namespace prosper::gpu
