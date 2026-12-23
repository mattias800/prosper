#pragma once

#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/guest_write_watch.hpp"

#include <cerrno>
#include <cstdint>

namespace prosper::host {

// For the time of a system call that STORES into a guest buffer (read, fread, getentropy). The kernel
// answers EFAULT for a page that prosper keeps closed for its own reasons, so both owners of such
// pages are told: results kept by the GPU go home and stay open (GuestBufferInKernel), and the write
// watch gives up its read-only pages and arms none until the store is done.
// Where the kernel only reads the buffer, GuestBufferInKernel alone is enough.
class KernelWritesGuestBuffer {
public:
    KernelWritesGuestBuffer(void* buffer, uint64_t bytes)
        : addr_(reinterpret_cast<uintptr_t>(buffer)), bytes_(bytes), open_(buffer, bytes) {
        guest_write_watch_notify_host_write(addr_, bytes_);
    }
    ~KernelWritesGuestBuffer() {
        const int saved = errno;   // the caller has yet to look at the call's error
        guest_write_watch_notify_host_write_done(addr_, bytes_);
        errno = saved;
    }
    KernelWritesGuestBuffer(const KernelWritesGuestBuffer&) = delete;
    KernelWritesGuestBuffer& operator=(const KernelWritesGuestBuffer&) = delete;

private:
    uint64_t addr_, bytes_;
    GuestBufferInKernel open_;
};

// A system call that may wait on guest memory for long, a futex for example. Nothing holds the page
// open for it. When it answers EFAULT, the page may be closed over a kept result: open it and ask
// again. An address that really is bad goes on answering EFAULT.
template <class Call>
long call_with_results_home(uint64_t addr, uint64_t bytes, Call&& call) {
    long answer = call();
    for (int tries = 0; answer < 0 && errno == EFAULT && tries < 8; ++tries) {
        bring_guest_bytes_home(addr, bytes, GuestResultReader::HostCall);
        answer = call();
    }
    return answer;
}

}   // namespace prosper::host
