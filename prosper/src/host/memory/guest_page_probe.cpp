#include "host/memory/guest_page_probe.hpp"

#ifndef _WIN32

#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/gpu_result_read_census.hpp"

#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

namespace prosper::host {
namespace {

int g_probe_pipe[2] = {-1, -1};

// One-time pipe creation via a C++11 magic static (thread-safe). The probe is shared with the
// multi-threaded HLE pointer probes: an unguarded `if (fd < 0) pipe2(...)` lazy init let two
// first-callers each pipe2 into the array — a torn pair (write-end of pipe B, read-end of pipe A)
// never drains, fills, and EAGAINs: VALID memory reported unreadable, silently. (PR #61 review.)
bool make_probe_pipe() {
#ifdef __linux__
    return pipe2(g_probe_pipe, O_CLOEXEC | O_NONBLOCK) == 0;
#else   // Darwin/BSD: no pipe2 — pipe + fcntl (still inside the once-only magic static, so no race)
    if (pipe(g_probe_pipe) != 0) return false;
    for (int fd : g_probe_pipe) {
        if (fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) return false;
        if (fcntl(fd, F_SETFL, O_NONBLOCK) != 0) return false;
    }
    return true;
#endif
}

// /dev/null does NOT work for this — the kernel's null_write returns count without ever touching
// the source buffer, so a probe built on it reported EVERY address "readable". A pipe write imports
// the user page and returns EFAULT for unmapped memory. The byte is drained after every write, so
// the pipe can never fill.
bool probe_byte(uint64_t at) {
    static const bool pipe_ok = make_probe_pipe();
    if (!pipe_ok) return false;
    const GpuResultReaderScope result_reader(GpuResultReader::Unrecorded);
    const int saved_errno = errno;   // the guest reads errno: a question of ours must not set it
    if (write(g_probe_pipe[1], reinterpret_cast<const void*>(static_cast<uintptr_t>(at)), 1) == 1) {
        char byte;
        (void)!read(g_probe_pipe[0], &byte, 1);
        return true;
    }
    errno = saved_errno;
    return false;
}

}   // namespace

bool guest_page_readable(uint64_t at) {
    return settled_permission(
        [&] { return probe_byte(at) || hidden_guest_range_allows(at, 1, /*write=*/false); });
}

}   // namespace prosper::host

#endif
