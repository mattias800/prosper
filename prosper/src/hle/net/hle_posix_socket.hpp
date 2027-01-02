// The BSD sockets of libScePosix, which reach this machine only (host/platform/loopback_socket.hpp).
#pragma once

#include <cstdint>

namespace prosper::net {
// select(2) over `count` descriptors with FreeBSD's sets, any of them null. Waits for ever below
// zero. Returns what the guest sees, with the guest's errno set where it is -1.
uint64_t select_descriptors(int64_t count, uint64_t read_set, uint64_t write_set,
                            uint64_t except_set, int64_t microseconds);
}   // namespace prosper::net

namespace prosper {
void register_posix_socket_hle();
}
