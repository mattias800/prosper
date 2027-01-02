// Internet sockets that reach this machine and nothing else. A guest opens them to talk to itself: a
// listener on 127.0.0.1 and a connection to it are the usual pair of descriptors that wakes a
// network thread. An address beyond the loopback interface answers "network unreachable", and a
// bind to every interface binds the loopback one.
//
// Every call returns what its POSIX namesake returns, with the host's errno. Descriptors are the
// process's own, so read, write, close and fcntl work on them. Where the host keeps sockets apart
// from descriptors (Windows) opening one answers ENETDOWN.
#pragma once

#include <cstddef>
#include <cstdint>

namespace prosper::host {

struct Ipv4Endpoint {
    uint32_t address = 0;   // host byte order
    uint16_t port = 0;
};
constexpr uint32_t kLoopbackAddress = 0x7f000001u;

enum class SocketKind : uint8_t { Stream, Datagram };
enum class SocketEnd : uint8_t { Own, Peer };
// The options that mean something between two ends on one machine.
enum class SocketOption : uint8_t {
    ReuseAddress,
    KeepAlive,
    Broadcast,
    ReusePort,
    SendBuffer,
    ReceiveBuffer,
    Error,   // read only, and reading it clears it: a host errno
    Kind,   // read only: a SocketKind
    NoDelay,
};
struct SocketFlags {
    bool peek = false, dont_wait = false, wait_all = false;
};

int loopback_socket(SocketKind, bool non_blocking);
int loopback_bind(int fd, Ipv4Endpoint);
int loopback_listen(int fd, int backlog);
int loopback_accept(int fd, Ipv4Endpoint* peer);
int loopback_connect(int fd, Ipv4Endpoint);
int loopback_name(int fd, SocketEnd, Ipv4Endpoint&);
int loopback_shutdown(int fd, int how);   // 0 reading, 1 writing, 2 both
int loopback_set_option(int fd, SocketOption, int value);
int loopback_get_option(int fd, SocketOption, int& value);
int loopback_set_timeout(int fd, bool sending, int64_t microseconds);
int loopback_set_non_blocking(int fd, bool);
// A null endpoint: to the connected peer.
int64_t loopback_send(int fd, const void*, size_t, SocketFlags, const Ipv4Endpoint* to);
int64_t loopback_receive(int fd, void*, size_t, SocketFlags, Ipv4Endpoint* from);

// poll(2): `events` and `returned` are POLLIN 1, POLLPRI 2, POLLOUT 4, POLLERR 8, POLLHUP 16 and
// POLLNVAL 32. Waits for ever below zero.
struct PolledDescriptor {
    int fd = -1;
    int16_t events = 0;
    int16_t returned = 0;
};
int poll_descriptors(PolledDescriptor*, size_t count, int64_t microseconds);

}   // namespace prosper::host
