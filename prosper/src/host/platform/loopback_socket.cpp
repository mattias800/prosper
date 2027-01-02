#include "host/platform/loopback_socket.hpp"

#include <cerrno>

#ifdef _WIN32

namespace prosper::host {
namespace {
// A winsock handle is not a descriptor that read and close take, so there is no socket to hand out.
int no_sockets() {
    errno = ENETDOWN;
    return -1;
}
}   // namespace
int loopback_socket(SocketKind, bool) {
    return no_sockets();
}
int loopback_bind(int, Ipv4Endpoint) {
    return no_sockets();
}
int loopback_listen(int, int) {
    return no_sockets();
}
int loopback_accept(int, Ipv4Endpoint*) {
    return no_sockets();
}
int loopback_connect(int, Ipv4Endpoint) {
    return no_sockets();
}
int loopback_name(int, SocketEnd, Ipv4Endpoint&) {
    return no_sockets();
}
int loopback_shutdown(int, int) {
    return no_sockets();
}
int loopback_set_option(int, SocketOption, int) {
    return no_sockets();
}
int loopback_get_option(int, SocketOption, int&) {
    return no_sockets();
}
int loopback_set_timeout(int, bool, int64_t) {
    return no_sockets();
}
int loopback_set_non_blocking(int, bool) {
    return no_sockets();
}
int64_t loopback_send(int, const void*, size_t, SocketFlags, const Ipv4Endpoint*) {
    return no_sockets();
}
int64_t loopback_receive(int, void*, size_t, SocketFlags, Ipv4Endpoint*) {
    return no_sockets();
}
int poll_descriptors(PolledDescriptor*, size_t, int64_t) {
    errno = ENOSYS;
    return -1;
}
}   // namespace prosper::host

#else

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <limits>
#include <vector>

namespace prosper::host {
namespace {

sockaddr* generic(sockaddr_in& address) {
    return reinterpret_cast<sockaddr*>(&address);
}

// 127.0.0.0/8, and the unspecified address, which means this machine too.
bool is_here(uint32_t address) {
    return address == 0 || address >> 24 == 127;
}

sockaddr_in host_address(Ipv4Endpoint endpoint) {
    sockaddr_in out{};
    out.sin_family = AF_INET;
    out.sin_port = htons(endpoint.port);
    out.sin_addr.s_addr = htonl(endpoint.address ? endpoint.address : kLoopbackAddress);
    return out;
}

Ipv4Endpoint endpoint_of(const sockaddr_in& address) {
    if (address.sin_family != AF_INET) return {};
    return {.address = ntohl(address.sin_addr.s_addr), .port = ntohs(address.sin_port)};
}

int refuse(int error) {
    errno = error;
    return -1;
}

// A write to a closed peer must not end the process, as SIGPIPE would. A handler, unlike "ignore",
// is not passed on to a program that prosper starts.
void survive_closed_peers() {
    static const bool once = [] {
        struct sigaction now{};
        if (sigaction(SIGPIPE, nullptr, &now) == 0 && now.sa_handler == SIG_DFL) {
            now = {};
            now.sa_handler = [](int) {};
            now.sa_flags = SA_RESTART;
            sigaction(SIGPIPE, &now, nullptr);
        }
        return true;
    }();
    (void)once;
}

// Above the three standard descriptors, which the guest's close leaves alone, and not inherited.
int adopt(int fd) {
    if (fd < 0) return fd;
    const int high = fd < 3 ? ::fcntl(fd, F_DUPFD_CLOEXEC, 3) : fd;
    if (high != fd) {
        const int error = errno;
        ::close(fd);
        errno = error;
    }
    if (high >= 0) ::fcntl(high, F_SETFD, FD_CLOEXEC);
    return high;
}

int flags_of(SocketFlags flags) {
    int out = 0;
#ifdef MSG_NOSIGNAL
    out |= MSG_NOSIGNAL;
#endif
    if (flags.peek) out |= MSG_PEEK;
    if (flags.dont_wait) out |= MSG_DONTWAIT;
    if (flags.wait_all) out |= MSG_WAITALL;
    return out;
}

struct HostOption {
    int level, name;
};
HostOption host_option(SocketOption option) {
    switch (option) {
        case SocketOption::ReuseAddress: return {SOL_SOCKET, SO_REUSEADDR};
        case SocketOption::KeepAlive: return {SOL_SOCKET, SO_KEEPALIVE};
        case SocketOption::Broadcast: return {SOL_SOCKET, SO_BROADCAST};
        case SocketOption::ReusePort: return {SOL_SOCKET, SO_REUSEPORT};
        case SocketOption::SendBuffer: return {SOL_SOCKET, SO_SNDBUF};
        case SocketOption::ReceiveBuffer: return {SOL_SOCKET, SO_RCVBUF};
        case SocketOption::Error: return {SOL_SOCKET, SO_ERROR};
        case SocketOption::Kind: return {SOL_SOCKET, SO_TYPE};
        case SocketOption::NoDelay: return {IPPROTO_TCP, TCP_NODELAY};
    }
    return {-1, -1};
}

}   // namespace

int loopback_socket(SocketKind kind, bool non_blocking) {
    survive_closed_peers();
    const int fd =
        adopt(::socket(AF_INET, kind == SocketKind::Stream ? SOCK_STREAM : SOCK_DGRAM, 0));
    if (fd >= 0 && non_blocking) loopback_set_non_blocking(fd, true);
    return fd;
}

int loopback_bind(int fd, Ipv4Endpoint endpoint) {
    if (!is_here(endpoint.address)) return refuse(EADDRNOTAVAIL);
    sockaddr_in address = host_address(endpoint);
    return ::bind(fd, generic(address), sizeof address);
}

int loopback_listen(int fd, int backlog) {
    // A listener that was never bound would take a port on every interface.
    sockaddr_in own{};
    socklen_t size = sizeof own;
    if (::getsockname(fd, generic(own), &size) != 0) return -1;
    if (own.sin_port == 0 && loopback_bind(fd, {}) != 0) return -1;
    return ::listen(fd, backlog);
}

int loopback_accept(int fd, Ipv4Endpoint* peer) {
    sockaddr_in address{};
    socklen_t size = sizeof address;
    const int accepted = adopt(::accept(fd, generic(address), &size));
    if (accepted >= 0 && peer) *peer = endpoint_of(address);
    return accepted;
}

int loopback_connect(int fd, Ipv4Endpoint endpoint) {
    if (!is_here(endpoint.address)) return refuse(ENETUNREACH);
    sockaddr_in address = host_address(endpoint);
    return ::connect(fd, generic(address), sizeof address);
}

int loopback_name(int fd, SocketEnd end, Ipv4Endpoint& endpoint) {
    sockaddr_in address{};
    socklen_t size = sizeof address;
    const int result = end == SocketEnd::Own ? ::getsockname(fd, generic(address), &size)
                                             : ::getpeername(fd, generic(address), &size);
    if (result == 0) endpoint = endpoint_of(address);
    return result;
}

int loopback_shutdown(int fd, int how) {
    if (how < 0 || how > 2) return refuse(EINVAL);
    return ::shutdown(fd, how == 0 ? SHUT_RD : how == 1 ? SHUT_WR : SHUT_RDWR);
}

int loopback_set_option(int fd, SocketOption option, int value) {
    if (option == SocketOption::Error || option == SocketOption::Kind) return refuse(ENOPROTOOPT);
    const HostOption host = host_option(option);
    return ::setsockopt(fd, host.level, host.name, &value, sizeof value);
}

int loopback_get_option(int fd, SocketOption option, int& value) {
    const HostOption host = host_option(option);
    socklen_t size = sizeof value;
    const int result = ::getsockopt(fd, host.level, host.name, &value, &size);
    if (result == 0 && option == SocketOption::Kind)
        value = static_cast<int>(value == SOCK_STREAM ? SocketKind::Stream : SocketKind::Datagram);
    return result;
}

int loopback_set_timeout(int fd, bool sending, int64_t microseconds) {
    if (microseconds < 0) return refuse(EINVAL);
    timeval value{};
    value.tv_sec = static_cast<decltype(value.tv_sec)>(microseconds / 1000000);
    value.tv_usec = static_cast<decltype(value.tv_usec)>(microseconds % 1000000);
    return ::setsockopt(fd, SOL_SOCKET, sending ? SO_SNDTIMEO : SO_RCVTIMEO, &value, sizeof value);
}

int loopback_set_non_blocking(int fd, bool on) {
    const int flags = ::fcntl(fd, F_GETFL);
    if (flags < 0) return -1;
    return ::fcntl(fd, F_SETFL, on ? flags | O_NONBLOCK : flags & ~O_NONBLOCK) < 0 ? -1 : 0;
}

int64_t loopback_send(int fd, const void* data, size_t size, SocketFlags flags,
                      const Ipv4Endpoint* to) {
    if (!to) return ::send(fd, data, size, flags_of(flags));
    if (!is_here(to->address)) return refuse(ENETUNREACH);
    sockaddr_in address = host_address(*to);
    return ::sendto(fd, data, size, flags_of(flags), generic(address), sizeof address);
}

int64_t loopback_receive(int fd, void* data, size_t size, SocketFlags flags, Ipv4Endpoint* from) {
    sockaddr_in address{};
    socklen_t length = sizeof address;
    const ssize_t got = ::recvfrom(fd, data, size, flags_of(flags), generic(address), &length);
    if (got >= 0 && from) *from = length ? endpoint_of(address) : Ipv4Endpoint{};
    return got;
}

int poll_descriptors(PolledDescriptor* descriptors, size_t count, int64_t microseconds) {
    using Clock = std::chrono::steady_clock;
    static_assert(POLLIN == 1 && POLLPRI == 2 && POLLOUT == 4 && POLLERR == 8 && POLLHUP == 16 &&
                  POLLNVAL == 32);
    std::vector<pollfd> host(count);
    for (size_t i = 0; i < count; ++i)
        host[i] = {.fd = descriptors[i].fd, .events = descriptors[i].events, .revents = 0};
    // prosper delivers signals of its own, which the guest must not notice.
    const auto deadline = Clock::now() + std::chrono::microseconds(microseconds);
    int ready = 0;
    do {
        int64_t wait = -1;
        if (microseconds >= 0) {
            const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
            wait = std::clamp<int64_t>(left.count(), 0, std::numeric_limits<int>::max());
        }
        ready = ::poll(host.data(), host.size(), static_cast<int>(wait));
    } while (ready < 0 && errno == EINTR);
    for (size_t i = 0; i < count; ++i) descriptors[i].returned = host[i].revents;
    return ready;
}

}   // namespace prosper::host

#endif
