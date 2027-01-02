// libScePosix's BSD sockets. Engines and the network libraries they link use them to talk to
// themselves: socket, bind to 127.0.0.1, getsockname, listen, connect and accept make the pair of
// descriptors that wakes a network thread. Unregistered, each of those answered 0, and the guest
// went on with descriptor 0 and a pair that was never connected. An address on another machine
// answers ENETUNREACH, as it does on a console without a network. Structures and numbers below are
// FreeBSD's.
#include "hle/net/hle_posix_socket.hpp"

#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "hle/kernel/sce_errno.hpp"
#include "host/memory/kernel_guest_buffer.hpp"
#include "host/platform/loopback_socket.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

namespace prosper {
namespace {

constexpr uint64_t kFailed = ~uint64_t{0};

// The guest's view of a host result: -1 comes with the guest's errno.
uint64_t answer(int64_t result) {
    if (result < 0) hle::set_guest_errno(errno);
    return static_cast<uint64_t>(result);
}
uint64_t refuse(int error) {
    hle::set_guest_errno(error);
    return kFailed;
}

// Not every call uses all six.
#define HLE(name)                                                                                  \
    PROSPER_SYSV_ABI uint64_t name([[maybe_unused]] uint64_t a0, [[maybe_unused]] uint64_t a1,     \
                                   [[maybe_unused]] uint64_t a2, [[maybe_unused]] uint64_t a3,     \
                                   [[maybe_unused]] uint64_t a4, [[maybe_unused]] uint64_t a5)

struct GuestAddress {   // sockaddr_in
    uint8_t length = sizeof(GuestAddress);
    uint8_t family = 2;
    uint8_t port[2]{};   // both big-endian
    uint8_t address[4]{};
    uint8_t zero[8]{};
};
static_assert(sizeof(GuestAddress) == 16);

std::optional<host::Ipv4Endpoint> read_address(uint64_t at, uint64_t size) {
    if (!at || size < 8) {
        errno = EINVAL;
        return std::nullopt;
    }
    GuestAddress in;
    std::memcpy(&in, reinterpret_cast<const void*>(at), std::min<uint64_t>(size, sizeof in));
    if (in.family != 2) {
        errno = EAFNOSUPPORT;
        return std::nullopt;
    }
    return host::Ipv4Endpoint{.address = uint32_t{in.address[0]} << 24 |
                                         uint32_t{in.address[1]} << 16 |
                                         uint32_t{in.address[2]} << 8 | in.address[3],
                              .port = static_cast<uint16_t>(in.port[0] << 8 | in.port[1])};
}

// As much as the guest left room for; the length it reads back is the whole one.
void write_address(const host::Ipv4Endpoint& endpoint, uint64_t at, uint64_t length_at) {
    if (!at || !length_at) return;
    GuestAddress out;
    for (int i = 0; i < 4; ++i)
        out.address[i] = static_cast<uint8_t>(endpoint.address >> (24 - 8 * i));
    out.port[0] = static_cast<uint8_t>(endpoint.port >> 8);
    out.port[1] = static_cast<uint8_t>(endpoint.port);
    auto* const length = reinterpret_cast<uint32_t*>(length_at);
    std::memcpy(reinterpret_cast<void*>(at), &out, std::min<size_t>(*length, sizeof out));
    *length = sizeof out;
}

void note_unreachable(const host::Ipv4Endpoint& to) {
    static std::atomic<int> noted{0};
    if (noted.fetch_add(1) < 8)
        std::fprintf(stderr,
                     "[socket] the guest wants to reach %u.%u.%u.%u:%u; prosper has no network: "
                     "ENETUNREACH\n",
                     to.address >> 24, to.address >> 16 & 255u, to.address >> 8 & 255u,
                     to.address & 255u, unsigned{to.port});
}

// The flags of socket(2)'s type and of send and recv.
constexpr uint64_t kNonBlocking = 0x20000000, kCloseOnExec = 0x10000000;
constexpr uint64_t kPeek = 0x2, kWaitAll = 0x40, kDontWait = 0x80;

host::SocketFlags transfer_flags(uint64_t flags) {
    return {.peek = (flags & kPeek) != 0,
            .dont_wait = (flags & kDontWait) != 0,
            .wait_all = (flags & kWaitAll) != 0};
}

HLE(s_socket) {
    const auto family = static_cast<int32_t>(a0);
    if (family != 2) return refuse(EAFNOSUPPORT);   // no IPv6 and no local names
    const uint64_t type = static_cast<uint32_t>(a1) & ~(kNonBlocking | kCloseOnExec);
    if (type != 1 && type != 2) return refuse(EPROTONOSUPPORT);
    return answer(host::loopback_socket(
        type == 1 ? host::SocketKind::Stream : host::SocketKind::Datagram, a1 & kNonBlocking));
}

HLE(s_bind) {
    const auto address = read_address(a1, static_cast<uint32_t>(a2));
    return answer(address ? host::loopback_bind(static_cast<int>(a0), *address) : -1);
}

HLE(s_listen) {
    return answer(host::loopback_listen(static_cast<int>(a0), static_cast<int>(a1)));
}

HLE(s_accept) {
    host::Ipv4Endpoint peer;
    const int accepted = host::loopback_accept(static_cast<int>(a0), &peer);
    if (accepted >= 0) write_address(peer, a1, a2);
    return answer(accepted);
}

HLE(s_connect) {
    const auto address = read_address(a1, static_cast<uint32_t>(a2));
    if (!address) return answer(-1);
    const int result = host::loopback_connect(static_cast<int>(a0), *address);
    if (result < 0 && errno == ENETUNREACH) {
        note_unreachable(*address);
        errno = ENETUNREACH;
    }
    return answer(result);
}

uint64_t name_of(host::SocketEnd end, uint64_t fd, uint64_t at, uint64_t length_at) {
    if (!at || !length_at) return refuse(EFAULT);
    host::Ipv4Endpoint endpoint;
    const int result = host::loopback_name(static_cast<int>(fd), end, endpoint);
    if (result == 0) write_address(endpoint, at, length_at);
    return answer(result);
}
HLE(s_getsockname) {
    return name_of(host::SocketEnd::Own, a0, a1, a2);
}
HLE(s_getpeername) {
    return name_of(host::SocketEnd::Peer, a0, a1, a2);
}
HLE(s_shutdown) {
    return answer(host::loopback_shutdown(static_cast<int>(a0), static_cast<int>(a1)));
}

constexpr uint64_t kSocketLevel = 0xffff, kTcpLevel = 6;
constexpr uint64_t kSendTimeout = 0x1005, kReceiveTimeout = 0x1006;
constexpr uint64_t kNoSigpipe = 0x800;   // never raised here
constexpr uint64_t kNonBlockingOption = 0x1200;   // SO_NBIO, Sony's

std::optional<host::SocketOption> option_of(uint64_t level, uint64_t name) {
    struct Known {
        uint64_t level, name;
        host::SocketOption option;
    };
    static constexpr std::array<Known, 9> kKnown = {{
        {kSocketLevel, 0x0004, host::SocketOption::ReuseAddress},
        {kSocketLevel, 0x0008, host::SocketOption::KeepAlive},
        {kSocketLevel, 0x0020, host::SocketOption::Broadcast},
        {kSocketLevel, 0x0200, host::SocketOption::ReusePort},
        {kSocketLevel, 0x1001, host::SocketOption::SendBuffer},
        {kSocketLevel, 0x1002, host::SocketOption::ReceiveBuffer},
        {kSocketLevel, 0x1007, host::SocketOption::Error},
        {kSocketLevel, 0x1008, host::SocketOption::Kind},
        {kTcpLevel, 1, host::SocketOption::NoDelay},
    }};
    for (const Known& known : kKnown)
        if (known.level == level && known.name == name) return known.option;
    return std::nullopt;
}

void note_unknown_option(const char* call, uint64_t level, uint64_t name) {
    static std::atomic<int> noted{0};
    if (noted.fetch_add(1) < 8)
        std::fprintf(stderr,
                     "[socket] %s: level 0x%" PRIx64 " option 0x%" PRIx64 " unknown: ENOPROTOOPT\n",
                     call, level, name);
}

HLE(s_setsockopt) {
    const int fd = static_cast<int>(a0);
    const uint64_t level = static_cast<uint32_t>(a1), name = static_cast<uint32_t>(a2);
    const uint64_t size = static_cast<uint32_t>(a4);
    if (!a3) return refuse(EFAULT);
    if (level == kSocketLevel && (name == kSendTimeout || name == kReceiveTimeout)) {
        std::array<int64_t, 2> time{};   // timeval
        if (size < sizeof time) return refuse(EINVAL);
        std::memcpy(time.data(), reinterpret_cast<const void*>(a3), sizeof time);
        if (time[0] < 0 || time[0] > INT32_MAX || time[1] < 0 || time[1] >= 1000000)
            return refuse(EDOM);
        return answer(
            host::loopback_set_timeout(fd, name == kSendTimeout, time[0] * 1000000 + time[1]));
    }
    int32_t value = 0;
    if (size < sizeof value) return refuse(EINVAL);
    std::memcpy(&value, reinterpret_cast<const void*>(a3), sizeof value);
    if (level == kSocketLevel && name == kNoSigpipe) return 0;
    if (level == kSocketLevel && name == kNonBlockingOption)
        return answer(host::loopback_set_non_blocking(fd, value != 0));
    if (const auto option = option_of(level, name))
        return answer(host::loopback_set_option(fd, *option, value));
    note_unknown_option("setsockopt", level, name);
    return refuse(ENOPROTOOPT);
}

HLE(s_getsockopt) {
    const uint64_t level = static_cast<uint32_t>(a1), name = static_cast<uint32_t>(a2);
    if (!a3 || !a4) return refuse(EFAULT);
    const auto option = option_of(level, name);
    if (!option) {
        note_unknown_option("getsockopt", level, name);
        return refuse(ENOPROTOOPT);
    }
    int value = 0;
    const int result = host::loopback_get_option(static_cast<int>(a0), *option, value);
    if (result != 0) return answer(result);
    if (*option == host::SocketOption::Error && value)
        value = static_cast<int>(hle::freebsd_errno_from_host(value));
    if (*option == host::SocketOption::Kind)
        value = value == static_cast<int>(host::SocketKind::Stream) ? 1 : 2;
    auto* const length = reinterpret_cast<uint32_t*>(a4);
    std::memcpy(reinterpret_cast<void*>(a3), &value, std::min<size_t>(*length, sizeof value));
    *length = std::min<uint32_t>(*length, sizeof value);
    return 0;
}

uint64_t send_to(uint64_t fd, uint64_t data, uint64_t size, uint64_t flags, uint64_t to,
                 uint64_t to_size) {
    std::optional<host::Ipv4Endpoint> address;
    if (to) {
        address = read_address(to, static_cast<uint32_t>(to_size));
        if (!address) return answer(-1);
    }
    const host::GuestBufferInKernel in_kernel(reinterpret_cast<const void*>(data), size);
    const int64_t sent =
        host::loopback_send(static_cast<int>(fd), reinterpret_cast<const void*>(data), size,
                            transfer_flags(flags), address ? &*address : nullptr);
    if (sent < 0 && errno == ENETUNREACH && address) {
        note_unreachable(*address);
        errno = ENETUNREACH;
    }
    return answer(sent);
}
HLE(s_send) {
    return send_to(a0, a1, a2, a3, 0, 0);
}
HLE(s_sendto) {
    return send_to(a0, a1, a2, a3, a4, a5);
}

uint64_t receive_from(uint64_t fd, uint64_t data, uint64_t size, uint64_t flags, uint64_t from,
                      uint64_t from_size) {
    host::Ipv4Endpoint sender;
    // Opens a page that the renderer watches, as a file read does.
    const host::KernelWritesGuestBuffer in_kernel(reinterpret_cast<void*>(data), size);
    const int64_t got = host::loopback_receive(static_cast<int>(fd), reinterpret_cast<void*>(data),
                                               size, transfer_flags(flags), &sender);
    if (got >= 0) write_address(sender, from, from_size);
    return answer(got);
}
HLE(s_recv) {
    return receive_from(a0, a1, a2, a3, 0, 0);
}
HLE(s_recvfrom) {
    return receive_from(a0, a1, a2, a3, a4, a5);
}

// struct pollfd has the host's layout and, for the events of the host header, its numbers. The
// three that ask about bands are the plain ones here.
constexpr int kBandIn = 0x40 | 0x80, kBandOut = 0x100;
HLE(s_poll) {
    const auto count = static_cast<uint32_t>(a1);
    if (count > 65536) return refuse(EINVAL);
    if (count && !a0) return refuse(EFAULT);
    const std::span guest(reinterpret_cast<host::PolledDescriptor*>(a0), count);
    std::vector<host::PolledDescriptor> asked(guest.begin(), guest.end());
    for (host::PolledDescriptor& one : asked)
        one.events = static_cast<int16_t>((one.events & 7) | (one.events & kBandIn ? 1 : 0) |
                                          (one.events & kBandOut ? 4 : 0));
    const auto milliseconds = static_cast<int32_t>(a2);
    const int ready =
        host::poll_descriptors(asked.data(), count, milliseconds < 0 ? -1 : milliseconds * 1000ll);
    if (ready < 0) return answer(ready);
    for (size_t i = 0; i < count; ++i) {
        const int returned = asked[i].returned;
        guest[i].returned =
            static_cast<int16_t>(returned | (returned & 1 ? guest[i].events & kBandIn : 0) |
                                 (returned & 4 ? guest[i].events & kBandOut : 0));
    }
    return answer(ready);
}

}   // namespace

uint64_t net::select_descriptors(int64_t count, uint64_t read_set, uint64_t write_set,
                                 uint64_t except_set, int64_t microseconds) {
    constexpr int64_t kSetSize = 1024;
    if (count < 0 || count > kSetSize) return refuse(EINVAL);
    const std::array<uint64_t*, 3> sets = {reinterpret_cast<uint64_t*>(read_set),
                                           reinterpret_cast<uint64_t*>(write_set),
                                           reinterpret_cast<uint64_t*>(except_set)};
    constexpr std::array<int16_t, 3> kAsks = {1, 4, 2};   // POLLIN, POLLOUT, POLLPRI
    constexpr std::array<int, 3> kMeans = {1 | 8 | 16, 4 | 8, 2};   // an error or an end is ready
    std::vector<host::PolledDescriptor> asked;
    for (int64_t fd = 0; fd < count; ++fd) {
        int16_t events = 0;
        for (size_t set = 0; set < sets.size(); ++set)
            if (sets[set] && sets[set][fd / 64] >> (fd % 64) & 1u) events |= kAsks[set];
        if (events) asked.push_back({.fd = static_cast<int>(fd), .events = events});
    }
    const int ready = host::poll_descriptors(asked.data(), asked.size(), microseconds);
    if (ready < 0) return answer(ready);
    if (std::ranges::any_of(asked, [](const auto& one) { return (one.returned & 32) != 0; }))
        return refuse(EBADF);
    std::array<std::array<uint64_t, kSetSize / 64>, 3> out{};
    int64_t bits = 0;
    for (const host::PolledDescriptor& one : asked)
        for (size_t set = 0; set < sets.size(); ++set)
            if ((one.events & kAsks[set]) && (one.returned & kMeans[set])) {
                out[set][static_cast<size_t>(one.fd) / 64] |= uint64_t{1} << (one.fd % 64);
                ++bits;
            }
    for (size_t set = 0; set < sets.size(); ++set)
        if (sets[set])
            std::memcpy(sets[set], out[set].data(), static_cast<size_t>((count + 63) / 64) * 8);
    return static_cast<uint64_t>(bits);
}

void register_posix_socket_hle() {
    const auto add = [](const char* name, auto* function) {
        Hle::register_fn(nid_hash(name), reinterpret_cast<HleFn>(function), name);
    };
    add("socket", s_socket);
    add("bind", s_bind);
    add("listen", s_listen);
    add("accept", s_accept);
    add("connect", s_connect);
    add("getsockname", s_getsockname);
    add("getpeername", s_getpeername);
    add("shutdown", s_shutdown);
    add("setsockopt", s_setsockopt);
    add("getsockopt", s_getsockopt);
    add("send", s_send);
    add("sendto", s_sendto);
    add("recv", s_recv);
    add("recvfrom", s_recvfrom);
    add("poll", s_poll);
}

}   // namespace prosper
