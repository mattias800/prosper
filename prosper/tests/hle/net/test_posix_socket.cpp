// libScePosix's sockets: a guest that connects to itself gets a working pair, and one that wants
// another machine is told, in its own error numbers, that there is no network.
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "hle/kernel/sce_errno.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>

using namespace prosper;

namespace {

using Address = std::array<uint8_t, 16>;   // FreeBSD's sockaddr_in
Address address_of(uint8_t a, uint8_t b, uint8_t c, uint8_t d, uint16_t port) {
    return {16, 2, static_cast<uint8_t>(port >> 8), static_cast<uint8_t>(port), a, b, c, d};
}

// One call by its exported name, every argument a pointer or a number.
template <typename... Args>
int64_t call(const char* name, Args... args) {
    register_builtin_hle();
    const HleFn function = Hle::lookup(nid_hash(name));
    if (!function) {
        ADD_FAILURE() << name << " is not registered";
        return -1;
    }
    std::array<uint64_t, 6> a{};
    size_t at = 0;
    const auto word = [](auto value) {
        if constexpr (std::is_pointer_v<decltype(value)>)
            return reinterpret_cast<uint64_t>(value);
        else
            return static_cast<uint64_t>(static_cast<int64_t>(value));
    };
    ((a[at++] = word(args)), ...);
    return static_cast<int64_t>(function(a[0], a[1], a[2], a[3], a[4], a[5]));
}

struct Poll {
    int32_t fd;
    int16_t events, returned;
};

constexpr int kInternet = 2, kStream = 1, kDatagram = 2;

#ifdef _WIN32

TEST(PosixSocket, AHostWithoutDescriptorsForSocketsSaysSo) {
    EXPECT_EQ(call("socket", kInternet, kStream, 0), -1);
    EXPECT_EQ(errno, 50);   // FreeBSD's ENETDOWN
}

#else

struct Pair {
    int64_t listener = -1, near = -1, far = -1;
    Address bound{};
};
// What libcurl, libevent and OpenSSL do for a pair of connected descriptors.
Pair connected_pair() {
    Pair pair;
    pair.listener = call("socket", kInternet, kStream, 0);
    const int32_t one = 1;
    EXPECT_EQ(call("setsockopt", pair.listener, 0xffff, 4, &one, 4), 0);
    Address any_port = address_of(127, 0, 0, 1, 0);
    EXPECT_EQ(call("bind", pair.listener, any_port.data(), 16), 0);
    uint32_t length = 16;
    EXPECT_EQ(call("getsockname", pair.listener, pair.bound.data(), &length), 0);
    EXPECT_EQ(length, 16u);
    EXPECT_EQ(call("listen", pair.listener, 1), 0);
    pair.near = call("socket", kInternet, kStream, 0);
    EXPECT_EQ(call("connect", pair.near, pair.bound.data(), 16), 0);
    Address peer{};
    pair.far = call("accept", pair.listener, peer.data(), &length);
    Address own{};
    EXPECT_EQ(call("getsockname", pair.near, own.data(), &length), 0);
    EXPECT_EQ(peer, own);
    return pair;
}
void close_all(const Pair& pair) {
    for (const int64_t fd : {pair.listener, pair.near, pair.far}) EXPECT_EQ(call("close", fd), 0);
}

TEST(PosixSocket, AGuestThatConnectsToItselfGetsAWorkingPair) {
    const Pair pair = connected_pair();
    // Descriptors the guest's close takes, and an address in the guest's layout.
    EXPECT_GE(pair.listener, 3);
    EXPECT_GE(pair.near, 3);
    EXPECT_GE(pair.far, 3);
    EXPECT_EQ(pair.bound[0], 16);
    EXPECT_EQ(pair.bound[1], 2);
    EXPECT_NE(pair.bound[2] << 8 | pair.bound[3], 0);
    EXPECT_EQ(pair.bound[4], 127);

    std::array<char, 8> got{};
    EXPECT_EQ(call("send", pair.near, "wake", 4, 0), 4);
    EXPECT_EQ(call("recv", pair.far, got.data(), 8, 2), 4);   // MSG_PEEK
    EXPECT_EQ(call("read", pair.far, got.data(), 8), 4);
    EXPECT_STREQ(got.data(), "wake");
    EXPECT_EQ(call("recv", pair.far, got.data(), 8, 0x80), -1);   // MSG_DONTWAIT
    EXPECT_EQ(errno, 35);                                          // FreeBSD's EAGAIN
    close_all(pair);
}

TEST(PosixSocket, PollAndSelectSeeTheByte) {
    const Pair pair = connected_pair();
    std::array<Poll, 2> asked{{{static_cast<int32_t>(pair.near), 0x1 | 0x4, 0},
                               {static_cast<int32_t>(pair.far), 0x40, 0}}};   // POLLRDNORM
    EXPECT_EQ(call("poll", asked.data(), 2, 0), 1);
    EXPECT_EQ(asked[0].returned, 0x4);
    EXPECT_EQ(asked[1].returned, 0);

    const auto fd = static_cast<size_t>(pair.far);
    std::array<uint64_t, 16> set{};
    const std::array<int64_t, 2> no_time{}, a_while{5, 0};
    set[fd / 64] = uint64_t{1} << (fd % 64);
    EXPECT_EQ(call("select", fd + 1, set.data(), 0, 0, no_time.data()), 0);
    EXPECT_EQ(set[fd / 64], 0u);

    EXPECT_EQ(call("write", pair.near, "x", 1), 1);
    EXPECT_EQ(call("poll", asked.data(), 2, 5000), 2);
    EXPECT_EQ(asked[1].returned & 0x40, 0x40);
    set[fd / 64] = uint64_t{1} << (fd % 64);
    EXPECT_EQ(call("select", fd + 1, set.data(), 0, 0, a_while.data()), 1);
    EXPECT_EQ(set[fd / 64], uint64_t{1} << (fd % 64));
    close_all(pair);

    set = {};
    set[15] = uint64_t{1} << 63;   // nobody's
    EXPECT_EQ(call("select", 1024, set.data(), 0, 0, no_time.data()), -1);
    EXPECT_EQ(errno, 9);
}

TEST(PosixSocket, AnotherMachineIsUnreachable) {
    const int64_t fd = call("socket", kInternet, kStream, 0);
    const Address elsewhere = address_of(192, 0, 2, 1, 443);
    EXPECT_EQ(call("connect", fd, elsewhere.data(), 16), -1);
    EXPECT_EQ(errno, 51);   // FreeBSD's ENETUNREACH
    EXPECT_EQ(call("bind", fd, elsewhere.data(), 16), -1);
    EXPECT_EQ(errno, 49);   // EADDRNOTAVAIL
    EXPECT_EQ(call("close", fd), 0);
    const int64_t datagrams = call("socket", kInternet, kDatagram, 0);
    EXPECT_EQ(call("sendto", datagrams, "x", 1, 0, elsewhere.data(), 16), -1);
    EXPECT_EQ(errno, 51);
    EXPECT_EQ(call("close", datagrams), 0);
}

// A server for everybody serves this machine.
TEST(PosixSocket, EveryInterfaceIsTheLoopbackOne) {
    for (const bool binds : {true, false}) {
        const int64_t fd = call("socket", kInternet, kStream, 0);
        const Address any = address_of(0, 0, 0, 0, 0);
        if (binds) EXPECT_EQ(call("bind", fd, any.data(), 16), 0);
        EXPECT_EQ(call("listen", fd, 4), 0);
        Address bound{};
        uint32_t length = 16;
        EXPECT_EQ(call("getsockname", fd, bound.data(), &length), 0);
        EXPECT_EQ(bound[4], 127) << binds;
        EXPECT_EQ(call("close", fd), 0);
    }
}

TEST(PosixSocket, AConnectionInProgressReportsItsEnd) {
    const int64_t gone = call("socket", kInternet, kStream, 0);
    Address bound = address_of(127, 0, 0, 1, 0);
    uint32_t length = 16;
    EXPECT_EQ(call("bind", gone, bound.data(), 16), 0);
    EXPECT_EQ(call("getsockname", gone, bound.data(), &length), 0);
    EXPECT_EQ(call("close", gone), 0);   // nobody listens there

    const int64_t fd = call("socket", kInternet, kStream | 0x20000000, 0);   // SOCK_NONBLOCK
    if (call("connect", fd, bound.data(), 16) == -1 && errno == 36) {        // EINPROGRESS
        Poll asked{static_cast<int32_t>(fd), 0x4, 0};
        EXPECT_EQ(call("poll", &asked, 1, 5000), 1);
        int32_t error = 0;
        length = 4;
        EXPECT_EQ(call("getsockopt", fd, 0xffff, 0x1007, &error, &length), 0);
        EXPECT_EQ(error, 61);   // FreeBSD's ECONNREFUSED
    } else {
        EXPECT_EQ(errno, 61);
    }
    EXPECT_EQ(call("close", fd), 0);
}

TEST(PosixSocket, OptionsInTheGuestsNumbers) {
    const int64_t fd = call("socket", kInternet, kDatagram, 0);
    int32_t value = 0;
    uint32_t length = 4;
    EXPECT_EQ(call("getsockopt", fd, 0xffff, 0x1008, &value, &length), 0);
    EXPECT_EQ(value, 2);   // SO_TYPE
    EXPECT_EQ(call("setsockopt", fd, 0xffff, 0x7777, &value, 4), -1);
    EXPECT_EQ(errno, 42);   // ENOPROTOOPT
    const std::array<int64_t, 2> soon{0, 20000};
    EXPECT_EQ(call("setsockopt", fd, 0xffff, 0x1006, soon.data(), 16), 0);   // SO_RCVTIMEO
    EXPECT_EQ(call("recv", fd, &value, 4, 0), -1);
    EXPECT_EQ(errno, 35);
    EXPECT_EQ(call("close", fd), 0);
    EXPECT_EQ(call("socket", 28, kStream, 0), -1);   // AF_INET6
    EXPECT_EQ(errno, 47);
    EXPECT_EQ(call("socket", kInternet, kStream, 0) >= 3, true);
}

TEST(PosixSocket, AClosedPeerDoesNotEndTheProcess) {
    const Pair pair = connected_pair();
    EXPECT_EQ(call("close", pair.far), 0);
    int64_t result = 0;
    for (int i = 0; i < 50 && result >= 0; ++i) result = call("write", pair.near, "x", 1);
    EXPECT_EQ(result, -1);
    EXPECT_EQ(call("close", pair.near), 0);
    EXPECT_EQ(call("close", pair.listener), 0);
}

#endif

}   // namespace
