// Calls whose answer is what they write. The dispatcher's 0 for an unregistered one says "done" and
// leaves the caller's memory as it was: a chunk mask, a list length or a lock that nobody set.
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <gtest/gtest.h>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

using prosper::Hle;
using prosper::HleFn;
using prosper::nid_hash;

template <class T>
uint64_t address(T& value) {
    return reinterpret_cast<uint64_t>(&value);
}

uint64_t call(const char* name, uint64_t a0, uint64_t a1 = 0, uint64_t a2 = 0, uint64_t a3 = 0) {
    const HleFn function = Hle::lookup(nid_hash(name));
    if (!function) {
        ADD_FAILURE() << name << " is not registered";
        return ~uint64_t{0};
    }
    return function(a0, a1, a2, a3, 0, 0);
}

class CallsThatAnswerThroughMemory : public ::testing::Test {
protected:
    static void SetUpTestSuite() { prosper::register_builtin_hle(); }
};

TEST_F(CallsThatAnswerThroughMemory, InstallChunkIdsAreCountedAndListedLikeTheChunkIds) {
    ASSERT_EQ(call("scePlayGoInitialize", 0), 0u);
    uint32_t all = 0xabababab;
    uint32_t installed = 0xcdcdcdcd;
    ASSERT_EQ(call("scePlayGoGetChunkId", 1, 0, 0, address(all)), 0u);
    ASSERT_EQ(call("scePlayGoGetInstallChunkId", 1, 0, 0, address(installed)), 0u);
    EXPECT_EQ(installed, all);
    EXPECT_NE(call("scePlayGoGetInstallChunkId", 1, 0, 0, 0), 0u);
}

TEST_F(CallsThatAnswerThroughMemory, EveryOptionalChunkOfADumpIsThere) {
    for (const char* name : {"scePlayGoGetOptionalChunk", "scePlayGoGetSupportedOptionalChunk"}) {
        uint64_t mask = 0;
        EXPECT_EQ(call(name, 1, 0, address(mask)), 0u) << name;
        EXPECT_EQ(mask, ~uint64_t{0}) << name;
        EXPECT_NE(call(name, 1, 0, 0), 0u) << name;
    }
}

TEST_F(CallsThatAnswerThroughMemory, TheCertificateListIsEmptyAndEndsWhereItsStructureDoes) {
    std::array<uint64_t, 4> list{0x11, 0x22, 0x33, 0x44};
    EXPECT_EQ(call("sceSslGetCaCerts", 1, address(list)), 0u);
    EXPECT_EQ(list, (std::array<uint64_t, 4>{0, 0, 0, 0x44}));
    EXPECT_EQ(call("sceSslFreeCaCerts", 1, address(list)), 0u);
    EXPECT_NE(call("sceSslGetCaCerts", 1, 0), 0u);
}

// Two descriptions of one file, as two parts of a title that open the same save have them.
TEST_F(CallsThatAnswerThroughMemory, AnExclusiveFileLockKeepsTheSecondOneOut) {
    const std::string path =
        ::testing::TempDir() + "prosper_flock_" + std::to_string(reinterpret_cast<uintptr_t>(this));
#ifdef _WIN32
    const int first = ::_open(path.c_str(), _O_RDWR | _O_CREAT, 0600);
    const int second = ::_open(path.c_str(), _O_RDWR);
#else
    const int first = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    const int second = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
#endif
    ASSERT_GE(first, 0);
    ASSERT_GE(second, 0);
    constexpr uint64_t shared = 1;
    constexpr uint64_t exclusive = 2;
    constexpr uint64_t at_once = 4;
    constexpr uint64_t release = 8;
    const auto lock = [](int descriptor, uint64_t operation) {
        return static_cast<int32_t>(call("flock", static_cast<uint64_t>(descriptor), operation));
    };
    EXPECT_EQ(lock(first, exclusive | at_once), 0);
    EXPECT_EQ(lock(second, exclusive | at_once), -1);
    EXPECT_EQ(errno, 35) << "FreeBSD's EWOULDBLOCK";
    EXPECT_EQ(lock(second, shared | at_once), -1);
    EXPECT_EQ(lock(first, release), 0);
    EXPECT_EQ(lock(second, shared | at_once), 0);
    EXPECT_EQ(lock(first, shared | at_once), 0);
    EXPECT_EQ(lock(first, 3), -1) << "no such operation";
    EXPECT_EQ(lock(-1, exclusive), -1);
#ifdef _WIN32
    ::_close(first);
    ::_close(second);
#else
    ::close(first);
    ::close(second);
#endif
    std::remove(path.c_str());
}

}   // namespace
