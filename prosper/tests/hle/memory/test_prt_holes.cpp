// A partially resident texture has pages the guest reserved and never backed. The GPU reads zeros
// from them, so prosper must be able to read them too: Demon's Souls samples a 32 MiB texture array
// of which only some layers are loaded, and every dispatch that did was refused as unreadable.
#include "gpu/execute/gpu_execute.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "host/image/exec_image.hpp"
#include "host/platform/hidden_pages.hpp"

#include <gtest/gtest.h>

#include <cstdint>

#ifdef _WIN32
extern "C" int prosper_try_commit_reserved_placeholder(uint64_t addr, uint64_t len);
#endif

using prosper::Hle;
using prosper::nid_hash;
namespace {

constexpr uint64_t kPage = 0x10000, kRange = 4 * kPage;

template <typename... Arguments>
uint64_t call(const char* name, Arguments... arguments) {
    uint64_t values[6] = {static_cast<uint64_t>(arguments)...};
    return Hle::lookup(nid_hash(name))(values[0], values[1], values[2], values[3], values[4],
                                       values[5]);
}
template <typename T>
uint64_t address(T* object) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the guest passes addresses.
    return reinterpret_cast<uint64_t>(object);
}
template <typename T>
T* at(uint64_t guest) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast, performance-no-int-to-ptr)
    return reinterpret_cast<T*>(guest);
}
uint64_t reserve() {
    uint64_t base = 0;
    EXPECT_EQ(call("sceKernelReserveVirtualRange", address(&base), kRange, 0, kPage), 0u);
    return base;
}

class PrtHoles : public ::testing::Test {
protected:
    void SetUp() override {
        prosper::register_builtin_hle();
        aperture(0, 0);
        if (!prosper::host::kCanReadReservedPages)
            GTEST_SKIP() << "not possible on this host yet (#5716)";
    }
    void TearDown() override {
        aperture(0, 0);
        if (base_) call("sceKernelMunmap", base_, kRange);
    }
    static void aperture(uint64_t base, uint64_t size) {
        ASSERT_EQ(call("sceKernelSetPrtAperture", 0, base, size), 0u);
    }
    uint64_t base_ = 0;
};

TEST_F(PrtHoles, ReservedPagesOfAnApertureReadAsZero) {
    base_ = reserve();
    EXPECT_FALSE(prosper::gpu::guest_readable(base_, kRange)) << "an ordinary reservation";
    aperture(base_, 2 * kPage);
    ASSERT_TRUE(prosper::gpu::guest_readable(base_, 2 * kPage));
    EXPECT_EQ(*at<const uint32_t>(base_ + kPage), 0u);
    EXPECT_FALSE(prosper::gpu::guest_readable(base_ + 2 * kPage, kPage)) << "outside the aperture";
}

TEST_F(PrtHoles, AReservationInsideAnApertureAlreadySetIsCovered) {
    base_ = reserve();
    const uint64_t base = base_;
    ASSERT_EQ(call("sceKernelMunmap", base, kRange), 0u);
    aperture(base, kRange);
    constexpr uint64_t kFixed = 0x10;
    uint64_t again = base;
    ASSERT_EQ(call("sceKernelReserveVirtualRange", address(&again), kRange, kFixed, kPage), 0u);
    ASSERT_EQ(again, base);
    EXPECT_TRUE(prosper::gpu::guest_readable(base, kRange));
}

TEST_F(PrtHoles, BackedPagesKeepTheirContents) {
    base_ = reserve();
    constexpr uint64_t kPoolEnd = 0x300000000ull, kReadWrite = 3, kFixed = 0x10;
    uint64_t physical = 0, mapped = base_ + kPage;
    ASSERT_EQ(
        call("sceKernelAllocateDirectMemory", 0, kPoolEnd, kPage, kPage, 0, address(&physical)),
        0u);
    ASSERT_EQ(call("sceKernelMapDirectMemory", address(&mapped), kPage, kReadWrite, kFixed,
                   physical, kPage),
              0u);
    ASSERT_EQ(mapped, base_ + kPage);
    *at<uint32_t>(mapped) = 7;
    aperture(base_, kRange);
    ASSERT_TRUE(prosper::gpu::guest_readable(base_, kRange));
    EXPECT_EQ(*at<const uint32_t>(base_), 0u);
    EXPECT_EQ(*at<const uint32_t>(mapped), 7u);
    *at<uint32_t>(mapped) = 8;
    EXPECT_EQ(*at<const uint32_t>(mapped), 8u) << "still writable";
    call("sceKernelReleaseDirectMemory", physical, kPage);
}

#ifdef _WIN32
// Holes cannot be shown on Windows yet (#5716), so an aperture must leave the pages alone.
TEST(PrtHolesWithoutSupport, APageInUseStaysWritable) {
    prosper::register_builtin_hle();
    const uint64_t base = reserve();
    ASSERT_NE(prosper_try_commit_reserved_placeholder(base, 0x4000), 0) << "as a first store does";
    *at<volatile uint32_t>(base) = 7;
    ASSERT_EQ(call("sceKernelSetPrtAperture", 0, base, kRange), 0u);
    EXPECT_TRUE(prosper::gpu::guest_writable(base, 4));
    call("sceKernelSetPrtAperture", 0, 0, 0);
    call("sceKernelMunmap", base, kRange);
}
#endif

#ifdef __linux__
// A page touched before it was committed is in use, although the reservation still lists it.
TEST_F(PrtHoles, APageInUseInsideAReservationKeepsItsContents) {
    prosper::install_trap_handler();
    base_ = reserve();
    ASSERT_GE(base_, 0x1000000000ull) << "where first touch backs a page";
    *at<volatile uint32_t>(base_) = 7;
    aperture(base_, kRange);
    EXPECT_EQ(*at<const volatile uint32_t>(base_), 7u);
    *at<volatile uint32_t>(base_ + 4) = 8;
    EXPECT_EQ(*at<const volatile uint32_t>(base_), 7u) << "the write must not replace the page";
    EXPECT_EQ(*at<const volatile uint32_t>(base_ + 4), 8u);
}
#endif
}   // namespace
