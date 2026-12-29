// AMD's MONITORX/MWAITX in guest code: they run on AMD hosts and raise #UD on Intel ones, where the
// trap handler steps over them. Either way the guest must get past them with its registers intact.
#include "host/image/exec_image.hpp"
#include "host/x86/monitorx.hpp"
#include "self/module.hpp"
#include <cstring>
#include <gtest/gtest.h>
#include <string>

using namespace prosper;

TEST(MonitorX, DecodesOnlyTheTwoInstructions) {
    const uint8_t monitorx[] = {0x0F, 0x01, 0xFA};
    const uint8_t mwaitx[] = {0x0F, 0x01, 0xFB};
    const uint8_t rdtscp[] = {0x0F, 0x01, 0xF9};
    const uint8_t clzero[] = {0x0F, 0x01, 0xFC};
    const uint8_t ud2[] = {0x0F, 0x0B, 0xFA};
    EXPECT_EQ(monitorx_mwaitx_length(monitorx), 3u);
    EXPECT_EQ(monitorx_mwaitx_length(mwaitx), 3u);
    EXPECT_EQ(monitorx_mwaitx_length(rdtscp), 0u);
    EXPECT_EQ(monitorx_mwaitx_length(clzero), 0u);
    EXPECT_EQ(monitorx_mwaitx_length(ud2), 0u);
}

TEST(MonitorX, GuestCodeContinuesAfterATimedWait) {
    constexpr uint64_t base = 0x410000000ull;
    constexpr size_t data_offset = 0x100;
    const uint8_t code[] = {
        0x53,   // push rbx
        0x48, 0xB8, 0,    0,    0,    0, 0, 0, 0, 0,   // movabs rax, watched line
        0x31, 0xC9,   // xor ecx, ecx
        0x31, 0xD2,   // xor edx, edx
        0x0F, 0x01, 0xFA,   // monitorx
        0xBB, 0xE8, 0x03, 0x00, 0x00,   // mov ebx, 1000 (timeout in TSC ticks)
        0xB9, 0x02, 0x00, 0x00, 0x00,   // mov ecx, 2 (use the timeout)
        0x31, 0xC0,   // xor eax, eax
        0x0F, 0x01, 0xFB,   // mwaitx
        0x01, 0xD8,   // add eax, ebx
        0x01, 0xC8,   // add eax, ecx
        0x5B,   // pop rbx
        0xC3,   // ret
    };
    LoadedImage image;
    image.base = base;
    image.min_vaddr = 0;
    image.max_vaddr = 0x1000;
    image.mem.assign(0x1000, 0xCC);
    image.prot.push_back({0, 0x1000, true, false, true});
    std::memcpy(image.mem.data(), code, sizeof code);
    const uint64_t watched = base + data_offset;
    std::memcpy(image.mem.data() + 3, &watched, sizeof watched);
    std::string error;
    ASSERT_TRUE(map_image(image, &error)) << error;
    install_trap_handler();

    using GuestFn = uint32_t (*)();
    const auto function = reinterpret_cast<GuestFn>(static_cast<uintptr_t>(base));
    for (int run = 0; run < 3; ++run) EXPECT_EQ(function(), 1002u);
}
