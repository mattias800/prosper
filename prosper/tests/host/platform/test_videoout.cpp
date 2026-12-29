// test_videoout — guards the libSceVideoOut HLE (hle_graphics.cpp): the query/config functions must
// return real, self-consistent 1080p60 values (not zeroed stubs), and the display-buffer registration
// (swapchain scaffolding) must record the surface the game set up. Drives the functions through the
// NID registry exactly as the guest does, then asserts the reported display + recorded buffers.
#include "hle/dispatch/dispatch.hpp"
#include <gtest/gtest.h>
#include "diagnostics/transfer_pressure.hpp"  // #3891: the guest-scanout host-copy site
#include "gpu/present/videoout_present.hpp"
#include "gpu/texture/tile.hpp"              // tile/detile round trip for the flipped-buffer image
#include "gpu/texture/guest_texture_layout.hpp"   // the row pitch a display buffer states (#4586)
#include "host/memory/guest_memory_map.hpp" // the registered-mapping proof for the padded read
#include "host/platform/precise_sleep.hpp"    // #1765: which primitive WaitVblank actually waited on
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstdlib>   // setenv/_putenv_s (PROSPER_HDR both-modes test)
#include <cstring>
#include <chrono>
#include <thread>

using namespace prosper;

extern "C" int      prosper_vo_buffer_count();
extern "C" uint32_t prosper_vo_display_width();
extern "C" uint32_t prosper_vo_display_height();
extern "C" uint64_t prosper_vo_display_format();
extern "C" uint64_t prosper_vo_buffer_addr(int i);
extern "C" uint64_t prosper_vo_flip_count();
extern "C" int prosper_vo_flip_rate();
extern "C" void prosper_vo_set_vblank_now_for_test(uint64_t now_ns);
extern "C" uint64_t prosper_vo_vblank_grid_origin_ns();   // #3024: the shared grid the
extern "C" uint64_t prosper_vo_vblank_period_ns();        // kevent pump now schedules on
extern "C" void prosper_vo_flip_from_gpu(uint32_t handle, int32_t bufidx,
                                           uint32_t flip_mode, int64_t flip_arg);

static int fails = 0;
#define CHECK(c, m) EXPECT_TRUE(c) << (m)

using Hle7Fn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t,
                            uint64_t, uint64_t, uint64_t);
using Hle8Fn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t,
                            uint64_t, uint64_t, uint64_t, uint64_t);

TEST(Videoout, Contract) {
    printf("== test_videoout ==\n");
    register_builtin_hle();

    auto open   = Hle::lookup(nid_hash("sceVideoOutOpen"));
    auto close  = Hle::lookup(nid_hash("sceVideoOutClose"));
    auto res    = Hle::lookup(nid_hash("sceVideoOutGetResolutionStatus"));
    auto vbl    = Hle::lookup(nid_hash("sceVideoOutGetVblankStatus"));
    auto waitvbl = Hle::lookup(nid_hash("sceVideoOutWaitVblank"));   // j6RaAUlaLv0 (#1746)
    auto cap    = Hle::lookup(nid_hash("sceVideoOutGetDeviceCapabilityInfo"));
    auto issup  = Hle::lookup("Nv8c-Kb+DUM");   // IsOutputSupported
    auto setba  = Hle::lookup(nid_hash("sceVideoOutSetBufferAttribute"));
    auto regb   = Hle::lookup(nid_hash("sceVideoOutRegisterBuffers"));
    auto setba2 = reinterpret_cast<Hle8Fn>(
        Hle::lookup("PjS5uASwcV8"));             // SetBufferAttribute2
    auto regb2  = Hle::lookup("rKBUtgRrtbk");   // RegisterBuffers2
    auto unreg  = Hle::lookup("N5KDtkIjjJ4");   // UnregisterBuffers
    auto labels = Hle::lookup("OcQybQejHEY");   // GetBufferLabelAddress
    auto setrate = Hle::lookup(nid_hash("sceVideoOutSetFlipRate"));
    auto cfg    = Hle::lookup("w0hLuNarQxY");   // ConfigureOutput
    auto outstat = Hle::lookup("utPrVdxio-8");  // GetOutputStatus
    auto flip   = Hle::lookup(nid_hash("sceVideoOutSubmitFlip"));
    auto pending = Hle::lookup(nid_hash("sceVideoOutIsFlipPending"));
    auto addflip = Hle::lookup(nid_hash("sceVideoOutAddFlipEvent"));
    auto addvblank = Hle::lookup(nid_hash("sceVideoOutAddVblankEvent"));
    auto fstat  = Hle::lookup(nid_hash("sceVideoOutGetFlipStatus"));
    auto margins = Hle::lookup("MTxxrOCeSig");  // SetWindowModeMargins
    CHECK(open && close && res && vbl && cap && issup && setba && regb && setba2 && regb2 &&
              unreg && labels && setrate && cfg && outstat && flip && pending && addflip &&
              addvblank && fstat && margins,
          "VideoOut functions registered");
    if (!(open && close && res && vbl && cap && issup && setba && regb && setba2 && regb2 &&
          unreg && labels && setrate && cfg && outstat && flip && pending && addflip &&
          addvblank && fstat && margins)) {
        printf("== FAIL ==\n"); FAIL() << "legacy early exit";
    }

    const uint64_t handle = open(0, 0, 0, 0, 0, 0);
    CHECK((int64_t)handle > 0, "VideoOutOpen returns a live positive handle");

    // #394 F10 (status-query output scope): a null result is an invalid address, not a successful
    // query that silently leaves the caller without status data.
    constexpr uint32_t kInvalidAddress = 0x80290002u;
    CHECK((uint32_t)fstat(handle, 0, 0, 0, 0, 0) == kInvalidAddress,
          "GetFlipStatus rejects a null output pointer");
    CHECK((uint32_t)res(handle, 0, 0, 0, 0, 0) == kInvalidAddress,
          "GetResolutionStatus rejects a null output pointer");
    CHECK((uint32_t)vbl(handle, 0, 0, 0, 0, 0) == kInvalidAddress,
          "GetVblankStatus rejects a null output pointer");
    CHECK((uint32_t)cap(handle, 0, 0, 0, 0, 0) == kInvalidAddress,
          "GetDeviceCapabilityInfo rejects a null output pointer");
    CHECK((uint32_t)outstat(handle, 0, 0, 0, 0, 0) == kInvalidAddress,
          "GetOutputStatus rejects a null output pointer");

    // PROSPER_HDR (the --hdr flag): default advertises SDR (capability 0, output mode 0); with the
    // env set, the BT2020/PQ capability bit and dynamic-range mode 2 — the DOLL-RE'd HDR branch
    // trigger (issue #82).
    {
        auto set_hdr = [](const char* value) {
#ifdef _WIN32
            _putenv_s("PROSPER_HDR", value ? value : "");
#else
            if (value) setenv("PROSPER_HDR", value, 1);
            else unsetenv("PROSPER_HDR");
#endif
        };
        uint64_t capability = 0xEEEEEEEEEEEEEEEEull;
        // #4031: query the actual NID on a fresh handle, before any buffer is registered. The
        // default advertised display has an HD resolution enum, independently of the HDR field.
        uint32_t status[4] = {0xEEEEEEEEu, 0xEEEEEEEEu, 0xEEEEEEEEu, 0xEEEEEEEEu};
        set_hdr(nullptr);
        CHECK(cap(handle, (uint64_t)(uintptr_t)&capability, 0, 0, 0, 0) == 0 && capability == 0,
              "default device capability advertises SDR (0)");
        CHECK(outstat(handle, (uint64_t)(uintptr_t)status, 0, 0, 0, 0) == 0 && status[1] == 0,
              "default output status advertises dynamic-range mode 0 (SDR)");
        CHECK(status[0] == 1,
              "GetOutputStatus reports HD1 for the default 1080p display before buffer registration");
        CHECK(status[2] == 0xEEEEEEEEu && status[3] == 0xEEEEEEEEu,
              "GetOutputStatus writes only the known eight-byte prefix");
        set_hdr("1");
        capability = 0xEEEEEEEEEEEEEEEEull; status[0] = status[1] = 0xEEEEEEEEu;
        CHECK(cap(handle, (uint64_t)(uintptr_t)&capability, 0, 0, 0, 0) == 0 && capability == 0x2,
              "PROSPER_HDR advertises the BT2020/PQ capability bit");
        CHECK(outstat(handle, (uint64_t)(uintptr_t)status, 0, 0, 0, 0) == 0 && status[1] == 2,
              "PROSPER_HDR advertises dynamic-range mode 2 (HDR)");
        CHECK(status[0] == 1 && status[2] == 0xEEEEEEEEu && status[3] == 0xEEEEEEEEu,
              "HDR preserves the selected resolution and the untouched status tail");
        set_hdr(nullptr);
    }

    // #394 F10 (handle scope): every handle-taking entrypoint must reject an unknown handle before
    // it mutates output, flip/present state, event registrations, or the display-buffer registry.
    constexpr uint32_t kInvalidHandle = 0x8029000bu;
    const uint64_t invalid_handle = handle + 0x10000;
    uint8_t invalid_output[0x80]; memset(invalid_output, 0xEE, sizeof invalid_output);
    uintptr_t invalid_label_address = UINTPTR_MAX;
    const uint64_t invalid_flip_count = prosper_vo_flip_count();
    const uint64_t invalid_present_count = gpu::present_count();
    CHECK((uint32_t)close(invalid_handle, 0, 0, 0, 0, 0) == kInvalidHandle,
          "Close rejects an unknown handle");
    CHECK((uint32_t)addflip(0, invalid_handle, 0, 0, 0, 0) == kInvalidHandle &&
              (uint32_t)addvblank(0, invalid_handle, 0, 0, 0, 0) == kInvalidHandle,
          "event registration rejects an unknown handle before touching an equeue");
    CHECK((uint32_t)labels(invalid_handle,
                           (uint64_t)(uintptr_t)&invalid_label_address, 0, 0, 0, 0) ==
              kInvalidHandle && invalid_label_address == UINTPTR_MAX,
          "GetBufferLabelAddress rejects an unknown handle without writing output");
    CHECK((uint32_t)setrate(invalid_handle, 1, 0, 0, 0, 0) == kInvalidHandle &&
              prosper_vo_flip_rate() == 0,
          "SetFlipRate rejects an unknown handle without changing rate state");
    CHECK((uint32_t)flip(invalid_handle, 0, 0, 0xBAD, 0, 0) == kInvalidHandle &&
              prosper_vo_flip_count() == invalid_flip_count &&
              gpu::present_count() == invalid_present_count,
          "SubmitFlip rejects an unknown handle before completion side effects");
    prosper_vo_flip_from_gpu((uint32_t)invalid_handle, 0, 0, 0xBAD);
    CHECK(prosper_vo_flip_count() == invalid_flip_count &&
              gpu::present_count() == invalid_present_count,
          "in-stream GPU flip ignores an unknown handle");
    CHECK((uint32_t)pending(invalid_handle, 0, 0, 0, 0, 0) == kInvalidHandle,
          "IsFlipPending rejects an unknown handle");
    CHECK((uint32_t)fstat(invalid_handle, (uint64_t)(uintptr_t)invalid_output,
                          0, 0, 0, 0) == kInvalidHandle &&
              (uint32_t)res(invalid_handle, (uint64_t)(uintptr_t)invalid_output,
                            0, 0, 0, 0) == kInvalidHandle &&
              (uint32_t)vbl(invalid_handle, (uint64_t)(uintptr_t)invalid_output,
                            0, 0, 0, 0) == kInvalidHandle &&
              (uint32_t)cap(invalid_handle, (uint64_t)(uintptr_t)invalid_output,
                            0, 0, 0, 0) == kInvalidHandle &&
              (uint32_t)outstat(invalid_handle, (uint64_t)(uintptr_t)invalid_output,
                                0, 0, 0, 0) == kInvalidHandle,
          "status queries reject an unknown handle");
    bool invalid_output_untouched = true;
    for (uint8_t byte: invalid_output) invalid_output_untouched &= byte == 0xEE;
    CHECK(invalid_output_untouched, "invalid-handle status queries leave output untouched");
    CHECK((uint32_t)issup(invalid_handle, 0xd000000a, 0, 0, 0, 0) == kInvalidHandle &&
              (uint32_t)cfg(invalid_handle, 1, 0, 0, 0, 0) == kInvalidHandle &&
              (uint32_t)margins(invalid_handle, 0, 0, 0, 0, 0) == kInvalidHandle,
          "output configuration entrypoints reject an unknown handle");
    CHECK((uint32_t)regb(invalid_handle, 0, 0, 1, 0, 0) == kInvalidHandle &&
              (uint32_t)regb2(invalid_handle, 0, 0, 0, 1, 0) == kInvalidHandle &&
              (uint32_t)unreg(invalid_handle, 0, 0, 0, 0, 0) == kInvalidHandle,
          "buffer registration entrypoints reject an unknown handle before argument/state work");

    // #394 F7: the rate selector is per-port state rather than a success-returning no-op. All
    // documented rates are accepted; invalid values leave the last valid selection unchanged.
    CHECK(prosper_vo_flip_rate() == 0, "flip rate defaults to 60 Hz");
    CHECK(setrate(handle, 1, 0, 0, 0, 0) == 0 && prosper_vo_flip_rate() == 1,
          "SetFlipRate stores the 30 Hz selector");
    CHECK(setrate(handle, 2, 0, 0, 0, 0) == 0 && prosper_vo_flip_rate() == 2,
          "SetFlipRate stores the 20 Hz selector");
    CHECK((uint32_t)setrate(handle, (uint64_t)(int64_t)-1, 0, 0, 0, 0) == 0x80290001u &&
              prosper_vo_flip_rate() == 2,
          "SetFlipRate rejects -1 without changing the selected rate");
    CHECK((uint32_t)setrate(handle, 3, 0, 0, 0, 0) == 0x80290001u &&
              prosper_vo_flip_rate() == 2,
          "SetFlipRate rejects values above 2 without changing the selected rate");
    CHECK(setrate(handle, 0, 0, 0, 0, 0) == 0 && prosper_vo_flip_rate() == 0,
          "SetFlipRate restores the 60 Hz selector");

    // #394 F4: the query must initialize its output with stable, guest-writable storage for all
    // 16 buffer labels. A missing handler returned success without touching this pointer.
    uintptr_t label_address = UINTPTR_MAX;
    CHECK((uint32_t)labels(handle, 0, 0, 0, 0, 0) == 0x80290002u,
          "GetBufferLabelAddress rejects a null output pointer");
    CHECK(labels(handle, (uint64_t)(uintptr_t)&label_address, 0, 0, 0, 0) == 16 &&
              label_address != 0 && label_address != UINTPTR_MAX,
          "GetBufferLabelAddress returns 16 initialized labels");
    auto* buffer_labels = (uint64_t*)label_address;
    uintptr_t second_label_address = 0;
    CHECK(labels(handle, (uint64_t)(uintptr_t)&second_label_address, 0, 0, 0, 0) == 16 &&
              second_label_address == label_address,
          "GetBufferLabelAddress returns stable storage");

    // #394 F3: before any completed flip, -1 is the ABI's "none yet" sentinel for both the argument
    // and current buffer. Zero is valid and used to make a frame pacer advance prematurely.
    uint8_t initial_fs[0x48]; memset(initial_fs, 0xEE, sizeof initial_fs);
    CHECK(fstat(handle, (uint64_t)(uintptr_t)initial_fs, 0, 0, 0, 0) == 0,
          "initial GetFlipStatus succeeds");
    CHECK(*(uint64_t*)(initial_fs + 0x00) == 0 &&
          *(uint64_t*)(initial_fs + 0x08) == 0 &&
          *(uint64_t*)(initial_fs + 0x10) == 0 &&
          *(int64_t*)(initial_fs + 0x18) == -1 &&
          *(uint64_t*)(initial_fs + 0x20) == 0 &&
          *(uint64_t*)(initial_fs + 0x28) == 0 &&
          *(int32_t*)(initial_fs + 0x30) == 0 &&
          *(int32_t*)(initial_fs + 0x34) == 0 &&
          *(int32_t*)(initial_fs + 0x38) == -1,
          "initial flip status reports empty timing/queues and -1 argument/buffer sentinels");
    bool initial_tail_untouched = true;
    for (size_t i = 0x40; i < sizeof initial_fs; ++i)
        initial_tail_untouched &= initial_fs[i] == 0xEE;
    CHECK(initial_tail_untouched, "GetFlipStatus writes exactly its 0x40-byte ABI struct");

    // #394 F10 (SubmitFlip index scope): reject values outside -1..15 before any completion
    // bookkeeping. An invalid call must not advance either VideoOut status or present state.
    const uint64_t initial_present_count = gpu::present_count();
    CHECK((uint32_t)flip(handle, (uint64_t)(int64_t)-2, 0, 0xBAD, 0, 0) == 0x8029000au,
          "SubmitFlip rejects an index below the -1 special slot");
    CHECK((uint32_t)flip(handle, 16, 0, 0xBAD, 0, 0) == 0x8029000au,
          "SubmitFlip rejects an index above slot 15");
    CHECK(prosper_vo_flip_count() == 0 && gpu::present_count() == initial_present_count,
          "rejected flips do not advance status or present state");

    // Resolution: real 1080p @ 59.94Hz (refresh enum 3), not zeroed. The ABI struct is 0x30
    // bytes: flags/reserved0 at 0x1c and reserved1[3] at 0x20 must not retain caller garbage.
    uint8_t rs[0x38]; memset(rs, 0xEE, sizeof rs);
    res(handle, (uint64_t)(uintptr_t)rs, 0, 0, 0, 0);
    CHECK(*(uint32_t*)(rs + 0x00) == 1920 && *(uint32_t*)(rs + 0x04) == 1080, "resolution 1920x1080 (full)");
    CHECK(*(uint32_t*)(rs + 0x08) == 1920 && *(uint32_t*)(rs + 0x0c) == 1080, "resolution 1920x1080 (pane)");
    CHECK(*(uint64_t*)(rs + 0x10) == 3, "refresh rate = 59.94Hz (enum 3)");
    bool resolution_reserved_zero = true;
    for (size_t i = 0x1c; i < 0x30; ++i) resolution_reserved_zero &= rs[i] == 0;
    CHECK(resolution_reserved_zero, "resolution flags and reserved tail are initialized");
    bool resolution_canary_untouched = true;
    for (size_t i = 0x30; i < sizeof rs; ++i) resolution_canary_untouched &= rs[i] == 0xEE;
    CHECK(resolution_canary_untouched,
          "GetResolutionStatus writes exactly its 0x30-byte ABI struct");

    // Vblank counter advances with TIME (one tick per ~16.68 ms vblank period), not per poll —
    // the old ++-per-call behavior made every poll look like a fresh vblank (issue #82). Two
    // immediate calls land in the same period; a > one-period sleep must advance the count.
    uint8_t vb[0x28];
    vbl(handle, (uint64_t)(uintptr_t)vb, 0, 0, 0, 0); uint64_t c0 = *(uint64_t*)vb;
    CHECK(c0 > 0, "first vblank query reports a live non-zero counter");
    vbl(handle, (uint64_t)(uintptr_t)vb, 0, 0, 0, 0); uint64_t c1 = *(uint64_t*)vb;
    CHECK(c1 - c0 <= 1, "vblank counter does NOT tick per poll (immediate re-poll ~same period)");
    std::this_thread::sleep_for(std::chrono::milliseconds(40));   // > 2 vblank periods
    vbl(handle, (uint64_t)(uintptr_t)vb, 0, 0, 0, 0); uint64_t c2 = *(uint64_t*)vb;
    CHECK(c2 > c1, "vblank counter advances across a >1-period sleep");
    CHECK(*(uint64_t*)(vb + 0x08) > 0, "vblank processTime filled (Kyty layout @0x08)");

    // WaitVblank must BLOCK to the next ~16.68 ms boundary and land on the tick it waited for
    // (#1746). Unregistered it fell to the return-0 stub and came back instantly, turning a
    // title's `for(;;) WaitVblank(port)` display thread into a spin loop with no pacing.
    CHECK(waitvbl != nullptr, "sceVideoOutWaitVblank is registered (j6RaAUlaLv0)");
    if (waitvbl) {
        CHECK((uint32_t)waitvbl(invalid_handle, 0, 0, 0, 0, 0) == kInvalidHandle,
              "WaitVblank rejects an invalid handle");
        // #1765: the wait PRIMITIVE, asserted before and after so the report tracks real use.
        // "none" here proves the accessor is not a compiled-in constant that would satisfy the
        // post-wait arm no matter what the sleeper did.
        CHECK(strcmp(host::sleep_backend_name(), "none") == 0,
              "no vblank wait has been performed yet on this thread");

        // Five waits must consume at least four full vblank periods of real time. A stub that
        // returns immediately finishes in microseconds and fails this outright.
        vbl(handle, (uint64_t)(uintptr_t)vb, 0, 0, 0, 0);
        const uint64_t wait_c0 = *(uint64_t*)vb;
        const auto wait_t0 = std::chrono::steady_clock::now();
        bool wait_ok = true;
        for (int i = 0; i < 5; ++i) wait_ok &= waitvbl(handle, 0, 0, 0, 0, 0) == 0;
        const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - wait_t0).count();
        vbl(handle, (uint64_t)(uintptr_t)vb, 0, 0, 0, 0);
        const uint64_t wait_c1 = *(uint64_t*)vb;
        CHECK(wait_ok, "WaitVblank returns 0 on a live handle");
        CHECK(elapsed_us >= 4 * 16683,
              "five WaitVblank calls block for at least four vblank periods");
        CHECK(wait_c1 >= wait_c0 + 4,
              "WaitVblank advances GetVblankStatus's counter by one tick per wait");
        // Reported, deliberately NOT asserted. The upper half of this measurement is what #1765 is
        // about, and a wall-clock ceiling is exactly the assertion this file has already been burned
        // by twice: #1770's minimum-residue sampler wrapped after long overshoots and #1793 found
        // its replacement's admission rule invalid, both because host scheduling is in the number.
        // A machine running several builds at once will overshoot five 16.68 ms waits by more than
        // any threshold that could still catch a 2x pacing regression. So the ceiling is asserted
        // deterministically further down, and the mechanism -- which is not a statistic -- here.
        // Reported in PERIODS, not ms/wait: the first of the five starts at an arbitrary phase, so
        // the healthy total is 4..5 periods and a per-wait mean reads misleadingly below one.
        // ~15.6 ms Sleep quantization would put this near 9.2.
        printf("  [note] five WaitVblank calls took %lld us = %.2f vblank periods "
               "(healthy 4..5), backend '%s'\n",
               (long long)elapsed_us, (double)elapsed_us * 1000.0 / 16683350.0,
               host::sleep_backend_name());

        // The mechanism. On Windows std::this_thread::sleep_until compiles to a single ::Sleep(ms),
        // whose resolution is the process timer period -- ~15.6 ms by default, measured on a Windows
        // host in test_win_exception_delivery.cpp -- so a 16.68 ms wait could only complete on the
        // second tick, ~31 ms, pacing a title's display thread at ~32 Hz. This arm goes red exactly
        // when that quantizing path is back in force, which a lower bound on elapsed time cannot
        // see: oversleeping by 2x passes every assertion above.
#ifdef _WIN32
        CHECK(strcmp(host::sleep_backend_name(), "win32-high-resolution-timer") == 0,
              "WaitVblank waited on a high-resolution timer, not ::Sleep's ~15.6 ms tick");
#else
        CHECK(strcmp(host::sleep_backend_name(), "posix-sleep-until") == 0,
              "WaitVblank waited on sleep_until (glibc: a nanosleep loop honouring the deadline)");
#endif

        // PHASE, which the counter assertion above does NOT test. A WaitVblank with its own epoch
        // shifted half a period — same period, different phase — advances the counter by exactly
        // the same amount and passes everything above, and phase is the entire content of the
        // "shared timebase" claim: a game that waits and then reads must land ON the tick it
        // waited for, not between two.
        //
        // This must not depend on host scheduling. #1770's minimum-residue sampler wrapped after
        // long overshoots; #1793 found that its replacement's admission rule was also invalid. A
        // wait between consecutive late wakes takes approximately
        //
        //     period - previous_lateness + current_lateness
        //
        // rather than `period + current_lateness`, so consistent Rosetta lateness cancels and an
        // out-of-phase sample is incorrectly admitted. Drive the real HLE calls with deterministic
        // time instead: WaitVblank's test sleeper advances the same clock GetVblankStatus reads.
        constexpr uint64_t kPeriodNs = 16683350ull;
        vbl(handle, (uint64_t)(uintptr_t)vb, 0, 0, 0, 0);
        const uint64_t live_tsc = *(uint64_t*)(vb + 0x10);
        const uint64_t live_process_ns = *(uint64_t*)(vb + 0x08) * 1000ull;
        constexpr uint64_t kStartPhaseNs = 3 * kPeriodNs / 4;
        const uint64_t advance_ns =
            (kStartPhaseNs + kPeriodNs - live_process_ns % kPeriodNs) % kPeriodNs;
        const uint64_t fake_start_ns = live_tsc + advance_ns;
        prosper_vo_set_vblank_now_for_test(fake_start_ns);

        vbl(handle, (uint64_t)(uintptr_t)vb, 0, 0, 0, 0);
        const uint64_t fake_c0 = *(uint64_t*)vb;
        CHECK(*(uint64_t*)(vb + 0x10) == fake_start_ns,
              "WaitVblank PHASE test clock is active through GetVblankStatus");
        CHECK(waitvbl(handle, 0, 0, 0, 0, 0) == 0,
              "WaitVblank accepts a live handle under deterministic time");
        vbl(handle, (uint64_t)(uintptr_t)vb, 0, 0, 0, 0);
        const uint64_t fake_end_ns = *(uint64_t*)(vb + 0x10);
        CHECK(fake_end_ns > fake_start_ns && fake_end_ns <= fake_start_ns + kPeriodNs &&
                  *(uint64_t*)vb == fake_c0 + 1,
              "WaitVblank advances deterministic time to exactly the next status tick");

        const uint64_t phase_ns = (*(uint64_t*)(vb + 0x08) * 1000ull) % kPeriodNs;
        const uint64_t phase_distance_ns =
            phase_ns < kPeriodNs - phase_ns ? phase_ns : kPeriodNs - phase_ns;
        // processTime is reported in whole microseconds, so an exact boundary can reconstruct up
        // to 999 ns below zero. Circular distance keeps that ABI quantisation from looking like a
        // nearly-full-period phase error. A half-period private epoch remains ~8.34 ms away.
        CHECK(phase_distance_ns < 1000,
              "WaitVblank shares GetVblankStatus's PHASE, not just its period "
              "(wakes land on a boundary of the same grid)");

        // The UPPER bound #1765 asks for, taken where it costs nothing to be exact. Every arm on
        // the live clock above is one-sided, and a one-sided assertion cannot tell "paced at 59.94
        // Hz" from "paced at half that" -- the second is longer, and longer passes a lower bound.
        // Deterministic time removes the host scheduler from the measurement entirely, so the
        // ceiling can be the exact value rather than a tolerance somebody has to tune: the previous
        // wait landed ON a boundary, so N further waits must advance the clock by EXACTLY N periods
        // and the status counter by EXACTLY N. This does not see the host sleep quantization -- no
        // deterministic arm can, which is why the backend arm above exists -- but it does pin
        // prosper's own boundary arithmetic from both sides.
        constexpr int kRepeatedWaits = 5;
        const uint64_t repeat_start_ns = fake_end_ns;
        const uint64_t repeat_c0 = *(uint64_t*)vb;
        bool repeat_ok = true;
        for (int i = 0; i < kRepeatedWaits; ++i)
            repeat_ok &= waitvbl(handle, 0, 0, 0, 0, 0) == 0;
        vbl(handle, (uint64_t)(uintptr_t)vb, 0, 0, 0, 0);
        CHECK(repeat_ok && *(uint64_t*)(vb + 0x10) ==
                  repeat_start_ns + (uint64_t)kRepeatedWaits * kPeriodNs &&
                  *(uint64_t*)vb == repeat_c0 + kRepeatedWaits,
              "consecutive WaitVblanks from a boundary advance by exactly one period each, "
              "neither short nor double");

        prosper_vo_set_vblank_now_for_test(0);
    }

    // Device capability: plain SDR display (capability 0).
    uint64_t dc = 0xDEAD;
    cap(handle, (uint64_t)(uintptr_t)&dc, 0, 0, 0, 0);
    CHECK(dc == 0, "device capability = 0 (SDR)");

    // The advertised display is no 8K one, whatever else it supports.
    CHECK(issup(handle, 1, 0, 0, 0, 0) == 1, "IsOutputSupported returns 1 for the default mode");
    CHECK(issup(handle, 0xd000000a, 0, 0, 0, 0) == 0, "the 8K output mode is not supported");

    // #394 F2: the legacy setter is an output function, not a success-returning no-op. It fills
    // the seven public fields, zeros option/reserved storage, and writes exactly 0x28 bytes.
    uint8_t legacy_attr[0x30]; memset(legacy_attr, 0xEE, sizeof legacy_attr);
    auto setba7 = reinterpret_cast<Hle7Fn>(setba);
    setba7((uint64_t)(uintptr_t)legacy_attr, 0x80002200u, 1, 2, 1280, 720, 1344);
    CHECK(*(uint32_t*)(legacy_attr + 0x00) == 0x80002200u &&
          *(uint32_t*)(legacy_attr + 0x04) == 1 &&
          *(uint32_t*)(legacy_attr + 0x08) == 2,
          "legacy attribute format, tiling, and aspect set");
    CHECK(*(uint32_t*)(legacy_attr + 0x0c) == 1280 &&
          *(uint32_t*)(legacy_attr + 0x10) == 720 &&
          *(uint32_t*)(legacy_attr + 0x14) == 1344,
          "legacy attribute dimensions and pitch set");
    bool legacy_reserved_zero = true;
    for (size_t i = 0x18; i < 0x28; ++i) legacy_reserved_zero &= legacy_attr[i] == 0;
    CHECK(legacy_reserved_zero, "legacy attribute option and reserved fields initialized");
    bool legacy_canary_untouched = true;
    for (size_t i = 0x28; i < sizeof legacy_attr; ++i)
        legacy_canary_untouched &= legacy_attr[i] == 0xEE;
    CHECK(legacy_canary_untouched,
          "SetBufferAttribute writes exactly its 0x28-byte ABI struct");

    // #394 F1: legacy registration consumes a flat address array, assigns the lowest free group,
    // and records its non-zero slot range using the Gen4 attribute layout.
    uint8_t legacy_fb2[16], legacy_fb3[16];
    const void* legacy_buffers[2] = {legacy_fb2, legacy_fb3};
    CHECK((uint32_t)regb(handle, 15, (uint64_t)(uintptr_t)legacy_buffers, 2,
                         (uint64_t)(uintptr_t)legacy_attr, 0) == 0x80290001u,
          "legacy RegisterBuffers rejects a range past slot 15");
    buffer_labels[2] = 0xAAAA;
    buffer_labels[3] = 0xBBBB;
    uint64_t legacy_group = regb(handle, 2, (uint64_t)(uintptr_t)legacy_buffers, 2,
                                 (uint64_t)(uintptr_t)legacy_attr, 0);
    CHECK(legacy_group == 0, "legacy RegisterBuffers returns the lowest free attribute group");
    CHECK(prosper_vo_buffer_count() == 4 &&
          prosper_vo_buffer_addr(2) == (uint64_t)(uintptr_t)legacy_fb2 &&
          prosper_vo_buffer_addr(3) == (uint64_t)(uintptr_t)legacy_fb3,
          "legacy RegisterBuffers records the flat framebuffer array at the requested slots");
    CHECK(buffer_labels[2] == 0 && buffer_labels[3] == 0,
          "legacy RegisterBuffers resets labels for its registered slots");
    CHECK(prosper_vo_display_width() == 1280 && prosper_vo_display_height() == 720 &&
          prosper_vo_display_format() == 0x80002200u,
          "legacy RegisterBuffers records Gen4 surface geometry and format");
    CHECK((uint32_t)regb(handle, 3, (uint64_t)(uintptr_t)legacy_buffers, 2,
                         (uint64_t)(uintptr_t)legacy_attr, 0) == 0x80290010u,
          "legacy RegisterBuffers rejects an overlapping slot range");
    CHECK(unreg(handle, legacy_group, 0, 0, 0, 0) == 0 &&
          prosper_vo_buffer_count() == 0 && prosper_vo_display_width() == 0,
          "legacy buffer group unregisters cleanly before Gen5 registration");

    // SetBufferAttribute2 fills exactly the 0x50-byte Gen5 attribute, including the two stack args.
    uint8_t attr[0x58]; memset(attr, 0xEE, sizeof attr);
    uint64_t fmt = 0x8000000000000000ull;   // the PS5 format the game requests (A8R8G8B8 sRGB)
    constexpr uint64_t option = 0x1122334455667788ull;
    constexpr uint32_t dcc_control = 0xa1b2c3d4u;
    constexpr uint64_t dcc_clear = 0x8877665544332211ull;
    setba2((uint64_t)(uintptr_t)attr, fmt, 0 /*tiling*/, 1920, 1080, option,
           dcc_control, dcc_clear);
    CHECK(*(uint32_t*)(attr + 0x0c) == 1920 && *(uint32_t*)(attr + 0x10) == 1080, "attribute width/height set");
    CHECK(*(uint64_t*)(attr + 0x20) == fmt, "attribute pixel_format set");
    CHECK(*(uint32_t*)(attr + 0x04) == 0, "attribute tiling_mode set");
    CHECK(*(uint32_t*)(attr + 0x14) == 0 && *(uint64_t*)(attr + 0x18) == option,
          "attribute pitch and option set");
    CHECK(*(uint64_t*)(attr + 0x28) == dcc_clear &&
          *(uint32_t*)(attr + 0x30) == dcc_control,
          "attribute DCC clear color and control set from stack arguments");
    bool attr_reserved_zero = true;
    for (size_t i = 0x34; i < 0x50; ++i) attr_reserved_zero &= attr[i] == 0;
    CHECK(attr_reserved_zero, "attribute pad and reserved fields initialized");
    bool attr_canary_untouched = true;
    for (size_t i = 0x50; i < sizeof attr; ++i) attr_canary_untouched &= attr[i] == 0xEE;
    CHECK(attr_canary_untouched, "SetBufferAttribute2 writes exactly its 0x50-byte ABI struct");

    // ConfigureOutput accepts the (single advertised) mode.
    CHECK(cfg(handle, 1, 0, 0, 0, 0) == 0, "ConfigureOutput accepted");

    // RegisterBuffers2: triple-buffered surface. buffers = array of VideoOutBuffers {data, ...}.
    struct VOB { const void* data; const void* metadata; const void* reserved[2]; };
    uint8_t fb0[16], fb1[16], fb2[16];
    VOB buffers[3] = { {fb0,0,{0,0}}, {fb1,0,{0,0}}, {fb2,0,{0,0}} };
    buffer_labels[0] = 0x1111;
    buffer_labels[1] = 0x2222;
    buffer_labels[2] = 0x3333;
    uint64_t rc = regb2(handle, 0 /*set*/, 0 /*start*/, (uint64_t)(uintptr_t)buffers, 3, (uint64_t)(uintptr_t)attr);
    CHECK(rc == 0, "RegisterBuffers2 accepted 3 buffers");
    CHECK(buffer_labels[0] == 0 && buffer_labels[1] == 0 && buffer_labels[2] == 0,
          "RegisterBuffers2 resets labels for its registered slots");

    // Swapchain scaffolding recorded the surface.
    CHECK(prosper_vo_buffer_count() == 3, "registry recorded 3 display buffers");
    CHECK(prosper_vo_display_width() == 1920 && prosper_vo_display_height() == 1080, "registry recorded 1080p surface");
    CHECK(prosper_vo_display_format() == fmt, "registry recorded the pixel format");
    CHECK(prosper_vo_buffer_addr(0) == (uint64_t)(uintptr_t)fb0 &&
          prosper_vo_buffer_addr(2) == (uint64_t)(uintptr_t)fb2, "registry recorded each framebuffer address");

    // #4275: SubmitChangeBufferAttribute2 re-describes an EXISTING set's buffers. Unregistered, it
    // answered SCE_OK and applied nothing. Hollow Knight: Silksong re-submits set 0's attribute.
    {
        auto change = Hle::lookup("HuViW4HnrOw");   // SubmitChangeBufferAttribute2
        CHECK(change != nullptr, "sceVideoOutSubmitChangeBufferAttribute2 is registered");
        if (change) {
            uint8_t changed[0x50];
            memcpy(changed, attr, sizeof changed);
            const uint64_t other_fmt = fmt ^ 0x1ull;
            memcpy(changed + 0x20, &other_fmt, sizeof other_fmt);
            CHECK(change(handle, 0, (uint64_t)(uintptr_t)changed, 0, 0, 0) == 0,
                  "a format change for a registered set is accepted");
            CHECK(prosper_vo_display_format() == other_fmt,
                  "the display's pixel format follows the submitted attribute");
            CHECK(change(handle, 0, (uint64_t)(uintptr_t)attr, 0, 0, 0) == 0 &&
                      prosper_vo_display_format() == fmt,
                  "re-submitting the registered attribute restores it");
            uint8_t resized[0x50];
            memcpy(resized, attr, sizeof resized);
            const uint32_t other_width = 1280;
            memcpy(resized + 0x0c, &other_width, sizeof other_width);
            CHECK((uint32_t)change(handle, 0, (uint64_t)(uintptr_t)resized, 0, 0, 0) == 0x80290001u &&
                      prosper_vo_display_width() == 1920,
                  "a geometry change is refused and leaves the registration intact");
            CHECK((uint32_t)change(handle, 2, (uint64_t)(uintptr_t)attr, 0, 0, 0) == 0x8029000au,
                  "an unregistered set is refused");
            CHECK((uint32_t)change(handle, 4, (uint64_t)(uintptr_t)attr, 0, 0, 0) == 0x8029000au,
                  "a set outside 0..3 is refused");
            CHECK((uint32_t)change(handle, 0, 0, 0, 0, 0) == kInvalidAddress,
                  "a null attribute is refused");
        }
    }

    // A set identifier owns one registration until it is unregistered. Rejecting the duplicate
    // must happen before any slot is changed, even when the proposed range itself is free.
    uint8_t fb4a[16], fb5a[16];
    VOB candidate_buffers[2] = { {fb4a,0,{0,0}}, {fb5a,0,{0,0}} };
    rc = regb2(handle, 0 /*duplicate set*/, 4 /*free start*/,
               (uint64_t)(uintptr_t)candidate_buffers, 2, (uint64_t)(uintptr_t)attr);
    CHECK((uint32_t)rc == 0x8029000au,
          "RegisterBuffers2 rejects a duplicate active set identifier");

    // A different set may not claim any slot already owned by set 0. The whole range is validated
    // before mutation, so this failure cannot replace either overlapping address or reserve set 1.
    rc = regb2(handle, 1 /*new set*/, 1 /*occupied start*/,
               (uint64_t)(uintptr_t)candidate_buffers, 2, (uint64_t)(uintptr_t)attr);
    CHECK((uint32_t)rc == 0x80290010u,
          "RegisterBuffers2 rejects slots owned by another active set");
    CHECK(prosper_vo_buffer_count() == 3 &&
          prosper_vo_buffer_addr(0) == (uint64_t)(uintptr_t)fb0 &&
          prosper_vo_buffer_addr(1) == (uint64_t)(uintptr_t)fb1 &&
          prosper_vo_buffer_addr(2) == (uint64_t)(uintptr_t)fb2,
          "failed registrations leave all existing slots unchanged");

    uint8_t fs[0x40]; memset(fs, 0xEE, sizeof fs);
    buffer_labels[2] = 1;
    CHECK(flip(handle, 2 /*buffer*/, 0 /*mode*/, 0x12345678 /*flipArg*/, 0, 0) == 0,
          "SubmitFlip accepted buffer 2");
    CHECK(buffer_labels[2] == 1,
          "first completed flip retains the current buffer label");
    fstat(handle, (uint64_t)(uintptr_t)fs, 0, 0, 0, 0);
    CHECK(*(uint64_t*)(fs + 0x00) == 1, "flip status count increments");
    CHECK(*(uint64_t*)(fs + 0x10) > 0 &&
              *(uint64_t*)(fs + 0x08) == *(uint64_t*)(fs + 0x10) / 1000,
          "flip status reports processTime and tsc on the shared guest clock");
    CHECK(*(int64_t*) (fs + 0x18) == 0x12345678, "flip status reports the submitted flipArg");
    CHECK(*(uint64_t*)(fs + 0x20) == *(uint64_t*)(fs + 0x10),
          "synchronous flip reports one submit/completion timestamp");
    CHECK(*(uint64_t*)(fs + 0x28) == 0 && *(int32_t*)(fs + 0x30) == 0 &&
              *(int32_t*)(fs + 0x34) == 0,
          "synchronous flip reports zero reserved and pending-queue fields");
    CHECK(*(int32_t*) (fs + 0x38) == 2, "flip status reports the submitted currentBuffer");
    VideoOutBufferSnapshot selected_front;
    const uint64_t first_flip_token = prosper_vo_flip_count();
    CHECK(videoout_front_snapshot(selected_front) &&
              selected_front.address == (uint64_t)(uintptr_t)fb2 &&
              selected_front.source_flip_seq == first_flip_token,
          "selected front holds its exact HLE flip token with its buffer address");
    CHECK(videoout_same_front_identity(selected_front, selected_front),
          "a current selected-front snapshot preserves its own exact identity");
    VideoOutBufferSnapshot stale_identity = selected_front;
    ++stale_identity.generation;
    CHECK(!videoout_same_front_identity(stale_identity, selected_front),
          "same slot and address after re-registration cannot retain old lineage");
    stale_identity = selected_front;
    ++stale_identity.source_flip_seq;
    CHECK(!videoout_same_front_identity(stale_identity, selected_front),
          "an interleaved later flip cannot inherit the earlier front's lineage");
    stale_identity = selected_front;
    ++stale_identity.address;
    CHECK(!videoout_same_front_identity(stale_identity, selected_front),
          "same flip token paired with a different address cannot certify source pixels");
    VideoOutBufferSnapshot refused_front;
    CHECK(!videoout_select_buffer(-1, refused_front, first_flip_token + 1000) &&
              videoout_front_snapshot(refused_front) &&
              refused_front.source_flip_seq == first_flip_token,
          "a refused front selection never labels the retained buffer with a newer flip");
    VideoOutBufferSnapshot reordered_front;
    CHECK(videoout_select_buffer(0, reordered_front, first_flip_token + 1000) &&
              videoout_front_snapshot(reordered_front) &&
              reordered_front.address == (uint64_t)(uintptr_t)fb0 &&
              reordered_front.source_flip_seq == first_flip_token + 1000,
          "front identity follows the selected buffer rather than the global flip count");
    CHECK(videoout_select_buffer(2, reordered_front, first_flip_token),
          "the original front identity can be restored for later VideoOut checks");

    // Range validation: out-of-range buffer counts are rejected.
    CHECK(regb2(handle, 2, 0, (uint64_t)(uintptr_t)buffers, 99, (uint64_t)(uintptr_t)attr) != 0,
          "RegisterBuffers2 rejects an out-of-range buffer_num");

    CHECK((uint32_t)unreg(handle, 3 /*unregistered set*/, 0, 0, 0, 0) == 0x8029000au,
          "UnregisterBuffers rejects an absent set without changing registration");
    CHECK(prosper_vo_buffer_count() == 3 &&
              prosper_vo_buffer_addr(0) == (uint64_t)(uintptr_t)fb0,
          "failed unregistration preserves the active buffer set");
    // A second set at a non-zero start is valid. Give it different geometry so flips can prove the
    // present path takes dimensions from the selected buffer's owning set, not the latest global.
    uint8_t high_attr[0x50];
    memcpy(high_attr, attr, sizeof high_attr);
    *(uint32_t*)(high_attr + 0x0c) = 1280;
    *(uint32_t*)(high_attr + 0x10) = 720;
    uint8_t fb4[16], fb5[16];
    VOB high_buffers[2] = { {fb4,0,{0,0}}, {fb5,0,{0,0}} };
    uint64_t high_rc = regb2(handle, 1 /*set*/, 4 /*start*/,
                             (uint64_t)(uintptr_t)high_buffers, 2,
                             (uint64_t)(uintptr_t)high_attr);
    CHECK(high_rc == 0 && prosper_vo_buffer_count() == 6 &&
              prosper_vo_display_width() == 1280 && prosper_vo_display_height() == 720,
          "registry tracks two independently owned buffer sets");
    flip(handle, 2 /*set 0 buffer*/, 0, 0, 0, 0);
    CHECK(buffer_labels[2] == 0,
          "SubmitFlip releases the previously displayed buffer label");
    CHECK(gpu::present_width() == 1920 && gpu::present_height() == 1080,
          "present uses set 0 geometry when an older set's buffer is flipped");
    buffer_labels[2] = 1;
    buffer_labels[4] = 1;
    prosper_vo_flip_from_gpu(handle, 4 /*set 1 buffer*/, 0, 0);
    CHECK(buffer_labels[2] == 0 && buffer_labels[4] == 1,
          "GPU flip releases the previous label without overwriting the current label");
    CHECK(gpu::present_width() == 1280 && gpu::present_height() == 720,
          "present uses set 1 geometry when its buffer is flipped");
    CHECK(unreg(handle, 1 /*set*/, 0, 0, 0, 0) == 0 &&
              prosper_vo_buffer_count() == 3 &&
              prosper_vo_buffer_addr(0) == (uint64_t)(uintptr_t)fb0 &&
              prosper_vo_buffer_addr(2) == (uint64_t)(uintptr_t)fb2 &&
              prosper_vo_display_width() == 1920 && prosper_vo_display_height() == 1080,
          "unregistering one set restores the remaining set's range and geometry");
    CHECK(regb2(handle, 1 /*reused set*/, 4 /*reused start*/,
                (uint64_t)(uintptr_t)high_buffers, 2,
                (uint64_t)(uintptr_t)high_attr) == 0,
          "an unregistered buffer range can be registered again");
    buffer_labels[4] = 1;
    flip(handle, 4 /*new registration in reused slot*/, 0, 0, 0, 0);
    CHECK(buffer_labels[4] == 1,
          "first flip of a reused slot retains the new registration's current label");
    CHECK(unreg(handle, 1 /*reused set*/, 0, 0, 0, 0) == 0 &&
              buffer_labels[4] == 0,
          "unregistering a displayed slot retires its label identity");
    buffer_labels[2] = 1;
    flip(handle, 2 /*remaining set 0 buffer*/, 0, 0, 0, 0);
    CHECK(buffer_labels[2] == 1,
          "first flip after the previous slot is unregistered retains the current label");
    CHECK(gpu::present_width() == 1920 && gpu::present_height() == 1080,
          "present continues with the surviving set after unregister");
    CHECK(unreg(handle, 0 /*set*/, 0, 0, 0, 0) == 0 &&
              prosper_vo_buffer_count() == 0 && prosper_vo_buffer_addr(0) == 0 &&
              prosper_vo_display_width() == 0 && prosper_vo_display_height() == 0,
          "unregistering the remaining set clears the registry and geometry");

    // ---- The flipped buffer read as an IMAGE, not as bytes (#1968) --------------------------------
    // A registered scanout carries its own tiling mode, and until this was honoured every consumer
    // that treated the read as pixels got a swizzled surface: Sonic Frontiers' guest-composited
    // frames reached prosper as horizontal-band noise rather than as the frames they are. The
    // round trip below is the contract — tile a known image into guest memory exactly as the GPU
    // would, flip it, and require the present layer to hand back the original linear image.
    {
        constexpr uint32_t kW = 256, kH = 128;   // one whole SW_64KB_R_X block row: footprint == W*H*4
        std::vector<uint8_t> reference(static_cast<size_t>(kW) * kH * 4);
        for (size_t i = 0; i < reference.size(); i += 4) {
            const size_t texel = i / 4;
            reference[i + 0] = (uint8_t)(texel & 0xff);
            reference[i + 1] = (uint8_t)((texel >> 8) & 0xff);
            reference[i + 2] = (uint8_t)(texel * 7u);
            reference[i + 3] = 0xff;
        }
        // `fmt` is the Gen5 format, BGRA in guest memory: the image a reader presents is the
        // guest's bytes with bytes 0 and 2 of every texel exchanged (#4686).
        std::vector<uint8_t> presented = reference;
        videoout_guest_bytes_to_rgba(presented, videoout_component_order(fmt));
        CHECK(videoout_component_order(fmt) == VideoOutComponentOrder::Bgra8 &&
                  presented != reference,
              "the Gen5 display format is read as BGRA, so the presented image differs from the "
              "bytes");
        const uint32_t tiled_mode = gpu::videoout_scanout_tile_mode(0 /*TILE*/, 4);
        CHECK(tiled_mode == (uint32_t)gpu::TileMode::Sw64KbRX,
              "a TILE-mode 32-bpp scanout is the SW_64KB_R_X render-target swizzle");
        CHECK(gpu::videoout_scanout_tile_mode(1 /*LINEAR*/, 4) == (uint32_t)gpu::TileMode::Linear &&
                  gpu::videoout_scanout_tile_mode(0, 8) == (uint32_t)gpu::TileMode::Linear &&
                  gpu::videoout_scanout_tile_mode(7 /*unknown*/, 4) == (uint32_t)gpu::TileMode::Linear,
              "LINEAR, non-32-bpp and unrecognized VideoOut tiling modes stay a straight copy");
        const size_t tiled_bytes = gpu::tiled_surface_bytes(kW, kH, tiled_mode, 0, 4);
        CHECK(tiled_bytes == reference.size(),
              "the chosen extent has no block padding, so the round trip is exact");

        std::vector<uint8_t> tiled_fb(tiled_bytes, 0);
        gpu::tile_surface(tiled_fb.data(), reference.data(), kW, kH, tiled_mode, 0, 4);
        CHECK(tiled_fb != reference, "the tiled framebuffer really is swizzled, not a copy");
        const std::vector<uint8_t> tiled_at_registration = tiled_fb;

        uint8_t tiled_attr[0x50];
        setba2((uint64_t)(uintptr_t)tiled_attr, fmt, 0 /*TILE*/, kW, kH, option, 0, 0);
        VOB tiled_buffers[1] = { {tiled_fb.data(), 0, {0, 0}} };
        CHECK(regb2(handle, 0, 0, (uint64_t)(uintptr_t)tiled_buffers, 1,
                    (uint64_t)(uintptr_t)tiled_attr) == 0,
              "registered a TILE-mode scanout");
        CHECK(flip(handle, 0, 0, 0, 0, 0) == 0, "flipped the TILE-mode scanout");

        gpu::PresentSnapshot snapshot;
        const bool got = gpu::present_snapshot(snapshot);
        CHECK(got && snapshot.source == gpu::PresentSource::RawScanout,
              "with no rendered frame the present layer reads the guest scanout");
        CHECK(got && snapshot.width == kW && snapshot.height == kH &&
                  snapshot.rgba.size() == reference.size(),
              "the guest scanout read is the registered extent, linear");
        CHECK(got && snapshot.rgba == presented,
              "a TILE-mode scanout is de-swizzled into the image the guest composited");

        // ---- guest authorship (#2044, review finding B2) -----------------------------------------
        // The precondition for publishing a flipped buffer as a present source. The buffer here is
        // full of non-zero bytes and has NOT been written since it was registered, so the predicate
        // that reverted the first attempt — "not all bytes are zero" — would call this authored.
        VideoOutLinearRead read;
        using prosper::diagnostics::Transfer;
        const uint64_t detile_before = prosper::diagnostics::transfer_bytes(Transfer::Detile);
        const uint64_t scanout_before = prosper::diagnostics::transfer_bytes(Transfer::GuestScanout);
        const uint64_t scanout_calls_before =
            prosper::diagnostics::transfer_calls(Transfer::GuestScanout);
        CHECK(videoout_read_front_linear(read) && read.pixels == presented,
              "the image reader returns the same de-swizzled frame as the present snapshot");
        // #3891: the scanout read is its own host-copy site. Both of its copies -- out of guest
        // memory, then the de-swizzle -- are charged to guest-scanout and NONE to detile, so a
        // host-copy alarm on the CPU present fallback names the present path.
        // #4686 N3: the Gen5 format's R/B conversion is a third full pass, charged to the same site.
        CHECK(prosper::diagnostics::transfer_bytes(Transfer::GuestScanout) - scanout_before ==
                      3 * reference.size() &&
                  prosper::diagnostics::transfer_calls(Transfer::GuestScanout) -
                          scanout_calls_before == 3,
              "a TILE-mode BGRA scanout read charges its read, de-swizzle and conversion to "
              "guest-scanout");
        CHECK(prosper::diagnostics::transfer_bytes(Transfer::Detile) == detile_before,
              "...and nothing to detile, although the de-swizzle goes through detile_surface");
        CHECK(!read.guest_authored,
              "a registered-but-unwritten buffer is NOT authored, however non-zero its bytes are");

        // The guest composites into it. Anything that changes the surface counts; this writes the
        // whole thing, which is what a real composite does.
        for (size_t i = 0; i < tiled_fb.size(); ++i) tiled_fb[i] = (uint8_t)(tiled_fb[i] ^ 0x5a);
        CHECK(videoout_read_front_linear(read) && read.guest_authored,
              "a buffer whose contents changed after registration is authored");
        // Sticky: authorship already demonstrated is not lost by a later frame that happens to match
        // the registration baseline — otherwise a title returning to its opening image would flicker.
        tiled_fb = tiled_at_registration;
        CHECK(videoout_read_front_linear(read) && read.guest_authored,
              "authorship is sticky across a frame that coincidentally matches the baseline");

        // Bendy's case (PPSA27616), stated exactly: the SAME memory, still holding a real frame, is
        // re-registered. Authorship is evidence about one registration, so the new one starts with
        // none and the branch declines — where "not all bytes are zero" would publish stale bytes.
        CHECK(unreg(handle, 0, 0, 0, 0, 0) == 0, "unregistered the TILE-mode scanout");
        CHECK(regb2(handle, 0, 0, (uint64_t)(uintptr_t)tiled_buffers, 1,
                    (uint64_t)(uintptr_t)tiled_attr) == 0 && flip(handle, 0, 0, 0, 0, 0) == 0,
              "re-registered the same memory, still holding the previous frame");
        CHECK(videoout_read_front_linear(read) && !read.guest_authored,
              "re-registering over reused memory does NOT inherit the previous authorship");
        CHECK(read.pixels == presented,
              "...and the frame is still read correctly; only the authorship claim is withheld");

        // The raw byte primitive stays raw: a diagnostic that dumps guest memory must keep seeing
        // exactly what is there, so only the image reader de-swizzles.
        std::vector<uint8_t> raw;
        VideoOutBufferSnapshot raw_meta;
        CHECK(videoout_copy_front_buffer(raw, raw_meta) && raw == tiled_fb,
              "videoout_copy_front_buffer still returns the untouched guest bytes");
        CHECK(unreg(handle, 0, 0, 0, 0, 0) == 0, "unregistered the reused-memory scanout");

        // LINEAR keeps the historical straight copy end to end.
        uint8_t linear_attr[0x50];
        setba2((uint64_t)(uintptr_t)linear_attr, fmt, 1 /*LINEAR*/, kW, kH, option, 0, 0);
        VOB linear_buffers[1] = { {reference.data(), 0, {0, 0}} };
        CHECK(regb2(handle, 0, 0, (uint64_t)(uintptr_t)linear_buffers, 1,
                    (uint64_t)(uintptr_t)linear_attr) == 0,
              "registered a LINEAR scanout");
        CHECK(flip(handle, 0, 0, 0, 0, 0) == 0, "flipped the LINEAR scanout");
        gpu::PresentSnapshot linear_snapshot;
        const uint64_t linear_scanout_before =
            prosper::diagnostics::transfer_bytes(Transfer::GuestScanout);
        CHECK(gpu::present_snapshot(linear_snapshot) && linear_snapshot.rgba == presented,
              "a LINEAR scanout is published byte-for-byte");
        CHECK(prosper::diagnostics::transfer_bytes(Transfer::GuestScanout) - linear_scanout_before ==
                  2 * reference.size(),
              "a LINEAR BGRA scanout read charges its read and its conversion to guest-scanout "
              "(#4686 N3)");
        CHECK(unreg(handle, 0, 0, 0, 0, 0) == 0, "unregistered the LINEAR scanout");
    }

    // ---- The swizzle footprint is larger than width*height*4, and reading it must be earned -------
    // An extent with block padding: SW_64KB_R_X blocks are 256x64 texels at 32 bpp, so 256x100 spans
    // two block rows and its footprint is 256x128x4 — 28,672 bytes past the nominal end, holding real
    // texels of the second block row rather than bottom padding. Two independent facts must hold
    // before those bytes may be read: the guest's own registration stride, AND one registered guest
    // mapping spanning the whole padded range. Each covers the other's blind spot (#2026 review N2),
    // so all three combinations are asserted.
    {
        constexpr uint32_t kW = 256, kH = 100;
        const size_t linear_bytes = static_cast<size_t>(kW) * kH * 4;
        const uint32_t tiled_mode = (uint32_t)gpu::TileMode::Sw64KbRX;
        const size_t tiled_bytes = gpu::tiled_surface_bytes(kW, kH, tiled_mode, 0, 4);
        CHECK(tiled_bytes > linear_bytes, "this extent's swizzle footprint exceeds width*height*4");

        std::vector<uint8_t> reference(linear_bytes);
        for (size_t i = 0; i < reference.size(); i += 4) {
            const size_t texel = i / 4;
            reference[i + 0] = (uint8_t)(texel * 5u);
            reference[i + 1] = (uint8_t)(texel >> 4);
            reference[i + 2] = (uint8_t)(texel | 1u);
            reference[i + 3] = 0xff;
        }
        // What a truncated read can produce, derived rather than hand-picked so the expectation is
        // independent of the block geometry.
        std::vector<uint8_t> expected_partial(linear_bytes, 0);
        {
            std::vector<uint8_t> whole(tiled_bytes, 0), readable(tiled_bytes, 0);
            gpu::tile_surface(whole.data(), reference.data(), kW, kH, tiled_mode, 0, 4);
            std::copy(whole.begin(), whole.begin() + linear_bytes, readable.begin());
            gpu::detile_surface(expected_partial.data(), readable.data(), kW, kH, tiled_mode, 0, 4);
        }
        CHECK(expected_partial != reference,
              "truncating the read really does cost image content, so these arms can differ");
        std::vector<uint8_t> presented = reference, presented_partial = expected_partial;
        videoout_guest_bytes_to_rgba(presented, videoout_component_order(fmt));
        videoout_guest_bytes_to_rgba(presented_partial, videoout_component_order(fmt));

        uint8_t padded_attr[0x50];
        setba2((uint64_t)(uintptr_t)padded_attr, fmt, 0 /*TILE*/, kW, kH, option, 0, 0);

        // (a) Both proofs hold: two buffers one whole footprint apart, inside one guest mapping that
        // spans them. This is how a real VideoOut set is allocated.
        std::vector<uint8_t> pair(tiled_bytes * 2, 0);
        gpu::tile_surface(pair.data(), reference.data(), kW, kH, tiled_mode, 0, 4);
        host::notify_guest_mapping_added((uint64_t)(uintptr_t)pair.data(), pair.size(), true);
        VOB pair_buffers[2] = { {pair.data(), 0, {0, 0}},
                                {pair.data() + tiled_bytes, 0, {0, 0}} };
        CHECK(regb2(handle, 0, 0, (uint64_t)(uintptr_t)pair_buffers, 2,
                    (uint64_t)(uintptr_t)padded_attr) == 0 && flip(handle, 0, 0, 0, 0, 0) == 0,
              "registered and flipped a padded-footprint scanout whose allocation is proven");
        VideoOutLinearRead proven;
        CHECK(videoout_read_front_linear(proven) && proven.padded_footprint &&
                  proven.pixels == presented,
              "with both proofs the whole image de-swizzles, padded block row included");
        CHECK(unreg(handle, 0, 0, 0, 0, 0) == 0, "unregistered the proven-footprint scanout");
        host::notify_guest_mapping_removed((uint64_t)(uintptr_t)pair.data(), pair.size());

        // (b) The stride proof alone is not enough — the N2 case. Two buffers far apart, each owning
        // only width*height*4: the smallest registered distance is comfortably larger than the
        // footprint, so the stride test passes, and only the mapping test stops a silent over-read
        // into whatever follows the allocation (~240 KiB of it at 4K).
        std::vector<uint8_t> apart(tiled_bytes * 4, 0);
        gpu::tile_surface(apart.data(), reference.data(), kW, kH, tiled_mode, 0, 4);
        const uint64_t first = (uint64_t)(uintptr_t)apart.data();
        const uint64_t second = first + tiled_bytes * 2;
        host::notify_guest_mapping_added(first, linear_bytes, true);
        host::notify_guest_mapping_added(second, linear_bytes, true);
        VOB apart_buffers[2] = { {apart.data(), 0, {0, 0}},
                                 {apart.data() + tiled_bytes * 2, 0, {0, 0}} };
        CHECK(regb2(handle, 0, 0, (uint64_t)(uintptr_t)apart_buffers, 2,
                    (uint64_t)(uintptr_t)padded_attr) == 0 && flip(handle, 0, 0, 0, 0, 0) == 0,
              "registered and flipped two separately allocated buffers that land far apart");
        VideoOutLinearRead unmapped;
        CHECK(videoout_read_front_linear(unmapped) && !unmapped.padded_footprint,
              "a stride wide enough on its own does NOT license reading past the allocation");
        CHECK(unmapped.pixels == presented_partial,
              "...and the read stops exactly at the bytes the mapping vouches for");
        CHECK(unreg(handle, 0, 0, 0, 0, 0) == 0, "unregistered the far-apart scanouts");
        host::notify_guest_mapping_removed(first, linear_bytes);
        host::notify_guest_mapping_removed(second, linear_bytes);

        // (c) The mapping proof alone is not enough either: one buffer inside a generous mapping
        // still proves nothing about what follows it, because nothing says the rest of that mapping
        // is not another object. The image must still come back — de-swizzling the readable part is
        // far better than handing back swizzled bytes — but it cannot be complete, and that has to
        // be visible here rather than discovered as a corrupted corner in a title.
        std::vector<uint8_t> lone(tiled_bytes * 2, 0);
        gpu::tile_surface(lone.data(), reference.data(), kW, kH, tiled_mode, 0, 4);
        host::notify_guest_mapping_added((uint64_t)(uintptr_t)lone.data(), lone.size(), true);
        VOB lone_buffers[1] = { {lone.data(), 0, {0, 0}} };
        CHECK(regb2(handle, 0, 0, (uint64_t)(uintptr_t)lone_buffers, 1,
                    (uint64_t)(uintptr_t)padded_attr) == 0 && flip(handle, 0, 0, 0, 0, 0) == 0,
              "registered and flipped a lone padded-footprint scanout inside a large mapping");
        VideoOutLinearRead unproven;
        CHECK(videoout_read_front_linear(unproven) && !unproven.padded_footprint,
              "a single registered buffer never licenses the padded read, mapped or not");
        CHECK(unproven.pixels.size() == linear_bytes && unproven.pixels == presented_partial,
              "an unproven footprint de-swizzles precisely the bytes it is allowed to read");
        size_t matching = 0;
        for (size_t i = 0; i + 3 < presented.size(); i += 4)
            if (std::equal(presented.begin() + i, presented.begin() + i + 4,
                           unproven.pixels.begin() + i))
                ++matching;
        CHECK(matching > reference.size() / 4 / 2 && matching < reference.size() / 4,
              "most of the image survives the truncation, but demonstrably not all of it");
        CHECK(unreg(handle, 0, 0, 0, 0, 0) == 0, "unregistered the lone scanout");
        host::notify_guest_mapping_removed((uint64_t)(uintptr_t)lone.data(), lone.size());
    }

    const uint64_t before_blank_flip = prosper_vo_flip_count();
    CHECK(flip(handle, (uint64_t)(int64_t)-1, 0, 0, 0, 0) == 0 &&
              prosper_vo_flip_count() == before_blank_flip + 1,
          "SubmitFlip accepts the documented -1 blank-buffer special index");

    // Closing retires exactly this handle. API and in-stream flip paths must both stop accepting it,
    // and a repeated Close reports INVALID_HANDLE instead of false success.
    const uint64_t before_close_flip_count = prosper_vo_flip_count();
    const uint64_t before_close_present_count = gpu::present_count();
    CHECK(close(handle, 0, 0, 0, 0, 0) == 0,
          "Close retires a live VideoOut handle");
    CHECK((uint32_t)close(handle, 0, 0, 0, 0, 0) == kInvalidHandle,
          "Close rejects an already-closed handle");
    CHECK((uint32_t)flip(handle, 0, 0, 0xC105ED, 0, 0) == kInvalidHandle,
          "SubmitFlip rejects a closed handle");
    prosper_vo_flip_from_gpu((uint32_t)handle, 0, 0, 0xC105ED);
    CHECK(prosper_vo_flip_count() == before_close_flip_count &&
              gpu::present_count() == before_close_present_count,
          "closed-handle flips cannot advance API or in-stream present state");
    uint8_t closed_status[0x40]; memset(closed_status, 0xEE, sizeof closed_status);
    CHECK((uint32_t)fstat(handle, (uint64_t)(uintptr_t)closed_status, 0, 0, 0, 0) ==
              kInvalidHandle &&
              (uint32_t)outstat(handle, (uint64_t)(uintptr_t)closed_status, 0, 0, 0, 0) ==
              kInvalidHandle,
          "status queries reject a closed handle");
    bool closed_status_untouched = true;
    for (uint8_t byte: closed_status) closed_status_untouched &= byte == 0xEE;
    CHECK(closed_status_untouched, "closed-handle status query leaves output untouched");

    // ---- the vblank kevent pump's schedule (#3024) -------------------------------------------
    // The pump is a detached thread in hle_kernel_time.cpp, so what is testable here is the two
    // things it is built from: the grid it schedules on, and the grid VALUES this file exports to
    // it. Stated plainly because a reviewer asked and the answer is a real limit: reverting the
    // pump's own loop to a relative nanosleep would NOT redden these arms. What they pin is that
    // the schedule it computes is right, and that the grid it is handed is this file's own.
    {
        using prosper::host::next_grid_deadline_ns;
        const uint64_t P  = 16683350;      // the shared 59.94 Hz period
        const uint64_t T0 = 1000000000;    // an arbitrary grid origin

        // An ordinary late wake -- 120 us past the boundary -- advances exactly ONE period. The
        // arm that catches a halved rate: an earlier draft advanced then re-anchored, and since a
        // wait always returns a little PAST its deadline, its re-anchor fired every iteration and
        // cost an extra period each time.
        CHECK(next_grid_deadline_ns(T0, T0 + 10 * P + 120000, P) == T0 + 11 * P,
              "an ordinary late wake yields the next boundary, exactly one period on");
        // The same iterated, as a RATE: 60 ticks of ordinary overshoot must cover exactly 60
        // periods. A single-step arm cannot distinguish 60 Hz from 30 Hz.
        uint64_t d = T0;
        for (int i = 0; i < 60; i++) d = next_grid_deadline_ns(T0, d + 120000, P);
        CHECK(d == T0 + 60 * P,
              "60 iterations of ordinary overshoot advance exactly 60 periods, not 120");
        CHECK((d - T0) % P == 0,
              "...and land on the grid, so overshoot never accumulates into it");

        // PHASE is the point, and it is what the advance-and-re-anchor spelling silently lost.
        // Every one of these inputs must return a boundary of the ORIGINAL grid: an arbitrary
        // stall, a stall of exactly a whole period, and a wake a hair before a boundary.
        const uint64_t probes[] = { 1, P / 3, P - 1, P, P + 1, 4 * P + P / 2, 997 * P + 12345 };
        bool all_on_grid = true, all_future = true, all_within_one = true;
        for (uint64_t off : probes) {
            const uint64_t now = T0 + off;
            const uint64_t nxt = next_grid_deadline_ns(T0, now, P);
            all_on_grid    &= (nxt - T0) % P == 0;
            all_future     &= nxt > now;              // never in the past: the pump would spin
            all_within_one &= nxt - now <= P;         // never a whole period of dead air
        }
        CHECK(all_on_grid,
              "every result is a boundary of the SAME grid -- phase cannot drift");
        CHECK(all_future, "every result is strictly in the future, so the pump cannot spin");
        CHECK(all_within_one,
              "every result is within one period, so no tick is silently skipped");

        // A stall of five periods yields ONE boundary, not a backlog of five.
        CHECK(next_grid_deadline_ns(T0, T0 + 5 * P + 1000, P) == T0 + 6 * P,
              "a five-period stall yields one boundary, not a catch-up burst");

        // A first deadline that is ALREADY stale because the grid was anchored earlier by someone
        // else. This is the case the advance-and-re-anchor spelling got wrong in the direction
        // that hides: it returned now+period, off-grid, and then held that wrong phase forever.
        const uint64_t late = next_grid_deadline_ns(T0, T0 + 3000 * P + P / 2, P);
        CHECK((late - T0) % P == 0 && late == T0 + 3001 * P,
              "a start 3000 periods after the origin is still phase-exact");

        // A wake exactly ON a boundary still advances a full period: 'the NEXT vblank' means the
        // next one, matching what WaitVblank does above.
        CHECK(next_grid_deadline_ns(T0, T0 + 7 * P, P) == T0 + 8 * P,
              "a wake exactly on a boundary advances to the next one");
        // A grid anchored in the FUTURE (reachable through the fake-clock seam) yields the origin.
        CHECK(next_grid_deadline_ns(T0, T0 - 5 * P, P) == T0,
              "a grid anchored in the future yields the origin as its first boundary");
        // A zero period has no boundaries; it must not divide by zero or return the past.
        CHECK(next_grid_deadline_ns(T0, T0 + 12345, 0) == T0 + 12345,
              "a zero period degrades to now rather than dividing by zero");

        // ---- the grid VALUES the pump is handed are this file's own --------------------------
        CHECK(prosper_vo_vblank_period_ns() == P,
              "the exported period is the 59.94 Hz vblank period the status grid uses");
        // The exported ORIGIN, against an oracle rather than a liveness check: GetVblankStatus
        // publishes now at +0x10 and (now - epoch) in whole microseconds at +0x08, so the epoch is
        // recoverable from a status read. Without this, an export returning an origin shifted half
        // a period -- precisely the defect the WaitVblank phase arm above exists to catch -- would
        // satisfy every other arm here.
        prosper_vo_set_vblank_now_for_test(0);          // back to the real clock for the oracle
        // A FRESH handle: `handle` was retired by the Close arms above, and a status query on a
        // closed handle correctly returns INVALID_HANDLE and leaves the buffer untouched. Reading
        // the zeroed buffer as an epoch is how this arm first failed -- which is the arm doing its
        // job, but the oracle needs a live handle to be about the export at all.
        const uint64_t ohandle = open(0, 0, 0, 0, 0, 0);
        CHECK(ohandle != kInvalidHandle && ohandle != 0,
              "a fresh VideoOut handle opens for the grid-origin oracle");
        uint8_t ovb[0x40]; memset(ovb, 0, sizeof ovb);
        CHECK((uint32_t)vbl(ohandle, (uint64_t)(uintptr_t)ovb, 0, 0, 0, 0) == 0,
              "the oracle status query succeeds (so a zeroed buffer cannot pass as an epoch)");
        const uint64_t o_now_ns     = *(uint64_t*)(ovb + 0x10);
        const uint64_t o_process_ns = *(uint64_t*)(ovb + 0x08) * 1000ull;
        const uint64_t o_epoch_ns   = o_now_ns - o_process_ns;
        const uint64_t exported     = prosper_vo_vblank_grid_origin_ns();
        const uint64_t skew = exported > o_epoch_ns ? exported - o_epoch_ns
                                                    : o_epoch_ns - exported;
        // 1 us: processTime is published in whole microseconds, so that quantisation is the whole
        // of the tolerance. A half-period error would be 8341 us.
        CHECK(skew < 1000,
              "the exported origin IS the status grid's epoch (within ABI us quantisation)");
        // #4696: close the oracle's handle. Stated pitches retire only when the LAST port closes
        // (hle_graphics.cpp g_vo_close), so a leaked handle kept them alive into VideooutPitch when
        // the whole binary runs as one process.
        CHECK(close(ohandle, 0, 0, 0, 0, 0) == 0, "the grid-origin oracle's handle closes");
    }

    // ---- #3075: the grid snap hides a dropped tick from PHASE; grid_boundaries_missed must not ---
    // next_grid_deadline_ns() is phase-exact BY DESIGN under a stall of any length (see the #3024
    // arms above), and that is the correct behaviour for scheduling. The cost is that its return
    // value alone cannot tell a healthy pump from one silently running at a fraction of its rate:
    // both land on real grid boundaries every single call. Reproduced BY HAND first, against the
    // UNMODIFIED next_grid_deadline_ns(), before trusting that host::grid_boundaries_missed() (the
    // fix) actually recovers what phase alone hides.
    {
        using prosper::host::next_grid_deadline_ns;
        using prosper::host::grid_boundaries_missed;
        const uint64_t P  = 16683350;      // the shared 59.94 Hz period
        const uint64_t T0 = 1000000000;

        // Reproduction: a SUSTAINED half-rate pump, built the same way vblank_pump() is -- each
        // iteration feeds the previous call's own returned deadline back in as `now` for the next
        // -- except every wait is made to overshoot by 1.5 periods, the #3074 Win32SleepFallback
        // regime the issue names (a wait that does not re-check the clock overshoots past the very
        // next boundary). This is not a one-off stall: it is the steady state of a pump running at
        // half its nominal rate for its entire life.
        uint64_t d = T0;
        bool every_result_on_grid = true;
        for (int i = 0; i < 40; i++) {
            d = next_grid_deadline_ns(T0, d + P + P / 2, P);
            every_result_on_grid &= (d - T0) % P == 0;
        }
        CHECK(every_result_on_grid,
              "PRE-FIX SYMPTOM (#3075): a sustained half-rate pump still lands on-grid EVERY time");
        CHECK(d == T0 + 80 * P,
              "PRE-FIX SYMPTOM (#3075): after 40 half-rate iterations, phase alone reports exactly "
              "80 periods elapsed -- indistinguishable, from the deadline alone, from a HEALTHY "
              "80-tick pump reading the same field back. Nothing above this line can tell the two "
              "apart, which is the entire defect");

        // The fix: grid_boundaries_missed() reads the SAME sequence of deadlines the healthy-phase
        // check above just used, and recovers the drop count next_grid_deadline_ns() necessarily
        // discards -- without changing a single one of those returned deadlines.
        uint64_t prev = T0, total_missed = 0, worst_gap = 0;
        for (int i = 0; i < 40; i++) {
            const uint64_t nxt = next_grid_deadline_ns(T0, prev + P + P / 2, P);
            const uint64_t missed = grid_boundaries_missed(prev, nxt, P);
            total_missed += missed;
            worst_gap = std::max(worst_gap, missed);
            prev = nxt;
        }
        CHECK(total_missed == 40,
              "grid_boundaries_missed recovers exactly the 40 dropped ticks phase alone hid");
        CHECK(worst_gap == 1,
              "a sustained half-rate pump drops exactly one boundary per step, never a burst");

        // Negative control, and the one that actually proves the discriminator: the SAME 60-tick
        // ordinary-overshoot sequence the #3024 arms above already proved is a HEALTHY 60 Hz pump
        // must report zero drops through this new path too. A measurement that fires on the healthy
        // case as well would be worthless noise on every default run.
        prev = T0; uint64_t healthy_missed = 0, healthy_worst = 0;
        for (int i = 0; i < 60; i++) {
            const uint64_t nxt = next_grid_deadline_ns(T0, prev + 120000, P);
            const uint64_t missed = grid_boundaries_missed(prev, nxt, P);
            healthy_missed += missed;
            healthy_worst = std::max(healthy_worst, missed);
            prev = nxt;
        }
        CHECK(healthy_missed == 0 && healthy_worst == 0,
              "an ordinary 120us-overshoot run at full rate reports zero drops, ever");

        // An isolated stall -- the #3024 arm's own five-period stall -- is reported as exactly the
        // boundaries it skipped: not one (it is not a single missed tick), not zero (it is not free).
        const uint64_t stall_prev = T0 + 3 * P;
        const uint64_t stall_next = next_grid_deadline_ns(T0, stall_prev + 5 * P + 1000, P);
        CHECK(grid_boundaries_missed(stall_prev, stall_next, P) == 5,
              "an isolated five-period stall between two ticks is reported as five dropped "
              "boundaries, matching its actual size");

        // A THIRD of the rate (drop two of every three) must report 2 missed per step, not 1 -- a
        // discriminator that only distinguishes "some drop" from "none" would still hide HOW BAD the
        // degradation is, and the pump's own diagnostic reports a worst-gap figure for exactly this.
        prev = T0; uint64_t third_missed = 0, third_worst = 0;
        for (int i = 0; i < 30; i++) {
            const uint64_t nxt = next_grid_deadline_ns(T0, prev + 2 * P + P / 2, P);
            const uint64_t missed = grid_boundaries_missed(prev, nxt, P);
            third_missed += missed;
            third_worst = std::max(third_worst, missed);
            prev = nxt;
        }
        CHECK(third_missed == 60 && third_worst == 2,
              "a third-rate pump reports 2 dropped boundaries per step, distinguishing it from "
              "half-rate rather than collapsing every degraded rate into one signal");

        // Degenerate inputs must not crash, underflow, or divide by zero.
        CHECK(grid_boundaries_missed(T0, T0, P) == 0,
              "equal deadlines (no time passed) report zero");
        CHECK(grid_boundaries_missed(T0 + P, T0, P) == 0,
              "a 'next' earlier than 'prev' (should never happen) reports zero rather than "
              "underflowing to a huge unsigned value");
        CHECK(grid_boundaries_missed(T0, T0 + P, 0) == 0,
              "a zero period reports zero rather than dividing by zero");
    }

    EXPECT_EQ(fails, 0);
}

// A display buffer's linear row pitch is the one its VideoOut attribute states (the legacy
// attribute's pitch_in_pixel), or its width when the attribute states none. Registration publishes
// that pitch as the allocation's linear layout -- so a compute or graphics pass writing the buffer
// uses the same rows the presenter reads -- and the presenter gathers rows from it (#4586).
TEST(VideooutPitch, StatedPitchIsPublishedAndPresented) {
    register_builtin_hle();
    auto open = Hle::lookup(nid_hash("sceVideoOutOpen"));
    auto setba = reinterpret_cast<Hle7Fn>(Hle::lookup(nid_hash("sceVideoOutSetBufferAttribute")));
    auto regb = Hle::lookup(nid_hash("sceVideoOutRegisterBuffers"));
    auto setba2 = reinterpret_cast<Hle8Fn>(Hle::lookup("PjS5uASwcV8"));   // SetBufferAttribute2
    auto regb2 = Hle::lookup("rKBUtgRrtbk");   // RegisterBuffers2
    auto unreg = Hle::lookup("N5KDtkIjjJ4");   // UnregisterBuffers
    ASSERT_TRUE(open && setba && regb && setba2 && regb2 && unreg);
    const uint64_t handle = open(0, 0, 0, 0, 0, 0);
    ASSERT_GT((int64_t)handle, 0);

    // Legacy attribute: 100 x 4 at a 128-pixel (512-byte) pitch; rows hold distinct bytes, padding
    // holds 0xEE so a tight read would pull padding into row 1.
    constexpr uint32_t kW = 100, kH = 4, kPitchPixels = 128, kPitch = kPitchPixels * 4;
    std::vector<uint8_t> fb(size_t(kPitch) * kH, 0xEE);
    for (uint32_t y = 0; y < kH; ++y)
        for (uint32_t b = 0; b < kW * 4; ++b) fb[size_t(y) * kPitch + b] = uint8_t(y * 31 + b);
    uint8_t legacy_attr[0x28] = {};
    setba((uint64_t)(uintptr_t)legacy_attr, 0x80002200u, 1 /*LINEAR*/, 0, kW, kH, kPitchPixels);
    const void* legacy_buffers[1] = {fb.data()};
    const uint64_t group = regb(handle, 0, (uint64_t)(uintptr_t)legacy_buffers, 1,
                                (uint64_t)(uintptr_t)legacy_attr, 0);
    ASSERT_EQ(group, 0u);
    const uint64_t address = (uint64_t)(uintptr_t)fb.data();
    EXPECT_EQ(gpu::guest_linear_texture_row_pitch(address, kW * 4), kPitch)
        << "registration states the attribute's pitch to every reader and writer";
    VideoOutBufferSnapshot front;
    ASSERT_TRUE(videoout_select_buffer(0, front, 1));
    EXPECT_EQ(front.row_pitch_bytes, kPitch);
    VideoOutLinearRead read;
    ASSERT_TRUE(videoout_read_front_linear(read));
    std::vector<uint8_t> expected(size_t(kW) * kH * 4);
    for (uint32_t y = 0; y < kH; ++y)
        std::memcpy(expected.data() + size_t(y) * kW * 4, fb.data() + size_t(y) * kPitch,
                    size_t{kW} * 4);
    EXPECT_EQ(read.pixels, expected) << "the presenter gathers rows from the stated pitch";
    std::vector<uint8_t> raw;
    VideoOutBufferSnapshot raw_meta;
    ASSERT_TRUE(videoout_copy_front_buffer(raw, raw_meta));
    EXPECT_EQ(raw, expected) << "the raw front-buffer copy uses the same pitch";
    ASSERT_EQ(unreg(handle, group, 0, 0, 0, 0), 0u);
    EXPECT_EQ(gpu::guest_linear_texture_row_pitch(address, kW * 4), 0u)
        << "unregistering retires the stated layout";

    // Attribute2 states no pitch: the rows are `width` apart, and that is what gets published.
    uint8_t attr2[0x50] = {};
    setba2((uint64_t)(uintptr_t)attr2, 0x8000000000000000ull, 1 /*LINEAR*/, kW, kH, 0, 0, 0);
    struct VOB {
        const void* data;
        const void* metadata;
        const void* reserved[2];
    };
    std::vector<uint8_t> fb2(size_t(kW) * kH * 4, 0x33);
    VOB buffers[1] = {{fb2.data(), nullptr, {nullptr, nullptr}}};
    ASSERT_EQ(regb2(handle, 1, 0, (uint64_t)(uintptr_t)buffers, 1, (uint64_t)(uintptr_t)attr2), 0u);
    EXPECT_EQ(gpu::guest_linear_texture_row_pitch((uint64_t)(uintptr_t)fb2.data(), kW * 4), kW * 4)
        << "no pitch attribute: the published pitch is the tight row the presenter reads";
    ASSERT_EQ(unreg(handle, 1, 0, 0, 0, 0), 0u);

    // A TILED buffer has no row pitch; nothing is published for it.
    setba2((uint64_t)(uintptr_t)attr2, 0x8000000000000000ull, 0 /*TILE*/, kW, kH, 0, 0, 0);
    ASSERT_EQ(regb2(handle, 1, 0, (uint64_t)(uintptr_t)buffers, 1, (uint64_t)(uintptr_t)attr2), 0u);
    EXPECT_EQ(gpu::guest_linear_texture_row_pitch((uint64_t)(uintptr_t)fb2.data(), kW * 4), 0u)
        << "a tiled display buffer must not state a linear row pitch";
    ASSERT_EQ(unreg(handle, 1, 0, 0, 0, 0), 0u);

    // A TILED legacy buffer that also states a pitch: its bytes are a swizzle footprint, so the raw
    // copy hands them over as they are rather than gathering "rows" out of them.
    uint8_t tiled_attr[0x28] = {};
    setba((uint64_t)(uintptr_t)tiled_attr, 0x80002200u, 0 /*TILE*/, 0, kW, kH, kPitchPixels);
    const uint64_t tiled_group =
        regb(handle, 0, (uint64_t)(uintptr_t)legacy_buffers, 1, (uint64_t)(uintptr_t)tiled_attr, 0);
    ASSERT_EQ(tiled_group, 0u);
    EXPECT_EQ(gpu::guest_linear_texture_row_pitch(address, kW * 4), 0u);
    ASSERT_TRUE(videoout_select_buffer(0, front, 2));
    std::vector<uint8_t> tiled_raw;
    ASSERT_TRUE(videoout_copy_front_buffer(tiled_raw, raw_meta));
    EXPECT_TRUE(tiled_raw.size() == size_t(kW) * kH * 4 &&
                std::equal(tiled_raw.begin(), tiled_raw.end(), fb.begin()))
        << "a tiled buffer's raw copy is its leading bytes, not gathered rows";
    ASSERT_EQ(unreg(handle, tiled_group, 0, 0, 0, 0), 0u);

    // Closing the last VideoOut port retires the stated pitch of buffers still registered.
    ASSERT_EQ(regb(handle, 0, (uint64_t)(uintptr_t)legacy_buffers, 1,
                   (uint64_t)(uintptr_t)legacy_attr, 0),
              0u);
    ASSERT_EQ(gpu::guest_linear_texture_row_pitch(address, kW * 4), kPitch);
    auto close = Hle::lookup(nid_hash("sceVideoOutClose"));
    ASSERT_TRUE(close);
    ASSERT_EQ(close(handle, 0, 0, 0, 0, 0), 0u);
    EXPECT_EQ(gpu::guest_linear_texture_row_pitch(address, kW * 4), 0u)
        << "closing the last port retires the display buffers' stated pitch";
}

// A display buffer's guest bytes are in its VideoOut pixel format, and every reader presents RGBA8
// (#4686). The Gen5 format is BGRA (The Messenger renders its display buffers in it with CB
// COMP_SWAP=ALT); an unmapped format is passed through untouched, as before.
TEST(VideooutComponentOrder, MapsFormatsAndConvertsGuestBytes) {
    EXPECT_EQ(videoout_component_order(0x8000000000000000ull), VideoOutComponentOrder::Bgra8);
    EXPECT_EQ(videoout_component_order(0x80000000ull), VideoOutComponentOrder::Bgra8);
    EXPECT_EQ(videoout_component_order(0x80002200ull), VideoOutComponentOrder::Rgba8);
    EXPECT_EQ(videoout_component_order(0), VideoOutComponentOrder::Unknown);
    EXPECT_EQ(videoout_component_order(0x8000000022000000ull), VideoOutComponentOrder::Unknown);

    const std::vector<uint8_t> guest = {1, 2, 3, 4, 5, 6, 7, 8, 9};   // two texels and a stray byte
    std::vector<uint8_t> bgra = guest;
    videoout_guest_bytes_to_rgba(bgra, VideoOutComponentOrder::Bgra8);
    EXPECT_EQ(bgra, (std::vector<uint8_t>{3, 2, 1, 4, 7, 6, 5, 8, 9}));
    for (VideoOutComponentOrder order :
         {VideoOutComponentOrder::Rgba8, VideoOutComponentOrder::Unknown}) {
        std::vector<uint8_t> same = guest;
        videoout_guest_bytes_to_rgba(same, order);
        EXPECT_EQ(same, guest);
    }
}
