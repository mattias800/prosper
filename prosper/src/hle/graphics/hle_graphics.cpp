// hle_graphics.cpp — HEADLESS graphics bring-up.
//
// The PS5 GPU stack — libSceAgc (low-level GPU command building) and libSceVideoOut (display /
// flip) — is not yet translated to the host GPU (the eventual AGC->Vulkan + RDNA2 shader
// recompiler work, milestones M4/M5). Until then, these HLE handlers provide *valid but empty*
// graphics objects so the game's own logic (init, main loop, simulation) executes headlessly.
// This lets us map the real graphics call sequence to translate, and prove the runtime runs.
//
// This is NOT rendering and NOT faking visible output: object getters return zeroed buffers the
// guest can read/write without faulting; action/submit calls are no-ops. Every entry here is a
// placeholder to be replaced by a real translation. Graphics functions live in sparsely-documented
// Sony libs, so they're registered by raw NID with a note on the observed role.
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "hle/graphics/videoout_event_data.hpp"   // #3668: flip event data layout
#include "host/image/boot_program.hpp"   // #1659: shared guest-module labelling
#include "host/image/exec_image.hpp"
#include "gpu/present/videoout_present.hpp"
#include "gpu/execute/gpu_execute.hpp"      // guest_readable (safe pointer probe for the diagnostic dumps)
#include "gpu/texture/tile.hpp"             // de-swizzle a TILE-mode scanout into a linear image
#include "gpu/texture/guest_texture_layout.hpp"   // state each display buffer's linear row pitch
#include "gpu/resources/linear_row_pitch.hpp"   // copy_linear_rows
#include "host/memory/gpu_completion.hpp"
#include "host/memory/guest_memory_map.hpp" // guest_readable_mapping_containing (real over-read proof)
#include "host/platform/precise_sleep.hpp"   // #1765: a vblank wait whose resolution is not the Win32 tick
#include "hle/graphics/display_mode.hpp"      // #3017: the one derived answer for "which display is this?"
#include "diagnostics/env_numeric.hpp"  // #3379: a typo must not silently unpace the guest
#include "diagnostics/perf/perf_alarms.hpp"  // #3891: per-flip alarm window, blocked-lock ledger
#include "diagnostics/transfer_pressure.hpp"  // #3891: the guest-scanout host-copy site
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <algorithm>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace prosper {

#define HLE(name) static PROSPER_SYSV_ABI uint64_t name(uint64_t a0, uint64_t a1, uint64_t a2, \
                                       uint64_t a3, uint64_t a4, uint64_t a5)
#define HLE7(name) static PROSPER_SYSV_ABI uint64_t name(uint64_t a0, uint64_t a1, uint64_t a2, \
                                       uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6)
#define HLE8(name) static PROSPER_SYSV_ABI uint64_t name(uint64_t a0, uint64_t a1, uint64_t a2, \
                                       uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6, \
                                       uint64_t a7)

extern "C" uint64_t prosper_guest_tsc_ns(); // shared sceKernelReadTsc/process-time clock

namespace {
// Optional fork-safe counter bumped when the guest calls into the graphics libs (libSceAgc /
// libSceVideoOut). Tests use it to assert the boot advanced all the way into GPU/display init — a
// regression guard for the entire runtime bring-up (loader → IL2CPP → C# startup → services →
// graphics). Forward-compatible: these calls keep happening as we implement more, so the guard
// stays valid even once deeper blockers (e.g. the locale-facet fault) are fixed.
volatile int* g_gfx_counter = nullptr;
inline void gfx_tick() { if (g_gfx_counter) *g_gfx_counter = *g_gfx_counter + 1; }  // avoid -Wvolatile
}

void set_gfx_call_counter(volatile int* counter) { g_gfx_counter = counter; }

// sceAgcGraphicsGetRegisterDefaults2 / ...Internal (NIDs 2JtWUUiYBXs / wRbq6ZjNop4). Per Kyty
// (Graphics.cpp:766, 1307), these return a RegisterDefaults table the game reads to seed GPU register
// state. Layout: tbl0/1/2/3 (ShaderRegister** arrays), unknown[2], index table, count@0x38. Returning
// an empty (count=0) table gave the game nothing to build its internal register-offset table from, so
// Unity's Gen5 init left that table null and a later register lookup null-derefed (eboot+0x3b5ea6).
// We now return the REAL default tables (127 cx+sh+uc registers), vendored from Kyty in
// agc_reg_defaults.cpp, so the game can build a populated register-offset table.
extern "C" void* prosper_agc_reg_defaults(unsigned int ver);           // public defaults (versioned keys)
extern "C" void* prosper_agc_reg_defaults_internal(unsigned int ver);  // internal defaults
HLE(g_agc_regdefs)     { gfx_tick(); return (uint64_t)(uintptr_t)prosper_agc_reg_defaults((unsigned)a0); }
HLE(g_agc_regdefs_int) { gfx_tick(); return (uint64_t)(uintptr_t)prosper_agc_reg_defaults_internal((unsigned)a0); }

// --- libSceVideoOut (display / frame presentation). ------------------------------------------
// Models a single connected 1080p60 display. Query functions return real, self-consistent values
// (not zeroed stubs) so the game's display setup — resolution query, output configuration, buffer
// registration — sees a normal main-bus HDMI output. Struct layouts are the Orbis/Gen5 VideoOut
// ABI (cross-checked vs Kyty Graphics/VideoOut.cpp + shadPS4 videoout/video_out.h). Frame
// presentation is still simulated (no swapchain yet); the swapchain lands behind these once a real
// window/surface exists. All output-struct writes are size-exact — over-writing smashes the guest's
// stack canary (cf. the historical f_fstat bug).
namespace {
    constexpr uint64_t kVoErrorInvalidHandle =
        (uint64_t)(int64_t)(int32_t)0x8029000b;  // SCE_VIDEO_OUT_ERROR_INVALID_HANDLE
    int32_t g_vo_handle = 0;
    std::mutex g_vo_handle_mx;
    std::unordered_set<int32_t> g_vo_handles;

    // Keep a live handle pinned until the HLE operation finishes. This makes validation and close
    // atomic with respect to each other: a concurrent Close cannot retire a handle after a caller
    // validates it but before that caller mutates flip, event, or buffer-registration state.
    // Takes g_vo_handle_mx, timing only the CONTENDED path into the perf ledger (#3891): an
    // uncontended try_lock costs no clock read. A thread that waits here is blocked behind another
    // VideoOut call -- before #3879 a flipper sleeping through its pacing wait with this lock held
    // blocked The Messenger's main thread 85% of the time, and nothing said so.
    std::unique_lock<std::mutex> lock_video_out_handles() {
        std::unique_lock<std::mutex> lock(g_vo_handle_mx, std::try_to_lock);
        if (lock.owns_lock() || !prosper::diagnostics::perf::enabled()) {
            if (!lock.owns_lock()) lock.lock();
            return lock;
        }
        const uint64_t begin = prosper::diagnostics::perf::now_ns();
        lock.lock();
        prosper::diagnostics::perf::add_cost(prosper::diagnostics::perf::Cost::HleBlockingWait,
                                             prosper::diagnostics::perf::now_ns() - begin, 1,
                                             "VideoOut handle lock");
        return lock;
    }

    class VideoOutHandleGuard {
    public:
        explicit VideoOutHandleGuard(uint64_t raw_handle)
            : lock_(lock_video_out_handles()),
              valid_(g_vo_handles.find((int32_t)raw_handle) != g_vo_handles.end()) {}
        bool valid() const { return valid_; }
        // Drop the pin early, before a long wait. Anything that must still act on the handle
        // afterwards takes a fresh guard and re-validates.
        void release() { if (lock_.owns_lock()) lock_.unlock(); }

    private:
        std::unique_lock<std::mutex> lock_;
        bool valid_;
    };
    // Flip bookkeeping (#82): completion status is written by TWO paths — SubmitFlip on
    // any guest thread and prosper_vo_flip_from_gpu on the submit thread — and read by GetFlipStatus
    // on Unity's pacer thread. They must move as ONE unit under a mutex: an unsynchronized reader
    // could observe the count advanced but a stale flipArg/buffer (torn triple), making the pacer
    // believe a flip completed with the wrong arg; concurrent flips could lose an increment.
    std::mutex g_flip_mx;
    uint64_t g_flip_count = 0;      // incremented per flip so GetFlipStatus shows progress
    int32_t  g_flip_rate = 0;       // 0=60 Hz, 1=30 Hz, 2=20 Hz (stored for future pacing)
    // The VideoOut ABI uses -1 for both fields until the first completed flip. Zero is a valid
    // buffer index/argument, so exposing zero early can fool a frame pacer into consuming a flip
    // that never happened (#394 F3).
    int32_t  g_current_buffer = -1;
    int64_t  g_last_flip_arg = -1;
    uint64_t g_last_flip_process_time = 0; // microseconds, like sceKernelGetProcessTime
    uint64_t g_last_flip_tsc = 0;          // 1 GHz guest counter, like sceKernelReadTsc
    uint64_t g_last_submit_tsc = 0;
    // sceVideoOutGetBufferLabelAddress exposes this contiguous per-port array directly to the
    // guest. The guest writes 1 when an EOP flip is ready; completing the next flip releases the
    // previously displayed slot back to 0. Keep the storage stable for the process lifetime.
    alignas(uint64_t) uint64_t g_buffer_labels[16] = {};
    int32_t g_previous_buffer = -1;
    uint64_t flip_advance(int32_t bufidx, int64_t flip_arg) {
        // The renderer completes flips synchronously, so submit and completion share one instant.
        // Sample before taking g_flip_mx: the deterministic guest clock reads the flip count.
        const uint64_t tsc = prosper_guest_tsc_ns();
        std::lock_guard<std::mutex> lk(g_flip_mx);
        if (g_previous_buffer >= 0 && g_previous_buffer < 16)
            g_buffer_labels[g_previous_buffer] = 0;
        g_previous_buffer = (bufidx >= 0 && bufidx < 16) ? bufidx : -1;
        g_flip_count++;
        g_current_buffer = bufidx;
        g_last_flip_arg = flip_arg;
        // Concurrent submitters can acquire the mutex in the opposite order to their clock samples.
        // Keep the published completion timeline monotonic in status/count order.
        const uint64_t completion_tsc = tsc < g_last_flip_tsc ? g_last_flip_tsc : tsc;
        g_last_flip_process_time = completion_tsc / 1000;
        g_last_flip_tsc = completion_tsc;
        g_last_submit_tsc = completion_tsc;
        return g_flip_count;
    }

    // The one display we advertise, and the ONE place it is decided (#3017).
    //
    // This used to be two hardcoded constants here plus a third (the 16683350 ns vblank period)
    // 600 lines further down, kept in step by hand. A title that reads the advertised mode and
    // paces to it was therefore told 59.94 Hz on every host, and a 4K host was told 1080p. Now the
    // answer is DERIVED from the host's real mode -- published by the frontend as
    // PROSPER_HOST_DISPLAY_MODE="<w>x<h>@<hz>" -- under the PROSPER_DISPLAY_MODE policy, and both
    // the status struct and the pacing grid read their fields off this single object. See
    // display_mode.hpp for the policy, the resolution set, and the evidence grading behind each
    // refresh enumerant.
    //
    // Default is `legacy`: 1920x1080 @ 59.94 (enum 3), byte-identical to the pre-#3017 behaviour.
    // Deriving is opt-in because titles ACT on the advertised mode -- both their render resolution
    // and their frame pacing hang off it -- so it wants per-title verification, not a global flip.
    //
    // Resolved ONCE, on first use, and never re-read. The vblank grid's epoch is itself first-use
    // anchored, so a period that changed mid-run would step the guest's vblank count sideways; and
    // a status struct that disagreed with the grid it is paced by is exactly the defect this
    // replaces. One immutable answer removes both possibilities by construction.
    const prosper::hle::graphics::AdvertisedDisplayMode& advertised_display_mode() {
        using namespace prosper::hle::graphics;
        static const AdvertisedDisplayMode mode = [] {
            DisplayModePolicy policy = DisplayModePolicy::legacy;
            if (const char* requested = getenv("PROSPER_DISPLAY_MODE")) {
                // A malformed policy keeps the conservative default rather than picking one
                // nobody asked for, and says so: silently ignoring it would leave a user who
                // typo'd the opt-in believing they had measured it.
                if (!parse_display_mode_policy(requested, policy))
                    fprintf(stderr, "[vo] PROSPER_DISPLAY_MODE=\"%s\" is not one of "
                                    "legacy|host|host-high-refresh -- keeping legacy.\n", requested);
            }
            HostDisplayMode host;
            if (const char* published = getenv("PROSPER_HOST_DISPLAY_MODE")) {
                if (!parse_host_display_mode(published, host))
                    fprintf(stderr, "[vo] PROSPER_HOST_DISPLAY_MODE=\"%s\" is not "
                                    "\"<w>x<h>@<hz>\" -- falling back to 1920x1080 @ 59.94.\n",
                            published);
            }
            const AdvertisedDisplayMode resolved = select_display_mode(policy, host);
            // Always logged, not gated behind PROSPER_GFXLOG: which display the guest believes it
            // is attached to changes what several titles render and how fast they run, so it
            // belongs in the record of every run rather than in an opt-in diagnostic.
            fprintf(stderr, "[vo] display: %ux%u @ refresh-enum %llu (%llu ns vblank) "
                            "policy=%s source=%s\n",
                    resolved.width, resolved.height,
                    (unsigned long long)resolved.refresh_enum,
                    (unsigned long long)resolved.vblank_period_ns,
                    display_mode_policy_name(policy),
                    resolved.derived ? "host" : "fallback");
            return resolved;
        }();
        return mode;
    }

    void vo_argtrace(const char* fn, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5) {
        if (getenv("PROSPER_GFXLOG"))
            fprintf(stderr, "[vo] %s a0=0x%llx a1=0x%llx a2=0x%llx a3=0x%llx a4=0x%llx a5=0x%llx\n", fn,
                    (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2,
                    (unsigned long long)a3, (unsigned long long)a4, (unsigned long long)a5);
    }

    // Swapchain scaffolding: the set of display buffers the game registers via RegisterBuffers2.
    // These GPU addresses are the framebuffers the game flips between (triple-buffered here). The
    // back-half present path turns each into a swapchain image; SubmitFlip picks by buffer index.
    // Recorded now so that surface is ready even before real presentation exists.
    struct DisplayConfig {
        struct SetConfig {
            uint32_t width = 0, height = 0;
            uint64_t pixel_format = 0;
            uint32_t tiling_mode = 0;
            bool registered = false;
            // The legacy attribute's pitch_in_pixel (0x14); 0 when the attribute states none
            // (attribute2 has no pitch field), meaning rows are `width` pixels apart.
            // CONFIDENCE: MED for that width default -- it is what the presenter has always read,
            // and it is unverified for widths whose row is not a multiple of 256 bytes (1440, 720,
            // 1366); 1280, 1920, 2560 and 3840 are unaffected.
            uint32_t pitch_pixels = 0;
        } sets[4];
        uint32_t width = 0, height = 0;
        uint64_t pixel_format = 0;
        uint32_t tiling_mode = 0;
        int      buffer_num = 0;
        uint64_t buffer_addr[16] = {0};   // guest GPU-VA of each registered framebuffer
        uint8_t  buffer_set[16] = {0};    // set_index + 1; zero means the slot is unregistered
        uint64_t buffer_generation[16] = {0};
        // Guest-authorship evidence, per registered slot. `buffer_digest` is a cheap content
        // fingerprint sampled at the instant the guest registered the buffer; `buffer_authored`
        // latches once the contents are seen to differ from it. See videoout_content_digest and
        // videoout_buffer_authored_locked for why "not all bytes are zero" is NOT a substitute.
        uint64_t buffer_digest[16] = {0};
        uint8_t  buffer_digest_valid[16] = {0};
        uint8_t  buffer_authored[16] = {0};
        uint64_t next_generation = 0;
        int      front_index = -1;
        uint64_t front_generation = 0;
        uint64_t front_flip_seq = 0;
        bool     configured = false;
    };
    DisplayConfig g_display;
    std::mutex g_display_mx;
    struct VideoOutBuffers { const void* data; const void* metadata; const void* reserved[2]; };
}

// Exposed for the back-half present path + tests: the registered display surface.
// prosper_vo_flip_count: total flips so far (either flip path) — read by the PROSPER_PROGRESS
// heartbeat in hle_agc.cpp as a cheap forward-progress signal for long diagnostic runs.
extern "C" uint64_t prosper_vo_flip_count() { std::lock_guard<std::mutex> lk(g_flip_mx); return g_flip_count; }
extern "C" int prosper_vo_flip_rate() { std::lock_guard<std::mutex> lk(g_flip_mx); return g_flip_rate; }

// Hold the GUEST flip rate at the cadence the title asked for, sleeping in the flip path when we
// are ahead.
//
// WHAT PACES A FLIP, AND WHERE THE PERIOD COMES FROM. A flip completes at a vblank of the display
// the guest was told it is attached to, and sceVideoOutSetFlipRate is the title's own statement of
// how many vblanks apart consecutive flips may be (selector 0/1/2 = every 1st/2nd/3rd). So the
// period is `vblank_period_ns() * (flip_rate + 1)`, read off the SAME resolved display object that
// sceVideoOutGetResolutionStatus reports and that the vblank grid below is built on (#3017) --
// 16683350 ns under the default `legacy` policy, i.e. 59.94 Hz, not a hardcoded 60. A title that
// opted into PROSPER_DISPLAY_MODE=host on a 180 Hz panel is told 180 Hz and paced at 180, because
// that is the display it is pacing ITSELF to; the derivation stays self-consistent either way
// rather than picking a target rate of its own.
//
// WHY IT IS ON BY DEFAULT (#3379). Our present is synchronous, so with no pacing a guest flip
// completes as fast as the host can render one, and a title whose frame loop is gated on flip
// completion simulates at host speed: New Joe & Mac ran at 180.0 fps and visibly ~3x too fast on a
// 180 Hz panel, and PROSPER_FLIP_PACE_FPS=60 on an otherwise identical relaunch took it to 60.0 fps
// and correct speed (project owner, 2026-09-05, RADV). On a 60 Hz host the swapchain supplied the
// right cadence by accident, which is why this stayed hidden.
//
// THE RATE IS RE-READ ON EVERY FLIP. A title may call sceVideoOutSetFlipRate at any point -- a
// 30 Hz cutscene inside a 60 Hz game is ordinary -- and the previous function-local `static` cache
// would have pinned the period to whatever was selected before the first flip, forever.
//
// PROSPER_FLIP_PACE_FPS still names an explicit rate, and `0` is an explicit "do not pace". A
// MALFORMED value keeps the derived default rather than selecting the OFF arm: a typo must not
// silently hand back the 3x speed-up this exists to remove (#3538).
//
// Snapshot routes are FLIP-anchored ("press Cross at flip 1200"), so "the same flip" only means "the
// same moment in the game" if flips happen at a fixed RATE. That correspondence is what this
// provides, and the snapshot tool sets PROSPER_FLIP_PACE_FPS on BOTH sides -- while a person
// authors, and again when a check replays. If only one side paces, the route does not merely drift,
// it DIVERGES: a press lands at a different guest time and can be swallowed entirely.
//
// It also fixes a second problem when PROSPER_DET_CLOCK is on. That clock advances guest time by
// 1/DET_FPS per flip, so guest time then runs at host_fps/DET_FPS: an Alex Kidd splash screen
// rendering at 189 fps played at 3.1x speed, and a heavy scene at 28 fps crawled at 0.47x -- mean
// 1.58x across one authoring session, swinging by a factor of six. A person cannot judge "does this
// look right" against that.
//
// LIMIT: this can only slow a fast host DOWN. flip_pace_wait() sleeps when ahead and re-anchors when
// behind, so on any title/host that cannot sustain the requested rate it is inert and the anchors
// drift again. That is the case scan-mode snaps exist for. It is therefore not a throughput change
// on any title already measured below its own requested rate.
//
// NOT GRID-SNAPPED, deliberately. host::next_grid_deadline_ns() would put every flip on the vblank
// grid in PHASE as well as in period, which is what a VSYNC-mode flip does on hardware -- and it
// also turns a frame that overruns its period by a millisecond into a full extra period of wait
// (59.94 -> 29.97 Hz). prosper sits far enough below PS5 throughput that most titles would live on
// that edge, and the rate-holding form below is both what the owner's A/B verified and what every
// stored snapshot set was authored against. So the period SOURCE changes here and the algorithm
// does not. Revisit only with evidence about the guest's flip queue depth and flip mode; the only
// mode seen in this project's logs so far is 0x1.
//
// Deliberately a sleep in the flip path rather than a frame limiter in the frontend: the guest's
// flip count is what the clock and the anchors are defined against, and the host's swapchain
// presents are a different quantity that the guest can outrun. The host swapchain stays uncapped.
namespace {
uint64_t vblank_period_ns();   // defined with the vblank grid below -- one origin for both (#3017)

std::atomic<uint64_t> g_flip_pace_next_ns{0};

// Serializes whole FLIPS -- advance, pacing sleep, present, event -- across the flip paths
// (SubmitFlip on a guest thread, the GPU flip on whichever thread folds the packet), which is what
// holding g_vo_handle_mx through the entire flip used to provide: presents land in flip_advance
// order and a second flipper is paced behind the first. Unlike the handle lock it is taken by flips
// ONLY, so a sleeping flipper no longer blocks every other VideoOut call.
// Lock order: g_flip_pace_mx -> g_vo_handle_mx -> g_flip_mx. Take it BEFORE the handle guard; taking
// it after would invert the order against the second guard each flip takes after its sleep.
std::mutex g_flip_pace_mx;

// "Nobody named a rate -- derive it from the guest's own request." Distinct from 0, which is a
// request to run free.
constexpr uint32_t kFlipPaceDerive = UINT32_MAX;

// The process default, which a measurement harness may turn off. See
// prosper_vo_set_flip_pacing_unpaced_default().
std::atomic<uint32_t> g_flip_pace_default{kFlipPaceDerive};

// PROSPER_FLIP_PACE_FPS, read LIVE rather than cached in a static: a cached read is what made the
// old selector unable to see a mid-run SetFlipRate, and a getenv per flip at 60 Hz is free.
uint32_t flip_pace_override_fps() {
    const char* text = getenv("PROSPER_FLIP_PACE_FPS");
    if (!text || !*text) return kFlipPaceDerive;
    uint64_t parsed = 0;
    if (prosper::diag::parse_u64_strict(text, &parsed) && parsed <= 1000)
        return (uint32_t)parsed;                 // 0 included: an explicit, deliberate "run free"
    static std::atomic<bool> reported{false};    // once: this is read on every flip
    if (!reported.exchange(true))
        fprintf(stderr, "[env] PROSPER_FLIP_PACE_FPS='%s' is not a plain flip rate in 0..1000 -- "
                        "keeping the default (the rate the guest asked for) and changing NOTHING\n",
                text);
    return kFlipPaceDerive;
}

// Nanoseconds to hold between guest flip completions; 0 means "do not pace".
uint64_t flip_pace_period_ns() {
    uint32_t fps = flip_pace_override_fps();
    if (fps == kFlipPaceDerive) fps = g_flip_pace_default.load(std::memory_order_relaxed);
    if (fps == 0) return 0;
    if (fps != kFlipPaceDerive) return 1000000000ull / fps;
    const int rate = prosper_vo_flip_rate();     // 0/1/2 -> flip on every 1st/2nd/3rd vblank
    const uint64_t vblanks = (rate >= 0 && rate <= 2) ? (uint64_t)rate + 1u : 1u;
    return vblank_period_ns() * vblanks;
}

void flip_pace_wait() {
    const uint64_t period = flip_pace_period_ns();
    if (!period) return;
    const uint64_t now = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    uint64_t next = g_flip_pace_next_ns.load(std::memory_order_relaxed);
    if (next == 0 || now > next + period) {
        // First flip, or we fell far behind (a load screen, a stall). Re-anchor instead of trying to
        // catch up: sleeping less than zero is impossible, and a burst of catch-up flips would be
        // exactly the speed-up the pacer exists to remove.
        g_flip_pace_next_ns.store(now + period, std::memory_order_relaxed);
        return;
    }
    // NOT std::this_thread::sleep_for: on Windows that is one ::Sleep(ms), quantized to the ~15.6 ms
    // system timer period, so a 59.94 Hz hold would overshoot every frame and pace the guest SLOWER
    // than it asked for -- the same defect #1765 fixed for the vblank wait, and newly reachable here
    // now that pacing is on by default.
    if (now < next) host::sleep_until_steady_ns(next);
    g_flip_pace_next_ns.store(next + period, std::memory_order_relaxed);
}
}  // namespace

// The period the NEXT guest flip will be held to, in nanoseconds; 0 = not paced. Published so a
// test can assert the POLICY (which display, which divisor, which override wins) without measuring
// wall-clock time, which is a flake by construction on a loaded host.
extern "C" uint64_t prosper_vo_flip_pace_period_ns() { return flip_pace_period_ns(); }

// Opt this process out of the guest-rate default, leaving flips free-running unless
// PROSPER_FLIP_PACE_FPS names a rate. Installed by the headless MEASUREMENT harnesses
// (tools/screenshot, tools/boot_trace): their pad routes are wall-clock anchored against
// free-running flips, and the snapshot tool sets PROSPER_FLIP_PACE_FPS explicitly on both of its
// halves, so neither should inherit a console cadence and become 3x slower. An interactive
// frontend IS the console and does not call this.
extern "C" void prosper_vo_set_flip_pacing_unpaced_default() {
    g_flip_pace_default.store(0, std::memory_order_relaxed);
}
extern "C" int prosper_vo_buffer_count() {
    std::lock_guard<std::mutex> lk(g_display_mx); return g_display.buffer_num;
}
extern "C" uint32_t prosper_vo_display_width() {
    std::lock_guard<std::mutex> lk(g_display_mx); return g_display.width;
}
extern "C" uint32_t prosper_vo_display_height() {
    std::lock_guard<std::mutex> lk(g_display_mx); return g_display.height;
}
extern "C" uint64_t prosper_vo_display_format() {
    std::lock_guard<std::mutex> lk(g_display_mx); return g_display.pixel_format;
}
extern "C" uint64_t prosper_vo_buffer_addr(int i) {
    std::lock_guard<std::mutex> lk(g_display_mx);
    return (i >= 0 && i < g_display.buffer_num) ? g_display.buffer_addr[i] : 0;
}

namespace {
bool videoout_buffer_snapshot_locked(int buffer_index, VideoOutBufferSnapshot& out) {
    out = {};
    if (buffer_index < 0 || buffer_index >= 16) return false;
    const uint8_t tag = g_display.buffer_set[buffer_index];
    if (tag == 0) return false;
    const auto& config = g_display.sets[tag - 1];
    if (!config.registered) return false;
    out.address = g_display.buffer_addr[buffer_index];
    out.pixel_format = config.pixel_format;
    out.generation = g_display.buffer_generation[buffer_index];
    out.buffer_index = buffer_index;
    out.width = config.width;
    out.height = config.height;
    out.tiling_mode = config.tiling_mode;
    out.row_pitch_bytes = std::max(config.pitch_pixels, config.width) * 4u;
    return true;
}

bool videoout_front_snapshot_locked(VideoOutBufferSnapshot& out) {
    if (!videoout_buffer_snapshot_locked(g_display.front_index, out) ||
        out.generation != g_display.front_generation) {
        out = {};
        return false;
    }
    out.source_flip_seq = g_display.front_flip_seq;
    return true;
}

bool videoout_buffer_bytes(const VideoOutBufferSnapshot& buffer, size_t& bytes) {
    if (!buffer.address || !buffer.width || !buffer.height) return false;
    const uint64_t pixels = (uint64_t)buffer.width * buffer.height;
    if (pixels > SIZE_MAX / 4) return false;
    bytes = (size_t)pixels * 4;
    return true;
}

// Copy a registered buffer's `width x height x 4` pixels out of guest memory into `dst`, gathering
// rows from the buffer's stated pitch when it exceeds the tight row. Requires the registry lock.
void videoout_copy_pixels_locked(uint8_t* dst, const VideoOutBufferSnapshot& buffer, size_t bytes) {
    const auto* src = reinterpret_cast<const uint8_t*>((uintptr_t)buffer.address);
    const size_t row = (size_t)buffer.width * 4u;
    // A tiled buffer's bytes are a swizzle footprint, not rows: copy them as they are.
    const bool linear =
        !gpu::tile_mode_is_tiled(gpu::videoout_scanout_tile_mode(buffer.tiling_mode, 4));
    if (!linear || buffer.row_pitch_bytes <= row) {
        std::memcpy(dst, src, bytes);
        return;
    }
    gpu::copy_linear_rows(dst, row, src, buffer.row_pitch_bytes, row, buffer.height);
}

// ---- Guest authorship of a registered scanout ----------------------------------------------------
//
// The question this answers is "did the GUEST write this display buffer, or is prosper looking at
// whatever previously occupied this memory?" — and it is the load-bearing precondition for
// publishing a flipped buffer's own contents (live_renderer.cpp / guest_scanout_present.hpp).
//
// The obvious proxy, "not all bytes are zero", is wrong and was the blocking finding that reverted
// #2026 (#2044, review finding B2). It holds only while a newly registered buffer is guaranteed to
// be freshly zeroed memory. A title that re-registers scanouts over REUSED memory — Bendy and the
// Ink Machine (PPSA27616) re-registers constantly — hands back a buffer full of unrelated bytes
// that passes `any_of(b != 0)` trivially, and prosper's own render-target map misses it precisely
// BECAUSE the address is new. The result would be publishing stale garbage in place of the retained
// good frame: a wrong frame where the previous behaviour was a correct-but-stale one, which is
// #1990's failure class arriving through a new door.
//
// The real test is differential: fingerprint the buffer when the guest registers it, and require
// the contents to have CHANGED since. That is the only in-process evidence of authorship available
// — prosper does not observe guest CPU stores — and it fails in the safe direction in every case it
// gets wrong:
//   * baseline unreadable at registration -> no baseline -> "not authored" -> decline;
//   * the guest writes a frame byte-identical to the registration content -> "not authored" ->
//     decline and serve the retained frame, which is visually the same image;
//   * the guest writes only a region no sample point covers -> "not authored" -> decline.
// The one direction it must never get wrong — calling untouched reused memory "authored" — requires
// the stale contents to collide with the fingerprint of the same range taken moments earlier, i.e.
// to be unchanged, which is exactly the case that should decline.
//
// Sampling rather than hashing the whole surface keeps this affordable: a 4K scanout is 33 MB and
// this runs per guest flip. kDigestSamples evenly spaced 8-byte words span the entire range, so any
// full-surface composite changes essentially all of them.
constexpr int kDigestSamples = 4096;

uint64_t videoout_content_digest(uint64_t address, size_t bytes) {
    uint64_t hash = 0xcbf29ce484222325ull ^ (uint64_t)bytes;   // FNV-1a offset basis, salted by size
    auto mix = [&hash](uint64_t word) {
        hash ^= word;
        hash *= 0x100000001b3ull;
    };
    const auto* base = reinterpret_cast<const uint8_t*>((uintptr_t)address);
    if (bytes < sizeof(uint64_t)) {
        for (size_t i = 0; i < bytes; ++i) mix(base[i]);
        return hash;
    }
    const size_t span = bytes - sizeof(uint64_t);
    for (int i = 0; i < kDigestSamples; ++i) {
        // Evenly spaced across the WHOLE range including its last word, computed in 64-bit so the
        // multiply cannot overflow for a 4K surface.
        const size_t offset = (size_t)((uint64_t)span * (uint64_t)i / (uint64_t)(kDigestSamples - 1));
        uint64_t word = 0;
        std::memcpy(&word, base + offset, sizeof word);
        mix(word);
    }
    return hash;
}

// Seed the authorship baseline for a slot the guest has just registered. Requires the registry lock.
// The readability probe is what makes this safe to run on every registration of every title: an
// address prosper cannot vouch for is left without a baseline, and a buffer without a baseline
// never counts as authored.
//
// LOAD-BEARING INVARIANT: the byte range digested here must be the SAME range
// videoout_buffer_authored_locked digests later. The digest is salted by `bytes` and its sample
// offsets are derived from `bytes`, so a size drift between seed and compare changes the hash
// without the contents changing — manufacturing a false POSITIVE, which is the one direction this
// mechanism must never fail in. It holds because both sides compute width*height*4 from the same
// `DisplayConfig::SetConfig`: a set is whole-assigned only at register (guarded against an occupied
// slot) and cleared at unregister, so the geometry is immutable for the life of a generation, and
// SetBufferAttribute(2) writes the caller's struct rather than the registry. The one registry
// mutator, SubmitChangeBufferAttribute2, changes only format and tiling and refuses a geometry
// change for exactly this reason. Anything that makes a
// registered set's dimensions mutable breaks this and must re-seed the baseline.
// #2071: the guest_readable() below is the authorship baseline's gate, and it runs for EVERY
// registered buffer on EVERY sceVideoOutRegisterBuffers, while holding g_display_mx -- the lock
// sceVideoOutSubmitFlip blocks on.
//
// On a mapping-registry HIT it is an interval lookup and costs nothing. On a MISS it falls through
// to the OS probe: one pipe write+read per 4 KiB page on Linux (~8,100 syscall pairs for a 3840x2160
// buffer), or a VirtualQuery walk on Windows. And a miss does not amortise -- registration does not
// run inside a submit scope, so cache_guest_readable_range declines to populate the persistent cache
// and a re-registering title re-pays every time.
//
// That was recorded as UNMEASURED rather than shown-free, so measure it instead of guessing: the two
// outcomes differ by orders of magnitude in wall time, which is a discriminator that needs no access
// to the cache internals. A slow seed announces itself; a fast one costs one clock read per
// registration, and registrations are rare.
uint64_t g_videoout_seed_calls = 0, g_videoout_seed_slow = 0;
double g_videoout_seed_ms = 0.0;

void videoout_seed_authorship_locked(int slot, uint64_t address, uint32_t width, uint32_t height) {
    g_display.buffer_digest[slot] = 0;
    g_display.buffer_digest_valid[slot] = 0;
    g_display.buffer_authored[slot] = 0;
    const uint64_t pixels = (uint64_t)width * height;
    if (!address || !pixels || pixels > UINT32_MAX / 4) return;
    const uint32_t bytes = (uint32_t)(pixels * 4);
    const auto seed_t0 = std::chrono::steady_clock::now();
    const bool readable = gpu::guest_readable(address, bytes);
    const double seed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - seed_t0).count();
    ++g_videoout_seed_calls;
    g_videoout_seed_ms += seed_ms;
    // 1 ms is far above a registry hit and far below a full-buffer page walk, so it separates the
    // two without asserting what either costs.
    if (seed_ms > 1.0) {
        ++g_videoout_seed_slow;
        if (g_videoout_seed_slow <= 8)
            fprintf(stderr, "[videoout] scanout readability probe took %.2f ms for slot %d "
                            "(%ux%u, %u bytes) -- this is the mapping-registry MISS path, under "
                            "g_display_mx (#2071)\n", seed_ms, slot, width, height, bytes);
    }
    // State the DENOMINATOR, capped. "0 slow probes" is worth nothing without the number of seeds
    // it is 0 out of -- that is the same empty-domain zero this issue's own "unmeasured, not
    // shown-free" wording is guarding against.
    if (g_videoout_seed_calls <= 4)
        fprintf(stderr, "[videoout] scanout baseline seed #%llu: %.3f ms (%ux%u); slow so far %llu, "
                        "total %.3f ms (#2071)\n",
                (unsigned long long)g_videoout_seed_calls, seed_ms, width, height,
                (unsigned long long)g_videoout_seed_slow, g_videoout_seed_ms);
    if (!readable) return;
    g_display.buffer_digest[slot] = videoout_content_digest(address, bytes);
    g_display.buffer_digest_valid[slot] = 1;
}

// Register ONE scanout slot. Both `sceVideoOutRegisterBuffers` and `sceVideoOutRegisterBuffers2`
// used to carry their own copy of this body, and the copies were identical -- which is exactly how
// a diagnostic added to one path silently misses the other. #2790 hit that: a scanout report added
// to the RegisterBuffers loop printed nothing for Sonic Frontiers, because this title (like every
// Gen5 title) registers through RegisterBuffers2. One body, both callers, so the next addition
// cannot land on only half the titles.
//
// The report is UNGATED and deliberately so, following the `[vo] display:` line above: these are the
// addresses the guest will flip, and every "why is the picture wrong" investigation eventually needs
// them -- a display buffer and a same-size intermediate are both `width*height*4` bytes, so size
// alone cannot tell them apart, and without this line the only way to learn them is to instrument
// the emulator mid-investigation.
//
// It carries its own cap rather than relying on "a boot registers a handful of slots", because that
// is a claim about the titles seen so far and not a property of the API: nothing stops a guest
// re-registering a set on every mode change, and an ungated per-call line would then be unbounded
// stderr on a path nobody is watching. The cap is generous enough that a title with several sets
// still reports all of them, and the suppression announces itself once so a truncated log is never
// mistaken for a complete one.
static void videoout_register_buffer_slot_locked(int slot, int set, uint64_t address,
                                                 const DisplayConfig::SetConfig& config,
                                                 const char* via) {
    g_display.buffer_addr[slot] = address;
    g_display.buffer_set[slot] = (uint8_t)(set + 1);
    uint64_t generation = ++g_display.next_generation;
    if (generation == 0) generation = ++g_display.next_generation;
    g_display.buffer_generation[slot] = generation;
    // State this buffer's linear row pitch to every reader and writer of its guest memory (compute
    // storage writeback, graphics and compute sampled reads), the same pitch the presenter uses.
    const uint32_t pitch_bytes = std::max(config.pitch_pixels, config.width) * 4u;
    const bool linear =
        !gpu::tile_mode_is_tiled(gpu::videoout_scanout_tile_mode(config.tiling_mode, 4));
    if (linear)   // only linear lookups consult the registry; a tiled buffer states no row pitch
        gpu::register_guest_linear_texture_layout(address, (size_t)pitch_bytes * config.height,
                                                  pitch_bytes);
    videoout_seed_authorship_locked(slot, address, config.width, config.height);
    static unsigned reported = 0;          // guarded by the registry lock, like everything here
    constexpr unsigned kReportCap = 64;
    if (reported < kReportCap) {
        ++reported;
        std::fprintf(stderr,
                     "[videoout] scanout buffer[%d] set=%d addr=0x%llx %ux%u fmt=0x%llx tile=%u "
                     "pitch=%u bytes=%llu gen=%llu via=%s\n",
                     slot, set, (unsigned long long)address, config.width, config.height,
                     (unsigned long long)config.pixel_format, (unsigned)config.tiling_mode,
                     linear ? pitch_bytes : 0u,
                     (unsigned long long)config.width * (unsigned long long)config.height * 4ull,
                     (unsigned long long)generation, via);
        if (reported == kReportCap)
            std::fprintf(stderr,
                         "[videoout] scanout buffer report capped at %u; further registrations are "
                         "silent\n", kReportCap);
    }
}

// True when this buffer's contents have been observed to differ from its registration baseline.
// Sticky, so a title whose frame N happens to match the baseline does not lose authorship it has
// already demonstrated. Requires the registry lock.
bool videoout_buffer_authored_locked(const VideoOutBufferSnapshot& buffer, size_t bytes) {
    const int slot = buffer.buffer_index;
    if (slot < 0 || slot >= 16) return false;
    if (g_display.buffer_generation[slot] != buffer.generation) return false;
    if (g_display.buffer_authored[slot]) return true;
    if (!g_display.buffer_digest_valid[slot]) return false;
    if (videoout_content_digest(buffer.address, bytes) == g_display.buffer_digest[slot])
        return false;
    g_display.buffer_authored[slot] = 1;
    return true;
}

} // namespace

// #2071 measurement hook: how many scanout authorship baselines were seeded, how many took the slow
// mapping-registry-MISS path, and the total wall time inside the readability gate. Reported so a
// run can state "the miss path is dead here" as a number rather than as an absence of complaints.
extern "C" void prosper_videoout_seed_stats(unsigned long long* calls, unsigned long long* slow,
                                            double* total_ms) {
    if (calls)    *calls    = g_videoout_seed_calls;
    if (slow)     *slow     = g_videoout_seed_slow;
    if (total_ms) *total_ms = g_videoout_seed_ms;
}

bool videoout_select_buffer(int buffer_index, VideoOutBufferSnapshot& out,
                            uint64_t source_flip_seq) {
    std::lock_guard<std::mutex> lk(g_display_mx);
    if (!videoout_buffer_snapshot_locked(buffer_index, out)) return false;
    g_display.front_index = buffer_index;
    g_display.front_generation = out.generation;
    g_display.front_flip_seq = source_flip_seq;
    out.source_flip_seq = source_flip_seq;
    return true;
}

bool videoout_front_snapshot(VideoOutBufferSnapshot& out) {
    std::lock_guard<std::mutex> lk(g_display_mx);
    return videoout_front_snapshot_locked(out);
}

bool videoout_display_snapshot(VideoOutBufferSnapshot& out) {
    out = {};
    std::lock_guard<std::mutex> lk(g_display_mx);
    if (!g_display.configured) return false;
    out.pixel_format = g_display.pixel_format;
    out.width = g_display.width;
    out.height = g_display.height;
    out.tiling_mode = g_display.tiling_mode;
    return true;
}

int videoout_front_index() {
    std::lock_guard<std::mutex> lk(g_display_mx);
    VideoOutBufferSnapshot out;
    return videoout_front_snapshot_locked(out) ? out.buffer_index : -1;
}

void videoout_reset_front() {
    std::lock_guard<std::mutex> lk(g_display_mx);
    g_display.front_index = -1;
    g_display.front_generation = 0;
    g_display.front_flip_seq = 0;
}

bool videoout_copy_buffer(const VideoOutBufferSnapshot& expected, std::vector<uint8_t>& out) {
    if (size_t pending = 0; videoout_buffer_bytes(expected, pending))
        host::await_pending_gpu_writes(expected.address, pending);   // not under the lock
    std::lock_guard<std::mutex> lk(g_display_mx);
    VideoOutBufferSnapshot current;
    if (!videoout_buffer_snapshot_locked(expected.buffer_index, current) ||
        current.generation != expected.generation) return false;
    size_t bytes = 0;
    if (!videoout_buffer_bytes(current, bytes)) return false;
    out.resize(bytes);
    videoout_copy_pixels_locked(out.data(), current, bytes);
    return true;
}

bool videoout_copy_front_buffer(std::vector<uint8_t>& out, VideoOutBufferSnapshot& metadata) {
    std::lock_guard<std::mutex> lk(g_display_mx);
    if (!videoout_front_snapshot_locked(metadata)) return false;
    size_t bytes = 0;
    if (!videoout_buffer_bytes(metadata, bytes)) return false;
    out.resize(bytes);
    videoout_copy_pixels_locked(out.data(), metadata, bytes);
    return true;
}

size_t videoout_copy_front_buffer(void* dst, size_t dst_cap, VideoOutBufferSnapshot* metadata) {
    if (!dst) return 0;
    std::lock_guard<std::mutex> lk(g_display_mx);
    VideoOutBufferSnapshot current;
    if (!videoout_front_snapshot_locked(current)) return 0;
    size_t bytes = 0;
    if (!videoout_buffer_bytes(current, bytes) || dst_cap < bytes) return 0;
    videoout_copy_pixels_locked(static_cast<uint8_t*>(dst), current, bytes);
    if (metadata) *metadata = current;
    return bytes;
}

namespace {
// Is it safe to read the swizzle footprint's TAIL — the bytes past width*height*4?
//
// For a tiled surface the footprint is larger than the nominal image, and those extra bytes are not
// bottom padding: they hold real texels of the last block row, so truncating the read visibly costs
// the bottom-right of the picture (measured on a 3840x2160 scanout, the bottom-right 1024x48 drops
// to half its non-black pixels). Reading them has to be EARNED, and two independent facts are
// required because each covers the other's blind spot:
//
//   1. The guest's own registration. A VideoOut set's buffers are one surface apart, so the
//      smallest positive distance between two registered addresses is a lower bound on what each of
//      them owns. Fewer than two registered buffers proves nothing about what follows the last one.
//   2. One registered guest mapping contains the whole padded range. Fact 1 alone is satisfied by
//      two buffers allocated SEPARATELY that merely happen to land far apart while each owns only
//      width*height*4 — at 4K that is a ~240 KiB silent over-read into an unrelated object. The
//      page probe (`gpu::guest_readable`) cannot rule that out either: it answers "are these pages
//      mapped", and an adjacent mapping passes. `guest_readable_mapping_containing` answers the
//      strictly stronger question — does ONE registered mapping span the entire range — which is
//      what the claim actually needs. (#2026 review, finding N2.)
//
// Requires the registry lock.
bool videoout_footprint_provable_locked(const VideoOutBufferSnapshot& current, size_t tiled_bytes) {
    if (!tiled_bytes || current.address > UINT64_MAX - tiled_bytes) return false;
    uint64_t stride = UINT64_MAX;
    for (int i = 0; i < 16; ++i) {
        if (!g_display.buffer_set[i] || !g_display.buffer_addr[i]) continue;
        for (int j = i + 1; j < 16; ++j) {
            if (!g_display.buffer_set[j] || !g_display.buffer_addr[j]) continue;
            const uint64_t a = g_display.buffer_addr[i], b = g_display.buffer_addr[j];
            const uint64_t d = a > b ? a - b : b - a;
            if (d) stride = std::min(stride, d);
        }
    }
    if (stride == UINT64_MAX || stride < tiled_bytes) return false;
    host::GuestReadableRange mapping{};
    return host::guest_readable_mapping_containing(current.address, current.address + tiled_bytes,
                                                   mapping);
}
} // namespace

// Read the flipped scanout as an IMAGE rather than as bytes: copy its guest memory, de-swizzle it
// according to the tiling mode the guest registered with it, and convert it from the registered
// pixel format, so `out.pixels` is always linear width*height*4 RGBA (#4686).
//
// The three copies above are deliberately raw — they are the "hand me those bytes" primitive, and a
// diagnostic that dumps guest memory wants exactly that. Every consumer that treats the result as
// PIXELS needs this one instead. A TILE-mode scanout read linearly is horizontal-band noise, which
// is what prosper published for such titles before #1968: the registry had recorded the tiling mode
// all along and no reader consulted it.
//
// The work is split so that only what MUST be under the registry lock is: sceVideoOutSubmitFlip
// takes the same lock, so every byte touched inside it is a byte the guest's own flip path waits on.
// Allocating and zeroing the staging buffer (33 MB for a 4K scanout) happens unlocked; the lock
// covers the copy — which cannot leave it, because the lease is what stops UnregisterBuffers
// freeing the backing mid-read — plus the cheap registration re-check and the authorship digest.
// The re-check is not ceremony: the geometry read in phase 1 sizes the buffer, and a flip or a
// re-registration in between would otherwise let a differently shaped surface be copied into it.
//
// `bytes_per_texel` is 4 throughout, which is the same assumption videoout_buffer_bytes already
// makes for every registered surface; videoout_scanout_tile_mode fails closed for anything else, so
// a future non-32-bpp display format degrades to the straight copy rather than mis-de-swizzling.
bool videoout_read_front_linear(VideoOutLinearRead& out) {
    out = VideoOutLinearRead{};

    VideoOutBufferSnapshot meta;
    size_t linear_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(g_display_mx);
        if (!videoout_front_snapshot_locked(meta) || !videoout_buffer_bytes(meta, linear_bytes))
            return false;
    }
    const uint32_t tile_mode = gpu::videoout_scanout_tile_mode(meta.tiling_mode, 4);
    const bool tiled = gpu::tile_mode_is_tiled(tile_mode);
    const size_t footprint =
        tiled ? gpu::tiled_surface_bytes(meta.width, meta.height, tile_mode, 0, 4) : linear_bytes;
    if (footprint < linear_bytes) return false;

    std::vector<uint8_t> raw(footprint, 0);

    size_t read_bytes = linear_bytes;
    host::await_pending_gpu_writes(meta.address, footprint);   // not under the lock: flips take it
    {
        std::lock_guard<std::mutex> lk(g_display_mx);
        VideoOutBufferSnapshot current;
        if (!videoout_front_snapshot_locked(current) || current.address != meta.address ||
            current.generation != meta.generation || current.width != meta.width ||
            current.height != meta.height || current.tiling_mode != meta.tiling_mode)
            return false;
        if (footprint > linear_bytes && videoout_footprint_provable_locked(current, footprint)) {
            read_bytes = footprint;
            out.padded_footprint = true;
        }
        if (tiled || read_bytes != linear_bytes)
            std::memcpy(raw.data(), reinterpret_cast<const void*>((uintptr_t)current.address),
                        read_bytes);
        else
            videoout_copy_pixels_locked(raw.data(), current, linear_bytes);
        out.guest_authored = videoout_buffer_authored_locked(current, linear_bytes);
    }
    // Host-copy accounting (#3891): the read out of guest memory and, below, its de-swizzle are
    // both the guest-scanout site, not `detile`, so a host-copy alarm raised by the CPU present
    // fallback names the present path. Noted outside the registry lock (the clock read is the
    // census's cost, and the guest's flip path waits on that lock).
    diagnostics::note_transfer(diagnostics::Transfer::GuestScanout, read_bytes);

    out.metadata = meta;
    // Guest bytes are in the buffer's own pixel format; callers present RGBA8 (#4686). The readers that
    // present these pixels decline a buffer the renderer owns, so what they show was written by the
    // guest: by the CPU, or by a compute store routed through its T# DST_SEL.
    const VideoOutComponentOrder order = videoout_component_order(meta.pixel_format);
    // The R/B swap is one more full pass over the image; charge it to the same site on both paths,
    // and only when it runs (#4686 N3).
    auto to_rgba = [&] {
        if (order != VideoOutComponentOrder::Bgra8) return;
        videoout_guest_bytes_to_rgba(out.pixels, order);
        diagnostics::note_transfer(diagnostics::Transfer::GuestScanout, out.pixels.size());
    };
    if (!tiled) {
        raw.resize(linear_bytes);
        out.pixels = std::move(raw);
        to_rgba();
        return true;
    }
    out.pixels.assign(linear_bytes, 0);
    {
        const diagnostics::TransferAttributionScope as_scanout(diagnostics::Transfer::GuestScanout);
        gpu::detile_surface(out.pixels.data(), raw.data(), meta.width, meta.height, tile_mode, 0, 4);
    }
    to_rgba();
    return true;
}

namespace { bool evlog() { static int v = getenv("PROSPER_EVLOG") ? 1 : 0; return v; } }

namespace {
// Seconds since the first FLIP event (this counter's own first call, not the first evlog
// line of any kind), for the pacing reports. A flip line without a timestamp
// records THAT a flip happened but not WHEN, so the interval distribution -- the thing that
// separates a hard pacer from a tick-quantized wait from work-bound production -- cannot be
// formed at all. flip_pacing_report.py has always read a t= field here and this emitter never
// wrote one, so it parsed zero flips from every real run and reported that as 'nothing to
// pace' (#3452). steady_clock, not system_clock: this is an interval timebase and must not step.
double evlog_seconds() {
    static const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
} // namespace
// Implemented in hle_kernel_time.cpp (the equeue backend). Register a flip/vblank event source so the
// ~60 Hz pump posts events into the given equeue; the game's WaitEqueue then returns them.
void prosper_eq_add_flip(uint64_t eq, int64_t ident, uint64_t udata);
void prosper_eq_add_vblank(uint64_t eq, int64_t ident, uint64_t udata);
void prosper_eq_add_eop(uint64_t eq, int64_t id, uint64_t udata);
void prosper_eq_trigger_flip(int64_t flip_arg);   // fire flip-completion events (data=flipArg)
// sceGnmAddEqEvent / GraphicsAddEqEvent (NID b0xyllnVY-I): register a GPU EOP/compute-ring completion
// event source on an equeue. Mirrors shadPS4 sceGnmAddEqEvent (id=GfxEop=0x40 for gfx). The submit path
// (hle_agc.cpp) fires prosper_eq_trigger_eop() on completion. NOTE: our target (The Messenger) never
// calls this — it uses the flip path + sync_on_address semaphores — so this is inert for it, but it is
// the correct, ref-validated behavior for the general case and lets test_equeue_events verify the path.
HLE(g_gnm_add_eq_event) {   // (eq, id, udata)
    if (evlog()) fprintf(stderr, "[ev] GnmAddEqEvent eq=0x%llx id=0x%llx udata=0x%llx\n",
        (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2);
    prosper_eq_add_eop(a0, (int64_t)a1, a2);
    return 0;
}
// sceAgcDriverAddEqEvent (NID w2rJhmD+dsE) — the libSceAgc DRIVER path's GPU-completion event
// registration (the Agc analogue of sceGnmAddEqEvent; this title uses the Agc path, not Gnm — the
// note above about GnmAddEqEvent being inert for The Messenger holds, but the game DOES register its
// completion source through THIS call, on its UnityFTMFlipQueue + "EOP QUEUE"). It was a trace-only
// stub, so no source was ever registered and those queues starved (the FTM dispatcher polled an empty
// queue forever). Wire it to the same EOP backend that agc_driver_submit_dcb fires on each submit.
// Diagnosis + fix from PR #29. CONFIDENCE: MED — a0=equeue confirmed by the equeue-name trace; the
// (id, udata) arg mapping mirrors the Gnm variant.
HLE(g_agc_add_eq_event) {   // (eq, id, udata, ...)
    if (evlog()) fprintf(stderr, "[ev] AgcDriverAddEqEvent eq=0x%llx id=0x%llx udata=0x%llx\n",
        (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2);
    prosper_eq_add_eop(a0, (int64_t)a1, a2);
    return 0;
}
HLE(g_vo_open) {
    gfx_tick();
    std::lock_guard<std::mutex> lk(g_vo_handle_mx);
    const int32_t handle = ++g_vo_handle + 0x1000;
    g_vo_handles.insert(handle);
    return (uint64_t)(int64_t)handle;
}
HLE(g_vo_close) {
    bool last = false;
    {
        std::lock_guard<std::mutex> lk(g_vo_handle_mx);
        if (g_vo_handles.erase((int32_t)a0) != 1) return kVoErrorInvalidHandle;
        last = g_vo_handles.empty();
    }
    if (last) {
        // With no VideoOut port left, the display buffers' stated row pitches no longer describe
        // anything the presenter reads; retire them so reused memory does not inherit them.
        std::lock_guard<std::mutex> lk(g_display_mx);
        for (int i = 0; i < 16; ++i)
            if (g_display.buffer_set[i])
                gpu::unregister_guest_linear_texture_layout(g_display.buffer_addr[i]);
    }
    return 0;
}
// sceVideoOutAddFlipEvent(eq, handle, udata): register a flip-completion event source on an equeue.
HLE(g_vo_addflipevent) {
    VideoOutHandleGuard handle(a1);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    if (evlog()) fprintf(stderr, "[ev] AddFlipEvent eq=0x%llx handle=0x%llx udata=0x%llx\n",
        (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2);
    prosper_eq_add_flip(a0, (int64_t)(int32_t)a1, a2);
    return 0;
}
HLE(g_vo_addvblankevent) {
    VideoOutHandleGuard handle(a1);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    if (evlog()) fprintf(stderr, "[ev] AddVblankEvent eq=0x%llx handle=0x%llx udata=0x%llx\n",
        (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2);
    prosper_eq_add_vblank(a0, (int64_t)(int32_t)a1, a2);
    return 0;
}
// sceVideoOutGetBufferLabelAddress (OcQybQejHEY): return the stable array whose 16 u64 entries
// coordinate EOP flip ownership between the guest and VideoOut completion path.
HLE(g_vo_get_buffer_label_address) {
    if (!a1)
        return (uint64_t)(int64_t)(int32_t)0x80290002;  // SCE_VIDEO_OUT_ERROR_INVALID_ADDRESS
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    *(uintptr_t*)(uintptr_t)a1 = (uintptr_t)g_buffer_labels;
    return 16;
}
// sceVideoOutSetFlipRate (CBiu4mCE1DA): remember the port's requested divisor. Presentation is
// synchronous today, but callers must still observe the documented validation/state contract.
HLE(g_vo_set_flip_rate) {
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    const int32_t rate = (int32_t)a1;
    if (rate < 0 || rate > 2)
        return (uint64_t)(int64_t)(int32_t)0x80290001;  // SCE_VIDEO_OUT_ERROR_INVALID_VALUE
    std::lock_guard<std::mutex> lk(g_flip_mx);
    // A title's requested divisor is the only guest-side statement of its intended cadence
    // (0=60, 1=30, 2=20 Hz). It is set rarely, so log every change: a performance comparison
    // needs the title's own target, not an assumed 60.
    if (evlog() && rate != g_flip_rate)
        fprintf(stderr, "[ev] SetFlipRate rate=%d (target %d Hz)\n", (int)rate, 60 / (rate + 1));
    g_flip_rate = rate;
    prosper::diagnostics::perf::set_guest_flip_rate(rate);   // #3891: the alarms' frame budget
    return 0;
}
HLE(g_vo_submitflip)  {
    // #3891: close the alarm window BEFORE any VideoOut lock. A window close evaluates rules and
    // writes stderr/JSONL; under g_vo_handle_mx that would block every other VideoOut call (the
    // #3879 class) and charge the engine's own I/O to hle-blocking-wait.
    prosper::diagnostics::perf::on_guest_flip();
    std::lock_guard<std::mutex> flip_serial(g_flip_pace_mx);   // first: see g_flip_pace_mx
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    if (evlog()) fprintf(stderr, "[ev] SubmitFlip t=%.6f handle=0x%llx bufidx=%lld flipmode=0x%llx fl013arg=0x%llx\n",
                         evlog_seconds(), (unsigned long long)a0, (long long)(int32_t)a1, (unsigned long long)a2, (unsigned long long)a3);
    const int32_t buffer_index = (int32_t)a1;
    if (buffer_index < -1 || buffer_index > 15)
        return (uint64_t)(int64_t)(int32_t)0x8029000a;  // SCE_VIDEO_OUT_ERROR_INVALID_INDEX
    const uint64_t source_flip_seq = flip_advance(buffer_index, (int64_t)a3);
    // The pacing sleep runs OUTSIDE the handle guard, as sceVideoOutWaitVblank's already does: holding
    // g_vo_handle_mx across a ~16 ms sleep serialized every other VideoOut call in the process behind
    // the flipper. Measured on The Messenger (2026-09-27): its main thread spent 85% of wall time
    // blocked in sceVideoOutSetFlipRate (avg 14.2 ms per call) waiting for exactly this (#3873).
    // Flips stay serialized with each other through g_flip_pace_mx, held for the whole function.
    // The handle is re-validated after the sleep, so a Close that lands during it still retires the
    // handle before anything is presented through it. The flip status has already advanced by then,
    // so the call reports success and simply presents nothing, matching its side effects.
    handle.release();
    flip_pace_wait();
    VideoOutHandleGuard presenting(a0);
    if (!presenting.valid()) return 0;
    gpu::present_flip(buffer_index, (int64_t)a3, source_flip_seq);
    prosper_eq_trigger_flip((int64_t)a3);   // flip completed (synchronous): fire the flip event
    return 0;
}
// The GPU-side flip: an in-stream SetFlip packet (agc_dcb_set_flip) processed by the CommandProcessor.
// This is how the game actually flips each frame — it queues the flip in the Dcb rather than calling
// sceVideoOutSubmitFlip. The GPU reaching the packet IS the flip moment (our fold is synchronous), and
// it must advance the SAME flip status (count/flipArg/currentBuffer) that GetFlipStatus reports:
// Unity's frame pacer polls for its submitted flipArg to complete before building the next frame, so
// dropping this packet stalls the game at one rendered frame forever.
// Guest flip -> "is there a frame to publish?", for a title that composites with COMPUTE and never
// draws. The live renderer owns the decision and the publish, so core reaches it through a
// REGISTERED HOOK rather than by naming a frontend symbol.
//
// This used to be a weak declaration called through a null check, which links on ELF and does NOT
// link on Mach-O: a weak *declaration* with no definition there is still an undefined symbol
// (`weak_import` is the Mach-O spelling), so every tool that links prosper_core WITHOUT a frontend
// failed at link time -- `nid_census`, on the macOS x86_64 job only. A registered pointer needs no
// per-platform attribute and is the pattern the rest of this boundary already uses.
static std::atomic<void (*)(uint64_t)> g_flip_publish_hook{nullptr};
extern "C" void prosper_vo_set_flip_publish_hook(void (*fn)(uint64_t)) {
    g_flip_publish_hook.store(fn, std::memory_order_release);
}
extern "C" void prosper_vo_flip_from_gpu(uint32_t handle, int32_t bufidx, uint32_t flip_mode, int64_t flip_arg) {
    prosper::diagnostics::perf::on_guest_flip();   // #3891: before any VideoOut lock (see SubmitFlip)
    std::lock_guard<std::mutex> flip_serial(g_flip_pace_mx);   // first: see g_flip_pace_mx
    VideoOutHandleGuard live_handle(handle);
    if (!live_handle.valid()) return;
    // t= leads the payload so the pacing report's existing anchor matches. The parser is
    // position-tolerant now, but keeping the field first costs nothing and stays compatible.
    if (evlog()) fprintf(stderr, "[ev] GpuFlip t=%.6f handle=0x%x bufidx=%d mode=0x%x fliparg=0x%llx\n",
                         evlog_seconds(), handle, bufidx, flip_mode,
                         (unsigned long long)flip_arg);
    const uint64_t source_flip_seq = flip_advance(bufidx, flip_arg);
    // Pace outside the handle guard and re-validate after, for the reason given in g_vo_submitflip.
    live_handle.release();
    flip_pace_wait();
    VideoOutHandleGuard presenting(handle);
    if (!presenting.valid()) return;
    gpu::present_flip(bufidx, flip_arg, source_flip_seq);
    // A title that composites with COMPUTE and never draws produces no graphics span, and every
    // publish decision — including the guest-scanout fallback written for exactly that case — sits
    // behind one. Give the flip itself a chance to publish. Null until a frontend registers, so a
    // build without the live renderer does nothing here. Default off (PROSPER_FLIP_GUEST_SCANOUT),
    // and inert once the renderer has produced any frame of its own.
    if (auto* publish = g_flip_publish_hook.load(std::memory_order_acquire))
        publish(prosper_vo_flip_count());
    prosper_eq_trigger_flip(flip_arg);     // flip completed (synchronous): fire the flip event
}
HLE(g_vo_flippending) {
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    if (evlog()) fprintf(stderr, "[ev] IsFlipPending\n");
    return 0;  // never pending in the synchronous present model
}
HLE(g_vo_flipstatus)  { // (handle, SceVideoOutFlipStatus* status): report our simulated flip count.
    // This title uses the legacy 0x40-byte SceVideoOutFlipStatus ABI; the newer native PS5 0x80
    // object is a distinct generation. Public PS5 compatibility code plus the captured caller pin
    // these offsets. Writing more than 0x40 smashes the caller's stack canary. CONFIDENCE: HIGH.
    if (!a1)
        return (uint64_t)(int64_t)(int32_t)0x80290002;  // SCE_VIDEO_OUT_ERROR_INVALID_ADDRESS
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    uint8_t* s = (uint8_t*)(uintptr_t)a1; memset(s, 0, 0x40);
    uint64_t cnt, process_time, tsc, submit_tsc;
    int64_t arg;
    int32_t buf;
    { std::lock_guard<std::mutex> lk(g_flip_mx);   // one coherent completion snapshot
      cnt = g_flip_count; process_time = g_last_flip_process_time; tsc = g_last_flip_tsc;
      arg = g_last_flip_arg; submit_tsc = g_last_submit_tsc; buf = g_current_buffer; }
    *(uint64_t*)(s + 0x00) = cnt;          // count
    *(uint64_t*)(s + 0x08) = process_time; // processTime (microseconds)
    *(uint64_t*)(s + 0x10) = tsc;          // tsc (shared 1 GHz guest clock)
    *(int64_t*) (s + 0x18) = arg;          // flipArg
    *(uint64_t*)(s + 0x20) = submit_tsc;   // submitTsc (same instant: synchronous completion)
    // reserved0@0x28, gcQueueNum@0x30, and flipPendingNum@0x34 stay zero: no queued work.
    *(int32_t*) (s + 0x38) = buf;          // currentBuffer
    return 0;
}
// SceVideoOutResolutionStatus (0x30 bytes): report a real panel instead of the previous all-zero
// display, and initialize flags/reserved0/reserved1 rather than leaking caller garbage.
//
// This is half of what #3017 is about -- what the title READS. The other half is what actually
// paces it (the vblank grid below). Both now come from advertised_display_mode(), so a title that
// reads this struct and paces to it is paced at the rate this struct reports.
HLE(g_vo_resstatus)   {
    if (!a1)
        return (uint64_t)(int64_t)(int32_t)0x80290002;  // SCE_VIDEO_OUT_ERROR_INVALID_ADDRESS
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    const auto& display = advertised_display_mode();
    uint8_t* s = (uint8_t*)(uintptr_t)a1; memset(s, 0, 0x30);
    *(uint32_t*)(s + 0x00) = display.width;   *(uint32_t*)(s + 0x04) = display.height;  // full w/h
    *(uint32_t*)(s + 0x08) = display.width;   *(uint32_t*)(s + 0x0c) = display.height;  // pane w/h
    *(uint64_t*)(s + 0x10) = display.refresh_enum;
    *(float*)   (s + 0x18) = 50.0f;                                      // screen size (inch)
    return 0;
}

// The monotonic vblank timebase shared by sceVideoOutGetVblankStatus's `count` and
// sceVideoOutWaitVblank's wake-up boundary. They MUST share it in PHASE, not merely in period: a
// game that waits for a vblank and then reads the count has to observe the tick it just waited for,
// which is a statement about where the boundaries fall, not about how far apart they are. Anchored
// on first use so both are process-relative, exactly as the previous status-only anchor was.
//
// It is no longer a second clock. hle_kernel_time.cpp's `vblank_pump` -- the thread that posts the
// VideoOut vblank kevent to registered equeues -- used to run its own `nanosleep(16666667)` loop
// at 60.000 Hz and its own phase, so the kevent stream and this grid disagreed in BOTH period and
// phase, and this comment recorded aligning them as an open follow-up. #3024 closed it: the pump
// now derives its schedule from the two accessors published just below, so there is one origin and
// one period in the process. The alignment is therefore asserted here on purpose -- it is what the
// pump computes from, not a hope about two constants matching.
// Internal linkage on purpose: the "epoch before now" ordering invariant below is only
// enforceable by reading this one file, so nothing outside it may reach these DIRECTLY. The
// two `extern "C"` accessors further down publish the origin and the period as VALUES, so no
// caller can retarget the grid.
//
// But the FIRST caller does set where it starts, and after #3024 that caller is usually the
// kevent pump. `vblank_epoch_ns()` is a first-use-anchored static, and the pump's read at
// hle_kernel_time.cpp reaches it as soon as a title registers a vblank OR A FLIP event (both
// call the same ensure_pump) -- typically before the title's first GetVblankStatus or
// WaitVblank call. So the epoch is now normally anchored at event registration rather than at
// the first guest status query, which
// moves GetVblankStatus's first `count` and processTime's baseline, and shifts WaitVblank's
// wake instants in PHASE with them (they derive from the same t0). That is a deliberate
// consequence on every platform, not only Windows, and it is more faithful -- the epoch now
// tracks when the title started caring about vblanks rather than when it first asked -- but
// it is a change, and a comment claiming callers cannot move the grid would have hidden it.
namespace {
// The vblank period, derived from the SAME resolved mode the status struct reports (#3017). It was
// a hardcoded 16683350 ns beside a separately hardcoded refresh enumerant, so changing one without
// the other would pace a title at a rate it does not believe it is in -- the exact failure this
// issue names. Reading both off one object makes that unrepresentable rather than merely avoided.
// Still constant for the process: advertised_display_mode() resolves once.
uint64_t vblank_period_ns() { return advertised_display_mode().vblank_period_ns; }
// Deterministic clock used only by test_videoout's phase-integration check. Zero leaves the
// production steady clock and sleep path untouched. Keeping the seam here, underneath both public
// HLE calls, lets the test prove their shared grid without making host scheduler latency part of
// the assertion.
std::atomic<uint64_t> g_vblank_test_now_ns{0};
uint64_t vblank_now_ns() {
    const uint64_t test_now = g_vblank_test_now_ns.load(std::memory_order_relaxed);
    if (test_now) return test_now;
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
uint64_t vblank_epoch_ns() { static const uint64_t t0 = vblank_now_ns(); return t0; }
void vblank_sleep_until_ns(uint64_t deadline_ns) {
    if (g_vblank_test_now_ns.load(std::memory_order_relaxed)) {
        g_vblank_test_now_ns.store(deadline_ns, std::memory_order_relaxed);
        return;
    }
    // NOT std::this_thread::sleep_until: on Windows that is one ::Sleep(ms), which the system timer
    // period quantizes to ~15.6 ms steps, so this ~16.68 ms wait cost ~31 ms and paced a title's
    // display thread at ~32 Hz (#1765). host::sleep_until_steady_ns keeps the deadline semantics and
    // picks a primitive that does not inherit that period; on POSIX it still is sleep_until.
    host::sleep_until_steady_ns(deadline_ns);
}
}  // namespace

// The kernel equeue vblank pump (hle_kernel_time.cpp) schedules on THIS grid, so the kevent
// stream and the vblank status/wait paths above become one clock in both phase and period.
// They were two drifting clocks before -- the follow-up this file records at its own timebase
// comment ("aligning them is a real follow-up; asserting they are aligned is wrong"). Sharing
// the origin and the period here is what closes it (#3024).
extern "C" uint64_t prosper_vo_vblank_grid_origin_ns() { return vblank_epoch_ns(); }
extern "C" uint64_t prosper_vo_vblank_period_ns() { return vblank_period_ns(); }

extern "C" void prosper_vo_set_vblank_now_for_test(uint64_t now_ns) {
    g_vblank_test_now_ns.store(now_ns, std::memory_order_relaxed);
}

// sceVideoOutGetVblankStatus (SceVideoOutVblankStatus, 0x28 bytes — Kyty VideoOut.cpp:94:
// u64 count @0, u64 processTime @8, u64 tsc @0x10, u64 reserved @0x18, u8 flags @0x20).
// The count is derived from a monotonic ~59.94 Hz timebase — the previous ++g_vblank_count
// advanced once per CALL, so a poll loop saw a "vblank" on every poll (uncapped pacing) and the
// counter disagreed arbitrarily with the real 60 Hz equeue vblank pump.
HLE(g_vo_vblankstatus) {
    if (!a1)
        return (uint64_t)(int64_t)(int32_t)0x80290002;  // SCE_VIDEO_OUT_ERROR_INVALID_ADDRESS
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    uint8_t* s = (uint8_t*)(uintptr_t)a1; memset(s, 0, 0x28);
    // Anchor BEFORE sampling: on the very first call the epoch IS this instant, and sampling `ns`
    // first would make t0 the later of the two and underflow (ns - t0).
    const uint64_t t0 = vblank_epoch_ns();               // process-relative, first-use anchored
    const uint64_t ns = vblank_now_ns();
    // A live VideoOut handle has already observed at least one vblank. Returning zero on
    // the first query made Astro Bot compute a frame-rate sample as
    // `(frames * refresh) / (count - previous_count)` with both counts zero and trap on
    // IDIV. Keep the time-based behavior, but number the first process-relative vblank 1.
    *(uint64_t*)(s + 0x00) = 1 + (ns - t0) / vblank_period_ns();  // count: one tick per vblank period
    *(uint64_t*)(s + 0x08) = (ns - t0) / 1000;           // processTime (µs)
    *(uint64_t*)(s + 0x10) = ns;                         // tsc (monotonic ns; matches ReadTsc's unit)
    return 0;
}
// sceVideoOutWaitVblank (j6RaAUlaLv0): block the calling thread until the port's next vertical
// blank, then return 0. This is the CPU-side half of display pacing — the counterpart to the
// vblank kevent source — and titles use it as the whole body of a display/present thread's loop.
//
// It was unregistered, so it fell to the generic unimplemented stub and returned IMMEDIATELY. That
// is not a harmless no-op: the caller is a `for(;;) { WaitVblank(port); ...; }` thread, so instead
// of waking 59.94 times a second it spins one host core flat out and the work it paces (movie
// decode, present, frame timing) runs unbounded. Found on PPSA26414 (R-Type Delta: HD Boosted,
// #1746), whose display thread is exactly that loop.
//
// The wait boundary comes from vblank_epoch_ns()/vblank_period_ns() — the SAME timebase
// sceVideoOutGetVblankStatus reports — so a thread that waits for a vblank and then reads the
// status observes the tick it waited for, not a disagreeing second clock. The handle is validated
// under g_vo_handle_mx and the guard is released BEFORE sleeping: holding it across a ~16 ms sleep
// would serialize every other VideoOut call in the process behind one waiter.
// CONFIDENCE: HIGH that blocking is the behaviour and that returning instantly is wrong, and HIGH
// on the shape (one argument, 0 on success). MED that the argument is an sceVideoOutOpen handle
// rather than a port index: the guest's call site passes exactly one register, but no title has yet
// been observed reaching this call with a handle we can compare against. That matters because the
// reject arm is NEW behaviour — the previous stub returned 0 for everything — so it is made
// fail-visible rather than silent: a title passing something we do not recognise would otherwise
// turn a paced loop into an error spin with nothing printed, which is worse than the original spin.
HLE(g_vo_wait_vblank) {
    { VideoOutHandleGuard handle(a0);
      if (!handle.valid()) {
          static std::atomic<bool> warned{false};
          if (!warned.exchange(true))
              fprintf(stderr, "[vo] sceVideoOutWaitVblank: unknown handle 0x%llx -- returning "
                              "INVALID_HANDLE and NOT waiting. If this repeats, the argument is "
                              "probably not an sceVideoOutOpen handle (see the CONFIDENCE note).\n",
                      (unsigned long long)a0);
          return kVoErrorInvalidHandle;
      } }
    const uint64_t t0 = vblank_epoch_ns();
    const uint64_t now = vblank_now_ns();
    // Next strictly-future boundary: a caller that is already exactly on one still waits a full
    // period, which is what "wait for the NEXT vblank" means.
    const uint64_t period = vblank_period_ns();
    const uint64_t next = t0 + ((now - t0) / period + 1) * period;
    // F5: the deadline crosses into host::sleep_until_steady_ns as a plain nanosecond count, and the
    // duration_cast back to a steady_clock::time_point happens there — see precise_sleep.cpp, which
    // also records why this is not a bare std::this_thread::sleep_until on Windows (#1765).
    vblank_sleep_until_ns(next);
    return 0;
}

// PROSPER_HDR (the frontends' --hdr flag): advertise an HDR-capable display. Default is SDR —
// the common case for prosper users, and the mode whose output path titles tonemap themselves.
// Deliberately uncached: capability queries are boot-time-rare, and tests exercise both modes in
// one process.
static bool prosper_hdr_output() { return getenv("PROSPER_HDR") != nullptr; }

// sceVideoOutGetDeviceCapabilityInfo (SceVideoOutDeviceCapabilityInfo: single u64 capability).
// Default: a plain SDR display (no HDR/BT2020) — capability 0. With PROSPER_HDR, set the
// BT2020/PQ capability bit (0x2 — the Orbis-era SCE_VIDEO_OUT_DEVICE_CAPABILITY_BT2020_PQ value;
// secondary-implementation agreement only, no Gen5 title has been observed reading a different
// bit yet). CONFIDENCE: MED on the exact bit; HIGH that 0 == SDR-only.
HLE(g_vo_devcap) {
    if (!a1)
        return (uint64_t)(int64_t)(int32_t)0x80290002;  // SCE_VIDEO_OUT_ERROR_INVALID_ADDRESS
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    *(uint64_t*)(uintptr_t)a1 = prosper_hdr_output() ? 0x2ull : 0ull;
    return 0;
}

// The 8K output mode. PGA TOUR 2K25 (eboot+0x1660024) allows a buffer 7680 pixels wide if
// sceVideoOutIsOutputSupported answers 1 for it, and 3840 otherwise. CONFIDENCE: MED (one consumer).
constexpr uint64_t kOutputMode8k = 0xd000000aull;

// sceVideoOutIsOutputSupported (Nv8c-Kb+DUM): (handle, mode/feature) -> bool. A standard main-bus
// output supports the queried mode → 1, except 8K: no display we advertise has it.
HLE(g_vo_is_output_supported) {
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    vo_argtrace("IsOutputSupported", a0,a1,a2,a3,a4,a5);
    return a1 == kOutputMode8k ? 0 : 1;
}

// sceVideoOutSetBufferAttribute (i6-sR91Wt-4): initialize the legacy/Gen4 BufferAttribute from
// (attr, pixel_format, tiling_mode, aspect_ratio, width, height, pitch_in_pixel). The ABI object is
// 0x28 bytes: seven u32 fields followed by reserved u32/u64 storage. Size-exact initialization keeps
// reserved bytes deterministic without touching the caller's following object.
HLE7(g_vo_set_buffer_attribute) {
    if (!a0) return 0;
    uint8_t* p = (uint8_t*)(uintptr_t)a0;
    memset(p, 0, 0x28);
    *(uint32_t*)(p + 0x00) = (uint32_t)a1;   // pixel_format
    *(uint32_t*)(p + 0x04) = (uint32_t)a2;   // tiling_mode
    *(uint32_t*)(p + 0x08) = (uint32_t)a3;   // aspect_ratio
    *(uint32_t*)(p + 0x0c) = (uint32_t)a4;   // width
    *(uint32_t*)(p + 0x10) = (uint32_t)a5;   // height
    *(uint32_t*)(p + 0x14) = (uint32_t)a6;   // pitch_in_pixel
    return 0;
}

// sceVideoOutSetBufferAttribute2 (PjS5uASwcV8): fill the caller's VideoOutBufferAttribute2 (0x50
// bytes, Kyty layout) from (attr, pixel_format, tiling_mode, width, height, option, dcc_control,
// dcc_cb_clear). The final two arguments arrive in the guest's stack slots. Mirrors Kyty's setter.
// Size-exact write.
HLE8(g_vo_set_buffer_attribute2) {
    vo_argtrace("SetBufferAttribute2", a0,a1,a2,a3,a4,a5);
    if (!a0) return 0;
    uint8_t* p = (uint8_t*)(uintptr_t)a0; memset(p, 0, 0x50);
    *(uint32_t*)(p + 0x04) = (uint32_t)a2;   // tiling_mode
    *(uint32_t*)(p + 0x08) = 0;              // aspect_ratio (16:9)
    *(uint32_t*)(p + 0x0c) = (uint32_t)a3;   // width
    *(uint32_t*)(p + 0x10) = (uint32_t)a4;   // height
    *(uint64_t*)(p + 0x18) = a5;             // option
    *(uint64_t*)(p + 0x20) = a1;             // pixel_format
    *(uint64_t*)(p + 0x28) = a7;             // dcc_cb_register_clear_color
    *(uint32_t*)(p + 0x30) = (uint32_t)a6;   // dcc_control
    return 0;
}

// sceVideoOutRegisterBuffers (w3BY+tAEiQY): register a legacy flat framebuffer-address array and
// return the lowest free attribute-group index. The Gen4 attribute stores its 32-bit pixel format at
// offset 0; the remaining surface fields share the Gen5 offsets used by the present registry.
HLE(g_vo_register_buffers) {  // a0=handle a1=start a2=addresses a3=buffer_num a4=attribute
    vo_argtrace("RegisterBuffers", a0,a1,a2,a3,a4,a5);
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    const int start = (int)a1, num = (int)a3;
    if (!a2 || !a4)
        return (uint64_t)(int64_t)(int32_t)0x80290002;  // SCE_VIDEO_OUT_ERROR_INVALID_ADDRESS
    if (start < 0 || start > 15 || num < 1 || num > 16 || start + num > 16)
        return (uint64_t)(int64_t)(int32_t)0x80290001;  // SCE_VIDEO_OUT_ERROR_INVALID_VALUE

    const uint8_t* attr = (const uint8_t*)(uintptr_t)a4;
    DisplayConfig::SetConfig config = {
        *(const uint32_t*)(attr + 0x0c), *(const uint32_t*)(attr + 0x10),
        *(const uint32_t*)(attr + 0x00), *(const uint32_t*)(attr + 0x04), true};
    config.pitch_pixels =
        *(const uint32_t*)(attr + 0x14);   // the legacy attribute's pitch_in_pixel
    const auto* addresses = (const void* const*)(uintptr_t)a2;
    std::lock_guard<std::mutex> lk(g_display_mx);

    int set = 0;
    while (set < 4 && g_display.sets[set].registered) ++set;
    if (set == 4)
        return (uint64_t)(int64_t)(int32_t)0x8029000f;  // SCE_VIDEO_OUT_ERROR_NO_EMPTY_SLOT
    for (int i = 0; i < num; ++i) {
        if (g_display.buffer_set[start + i] != 0)
            return (uint64_t)(int64_t)(int32_t)0x80290010;  // SCE_VIDEO_OUT_ERROR_SLOT_OCCUPIED
    }

    g_display.width = config.width;
    g_display.height = config.height;
    g_display.pixel_format = config.pixel_format;
    g_display.tiling_mode = config.tiling_mode;
    g_display.sets[set] = config;
    {
        std::lock_guard<std::mutex> flip_lk(g_flip_mx);
        for (int i = 0; i < num; ++i) g_buffer_labels[start + i] = 0;
    }
    for (int i = 0; i < num; ++i)
        videoout_register_buffer_slot_locked(start + i, set, (uint64_t)(uintptr_t)addresses[i],
                                             config, "RegisterBuffers");
    if (g_display.buffer_num < start + num) g_display.buffer_num = start + num;
    g_display.configured = true;
    return (uint64_t)set;
}

// sceVideoOutRegisterBuffers2 (rKBUtgRrtbk): (handle, set_index, buffer_index_start, buffers,
// buffer_num, attribute, [category, option on stack]). Validate ranges like Kyty and accept. The
// buffers' GPU backing becomes swapchain images once the swapchain exists; for now, registration
// succeeds so the game proceeds to flips.
HLE(g_vo_register_buffers2) {  // a0=handle a1=set_index a2=buffer_index_start a3=buffers a4=buffer_num a5=attribute
    vo_argtrace("RegisterBuffers2", a0,a1,a2,a3,a4,a5);
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    int set = (int)a1, start = (int)a2, num = (int)a4;
    if (!a3 || !a5) return (uint64_t)(int64_t)-1;
    if (set < 0 || set > 3 || start < 0 || start > 15 || num < 1 || num > 16 || start + num > 16)
        return (uint64_t)(int64_t)-1;
    // Record the display surface (swapchain scaffolding). attribute is the 0x50-byte
    // VideoOutBufferAttribute2 we fill in SetBufferAttribute2: width@0x0c, height@0x10, format@0x20.
    const uint8_t* attr = (const uint8_t*)(uintptr_t)a5;
    const DisplayConfig::SetConfig config = {
        *(const uint32_t*)(attr + 0x0c), *(const uint32_t*)(attr + 0x10),
        *(const uint64_t*)(attr + 0x20), *(const uint32_t*)(attr + 0x04), true
    };
    const auto* bufs = (const VideoOutBuffers*)(uintptr_t)a3;
    std::lock_guard<std::mutex> lk(g_display_mx);
    if (g_display.sets[set].registered)
        return (uint64_t)(int64_t)(int32_t)0x8029000a;  // SCE_VIDEO_OUT_ERROR_INVALID_INDEX
    for (int i = 0; i < num; ++i) {
        if (g_display.buffer_set[start + i] != 0)
            return (uint64_t)(int64_t)(int32_t)0x80290010;  // SCE_VIDEO_OUT_ERROR_SLOT_OCCUPIED
    }
    g_display.width = config.width;
    g_display.height = config.height;
    g_display.pixel_format = config.pixel_format;
    g_display.tiling_mode = config.tiling_mode;
    g_display.sets[set] = config;
    {
        std::lock_guard<std::mutex> flip_lk(g_flip_mx);
        for (int i = 0; i < num; ++i) g_buffer_labels[start + i] = 0;
    }
    for (int i = 0; i < num; i++)
        videoout_register_buffer_slot_locked(start + i, set, (uint64_t)(uintptr_t)bufs[i].data,
                                             config, "RegisterBuffers2");
    if (g_display.buffer_num < start + num) g_display.buffer_num = start + num;
    g_display.configured = true;
    if (getenv("PROSPER_GFXLOG"))
        fprintf(stderr, "[vo] display surface: %ux%u fmt=0x%llx %d buffers registered\n",
                g_display.width, g_display.height, (unsigned long long)g_display.pixel_format, num);
    return 0;
}

// sceVideoOutSubmitChangeBufferAttribute2 (HuViW4HnrOw): (handle, set_index, const
// VideoOutBufferAttribute2*). Live shape (Hollow Knight: Silksong, PPSA12544): handle 0x1001, set 0,
// and the same 0x50-byte attribute RegisterBuffers2 takes -- 1920x1080, format 0x8000000022000000,
// tiling 0 -- re-submitted for its already-registered set. It changes how an EXISTING set's buffers
// are interpreted: pixel format and tiling. The buffers' memory was sized for the registered
// geometry, so a width/height change is refused rather than applied; that also keeps the
// authorship-digest invariant above (geometry immutable for the life of a generation) true.
//   invalid handle                 -> INVALID_HANDLE        null attribute -> INVALID_ADDRESS
//   set outside 0..3 or unregistered -> INVALID_INDEX       geometry change -> INVALID_VALUE
// It was unregistered, so the dispatcher answered SCE_OK and applied nothing. Applied immediately:
// prosper reads the attributes when it presents, so "at the next flip" and "now" are the same moment.
// CONFIDENCE: HIGH for the shape (live), MED for the refusal codes (the family RegisterBuffers2
// already returns).
HLE(g_vo_submit_change_buffer_attribute2) {
    vo_argtrace("SubmitChangeBufferAttribute2", a0,a1,a2,a3,a4,a5);
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    const int set = (int)a1;
    if (set < 0 || set > 3)
        return (uint64_t)(int64_t)(int32_t)0x8029000a;  // SCE_VIDEO_OUT_ERROR_INVALID_INDEX
    if (!a2)
        return (uint64_t)(int64_t)(int32_t)0x80290002;  // SCE_VIDEO_OUT_ERROR_INVALID_ADDRESS
    const uint8_t* attr = (const uint8_t*)(uintptr_t)a2;
    const uint32_t width = *(const uint32_t*)(attr + 0x0c);
    const uint32_t height = *(const uint32_t*)(attr + 0x10);
    const uint64_t pixel_format = *(const uint64_t*)(attr + 0x20);
    const uint32_t tiling_mode = *(const uint32_t*)(attr + 0x04);
    std::lock_guard<std::mutex> lk(g_display_mx);
    DisplayConfig::SetConfig& config = g_display.sets[set];
    if (!config.registered)
        return (uint64_t)(int64_t)(int32_t)0x8029000a;  // SCE_VIDEO_OUT_ERROR_INVALID_INDEX
    if (width != config.width || height != config.height)
        return (uint64_t)(int64_t)(int32_t)0x80290001;  // SCE_VIDEO_OUT_ERROR_INVALID_VALUE
    config.pixel_format = pixel_format;
    config.tiling_mode = tiling_mode;
    // The display-wide description follows the most recent registration; a change to the set that
    // registration described moves it too.
    if (g_display.width == width && g_display.height == height) {
        g_display.pixel_format = pixel_format;
        g_display.tiling_mode = tiling_mode;
    }
    return 0;
}

// sceVideoOutUnregisterBuffers (N5KDtkIjjJ4): release every slot owned by one attribute set.
// RegisterBuffers2 may place independent sets in disjoint ranges, so retain the other sets and
// recompute the highest visible slot instead of clearing the entire display unconditionally.
HLE(g_vo_unregister_buffers) {
    vo_argtrace("UnregisterBuffers", a0,a1,a2,a3,a4,a5);
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    const int set = (int)a1;
    if (set < 0 || set > 3)
        return (uint64_t)(int64_t)(int32_t)0x8029000a;  // SCE_VIDEO_OUT_ERROR_INVALID_INDEX

    std::lock_guard<std::mutex> lk(g_display_mx);
    const uint8_t tag = (uint8_t)(set + 1);
    bool found = false;
    {
        std::lock_guard<std::mutex> flip_lk(g_flip_mx);
        for (int i = 0; i < 16; ++i) {
            if (g_display.buffer_set[i] != tag) continue;
            found = true;
            if (g_display.front_index == i &&
                g_display.front_generation == g_display.buffer_generation[i]) {
                g_display.front_index = -1;
                g_display.front_generation = 0;
                g_display.front_flip_seq = 0;
            }
            // A numeric slot can be registered again with a different backing surface. Retire the
            // old label identity now so a later flip cannot clear the new registration's label.
            g_buffer_labels[i] = 0;
            if (g_previous_buffer == i) g_previous_buffer = -1;
            gpu::unregister_guest_linear_texture_layout(g_display.buffer_addr[i]);
            g_display.buffer_set[i] = 0;
            g_display.buffer_addr[i] = 0;
            g_display.buffer_generation[i] = 0;
            // Authorship is evidence about ONE registration. A slot registered again — even at the
            // same address — starts with no baseline and no latched write, so the next
            // registration's stale contents cannot inherit the previous one's authorship.
            g_display.buffer_digest[i] = 0;
            g_display.buffer_digest_valid[i] = 0;
            g_display.buffer_authored[i] = 0;
        }
    }
    if (!found)
        return (uint64_t)(int64_t)(int32_t)0x8029000a;  // SCE_VIDEO_OUT_ERROR_INVALID_INDEX
    g_display.sets[set] = {};

    int remaining = 16;
    while (remaining > 0 && g_display.buffer_set[remaining - 1] == 0) --remaining;
    g_display.buffer_num = remaining;
    g_display.configured = remaining != 0;
    if (!g_display.configured) {
        g_display.width = 0;
        g_display.height = 0;
        g_display.pixel_format = 0;
        g_display.tiling_mode = 0;
    } else {
        const int remaining_set = (int)g_display.buffer_set[remaining - 1] - 1;
        const auto& config = g_display.sets[remaining_set];
        g_display.width = config.width;
        g_display.height = config.height;
        g_display.pixel_format = config.pixel_format;
        g_display.tiling_mode = config.tiling_mode;
    }
    return 0;
}

// sceVideoOutConfigureOutput (w0hLuNarQxY): set the output mode (resolution/refresh/format). We only
// advertise one mode (1080p60), so accept the configuration.
HLE(g_vo_configure_output) {
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    vo_argtrace("ConfigureOutput", a0,a1,a2,a3,a4,a5);
    return 0;
}

// sceVideoOutGetOutputStatus (utPrVdxio-8): (handle, status*). The first u32 describes resolution
// (#4031); derive it from the same selected mode as GetResolutionStatus and the vblank grid.
// display_mode.hpp records the known enum mappings and the UNKNOWN policy for unproven modes.
// +4 is the dynamic-range mode: DOLL/PPSA17942's measured swapchain-init consumer compares it
// to 2 before selecting an HDR format (issue #82). Preserve SDR0 / PROSPER_HDR2 independently
// of resolution. The complete struct layout remains unverified: write only the known 8-byte
// prefix and leave the tail untouched.
HLE(g_vo_get_output_status) {
    vo_argtrace("GetOutputStatus", a0,a1,a2,a3,a4,a5);
    if (!a1)
        return (uint64_t)(int64_t)(int32_t)0x80290002;  // SCE_VIDEO_OUT_ERROR_INVALID_ADDRESS
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    if (a1 > 0xffffull) {
        *(uint32_t*)(uintptr_t)a1 = prosper::hle::graphics::output_resolution_prefix(
            advertised_display_mode());
        // +0x04: dynamic-range mode (2 = HDR; 0 = SDR — the DOLL-RE'd field, issue #82).
        *(uint32_t*)(uintptr_t)(a1 + 4) = prosper_hdr_output() ? 2u : 0u;
    }
    return 0;
}

// sceVideoOutGetEventId (U2JJtSqNKZI — named via nid_hash brute-force over the libSceVideoOut stub
// corpus, issue #210): decode which VideoOut event a kevent delivered on a VideoOut equeue is.
// Contract (Kyty EventQueue.cpp:354 KernelGetEventId = plain ev->ident read; the VideoOut wrapper is
// the same field read on PS4 — shadPS4 videoout returns ev->ident after a filter check): the kevent's
// ident IS the event id (FLIP=0, VBLANK=1 — exactly what our flip/vblank posts set). The previous
// unimplemented-0 return decoded EVERY event (vblank included) as a FLIP: UE4's VideoOut pump thread
// dispatched vblank ticks into its flip-completion handler and never saw a real vblank tick.
// SceKernelEvent layout: ident @0 (i64), filter @8 (i16). CONFIDENCE: HIGH (both references agree and
// the field is ours to define — we post these events).
HLE(g_vo_get_event_id) {
    if (!a0) return (uint64_t)(int64_t)(int32_t)0x80290002;   // SCE_VIDEO_OUT_ERROR_INVALID_ADDRESS
    const uint8_t* ev = (const uint8_t*)(uintptr_t)a0;
    if (*(const int16_t*)(ev + 8) != -13)                     // not a VideoOut-filter kevent
        return (uint64_t)(int64_t)(int32_t)0x80290011;        // SCE_VIDEO_OUT_ERROR_INVALID_EVENT_QUEUE
    return (uint64_t)*(const int64_t*)ev;                     // ident: FLIP=0 / VBLANK=1 / ...
}

// sceVideoOutGetEventData (rWUTcKdkUzQ): return the data carried by a delivered VideoOut kevent.
// A FLIP event carries its flipArg in bits 16+ of SceKernelEvent+0x10 (#3668 -- the layout and the
// guest evidence for it are in videoout_event_data.hpp), so the accessor returns `data >> 16`,
// arithmetic, exactly as Uncharted decodes the raw word inline. Every other VideoOut event (vblank
// posts its frame counter) is returned as posted: no title here reads one through this accessor and
// prosper's producer stores those raw, so decoding them would invent a layout nothing has shown.
HLE(g_vo_get_event_data) {
    if (!a0 || !a1)
        return (uint64_t)(int64_t)(int32_t)0x80290002;         // SCE_VIDEO_OUT_ERROR_INVALID_ADDRESS
    const uint8_t* ev = (const uint8_t*)(uintptr_t)a0;
    if (*(const int16_t*)(ev + 8) != -13)
        return (uint64_t)(int64_t)(int32_t)0x8029000d;         // SCE_VIDEO_OUT_ERROR_INVALID_EVENT
    const int64_t data = *(const int64_t*)(ev + 0x10);
    const bool flip = *(const int64_t*)ev == 0;   // ident: VIDEO_OUT_EVENT_FLIP
    *(int64_t*)(uintptr_t)a1 = flip ? videoout::flip_arg_from_event_data(data) : data;
    return 0;
}

// sceVideoOutSetWindowModeMargins (MTxxrOCeSig — same brute-force naming): windowed-mode margin
// hint for the system compositor. No compositor here — accept and ignore. CONFIDENCE: HIGH (pure
// cosmetic setter; success unblocks the caller).
HLE(g_vo_set_window_mode_margins) {
    VideoOutHandleGuard handle(a0);
    if (!handle.valid()) return kVoErrorInvalidHandle;
    vo_argtrace("SetWindowModeMargins", a0,a1,a2,a3,a4,a5);
    return 0;
}

// Diagnostic tracer for the (undocumented) libSceAgc / libSceAgcDriver calls: logs the NID, the guest
// callsite, and all six args (gated on PROSPER_GFXLOG). Behaviour is identical to the unimplemented
// stub — returns 0, changes no control flow — it is purely observable. This is the RE bootstrap for
// the real AGC->Vulkan work (M4/M5), NOT faked output.
//
// Per-NID identification: each NID is bound to a distinct template thunk `glog_thunk<I>` that knows
// its own name (kAgcNids[I]). Plain POSIX stubs tail-jump into the thunk, while Linux guest-FS and
// Windows ABI bridge stubs CALL it. Capture the thunk's pre-prologue stack and unwrap either shape so
// the trace always reports the original guest return address, never the generated-stub return site.
// Result: `PROSPER_GFXLOG=1 boot_trace <dump>` emits a self-describing dataset (NID + guest callsite +
// args per call) — everything needed to RE the AGC object model.
namespace {
// The libSceAgc/AgcDriver NIDs the game calls (observed via boot_trace's unimplemented log). The
// first four are AgcDriver; the rest are libSceAgc functions used during GfxDevicePS5SharedData init
// whose null results currently leave GPU objects zeroed — the graphics blocker.
const char* const kAgcNids[] = {
    "MM4IZSEYytQ", "XlNp7jzGiPo", "Zw7uUVPulbw", "w2rJhmD+dsE",
    "23LRUSvYu1M", "BfBDZGbti7A", "TRO721eVt4g", "MWiElSNE8j8", "-KRzWekV120", "wr23dPKyWc0",
    "VmW0Tdpy420", "ZvwO9euwYzc", "vcmNN+AAXnY", "d-6uF9sZDIU", "+kSrjIVxKFE", "H7uZqCoNuWk",
    "f3dg2CSgRKY", "hvUfkUIQcOE", "6lNcCp+fxi4", "vRoArM9zaIk", "0fWWK5uG9rQ", "3KDcnM3lrcU",
    "57labkp+rSQ", "LtTouSCZjHM", "V++UgBtQhn0", "aJf+j5yntiU", "fPSCdQxgpSw", "i1jyy49AjXU",
    "tSBxhAPyytQ",   // fires once after the Sh patch pair during CreateWorkload; not in Kyty — RE via args
    "k3GhuSNmBLU",   // fires once just before "unity default resources" load; not in Kyty — RE via args
    "WmAc2MEj6Io",   // sceAgcDcbDmaData (shadPS4 aerolib) — OVERRIDDEN by agc_dcb_dma_data (real appender, #117)
    "IxYiarKlXxM",   // sceAgcDmaDataPatchSetDstAddressOrOffset — observe-only (packet now gets valid ptrs, #117)
    // Dead Cells resource-registration startup path (#539). These trace entries preserve the original
    // six arguments, which the generic unimplemented stub cannot do because it replaces a0 with the
    // import index. The two output queries are overridden by real handlers in hle_agc.
    "AOLcoIkQDgM",   // sceAgcDriverQueryResourceRegistrationUserMemoryRequirements
    "F0Y42t-3e18",   // sceAgcDriverInitResourceRegistration
    "U9ueyEhSkF4",   // sceAgcDriverRegisterDefaultOwner (shadPS4 symbol map)
    "X-Nm5KLREeg",   // sceAgcDriverRegisterOwner
    "W5z4eZrjEas",   // sceAgcDriverRegisterResource
    "F0ZXt5q0ZTA",   // sceAgcDriverGetDefaultOwner (shadPS4 symbol map)
    "uJziRsODk1c",   // sceAgcDriverGetResourceRegistrationMaxNameLength (overridden in hle_agc)
};
constexpr size_t kDefaultAgcNidCount = 32;
constexpr size_t kAgcNidCount = sizeof(kAgcNids) / sizeof(kAgcNids[0]);
static_assert(kAgcNidCount == kDefaultAgcNidCount + 7);

uint64_t glog_impl(const char* nid, void* ra,
                   uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5) {
    gfx_tick();
    if (getenv("PROSPER_GFXLOG"))
        fprintf(stderr, "[gfx] libSceAgc::%s  from %s+0x%llx  a0=0x%llx a1=0x%llx a2=0x%llx a3=0x%llx a4=0x%llx a5=0x%llx\n",
                nid, prosper::guest_module_name((uint64_t)ra),
                (unsigned long long)prosper::guest_module_offset((uint64_t)ra),
                (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2,
                (unsigned long long)a3, (unsigned long long)a4, (unsigned long long)a5);
    // PROSPER_CTXDUMP: dump the register-context per-stage sub-objects' {source, user_data} pair at
    // each AGC call, treating a0 as the ctx wrapper (subs at a0+0x38+stage*0x70 — layout from the
    // eboot+0x3b0210 accessor + live fault frame). Diagnostic for the stale-[sub+8] shader-bind crash:
    // shows WHICH call first plants a shared ud pointer across subs. Reads are blind-but-plausible
    // (heap-interior a0), gated off by default.
    // PROSPER_SUBWATCH: on the H7uZqCoNuWk(ctx, 7, ...) call (the last AGC call before the pre-draw
    // pass that flips the stage subs' user_data to the shared scratch descriptor), arm a HW write-
    // watch on stage-1's ud slot [ctx+0x38+0x70+8] — catches the flip writer's RIP.
    if (getenv("PROSPER_SUBWATCH") && g_hwwatch_hook && !strcmp(nid, "H7uZqCoNuWk") && a1 == 7 &&
        a0 > 0x100000ull)
        g_hwwatch_hook(a0 + 0x38 + 0x70 + 8);
    if (getenv("PROSPER_CTXDUMP") && a0 > 0x100000ull) {
        fprintf(stderr, "  [ctx] %s a0=0x%llx subs:", nid, (unsigned long long)a0);
        for (int st = 0; st < 4; st++) {
            const uint64_t* sub = (const uint64_t*)(uintptr_t)(a0 + 0x38 + (uint64_t)st * 0x70);
            fprintf(stderr, " s%d={%llx,%llx}", st, (unsigned long long)sub[0], (unsigned long long)sub[1]);
        }
        fprintf(stderr, "\n");
    }
    // Shader-recompiler prep: dump the blob args of sceAgcCreateShader (f3dg2CSgRKY) to identify the
    // RDNA2 shader container format. Args are game-heap pointers (already mapped), so the reads are
    // safe; we only touch plausible pointers. Gated on PROSPER_AGCSHADER.
    if (getenv("PROSPER_AGCSHADER") && !strcmp(nid, "f3dg2CSgRKY")) {
        const uint64_t args[4] = {a0, a1, a2, a3};
        for (int ai = 0; ai < 4; ai++) {
            if (args[ai] < 0x100000ull) { fprintf(stderr, "  a%d=0x%llx (immediate)\n", ai, (unsigned long long)args[ai]); continue; }
            const uint8_t* p = (const uint8_t*)(uintptr_t)args[ai];
            fprintf(stderr, "  a%d=0x%llx: ", ai, (unsigned long long)args[ai]);
            for (int b = 0; b < 32; b++) fprintf(stderr, "%02x ", p[b]);
            fprintf(stderr, " | ");
            for (int b = 0; b < 32; b++) { char c = (char)p[b]; fprintf(stderr, "%c", (c >= 32 && c < 127) ? c : '.'); }
            fprintf(stderr, "\n");
        }
        // Dump the first shader's code blob (a2) to a file so it can be disassembled as RDNA2.
        static bool dumped = false;
        if (!dumped && a2 > 0x100000ull) {
            dumped = true;
            // Size: prefer an explicit a4 count; else derive it from the shader's own s_endpgm
            // terminator (RDNA2 SOPP 0xBF810000) instead of a fixed 0x200 fragment (#160). Scan is
            // bounded so a bad/short mapping can't run away.
            uint64_t sz;
            if (a4 && a4 <= 0x10000) {
                sz = a4;                                        // a4 is a plausible explicit byte count
            } else {
                const uint32_t* w = (const uint32_t*)(uintptr_t)a2;
                const uint64_t cap = 0x4000 / 4;                // scan up to 16 KiB of dwords
                uint64_t n = 0;
                for (; n < cap; n++) if (w[n] == 0xBF810000u) { n++; break; }   // include the s_endpgm dword
                sz = (n && n < cap) ? n * 4 : 0x2000;           // found -> exact end; else a generous window
            }
            // Path from PROSPER_AGCSHADER_OUT (default relative, so it works off this dev's machine);
            // report an fopen failure instead of silently writing nothing (#160).
            const char* out = getenv("PROSPER_AGCSHADER_OUT");
            if (!out || !*out) out = "shader0.bin";
            if (FILE* f = fopen(out, "wb")) {
                fwrite((const void*)(uintptr_t)a2, 1, sz, f); fclose(f);
                fprintf(stderr, "  [wrote %s: %llu bytes from a2]\n", out, (unsigned long long)sz);
            } else {
                fprintf(stderr, "  [PROSPER_AGCSHADER: fopen('%s') failed: %s]\n", out, strerror(errno));
            }
        }
    }
    // PROSPER_AGCRET: RE probe for the render thread's tight spin on Zw7uUVPulbw(ctx,0x81,1,ptr,ts,iter).
    // The stub returns 0 forever, so if the guest polls "is it ready? (0=no)" it spins. Return the env
    // value for that NID to test whether a non-zero ("ready"/handle) result breaks the spin and lets the
    // render thread proceed. Diagnostic only (gated) — the value that works tells us the real semantics.
    // Cached: glog_impl is the thunk for EVERY stubbed AGC NID, including the documented tight spin on
    // Zw7uUVPulbw — per-call getenv() environ scans here are paid on every iteration of that spin.
    static const char* const agcret = getenv("PROSPER_AGCRET");
    if (const char* rv = agcret) {
        if (!strcmp(nid, "Zw7uUVPulbw")) return (uint64_t)strtoull(rv, nullptr, 0);
    }
    // PROSPER_ZWDUMP: is Zw7uUVPulbw a GPU submit (does its context/args reference a PM4 command buffer
    // with draws we're not processing)? Dump the context (a0) and probe args as pointers, on the first
    // few calls, so we can tell "no scene" from "scene submitted via a path we don't hook."
    static const bool zwdump = getenv("PROSPER_ZWDUMP") != nullptr;
    if (zwdump && !strcmp(nid, "Zw7uUVPulbw")) {
        static int n = 0;
        if (n++ < 3) {
            // Guest memory is mapped at high addresses (0x70xx_........), so a valid pointer just needs to
            // be >0x100000 and not obviously garbage. probe reads 16 dwords.
            // Only guest-mapped ranges: modules [0x4_00000000,0x7_00000000) or heap [0x7000_00000000,
            // 0x8000_00000000). Excludes ASCII-as-value (e.g. "Thread"=0x646165726854) that would segfault.
            // A range check alone isn't enough — these windows are mostly UNMAPPED, so every deref is
            // additionally gated on guest_readable (a probe that can't SIGSEGV). A worker-thread fault
            // here would _exit(90) the emulator — the probe must never kill the process it diagnoses.
            auto looks_ptr = [](uint64_t p){ return (p >= 0x400000000ull && p < 0x700000000ull) ||
                                                    (p >= 0x700000000000ull && p < 0x800000000000ull); };
            auto probe = [&](const char* nm, uint64_t p){
                if (!looks_ptr(p) || !gpu::guest_readable(p, 16 * 4)) {
                    fprintf(stderr, "  [zw] %s=0x%llx (imm/not-ptr/unmapped)\n", nm, (unsigned long long)p); return; }
                const uint32_t* u = (const uint32_t*)(uintptr_t)p;
                fprintf(stderr, "  [zw] %s=0x%llx:", nm, (unsigned long long)p);
                for (int i = 0; i < 16; i++) fprintf(stderr, " %08x", u[i]);
                fprintf(stderr, "\n");
            };
            probe("a0", a0); probe("a3", a3); probe("a4", a4);
            if (looks_ptr(a0) && gpu::guest_readable(a0, 40 * 8)) {
                const uint64_t* ctx = (const uint64_t*)(uintptr_t)a0;
                for (int i = 0; i < 40; i++) {
                    uint64_t v = ctx[i];
                    if (looks_ptr(v) && gpu::guest_readable(v, 8 * 4)) {
                        const uint32_t* u = (const uint32_t*)(uintptr_t)v;
                        fprintf(stderr, "  [zw] a0[%d]=0x%llx ->", i, (unsigned long long)v);
                        for (int j = 0; j < 8; j++) fprintf(stderr, " %08x", u[j]);
                        fprintf(stderr, "\n");
                    }
                }
            }
        }
    }
    return 0;
}
template <size_t I>
__attribute__((noinline)) PROSPER_SYSV_ABI uint64_t glog_thunk(uint64_t a0, uint64_t a1, uint64_t a2,
                                              uint64_t a3, uint64_t a4, uint64_t a5) {
    const uint64_t entry_rsp = (uint64_t)(uintptr_t)__builtin_frame_address(0) + sizeof(uint64_t);
    const uint64_t guest_ra = hle_guest_return_address(entry_rsp);
    return glog_impl(kAgcNids[I], (void*)(uintptr_t)guest_ra, a0, a1, a2, a3, a4, a5);
}
template <size_t Offset, size_t... Is>
void register_agc_tracers(std::index_sequence<Is...>) {
    // Placeholders: hle_agc registers the REAL handlers for the implemented subset later and is meant
    // to override these tracing thunks — so mark them overridable and that override is not a shadow.
    (Hle::register_placeholder(kAgcNids[Offset + Is], (HleFn)&glog_thunk<Offset + Is>,
                               kAgcNids[Offset + Is]), ...);
}
}

void register_graphics_hle() {
    #define RN(nid, fn) Hle::register_fn(nid, (HleFn)(fn), nid)   // raw NID (graphics libs undocumented)
    #define R(str, fn)  Hle::register_fn(nid_hash(str), (HleFn)(fn), str)
    // libSceAgc getters whose results the guest dereferences → return stable zeroed objects.
    RN("2JtWUUiYBXs", g_agc_regdefs);       // GraphicsGetRegisterDefaults2       -> g_reg_defaults1
    RN("wRbq6ZjNop4", g_agc_regdefs_int);   // GraphicsGetRegisterDefaults2Internal -> g_reg_defaults2
    // All traced libSceAgc/AgcDriver NIDs → per-NID logging thunks (still return 0; observable only).
    register_agc_tracers<0>(std::make_index_sequence<kDefaultAgcNidCount>{});
    // Extra resource-registration tracing changes the generic unimplemented-stub scheduling enough to
    // suppress Dead Cells' intermittent startup failure (#539), so it must be explicitly diagnostic.
    if (getenv("PROSPER_AGC_REG_TRACE"))
        register_agc_tracers<kDefaultAgcNidCount>(
            std::make_index_sequence<kAgcNidCount - kDefaultAgcNidCount>{});
    // Override the w2rJhmD+dsE tracer with the real sceAgcDriverAddEqEvent (registers the GPU-completion
    // event source the game's FTM/EOP queues wait on). Must come AFTER the tracer registrations.
    RN("w2rJhmD+dsE", g_agc_add_eq_event);  // sceAgcDriverAddEqEvent (GPU EOP completion, Agc driver path)
    // libSceVideoOut display / flip
    R("sceVideoOutOpen", g_vo_open);            R("sceVideoOutClose", g_vo_close);
    R("sceVideoOutSubmitFlip", g_vo_submitflip);R("sceVideoOutIsFlipPending", g_vo_flippending);
    R("sceVideoOutSetFlipRate", g_vo_set_flip_rate); R("sceVideoOutAddFlipEvent", g_vo_addflipevent);
    R("sceVideoOutAddVblankEvent", g_vo_addvblankevent);
    R("sceVideoOutGetFlipStatus", g_vo_flipstatus);
    R("sceVideoOutGetResolutionStatus", g_vo_resstatus);
    R("sceVideoOutGetVblankStatus", g_vo_vblankstatus);
    R("sceVideoOutWaitVblank", g_vo_wait_vblank);   // j6RaAUlaLv0 (#1746)
    R("sceVideoOutGetDeviceCapabilityInfo", g_vo_devcap);
    R("sceVideoOutRegisterBuffers", g_vo_register_buffers);R("sceVideoOutSetBufferAttribute", g_vo_set_buffer_attribute);
    // PS5 "2"/query variants — the 5 previously-unimplemented VideoOut NIDs (resolved via shadPS4
    // aerolib + Kyty VideoOut.cpp). Registered by raw NID (PS5-specific, not in our name DB).
    RN("Nv8c-Kb+DUM", g_vo_is_output_supported);   // sceVideoOutIsOutputSupported
    RN("PjS5uASwcV8", g_vo_set_buffer_attribute2);  // sceVideoOutSetBufferAttribute2
    RN("rKBUtgRrtbk", g_vo_register_buffers2);       // sceVideoOutRegisterBuffers2
    RN("HuViW4HnrOw", g_vo_submit_change_buffer_attribute2); // sceVideoOutSubmitChangeBufferAttribute2
    RN("N5KDtkIjjJ4", g_vo_unregister_buffers);      // sceVideoOutUnregisterBuffers
    RN("OcQybQejHEY", g_vo_get_buffer_label_address); // sceVideoOutGetBufferLabelAddress (#394 F4)
    RN("utPrVdxio-8", g_vo_get_output_status);        // sceVideoOutGetOutputStatus
    RN("w0hLuNarQxY", g_vo_configure_output);          // sceVideoOutConfigureOutput
    RN("U2JJtSqNKZI", g_vo_get_event_id);              // sceVideoOutGetEventId (#210)
    RN("rWUTcKdkUzQ", g_vo_get_event_data);            // sceVideoOutGetEventData (#394 F5)
    RN("MTxxrOCeSig", g_vo_set_window_mode_margins);   // sceVideoOutSetWindowModeMargins (#210)
    RN("b0xyllnVY-I", g_gnm_add_eq_event);             // sceGnmAddEqEvent / GraphicsAddEqEvent (GPU EOP)
    #undef R
    #undef RN
}

} // namespace prosper
