// hle_agc.cpp — libSceAgc "Gen5" graphics-driver HLE: the Draw Command Buffer (Dcb) frontend.
//
// The AGC Dcb functions ARE the driver: each appends a PM4 packet into the game's command buffer and
// RETURNS the allocated dword pointer, which the game (and the indirect-patch helpers) then use. Our
// old stubs returned 0 -> the patch helpers wrote through a null pointer (the eboot+0x3b5ea6 fault).
//
// Ported/adapted from Kyty (../Kyty, MIT-licensed; source/emulator/src/Graphics/Graphics.cpp +
// Pm4.h) — the Dcb struct layout, PM4 encoding, and per-function packet contents are Kyty's, which
// reverse-engineered the real libSceAgc ABI. A later CommandProcessor will decode this PM4 stream to
// Vulkan (see docs/gpu/AGC_IMPL_PLAN.md). Registered by raw NID (AGC lib is undocumented).
#include "hle/dispatch/dispatch.hpp"
#include "host/abi/guest_callback.hpp"
#include "host/image/boot_program.hpp"   // #1659: shared guest-module labelling
#include "host/platform/host_work_stack.hpp"
#include "hle/kernel/hle_kernel_time.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/pm4/command_processor.hpp"
#include "gpu/pm4/submit_scheduler.hpp"
#include "gpu/diagnostics/wait_producer_trace.hpp"
#include "gpu/pm4/pm4_decode.hpp"
#include "gpu/pm4/cond_indirect_buffer.hpp"   // #4610: SetPredication control word
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/timeline/gpu_timeline.hpp"
#include "gpu/present/videoout_present.hpp"
#include "gpu/execute/mb3_freelist.hpp"   // #1226: per-submit POOLSHIFT window probe
#include "gpu/execute/storing_draws.hpp"
#include "hle/graphics/render_cadence.hpp"  // #2837: is a requested render cadence actually sparse?
#include "diagnostics/env_numeric.hpp"   // #2847: a mistyped cadence must not become 0
#include "diagnostics/perf/perf_ledger.hpp"   // SampledOutDrawSubmits
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <vector>
#include <mutex>
#include <atomic>
#include <chrono>
#include <thread>
#include <unordered_map>
#include <algorithm>
#include <iterator>

#ifndef _WIN32
// #312 label-slot write watch (exec_image_linux.cpp). Weak: tools that link the AGC HLE without
// the Linux host exec image simply skip the arm.
extern "C" void prosper_arm_label_watch(uint64_t addr) __attribute__((weak));
extern "C" void prosper_arm_label_watch_force(uint64_t addr) __attribute__((weak));
#endif
// #312 fence BUILD journal (command_processor.cpp): records, per fence packet, the guest-passed
// target + the target's content at build time + a timestamp — the timing-vs-wrong-target
// discriminator consulted by the stomp catcher when a fence write lands over freed heap.
extern "C" void prosper_fence_journal_record(uint64_t pkt, uint64_t addr);
// #312 per-label protocol history (command_processor.cpp): build-side notes for the consumed-marker
// legs (DmaData init / ReleaseMem fence / WaitRegMem poll), keyed by label address.
extern "C" void prosper_label_hist_dma_built(uint64_t addr, uint64_t cb, uint32_t src, uint8_t builder);
extern "C" void prosper_label_hist_rel_built(uint64_t addr, uint64_t cb);
extern "C" void prosper_label_hist_wait_built(uint64_t addr, uint64_t cb);

namespace prosper {

#ifdef _WIN32
// Host -> guest call trampoline (MS-x64 -> SysV). Declared exactly as hle_service.cpp does for the
// AvPlayer guest callbacks; see AgcDcb::invoke_full_callback for why the AGC one needs it (#2194).
extern "C" uint64_t prosper_call_guest_sysv4(uint64_t fn, uint64_t a0, uint64_t a1,
                                             uint64_t a2, uint64_t a3);
#endif

#define HLE(name) static PROSPER_SYSV_ABI uint64_t name(uint64_t a0, uint64_t a1, uint64_t a2, \
                                       uint64_t a3, uint64_t a4, uint64_t a5)
#define HLE9(name) static PROSPER_SYSV_ABI uint64_t name(uint64_t a0, uint64_t a1, uint64_t a2, \
                                       uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6, \
                                       uint64_t a7, uint64_t a8)
namespace {

// --- PM4 encoding (Kyty Pm4.h) ---------------------------------------------------------------
constexpr uint32_t IT_NOP = 0x10, IT_INDEX_TYPE = 0x2A, IT_NUM_INSTANCES = 0x2F,
                   IT_EVENT_WRITE = 0x46, IT_SET_CONTEXT_REG = 0x69, IT_SET_SH_REG = 0x76,
                   IT_SET_UCONFIG_REG = 0x79,
                   IT_INDIRECT_BUFFER = 0x3F;   // sceAgcCbBranch's conditional form (#4540)
// Custom sub-opcodes carried inside IT_NOP:
constexpr uint32_t R_DRAW_INDEX = 0x03, R_DRAW_INDEX_AUTO = 0x04, R_DRAW_RESET = 0x05, R_WAIT_FLIP_DONE = 0x06,
                   R_PUSH_MARKER = 0x0b, R_POP_MARKER = 0x0c,
                   R_SH_REGS_INDIRECT = 0x11, R_CX_REGS_INDIRECT = 0x12, R_UC_REGS_INDIRECT = 0x13,
                   R_ACQUIRE_MEM = 0x14, R_WRITE_DATA = 0x15, R_WAIT_MEM_64 = 0x16, R_FLIP = 0x17,
                   R_RELEASE_MEM = 0x18, R_DMA_DATA = 0x19, R_DISPATCH_DIRECT = 0x1a,
                   R_INDEX_BASE = 0x1b, R_INDEX_COUNT = 0x1c, R_DRAW_INDEX_OFFSET = 0x1d,
                   R_JUMP = 0x1e, R_SET_PRED = 0x1f,
                   R_SET_BASE_INDIRECT_ARGS = 0x20, R_STALL_COMMAND_BUFFER_PARSER = 0x21,
                   R_DRAW_INDEX_INDIRECT = 0x22, R_DISPATCH_INDIRECT = 0x23,
                   R_DISPATCH_INDIRECT_ADDR = 0x24, R_DRAW_INDIRECT = 0x25;
constexpr uint32_t R_NUM = 0x40;

// --- Packet sizes, in DWORDS, shared by each builder and its sceAgc*GetSize (#1143, #1748, #1756) ---
//
// These are ONE definition used twice on purpose. A guest reserves command-buffer space by calling
// GetSize and then calls the builder, so the two must agree exactly; a GetSize that under-reports
// makes the builder overrun the reservation, which does not look like a size bug when it fails (on
// #1748 it looked like a 210 MiB/s heap leak). test_agc_getsize MEASURES every builder's real cursor
// advance and asserts its GetSize equals it, so a literal typed here twice could not drift silently
// — but a single constant cannot drift at all.
//
// Where prosper's encoding differs from the hardware packet (the register-indirect forms carry a
// pointer + count instead of the register values; ReleaseMem carries a #312 build snapshot in its
// spare slot), the constant is still what makes the guest self-consistent: it reserves exactly what
// prosper writes. Emitting FEWER dwords than hardware is safe — it only wastes reserved space.
// Emitting MORE is the fatal direction, and is what #1748 was.
constexpr uint32_t kDwDrawIndex          = 7;
constexpr uint32_t kDwDrawIndexAuto      = 7;
constexpr uint32_t kDwDrawIndexOffset = 5;
constexpr uint32_t kDwDrawIndexIndirect = 5;
// sceAgcDcbDrawIndirect (#2929) — the non-indexed sibling, and deliberately the SAME 4 dwords as the
// indexed one rather than a count copied from it by assumption. Two independent arguments, both for
// the safe direction:
//   * prosper's payload is its own encoding and carries exactly what the API call carries: the
//     32-bit byte offset into the graphics argument base plus the 64-bit ShaderDrawModifier. There
//     is no fourth operand for the non-indexed form to drop, so it cannot be smaller than this.
//   * The hardware packet this stands for, PM4 `DRAW_INDIRECT`, spends header + DATA_OFFSET +
//     BASE_VTX_LOC + START_INST_LOC + DRAW_INITIATOR = 5 dwords — the same field list as
//     `DRAW_INDEX_INDIRECT`. So 4 is at or below the real library's reservation on the published
//     layout, which is the only direction that matters: emitting FEWER than the real AGC function
//     wastes reserved space, emitting MORE overruns a reservation the guest made in good faith
//     (#1748). See docs/gpu/AGC_PACKET_SIZES.md.
// prosper also answers sceAgcDcbDrawIndirectGetSize (cxPZ4Wgvdj8) from this same constant, so a
// guest that ASKS reserves exactly what is written here and is self-consistent regardless.
// CONFIDENCE: MED — no local dump was observed inlining the real size, so the equality with the real
// AGC packet is inferred from the published PM4 layout rather than measured from a guest reservation.
// CONFIDENCE: HIGH that 4 is not an overrun, which is the property #1748 makes load-bearing.
constexpr uint32_t kDwDrawIndirect = 5;
constexpr uint32_t kDwCopyData = 6;   // the hardware packet, as the console builds it
constexpr uint32_t kDwDispatch           = 6;
constexpr uint32_t kDwDispatchIndirect   = 4;
// The ACB form is one dword larger because it carries a whole 64-bit address where the DCB form
// carries a 32-bit offset. prosper answers sceAgcAcbDispatchIndirectGetSize as well as building the
// packet, so the guest reserves exactly this.
constexpr uint32_t kDwAcbDispatchIndirect = 5;
// DMA_DATA is 7: header + dst lo/hi, srcOrImm lo/hi, numBytes, selectors — exactly the RDNA2
// `DMA_DATA` field list, with no slot to spare. It was 9 because it also carried the #312 build-time
// snapshot of the destination qword: prosper's own invention, not a decoded guest field, so removing
// it needs no title evidence about the size and 9 -> 7 is the safe direction for the guest (a
// reservation can only gain room). All of the risk is internal, and it is a REMOVAL, not a
// relocation — the #312 label-history event survives via prosper_label_hist_dma_built, but the
// pre-image value dma_build_pre_changed compares does not.
//
// Anything that stamps or validates a DMA_DATA header MUST use this constant. #1124's
// dma_patch_recover_header rebuilds a clobbered header from scratch, and a hard-coded 9 there would
// write a 9-dword header over a 7-dword allocation — the CP walk would step two dwords into the next
// packet and desync the rest of the submit, on Alex Kidd (PPSA02664, rung 6) specifically, and no
// draw-count A/B can see that.
constexpr uint32_t kDwDmaData            = 7;
constexpr uint32_t kDwEventWrite         = 4;
constexpr uint32_t kDwSetIndexBuffer     = 3;
constexpr uint32_t kDwSetIndexCount      = 2;
constexpr uint32_t kDwSetIndexSize = 3;
constexpr uint32_t kDwSetNumInstances    = 2;
constexpr uint32_t kDwStallCbParser      = 2;
constexpr uint32_t kDwSetRegisterDirect  = 3;
constexpr uint32_t kDwSetRegsIndirect = 5;
constexpr uint32_t kDwAcquireMem         = 8;
constexpr uint32_t kDwReleaseMem         = 8;
// 4, matching the hardware INDIRECT_BUFFER this packet stands for. It was 5 until #3676: the extra
// dword held the per-packet predication flag, and the cost of housing it there was a stream that
// stops dead. A guest that reserves the chain link from the AGC headers rather than from
// sceAgcDcbJumpGetSize leaves exactly FOUR dwords at the end of a command buffer, so the Jump was
// refused for want of one dword -- and a refused Jump is not one lost packet, it is the link that
// chains the next buffer, so every command built after it (every draw) is never folded. Measured on
// Uncharted: `DCB FULL: need=5 ... callback DECLINED` against `raw=4 reserved=0`, with the guest
// calling DrawIndex/DrawIndexAuto >=50 times each while the fold reported draws_cum=0.
//
// The flag now lives in bit 0 of the PM4 type-3 header, which is where the hardware keeps it
// (type-3 header: bit 0 PREDICATE, bit 1 SHADER_TYPE, bits 8..15 opcode, bits 16..29 count,
// bits 30..31 type). Both header parsers already mask it off -- hle_agc's patch_check and
// pm4_decode's hdr_r/hdr_op read bits 2 and up -- so it costs no dword and no new state.
constexpr uint32_t kDwJump               = 4;
constexpr uint32_t kDwCbBranch = 14;   // sceAgcCbBranch: header + 13 (firmware 0x38 bytes)
constexpr uint64_t kAgcErrInvalidArg = 0x8a6c000aull;
// AgcDriver (0x8a6d....) submit-worker result for a batch of zero descriptors. BUILD-DEPENDENT, so
// CONFIDENCE: MED. Read from the project's copy, testdata/sprx/libSceAgcDriver.sprx (sha256
// 7399b4ebb91e94e200e35a6b319afb54f6e5298b12f97f461c8f65136392ba9b, 136 exports): the worker at
// 0x4570 loads the count (0x45e3), `test eax,eax; je 0x4752` (0x4603), and 0x4752 is
// `mov r14d,0x8a6d0000`, returned after the unlock. The same constant is that worker's answer when
// taking its lock fails (0x474b), so it is a generic driver error rather than a dedicated code.
// Another build (sha256 1d3c11ad...2965b725, Sony build J03912178, 174 exports; worker 0x4af0)
// returns 0x8a6d0109 here instead (#4741). The project's copy is the one anyone here can re-read.
constexpr uint64_t kAgcDriverErrEmptyBatch = 0x8a6d0000ull;
constexpr uint64_t kAgcErrInvalidPacket = 0x8a6c000cull;   // BranchPatch*: not a branch packet
constexpr uint64_t kAgcErrInvalidShaderHalves = 0x8a6c0008ull;
inline uint32_t PM4(uint32_t len, uint32_t op, uint32_t r) {
    return 0xC0000000u | (((len - 2u) & 0x3fffu) << 16u) | ((op & 0xffu) << 8u) | ((r & (R_NUM - 1u)) << 2u);
}

// --- #1756: is prosper about to overrun a reservation the guest sized from the REAL AGC packet? ---
//
// prosper's builders append into the GUEST's command buffer, and a guest reserves that buffer from
// the packet sizes it was compiled against. A builder that emits more dwords than the hardware
// packet it stands for therefore overruns the reservation — and the failure does not look like a
// packet-size problem. On Asterix & Obelix - Babylon Mission (#1748) it looked like a 210 MiB/s heap
// leak: the append did not fit, the Dcb's "buffer full" callback fired, and the guest's chunk
// allocator handed over a fresh ~600 KiB command-buffer chunk for every submit until direct memory
// was gone.
//
// The defect is invisible in most titles, and that asymmetry is why it needs a probe rather than a
// crash to find it: a guest that calls `sceAgc*GetSize` is TOLD prosper's size and reserves exactly
// what prosper will write, so it stays self-consistent at any size. Only a guest with the sizes
// inlined from the AGC headers — which cannot be told — is exposed. The bug is therefore silent in
// every title that asks and fatal in the one that does not, and the next affected title may not
// crash at all: it may simply churn command-buffer chunks and run slowly.
//
// Two gated reports, both off by default and neither able to gate or alter a single write:
//
//   PROSPER_DCBFULL=1  every buffer-full callback, with the sub-op that triggered it and the dwords
//                      needed vs available. A SMALL window is the signature: a multi-hundred-KiB
//                      buffer filling up is ordinary growth, while a window of a few dozen dwords is
//                      a guest reservation prosper has just overrun.
//   PROSPER_DCBWIN=N   every packet appended into a window of N dwords or fewer (N=1 means the
//                      default 64). A tightly sized window states the guest's own per-packet budget
//                      in hardware sizes, so its contents ARE the reference for the packets in it.
struct AgcDcb;
const char* dcb_subop_name(uint32_t r);
void dcb_report_full(const AgcDcb* dcb, uint32_t need);
void dcb_report_window(const AgcDcb* dcb, uint32_t n, uint32_t op, uint32_t r);
void dcb_diag_tick(bool was_full);
inline bool dcb_diag_full() {
    static const bool v = getenv("PROSPER_DCBFULL") != nullptr;
    return v;
}
inline uint32_t dcb_diag_win() {
    static const uint32_t v = [] {
        const char* e = getenv("PROSPER_DCBWIN");
        if (!e) return 0u;
        const long n = strtol(e, nullptr, 0);
        if (n <= 0) return 0u;                 // explicit 0 (or junk) means OFF, not "the default"
        return n > 1 ? (uint32_t)n : 64u;      // PROSPER_DCBWIN=1 selects the default 64
    }();
    return v;
}
// Which builder is inside allocate_dw right now, so the buffer-full report can name it. Per-thread:
// several guest threads build into their own Dcbs concurrently, and a shared global would attribute
// one thread's overrun to another's packet. 0xffffffff = a raw allocate_dw with no sub-op (CbNop,
// the type-2 filler).
//
// `thread_local` is safe here even though guest threads run with the guest's `%fs` (see the aliasing
// warning in hle_kernel.cpp): an HLE only ever runs behind an import stub, and the stub swaps back to
// the HOST `%fs` for the duration of the call. Both writer and reader are inside that window, in the
// same call, on the same thread.
constexpr uint32_t kDcbDiagRaw = 0xffffffffu;
inline thread_local uint32_t g_dcb_diag_r = kDcbDiagRaw;
inline thread_local uint32_t g_dcb_diag_op = 0;

// --- The Draw Command Buffer (the game's own struct; we cast the guest pointer). Kyty layout
// (Graphics.cpp:777): a dword ring [bottom,top) with a write cursor and a "buffer full" callback. ---
struct AgcDcb {
    uint32_t* bottom;       // +0x00 buffer base
    uint32_t* top;          // +0x08 buffer end
    uint32_t* cursor_up;    // +0x10 current write ptr
    uint32_t* cursor_down;  // +0x18 reserve limit
    bool (PROSPER_SYSV_ABI *callback)(AgcDcb*, uint32_t, void*);  // +0x20 buffer-full callback (guest fn)
    void*     user_data;    // +0x28
    uint32_t  reserved_dw;  // +0x30

    uint32_t available_dw() const {
        auto avail = (uint32_t)(cursor_down - cursor_up);
        return avail > reserved_dw ? avail - reserved_dw : 0;
    }
    // Invoke the guest's buffer-full callback. This is a HOST -> GUEST call, and the two directions
    // are not symmetric: guest -> host conversion happens in the emitted import stub, but nothing
    // converts a call the other way. PROSPER_SYSV_ABI is empty on every platform today (see
    // dispatch.hpp), so on Windows a direct call through this pointer uses MS-x64 registers
    // (rcx/rdx/r8) while the guest reads SysV (rdi/rsi/rdx) -- the arguments arrive shifted by one
    // position and the guest dereferences a count as a pointer.
    //
    // #2194: measured in Blue Prince. prosper read a perfectly valid user_data
    // (`[dcbfull] need=7 cb=0x4113d8f80 user=0x20108ddf50`) and the guest callback received
    // `rdi=0x7 rsi=0x40000000 rdx=0x7` -- its third SysV argument picking up our second MS-x64 one,
    // `n + reserved_dw`. It faults on `[rdi+8]` and takes the title's primary thread down with it.
    // Linux is unaffected because SysV is native there, which is why this only ever bit on Windows.
    //
    // Same treatment the AvPlayer guest callbacks already get (`avp_fire`, hle_service.cpp).
    bool invoke_full_callback(uint32_t need) {
#ifdef _WIN32
        // bool is returned in AL with the upper bits of RAX unspecified -- the guest's own epilogue
        // is `setbe al`, which leaves them as whatever was there. Read one byte, not eight.
        const uint64_t r = prosper_call_guest_sysv4((uint64_t)(uintptr_t)callback,
                                                    (uint64_t)(uintptr_t)this,
                                                    (uint64_t)need,
                                                    (uint64_t)(uintptr_t)user_data, 0);
        return (uint8_t)r != 0;
#else
        return (uint8_t)call_guest((uint64_t)(uintptr_t)callback, (uint64_t)(uintptr_t)this, need,
                                   (uint64_t)(uintptr_t)user_data) != 0;
#endif
    }

    uint32_t* allocate_dw(uint32_t n) {
        if (n == 0) return nullptr;
        if (n > available_dw()) {
            dcb_report_full(this, n);          // #1756 probe; no-op unless PROSPER_DCBFULL
            // Name WHY a full buffer stayed full. The three outcomes are different defects and the
            // drop looks identical from downstream: no callback installed at all, a callback that
            // declined, and a callback that succeeded but did not actually free enough room.
            if (!callback || !invoke_full_callback(n + reserved_dw)) {
                static std::atomic<uint64_t> f{0};
                const uint64_t k = f.fetch_add(1) + 1;
                if (k <= 4 || (k & (k - 1)) == 0)
                    fprintf(stderr, "[agc] DCB FULL #%llu: need=%u %s -- callback %s\n",
                            (unsigned long long)k, n,
                            callback ? "" : "(none installed)",
                            callback ? "DECLINED" : "absent");
                return nullptr;
            }
            if (available_dw() < n) {
                static std::atomic<uint64_t> g{0};
                const uint64_t k = g.fetch_add(1) + 1;
                if (k <= 4 || (k & (k - 1)) == 0)
                    fprintf(stderr, "[agc] DCB FULL #%llu: need=%u -- callback SUCCEEDED but left "
                                    "only %u dwords\n",
                            (unsigned long long)k, n, available_dw());
                return nullptr;
            }
        }
        uint32_t* r = cursor_up;
        cursor_up += n;
        return r;
    }
};

// --- Known DCB ring extents, so a packet patcher can validate its target without a syscall (#1650).
//
// The Set*RegsIndirect patchers are handed a pointer the guest got back from prosper's OWN builder
// and they STORE through it. The correct predicate for that is gpu::guest_writable — but it is
// UNCACHED, and on Linux it fopen()s and parses /proc/self/maps on EVERY call, while these patchers
// run per draw (Blue Prince assembles its register arrays incrementally: record num=0, then
// PatchSetAddress + PatchAddRegisters — see command_processor.hpp's #1264 note). guest_readable is
// cheaper but is the WRONG predicate in front of a store (#1654: a read-only mapping passes it and
// then faults), and its thread-local range cache only consults submit_ranges while a renderer submit
// scope is active, which the DCB-build path is not.
//
// So remember the ring each such packet is built into. A pointer inside a remembered [bottom, top)
// with room for the whole packet is memory this file allocated from the guest's own command buffer
// and has already written a header into, so it is mapped and writable and no probe is needed.
//
// This registry is ONLY an accelerator: a hit skips a probe, a miss falls through to guest_writable.
// It can never cause a refusal that guest_writable would not also cause, which is what keeps the
// safety argument on the predicate rather than on the cache. Its one false-accept mode is a STALE
// extent — the guest freeing a ring between building a packet and patching it, which would be a
// guest bug, since it is about to submit that ring — and on that path the behaviour is exactly what
// master does today with no check at all, so the residual risk is a strict subset of the status quo.
//
// Per-thread, for the reason given above for g_dcb_diag_r: a Dcb is built by one thread, and a
// shared global would let one thread's ring vouch for another's pointer. A cross-thread patch simply
// misses and takes the probe path, which is correct, merely slower.
//
// EVICTION IS FIFO ROUND-ROBIN, NOT LRU/MRU — lookup scans all slots, but insertion overwrites the
// oldest regardless of use. So a thread cycling through MORE than kDcbExtentSlots live rings can
// evict a ring it is still patching into and thrash to a near-zero hit rate, paying a probe per
// call where a smaller working set pays none. That is a PERFORMANCE cliff only — every miss still
// gets the correct answer from guest_writable — but it is the reason this is sized above the one
// ring the measured titles use rather than at 1, and the reason the number is stated here rather
// than tuned silently. If a title is ever seen thrashing it, promote the policy to LRU (move a hit
// to the front) before growing the array; the scan is linear, so the array cannot grow far.
constexpr size_t kDcbExtentSlots = 4;
struct DcbExtent { uintptr_t bottom = 0, top = 0; };
inline thread_local DcbExtent g_dcb_extents[kDcbExtentSlots];
inline thread_local uint32_t g_dcb_extent_next = 0;
// How many patcher calls missed the registry and paid for the OS write probe. The registry's whole
// purpose is to keep this at zero on the hot path, and a performance property nobody can observe is
// one that regresses silently — so it is exported (prosper_agc_patch_probe_count) for tests.
inline std::atomic<uint64_t> g_patch_probe_calls{0};

inline void remember_dcb_extent(const AgcDcb* dcb) {
    if (!dcb || !dcb->bottom || dcb->top <= dcb->bottom) return;
    const auto bottom = (uintptr_t)dcb->bottom, top = (uintptr_t)dcb->top;
    for (const auto& e : g_dcb_extents)
        if (e.bottom == bottom && e.top == top) return;      // already known; the common case
    g_dcb_extents[g_dcb_extent_next] = DcbExtent{bottom, top};
    g_dcb_extent_next = (g_dcb_extent_next + 1u) % (uint32_t)kDcbExtentSlots;
}
// True when [p, p+bytes) lies wholly inside a remembered ring. The whole-packet requirement matters:
// a pointer near the ring's end whose packet would run off the top is not one of our packets.
inline bool in_known_dcb(uintptr_t p, size_t bytes) {
    if (!p || !bytes) return false;
    for (const auto& e : g_dcb_extents)
        if (e.bottom && p >= e.bottom && p < e.top && (size_t)(e.top - p) >= bytes) return true;
    return false;
}

const char* dcb_subop_name(uint32_t r) {
    switch (r) {
        case R_DRAW_INDEX:                 return "DrawIndex";
        case R_DRAW_INDEX_AUTO:            return "DrawIndexAuto";
        case R_DRAW_RESET:                 return "ResetQueue";
        case R_WAIT_FLIP_DONE:             return "WaitUntilSafeForRendering";
        case R_PUSH_MARKER:                return "PushMarker";
        case R_POP_MARKER:                 return "PopMarker";
        case R_SH_REGS_INDIRECT:           return "SetShRegsIndirect";
        case R_CX_REGS_INDIRECT:           return "SetCxRegsIndirect";
        case R_UC_REGS_INDIRECT:           return "SetUcRegsIndirect";
        case R_ACQUIRE_MEM:                return "AcquireMem";
        case R_WRITE_DATA:                 return "WriteData";
        case R_WAIT_MEM_64:                return "WaitRegMem";
        case R_FLIP:                       return "SetFlip";
        case R_RELEASE_MEM:                return "ReleaseMem/EopAction";
        case R_DMA_DATA:                   return "DmaData";
        case R_DISPATCH_DIRECT:            return "Dispatch";
        case R_INDEX_BASE:                 return "SetIndexBuffer";
        case R_INDEX_COUNT:                return "SetIndexCount";
        case R_DRAW_INDEX_OFFSET:          return "DrawIndexOffset";
        case R_JUMP:                       return "Jump";
        case R_SET_PRED:                   return "SetPredication";
        case R_SET_BASE_INDIRECT_ARGS:     return "SetBaseIndirectArgs";
        case R_STALL_COMMAND_BUFFER_PARSER: return "StallCommandBufferParser";
        case R_DRAW_INDEX_INDIRECT:        return "DrawIndexIndirect";
        case R_DRAW_INDIRECT:              return "DrawIndirect";
        case R_DISPATCH_INDIRECT:          return "DispatchIndirect";
        case R_DISPATCH_INDIRECT_ADDR:     return "AcbDispatchIndirect";
        // A raw allocate_dw with no sub-op (CbNop's 1-dword form, the type-2 filler). Without its own
        // case it would print as "(op-carried)" and be indistinguishable from a real op-carried packet.
        case kDcbDiagRaw:                  return "raw-allocate";
        // Everything else is named by its PM4 opcode, not a custom sub-op; both reports print `op=0x..`
        // alongside, which is what identifies it (0x76 SET_SH_REG, 0x46 EVENT_WRITE, 0x2f NUM_INSTANCES…).
        default:                           return "(op-carried)";
    }
}
// A ZERO FROM A GATED PROBE MUST PROVE IT WAS ARMED. #1756's corpus census concluded that Syberia
// issues no buffer-full callbacks at all, and that negative went into a permanent `## Ruled out`
// row — but an unarmed run produces exactly the same empty log as a clean one, so the conclusion
// rested on the operator having set the variable correctly. It now rests on the log: when either
// probe is armed the first packet emits a banner, and every 2^20 packets a tally reports how many
// were observed and how many buffer-full events fired. A run whose log contains
// `[dcbdiag] armed` and `full=0` measured zero; a run containing neither measured nothing, and the
// difference is visible without re-running anything.
std::atomic<uint64_t> g_dcb_diag_packets{0}, g_dcb_diag_fulls{0};
// Totals at exit as well, for a clean shutdown. Do not rely on it: a `timeout`-bounded diagnostic
// run dies on SIGTERM and never runs static destructors, which is why the periodic tally above is
// the primary evidence and its interval is small.
struct DcbDiagSummary {
    ~DcbDiagSummary() {
        const uint64_t n = g_dcb_diag_packets.load(std::memory_order_relaxed);
        if (!n) return;
        fprintf(stderr, "[dcbdiag] TOTAL seen=%llu packets, full=%llu buffer-full events\n",
                (unsigned long long)n,
                (unsigned long long)g_dcb_diag_fulls.load(std::memory_order_relaxed));
    }
};
DcbDiagSummary g_dcb_diag_summary;
void dcb_diag_tick(bool was_full) {
    if (was_full) { g_dcb_diag_fulls.fetch_add(1, std::memory_order_relaxed); return; }
    const uint64_t n = g_dcb_diag_packets.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1)
        fprintf(stderr, "[dcbdiag] armed: DCBFULL=%d DCBWIN=%u -- this line proves the probe is live; "
                        "a run without it measured nothing\n",
                dcb_diag_full() ? 1 : 0, dcb_diag_win());
    // Every 2^14 packets, not 2^20: these runs are `timeout`-bounded, so SIGTERM skips the exit
    // summary below, and a low-volume title (Syberia emits well under 2^20 in 45 s) would otherwise
    // produce no tally at all — leaving "measured zero" and "never armed" looking identical, which
    // is the whole failure this reporting exists to prevent.
    if ((n & 0x3fffu) == 0)
        fprintf(stderr, "[dcbdiag] seen=%llu packets, full=%llu buffer-full events\n",
                (unsigned long long)n, (unsigned long long)g_dcb_diag_fulls.load(std::memory_order_relaxed));
}
void dcb_report_full(const AgcDcb* dcb, uint32_t need) {
    if (!dcb_diag_full() || !dcb) return;
    dcb_diag_tick(true);
    const uint32_t window = dcb->bottom && dcb->cursor_down
                          ? (uint32_t)(dcb->cursor_down - dcb->bottom) : 0;
    // Bound the report. A title whose command buffer simply grows produces one of these per chunk
    // for its whole run; the interesting population is the first few hundred, and the per-window-size
    // census the reader wants survives truncation because tight windows repeat.
    static std::atomic<uint32_t> n{0};
    const uint32_t i = n.fetch_add(1, std::memory_order_relaxed);
    if (i >= 512 && (i & 8191u) != 0) return;
    fprintf(stderr, "[dcbfull] #%u %s op=0x%x need=%u avail=%u reserved=%u window=%u dw at +%u cb=%p user=%p dcb=%p\n",
            i, dcb_subop_name(g_dcb_diag_r), g_dcb_diag_op, need, dcb->available_dw(), dcb->reserved_dw, window,
            dcb->bottom && dcb->cursor_up ? (unsigned)(dcb->cursor_up - dcb->bottom) : 0,
            (void*)(uintptr_t)dcb->callback, (void*)(uintptr_t)dcb->user_data, (const void*)dcb);
}
void dcb_report_window(const AgcDcb* dcb, uint32_t n, uint32_t op, uint32_t r) {
    // begin_packet is the hottest path in the HLE (millions of packets per minute), so do nothing at
    // all — not even the two thread-local stores that name the builder for the buffer-full report —
    // unless one of the probes is armed. One relaxed load of a function-local static guard is the
    // entire cost of an unarmed run.
    static const bool armed = dcb_diag_full() || dcb_diag_win() != 0;
    if (!armed) return;
    dcb_diag_tick(false);                   // banner + periodic tally, so a zero is self-evidencing
    g_dcb_diag_r = r; g_dcb_diag_op = op;   // remembered for the buffer-full report just below
    const uint32_t limit = dcb_diag_win();
    if (!limit || !dcb || !dcb->bottom || !dcb->cursor_down) return;
    const uint32_t window = (uint32_t)(dcb->cursor_down - dcb->bottom);
    if (!window || window > limit) return;
    static std::atomic<uint32_t> reported{0};
    if (reported.fetch_add(1, std::memory_order_relaxed) >= 4096) return;
    fprintf(stderr, "[dcbwin] window=%u dw : %s n=%u op=0x%x at +%u (avail %u)\n",
            window, dcb_subop_name(r), n, op,
            (unsigned)(dcb->cursor_up - dcb->bottom), dcb->available_dw());
}

// Helper: allocate `n` dwords and set the header; returns cmd (or nullptr).
inline uint32_t* begin_packet(uint64_t buf, uint32_t n, uint32_t op, uint32_t r, uint32_t** out) {
    auto* dcb = (AgcDcb*)(uintptr_t)buf;
    if (!dcb) { *out = nullptr; return nullptr; }
    // A type-3 PM4 packet's length is a 14-bit field encoded as (n-2), so a valid packet is 2..0x4001
    // dwords. An out-of-range n wraps the length field and emits a header claiming a tiny packet for a
    // physically huge one — mis-framing (truncating) the rest of the submit fold. This is the shared
    // choke point for every builder, so guarding it here covers WriteData, CbNop and the SetShReg range
    // at once (#450, the overflow sibling of #401's num==1 underflow). Reject rather than corrupt.
    if (n < 2u || n > 0x4001u) { *out = nullptr; return nullptr; }
    dcb_report_window(dcb, n, op, r);          // #1756 probe; no-op unless PROSPER_DCBWIN
    uint32_t* cmd = dcb->allocate_dw(n);
    if (cmd) cmd[0] = PM4(n, op, r);
    else {
        // A REFUSED allocation drops the packet — a draw, a dispatch, a state write — with no
        // trace anywhere downstream: the fold simply never sees it, and the result is a frame
        // missing geometry that looks exactly like a shader or resource defect. That is the
        // failure the charter's fail-visible rule exists to prevent, and this is the one choke
        // point every builder goes through, so one counter here covers all of them.
        //
        // Unconditional and rate-limited rather than env-gated: a run that silently drops draws
        // must say so without anyone having guessed in advance to ask.
        static std::atomic<uint64_t> refused{0};
        const uint64_t k = refused.fetch_add(1) + 1;
        if (k <= 8 || (k & (k - 1)) == 0)      // first 8, then powers of two
            fprintf(stderr,
                    "[agc] PACKET DROPPED #%llu: dcb=%p has no room for %u dwords (op=0x%x r=0x%x "
                    "%s) -- raw=%d reserved=%u available=%u -- this packet never reaches the fold\n",
                    (unsigned long long)k, (void*)dcb, n, op, r, dcb_subop_name(r),
                    (int)(dcb->cursor_down - dcb->cursor_up), dcb->reserved_dw,
                    dcb->available_dw());
    }
    *out = cmd;
    return cmd;
}
// A packet of which prosper needs `used` dwords and the console writes `console`. The guest may have
// the console's size compiled in, and submits everything it reserved, so the rest belongs to this
// packet: words that no packet covers stop the decoder (Super Meat Boy 3D's waits).
inline uint32_t* begin_console_sized(uint64_t buf, uint32_t used, uint32_t console, uint32_t op,
                                     uint32_t r, uint32_t** out) {
    if (begin_packet(buf, console, op, r, out)) std::fill(*out + used, *out + console, 0u);
    return *out;
}

// Diagnostic budget for a refused patch, keyed by CALL SITE (#1650).
//
// This used to be one `static std::atomic<int>` inside patch_check, i.e. a single 8-message budget
// shared by every patcher family in this translation unit. Eight refusals anywhere spent it for
// everyone, so the first refusal of a family that started misbehaving later was silent — and a guest
// write prosper declines without saying so is exactly the failure the charter's fail-visible rule
// exists to prevent. `who` is a distinct string literal per patcher, so its address identifies the
// call site and every future call site gets its own budget without anyone remembering to add one.
// Only reached when a patch is actually refused, so it is off every hot path.
inline bool patch_budget_ok(const char* who) {
    struct Slot { std::atomic<const char*> who{nullptr}; std::atomic<int> n{0}; };
    static Slot slots[16];
    static std::atomic<int> overflow{0};
    for (auto& s : slots) {
        const char* cur = s.who.load(std::memory_order_acquire);
        if (!cur) {
            const char* expect = nullptr;
            // Whoever wins the CAS owns the slot; the loser reads back the winner's `who` and
            // either matches it or moves on to the next slot.
            cur = s.who.compare_exchange_strong(expect, who, std::memory_order_acq_rel) ? who : expect;
        }
        if (cur == who) return s.n.fetch_add(1, std::memory_order_relaxed) < 8;
    }
    return overflow.fetch_add(1, std::memory_order_relaxed) < 8;   // more call sites than slots
}

// Verify a to-be-patched packet's own header sub-op before writing — a mismatch means the RE
// drifted, so log loudly and refuse to corrupt the stream. Shared by the sync-packet address
// patchers (#213/#222), SetPacketPredication (#319) and the indirect-register family (#1650).
inline bool patch_check(uint32_t* cmd, uint32_t want_r, const char* who) {
    uint32_t r = (cmd[0] >> 2) & (R_NUM - 1u), op = (cmd[0] >> 8) & 0xffu;
    if (op == IT_NOP && r == want_r) return true;
    if (patch_budget_ok(who))
        fprintf(stderr, "[agc] %s: header 0x%08x is not the expected packet (op=0x%x r=0x%x want r=0x%x) -- patch refused\n",
                who, cmd[0], op, r, want_r);
    return false;
}

// May `cmd` be dereferenced AND stored to for `bytes`? Answer from the DCB ring registry first (a
// range compare, no syscall), and only probe the OS when the pointer is not in a ring we built into.
// The probe is the WRITE predicate deliberately: every caller of this stores, and guest_readable
// accepts a read-only mapping that would then fault (#1654). A refusal is always reported.
inline bool patch_target_writable(uint64_t cmd_addr, size_t bytes, const char* who) {
    if (in_known_dcb((uintptr_t)cmd_addr, bytes)) return true;
    g_patch_probe_calls.fetch_add(1, std::memory_order_relaxed);
    if (gpu::guest_store_allowed(cmd_addr, (uint32_t)bytes)) return true;
    if (patch_budget_ok(who))
        fprintf(stderr, "[agc] %s: packet 0x%llx (%zu bytes) is not writable guest memory -- patch refused\n",
                who, (unsigned long long)cmd_addr, bytes);
    return false;
}

}  // namespace

// Test/diagnostic accessor for the #1650 registry: how many patcher calls missed the known-ring
// registry and paid for an OS write probe. Zero growth across a draw is the property the registry
// exists to provide, and this is what lets a test assert it instead of assuming it.
extern "C" uint64_t prosper_agc_patch_probe_count() {
    return g_patch_probe_calls.load(std::memory_order_relaxed);
}

// --- Dcb append functions (a0 = Dcb*, return = the allocated packet pointer). ------------------
HLE(agc_dcb_reset_queue) {  // (buf, op=0x3ff, state=0)
    // The console writes more (13 dwords, 7 for a compute queue), but op decides how much and only
    // op 1 is measured. Games size this one by building it, so the length is not compiled in.
    uint32_t* cmd; if (!begin_packet(a0, 2, IT_NOP, R_DRAW_RESET, &cmd)) return 0;
    cmd[1] = 0; return (uint64_t)(uintptr_t)cmd;
}
// Debug markers are regular DCB packets. The old +kSrjIVxKFE handler mistook PushMarker for a
// context constructor and zeroed live DCB state on every call (#641). Preserve the NUL-terminated
// marker text in the packet, as Kyty's Gen4 implementation does; the command processor may ignore
// the semantic marker, but the stream remains correctly framed and tools can recover its label.
HLE(agc_dcb_push_marker) {  // (buf, const char* marker)
    const char* marker = (const char*)(uintptr_t)a1;
    if (!marker) return 0;
    constexpr size_t kMaxMarkerBytes = 0x4000u * sizeof(uint32_t);
    size_t bytes = strnlen(marker, kMaxMarkerBytes);
    if (bytes == kMaxMarkerBytes) return 0;
    bytes++;  // include NUL
    uint32_t dwords = 1u + (uint32_t)((bytes + sizeof(uint32_t) - 1u) / sizeof(uint32_t));
    uint32_t* cmd; if (!begin_packet(a0, dwords, IT_NOP, R_PUSH_MARKER, &cmd)) return 0;
    memset(cmd + 1, 0, (dwords - 1u) * sizeof(uint32_t));
    memcpy(cmd + 1, marker, bytes);
    return (uint64_t)(uintptr_t)cmd;
}
HLE(agc_dcb_pop_marker) {  // (buf)
    uint32_t* cmd;
    if (!begin_console_sized(a0, 2, 3, IT_NOP, R_POP_MARKER, &cmd)) return 0;
    cmd[1] = 0;
    return (uint64_t)(uintptr_t)cmd;
}
// qj7QZpgr9Uw (buf, op) — save, restore or reset the context registers. The symbol's name is unknown.
// It was read as an alignment filler, which dropped the operation: AGC's "Decompress Htile" and
// "Eliminate Fast Clear" helpers open with op 3 and end with op 2, and their viewport, depth range and
// DB_RENDER_CONTROL then stayed in force for every draw after them.
// The operations are the CMD field of the hardware's CLEAR_STATE packet, which its sibling
// sceAgcDcbContextStateOp builds from the same argument on a console
// (tests/data/console_oracle/agcbuild.golden.tsv). CONFIDENCE: HIGH for the pairing (the guest passes
// 1 or 3 before and 2 after), MED for the packet's size.
HLE(agc_dcb_context_state) {
    auto* dcb = reinterpret_cast<AgcDcb*>(static_cast<uintptr_t>(a0));
    if (!dcb) return 0;
    g_dcb_diag_r = kDcbDiagRaw; g_dcb_diag_op = 0;       // #1756: not routed through begin_packet
    uint32_t* cmd = dcb->allocate_dw(1);
    if (!cmd) return 0;
    const auto op = static_cast<uint32_t>(a1);
    constexpr auto kLast = static_cast<uint32_t>(gpu::ContextStateOp::PushAndClear);
    static std::atomic<bool> told{false};
    if (op > kLast && !told.exchange(true))
        (void)std::fprintf(stderr, "[agc] context state operation 0x%x is unknown and ignored\n",
                           op);
    *cmd = op > kLast ? 0x80000000u : gpu::context_state_word(op);
    return reinterpret_cast<uint64_t>(cmd);
}

// Initialise the 32-entry pixel-interpolant descriptor table used by the Gen5 driver. Dragon Quest
// VII calls this for every graphics pipeline and later submits the low dwords as virtual offsets;
// returning success without touching `out` left those offsets uninitialised. Descriptor-specific
// translation is not implemented yet, so keep the bounded identity fallback explicit.
// CONFIDENCE: HIGH on output/count and the default encoding (live caller and command stream), LOW
// on the unused descriptor inputs; they remain deliberately uninterpreted.
static void agc_write_interpolant_defaults(uint64_t* out) {
    constexpr uint64_t kDefaultEntry = 0x10000000ull;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t low = static_cast<uint32_t>(kDefaultEntry) + i;
        const uint32_t high = static_cast<uint32_t>(kDefaultEntry >> 37u) * 32u + i;
        out[i] = (static_cast<uint64_t>(high) << 32u) | low;
    }
}

HLE(agc_build_interpolant_mapping) {  // (uint64_t out[32], opaque descriptor, opaque source)
    if (!a0 || !gpu::guest_store_allowed(a0, 32u * sizeof(uint64_t))) return kAgcErrInvalidArg;
    auto* out = reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(a0));
    agc_write_interpolant_defaults(out);
    return 0;
}
HLE(agc_dcb_set_num_instances) {  // (buf, num_instances)
    uint32_t* cmd; if (!begin_packet(a0, kDwSetNumInstances, IT_NUM_INSTANCES, 0, &cmd)) return 0;
    cmd[1] = (uint32_t)a1;
    return (uint64_t)(uintptr_t)cmd;
}
HLE(agc_dcb_wait_safe_for_rendering) {  // (buf, video_out_handle, display_buffer_index)
    uint32_t* cmd; if (!begin_packet(a0, 7, IT_NOP, R_WAIT_FLIP_DONE, &cmd)) return 0;
    cmd[1] = (uint32_t)a1; cmd[2] = (uint32_t)a2; cmd[3] = cmd[4] = cmd[5] = cmd[6] = 0;
    return (uint64_t)(uintptr_t)cmd;
}
static uint64_t set_register_direct(uint64_t buf, uint64_t packed_reg, uint32_t opcode) {
    uint32_t* cmd; if (!begin_packet(buf, kDwSetRegisterDirect, opcode, 0, &cmd)) return 0;
    cmd[1] = (uint32_t)(packed_reg & 0xffffffffu);
    cmd[2] = (uint32_t)(packed_reg >> 32u);
    return (uint64_t)(uintptr_t)cmd;
}
// ShaderRegister is passed by value as {uint32_t offset, uint32_t value}, packed into a1 by the
// SysV ABI. These are real hardware SET_*_REG packets; keeping the register class in the opcode lets
// the command processor update the correct persistent register file before the next draw (#395 F5).
HLE(agc_dcb_set_cx_register_direct) { return set_register_direct(a0, a1, IT_SET_CONTEXT_REG); }
HLE(agc_dcb_set_sh_register_direct) { return set_register_direct(a0, a1, IT_SET_SH_REG); }
HLE(agc_dcb_set_uc_register_direct) { return set_register_direct(a0, a1, IT_SET_UCONFIG_REG); }
static uint64_t set_regs_indirect(uint64_t buf, uint64_t regs, uint64_t num_regs, uint32_t r) {
    uint32_t* cmd;
    if (!begin_console_sized(buf, 4, kDwSetRegsIndirect, IT_NOP, r, &cmd)) return 0;
    // Remember which ring this packet lives in, so the matching patchers can validate the pointer
    // the guest hands back to them by range compare instead of a per-draw /proc/self/maps parse
    // (#1650). Recorded after begin_packet succeeded, so the extent is one we really allocated from.
    remember_dcb_extent((const AgcDcb*)(uintptr_t)buf);
    cmd[1] = (uint32_t)num_regs; cmd[2] = (uint32_t)(regs & 0xffffffffu); cmd[3] = (uint32_t)(regs >> 32u);
    // PROSPER_REGBLOAT (#1264): record-time provenance for the register-array bloat investigation —
    // correlate each packet's ORIGINAL count with later PatchAddRegisters growth and the fold-time
    // garbage seen in command_processor's [regbloat] log.
    static const bool regbloat = getenv("PROSPER_REGBLOAT") != nullptr;
    if (regbloat) {
        static std::atomic<int> n{0};
        if (n.fetch_add(1) < 96)
            fprintf(stderr, "[regbloat-rec] r=0x%x cmd=%p regs=0x%llx num=%llu\n", r, (void*)cmd,
                    (unsigned long long)regs, (unsigned long long)num_regs);
    }
    return (uint64_t)(uintptr_t)cmd;
}
HLE(agc_dcb_set_cx_regs_indirect) { return set_regs_indirect(a0, a1, a2, R_CX_REGS_INDIRECT); }
HLE(agc_dcb_set_sh_regs_indirect) { return set_regs_indirect(a0, a1, a2, R_SH_REGS_INDIRECT); }
HLE(agc_dcb_set_uc_regs_indirect) { return set_regs_indirect(a0, a1, a2, R_UC_REGS_INDIRECT); }
HLE(agc_dcb_set_index_size) {  // (buf, index_size, cache_policy)
    uint32_t* cmd;
    if (!begin_console_sized(a0, 2, kDwSetIndexSize, IT_INDEX_TYPE, 0, &cmd)) return 0;
    cmd[1] = (uint32_t)a1; return (uint64_t)(uintptr_t)cmd;
}
HLE(agc_dcb_draw_index_auto) {  // (buf, index_count, modifier)
    uint32_t* cmd; if (!begin_packet(a0, kDwDrawIndexAuto, IT_NOP, R_DRAW_INDEX_AUTO, &cmd)) return 0;
    cmd[1] = (uint32_t)a1;
    // Store the draw modifier (ShaderDrawModifier bits) instead of dropping it, and zero the
    // packet tail — cmd[3..6] previously carried stale ring-buffer memory inside a packet whose
    // header says len=7 (poisoned GFXLOG dumps; live bug the moment a consumer reads past pl[0]).
    cmd[2] = (uint32_t)(a2 & 0xffffffffu); cmd[3] = (uint32_t)(a2 >> 32u);
    cmd[4] = cmd[5] = cmd[6] = 0;
    return (uint64_t)(uintptr_t)cmd;
}
// sceAgcDcbDrawIndex (NID q88lQ+GP5Yk, name via shadPS4 aerolib.inl) — the indexed-draw sibling of
// DrawIndexAuto: (Dcb* buf, uint32_t index_count, const void* indices, uint64_t modifier).
// Kyty has no Gen5 reference, but the a1/a2 roles are pinned by its Gen4 pair: GraphicsDrawIndex
// (Graphics.cpp:313) emits this same R_DRAW_INDEX custom packet as cmd[1]=index_count,
// cmd[2..3]=index_addr lo/hi, and its CommandProcessor consumer cp_op_draw_index
// (GraphicsRun.cpp:2757) reads buffer[0]=index_count, buffer[1..2]=index_addr — CONFIDENCE: HIGH.
// a3 follows the Gen5 Dcb convention of a trailing 64-bit ShaderDrawModifier (cf.
// GraphicsDcbDrawIndexAuto (buf, index_count, modifier), Graphics.cpp:1971), where Gen4 carried
// 32-bit flags+type instead — CONFIDENCE: MED, stored raw. pm4_decode decodes this packet as
// Kind::DrawIndex (issue #63); the index ELEMENT SIZE comes from the preceding SetIndexSize packet.
HLE(agc_dcb_draw_index) {
    uint32_t* cmd; if (!begin_packet(a0, kDwDrawIndex, IT_NOP, R_DRAW_INDEX, &cmd)) return 0;
    cmd[1] = (uint32_t)a1;
    cmd[2] = (uint32_t)(a2 & 0xffffffffu); cmd[3] = (uint32_t)(a2 >> 32u);
    cmd[4] = (uint32_t)(a3 & 0xffffffffu); cmd[5] = (uint32_t)(a3 >> 32u);
    cmd[6] = 0;
    return (uint64_t)(uintptr_t)cmd;
}
// --- Gen5 indexed-draw builders (issue #232, DOLL/UE4 geometry path). ---------------------------
// DOLL's UE4 RHI submits ALL scene geometry through THREE builders that were unimplemented->0 (no
// packet appended), so every draw was silently dropped before the PM4 stream (0 DrawIndex in the
// histogram despite 5.4M calls/run each). The Messenger uses DrawIndex/DrawIndexAuto instead, so it
// never exercised this path. NIDs verified against the PS5 3.20 stub tables (../PS5-3.20_Libs):
//   l4fM9K-Lyks = sceAgcDcbSetIndexBuffer, 8N2tmT3jmC8 = sceAgcDcbSetIndexCount,
//   B+aG9DUnTKA = sceAgcDcbDrawIndexOffset.
// ABI: Kyty has no Gen5 reference for these, so args are pinned by the sce::Agc DrawCommandBuffer
// draw model + live capture (PROSPER_GFXLOG dumps a0..a3). setIndexBuffer(dcb, indexAddr);
// setIndexCount(dcb, count); drawIndexOffset(dcb, startIndex[, count]). The bound base+count thread
// through GpuState to the emitted indexed Draw (decoder R_INDEX_*; command_processor DrawIndexOffset).
// CONFIDENCE: MED (arg roles from the AGC draw model + live values; refined by the GFXLOG capture).
static std::atomic<uint64_t> g_ib_log{0};
HLE(agc_dcb_set_index_buffer) {  // (dcb, indexBufferAddr)
    if (getenv("PROSPER_GFXLOG") && g_ib_log.fetch_add(1) < 24)
        fprintf(stderr, "[agc] SetIndexBuffer dcb=0x%llx addr=0x%llx a2=0x%llx\n",
                (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2);
    uint32_t* cmd; if (!begin_packet(a0, kDwSetIndexBuffer, IT_NOP, R_INDEX_BASE, &cmd)) return 0;
    cmd[1] = (uint32_t)(a1 & 0xffffffffu); cmd[2] = (uint32_t)(a1 >> 32u);
    return (uint64_t)(uintptr_t)cmd;
}
static std::atomic<uint64_t> g_ic_log{0};
HLE(agc_dcb_set_index_count) {  // (dcb, indexCount)
    if (getenv("PROSPER_GFXLOG") && g_ic_log.fetch_add(1) < 24)
        fprintf(stderr, "[agc] SetIndexCount dcb=0x%llx count=0x%llx\n",
                (unsigned long long)a0, (unsigned long long)a1);
    uint32_t* cmd; if (!begin_packet(a0, kDwSetIndexCount, IT_NOP, R_INDEX_COUNT, &cmd)) return 0;
    cmd[1] = (uint32_t)a1;
    return (uint64_t)(uintptr_t)cmd;
}
static std::atomic<uint64_t> g_do_log{0};
HLE(agc_dcb_draw_index_offset) {  // (dcb, startIndex[, indexCount])
    if (getenv("PROSPER_GFXLOG") && g_do_log.fetch_add(1) < 24)
        fprintf(stderr, "[agc] DrawIndexOffset dcb=0x%llx off=0x%llx a2=0x%llx a3=0x%llx\n",
                (unsigned long long)a0, (unsigned long long)a1,
                (unsigned long long)a2, (unsigned long long)a3);
    uint32_t* cmd;
    if (!begin_console_sized(a0, 3, kDwDrawIndexOffset, IT_NOP, R_DRAW_INDEX_OFFSET, &cmd))
        return 0;
    cmd[1] = (uint32_t)a1;
    cmd[2] = (uint32_t)a2;   // explicit draw count if the builder passes one; 0 => use SetIndexCount
    return (uint64_t)(uintptr_t)cmd;
}

// --- Command-buffer call (Jump) + GPU predication (issue #319, the DOLL untextured-title cause). --
//
// DOLL's UE4 RHI records its per-frame BACKBUFFER COMPOSITE (the fullscreen-triangle pass that
// writes the textured scene into the VideoOut scanout buffer) NOT inline in the main Dcb, but in
// small side segments invoked via sceAgcDcbJump under sceAgcDcbSetPredication windows:
//
//   sceAgcDcbSetPredication(dcb, 1, 3, 1, condAddr)   <- begin window, 64-bit condition at condAddr
//   pkt = sceAgcDcbJump(dcb, 0, 0, target, ndw)       <- call `ndw` dwords at `target`
//   sceAgcSetPacketPredication(pkt, ...)              <- mark that jump packet as predicated
//   sceAgcDcbSetPredication(dcb, 1, 0, 1, 0)          <- end window
//
// Live capture (PROSPER_PREDLOG, title steady state): 8 such clusters per frame — the SAME two
// composite segments (one per scanout buffer 0x8fc0000000/0x8fc2000000) each invoked at 4 points
// with 4 distinct conditions; every segment is exactly `ndw` dwords of Set*RegsIndirect (full
// render state: CB_COLOR0_BASE = the scanout buffer, 3840x2160 viewport, ES PGM) + DrawIndexAuto(3)
// (a fullscreen triangle), with NO jump-back packet, and the parent stream continues after the
// cluster — so Jump is a CALL-WITH-LENGTH, not a goto. With these three calls unimplemented
// (return 0, no packet), the composite never executed and the presented backbuffer only ever held
// the direct-to-scanout UI rectangle draws — the #319 "untextured title".
//
// No Kyty/shadPS4 reference exists for these Gen5 calls; the ABI below is pinned by the live
// capture (arg roles consistent over 100k+ calls/run). CONFIDENCE: HIGH on (a3=target, a4=dword
// count) and (a4=condition address begin / 0 end) — the dword count equals the decoded segment
// length exactly, and the condition addresses are re-recorded per frame from a descending
// per-frame allocation. CONFIDENCE: MED on the remaining flag args (recorded raw in the packet).
HLE(agc_dcb_jump) {  // sceAgcDcbJump(dcb, ?, ?, target_addr, num_dw)
    if (getenv("PROSPER_PREDLOG")) {
        static std::atomic<uint64_t> n{0};
        uint64_t k = n.fetch_add(1);
        if (k < 32 || (k % 4096) == 0)
            fprintf(stderr, "[pred] DcbJump #%llu dcb=0x%llx target=0x%llx ndw=0x%llx a1=0x%llx a2=0x%llx\n",
                    (unsigned long long)k, (unsigned long long)a0, (unsigned long long)a3,
                    (unsigned long long)a4, (unsigned long long)a1, (unsigned long long)a2);
    }
    uint32_t* cmd; if (!begin_packet(a0, kDwJump, IT_NOP, R_JUMP, &cmd)) return 0;
    cmd[1] = (uint32_t)(a3 & 0xffffffffu); cmd[2] = (uint32_t)(a3 >> 32u);
    cmd[3] = (uint32_t)a4;
    // Unpredicated until sceAgcSetPacketPredication says otherwise: PM4() writes a fresh header with
    // bit 0 clear, which IS that initial state, so there is nothing to zero here.
    return (uint64_t)(uintptr_t)cmd;
}
// The compute queue's jump has one flag argument, so the target is the third
// (agcbuild_AcbJump_* against agcbuild_DcbJump_*).
HLE(agc_acb_jump) {   // sceAgcAcbJump(acb, ?, target_addr, num_dw)
    return agc_dcb_jump(a0, a1, 0, a2, a3, 0);
}
HLE(agc_dcb_set_predication) {  // sceAgcDcbSetPredication(dcb, 1, op, 1, cond_addr) / (dcb, 1, 0, 1, 0)=end
    if (getenv("PROSPER_PREDLOG")) {
        static std::atomic<uint64_t> n{0};
        uint64_t k = n.fetch_add(1);
        if (k < 32 || (k % 4096) == 0)
            fprintf(stderr, "[pred] DcbSetPredication #%llu dcb=0x%llx cond=0x%llx op=0x%llx a1=0x%llx a3=0x%llx\n",
                    (unsigned long long)k, (unsigned long long)a0, (unsigned long long)a4,
                    (unsigned long long)a2, (unsigned long long)a1, (unsigned long long)a3);
    }
    uint32_t* cmd; if (!begin_packet(a0, 4, IT_NOP, R_SET_PRED, &cmd)) return 0;
    cmd[1] = (uint32_t)(a4 & 0xffffffffu); cmd[2] = (uint32_t)(a4 >> 32u);
    // The op AND both flag arguments: one of a1/a3 carries PRED_BOOL, the polarity (#4610).
    cmd[3] = prosper::gpu::pack_set_predication_control(a2, a1, a3);
    return (uint64_t)(uintptr_t)cmd;
}
// #2157: every patcher below dereferences a caller-supplied `cmd` behind nothing but a null check,
// and each reads cmd[0] inside patch_check / dma_patch_ready before anything validates the pointer.
// patch_target_writable (landed by #1650) answers from the DCB ring registry first -- a range
// compare, no syscall -- and only probes the OS on a miss, so these families hit the registry too.
//
// The spans below are the dwords each handler actually TOUCHES, not the packet's nominal length.
// Two of them have two packet shapes, so they probe the header span first and re-probe before
// reaching the extended tail: a packet at the end of a mapping otherwise passes the header check
// and faults on the store, which is the sharper half of this issue.
HLE(agc_set_packet_predication) {  // sceAgcSetPacketPredication(packet, ...)
    // Marks an already-built packet as participating in the enclosing predication window. That is
    // bit 0 of the PM4 type-3 header — the hardware PREDICATE bit — since #3676; it used to be a
    // fifth dword appended to the packet, which made the Jump one dword wider than the
    // INDIRECT_BUFFER it stands for and cost the guest its chain link (see kDwJump).
    // Header-verified like the other packet patchers — a different packet kind means the RE
    // drifted, so refuse loudly rather than corrupt the stream.
    auto* cmd = (uint32_t*)(uintptr_t)a0; if (!cmd) return 0;
    // Reads AND writes cmd[0], and nothing else (#2157). The span shrank with the flag's home: this
    // handler no longer reaches a packet tail, so it cannot fault past a header-sized probe.
    if (!patch_target_writable(a0, sizeof(uint32_t), "SetPacketPredication")) return 0;
    if (!patch_check(cmd, R_JUMP, "SetPacketPredication")) return 0;
    cmd[0] |= 1u;
    return 0;
}

// sceAgcSuspendPoint (NID h9z6+0hEydk, name via shadPS4) — the TRC R5089 GPU suspend point the
// game forces in a loop ("Forcing call to sce::Agc::suspendPoint" spam). It has no out-params and
// no game-visible state; on a devkit it just gives the system a safe suspend opportunity.
// Returning 0 (OK) is the full contract for us — registered so it stops logging as unimplemented.
HLE(agc_suspend_point) { return 0; }

// --- #117 experiment: real appenders for the CreateWorkload Dcb builders. -----------------------
// sceAgcCbNop (LtTouSCZjHM) — append a1 padding dwords as a single NOP packet; return its pointer.
HLE(agc_cb_nop) {  // (dcb, num_dwords, ...)
    uint32_t num = (uint32_t)a1; if (!a0 || !num) return 0;
    // A type-3 NOP packet is at minimum 2 dwords (header + >=1 body). PM4() encodes the length as
    // (num-2), so num==1 would UNDERFLOW the 14-bit length field to 0x3fff — a header claiming ~0x4001
    // dwords for a physically 1-dword packet, which mis-frames (drops or truncates) the entire rest of
    // the submit fold (#401). A genuine 1-dword pad is a PM4 TYPE-2 filler NOP (0x80000000), which the
    // CP / our decoder now skips as a single dword — emit that instead of a malformed type-3 header.
    if (num == 1) {
        auto* dcb = (AgcDcb*)(uintptr_t)a0;
        g_dcb_diag_r = kDcbDiagRaw; g_dcb_diag_op = 0;   // #1756: not routed through begin_packet
        uint32_t* cmd = dcb->allocate_dw(1);
        if (!cmd) return 0;
        cmd[0] = 0x80000000u;   // PM4 type-2 single-dword NOP filler
        return (uint64_t)(uintptr_t)cmd;
    }
    uint32_t* cmd; if (!begin_packet(a0, num, IT_NOP, 0, &cmd)) return 0;
    for (uint32_t i = 1; i < num; i++) cmd[i] = 0;
    return (uint64_t)(uintptr_t)cmd;
}
// sceAgcDcbDmaData (WmAc2MEj6Io) / sceAgcAcbDmaData (-RnpfpxIhec) — append a CP-DMA packet:
//   Dcb(dcb, engine, dstSel, dstCachePolicy, dst, srcSel, srcCachePolicy, src, numBytes, ...)
//   Acb(acb,         dstSel, dstCachePolicy, dst, srcSel, srcCachePolicy, src, numBytes, ...)
// The selectors are the hardware's DMA_DATA fields (two bits each):
//   dstSel  0 memory, 1 GDS offset, 2 nowhere (a prefetch into L2), 3 memory through L2
//   srcSel  0 memory, 1 GDS offset, 2 the 32-bit immediate in `src`, 3 memory through L2
// `src` is one argument for all three meanings, as sceAgcDmaDataPatchSetSrcAddressOrOffsetOrImmediate
// says. CONFIDENCE: HIGH. Recorded on a console (tests/data/console_oracle/agcbuild.golden.tsv):
// Dcb(1,2,3,4,5) gives control word 0x26200001 = engine 1 | dstSel 2 << 20 | policy 3 << 25 |
// srcSel (5&3) << 29 with destination 4, and Acb(1,2,3,4,5) gives 0x04102000 = dstSel 1 << 20 |
// policy 2 << 25 | srcSel (4&3) << 29 | srcPolicy (5&3) << 13 with destination 3.
//
// What titles do with it:
//  - DOLL (#312) and Unity titles clear or set a label with an immediate, then wait for it. A
//    dropped write leaves the previous generation's value in a recycled label.
//  - Tactics Ogre copies movie rows from memory (srcSel 3).
//  - Uncharted (#3616) prefetches a shader into L2: dstSel 2, source and destination equal.
//  - Unity titles preload an append counter in GDS from memory and copy it back after the dispatch,
//    which is where the group count of the next indirect dispatch comes from.
//
// Custom R_DMA_DATA payload: [1..2]=dst lo/hi, [3..4]=src lo/hi, [5]=numBytes, [6]=dstSel |
// srcSel << 8 | kDmaDataAddressSource. The last bit marks every source that has to be READ (memory
// or GDS), which the executor keeps in order with the draws and dispatches around it.
// Until 2026-12 the builder took a1 for an immediate and a6 for the source kind. A non-zero
// immediate then became a copy from address 1, and a GDS source a copy from a small address; both
// were dropped as unmapped. Captures from before that carry the policies in the selector bytes.
static uint32_t dma_data_selectors(uint64_t dst_sel, uint64_t src_sel) {
    constexpr uint32_t kMemory = 3;
    const auto domain = [](uint64_t sel) {
        const auto field = static_cast<uint32_t>(sel & 3u);
        return field == 0 ? kMemory : field;
    };
    const uint32_t source = domain(src_sel);
    return domain(dst_sel) | (source << 8) | (source == 2 ? 0u : gpu::kDmaDataAddressSource);
}
static uint64_t dma_data_source(uint64_t src_sel, uint64_t src) {
    return (src_sel & 3u) == 2u ? static_cast<uint32_t>(src) : src;
}

static uint64_t label_build_pre(uint64_t dst, uint64_t num_bytes) {
    uint64_t pre = 0;
    if (num_bytes <= 8 && dst >= 0x10000 && !(dst & 3) && gpu::guest_readable(dst, sizeof pre))
        memcpy(&pre, (const void*)(uintptr_t)dst, sizeof pre);
    return pre;
}

HLE9(agc_dcb_dma_data) {
    uint64_t num_bytes = a8 <= 0x10000000ull ? a8 : 0;
    const uint32_t selectors = dma_data_selectors(a2, a5);
    const bool address_source = (selectors & gpu::kDmaDataAddressSource) != 0;
    const uint64_t src_or_imm = dma_data_source(a5, a7);
    static std::atomic<uint64_t> g_dma_n{0};
    uint32_t* cmd; if (!begin_packet(a0, kDwDmaData, IT_NOP, R_DMA_DATA, &cmd)) return 0;
    if (getenv("PROSPER_PREDLOG") || getenv("PROSPER_GFXLOG")) {
        uint64_t k = g_dma_n.fetch_add(1);
        if (k < 48 || (k % 4096) == 0)
            fprintf(stderr, "[pred] DcbDmaData #%llu cmd=%p dst=0x%llx srcOrImm=0x%llx bytes=0x%llx sels=0x%llx/0x%llx source-kind=0x%llx source-address=0x%llx selected=%s\n",
                    (unsigned long long)k, (void*)cmd, (unsigned long long)a4,
                    (unsigned long long)src_or_imm, (unsigned long long)num_bytes,
                    (unsigned long long)a2, (unsigned long long)a3,
                    (unsigned long long)a6, (unsigned long long)a7,
                    address_source ? "address" : "immediate/offset");
    }
    cmd[1] = (uint32_t)(a4 & 0xffffffffu); cmd[2] = (uint32_t)(a4 >> 32u);
    cmd[3] = (uint32_t)(src_or_imm & 0xffffffffu); cmd[4] = (uint32_t)(src_or_imm >> 32u);
    cmd[5] = (uint32_t)num_bytes;
    cmd[6] = selectors;
    if (num_bytes <= 8) {
        prosper_label_hist_dma_built(a4, a0, (uint32_t)src_or_imm, 1);   // #312 label-init form
        // #1226: the DMA-init leg of the build journal. The fence/wait/write legs already record
        // theirs; without this one, nothing can answer "did the label's content change between the
        // guest building this init and prosper executing it" now that #1756 removed the in-packet
        // build snapshot. Diagnostic-grade and prosper-private: it writes only prosper's table.
        prosper_fence_journal_record((uint64_t)(uintptr_t)cmd, a4);
    }
    return (uint64_t)(uintptr_t)cmd;
}
// The async-compute sibling (see above): no engine argument, everything else one place earlier.
HLE9(agc_acb_dma_data) {
    const uint64_t src_imm = dma_data_source(a4, a6);
    uint64_t num_bytes = a7;
    if (num_bytes > 0x10000000ull) num_bytes = 0;
    uint32_t* cmd; if (!begin_packet(a0, kDwDmaData, IT_NOP, R_DMA_DATA, &cmd)) return 0;
    cmd[1] = (uint32_t)(a3 & 0xffffffffu); cmd[2] = (uint32_t)(a3 >> 32u);
    cmd[3] = (uint32_t)(src_imm & 0xffffffffu); cmd[4] = (uint32_t)(src_imm >> 32u);
    cmd[5] = (uint32_t)num_bytes;
    cmd[6] = dma_data_selectors(a1, a4);
    if (num_bytes <= 8) {
        prosper_label_hist_dma_built(a3, a0, (uint32_t)src_imm, 2);              // #312
        prosper_fence_journal_record((uint64_t)(uintptr_t)cmd, a3);              // #1226 (see Dcb form)
    }
    return (uint64_t)(uintptr_t)cmd;
}
// sceAgcDmaDataPatchSetDstAddressOrOffset (IxYiarKlXxM) / ...SetSrcAddressOrOffsetOrImmediate
// (cdDRpqcFGbU): patch a built DMA_DATA packet's dst / src field (same patch-placeholder pattern
// as the #213 sync-packet address patchers; header-verified before writing).
//
// #1124: PPSA02664's GfxDevice "workload" flow builds a DMA_DATA packet into a temp DCB via
// sceAgcDcbDmaData, memcpy's it into the real command buffer, then DIRECTLY writes the copy's first
// qword (using the real-AGC field offset) before calling these patchers. prosper's custom 9-dword
// packet places the R_DMA_DATA header in that first dword, so the direct write clobbers the header
// to 0x00000000 — which is a PM4 type-0 word that TRUNCATES the fold walk, dropping the DMA entirely
// (verified live: the packet body survives in prosper's layout — dst at [1..2], bytes at [5] — only
// the header is lost; restoring it takes the captured gameplay submit from "0 DMA copies" to "1").
// The observed instances are the workload's 8-byte fence-label inits (#312 consumed-marker lifecycle,
// previously silently dropped here); the mechanism is general to any DMA the game post-patches.
// Since the guest is explicitly declaring "this is my DMA packet" by calling the patcher, and a real
// DMA packet can never have a zero header, restore prosper's header before patching so the copy
// executes. Guarded to the exact observed clobber (header == 0 AND a plausible DMA body: mapped
// dst, sane byte count), so a genuine non-DMA target still refuses loudly. CONFIDENCE: MED-HIGH.
static bool dma_patch_recover_header(uint32_t* cmd, const char* who) {
    if (!gpu::guest_readable((uint64_t)(uintptr_t)cmd, kDwDmaData * sizeof(uint32_t))) return false;
    if (cmd[0] != 0) return false;                                   // not the zero-clobber shape
    const uint64_t dst   = (uint64_t)cmd[1] | ((uint64_t)cmd[2] << 32);
    const uint32_t bytes = cmd[5];
    if (dst < 0x10000 || bytes == 0 || bytes > 0x10000000u) return false;  // implausible DMA body
    cmd[0] = PM4(kDwDmaData, IT_NOP, R_DMA_DATA);   // MUST match the builder: a stale literal here
                                                    // stamps a longer header over a shorter
                                                    // allocation and desyncs the submit (#1756)
    static std::atomic<int> n{0};
    if (n.fetch_add(1) < 8)
        fprintf(stderr, "[agc] %s: restored clobbered DMA header (dst=0x%llx bytes=%u) -- #1124\n",
                who, (unsigned long long)dst, bytes);
    return true;
}
// Header check for the DMA patchers: accept a valid R_DMA_DATA header, or recover the #1124
// zero-clobber; only a genuinely unexpected header reaches patch_check's loud refusal.
static bool dma_patch_ready(uint32_t* cmd, const char* who) {
    const uint32_t r = (cmd[0] >> 2) & (R_NUM - 1u), op = (cmd[0] >> 8) & 0xffu;
    if (op == IT_NOP && r == R_DMA_DATA) return true;
    if (dma_patch_recover_header(cmd, who)) return true;
    return patch_check(cmd, R_DMA_DATA, who);   // refuse loudly for any other unexpected header
}
HLE(agc_patch_dma_data_dst) {  // (cmd, address)
    auto* cmd = (uint32_t*)(uintptr_t)a0; if (!cmd) return 0;
    if (!patch_target_writable(a0, 3 * sizeof(uint32_t), "DmaDataPatchSetDst")) return 0;
    if (!dma_patch_ready(cmd, "DmaDataPatchSetDst")) return 0;
    cmd[1] = (uint32_t)(a1 & 0xffffffffu); cmd[2] = (uint32_t)(a1 >> 32u);
    // Defensive tolerance for the historical 9-dword shape, not a live path: with #1756 every packet
    // reachable here at runtime is a 7-dword one this file just built.
    uint32_t len = ((cmd[0] >> 16) & 0x3fffu) + 2;
    // Re-probe: the tail is four dwords past what the header span covered (#2157).
    if (len >= 9 && patch_target_writable(a0, 9 * sizeof(uint32_t), "DmaDataPatchSetDst")) {
        uint64_t build_pre = label_build_pre(a1, cmd[5]);
        cmd[7] = (uint32_t)build_pre; cmd[8] = (uint32_t)(build_pre >> 32);
    }
    return 0;
}
HLE(agc_patch_dma_data_src) {  // (cmd, addressOrImmediate)
    auto* cmd = (uint32_t*)(uintptr_t)a0; if (!cmd) return 0;
    if (!patch_target_writable(a0, 5 * sizeof(uint32_t), "DmaDataPatchSetSrc")) return 0;
    if (!dma_patch_ready(cmd, "DmaDataPatchSetSrc")) return 0;
    cmd[3] = (uint32_t)(a1 & 0xffffffffu); cmd[4] = (uint32_t)(a1 >> 32u);
    return 0;
}
HLE(agc_dcb_event_write) {  // (buf, event_type, address)
    // Widen the packet to carry the address (a2) like ReleaseMem (#132): an address-carrying
    // EVENT_WRITE (the timestamp/label variant) writes a completion value there, and discarding it
    // left a guest waiting on that label blocked forever. cmd[1]=event_type, cmd[2..3]=address lo/hi.
    // An address-less event (a2=0, the pipeline-sync variants: partial-flush, cache-inval) stays a
    // no-op in the CommandProcessor (event_addr==0), exactly as before.
    uint32_t* cmd; if (!begin_packet(a0, kDwEventWrite, IT_EVENT_WRITE, 0, &cmd)) return 0;
    cmd[1] = (uint32_t)(a1 & 0xffu);
    cmd[2] = (uint32_t)(a2 & 0xffffffffu); cmd[3] = (uint32_t)(a2 >> 32u);
    return (uint64_t)(uintptr_t)cmd;
}
HLE(agc_dcb_acquire_mem) {  // (buf, engine, cb_db_op, gcr_cntl, ...) — 8 dw
    uint32_t* cmd; if (!begin_packet(a0, kDwAcquireMem, IT_NOP, R_ACQUIRE_MEM, &cmd)) return 0;
    cmd[1] = (uint32_t)a2; cmd[2] = cmd[3] = cmd[4] = cmd[5] = cmd[6] = 0; cmd[7] = (uint32_t)a3;
    return (uint64_t)(uintptr_t)cmd;
}
HLE9(agc_cb_release_mem) {  // sceAgcCbReleaseMem(buf, action, gcr_cntl, dst, cache_policy, address, data_sel, data, …)
    // ABI pinned to Kyty GraphicsCbReleaseMem (Graphics.cpp:1763): a5=label address, then the two stack
    // args are data_sel (7th) and the 64-bit fence value (8th), forwarded as a6/a7 by the import bridge.
    uint64_t data_sel = a6, data = a7;
    if (getenv("PROSPER_GFXLOG"))
        fprintf(stderr, "[agc] ReleaseMem action=0x%llx dst=0x%llx addr=0x%llx data_sel=0x%llx data=0x%llx\n",
            (unsigned long long)a1,(unsigned long long)a3,(unsigned long long)a5,
            (unsigned long long)data_sel,(unsigned long long)data);
    // #312 attribution probe: the heap-corrupting writes are 32-bit value-1 fences into 0x20-
    // stride label arrays. Log each DISTINCT guest callsite that builds one (first eboot-range
    // return address on the stack), so the owning guest subsystem can be disassembled. Bounded.
    if (data_sel == 1 && data == 1) {
#ifndef _WIN32
        // #312 label watch (PROSPER_WATCH_LABEL=1): watch the first heap-resident fence label's
        // block for the game's allocator free-path writing over it while cbs still signal it.
        // Under PROSPER_WATCH_ABS the passed address is ignored (fixed slot) — call unconditionally
        // so the arm retries until the fixed slot's page is mapped.
        if (prosper_arm_label_watch &&
            (getenv("PROSPER_WATCH_ABS") || (a5 >= 0x1000000000ull && a5 < 0x1200000000ull)))
            prosper_arm_label_watch(a5);
#ifndef _WIN32
        // PROSPER_WATCH_HOT=N (#312): arm the page watch on the Nth fence BUILD targeting the
        // same heap-resident label — a long-lived hot label is exactly the population that later
        // gets freed by the guest while still being fenced (the corruption class). Catches the
        // allocator's free-path writes over it WITH call stacks (see lwatch).
        static const long hot_n = [] { const char* e = getenv("PROSPER_WATCH_HOT");
                                       return e ? atol(e) : 0; }();
        if (hot_n > 0 && prosper_arm_label_watch_force && a5 >= 0x1000000000ull && a5 < 0x1200000000ull) {
            constexpr uint32_t kHotSize = 8192;                     // direct-mapped addr -> count
            static uint64_t hot_addr[kHotSize];
            static uint32_t hot_cnt[kHotSize];
            uint32_t s = (uint32_t)((a5 >> 4) * 2654435761u) & (kHotSize - 1);
            if (hot_addr[s] != a5) { hot_addr[s] = a5; hot_cnt[s] = 0; }
            if (++hot_cnt[s] == (uint32_t)hot_n) prosper_arm_label_watch_force(a5);
        }
#endif
#endif
        static std::atomic<int> seen_n{0};
        static uint64_t seen_ra[16];
        // Diagnostic-only stack scan for guest callsite attribution. ABI arguments never come from it.
        volatile uint64_t* stack_scan = (uint64_t*)__builtin_frame_address(0);
        uint64_t ra = 0, ra2 = 0, ra3 = 0;
        for (int i = 1; i < 96; i++) {
            uint64_t v = stack_scan[i];
            // guest_va_in_module_code, not guest_va_in_module: the weak form accepts the BOOT_STUB
            // aperture, so a stack slot holding an import trampoline's address is taken for a guest
            // return address. Here that address is a CORRELATION KEY, so a stub address does not
            // merely mislabel a log line -- it changes chain identity (#2045, same fix as #2000).
            if (prosper::guest_va_in_module_code(v)) {   // #1659: was a stale literal base
                if (!ra) ra = v; else if (!ra2) ra2 = v; else { ra3 = v; break; }
            }
        }
        uint64_t key = ra2 ? ra2 : ra;
        if (key) {
            bool logged = false;
            int n = seen_n.load();
            for (int i = 0; i < n && i < 16; i++) if (seen_ra[i] == key) { logged = true; break; }
            if (!logged && n < 16) {
                seen_ra[seen_n.fetch_add(1) & 15] = key;
                fprintf(stderr, "[agc] fence1-builder ra=%s+0x%llx ra2=%s+0x%llx ra3=%s+0x%llx addr=0x%llx action=0x%llx\n",
                        prosper::guest_module_name(ra),
                        (unsigned long long)prosper::guest_module_offset(ra),
                        ra2 ? prosper::guest_module_name(ra2) : "",
                        (unsigned long long)(ra2 ? prosper::guest_module_offset(ra2) : 0),
                        ra3 ? prosper::guest_module_name(ra3) : "",
                        (unsigned long long)(ra3 ? prosper::guest_module_offset(ra3) : 0),
                        (unsigned long long)a5, (unsigned long long)a1);
            }
        }
    }
    // EOP fence: stash the label address (a5), the data_sel, the full 64-bit value, and the event action
    // into the packet so the CommandProcessor performs the completion write at SUBMIT time (correct
    // end-of-pipe timing — our GPU folds synchronously, so submit == pipe drain). CONFIDENCE: HIGH — the
    // arg positions are fixed by the AGC ABI; a5-as-label was independently confirmed (WaitRegMem polls it).
    //
    // The packet is EXACTLY 8 DWORDS, the size of the RDNA2 PM4 RELEASE_MEM it stands for (header +
    // EVENT_CNTL, DATA_CNTL, ADDRESS_LO/HI, DATA_LO/HI, INT_CTXID). This is a hard constraint, not a
    // preference: prosper's builders write into the GUEST's command buffer, and the guest reserves
    // that buffer from the REAL AGC packet sizes it was compiled against. Emitting one dword more
    // than hardware overruns the reservation. Asterix & Obelix - Babylon Mission (PPSA30490, #1748)
    // is the case that proved it: its submit epilogue is a 16-dword window holding exactly
    // sceAgcDcbAcquireMem (8) + this end-of-pipe action (8). At 9 dwords the append did not fit, the
    // DCB "buffer full" callback fired, and the guest's chunk allocator handed over a fresh ~600 KiB
    // command-buffer chunk for EVERY submit — ~210 MiB/s of direct memory, never reclaimed (the
    // chunk's own completion fence ends up in the next chunk, which is never submitted), emptying
    // the direct-memory pool in ~125 s.
    //
    // That leaves ONE spare payload dword for the #312 build-time snapshot of the destination qword,
    // so only its HIGH half is retained — which is the only half `stale_release_generation` reads
    // (it masks with 0xffffffff00000000). Keep this at 8; if a future field is needed, drop the
    // snapshot rather than growing the packet.
    uint32_t* cmd; if (!begin_packet(a0, kDwReleaseMem, IT_NOP, R_RELEASE_MEM, &cmd)) return 0;
    cmd[1] = (uint32_t)(a5 & 0xffffffffu); cmd[2] = (uint32_t)(a5 >> 32u);
    cmd[3] = (uint32_t)data_sel;
    cmd[4] = (uint32_t)(data & 0xffffffffu); cmd[5] = (uint32_t)(data >> 32u);
    cmd[6] = (uint32_t)a1;
    uint64_t build_pre = label_build_pre(a5, data_sel == 1 ? 4 : 8);
    cmd[7] = (uint32_t)(build_pre >> 32);
    if (data_sel == 1) {
        prosper_fence_journal_record((uint64_t)(uintptr_t)cmd, a5);   // #312 discriminator
        prosper_label_hist_rel_built(a5, a0);                         // #312 protocol history
    }
    return (uint64_t)(uintptr_t)cmd;
}
HLE(agc_dcb_write_data) {  // sceAgcDcbWriteData(buf, dst, cache_policy, address_or_offset, data*, num_dwords, …)
    // ABI per Kyty GraphicsDcbWriteData (Graphics.cpp:2061): a1=dst, a3=addr, a4=data ptr, a5=num_dwords.
    const uint32_t* src = (const uint32_t*)(uintptr_t)a4;
    uint32_t num = (uint32_t)a5;
    // Real PM4 WRITE_DATA carries a 14-bit dword count — accept up to that, and REJECT (loudly)
    // anything larger as a mis-decoded arg. The previous silent clamp to 60 returned success while
    // dropping the tail of any larger write (e.g. a 256-byte descriptor table), leaving the
    // destination stale beyond dword 60 with no diagnostic. An accepted-but-large num cannot
    // overrun the ring: begin_packet -> allocate_dw() checks 5+num against available_dw() (with
    // the grow callback) and returns null on failure, which takes the `return 0` path below.
    // The emitted packet is 5 + num dwords, and a type-3 PM4 packet is at most 0x4001 dwords (14-bit
    // length field). Bound `num` against the PACKET limit, not the raw data count: num > 0x3FFC would
    // make 5+num overflow the length field and mis-frame the submit (#450). begin_packet re-checks the
    // same 0x4001 ceiling defensively, but reject early here with a clear diagnostic.
    if (num > 0x3FFCu) {
        fprintf(stderr, "[agc] WriteData REJECTED num_dwords=%u (5+num > PM4 max 0x4001 -- mis-decoded arg?)\n", num);
        return 0;
    }
    if (getenv("PROSPER_GFXLOG")) fprintf(stderr, "[agc] WriteData dst=0x%llx addr=0x%llx num=%u src=%p\n",
        (unsigned long long)a1,(unsigned long long)a3, num, (const void*)src);
    // Copy the inline data into the packet so the CommandProcessor can perform the write at submit time.
    uint32_t* cmd; if (!begin_packet(a0, 5 + num, IT_NOP, R_WRITE_DATA, &cmd)) return 0;
    cmd[1] = (uint32_t)a1;
    cmd[2] = (uint32_t)(a3 & 0xffffffffu); cmd[3] = (uint32_t)(a3 >> 32u);
    cmd[4] = num;
    // The packet header declares 5+num dwords and cmd[4]=num tells the CommandProcessor how many inline
    // data dwords follow; the CP writes all `num` of them to the destination. If a caller passes a null
    // data pointer with num>0, the tail cmd[5..] would otherwise carry STALE ring-buffer memory that the
    // CP then writes into guest memory (the exact stale-tail class fixed for draw_index_auto; the sibling
    // set_sh_register_range_direct builder already zero-fills its tail). Zero-fill instead of leaking it.
    if (src) for (uint32_t i = 0; i < num; i++) cmd[5 + i] = src[i];
    else     memset(cmd + 5, 0, (size_t)num * 4u);
    if (num <= 4) prosper_fence_journal_record((uint64_t)(uintptr_t)cmd, a3);   // #312 discriminator
    return (uint64_t)(uintptr_t)cmd;
}
static uint32_t agc_wait_reg_mem_bytes(uint64_t size) {
    return size == 1u ? 64u : 56u;
}
static uint64_t build_wait_reg_mem(uint64_t cb, uint64_t size, uint64_t address, uint64_t reference,
                                   uint64_t mask, uint32_t function, uint32_t poll_cycles) {
    // Both builders write the same 64-bit wait. Their calling conventions differ; normalize operands
    // here after each entry point has read its own argument positions.
    // The packet is as long as the console's: a wait between two register writes, 14 dwords, or 16
    // for a 64-bit wait (agcbuild.golden.tsv). A guest reserves that much and submits all of it, so
    // a shorter packet leaves words behind that no packet covers.
    const uint32_t length = agc_wait_reg_mem_bytes(size) / 4u;
    if (size == 0u) reference &= 0xffffffffu, mask &= 0xffffffffu;   // compares one 32-bit word
    uint32_t* cmd;
    if (!begin_packet(cb, length, IT_NOP, R_WAIT_MEM_64, &cmd)) return 0;
    std::fill(cmd + 9, cmd + length, 0u);
    cmd[1] = (uint32_t)(address & 0xffffffffu);
    cmd[2] = (uint32_t)(address >> 32u);
    cmd[3] = (uint32_t)(mask & 0xffffffffu);
    cmd[4] = (uint32_t)(mask >> 32u);
    cmd[5] = (uint32_t)(reference & 0xffffffffu);
    cmd[6] = (uint32_t)(reference >> 32u);
    cmd[7] = function;
    cmd[8] = poll_cycles;
    prosper_fence_journal_record((uint64_t)(uintptr_t)cmd,
                                 address);   // #312 discriminator (wait leg)
    prosper_label_hist_wait_built(address, cb);   // #312 protocol history
    return (uint64_t)(uintptr_t)cmd;
}
HLE9(agc_dcb_wait_reg_mem) {  // sceAgcDcbWaitRegMem(buf, size, compare_func, op, cache_policy, address, reference, mask, poll_cycles)
    // CONFIDENCE: HIGH. The DCB call sites in #5037 put address in r9 and reference/mask/poll
    // in the three stack words. The ACB entry point below omits DCB's op argument.
    if (getenv("PROSPER_GFXLOG"))
        fprintf(stderr,
                "[agc] WaitRegMem size=%llu func=%llu op=%llu addr=0x%llx ref=0x%llx mask=0x%llx\n",
                (unsigned long long)a1, (unsigned long long)a2, (unsigned long long)a3,
                (unsigned long long)a5, (unsigned long long)a6, (unsigned long long)a7);
    return build_wait_reg_mem(a0, a1, a5, a6, a7, (uint32_t)a2, (uint32_t)a8);
}
static PROSPER_SYSV_ABI uint64_t agc_acb_wait_reg_mem(uint64_t cb, uint64_t size, uint64_t function,
                                                      uint64_t cache_policy, uint64_t address,
                                                      uint64_t reference, uint64_t mask,
                                                      uint64_t poll_cycles) {
    // CONFIDENCE: HIGH. #5037's two independent guest call chains pass address in r8, reference
    // in r9, then mask and poll on the stack. PS5 3.20 names htn36gPnBk4 as sceAgcAcbWaitRegMem.
    // Sharing the nine-argument DCB handler shifted all four operands and discarded this wait.
    // NOLINTNEXTLINE(concurrency-mt-unsafe): tests arm between calls; production only reads.
    if (getenv("PROSPER_GFXLOG"))
        fprintf(stderr,
                "[agc] AcbWaitRegMem size=%llu func=%llu cache=%llu addr=0x%llx ref=0x%llx "
                "mask=0x%llx\n",
                (unsigned long long)size, (unsigned long long)function,
                (unsigned long long)cache_policy, (unsigned long long)address,
                (unsigned long long)reference, (unsigned long long)mask);
    return build_wait_reg_mem(cb, size, address, reference, mask, (uint32_t)function,
                              (uint32_t)poll_cycles);
}
HLE(agc_dcb_set_flip) {  // (buf, video_out_handle, display_buffer_index, flip_mode, flip_arg) — 6 dw
    uint32_t* cmd; if (!begin_packet(a0, 6, IT_NOP, R_FLIP, &cmd)) return 0;
    cmd[1] = (uint32_t)a1; cmd[2] = (uint32_t)a2; cmd[3] = (uint32_t)a3;
    cmd[4] = (uint32_t)(a4 & 0xffffffffu); cmd[5] = (uint32_t)(a4 >> 32u);
    return (uint64_t)(uintptr_t)cmd;
}

// --- sceAgcCreateShader (NID f3dg2CSgRKY) — the shader-object constructor. ---------------------
//
// THE boot blocker's root (docs/gpu/GRAPHICS.md "register source"): Unity registers its ~36 built-in
// shaders at graphics init via eboot+0x14e74c0, which parses shader ELFs embedded in eboot rodata
// (e_machine=0xe0 EM_AMDGPU; sections .shader_header / .shader_text) and calls
// sceAgcCreateShader(&slot->shader, header, code) per shader — through the arg-validating wrapper
// eboot+0x3ae120 (rejects nulls + non-256-aligned code) that tail-jumps to this import. Our old
// stub returned 0 WITHOUT writing *dst, so every registry slot's shader stayed null — including
// [eboot+0x2048c60] (= slot base 0x2048c50 + 0x10), the "source" object whose null pointer flows
// through SetSource (eboot+0x3af400) into the register-context sub-objects and null-derefs at
// eboot+0x3b1562/0x3b5ea6. The Shader IS the register source: SetSource reads [src+0x08]
// (user_data), [src+0x28] (specials), [src+0x5a] (type) — the Shader field offsets below.
//
// Semantics per Kyty GraphicsCreateShader (Graphics.cpp:1432) — layout-verified against the real
// SDK blobs (file_header '1234', version 0x18, matching our captured gfx1030 shaders). The header's
// pointer fields are stored SELF-RELATIVE in the blob; the constructor relocates them in place
// (ptr += &ptr), binds the code pointer, and patches the shader-program base address into the
// leading SPI_SHADER_PGM_LO/HI sh-register pair. Beyond Kyty (which supports only ES/PS pairs and
// hard-aborts otherwise): we accept all five PGM pairs (PS/GS/ES/HS/CS), guard against double
// relocation, and never abort — unexpected shapes are logged and survive.
namespace {

struct AgcShaderRegister { uint32_t offset, value; };   // guest-visible (Kyty Shader.h:941)
struct AgcShaderUserData {           // guest-visible (Kyty Shader.h:911)
    uint16_t* direct_resource_offset;   // +0x00  self-relative until relocated
    void*     sharp_resource_offset[4]; // +0x08  (ShaderSharp*[4])
    uint16_t  eud_size_dw, srt_size_dw, direct_resource_count, sharp_resource_count[4];
};
struct AgcShader {                   // guest-visible (Kyty Shader.h:974)
    uint32_t           file_header;             // +0x00  '1234' = 0x34333231
    uint32_t           version;                 // +0x04  0x18
    AgcShaderUserData* user_data;               // +0x08  \.
    const void*        code;                    // +0x10   | SetSource consumes +0x08/+0x28/+0x5a
    AgcShaderRegister* cx_registers;            // +0x18   |
    AgcShaderRegister* sh_registers;            // +0x20   |
    void*              specials;                // +0x28  /
    void*              input_semantics;         // +0x30
    void*              output_semantics;        // +0x38
    uint32_t           header_size;             // +0x40
    uint32_t           shader_size;             // +0x44
    uint32_t           embedded_constant_buffer_size_dqw; // +0x48
    uint32_t           target;                  // +0x4c
    uint32_t           num_input_semantics;     // +0x50
    uint16_t           scratch_size_dw_per_thread; // +0x54
    uint16_t           num_output_semantics;    // +0x56
    uint16_t           special_sizes_bytes;     // +0x58
    uint8_t            type;                    // +0x5a
    uint8_t            num_cx_registers;        // +0x5b
    uint8_t            num_sh_registers;        // +0x5c
};
static_assert(offsetof(AgcShader, user_data) == 0x08 && offsetof(AgcShader, code) == 0x10 &&
              offsetof(AgcShader, specials) == 0x28 && offsetof(AgcShader, type) == 0x5a &&
              offsetof(AgcShader, num_sh_registers) == 0x5c, "AgcShader must match the SDK blob layout");

// Registry of all created shaders — the AGC->Vulkan pipeline consumes this to find shader code by
// PGM base.
// The registry mutex covers CreateShader's push_back (guest loader threads) against the submit
// thread's lookup iteration: an unsynchronized push_back REALLOCATION frees the vector's backing
// store mid-iteration — a use-after-free read, not the "benign stale read" it was assumed to be.
std::mutex&                      agc_shaders_mx() { static std::mutex m; return m; }
std::vector<const AgcShader*>&   agc_shaders()   { static std::vector<const AgcShader*> v; return v; }
struct AgcFusedShaderPair {
    uint64_t front_code = 0;
    const AgcShader* back = nullptr;
};
std::vector<AgcFusedShaderPair>& agc_fused_shader_pairs() {
    static std::vector<AgcFusedShaderPair> v;
    return v;
}
std::unordered_map<uint64_t, uint64_t>& agc_shader_continuations() {
    static std::unordered_map<uint64_t, uint64_t> continuations;
    return continuations;
}

// Code-address index over the append-only registry above.
//
// `prosper_agc_shader_header_for_code` is called two to four times per DRAW by
// `build_stage_table` (vertex program, chain program, and the two pixel-interpolant lookups), and
// its body was a linear walk of every shader the title has ever created. A `perf` profile of a
// Grand Theft Auto V Performance-Story route measured this one function at 2.27% of the
// `[RAGE] RenderTh` thread, which is itself 86.5% of the process's CPU — the third-largest prosper
// symbol in the profile, above the AVX2 detiler. The registry only grows, so the cost grows with
// the run: nothing about a warm frame is cheaper than a cold one.
//
// The index maps a code address to the registry slots filed under it, in registration order, and
// `_for_code` scans that list for the LAST entry whose LIVE `code` is the requested address: a title
// that frees a shader and creates another at the same address leaves the first header behind, often
// with its magic and code field intact (Summer Sports Games), and it describes a program that is gone. `_headers_for_code` is not indexed at all --
// see the note on it below.
//
// The subtlety this must respect is the one `agc_fix_ptr` already records: a title can free a
// shader header and construct another at the SAME allocation, so an entry's `h->code` is not
// necessarily the value it carried when it was registered. **The walk reads that field LIVE, and
// the index cannot**, so the index is a hint and never the authority:
//
//   * a bucket is scanned in full, in the walk's own order, and every candidate is checked against
//     its live `code` -- taking the bucket's front unchecked answers `nullptr` for an address whose
//     match sits one slot further along;
//   * a bucket that yields no live match falls through to the walk, because an entry whose `code`
//     the guest rewrote after registration is indexed under its OLD address and no bucket can see
//     it. The walk's answer is then re-indexed, so the next lookup is O(1) again.
//
// That last case is not hypothetical and it is not rare. An earlier revision of this index assumed
// "`code` changes only through a construction, and construction always registers", took the bucket
// front unchecked, and answered `nullptr` where the walk answers a header -- which drops the draw.
// On *Blue Prince* that turned the Mount Holly entrance hall black, 3 runs of 3, while the same
// binary under `PROSPER_NO_AGC_SHADER_INDEX=1` rendered it correctly.
//
// What the index still cannot see, stated plainly because the comment it replaces understated it:
// a header whose live `code` moves INTO an address some other header is already filed under is
// found by the walk and not by the bucket, and the bucket still produces a match, so no miss and
// no heal follows. The lookup then differs from the walk. It is detectable only with
// PROSPER_AGC_SHADER_INDEX_AUDIT, which found 0 disagreements over 28.4 M lookups on Blue Prince
// (the title that demonstrably rewrites these fields) and 9.2 M on Grand Theft Auto V -- evidence
// that it does not occur in practice, not a proof that it cannot. Note the walk-fallback counter
// says nothing about it either: this case produces a live match, so there is no miss to count.
std::unordered_map<uint64_t, std::vector<uint32_t>>& agc_shader_slots_by_code() {
    static std::unordered_map<uint64_t, std::vector<uint32_t>> index;
    return index;
}
// Front code address -> the back headers fused onto it, in registration order. `front_code` is a
// stored scalar and never changes, so this key is stable even when a back header is recycled; the
// ambiguity rule below still reads each candidate's live `code`, exactly as the walk did.
std::unordered_map<uint64_t, std::vector<const AgcShader*>>& agc_fused_backs_by_front() {
    static std::unordered_map<uint64_t, std::vector<const AgcShader*>> index;
    return index;
}

// PROSPER_NO_AGC_SHADER_INDEX restores the linear walks. It is the A/B arm for the speedup and the
// escape hatch if a title ever violates the construction-always-registers invariant above.
bool agc_shader_index_enabled() {
    static const bool on = std::getenv("PROSPER_NO_AGC_SHADER_INDEX") == nullptr;
    return on;
}
// PROSPER_AGC_SHADER_INDEX_AUDIT runs BOTH and reports any disagreement. A cache that cannot show
// it still answers what the thing it replaced answered is not verifiable from a screenshot.
bool agc_shader_index_audit_enabled() {
    static const bool on = std::getenv("PROSPER_AGC_SHADER_INDEX_AUDIT") != nullptr;
    return on;
}
// How often a lookup had to walk because the index could not answer. Always maintained, because
// with the walk fallback below in place the repoint machinery is a PERFORMANCE mechanism and not a
// correctness one -- a broken repoint still returns the right header, via the walk. So the only
// arm that can redden for it is this counter, and a test that asserts on returned pointers alone
// would pass against an index that had silently degenerated into the thing it replaced.
std::atomic<uint64_t> g_agc_index_lookups{0};
std::atomic<uint64_t> g_agc_index_fallbacks{0};

// Caller holds agc_shaders_mx(). Appends `h` and files its slot under the code it carries now.
//
// Nothing re-points an EARLIER slot when a header allocation is recycled under a new code, and that
// is deliberate: a stale slot in an old bucket is skipped by the live check in the lookup and
// rescued by the walk, so the repoint changes no answer and no fallback -- it only bounds bucket
// length, which nothing can observe. An earlier revision carried that machinery and two independent
// mutations of it left every assertion green, which is the definition of code a test cannot defend.
void agc_index_shader_locked(const AgcShader* h) {
    auto& registry = agc_shaders();
    const uint32_t slot = static_cast<uint32_t>(registry.size());
    registry.push_back(h);
    // Registration order is slot order, and a slot is filed once, so the bucket stays ascending.
    agc_shader_slots_by_code()[(uint64_t)(uintptr_t)h->code].push_back(slot);
}

// The original walk, retained as the audit reference and the PROSPER_NO_AGC_SHADER_INDEX arm.
const AgcShader* agc_scan_header_for_code_locked(uint64_t code_addr,
                                                 size_t* matched_slot = nullptr) {
    const auto& all = agc_shaders();
    for (size_t i = all.size(); i-- > 0;)
        if (all[i] && (uint64_t)(uintptr_t)all[i]->code == code_addr) {
            if (matched_slot) *matched_slot = i;
            return all[i];
        }
    return nullptr;
}

// Relocate one self-relative pointer field in place. SDK shader blobs use small forward offsets from
// the pointer field; linked guest pointers live above 4 GiB. Inspect the field representation rather
// than caching the header address: Sonic Origins frees a shader header and later constructs another
// at the same allocation, so an address-only "already relocated" set misclassifies the new blob and
// dereferences its raw 0x70/0x78 register offsets as host pointers.
template <class T> inline bool agc_fix_ptr(T*& m) {
    const uintptr_t raw = reinterpret_cast<uintptr_t>(m);
    if (!raw || raw >= 0x100000000ull) return false;
    m = reinterpret_cast<T*>(raw + reinterpret_cast<uintptr_t>(&m));
    return true;
}

}  // namespace

// Exposed for tests: how many shaders the guest successfully registered.
extern "C" size_t prosper_agc_shader_count() {
    std::lock_guard<std::mutex> lk(agc_shaders_mx());
    return agc_shaders().size();
}

// Look up a registered shader header by its bound code address (the SHADER_PGM base the executor
// recovers from the sh registers). Returns the AgcShader* (layout-compatible with gpu::AgcShaderHeader
// — file_header@0, user_data@0x08, code@0x10, type@0x5a) so the GPU executor can build the shader's
// resource table from its user_data descriptors. Null if no registered shader binds that code. The
// registry is written by guest loader threads (CreateShader) and read on the submit thread; both
// sides take the registry mutex (an unlocked read raced push_back's reallocation — UAF).
// Caller holds agc_shaders_mx().
static const AgcShader* agc_resolve_header_locked(uint64_t code_addr) {
    if (!agc_shader_index_enabled()) return agc_scan_header_for_code_locked(code_addr);
    const AgcShader* found = nullptr;
    bool from_index = false;
    const auto& registry = agc_shaders();
    auto& by_code = agc_shader_slots_by_code();
    const auto entry = by_code.find(code_addr);
    if (entry != by_code.end()) {
        // The whole bucket, in the walk's own order, each candidate checked against its LIVE code.
        const auto& slots = entry->second;
        const auto matches = [&](uint32_t slot) {
            return slot < registry.size() && registry[slot] &&
                   (uint64_t)(uintptr_t)registry[slot]->code == code_addr;
        };
        for (auto slot = slots.rbegin(); slot != slots.rend(); ++slot)
            if (matches(*slot)) {
                found = registry[*slot];
                break;
            }
        from_index = found != nullptr;
    }
    // A bucket that yields no live match is not an answer. The index files a header under the code
    // it carried at REGISTRATION, and a guest that rewrites that field afterwards leaves an entry
    // only the walk can find -- so a miss falls through to the authority and the answer is then
    // re-indexed, which keeps the fallback self-limiting rather than permanent.
    if (!found) {
        size_t matched = 0;
        found = agc_scan_header_for_code_locked(code_addr, &matched);
        if (found) {
            // File the slot the walk matched under the address it actually carries, so the next
            // lookup of this address answers from the index. Without this the fallback is not
            // self-limiting: every later reference to a rewritten header walks the whole registry
            // again, which is the cost this index exists to remove.
            auto& list = by_code[code_addr];
            const uint32_t slot = static_cast<uint32_t>(matched);
            if (std::find(list.begin(), list.end(), slot) == list.end())
                list.insert(std::upper_bound(list.begin(), list.end(), slot), slot);
        }
    }
    const uint64_t n = g_agc_index_lookups.fetch_add(1, std::memory_order_relaxed) + 1;
    if (!from_index) g_agc_index_fallbacks.fetch_add(1, std::memory_order_relaxed);
    if (agc_shader_index_audit_enabled()) {
        const AgcShader* reference = agc_scan_header_for_code_locked(code_addr);
        if (reference != found) {
            static std::atomic<int> reported{0};
            if (reported.fetch_add(1) < 32)
                fprintf(stderr,
                        "[agc-index-audit] MISMATCH code=0x%llx index=%p scan=%p -- the "
                        "code-address index disagrees with the registry walk it replaced\n",
                        (unsigned long long)code_addr, (const void*)found, (const void*)reference);
        }
        // A rising fallback share means the index is degenerating into the walk it replaced, which
        // is a verdict the mismatch counter cannot give: both arms are then CORRECT and one is O(N).
        if (n % 200000 == 0)
            fprintf(stderr, "[agc-index-audit] lookups=%llu walk-fallbacks=%llu (%.3f%%)\n",
                    (unsigned long long)n,
                    (unsigned long long)g_agc_index_fallbacks.load(std::memory_order_relaxed),
                    100.0 * (double)g_agc_index_fallbacks.load(std::memory_order_relaxed) / (double)n);
    }
    return found;
}

extern "C" const void* prosper_agc_shader_header_for_code(uint64_t code_addr) {
    if (!code_addr) return nullptr;
    std::lock_guard<std::mutex> lk(agc_shaders_mx());
    return agc_resolve_header_locked(code_addr);
}

extern "C" void prosper_agc_shader_index_stats(uint64_t* lookups, uint64_t* walk_fallbacks) {
    if (lookups) *lookups = g_agc_index_lookups.load(std::memory_order_relaxed);
    if (walk_fallbacks) *walk_fallbacks = g_agc_index_fallbacks.load(std::memory_order_relaxed);
}

// The pre-index registry walk, exposed so a regression test can compare the indexed answer with the
// one it replaced. Production calls it only as the PROSPER_NO_AGC_SHADER_INDEX arm and the
// PROSPER_AGC_SHADER_INDEX_AUDIT reference.
extern "C" const void* prosper_agc_shader_header_for_code_scan(uint64_t code_addr) {
    if (!code_addr) return nullptr;
    std::lock_guard<std::mutex> lk(agc_shaders_mx());
    return agc_scan_header_for_code_locked(code_addr);
}

// #305 instrument: enumerate the registry by index, so a diagnostic can ask "which registered
// shader's declared user-data layout matches the block this draw actually programmed?".
extern "C" const void* prosper_agc_shader_at(size_t index) {
    std::lock_guard<std::mutex> lk(agc_shaders_mx());
    const auto& all = agc_shaders();
    return index < all.size() ? all[index] : nullptr;
}

// #305 instrument: how many registered shaders bind the SAME code address, and which. The registry
// is append-only (CreateShader never removes), and the lookup above returns the FIRST match, so a
// guest that re-registers a different shader over a recycled code allocation keeps resolving to the
// oldest header — a correct register block read through a stale user-data layout. Fills `out` in
// registration order (oldest first) and returns the TOTAL match count, which may exceed `max`.
extern "C" size_t prosper_agc_shader_headers_for_code(uint64_t code_addr, const void** out,
                                                      size_t max) {
    if (!code_addr) return 0;
    std::lock_guard<std::mutex> lk(agc_shaders_mx());
    // Deliberately NOT indexed. This enumerates EVERY registration matching an address, and the
    // index files a header under the code it carried at registration -- so a bucket can under-report
    // a header whose `code` the guest rewrote afterwards, and there is no miss to fall back on when
    // the count is merely too low. Its one caller is the #305 `[udcand]` diagnostic, so the walk
    // costs nothing anybody measures.
    size_t n = 0;
    for (const AgcShader* h : agc_shaders()) {
        if (!h || (uint64_t)(uintptr_t)h->code != code_addr) continue;
        if (out && n < max) out[n] = h;
        ++n;
    }
    return n;
}

// A fused GS/HS programs the front-half address into the stage register while retaining the actual
// shader body in the back-half header. Preserve that association for the Vulkan executor, which sees
// only the bound front address after PM4 decoding.
extern "C" const void* prosper_agc_fused_back_header_for_front(uint64_t front_code_addr) {
    if (!front_code_addr) return nullptr;
    std::lock_guard<std::mutex> lk(agc_shaders_mx());
    const AgcShader* match = nullptr;
    if (agc_shader_index_enabled()) {
        const auto& by_front = agc_fused_backs_by_front();
        const auto entry = by_front.find(front_code_addr);
        if (entry == by_front.end()) return nullptr;
        // Same rule over the same candidates in the same order, including the live `code` compare:
        // only the search for them is indexed.
        for (const AgcShader* back : entry->second) {
            if (match && match->code != back->code) return nullptr;  // ambiguous reuse: fail closed
            match = back;
        }
        return match;
    }
    for (const auto& pair : agc_fused_shader_pairs()) {
        if (pair.front_code != front_code_addr) continue;
        if (match && match->code != pair.back->code) return nullptr; // ambiguous reuse: fail closed
        match = pair.back;
    }
    return match;
}

// Fusion installs the front-half program in the hardware stage's PGM registers while its terminal
// s_setpc_b64 transfers to the separately allocated back half. Preserve that exact SDK relationship
// at construction time: the PM4 state intentionally exposes only the installed front address, and
// trying to infer the continuation later from another PGM register loses valid NGG vertex programs.
extern "C" uint64_t prosper_agc_shader_continuation_for_code(uint64_t code_addr) {
    if (!code_addr) return 0;
    std::lock_guard<std::mutex> lk(agc_shaders_mx());
    const auto found = agc_shader_continuations().find(code_addr);
    return found == agc_shader_continuations().end() ? 0 : found->second;
}

// Bounded RE probe (PROSPER_PIPETRACE): log the raw pointer args of the shader/pipeline construction
// calls, so their argument/return pointers can be diffed against a later fault object (e.g. the
// eboot+0xba6e08 pipeline object's [+0x140] companion). Purely observational.
static void pipetrace(const char* fn, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5) {
    if (getenv("PROSPER_PIPETRACE"))
        fprintf(stderr, "[pipe] %s a0=0x%llx a1=0x%llx a2=0x%llx a3=0x%llx a4=0x%llx a5=0x%llx\n", fn,
                (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2,
                (unsigned long long)a3, (unsigned long long)a4, (unsigned long long)a5);
}

static void pipetrace_shader_user_data(const char* tag, const AgcShader* h) {
    if (!getenv("PROSPER_PIPETRACE")) return;
    if (!h) { fprintf(stderr, "  [ud] %s shader=(null)\n", tag); return; }
    const AgcShaderUserData* ud = h->user_data;
    if (!ud) { fprintf(stderr, "  [ud] %s shader=%p user_data=(null)\n", tag, (const void*)h); return; }

    // `code=` is what makes this line joinable. The instruments that matter for a resource question
    // key on the CODE address -- `[divloop-reject]`, `[structured-wave-reject]`,
    // `log_recompile_diagnostic`, `[compute-table]`, the GPU capture's resource tables,
    // `PROSPER_COMPUTE_SKIP_PROGRAM` -- while this line printed only the AgcShader header pointer. So
    // a shader's declared `srt`/`eud` could not be tied to the program whose resources are in
    // question. That is the join a GTA V investigation needed (#2704, #2705): a routed run emits
    // ~96.5k of these LINES (not registrations -- this helper has three call sites), 1.11% of them
    // declaring a non-zero SRT, and there was no way to ask whether a given compute program was
    // among them.
    fprintf(stderr,
            "  [ud] %s shader=%p code=0x%llx user_data=%p eud=%u srt=%u direct_count=%u "
            "sharp_counts={%u,%u,%u,%u}\n",
            tag, (const void*)h, (unsigned long long)(uintptr_t)h->code, (const void*)ud,
            ud->eud_size_dw, ud->srt_size_dw,
            ud->direct_resource_count, ud->sharp_resource_count[0], ud->sharp_resource_count[1],
            ud->sharp_resource_count[2], ud->sharp_resource_count[3]);

    if (ud->direct_resource_offset && ud->direct_resource_count && ud->direct_resource_count <= 64) {
        fprintf(stderr, "    direct offsets:");
        for (uint16_t i = 0; i < ud->direct_resource_count && i < 16; i++)
            fprintf(stderr, " type%u=%04x", i, ud->direct_resource_offset[i]);
        if (ud->direct_resource_count > 16) fprintf(stderr, " ...");
        fprintf(stderr, "\n");
    }

    for (int imm = 0; imm < 4; imm++) {
        const uint16_t count = ud->sharp_resource_count[imm];
        auto* raw = (const uint16_t*)ud->sharp_resource_offset[imm];
        if (!raw || count == 0 || count > 64) continue;
        const char* kind = (imm == 0) ? "texture" : (imm == 2) ? "sampler" :
                           (imm == 3) ? "storage" : "sharp1";
        fprintf(stderr, "    sharp[%d] %s:", imm, kind);
        for (uint16_t slot = 0; slot < count && slot < 16; slot++) {
            uint16_t v = raw[slot];
            fprintf(stderr, " slot%u={off=%04x,size=%u}", slot, (unsigned)(v & 0x7fffu), (unsigned)(v >> 15));
        }
        if (count > 16) fprintf(stderr, " ...");
        fprintf(stderr, "\n");
    }
}

HLE(agc_create_shader) {  // (Shader** dst, void* header, const void* code)
    pipetrace("CreateShader", a0, a1, a2, a3, a4, a5);
    auto** dst   = (AgcShader**)(uintptr_t)a0;
    auto*  h     = (AgcShader*)(uintptr_t)a1;
    auto*  code  = (const void*)(uintptr_t)a2;
    if (!dst || !h || !code) return kAgcErrInvalidArg;

    if (h->file_header != 0x34333231u || h->version != 0x18u) {
        fprintf(stderr, "[agc] CreateShader: unexpected header magic=0x%08x version=0x%x (want '1234'/0x18)\n",
                h->file_header, h->version);
        return kAgcErrInvalidArg;   // wrong layout model -- fail loudly rather than corrupt the blob
    }

    agc_fix_ptr(h->cx_registers);
    agc_fix_ptr(h->sh_registers);
    agc_fix_ptr(h->user_data);
    agc_fix_ptr(h->specials);
    agc_fix_ptr(h->input_semantics);
    agc_fix_ptr(h->output_semantics);
    if (h->user_data) {
        agc_fix_ptr(h->user_data->direct_resource_offset);
        for (auto& sharp : h->user_data->sharp_resource_offset)
            agc_fix_ptr(sharp);
    }
    h->code = code;

    // Patch the shader-program base into the leading SPI/COMPUTE PGM_LO/HI register pair. The blob
    // pre-seeds the pair's offsets, so match any known stage rather than gating on `type` (Kyty
    // handles only ES/PS and aborts otherwise; the game also registers other stages).
    using namespace prosper::agc::Pm4;
    static constexpr uint32_t kPgmPairs[][2] = {
        {SPI_SHADER_PGM_LO_PS, SPI_SHADER_PGM_HI_PS}, {SPI_SHADER_PGM_LO_ES, SPI_SHADER_PGM_HI_ES},
        {SPI_SHADER_PGM_LO_GS, SPI_SHADER_PGM_HI_GS}, {SPI_SHADER_PGM_LO_HS, SPI_SHADER_PGM_HI_HS},
        {COMPUTE_PGM_LO,       COMPUTE_PGM_HI},
    };
    uint64_t base = (uint64_t)(uintptr_t)code;
    bool patched = false;
    if (h->sh_registers && h->num_sh_registers >= 2) {
        for (const auto& pair : kPgmPairs) {
            if (h->sh_registers[0].offset == pair[0] && h->sh_registers[1].offset == pair[1]) {
                h->sh_registers[0].value = (uint32_t)((base >> 8) & 0xffffffffu);
                h->sh_registers[1].value = (uint32_t)((base >> 40) & 0xffu);
                patched = true;
                break;
            }
        }
    }
    if (getenv("PROSPER_GFXLOG"))
        fprintf(stderr, "[agc] CreateShader #%zu: header=%p code=%p type=%u target=0x%x size=%u "
                        "cx=%u sh=%u pgm_patched=%d\n",
                agc_shaders().size(), (void*)h, (void*)code, h->type, h->target, h->shader_size,
                h->num_cx_registers, h->num_sh_registers, (int)patched);
    // Semantic surfacing probe (PROSPER_PIPETRACE): logs the shader's input/output vertex semantics.
    // CORRECTION (2026-07-05, fresh 3-agent RE, ground-truth via eboot x86 disasm): an earlier theory
    // blamed the eboot+0xba6e08 GfxDevice fault on "empty semantics leaving the reflection table empty
    // via a VS->PS linkage predicate at eboot+0xd58710." That was WRONG. eboot+0xd58710 is Unity's
    // generic SafeBinaryRead::Transfer (asset deserialization; ~4955 call sites; references the
    // "SafeBinaryRead::BeginTransfer name mismatch" string) — unrelated to the crash. The 0xba6e08 fault
    // is a GfxDevice GC / deferred-release DRAIN pass (fn eboot+0xba6720) that, for a category-{5,9,15}
    // pipeline whose processed-flag [+0x1a0]==0, consults its GPU companion [+0x140] to decide keep-vs-
    // release — and ours is null. The companion is built eagerly on a normal PS5 path (writers in the
    // eboot 0xb3xxxx GfxDevice module); the fix is to make that companion get built (an AGC/GPU-resource
    // gap), NOT to surface semantics. See docs/archive/GFXDEVICE_BRINGUP_PROBLEM.md §"2026-07-05 correction".
    if (getenv("PROSPER_PIPETRACE")) {
        fprintf(stderr, "  [sem] type=%u num_in=%u num_out=%u in_sem=%p out_sem=%p\n",
                h->type, h->num_input_semantics, h->num_output_semantics,
                (void*)h->input_semantics, (void*)h->output_semantics);
        auto dump = [](const char* tag, const void* arr, uint32_t n) {
            if (!arr || n == 0 || n > 64) { fprintf(stderr, "    %s: (none)\n", tag); return; }
            const uint32_t* s = (const uint32_t*)arr;
            fprintf(stderr, "    %s[%u]:", tag, n);
            for (uint32_t i = 0; i < n && i < 8; i++) fprintf(stderr, " %08x", s[i]);
            fprintf(stderr, "\n");
        };
        dump("in ", h->input_semantics,  h->num_input_semantics);
        dump("out", h->output_semantics, (uint32_t)h->num_output_semantics);
        // Raw header count region (0x50..0x5f) to confirm counts are read from the real blob, not a
        // relocation artifact: num_input_semantics u32@0x50, num_output_semantics u16@0x56.
        const uint8_t* hb = (const uint8_t*)h;
        fprintf(stderr, "    raw[0x50..0x5f]:");
        for (int i = 0x50; i < 0x60; i++) fprintf(stderr, " %02x", hb[i]);
        fprintf(stderr, "\n");
    }
    pipetrace_shader_user_data("CreateShader", h);

    { std::lock_guard<std::mutex> lk(agc_shaders_mx()); agc_index_shader_locked(h); }
    *dst = h;               // <- the write our old stub omitted; populates the shader-registry slots
    return 0;
}

// --- Shader-derived pipeline-state constructors + register-bank plumbing. ----------------------
//
// With CreateShader real, the eboot's register-context machinery runs its true path: it allocates
// "data packets" in the game's own Dcb and points each register-set sub-object's banks
// ([sub+0x10]/[sub+0x18]) at the packet payload. The leaf imports it needs are these four
// (semantics per Kyty Graphics.cpp:1606-1762, generalized — see each note).
namespace {

struct AgcShaderSpecialRegs {        // guest-visible (Kyty Shader.h:947); pointed to by Shader+0x28
    AgcShaderRegister ge_cntl;                  // +0x00
    AgcShaderRegister vgt_shader_stages_en;     // +0x08
    uint32_t          dispatch_modifier;        // +0x10
    uint16_t          user_data_range_start;    // +0x14  (consumed by SetSource @ eboot+0x3af400)
    uint16_t          user_data_range_end;      // +0x16
    uint64_t          draw_modifier;            // +0x18  (packed ShaderDrawModifier bitfields)
    AgcShaderRegister vgt_gs_out_prim_type;     // +0x20
    AgcShaderRegister ge_user_vgpr_en;          // +0x28
};
static_assert(offsetof(AgcShaderSpecialRegs, vgt_gs_out_prim_type) == 0x20, "specials layout");

struct AgcSizeAlign {
    uint64_t size;
    uint64_t align;
};

constexpr uint8_t kAgcShaderGs = 2;
constexpr uint8_t kAgcShaderHs = 3;
constexpr uint8_t kAgcShaderGsFront = 4;
constexpr uint8_t kAgcShaderHsFront = 5;
constexpr uint8_t kAgcShaderGsBack = 6;
constexpr uint8_t kAgcShaderHsBack = 7;

bool agc_shader_halves_match(const AgcShader* front, const AgcShader* back) {
    return front && back &&
           ((front->type == kAgcShaderGsFront && back->type == kAgcShaderGsBack) ||
            (front->type == kAgcShaderHsFront && back->type == kAgcShaderHsBack));
}

AgcShaderRegister* agc_find_shader_register(AgcShaderRegister* regs, uint32_t count,
                                             uint32_t offset, uint32_t occurrence = 0) {
    if (!regs) return nullptr;
    for (uint32_t i = 0; i < count; ++i) {
        if (regs[i].offset != offset) continue;
        if (occurrence == 0) return &regs[i];
        --occurrence;
    }
    return nullptr;
}

const AgcShaderRegister* agc_find_shader_register(const AgcShaderRegister* regs, uint32_t count,
                                                   uint32_t offset, uint32_t occurrence = 0) {
    if (!regs) return nullptr;
    for (uint32_t i = 0; i < count; ++i) {
        if (regs[i].offset != offset) continue;
        if (occurrence == 0) return &regs[i];
        --occurrence;
    }
    return nullptr;
}

void agc_patch_shader_address(AgcShaderRegister* regs, uint32_t count,
                              uint32_t lo_offset, uint64_t address) {
    AgcShaderRegister* lo = agc_find_shader_register(regs, count, lo_offset);
    if (!lo || lo + 1 >= regs + count || (lo + 1)->offset != lo_offset + 1u) return;
    lo->value = (uint32_t)((address >> 8u) & 0xffffffffu);
    (lo + 1)->value = ((lo + 1)->value & 0xffffff00u) | (uint32_t)((address >> 40u) & 0xffu);
}

}  // namespace

// sceAgcGetFusedShaderSize / sceAgcFuseShaderHalves. UE builds geometry and hull shaders from
// separately compiled front/back halves. The size query reserves scratch space for a private copy
// of the back half's SH-register array; fusion then patches that copy with the front program address
// (and GS checksums), producing an ordinary type-2 GS or type-3 HS shader. Returning success without
// these writes left UE's stack-local fused Shader uninitialized, so a later TaskGraph worker treated
// stack bytes as num_cx_registers and called memcpy from its null cx_registers pointer (#1213).
HLE(agc_get_fused_shader_size) {  // (SizeAlign* dst, const Shader* front, const Shader* back)
    auto* dst = (AgcSizeAlign*)(uintptr_t)a0;
    auto* front = (const AgcShader*)(uintptr_t)a1;
    auto* back = (const AgcShader*)(uintptr_t)a2;
    if (!dst || !front || !back) return kAgcErrInvalidArg;
    if (!agc_shader_halves_match(front, back)) return kAgcErrInvalidShaderHalves;
    dst->size = (uint64_t)back->num_sh_registers * sizeof(AgcShaderRegister);
    dst->align = alignof(uint32_t);
    return 0;
}

HLE(agc_fuse_shader_halves) {  // (Shader* dst, const Shader* front, const Shader* back, void* scratch)
    auto* dst = (AgcShader*)(uintptr_t)a0;
    auto* front = (const AgcShader*)(uintptr_t)a1;
    auto* back = (const AgcShader*)(uintptr_t)a2;
    void* scratch = (void*)(uintptr_t)a3;
    if (!dst || !front || !back) return kAgcErrInvalidArg;
    if (!agc_shader_halves_match(front, back)) return kAgcErrInvalidShaderHalves;

    *dst = *back;
    dst->type = front->type == kAgcShaderGsFront ? kAgcShaderGs : kAgcShaderHs;

    auto* front_specials = (const AgcShaderSpecialRegs*)front->specials;
    auto* back_specials = (const AgcShaderSpecialRegs*)back->specials;
    if (front_specials && back_specials) {
        const uint32_t mismatch_bit = front->type == kAgcShaderGsFront ? (1u << 22u) : (1u << 21u);
        if (((front_specials->vgt_shader_stages_en.value ^
              back_specials->vgt_shader_stages_en.value) & mismatch_bit) != 0)
            return kAgcErrInvalidShaderHalves;
    }

    if (scratch && back->sh_registers && back->num_sh_registers) {
        auto* copied = (AgcShaderRegister*)scratch;
        memcpy(copied, back->sh_registers,
               (size_t)back->num_sh_registers * sizeof(AgcShaderRegister));
        dst->sh_registers = copied;
    }

    using namespace prosper::agc::Pm4;
    if (front->type == kAgcShaderGsFront) {
        for (uint32_t occurrence = 0; occurrence < 2; ++occurrence) {
            AgcShaderRegister* out = agc_find_shader_register(
                dst->sh_registers, dst->num_sh_registers, SPI_SHADER_PGM_CHKSUM_GS, occurrence);
            const AgcShaderRegister* in = agc_find_shader_register(
                front->sh_registers, front->num_sh_registers, SPI_SHADER_PGM_CHKSUM_GS, occurrence);
            if (out && in) out->value = in->value;
        }
        agc_patch_shader_address(dst->sh_registers, dst->num_sh_registers,
                                 SPI_SHADER_PGM_LO_ES, (uint64_t)(uintptr_t)front->code);
    } else {
        agc_patch_shader_address(dst->sh_registers, dst->num_sh_registers,
                                 SPI_SHADER_PGM_LO_LS, (uint64_t)(uintptr_t)front->code);
    }
    dst->user_data = nullptr;
    {
        std::lock_guard<std::mutex> lk(agc_shaders_mx());
        const uint64_t front_code = (uint64_t)(uintptr_t)front->code;
        const uint64_t back_code = (uint64_t)(uintptr_t)back->code;
        auto& pairs = agc_fused_shader_pairs();
        auto found = std::find_if(pairs.begin(), pairs.end(), [front_code, back](const auto& pair) {
            return pair.front_code == front_code && pair.back->code == back->code;
        });
        if (found == pairs.end()) pairs.push_back({front_code, back});
        else found->back = back;
        // Rebuild this front's bucket from the vector rather than patching it at a computed
        // position. Fusion construction is cold -- this runs once per fused shader, never per draw
        // -- and a rebuild cannot drift out of lockstep, where an index arithmetic repair can and
        // would do so silently.
        auto& backs = agc_fused_backs_by_front()[front_code];
        backs.clear();
        for (const auto& pair : pairs)
            if (pair.front_code == front_code) backs.push_back(pair.back);
        if (front_code && back_code) agc_shader_continuations()[front_code] = back_code;
    }
    return 0;
}

// sceAgcGetDataPacketPayloadAddress (V++UgBtQhn0) — called from INSIDE eboot's static AGC code
// (register-bank prepare, eboot+0x3af040 path, callsite +0x3af170): resolve a data packet built in
// the Dcb to its payload address, which becomes the register bank the guest reads/writes through.
// Both exercised data-packet types have two non-payload dwords (#140). Type 1 is SET_UCONFIG_REG:
// cmd[0] is its PM4 header and cmd[1] the register offset. Type 0 is a NOP data packet: cmd[0] is
// its PM4 header and cmd[1] the data-packet metadata/tag. In both cases the caller-visible payload
// begins at cmd+2. A live Dead Cells A/B confirmed the type-0 metadata role: returning cmd+1 shifts
// the caller's writes over that slot and immediately triggers its texture-memory fatal; cmd+2 boots.
HLE(agc_get_data_packet_payload) {  // (uint32_t** addr, uint32_t* cmd, int type)
    auto** addr = (uint32_t**)(uintptr_t)a0;
    auto*  cmd  = (uint32_t*)(uintptr_t)a1;
    if (!addr || !cmd) return kAgcErrInvalidArg;
    if (a2 == 0 || a2 == 1) { *addr = cmd + 2; return 0; }
    {
        static std::atomic<uint32_t> logged_mask{0};
        uint32_t bit = ((int)a2 >= 0 && (int)a2 < 31) ? (1u << (uint32_t)a2) : (1u << 31);
        if (!(logged_mask.fetch_or(bit, std::memory_order_relaxed) & bit))
            fprintf(stderr, "[agc] GetDataPacketPayloadAddress: unsupported packet type=%d\n", (int)a2);
    }
    return kAgcErrInvalidArg;
}

// sceAgcCbSetShRegisterRangeDirect (n2fD4A+pb+g) and its user-config sibling (MDLD5Ly94Xk): one packet
// covering [offset, offset+num) with the given values (zeros if values==null); returns the packet
// pointer (the game patches/fills it afterwards). The console writes 2 + num dwords, also for num 0.
static uint64_t set_register_range(uint64_t buf, uint64_t offset, uint64_t values, uint32_t num,
                                   uint32_t op) {
    if (!buf) return 0;
    uint32_t* cmd;
    if (!begin_packet(buf, num + 2, op, 0, &cmd)) return 0;
    cmd[1] = (uint32_t)offset;
    if (values && num)
        memcpy(cmd + 2, (const void*)(uintptr_t)values, (size_t)num * 4);
    else
        std::fill(cmd + 2, cmd + 2 + num, 0u);
    return (uint64_t)(uintptr_t)cmd;
}
HLE(agc_cb_set_sh_register_range_direct) {   // (buf, offset, values, num_values)
    return set_register_range(a0, a1, a2, (uint32_t)a3, IT_SET_SH_REG);
}
HLE(agc_cb_set_uc_register_range_direct) {
    return set_register_range(a0, a1, a2, (uint32_t)a3, IT_SET_UCONFIG_REG);
}

// sceAgcCbSetShRegistersDirect (UZbQjYAwwXM) -- append a set of non-contiguous SH registers.
// Live Dead Cells imports this immediately before its compute dispatch stream; dropping the call
// leaves COMPUTE_PGM_* and compute user-data at zero. The ABI is (Dcb*, ShaderRegister*, count),
// where each entry is {offset,value}. One packet of three dwords per register, in the caller's order:
// the console's size query answers 12 bytes for each register whatever the offsets are, so
// neighbours are not combined (agc_size_CbSetShRegistersDirect_n4).
static uint64_t set_registers(uint64_t a0, uint64_t a1, uint32_t count, uint32_t op) {
    auto* regs = (const AgcShaderRegister*)(uintptr_t)a1;
    if (!a0 || !regs || !count || count > 4096) return 0;

    if (getenv("PROSPER_GFXLOG")) {
        static std::atomic<uint32_t> logged{0};
        const uint32_t n = logged.fetch_add(1, std::memory_order_relaxed);
        if (n < 16) {
            fprintf(stderr,
                    "[agc] SetRegistersDirect dcb=0x%llx regs=%p count=%u:", (unsigned long long)a0,
                    (const void*)regs, count);
            for (uint32_t i = 0; i < count && i < 24; ++i)
                fprintf(stderr, " (off=0x%x val=0x%x)", regs[i].offset, regs[i].value);
            if (count > 24) fprintf(stderr, " ...");
            fprintf(stderr, "\n");
        }
    }

    uint32_t* first = nullptr;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t* cmd = nullptr;
        if (!begin_packet(a0, kDwSetRegisterDirect, op, 0, &cmd)) return 0;
        if (!first) first = cmd;
        cmd[1] = regs[i].offset;
        cmd[2] = regs[i].value;
    }
    return (uint64_t)(uintptr_t)first;
}
HLE(agc_cb_set_sh_registers_direct) {
    return set_registers(a0, a1, (uint32_t)a2, IT_SET_SH_REG);
}
HLE(agc_cb_set_uc_registers_direct) {
    return set_registers(a0, a1, (uint32_t)a2, IT_SET_UCONFIG_REG);
}

// sceAgcCreatePrimState (D9sr1xGUriE) — derive the primitive-pipeline registers from the bound
// geometry shader's "specials" block. Kyty hard-asserts hs==null and exact register offsets; we
// copy the specials through and log deviations instead (tessellation would arrive via hs).
HLE(agc_create_prim_state) {  // (cx_regs, uc_regs, hs, gs, prim_type)
    pipetrace("CreatePrimState", a0, a1, a2, a3, a4, a5);
    auto* cx = (AgcShaderRegister*)(uintptr_t)a0;
    auto* uc = (AgcShaderRegister*)(uintptr_t)a1;
    auto* gs = (const AgcShader*)(uintptr_t)a3;
    if (!cx || !uc || !gs || !gs->specials) return kAgcErrInvalidArg;
    if (a2 && getenv("PROSPER_GFXLOG"))
        fprintf(stderr, "[agc] CreatePrimState: hs shader present (tessellation) -- not yet modeled\n");
    const auto* sp = (const AgcShaderSpecialRegs*)gs->specials;
    using namespace prosper::agc::Pm4;
    cx[0] = sp->vgt_shader_stages_en;
    cx[1] = sp->vgt_gs_out_prim_type;
    uc[0] = sp->ge_cntl;
    uc[1] = sp->ge_user_vgpr_en;
    uc[2] = {VGT_PRIMITIVE_TYPE, (uint32_t)a4};
    return 0;
}

// sceAgcCreateInterpolantMapping — build the 32 SPI_PS_INPUT_CNTL_* registers wiring
// PS inputs to GS/VS output parameter slots. The older HV4j revision initializes all entries to
// their own PARAM slot when PS is absent or declares no inputs. With a PS, its unconsumed tail is
// identity too. Keep the other revisions' previously modeled tail until they are verified.
static uint64_t write_interpolant_mapping(AgcShaderRegister* regs, const AgcShader* gs,
                                           const AgcShader* ps, bool identity_unused) {
    if (!regs) return kAgcErrInvalidArg;
    using namespace prosper::agc::Pm4;
    if (identity_unused && (!ps || !ps->num_input_semantics)) {
        for (uint32_t i = 0; i < 32; ++i)
            regs[i] = {SPI_PS_INPUT_CNTL_0 + i, i};
        return 0;
    }
    if (!gs) return kAgcErrInvalidArg;
    uint32_t n = ps ? ps->num_input_semantics : (uint32_t)gs->num_output_semantics;
    if (getenv("PROSPER_PIPETRACE"))
        fprintf(stderr, "  [interp] gs.num_out=%u ps=%p ps.num_in=%u -> mapping %u interpolants\n",
                (uint32_t)gs->num_output_semantics, (void*)ps,
                ps ? ps->num_input_semantics : 0u, n);
    pipetrace_shader_user_data("CreateInterpolant.gs", gs);
    pipetrace_shader_user_data("CreateInterpolant.ps", ps);
    const auto mapping = prosper::gpu::derive_agc_pixel_input_controls(
        reinterpret_cast<const prosper::gpu::AgcShaderHeader*>(gs),
        reinterpret_cast<const prosper::gpu::AgcShaderHeader*>(ps));
    for (uint32_t i = 0; i < 32; i++) {
        regs[i].offset = SPI_PS_INPUT_CNTL_0 + i;
        regs[i].value = (mapping.valid_mask & (1u << i)) ? mapping.controls[i]
            : (identity_unused ? i : 0u);
    }
    return 0;
}

HLE(agc_create_interpolant_mapping) {  // (ShaderRegister regs[32], const Shader* gs, const Shader* ps)
    pipetrace("CreateInterpolantMapping", a0, a1, a2, a3, a4, a5);
    return write_interpolant_mapping(
        (AgcShaderRegister*)(uintptr_t)a0, (const AgcShader*)(uintptr_t)a1,
        (const AgcShader*)(uintptr_t)a2, false);
}

HLE(agc_create_interpolant_mapping_old) {
    pipetrace("CreateInterpolantMapping", a0, a1, a2, a3, a4, a5);
    return write_interpolant_mapping(
        (AgcShaderRegister*)(uintptr_t)a0, (const AgcShader*)(uintptr_t)a1,
        (const AgcShader*)(uintptr_t)a2, true);
}

// The SDK-revision export dbOlWdppb4o has two live title-visible argument shapes. Cobra passes
// complete producer/pixel shader blobs (types 2 and 1) and consumes 32 SPI_PS_INPUT_CNTL register
// pairs. Dragon Quest VII passes opaque/default inputs and consumes the 32-entry virtual-offset
// table modeled by agc_build_interpolant_mapping. Discriminate on the exact shader types validated
// by Cobra's eboot wrapper; all other shapes retain DQ's bounded default contract.
// CONFIDENCE: HIGH (both live callers plus independent focused regressions).
HLE(agc_create_interpolant_mapping_sdk_alias) {
    if (a1 && a2 && gpu::guest_readable(a1, sizeof(AgcShader)) &&
        gpu::guest_readable(a2, sizeof(AgcShader))) {
        const auto* producer = reinterpret_cast<const AgcShader*>(static_cast<uintptr_t>(a1));
        const auto* pixel = reinterpret_cast<const AgcShader*>(static_cast<uintptr_t>(a2));
        if (producer->type == 2 && pixel->type == 1) {
            pipetrace("CreateInterpolantMapping", a0, a1, a2, a3, a4, a5);
            return write_interpolant_mapping(
                (AgcShaderRegister*)(uintptr_t)a0, producer, pixel, false);
        }
    }
    return agc_build_interpolant_mapping(a0, a1, a2, a3, a4, a5);
}

// --- sceAgcDriverSubmitDcb (AgcDriver NID UglJIZjGssM) — the GPU submission point. -------------
//
// The game hands us a Packet {dcb_addr, dw_num} (Kyty Gen5Driver::Packet, Graphics.cpp:2168). We
// replay the PM4 stream through the CommandProcessor into a persistent GpuState — register files +
// draw list — which the AGC->Vulkan translation (render_state/vk_translate) consumes. No rendering
// happens here yet; this is the semantic execution of the submit, observable via PROSPER_GFXLOG and
// prosper_agc_submit_stats(). The Dcb address is a guest pointer, valid 1:1 in-process.
namespace {
gpu::GpuState& agc_graphics_state() { static gpu::GpuState st; return st; }
gpu::GpuState& agc_compute_state(uint64_t queue) {
    // Every hardware async-compute queue owns its register context. Queue ids are driver handles,
    // so retain state lazily for exactly the ids a title submits instead of assuming one global ACB.
    static std::unordered_map<uint64_t, gpu::GpuState> states;
    return states.try_emplace(queue).first->second;
}
gpu::GpuState& agc_gpu_state() { return agc_graphics_state(); }
uint64_t g_submit_count = 0;
// Serializes every access to the shared GpuState (fold + render + stats). DOLL's UE4 RHI submits
// from TWO guest threads concurrently (core-proven, issue #278: one thread inside
// agc_driver_submit_dcb -> execute_and_present -> extract_render_state reading st.cx/sh/uc while
// another was then inside agc_cb_branch -> run_command_buffer writing them; that branch now only
// writes a packet, #4540, but SubmitDcb/SubmitAcb still race the same way). An
// unordered_map rehash under a lock-free reader tears bucket pointers -> #GP with si_addr=0 (the
// "rip=0 / writer 0x0" steady-state crash that ended runs as the scene began). The real driver
// serializes ring submission internally — concurrent guest submits are legal and processed one at
// a time — so one mutex over the whole submit path IS the real contract, not a workaround.
// CONFIDENCE: HIGH (root cause proven by a two-thread core dump; contract matches driver behavior).
std::mutex g_agc_state_mu;
}

// EOP completion signaling (hle_kernel_time.cpp): fire the GPU end-of-pipe events the game registered
// via sceGnmAddEqEvent. Our fold is synchronous, so a completed SubmitDcb == the GPU pipe having drained.
void prosper_eq_trigger_eop();

// Total flips so far (hle_graphics.cpp) — part of the PROSPER_PROGRESS heartbeat below.
extern "C" uint64_t prosper_vo_flip_count();
extern "C" int prosper_vo_flip_rate();

namespace {
// PROSPER_PROGRESS=<secs>: emit a one-line timestamped forward-progress heartbeat at most every
// <secs> seconds, from the GPU submit path (both entry points). Purpose: long diagnostic runs need
// a cheap progression signal (is the frame loop advancing? are draws/dispatches still growing?)
// without PROSPER_GFXLOG's per-packet firehose (GBs over a 10-minute run). Called under
// g_agc_state_mu. Additive, default-off. CONFIDENCE: HIGH (diagnostic only, no behavior change).
uint64_t g_presents_cum = 0;   // frames handed to the present path (bumped at each render call site)
// PROSPER_PROGRESS_UNIMPL=1: periodically dump the unimplemented-NID call-count table. Purpose:
// the first-seen unimpl log is deduped, so a guest POLLING an unimplemented call (the classic
// "waits on a wrong stub answer" stall) is invisible without the per-call counts — and a
// `timeout`-killed diagnostic run never reaches the exit dump.
//
// It has its OWN cadence, and that separation is the fix for #2149's fourth instance. The dump used
// to live after this function's `PROSPER_PROGRESS` early return, so a run armed with only
// PROSPER_PROGRESS_UNIMPL — the variable whose name matches the question "show me unimplemented
// call activity" — printed the deduped first-seen lines and no table at all. Read naively that is
// "8 unimplemented calls in 214 s, no spin": the right conclusion reached by a route that cannot
// establish it, because the deduped log says nothing about frequency and the table that does was
// never printed. The coupling was even documented in the comment above; what failed is that the
// NAME promised what only the pair delivered.
//
// When both are armed the cadence is unchanged (every twelfth heartbeat); alone it uses
// kUnimplStandaloneSecs. CONFIDENCE: HIGH (diagnostic only, no behavior change).
constexpr long kUnimplHeartbeatsPerDump = 12;
constexpr long kUnimplStandaloneSecs = 60;

void progress_heartbeat(size_t draws_last, uint64_t submits, uint64_t dispatches) {
    static const long interval = [] {
        const char* e = getenv("PROSPER_PROGRESS"); return e ? atol(e) : 0; }();
    static const bool dump_unimpl = getenv("PROSPER_PROGRESS_UNIMPL") != nullptr;
    if (interval <= 0 && !dump_unimpl) return;
    static uint64_t draws_cum = 0;
    draws_cum += draws_last;
    const auto now = std::chrono::steady_clock::now();
    static const std::chrono::steady_clock::time_point t0 = now;

    if (interval > 0) {
        static std::chrono::steady_clock::time_point next = t0;
        if (now >= next) {
            next = now + std::chrono::seconds(interval);
            double t = std::chrono::duration<double>(now - t0).count();
            fprintf(stderr, "[progress] t=%.1fs submits=%llu draws_last=%zu draws_cum=%llu dispatches=%llu flips=%llu presents=%llu\n",
                    t, (unsigned long long)submits, draws_last, (unsigned long long)draws_cum,
                    (unsigned long long)dispatches, (unsigned long long)prosper_vo_flip_count(),
                    (unsigned long long)g_presents_cum);
        }
    }
    if (dump_unimpl) {
        const long period = interval > 0 ? interval * kUnimplHeartbeatsPerDump
                                         : kUnimplStandaloneSecs;
        static std::chrono::steady_clock::time_point next_unimpl = t0;
        if (now >= next_unimpl) {
            next_unimpl = now + std::chrono::seconds(period);
            dump_call_log(stderr);
        }
    }
}
}

extern "C" void prosper_agc_submit_stats(uint64_t* submits, uint64_t* draws) {
    std::lock_guard<std::mutex> lk(g_agc_state_mu);
    if (submits) *submits = g_submit_count;
    if (draws)   *draws   = (uint64_t)agc_gpu_state().draws.size();
}

// Focused state probe used by the submit regression. Keeping the graphics and async-compute
// register files distinct is architectural state, not a title workaround: the two hardware queues
// may use the same numeric SH-register offsets concurrently without changing each other's bindings.
extern "C" bool prosper_agc_submit_sh_reg(uint64_t queue, uint32_t offset, uint32_t* value) {
    if (!value) return false;
    std::lock_guard<std::mutex> lk(g_agc_state_mu);
    const auto& sh = queue ? agc_compute_state(queue).sh : agc_graphics_state().sh;
    const auto it = sh.find(offset);
    if (it == sh.end()) return false;
    *value = it->second;
    return true;
}

namespace {
// Barrier-model release watchdog (#312): deferred streams were only re-checked at SUBSEQUENT
// submits, but a guest that CPU-polls a deferred stream's label before submitting again deadlocks
// (observed: boot wedged at submit #1 under the first WAIT_DEFER experiment). A 2 ms ticker
// re-runs the flush (same submit mutex), releasing a paused stream's gated writes the moment its
// condition satisfies (typically via the pend-queue completion writes) or its timeout expires.
// Started lazily the first time a deferred stream exists; inert while no stream is paused.
bool poll_parked_submits();
std::atomic<bool> g_submits_parked{false};   // written with g_agc_state_mu held
void start_defer_watchdog() {
    static std::atomic<bool> started{false};
    bool expect = false;
    if (!started.compare_exchange_strong(expect, true)) return;
    std::thread([] {
        for (;;) {
            struct timespec ts{ 0, 2000000 };   // 2 ms cadence
            nanosleep(&ts, nullptr);
            // EOP pulses fire at submit time (liveness); the flush only applies deferred writes.
            // A resumed submission is one like any other: its completions stay private until its work
            // has run. The scope comes before the lock, as in the submit calls.
            bool ran = false;
            const bool parked = g_submits_parked.load(std::memory_order_acquire);
            if (parked) prosper_gpu_submit_scope_begin();
            {
                std::lock_guard<std::mutex> lk(g_agc_state_mu);
                gpu::flush_deferred_streams();
                if (parked) ran = poll_parked_submits();
            }
            if (parked) prosper_gpu_submit_scope_end();
            // No submit call is about to return, so no completion hook publishes what just ran.
            // Outside the lock: the drain waits for the submit calls that are waiting for it.
            if (ran) prosper_gpu_drain_completion_writes();
        }
    }).detach();
}
}

// How a requested render cadence actually resolved, per draw submit.
//
// PROSPER_RENDER_EVERY asks for a sparse phase, but `ordered_dma_requires_render` below can override
// it per submit, and a title whose every draw submit also carries a retained DMA copy therefore gets
// NO sparse phase at all while still reporting `every=N` everywhere. That failure is silent in both
// directions that matter: throughput does not improve, and the frames are cadence-1 frames, so an
// agent who set the variable to accelerate a long intro concludes the intro is simply slow.
//
// The periodic line is opt-in (PROSPER_RENDER_CADENCE_LOG). The one-shot warning is NOT: an inert
// accelerator is exactly the case that must announce itself, because nothing else in the run does.
static void report_render_cadence(unsigned requested_cadence, bool cadence_wanted_skip,
                                  bool overridden) {
    static const bool log_enabled = getenv("PROSPER_RENDER_CADENCE_LOG") != nullptr;
    constexpr uint64_t kLogInterval = 2048;           // periodic line, opt-in
    constexpr uint64_t kWarnAfterSkipsWanted = 256;   // enough to be a rate, not a coincidence
    // Cadence 1 with logging off is the default path of every ordinary run: there is no sparse phase
    // to be inert and no line to print, so take nothing on the submit path. This also means the
    // counters freeze where PROSPER_RENDER_EVERY_FOR_MS hands the cadence back, which is the honest
    // denominator for a "% of requested skips" figure -- the cadence-1 tail requested no skips.
    if (requested_cadence <= 1 && !log_enabled) return;
    static std::mutex mu;
    static prosper::RenderCadenceCounters counters;
    static bool warned = false;

    prosper::RenderCadenceCounters snapshot;
    bool warn_now = false, log_now = false;
    {
        std::lock_guard<std::mutex> lock(mu);
        ++counters.draw_submits;
        if (cadence_wanted_skip) ++counters.skips_wanted;
        if (overridden) ++counters.dma_forced;
        snapshot = counters;
        if (!warned && prosper::render_cadence_is_inert(requested_cadence, counters,
                                                        kWarnAfterSkipsWanted))
            warned = warn_now = true;
        log_now = log_enabled && (counters.draw_submits % kLogInterval) == 0;
    }

    if (warn_now)
        fprintf(stderr,
                "[render-cadence] WARNING: PROSPER_RENDER_EVERY=%u is INERT on this title -- a "
                "retained DMA copy forced a full render on all %llu of the first %llu submits the "
                "cadence asked to skip. This run's throughput and frames are a cadence-1 run's; do "
                "not read it as an accelerated one.\n",
                requested_cadence, (unsigned long long)snapshot.dma_forced,
                (unsigned long long)snapshot.skips_wanted);
    if (log_now)
        fprintf(stderr,
                "[render-cadence] draw_submits=%llu cadence_now=%u skips_wanted=%llu "
                "dma_forced=%llu (%.1f%% of requested skips)\n",
                (unsigned long long)snapshot.draw_submits, requested_cadence,
                (unsigned long long)snapshot.skips_wanted,
                (unsigned long long)snapshot.dma_forced,
                prosper::render_cadence_override_percent(snapshot));
}

// A run that skips draw submits shows incomplete pictures: a film or a menu can be black although
// every draw of it is right. Say so once when the first submit is skipped, and once when every
// submit is drawn again, so nobody reads such a screenshot as a rendering defect.
static void announce_render_sampling(unsigned cadence, bool skipped, uint64_t sampling_ms) {
    static std::atomic<int> stage{0};   // 0 nothing skipped yet, 1 skipping announced, 2 ended
    int expected = 0;
    if (skipped) {
        prosper::diagnostics::perf::add(prosper::diagnostics::perf::Counter::SampledOutDrawSubmits);
        if (stage.load(std::memory_order_relaxed) == 0 &&
            stage.compare_exchange_strong(expected, 1))
            fprintf(
                stderr,
                "[render-cadence] SAMPLING: PROSPER_RENDER_EVERY draws 1 of every %u draw "
                "submits%s; pictures taken in this phase are INCOMPLETE and are not evidence of "
                "a rendering defect.\n",
                cadence, sampling_ms ? " (for PROSPER_RENDER_EVERY_FOR_MS)" : " for the whole run");
        return;
    }
    expected = 1;
    if (cadence <= 1 && stage.load(std::memory_order_relaxed) == 1 &&
        stage.compare_exchange_strong(expected, 2))
        fprintf(stderr, "[render-cadence] sampling ended: every draw submit is drawn from here.\n");
}

// A submission that stopped at a wait is executed in pieces; `pauses` says that more of it follows.
// All pieces of one submission are drawn or skipped together, and it publishes one picture, at its
// end: the last one that a piece of it drew.
static bool execute_submit_work(gpu::GpuState& st, uint64_t submit_no, unsigned& draw_submits,
                                gpu::SubmitStream& stream, bool pauses) {
    gpu::run_storing_draws_as_dispatches(st);
    // Native-speed semantic capture happens before renderer sampling. PROSPER_RENDER_EVERY and
    // warmup may skip Vulkan work, but must not erase submit/present history from the timeline.
    gpu::record_gpu_timeline_submit(st, submit_no);
    // Account at most one requested refresh interval per flip in the internal dependency-watchdog
    // clock. The host's synchronous backend holds the queue mutex and prevents other submissions
    // from satisfying a dependency. This budget does not alter guest clocks or audio pacing.
    static uint64_t accounted_flips = 0;
    const uint64_t flips = prosper_vo_flip_count();
    const uint64_t flip_delta = flips >= accounted_flips ? flips - accounted_flips : flips;
    accounted_flips = flips;
    const int flip_rate = prosper_vo_flip_rate();
    const uint64_t refresh_divisor = flip_rate >= 0 && flip_rate <= 2
        ? (uint64_t)flip_rate + 1 : 1;
    const uint64_t period_ns = (1000000000ull * refresh_divisor) / 60ull;
    const uint64_t clock_budget_ns = flip_delta > UINT64_MAX / period_ns
        ? UINT64_MAX : flip_delta * period_ns;
    // A bounded sparse phase accelerates long intros, then cadence=1 rebuilds any temporal render
    // targets before a visual checkpoint. Screenshot exposes these as --render-every/--render-every-for-seconds.
    // The cadence is a DIVISOR, so 0 is not "off" here -- it is a SIGFPE on the first draw submit.
    // `atol` into a `long` could reach it two ways: `=0` directly, and any multiple of 2^32 (which
    // is > 0 as a long and 0 once narrowed to unsigned), so the `v > 0` guard checked the wrong
    // type. Parse strictly, cap below the narrowing, and keep the 0 -> 1 floor (#2847, #3267).
    static const unsigned render_every = [] {
        const uint64_t v = prosper::diag::env_u64_or_default_capped(
            "PROSPER_RENDER_EVERY", getenv("PROSPER_RENDER_EVERY"), 1ull, UINT32_MAX,
            "draw submits");
        return v ? (unsigned)v : 1u;
    }();
    static const uint64_t render_every_for_ms = [] {
        const char* e = getenv("PROSPER_RENDER_EVERY_FOR_MS");
        long long v = e ? atoll(e) : 0;
        return v > 0 ? (uint64_t)v : 0;
    }();
    static const auto render_sampling_t0 = std::chrono::steady_clock::now();
    const uint64_t sampling_elapsed_ms = (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - render_sampling_t0).count();
    const unsigned cadence = render_every_for_ms > 0 && sampling_elapsed_ms >= render_every_for_ms
        ? 1u : render_every;
    // A retained copy may read pixels produced by an earlier draw in this submit. Sampling cadence
    // cannot discard that producer and then let DMA read the previous cached target version.
    const bool ordered_dma_requires_render = !st.dma_copies.empty() && !st.draws.empty();
    bool render = false;
    bool cadence_overridden = false;
    if (gpu::have_submit_renderer() && !st.draws.empty()) {
        if (!stream.sampled_in) stream.sampled_in = (draw_submits++ % cadence) == 0;
        const bool cadence_render = *stream.sampled_in;
        render = ordered_dma_requires_render || cadence_render;
        const bool cadence_wanted_skip = !cadence_render;
        cadence_overridden = ordered_dma_requires_render && cadence_wanted_skip;
        // A requested sampling cadence that never actually skips is INVISIBLE without this: the run
        // behaves as if PROSPER_RENDER_EVERY were unset, its throughput and frames are a cadence-1
        // run's, and every other line still says "every=N". Report the cadence actually in effect so
        // an accelerated route can PROVE it was accelerated instead of assuming it (#2837).
        report_render_cadence(cadence, cadence_wanted_skip, cadence_overridden);
        announce_render_sampling(cadence, !render, render_every_for_ms);
    }
    if (!render) {
        if (!st.dispatches.empty() || !st.dma_copies.empty()) {
            HostGpuClockScope host_gpu_clock(clock_budget_ns);
            if (!gpu::execute_nonrender_submit_work(st, submit_no) && getenv("PROSPER_COMPUTELOG"))
                fprintf(stderr, "[compute] submit #%llu produced no executable work\n",
                        (unsigned long long)submit_no);
        }
        const bool publishes = !pauses && stream.held_picture;
        if (publishes) std::exchange(stream.held_picture, nullptr)();
        return publishes;
    }

    uint32_t w = gpu::present_width(), h = gpu::present_height();
    static const uint32_t scale = [] {
        const char* e = getenv("PROSPER_RENDER_SCALE");
        long v = e ? atol(e) : 1;
        return v > 0 ? (uint32_t)v : 1u;
    }();
    if (scale > 1) {
        w = (w / scale) & ~1u;
        h = (h / scale) & ~1u;
        if (!w) w = 2;
        if (!h) h = 2;
    }
    // execute_ordered_and_present lands the resource uploads that the renderer needs, each at its own
    // place. Fence and label completions stay on their post-submit FIFO: exposing a ReleaseMem fence
    // before this call returns lets another guest thread recycle its label while the submitter is
    // still updating the corresponding allocation lists (#312).
    HostGpuClockScope host_gpu_clock(clock_budget_ns);
    gpu::flush_deferred_streams();
    // PROSPER_PRESENT_EVERY=N suppresses publication only. Unlike PROSPER_RENDER_EVERY, every
    // graphics/compute operation still executes and persistent targets advance on every submit.
    // Publish the first eligible frame, then one in every N so a consumer gets an image promptly.
    static const unsigned present_every = [] {
        // Same divisor, same two routes to 0, same floor (#2847).
        const uint64_t v = prosper::diag::env_u64_or_default_capped(
            "PROSPER_PRESENT_EVERY", getenv("PROSPER_PRESENT_EVERY"), 1ull, UINT32_MAX,
            "publication candidates");
        return v ? (unsigned)v : 1u;
    }();
    static uint64_t publication_candidates = 0;
    if (!stream.publishes) stream.publishes = (publication_candidates++ % present_every) == 0;
    const bool publish = !pauses && *stream.publishes;
    gpu::RenderedFrame held;
    bool presented = gpu::execute_ordered_and_present(st, w, h, submit_no, publish, &held);
    if (*stream.publishes && held.storage)
        stream.held_picture = [held, w, h] {
            gpu::present_write_frame(held.storage, w, h, held.origin);
        };
    if (publish && !presented && stream.held_picture) {
        stream.held_picture();
        presented = true;
    }
    if (presented) g_presents_cum++;
    if (presented && getenv("PROSPER_GFXLOG"))
        fprintf(stderr, "[agc] SubmitDcb #%llu: executed %zu draws -> presented %ux%u frame\n",
                (unsigned long long)submit_no, st.draws.size(), w, h);
    return presented;
}

// Fold one raw Dcb dword stream through the CommandProcessor, fire the GPU EOP completion events, and
// (if a live renderer is wired and the submit produced draws) execute+present. Shared by the primary
// submit paths (sceAgcDriverSubmitAcb, sceAgcDriverSubmitMultiDcbs). sceAgcCbBranch used to fold
// through here as "SubmitDcbFinal"; it is a builder and no longer submits anything (#4540).
// `dw_num == 0` means "length unknown" — decode_pm4 self-terminates at the first non-type-3 dword, and
// we cap the walk at kUnknownCap dwords as a runaway guard (a bounded ring can't legitimately exceed it).
extern "C" uint64_t prosper_guest_tsc_ns();                    // shared guest clock (hle_kernel_time)
extern "C" void prosper_label_hist_dump(uint64_t addr, char* out, unsigned cap);   // command_processor.cpp
// #1226 POOLSHIFT window probe (PROSPER_POOLSHIFT_WINDOW=1): after each submit, scan the learned
// TLS pool bins + global recycler slots for the byte-shifted-head poison signature and log on STATE
// CHANGE. A change gives only a WEAK bound — the poison was at a scanned head between these two
// submits — NOT the free()-to-fault lifetime: the scan samples head residence, and a poison buried
// in a chain interior or surfacing in a sub-submit sliver is missed (see mb3_poolshift_window_scan).
// The decisive instrument is PROSPER_MB3WATCH (traps the store). Serialized by the callers'
// g_agc_state_mu, so the plain statics are single-threaded.
static void poolshift_window_probe(uint64_t submit_no) {
    static const bool on = getenv("PROSPER_POOLSHIFT_WINDOW") != nullptr;
    if (!on) return;
    static char buf[2048];
    static int last_found = -1;
    int found = gpu::mb3_poolshift_window_scan(buf, sizeof buf);
    if (found != last_found) {
        fprintf(stderr, "[agc] POOLSHIFT-WINDOW submit=%llu found=%d (was %d) t=%llums\n%s",
                (unsigned long long)submit_no, found, last_found,
                (unsigned long long)prosper_guest_tsc_ns() / 1000000ull, found ? buf : "");
        last_found = found;
    }
}
// #1945 INTERIOR poison probe (PROSPER_MB3_POISON=1, hop bound PROSPER_MB3_POISON_HOPS). The
// poolshift probe above samples head RESIDENCE only; this walks the bundle chains and reports a
// poisoned `next` link while it is still in the chain — which is the only moment the ADDRESS of the
// node holding it exists anywhere. That address is then put to the label-history table, so each hit
// carries prosper's own answer to "did any DMA_DATA/RELEASE_MEM label write ever target this exact
// guest block?". An empty history is the strongest available exclusion of prosper's label writes for
// that node; a populated one names the packets. Serialized by the callers' g_agc_state_mu.
static void mb3_poison_probe(uint64_t submit_no) {
    static const bool on = [] { const char* e = getenv("PROSPER_MB3_POISON");
                                return e && strtol(e, nullptr, 0) != 0; }();
    if (!on) return;
    static const uint32_t hops = [] {
        const char* e = getenv("PROSPER_MB3_POISON_HOPS");
        return e ? (uint32_t)strtoul(e, nullptr, 0) : 64u;
    }();
    static int last_found = -1;
    gpu::Mb3PoisonHit hits[8];
    char census[192];
    const int found = gpu::mb3_poison_scan(hits, 8, hops, census, sizeof census);
    if (found == last_found) return;
    fprintf(stderr, "[agc] MB3-POISON submit=%llu found=%d (was %d) t=%llums | %s\n",
            (unsigned long long)submit_no, found, last_found,
            (unsigned long long)prosper_guest_tsc_ns() / 1000000ull, census);
    for (int i = 0; i < found && i < 8; i++) {
        char hist[512];
        prosper_label_hist_dump(hits[i].node, hist, sizeof hist);
        // label_hist_report always writes at least "events(total=0, no-history)", which IS the
        // answer when prosper never wrote a label at this address — so there is no empty case to
        // substitute for, and a substitution here would only invent a second wording for it.
        fprintf(stderr, "[agc] MB3-POISON   pool=0x%llx class+0x%x list=%u hops=%u node=0x%llx "
                        "bad-next=0x%llx | label-history: %s\n",
                (unsigned long long)hits[i].pool_base, hits[i].class_off, hits[i].list,
                hits[i].hops, (unsigned long long)hits[i].node,
                (unsigned long long)hits[i].bad_next, hist);
    }
    last_found = found;
}
// #1945 A/B lever, diagnostic only, default OFF: hold the GUEST's own submit call for N
// microseconds after the fold. It exists because the interior poison probe above turned out to
// change the OUTCOME on PPSA07809 — deep walk survives, 1-hop walk faults — which makes the walk's
// DURATION the suspect rather than anything it reads. A read-only probe that decides whether a
// title lives is not a measurement, it is a confound, and this is the control that separates the
// two: if a plain stall of comparable length rescues the title as well, the corruption is a race
// the guest wins by running ahead of prosper's completion writes, and nothing about the scan
// matters. Never a fix — it throttles the guest unconditionally.
//
// #1226 SECOND LEVER, also diagnostic and also default OFF: `PROSPER_SUBMIT_STALL_OUTSIDE=1` runs
// the SAME sleep, for the same duration, but AFTER `g_agc_state_mu` is released instead of while it
// is held. The two arms exist because the stall's call site is inside the submit mutex, so a
// surviving throttled run has two candidate mechanisms that the dose-response cannot tell apart:
//   (a) the DELAY — the guest's submit call takes longer, so the guest's own pipeline is re-timed;
//   (b) the LOCK HOLD — prosper serialises the Dcb and Acb submit entry points for the duration,
//       which changes the INTERLEAVING of the two queues' folds (the fold order is a property of
//       lock acquisition, not of the guest's program order — see the #305 note above stamp_submit_call).
// Both arms deliver the identical sleep to the identical thread; only the mutex differs. So a
// surviving OUTSIDE arm attributes the rescue to (a), and a faulting one attributes it to (b).
// Neither arm is a fix.
static unsigned submit_stall_us(void) {
    static const unsigned us = [] {
        const char* e = getenv("PROSPER_SUBMIT_STALL_US");
        unsigned v = e ? (unsigned)strtoul(e, nullptr, 0) : 0u;
        if (v) fprintf(stderr, "[agc] PROSPER_SUBMIT_STALL_US=%u ARMED -- diagnostic throttle, "
                               "not a fix\n", v);
        return v;
    }();
    return us;
}
// Armed only when a stall duration is also set: an OUTSIDE arm with no duration is a no-op, and
// saying so makes a mis-typed arm readable instead of silently identical to the default route.
static bool submit_stall_outside(void) {
    static const bool on = [] {
        const char* e = getenv("PROSPER_SUBMIT_STALL_OUTSIDE");
        const bool want = e && strtol(e, nullptr, 0) != 0;
        if (want && submit_stall_us())
            fprintf(stderr, "[agc] PROSPER_SUBMIT_STALL_OUTSIDE=1 ARMED -- the %u us stall runs "
                            "AFTER the submit mutex is released (#1226 delay-vs-lock discriminator)\n",
                    submit_stall_us());
        else if (want)
            fprintf(stderr, "[agc] PROSPER_SUBMIT_STALL_OUTSIDE=1 NOT ARMED -- "
                            "PROSPER_SUBMIT_STALL_US is unset or zero, so there is no stall to move\n");
        return want && submit_stall_us() != 0;
    }();
    return on;
}
static void submit_stall_sleep(void) {
    const unsigned us = submit_stall_us();
    if (!us) return;
    struct timespec ts { (time_t)(us / 1000000u), (long)(us % 1000000u) * 1000L };
    nanosleep(&ts, nullptr);
}
// The in-lock call site. Yields to the outside-the-lock call site when that arm is armed, so
// exactly one sleep of the configured length happens per submit either way.
static void submit_stall(void) {
    if (submit_stall_outside()) return;
    submit_stall_sleep();
}

// --- #1226 (arc7) PROSPER_FOLD_MARGIN, timing half: the per-fold ledger. -------------------------
//
// The census in command_processor.cpp counts the recycle race in FOLDS. This half accounts for
// where a fold's wall time goes, which is the other thing a per-fold account owes and the thing
// every retracted whole-run rate on this title was a bad proxy for. Per submit it separates:
//
//   gap   — from the previous submit's return to this one's HLE entry: the guest's OWN time, the
//           only interval prosper is not inside. If a 1500 us stall leaves the guest's frame rate
//           unchanged (measured: it does), the stall must be coming out of this, and by how much
//           is the whole question.
//   lock  — waiting for g_agc_state_mu. Nonzero only when two guest threads submit concurrently,
//           so it is also the direct measure of how much the two queues actually contend.
//   work  — decode, fold and execute. prosper's real cost per submit.
//   stall — the diagnostic throttle itself, measured rather than assumed (a nanosleep is a floor,
//           not a duration: the arms must be scored on what the sleep COST, not on what was asked
//           for, and on a loaded machine those differ).
//
// Same env var as the fold census, so one arm produces both halves and they cannot disagree about
// which run they describe. Log-only; it takes four clock reads per submit and holds no lock while
// reading them.
extern "C" void prosper_fold_margin_take(uint32_t* builds, uint32_t* execs, uint32_t* deep,
                                         uint32_t* rebuild_before_exec, uint32_t* fold);
namespace {
struct FoldLedgerTotals {
    uint64_t folds = 0;
    uint64_t gap_sum = 0, gap_max = 0;
    uint64_t lock_sum = 0, lock_max = 0;
    uint64_t work_sum = 0, work_max = 0;
    uint64_t stall_sum = 0, stall_max = 0;
    uint64_t t_first_ns = 0, t_last_ns = 0, prev_exit_ns = 0;
};
std::mutex g_fold_ledger_mu;
FoldLedgerTotals g_fold_ledger;
int fold_ledger_level() {
    static const int lvl = [] {
        const char* e = getenv("PROSPER_FOLD_MARGIN");
        const int v = e ? (int)strtol(e, nullptr, 0) : 0;
        if (v)
            fprintf(stderr, "[agc] FOLD-MARGIN ledger ARMED (level %d): per-submit "
                            "gap/lock/work/stall accounting%s (log-only, gates nothing)\n",
                    v, v >= 2 ? ", one line PER FOLD" : "");
        return v;
    }();
    return lvl;
}
bool fold_ledger_on() { return fold_ledger_level() != 0; }
uint64_t fold_ledger_now_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
// Scoped so every return path from a submit handler — including the early ones — closes the record.
class FoldLedgerScope {
public:
    explicit FoldLedgerScope(const char* who)
        : who_(who), on_(fold_ledger_on()) { if (on_) t_enter_ = fold_ledger_now_ns(); }
    void locked()    { if (on_) t_locked_ = fold_ledger_now_ns(); }
    void work_done() { if (on_) t_work_ = fold_ledger_now_ns(); }
    ~FoldLedgerScope() {
        if (!on_) return;
        const uint64_t t_exit = fold_ledger_now_ns();
        // An early return before locked()/work_done() leaves those zero; attribute the whole
        // interval to `work` rather than inventing a lock or stall figure for it.
        if (!t_locked_) t_locked_ = t_enter_;
        if (!t_work_)   t_work_   = t_exit;
        uint64_t folds; char line[320];
        bool report;
        // Drained BEFORE the totals lock so the per-fold counts belong to this fold even when a
        // peer thread is queued behind the submit mutex.
        uint32_t lb = 0, lx = 0, ldeep = 0, lrbe = 0, fseq = 0;
        prosper_fold_margin_take(&lb, &lx, &ldeep, &lrbe, &fseq);
        {
            std::lock_guard<std::mutex> lk(g_fold_ledger_mu);
            FoldLedgerTotals& t = g_fold_ledger;
            if (!t.folds) { t.t_first_ns = t_enter_; t.prev_exit_ns = t_enter_; }
            const uint64_t gap   = t_enter_ > t.prev_exit_ns ? t_enter_ - t.prev_exit_ns : 0;
            const uint64_t lock  = t_locked_ - t_enter_;
            const uint64_t work  = t_work_ - t_locked_;
            const uint64_t stall = t_exit > t_work_ ? t_exit - t_work_ : 0;
            t.folds++;
            t.gap_sum += gap;     if (gap > t.gap_max) t.gap_max = gap;
            t.lock_sum += lock;   if (lock > t.lock_max) t.lock_max = lock;
            t.work_sum += work;   if (work > t.work_max) t.work_max = work;
            t.stall_sum += stall; if (stall > t.stall_max) t.stall_max = stall;
            t.prev_exit_ns = t_exit;
            t.t_last_ns = t_exit;
            folds = t.folds;
            if (fold_ledger_level() >= 2)
                fprintf(stderr, "[agc] FOLD #%llu seq=%u %-14s us(gap=%llu lock=%llu work=%llu "
                                "stall=%llu) labels(built=%u init-exec=%u deep=%u rbe=%u) t=%llums\n",
                        (unsigned long long)t.folds, fseq, who_ ? who_ : "?",
                        (unsigned long long)(gap / 1000), (unsigned long long)(lock / 1000),
                        (unsigned long long)(work / 1000), (unsigned long long)(stall / 1000),
                        lb, lx, ldeep, lrbe,
                        (unsigned long long)((t_exit - t.t_first_ns) / 1000000));
            // Every 8. A whole ArcRunner default run contains only ~40 folds, so the usual
            // first-64-then-powers cadence prints exactly once and reports a single sample as
            // though it were a run.
            report = (folds == 1) || (folds & 7) == 0;
            if (report) {
                const double span_s = (double)(t.t_last_ns - t.t_first_ns) / 1e9;
                snprintf(line, sizeof line,
                         "[agc] FOLD-LEDGER folds=%llu rate=%.1f/s mean-us(gap=%.1f lock=%.1f "
                         "work=%.1f stall=%.1f) max-us(gap=%llu lock=%llu work=%llu stall=%llu) "
                         "span=%.2fs\n",
                         (unsigned long long)folds, span_s > 0 ? (double)folds / span_s : 0.0,
                         (double)t.gap_sum / (double)folds / 1000.0,
                         (double)t.lock_sum / (double)folds / 1000.0,
                         (double)t.work_sum / (double)folds / 1000.0,
                         (double)t.stall_sum / (double)folds / 1000.0,
                         (unsigned long long)(t.gap_max / 1000), (unsigned long long)(t.lock_max / 1000),
                         (unsigned long long)(t.work_max / 1000), (unsigned long long)(t.stall_max / 1000),
                         span_s);
            }
        }
        if (report) fputs(line, stderr);
    }
private:
    const char* who_;
    bool on_;
    uint64_t t_enter_ = 0, t_locked_ = 0, t_work_ = 0;
};
}   // namespace
// #305/#1662: a fold that decodes fewer dwords than the guest declared has silently dropped the tail
// of that submit — and if a shader bind was in the dropped tail, the NEXT submit inherits a register
// file hardware never had, which is exactly the "user-data block larger than the bound pipeline's
// window" shape #305 is chasing. decode_pm4 stops early at a non-type-3 dword or a packet whose
// declared length overruns the buffer; neither was visible before. Reported unconditionally (not
// behind a switch) and rate-limited, because a truncated command stream is never expected.
static void report_short_fold(const char* who, uint64_t submit_no, const uint32_t* addr,
                              uint32_t declared, size_t consumed) {
    if (!declared || consumed >= declared) return;   // 0 = unknown length: self-termination is normal
    static std::atomic<int> logged{0};
    const int n = logged.fetch_add(1);
    if (n >= 32) return;
    const uint32_t stop = addr && consumed < declared ? addr[consumed] : 0;
    fprintf(stderr,
            "[agc] SHORT FOLD %s #%llu: guest declared %u dwords, decode stopped after %zu "
            "(%.1f%%) at stream dword 0x%08x -- the remaining %zu dwords, INCLUDING ANY BIND, were "
            "never applied%s\n",
            who, (unsigned long long)submit_no, declared, consumed,
            100.0 * (double)consumed / (double)declared, stop,
            (size_t)declared - consumed, n == 31 ? " [further reports suppressed]" : "");
}
// #305 submit ORDER vs FOLD order (PROSPER_SUBMITORDER=1).
//
// prosper folds every submit synchronously inside the caller's HLE handler, serialised by
// g_agc_state_mu. That makes the FOLD order a property of lock acquisition, not of the guest's
// program order — and #305 turned on exactly that distinction: a q3 (SubmitDcbFinal) fold appeared
// immediately after a q1 (SubmitDcb) bind. #4540 answered whether hardware would run them in that
// order: q3 was sceAgcCbBranch's target, folded when recorded instead of where its packet sits, and
// no longer exists. Nikoderiko additionally issues its two submits from two DIFFERENT guest
// functions (eboot+0xfb0c10 and eboot+0xfb04b0), not one loop over a buffer array as the DOLL
// derivation assumed, so the ordering prosper inherits has never been checked against this title.
//
// The call stamp is therefore taken at HLE ENTRY, BEFORE the mutex. Taking it after would record the
// order the lock happened to grant and answer the question with its own assumption.
struct SubmitCallStamp { uint64_t call_seq; uint64_t ns; uint64_t thread; };
static std::atomic<uint64_t> g_submit_call_seq{0};
static std::atomic<uint64_t> g_submit_thread_next{1};
static thread_local uint64_t t_submit_thread_token = 0;
static bool submitorder_on() {
    static const bool on = getenv("PROSPER_SUBMITORDER") != nullptr;
    return on;
}
// Identity only, never a handle: pthread_t is opaque and must not be compared as an integer.
static SubmitCallStamp stamp_submit_call() {
    if (!t_submit_thread_token)
        t_submit_thread_token = g_submit_thread_next.fetch_add(1, std::memory_order_relaxed);
    SubmitCallStamp st{};
    st.thread = t_submit_thread_token;
    st.ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
    st.call_seq = g_submit_call_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    return st;
}
// Emitted AFTER the fold, carrying the pre-lock stamp. `call` and `fold` diverging is the signal: a
// submit the guest issued earlier was folded later, so prosper's register state at a draw is not the
// state the guest's own submission order would produce.
//
// Counted always, logged SPARSELY. A line per submit would be ~70 MB over a 440 s route, and the I/O
// would perturb the very ordering this is measuring — the instrument would become part of the result.
// So: the opening submits (to see the steady-state shape), every out-of-order event (the exception
// that matters), and a periodic census.
static void report_submit_order(const char* who, const SubmitCallStamp& st, uint64_t fold_seq,
                                const uint32_t* addr, uint32_t dw_num, size_t draws) {
    if (!submitorder_on()) return;
    struct Census { std::atomic<uint64_t> n{0}, threads{0}; };
    static std::atomic<uint64_t> last_call{0}, out_of_order{0}, total{0};
    static std::atomic<uint64_t> per_thread[8]{};   // count by thread token (1..7 observed)
    const uint64_t n = total.fetch_add(1, std::memory_order_relaxed) + 1;
    if (st.thread < 8) per_thread[st.thread].fetch_add(1, std::memory_order_relaxed);
    const uint64_t prev = last_call.exchange(st.call_seq, std::memory_order_acq_rel);
    const bool inverted = st.call_seq < prev;
    if (inverted) {
        const uint64_t k = out_of_order.fetch_add(1, std::memory_order_relaxed);
        if (k < 32)
            fprintf(stderr, "[submitorder] *** FOLDED OUT OF CALL ORDER *** %s call=%llu (previous "
                            "fold's call=%llu) fold=%llu thread=%llu t=%lluus dw=%u draws=%zu\n",
                    who, (unsigned long long)st.call_seq, (unsigned long long)prev,
                    (unsigned long long)fold_seq, (unsigned long long)st.thread,
                    (unsigned long long)(st.ns / 1000ull), dw_num, draws);
    }
    // Census cadence. The interval was 20000 with no other trigger, and a 165 s GTA V route folds
    // about 15200 submits -- so after the opening 20 lines the census NEVER FIRED, and the only
    // surviving evidence of out-of-order folding was the 32 capped event prints above. Two readers
    // (an author and a reviewer) then reasoned about "31-32 inversions per run" as if it were a
    // measurement; it was the print cap. Decade triggers make the true count visible on a run of any
    // realistic length, which is the whole point of counting it.
    if (n <= 20 || n == 100 || n == 1000 || n == 5000 || n == 10000 || (n % 20000) == 0) {
        // #2192: the guard was `o < 100` against a 128-byte buffer while one entry can reach 45
        // bytes (" t%d=%llu/%llu" with two 20-digit counters), so an admitted iteration could
        // truncate mid-entry and silently drop the threads after it. Append-then-check instead:
        // an entry that does not fit is rolled back whole and counted, so the line never carries
        // half a thread's counters and never implies the remaining threads were idle.
        char tb[128]; int o = 0, tb_dropped = 0;
        for (int i = 1; i < 8; ++i) {
            const uint64_t c = per_thread[i].load(std::memory_order_relaxed);
            if (!c) continue;
            const int before = o;
            const int m = o < (int)sizeof(tb) ? snprintf(tb + o, sizeof(tb) - o, " t%d=%llu", i,
                                                         (unsigned long long)c)
                                              : -1;
            if (m > 0 && before + m < (int)sizeof(tb)) { o = before + m; continue; }
            tb[before] = '\0';
            ++tb_dropped;
        }
        if (tb_dropped) {
            const int at = o < (int)sizeof(tb) - 16 ? o : (int)sizeof(tb) - 16;
            snprintf(tb + at, sizeof(tb) - at, " +%d more", tb_dropped);
        }
        fprintf(stderr, "[submitorder] %-14s call=%llu fold=%llu thread=%llu t=%lluus addr=%p dw=%u "
                        "draws=%zu | total=%llu inverted=%llu by-thread(all/final):%s\n",
                who, (unsigned long long)st.call_seq, (unsigned long long)fold_seq,
                (unsigned long long)st.thread, (unsigned long long)(st.ns / 1000ull),
                (const void*)addr, dw_num, draws, (unsigned long long)n,
                (unsigned long long)out_of_order.load(std::memory_order_relaxed), tb);
    }
}

// #1669's PROSPER_AGC_SPLIT_FINAL_STATE lever gave "SubmitDcbFinal" folds their own register file.
// It measured no fix (Nikoderiko, 2026-08-01) and is removed with #4540: those folds were
// sceAgcCbBranch targets executed when the branch was recorded, and a branch now runs inside the
// buffer that carries it, under that buffer's register state, so there is no separate stream left
// to split.
// The async-compute submit entry points. Both fold into the per-queue compute register context and
// not into the graphics one: the two hardware queues use the same numeric SH-register offsets
// concurrently, and folding an Acb's writes into graphics state overwrote live vertex user-data
// bindings before the next Dcb draw (#1226, Plucky's first gameplay scene).
static bool is_async_compute_submit(const char* who) {
    return strcmp(who, "SubmitAcb") == 0 || strcmp(who, "SubmitMultiAcbs") == 0;
}

[[noreturn]] static void unsupported_multi_dcb(const char* reason, size_t count, size_t index = 0) {
    fprintf(stderr, "[agc] sceAgcDriverSubmitMultiDcbs unsupported: %s (count=%zu index=%zu)\n",
            reason, count, index);
    std::abort();
}
// The words at the packet the decoder stopped at, so that the abort names what is missing.
static void report_undecoded_packet(const gpu::CommandBuffer& buffer, size_t at) {
    fprintf(stderr, "[agc] undecoded packet at dword %zu of %zu:", at, (size_t)buffer.dwords);
    const size_t from = at >= 8 ? at - 8 : 0;
    for (size_t i = from; i < std::min<size_t>(at + 10, buffer.dwords); ++i)
        fprintf(stderr, "%s%08x", i == at ? " | " : " ", buffer.data[i]);
    fprintf(stderr, "\n");
}
// Folds and executes one submission up to its end or to a wait that does not hold yet.
static void run_submit_piece(gpu::SubmitStream& stream, gpu::WaitPause& pause,
                             const std::optional<SubmitCallStamp>& call_stamp) {
    const char* who = stream.entry;
    const gpu::CommandBuffer* buffers = stream.rest.data();
    const size_t buffer_count = stream.rest.size();
    const bool explicit_lengths = stream.explicit_lengths;
    const bool async_compute = stream.queue != 0;
    const auto queue_id = static_cast<uint32_t>(stream.queue);
    gpu::GpuState& state = async_compute ? agc_compute_state(queue_id) : agc_graphics_state();
    // #1226: stamp this fold's submit entry point so fence-protocol history can distinguish the
    // graphics Dcb stream from the async-compute Acb stream. The queues share ordered memory
    // effects, but not register files: folding Acb SH writes into graphics state overwrote live
    // vertex user-data bindings before the next Dcb draw (Plucky's first gameplay scene).
    // Origin 3 (SubmitDcbFinal) is no longer produced: that fold was sceAgcCbBranch's (#4540).
    gpu::prosper_gpu_set_fold_origin(async_compute ? 2 : 1);
    // What is queued now belongs to earlier work. One call can run pieces of several queues, whose
    // packets are numbered apart, and the fold reads registers and jump targets from guest memory.
    prosper_gpu_drain_renderer_writes();
    // #312: flush any earlier stream paused on a WAIT_REG_MEM — this submit may be its producer.
    gpu::flush_deferred_streams();
    state.begin_submit();
    state.capture_dma_data_records = gpu::begin_gpu_timeline_submit(g_submit_count + 1);
    std::vector<size_t> consumed(buffer_count);
    size_t applied;
    {
        gpu::WaitTraceSubmitScope trace({static_cast<uint8_t>(async_compute ? 2 : 1), async_compute,
                                         static_cast<uint32_t>(queue_id), true,
                                         g_submit_count + 1});
        state.wait_pause =
            gpu::wait_defer_model_enabled() || !gpu::submit_parking_enabled() ? nullptr : &pause;
        applied = gpu::run_command_buffers(buffers, buffer_count, state, consumed.data());
        state.wait_pause = nullptr;
    }
    g_submit_count++;
    size_t total_dwords = 0;
    for (size_t i = 0; i < buffer_count; ++i) {
        total_dwords += buffers[i].dwords;
        report_short_fold(who, g_submit_count, buffers[i].data,
                          explicit_lengths ? static_cast<uint32_t>(buffers[i].dwords) : 0,
                          consumed[i]);
    }
    // The existing order diagnostic records an entry pointer/length. For a batch that is its
    // first segment; the batch log below reports the complete count, without truncating a sum.
    const auto& first = buffers[0];
    if (call_stamp)
        report_submit_order(who, *call_stamp, g_submit_count, first.data,
                            explicit_lengths ? static_cast<uint32_t>(first.dwords) : 0,
                            state.draws.size());
    gpu::diagnose_compute_dispatches(state, g_submit_count);
    static unsigned draw_submits2 = 0;
    execute_submit_work(state, g_submit_count, draw_submits2, stream, pause.wait.has_value());
    gpu::diagnose_resource_provenance(state, g_submit_count);
    // #312 EOP visibility contract: the pulse fires immediately only when no gated writes are
    // pending; otherwise it is OWED and delivered when the tail drains (the guest's completion
    // scan must never observe a half-retired frame — see command_processor.cpp). The flip and the
    // pipe-drain writes still flow, and the watchdog + timeout bound the delay, so the pacer
    // stays alive (the naive always-pulse variant let the scan free live labels; the naive
    // never-pulse variant starved the pacer — both measured).
    gpu::flush_deferred_streams();
    stream.rejected |= state.dma_execution_rejected;
    if (!pause.wait) gpu::submit_completion_pulse(stream.rejected);
    // Watchdog keys off PENDING streams, not just this fold: streams can outlive their fold (and
    // the Jump-recursion flag reset once hid a deferring fold entirely — the wedge class).
    if (gpu::deferred_pending()) start_defer_watchdog();
    poolshift_window_probe(g_submit_count);
    mb3_poison_probe(g_submit_count);
    if (getenv("PROSPER_GFXLOG")) {
        if (buffer_count == 1)
            fprintf(stderr, "[agc] %s #%llu: %u dwords (walk=%u) -> %zu packets applied (draws: %zu, dispatches: %llu)\n",
                    who, (unsigned long long)g_submit_count,
                    explicit_lengths ? static_cast<uint32_t>(first.dwords) : 0,
                    static_cast<uint32_t>(first.dwords), applied,
                    state.draws.size(), (unsigned long long)state.dispatch_count);
        else
            fprintf(stderr, "[agc] %s #%llu: %zu buffers, %zu dwords -> %zu packets applied (draws: %zu, dispatches: %llu)\n",
                    who, (unsigned long long)g_submit_count, buffer_count, total_dwords, applied,
                    state.draws.size(), (unsigned long long)state.dispatch_count);
    }
    progress_heartbeat(state.draws.size(), g_submit_count,
                       (uint64_t)state.dispatch_count);
}

namespace {
// The stamp of the call that is submitting now; a resumed submission has none of its own.
std::optional<SubmitCallStamp> g_submitting_call;

gpu::SubmitScheduler& submit_scheduler() {
    static gpu::SubmitScheduler scheduler(
        [](gpu::SubmitStream& stream, gpu::WaitPause& pause) {
            run_submit_piece(stream, pause, std::exchange(g_submitting_call, std::nullopt));
        },
        gpu::parked_wait_satisfied);
    return scheduler;
}

// Excludes the time the host spends executing: no other submission can arrive during it.
uint64_t submit_progress_ms() {
    return prosper::host_gpu_progress_ns() / 1000000ull;
}

// Called with g_agc_state_mu held. True when a parked submission ran.
bool poll_parked_submits() {
    auto& scheduler = submit_scheduler();
    if (!scheduler.parked()) return false;
    const uint64_t before = g_submit_count;
    host::with_host_work_stack([&] {
        scheduler.poll(submit_progress_ms());
        return true;
    });
    g_submits_parked.store(scheduler.parked(), std::memory_order_release);
    return g_submit_count != before;
}
}   // namespace

static uint64_t submit_dcb_buffers_here(const gpu::CommandBuffer* buffers, size_t buffer_count,
                                        const char* who, uint64_t queue_id, bool explicit_lengths,
                                        bool require_complete_pm4) {
    FoldLedgerScope ledger(who);   // #1226 (arc7): entry stamp BEFORE the lock, like call_stamp
    const SubmitCallStamp call_stamp = stamp_submit_call();   // BEFORE the lock: see the note above
    // unique_lock rather than lock_guard only so the SUBMIT_STALL_OUTSIDE discriminator can release
    // the mutex before its sleep; with that lever off the scope and the hold are exactly a
    // lock_guard's (acquired here, released at return).
    std::unique_lock<std::mutex> lk(
        g_agc_state_mu);   // serialize with the other submit entry (#278)
    ledger.locked();
    if (require_complete_pm4) {
        // Validate every segment before shared state changes, under the same lock as folding (the
        // decoder also owns diagnostic counters). This does not establish partial acceptance.
        for (size_t i = 0; i < buffer_count; ++i) {
            std::vector<gpu::Pm4Command> commands;
            const size_t decoded = gpu::decode_pm4(buffers[i].data, buffers[i].dwords, commands);
            if (decoded != buffers[i].dwords) {
                report_undecoded_packet(buffers[i], decoded);
                unsupported_multi_dcb("incomplete PM4 decode", buffer_count, i);
            }
            for (const auto& command : commands)
                // CbNop emits IT_NOP/r=0 data padding. The legacy decoder labels it Unknown,
                // but skipping its payload is the builder's established no-op behavior.
                if (command.kind == gpu::Pm4Command::Kind::Unknown &&
                    !(command.op == gpu::IT_NOP && command.r == 0)) {
                    report_undecoded_packet(
                        buffers[i], static_cast<size_t>(command.payload - 1 - buffers[i].data));
                    unsupported_multi_dcb("unknown PM4 packet", buffer_count, i);
                }
        }
    }
    const bool async_compute = is_async_compute_submit(who);
    g_submitting_call = call_stamp;
    submit_scheduler().submit(
        {.queue = async_compute ? (uint64_t{1} << 32) | static_cast<uint32_t>(queue_id) : 0,
         .rest = {buffers, buffers + buffer_count},
         .entry = who,
         .explicit_lengths = explicit_lengths},
        submit_progress_ms());
    g_submitting_call.reset();
    g_submits_parked.store(submit_scheduler().parked(), std::memory_order_release);
    if (submit_scheduler().parked()) start_defer_watchdog();
    ledger.work_done();   // #1226 (arc7): everything after this is the diagnostic stall
    submit_stall();
    // #1226 discriminator: same sleep, same thread, mutex released first. Inert unless armed.
    if (submit_stall_outside()) { lk.unlock(); submit_stall_sleep(); }
    return 0;
}

// Executing a submission needs far more stack than the guest thread making it may have.
static uint64_t submit_dcb_buffers(const gpu::CommandBuffer* buffers, size_t buffer_count,
                                   const char* who, uint64_t queue_id = 0,
                                   bool explicit_lengths = true,
                                   bool require_complete_pm4 = false) {
    return host::with_host_work_stack([&] {
        return submit_dcb_buffers_here(buffers, buffer_count, who, queue_id, explicit_lengths,
                                       require_complete_pm4);
    });
}

static uint64_t submit_dcb_stream(const uint32_t* addr, uint32_t dw_num, const char* who,
                                  uint64_t queue_id = 0) {
    if (!addr) return 0;
    constexpr uint32_t kUnknownCap = 0x80000; // Preserve the existing unknown-length single-stream walk.
    const gpu::CommandBuffer buffer{addr, dw_num ? dw_num : kUnknownCap};
    return submit_dcb_buffers(&buffer, 1, who, queue_id, dw_num != 0);
}

// sceAgcCbBranch (NID w1KFAHVqpaU; nid_hash("sceAgcCbBranch") == w1KFAHVqpaU, from the round-trip
// over all 39,158 published pairs in the PS5 3.20 export tables, #2081) and its patch family (#4540).
//
// sceAgcCbBranch is a command-buffer BUILDER, like every other sceAgcCb*/Dcb* entry point: it appends
// one packet to the buffer in `cb` and returns the packet's address. It submits nothing. The firmware
// (libSceAgc.sprx, export at file offset 0x5e80) reserves 14 dwords through the same buffer object
// prosper's AgcDcb models (cursor +0x10, limit +0x18, reserve +0x30, overflow callback +0x20/+0x28),
// writes a type-3 packet with header 0xC00C3F00 (opcode 0x3F, 13 body dwords) and returns its
// address, or 0 when the buffer cannot hold it:
//
//   [1]  mode (a1 & 3) | function (a2 & 7) << 8
//   [2]  compare address low (a3, low 3 bits cleared)       [3]  compare address high
//   [4]  mask low (a4)                                       [5]  mask high
//   [6]  reference low (a5)                                  [7]  reference high
//   [8]  then-target address low (a7, low 2 bits cleared)    [9]  then-target address high
//   [10] then-target dwords (a8 & 0xfffff) | (a6 & 3) << 28
//   [11] else-target address low (a10, low 2 bits cleared)   [12] else-target address high
//   [13] else-target dwords (a11 & 0xfffff) | (a9 & 3) << 28
//
// The branch therefore runs when the command processor REACHES the packet inside the buffer that
// carries it -- after every bind and user-data write recorded before it. prosper used to fold the
// then-target at the moment the guest recorded the branch, against whatever pipeline happened to be
// bound by the last fold. That paired the target's opening draws with the wrong program (Kena,
// PPSA01802: 0 of 19 sampled draws matched the program actually used, while their user data matched
// the next bind of the same shape), which the recompiler then refused as unresolved descriptors.
// It also wrote no packet, so the carrying buffer reached SubmitDcb without its tail branch.
// Measured on Kena: 61 of the first 64 recorded branches are the last packet of a buffer the guest
// later submits through sceAgcDriverSubmitDcb, so emitting the packet hands the target to the
// command processor in guest order. The #232 dependency (DOLL's final-buffer EOP fences) is served
// the same way: the fences run when the carrying buffer is folded. CONFIDENCE: HIGH on the packet
// layout and size (read from the firmware stores); MED on the condition encoding (see
// pm4_decode.hpp CondIndirectBuffer).
// The writer runs in the host convention. Null targets: the firmware writes 0 to a target's
// dwords/flags word when that target's address is 0, so an absent target carries no stale size
// (`test %r15` at 0x5e9f on a7 and `test %r10` at 0x5ec7 on a10 select a zeroed word).
__attribute__((noinline)) static uint64_t cb_branch_write(uint64_t a0, uint64_t a1, uint64_t a2,
                                                          uint64_t a3, uint64_t a4, uint64_t a5,
                                                          uint64_t a6, uint64_t a7, uint64_t a8,
                                                          uint64_t a9, uint64_t a10,
                                                          uint64_t a11) noexcept {
    uint32_t* cmd;
    if (!begin_packet(a0, kDwCbBranch, IT_INDIRECT_BUFFER, 0, &cmd)) return 0;
    cmd[1] = (uint32_t)(a1 & 3u) | ((uint32_t)(a2 & 7u) << 8);
    cmd[2] = (uint32_t)(a3 & 0xfffffff8u);
    cmd[3] = (uint32_t)(a3 >> 32);
    cmd[4] = (uint32_t)a4;
    cmd[5] = (uint32_t)(a4 >> 32);
    cmd[6] = (uint32_t)a5;
    cmd[7] = (uint32_t)(a5 >> 32);
    cmd[8] = (uint32_t)(a7 & 0xfffffffcu);
    cmd[9] = (uint32_t)(a7 >> 32);
    cmd[10] = a7 ? (uint32_t)(a8 & 0xfffffu) | ((uint32_t)(a6 & 3u) << 28) : 0u;
    cmd[11] = (uint32_t)(a10 & 0xfffffffcu);
    cmd[12] = (uint32_t)(a10 >> 32);
    cmd[13] = a10 ? (uint32_t)(a11 & 0xfffffu) | ((uint32_t)(a9 & 3u) << 28) : 0u;
    // Reached by a bare tail-jump on Windows (below), so the import stub's pending-guest-exception
    // checkpoint does not run; make the poll here, as the libc guest-ABI handlers do.
    dispatch_pending_guest_exception();
    return (uint64_t)(uintptr_t)cmd;
}
// sceAgcCbBranch takes TWELVE arguments. The Windows converting bridge forwards only ten
// (kLegacyForwardedArgs), and a declared integer-only signature is placed by that same prologue, so
// the entry is compiled in the guest's convention (PROSPER_GUEST_ABI) and registered with
// Hle::register_guest_abi: the stub is a bare tail-jump and a6..a11 are read from the guest's own
// stack. Per PROSPER_GUEST_ABI's rule this frame owns nothing and only forwards to the writer.
static PROSPER_GUEST_ABI uint64_t agc_cb_branch(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,
                                                uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7,
                                                uint64_t a8, uint64_t a9, uint64_t a10,
                                                uint64_t a11) {
    return cb_branch_write(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11);
}
constexpr uint32_t kCbBranchBytes = kDwCbBranch * 4u;   // firmware GetSize: mov $0x38,%eax
HLE(agc_cb_branch_get_size) {
    (void)a0;
    return kCbBranchBytes;
}
// The three patchers rewrite one field of an already-built branch in place. Each first checks that
// the packet's opcode byte is 0x3F and otherwise returns 0x8a6c000c without writing (firmware file
// offsets 0xf040 / 0xeea0 / 0xef00). Bits the firmware preserves are preserved here.
static bool cb_branch_patchable(uint64_t pkt, const char* who) {
    if (!pkt || !patch_target_writable(pkt, kCbBranchBytes, who)) return false;
    return ((*(const uint32_t*)(uintptr_t)pkt >> 8) & 0xffu) == IT_INDIRECT_BUFFER;
}
HLE(agc_branch_patch_set_compare_address) {   // (packet, address)
    if (!cb_branch_patchable(a0, "BranchPatchSetCompareAddress")) return kAgcErrInvalidPacket;
    auto* cmd = (uint32_t*)(uintptr_t)a0;
    cmd[2] = (cmd[2] & 7u) | (uint32_t)(a1 & 0xfffffff8u);
    cmd[3] = (uint32_t)(a1 >> 32);
    return 0;
}
HLE(agc_branch_patch_set_then_target) {   // (packet, address, dwords)
    if (!cb_branch_patchable(a0, "BranchPatchSetThenTarget")) return kAgcErrInvalidPacket;
    auto* cmd = (uint32_t*)(uintptr_t)a0;
    cmd[8] = (cmd[8] & 3u) | (uint32_t)(a1 & 0xfffffffcu);
    cmd[9] = (uint32_t)(a1 >> 32);
    cmd[10] = (cmd[10] & 0xfff00000u) | (uint32_t)(a2 & 0xfffffu);
    return 0;
}
HLE(agc_branch_patch_set_else_target) {   // (packet, address, dwords)
    if (!cb_branch_patchable(a0, "BranchPatchSetElseTarget")) return kAgcErrInvalidPacket;
    auto* cmd = (uint32_t*)(uintptr_t)a0;
    cmd[11] = (cmd[11] & 3u) | (uint32_t)(a1 & 0xfffffffcu);
    cmd[12] = (uint32_t)(a1 >> 32);
    cmd[13] = (cmd[13] & 0xfff00000u) | (uint32_t)(a2 & 0xfffffu);
    return 0;
}

HLE(agc_driver_submit_dcb) {  // (const Packet* packet)
    // Paired with this NID's generated post-handler return hook, including invalid calls.
    prosper_gpu_submit_scope_begin();
    struct Packet { uint32_t* addr; uint32_t dw_num; uint8_t pad[4]; };
    const auto* p = (const Packet*)(uintptr_t)a0;
    if (!p || !p->addr || !p->dw_num) return kAgcErrInvalidArg;
    const gpu::CommandBuffer buffer{p->addr, p->dw_num};
    const uint64_t result = submit_dcb_buffers(&buffer, 1, "SubmitDcb");
    if (getenv("PROSPER_GFXLOG")) {
        // Dump each packet's kind + first payload dwords so we can see whether the game embeds a
        // completion-label write (WriteData/ReleaseMem/EventWrite) or a GPU-side wait in the stream.
        std::vector<gpu::Pm4Command> ops; gpu::decode_pm4(p->addr, p->dw_num, ops);
        auto kind_name = [](gpu::Pm4Command::Kind kind) {
            using K = gpu::Pm4Command::Kind;
            switch (kind) {
                case K::DrawReset:       return "DrawReset";
                case K::WaitFlipDone:    return "WaitFlipDone";
                case K::PushMarker:      return "PushMarker";
                case K::PopMarker:       return "PopMarker";
                case K::SetRegDirect:    return "SetRegDirect";
                case K::SetRegsIndirect: return "SetRegsIndirect";
                case K::SetIndexType:    return "SetIndexType";
                case K::SetNumInstances: return "SetNumInstances";
                case K::DrawIndex:       return "DrawIndex";
                case K::DrawIndexAuto:   return "DrawIndexAuto";
                case K::EventWrite:      return "EventWrite";
                case K::AcquireMem:      return "AcquireMem";
                case K::WriteData:       return "WriteData";
                case K::WaitRegMem:      return "WaitRegMem";
                case K::Flip:            return "Flip";
                case K::ReleaseMem:      return "ReleaseMem";
                case K::DispatchDirect:  return "DispatchDirect";
                case K::SetIndexBase:    return "SetIndexBase";
                case K::SetIndexCount:   return "SetIndexCount";
                case K::DrawIndexOffset: return "DrawIndexOffset";
                case K::Jump:            return "Jump";
                case K::CondIndirectBuffer: return "CondIndirectBuffer";
                case K::SetPredication:  return "SetPredication";
                case K::SetBaseIndirectArgs: return "SetBaseIndirectArgs";
                case K::StallCommandBufferParser: return "StallCommandBufferParser";
                case K::DrawIndexIndirect: return "DrawIndexIndirect";
                case K::DrawIndirect:     return "DrawIndirect";
                case K::DispatchIndirect: return "DispatchIndirect";
                case K::DmaData:         return "DmaData";
                case K::Unknown:         return "Unknown";
            }
            return "?";
        };
        for (auto& c : ops) {
            fprintf(stderr, "[agc]   pkt op=0x%02x r=0x%02x len=%u kind=%s pl0=0x%08x pl1=0x%08x pl2=0x%08x\n",
                    c.op, c.r, c.len, kind_name(c.kind),
                    c.len > 1 ? c.payload[0] : 0, c.len > 2 ? c.payload[1] : 0, c.len > 3 ? c.payload[2] : 0);
        }
    }
    return result;
}

// Async-compute submissions use the same AgcDriver::Packet layout as DCB submissions. The command
// processor already retains dispatches and orders their ReleaseMem/WaitRegMem side effects, so fold
// ACB streams through the same serialized queue model. Keeping a named wrapper makes the queue type
// visible in diagnostics and leaves room for independent hardware queue state later.
HLE(agc_driver_submit_acb) {  // sceAgcDriverSubmitAcb(queue, const AcbPacket*, ...)
    // Paired with this NID's generated post-handler return hook, including invalid calls.
    prosper_gpu_submit_scope_begin();
    auto reject = [&](const char* reason, uint64_t stream = 0, uint64_t count = 0,
                      uint32_t header = 0) -> uint64_t {
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1) < 16)
            fprintf(stderr,
                    "[agc] SubmitAcb reject=%s args=[0x%llx,0x%llx,0x%llx,0x%llx,0x%llx,0x%llx] "
                    "stream=0x%llx count=0x%llx header=0x%08x\n",
                    reason, (unsigned long long)a0, (unsigned long long)a1,
                    (unsigned long long)a2, (unsigned long long)a3,
                    (unsigned long long)a4, (unsigned long long)a5,
                    (unsigned long long)stream, (unsigned long long)count, header);
        return kAgcErrInvalidArg;
    };
    if (getenv("PROSPER_GFXLOG")) {
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1) < 16) {
            uint64_t words[8]{};
            bool readable = a1 >= 0x10000 && gpu::guest_readable(a1, sizeof words);
            if (readable) memcpy(words, (const void*)(uintptr_t)a1, sizeof words);
            fprintf(stderr, "[agc] SubmitAcb args=[0x%llx,0x%llx,0x%llx,0x%llx,0x%llx,0x%llx] a1mem=%s "
                    "[%llx %llx %llx %llx %llx %llx %llx %llx]\n",
                    (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2,
                    (unsigned long long)a3, (unsigned long long)a4, (unsigned long long)a5,
                    readable ? "yes" : "no", (unsigned long long)words[0],
                    (unsigned long long)words[1], (unsigned long long)words[2],
                    (unsigned long long)words[3], (unsigned long long)words[4],
                    (unsigned long long)words[5], (unsigned long long)words[6],
                    (unsigned long long)words[7]);
        }
    }
    // Live submissions share a 16-byte record: {stream address, uint32 dword_count, uint32 flags}.
    // Astro Bot left FLAGS zero, which made the last two fields look like one qword count; Plucky sets
    // FLAGS=1 and exposed that accidental interpretation as count 0x10000000088 instead of 0x88.
    // Read the fields at their architectural widths, then validate the stream and optional count mirror.
    if (!a1 || !gpu::guest_readable(a1, 16)) return reject("record-unreadable");
    uint64_t stream = 0;
    uint32_t count32 = 0, submit_flags = 0;
    memcpy(&stream, (const void*)(uintptr_t)a1, 8);
    memcpy(&count32, (const void*)(uintptr_t)(a1 + 8), 4);
    memcpy(&submit_flags, (const void*)(uintptr_t)(a1 + 12), 4);
    (void)submit_flags; // retained for the validated ABI layout; no observed flag changes fold semantics
    const uint64_t count64 = count32;
    if (!stream || count64 == 0 || count64 > 0x400000ull)
        return reject("record-fields", stream, count64);
    // The count mirror slot differs by adapter: Astro Bot uses a3; ArcRunner and Plucky use a2 while
    // a3 mirrors the queue id. Both non-zero register values disagreeing with the record is invalid.
    if (a2 && a3 && a2 != count64 && a3 != count64)
        return reject("count-mirror", stream, count64);
    // The decoder consumes every advertised dword.  Checking only the header allowed a stream at
    // the end of a readable page to fault as soon as decode crossed into the following guard page.
    const uint64_t stream_bytes = count64 * sizeof(uint32_t);  // bounded above, cannot overflow
    if (!gpu::guest_readable(stream, (size_t)stream_bytes))
        return reject("stream-unreadable", stream, count64);
    uint32_t header = 0; memcpy(&header, (const void*)(uintptr_t)stream, sizeof header);
    if ((header & 0xc0000000u) != 0xc0000000u && header != 0x80000000u &&
        !gpu::is_context_state_word(header))
        return reject("stream-header", stream, count64, header);
    // The queue is a 32-bit argument: the library compares only `edi` (`cmp edi,0x58` at 0x2820
    // and 0x4830, the entries of SubmitAcb and SubmitMultiAcbs in the project's
    // libSceAgcDriver.sprx, sha256 7399b4eb...; build J03912178 has `cmp edi,0x57`), so the
    // upper half of rdi is not part of the queue's identity. Narrowing here keeps both entry
    // points on one compute context for the same hardware queue (#4743); keying on all 64 bits
    // split it when a guest left rdi's upper half dirty.
    return submit_dcb_stream((const uint32_t*)(uintptr_t)stream, count32, "SubmitAcb",
                             static_cast<uint32_t>(a0));
}

// sceAgcDriverSubmitMultiAcbs, libSceAgcDriver (NID HF3YllT3mXU; nid_hash of the name reproduces it).
// Several async-compute streams for ONE queue in a single call:
//
//   (uint32 queue, const uint64_t* streams, const uint32_t* dwords, uint32 count)
//
// Read from the project's copy of the module, testdata/sprx/libSceAgcDriver.sprx (sha256
// 7399b4ebb91e94e200e35a6b319afb54f6e5298b12f97f461c8f65136392ba9b, 136 exports, so a build later than
// the 95-export 3.20 list), not inferred from the DCB sibling. The export is at vaddr 0x4830: it maps
// the queue id in `edi` to a queue object (ids >= 0x58 index the table at 0x1a3e0, ids 0x20..0x57 the
// one at 0x18460, both with a 0x90 stride; ids below 0x20 fall through to object pointer 8) and
// tail-jumps into the worker at 0x4570 with the guest's rsi/rdx/ecx untouched. There is NO queue-id
// range check and no error code for an out-of-table id in this build. The worker
//   * returns 0x8a6d0000 when the count is zero (count loaded at 0x45e3, `test eax,eax; je 0x4752` at
//     0x4603, `mov r14d,0x8a6d0000` at 0x4752). BUILD-DEPENDENT: another build (worker 0x4af0, see
//     kAgcDriverErrEmptyBatch and #4741) returns 0x8a6d0109;
//   * copies streams[i] (`mov rsi,[r12+rdx*8]`, 0x4656) and dwords[i] (`mov edx,[r15+rdx*4]`, 0x465f)
//     into 32-byte descriptors in a 0x1000-byte buffer, at most 0x80 per queue submit
//     (`cmp ebx,0x80` / `cmovae`, 0x4620-0x4633), calls the per-queue submit (`call [rcx+rax+0x60]`,
//     0x4702), advances by 128 and repeats while descriptors remain (0x470a-0x4723), so a count above
//     128 is several submits in guest order;
//   * returns the first non-zero per-chunk result (`test eax,eax; jne 0x475a`, 0x4706), else 0.
// The worker validates nothing about a descriptor: it neither checks the arrays nor the streams they
// name. sceAgcDriverSubmitMultiDcbs (export 0x47c0, graphics queue object 0x1a8b8) enters the same
// worker, so in this build its empty-batch answer is 0x8a6d0000 too.
//
// Black Flag Resynced calls this at boot. It was unregistered, so the dispatcher answered 0 and the
// guest's async-compute work was never folded: the queue's register context and its dispatches did
// not exist. CONFIDENCE: HIGH for the argument layout, the 128-descriptor chunking and stopping at the
// first failure (the same in both builds read). CONFIDENCE: MED for the empty-batch code, which
// differs between builds. Queue ids here are driver handles, as for SubmitAcb. CONFIDENCE: LOW for a
// zero-length descriptor: the worker hands it to the per-queue submit unchanged and what that returns
// is not read; it is skipped as in SubmitMultiDcbs, where a title was seen to send them and carry on.
//
// prosper's own policy, NOT a firmware contract: unreadable descriptor arrays, and an unaligned,
// oversized or unreadable stream, are refused with 0x8a6c000a (an Agc library code the firmware worker
// never produces; it would fault instead). Each chunk is validated in full before it is folded, so a
// refused descriptor drops the whole chunk it sits in, including the valid descriptors before it, while
// earlier chunks have already been folded. That keeps every fold all-or-nothing per chunk, which is
// how the firmware hands a chunk to the queue.
HLE(agc_driver_submit_multi_acbs) {
    prosper_gpu_submit_scope_begin();
    const uint64_t queue = static_cast<uint32_t>(a0);
    const uint32_t count = static_cast<uint32_t>(a3);
    auto reject = [&](const char* reason, uint32_t index = 0) -> uint64_t {
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1) < 16)
            fprintf(stderr, "[agc] SubmitMultiAcbs reject=%s queue=%llu count=%u index=%u\n",
                    reason, (unsigned long long)queue, count, index);
        return kAgcErrInvalidArg;
    };
    if (!count) return kAgcDriverErrEmptyBatch;
    // guest_readable has a uint32 byte extent: refuse unrepresentable arrays before narrowing.
    if (count > UINT32_MAX / sizeof(uint64_t)) return reject("count-extent");
    if (!gpu::guest_readable(a1, count * static_cast<uint32_t>(sizeof(uint64_t))) ||
        !gpu::guest_readable(a2, count * static_cast<uint32_t>(sizeof(uint32_t))))
        return reject("descriptor-arrays-unreadable");
    constexpr uint32_t kChunk = 0x80;   // firmware: at most 128 descriptors per queue submit
    for (uint32_t base = 0; base < count; base += kChunk) {
        const uint32_t n = std::min(kChunk, count - base);
        std::vector<gpu::CommandBuffer> buffers;
        buffers.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t idx = base + i;
            uint64_t stream = 0;
            uint32_t words = 0;
            // Snapshot the descriptor before executing it, as the firmware does; memcpy accepts
            // unaligned arrays.
            memcpy(&stream, (const void*)(uintptr_t)(a1 + uint64_t(idx) * sizeof(stream)),
                   sizeof(stream));
            memcpy(&words, (const void*)(uintptr_t)(a2 + uint64_t(idx) * sizeof(words)),
                   sizeof(words));
            if (!words) continue;   // nothing to execute (CONFIDENCE: LOW, see above)
            if (words > UINT32_MAX / sizeof(uint32_t)) return reject("stream-extent", idx);
            if (stream % alignof(uint32_t)) return reject("stream-unaligned", idx);
            if (!gpu::guest_readable(stream, words * static_cast<uint32_t>(sizeof(uint32_t))))
                return reject("stream-unreadable", idx);
            buffers.push_back({(const uint32_t*)(uintptr_t)stream, words});
        }
        if (buffers.empty()) continue;
        // The firmware returns the first non-zero chunk result. prosper's per-chunk fold cannot
        // produce one: submit_dcb_buffers returns 0 on every path and its only failure mode is
        // abort(). So the stop-at-first-failure that is reachable here is the descriptor refusal
        // above, which returns before any later chunk is folded.
        (void)submit_dcb_buffers(buffers.data(), buffers.size(), "SubmitMultiAcbs", queue,
                                 /* explicit_lengths */ true, /* require_complete_pm4 */ false);
    }
    return 0;
}

// sceAgcDriverSubmitMultiDcbs, libSceAgcDriver (primary firmware name/NID metadata).
// CONFIDENCE: HIGH for pointer-array/u32 DWORD-length-array/u32 count: caller construction plus an
// actual import witness (count 1, 1484 DWORDs). Full arity/additional argument semantics are unproved.
// CONFIDENCE: MED for a generic ordered batch on the existing graphics queue. We retain prosper's
// established execute/visibility/completion policy once for the batch; this is not evidence of a
// Sony completion or return-code contract. Invalid and partial acceptance semantics are unproved,
// so unsupported input is fatal and explicit rather than a guessed SCE error or fake success.
// The one exception is count == 0 (#4741): this call enters the same submit worker as
// sceAgcDriverSubmitMultiAcbs. That worker takes its lock first (0x45a4), then tests the count
// (0x4603) and returns the empty-batch code before it reads either array; a failed lock returns the
// same 0x8a6d0000 (0x474b). So that answer is read from the library and not guessed. See the
// MultiAcbs comment above for the two builds and their different constants. CONFIDENCE: MED
// (build-dependent constant).
HLE(agc_driver_submit_multi_dcbs) {
    prosper_gpu_submit_scope_begin();
    const uint32_t count = static_cast<uint32_t>(a2);
    if (!count) return kAgcDriverErrEmptyBatch;
    // guest_readable has a uint32 byte extent. Refuse unrepresentable ranges before narrowing;
    // these are host implementation bounds, not asserted Sony array/stream limits.
    if (count > UINT32_MAX / sizeof(uint64_t)) unsupported_multi_dcb("array extent", count);
    if (!gpu::guest_readable(a0, count * static_cast<uint32_t>(sizeof(uint64_t))) ||
        !gpu::guest_readable(a1, count * static_cast<uint32_t>(sizeof(uint32_t))))
        unsupported_multi_dcb("unreadable descriptor arrays", count);
    std::vector<gpu::CommandBuffer> buffers;
    buffers.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t stream = 0;
        uint32_t words = 0;
        // Snapshot both arrays before executing any work; memcpy also accepts unaligned arrays.
        memcpy(&stream, (const void*)(uintptr_t)(a0 + uint64_t(i) * sizeof(stream)), sizeof(stream));
        memcpy(&words, (const void*)(uintptr_t)(a1 + uint64_t(i) * sizeof(words)), sizeof(words));
        // A zero-length segment carries no packets, so there is nothing to execute: skip it. Black
        // Flag Resynced submits 27 segments in one call and leaves some of them empty (segment 14,
        // stream 0x407ff6c000, zero dwords); treating that as fatal ended the title right after its
        // first real frame setup. Only an unrepresentable length remains unsupported.
        if (!words) continue;
        if (words > UINT32_MAX / sizeof(uint32_t))
            unsupported_multi_dcb("stream extent", count, i);
        if (stream % alignof(uint32_t)) unsupported_multi_dcb("unaligned command stream", count, i);
        if (!gpu::guest_readable(stream, words * static_cast<uint32_t>(sizeof(uint32_t))))
            unsupported_multi_dcb("unreadable command stream", count, i);
        buffers.push_back({(const uint32_t*)(uintptr_t)stream, words});
    }
    // Only the MIXED case is evidenced (an empty segment beside real ones). A batch with no
    // non-empty segment at all has never been observed, and returning 0 would also skip the submit
    // count and completion pulse a guest may wait on, so it stays unsupported until a title shows
    // it. CONFIDENCE: MED.
    if (buffers.empty()) unsupported_multi_dcb("every segment is empty", count, 0);
    return submit_dcb_buffers(buffers.data(), buffers.size(), "SubmitMultiDcbs", 0, true,
                              /* require_complete_pm4 */ true);
}

// --- Indirect-register patch helpers: modify a packet returned by a Set*RegsIndirect call.
// cmd = a0 (that returned pointer). Old stub returned 0 for Set*RegsIndirect -> these wrote to null. -
//
// Both of these take a caller-supplied pointer and STORE through it, and both used to do so behind
// nothing but a null check (#1650). Two things follow from what the pointer actually is:
//
//   * The packet layout they patch (cmd[1] = count, cmd[2..3] = array vaddr, header
//     PM4(4, IT_NOP, R_{CX,SH,UC}_REGS_INDIRECT)) is PROSPER'S OWN. The guest can only have obtained
//     a legitimate `cmd` as the return value of this file's Set*RegsIndirect builder, so a genuine
//     target always carries that header and always sits in a ring we built into. Anything else is a
//     wrapped, aliased or stale builder pointer, and writing to it corrupts unrelated
//     command-buffer or heap memory silently — 64 bits of it, at a distance, with no log.
//   * Which of the three register classes the guest called is only knowable from the NID, not from
//     the arguments, so the class check needs per-class handlers. That is why these are split the
//     way #1637 split PatchSetNumRegisters rather than left as one shared handler.
//
// So: probe for writability (through the ring registry, so no syscall on the per-draw path), then
// verify the packet's own header sub-op, then write. Both refusals are logged on a per-call-site
// budget. CONFIDENCE: HIGH — the packet layout, the builder and the patcher are all prosper's.
static uint64_t patch_set_address(uint64_t cmd_addr, uint64_t regs, uint32_t want_r,
                                  const char* who) {
    auto* cmd = (uint32_t*)(uintptr_t)cmd_addr; if (!cmd) return 0;
    if (!patch_target_writable(cmd_addr, kDwSetRegsIndirect * sizeof(uint32_t), who)) return 0;
    // Report before the early return, and report the refusal too: an investigation into a register
    // array that points at the wrong place most wants the case where the patch did not land.
    static const bool regbloat = getenv("PROSPER_REGBLOAT") != nullptr;
    const bool ok = patch_check(cmd, want_r, who);
    if (regbloat) {
        static std::atomic<int> n{0};
        if (n.fetch_add(1) < 96)
            fprintf(stderr, "[regbloat-patch] set_address cmd=%p hdr=0x%08x old=0x%x%08x new=0x%llx num=%u%s\n",
                    (void*)cmd, cmd[0], cmd[3], cmd[2], (unsigned long long)regs, cmd[1],
                    ok ? "" : " REFUSED");
    }
    if (!ok) return 0;
    cmd[2] = (uint32_t)(regs & 0xffffffffu); cmd[3] = (uint32_t)(regs >> 32u);
    return 0;
}
static uint64_t patch_add_registers(uint64_t cmd_addr, uint64_t num, uint32_t want_r,
                                    const char* who) {
    auto* cmd = (uint32_t*)(uintptr_t)cmd_addr; if (!cmd) return 0;
    if (!patch_target_writable(cmd_addr, kDwSetRegsIndirect * sizeof(uint32_t), who)) return 0;
    static const bool regbloat = getenv("PROSPER_REGBLOAT") != nullptr;
    const bool ok = patch_check(cmd, want_r, who);
    if (regbloat) {
        static std::atomic<int> n{0};
        if (n.fetch_add(1) < 96)
            fprintf(stderr, "[regbloat-patch] add_registers cmd=%p hdr=0x%08x old_num=%u add=%u%s\n",
                    (void*)cmd, cmd[0], cmd[1], (uint32_t)num, ok ? "" : " REFUSED");
    }
    if (!ok) return 0;
    cmd[1] += (uint32_t)num;
    return 0;
}
HLE(agc_patch_set_address_cx) {  // (cmd, regs): cmd[2..3] = regs vaddr
    return patch_set_address(a0, a1, R_CX_REGS_INDIRECT, "SetCxRegIndirectPatchSetAddress");
}
HLE(agc_patch_set_address_sh) {
    return patch_set_address(a0, a1, R_SH_REGS_INDIRECT, "SetShRegIndirectPatchSetAddress");
}
HLE(agc_patch_set_address_uc) {
    return patch_set_address(a0, a1, R_UC_REGS_INDIRECT, "SetUcRegIndirectPatchSetAddress");
}
HLE(agc_patch_add_registers_cx) {  // (cmd, num_regs): cmd[1] += num_regs
    return patch_add_registers(a0, a1, R_CX_REGS_INDIRECT, "SetCxRegIndirectPatchAddRegisters");
}
HLE(agc_patch_add_registers_sh) {
    return patch_add_registers(a0, a1, R_SH_REGS_INDIRECT, "SetShRegIndirectPatchAddRegisters");
}
HLE(agc_patch_add_registers_uc) {
    return patch_add_registers(a0, a1, R_UC_REGS_INDIRECT, "SetUcRegIndirectPatchAddRegisters");
}

// sceAgcSet{Cx,Sh,Uc}RegIndirectPatchSetNumRegisters — SET, not accumulate, the register count of a
// packet returned by the matching Set*RegistersIndirect call.
//
// The record-then-patch idiom reserves the packet BEFORE the register array is known: the builder
// emits Set*RegistersIndirect(dcb, <placeholder>, <placeholder count>), fills the array as the
// draw's state is assembled, then patches in the final address and count. `PatchAddRegisters`
// accumulates while the array grows; `PatchSetNumRegisters` writes the final count outright and is
// the only member of the family that can LOWER one — so it is the only way an over-counted packet
// can be corrected, and no amount of AddRegisters can substitute for it.
//
// All three were unregistered, so they took the unimplemented-import path (dispatch.cpp
// prosper_on_unimpl: log once, return 0) and the packet kept its RECORD-TIME count. The failure that
// leaves is silent in both directions: a packet reserved with count 0 applies NOTHING (the
// SetRegsIndirect arm of GpuState::apply returns early on num_regs == 0), so a whole register write
// disappears from the decoded stream; a packet whose count the guest lowered keeps its high-water
// count and folds whatever follows the real registers in as further register writes.
//
// Every UE4 title dumped here imports these NIDs, but no title measured so far CALLS them (a
// 460 s Nikoderiko/PPSA23760 boot through gameplay logs no unimplemented hit for nCUgItdN2ms), so
// this is a gap fill against a real ABI, not a fix for any diagnosed defect. In particular it is NOT
// the cause of the stale user-data block in #305 — that was measured to a different mechanism — and
// the register-file bloat of #1264 was separately attributed to stale arena slots. Do not infer a
// causal link to either from this handler's presence.
//
// The packet layout is the one the Set*RegsIndirect builder emits (cmd[1] = count,
// cmd[2..3] = array vaddr), and the header sub-op is verified first, so a pointer that is not the
// expected packet is refused loudly rather than silently corrupting the stream.
// CONFIDENCE: HIGH on the count-slot semantics (the packet layout is prosper's own, the SET-vs-ADD
// distinction is the name, and the sibling patchers in this family already write these same slots).
// CONFIDENCE: MED that no live title needs it yet — absence of a call in the routes measured is not
// proof of absence across titles, which is exactly why it should be implemented rather than left to
// return 0.
static uint64_t patch_set_num_registers(uint64_t cmd_addr, uint64_t num, uint32_t want_r,
                                        const char* who) {
    auto* cmd = (uint32_t*)(uintptr_t)cmd_addr; if (!cmd) return 0;
    // These NIDs previously reached prosper_on_unimpl and touched nothing, so this is a NEW guest
    // dereference AND a new guest STORE on a path that used to be inert. The probe must therefore be
    // the WRITE predicate: guest_readable would pass a read-only mapping (on Linux/macOS it probes
    // by having the kernel read the byte, and on Windows it explicitly accepts PAGE_READONLY /
    // PAGE_WRITECOPY / PAGE_EXECUTE_READ), and the store below would then fault on a page the probe
    // just called fine — the module's own .text/.rodata are large read-only mappings in this same
    // address space. guest_writable covers the freed/unmapped case as well.
    //
    // Since #1650 that probe is reached through patch_target_writable, which answers from the DCB
    // ring registry first and only calls guest_writable on a miss. The cost caveat that used to sit
    // here — guest_writable is uncached and fopen()s /proc/self/maps on Linux every call — is why
    // the whole family now shares one guard instead of this handler having a private one: the
    // sibling patchers run per draw on Blue Prince, and two different answers to "may I write to
    // this packet?" inside one family is how the #1650 asymmetry arose in the first place. The
    // probed span is the whole 4-dword packet, the only shape this family's builder emits.
    if (!patch_target_writable(cmd_addr, kDwSetRegsIndirect * sizeof(uint32_t), who)) return 0;
    // Report before the early return, and report the refusal too: an investigation into a wrong
    // register count most wants the case where the patch did not land.
    static const bool regbloat = getenv("PROSPER_REGBLOAT") != nullptr;
    const bool ok = patch_check(cmd, want_r, who);
    if (regbloat) {
        static std::atomic<int> n{0};
        if (n.fetch_add(1) < 96)
            fprintf(stderr, "[regbloat-patch] set_num_registers cmd=%p hdr=0x%08x old_num=%u new=%u%s\n",
                    (void*)cmd, cmd[0], cmd[1], (uint32_t)num, ok ? "" : " REFUSED");
    }
    if (!ok) return 0;
    cmd[1] = (uint32_t)num;
    return 0;
}
HLE(agc_patch_set_num_registers_cx) {
    return patch_set_num_registers(a0, a1, R_CX_REGS_INDIRECT, "SetCxRegIndirectPatchSetNumRegisters");
}
HLE(agc_patch_set_num_registers_sh) {
    return patch_set_num_registers(a0, a1, R_SH_REGS_INDIRECT, "SetShRegIndirectPatchSetNumRegisters");
}
HLE(agc_patch_set_num_registers_uc) {
    return patch_set_num_registers(a0, a1, R_UC_REGS_INDIRECT, "SetUcRegIndirectPatchSetNumRegisters");
}

// --- Sync-packet address patch family (issue #213/#222 — the DOLL per-draw fence cluster). ------
//
// RE'd from DOLL's statically-linked AGC fence builder (eboot+0x59a1780, gdb-verified live): the
// guest allocates a LABEL inside a Dcb NOP data packet (sceAgcCbNop + sceAgcGetDataPacketPayload-
// Address), pre-builds WriteData(label:=0) / ReleaseMem(label<-1) / WaitRegMem(label==1) packets
// with NULL placeholder addresses, then patches the label address into each packet through these
// three imports (call order fPS->3KD->0fW; the per-draw burst passes each packet at exactly our
// builders' emitted offsets: WriteData at +0x1c(6dw), ReleaseMem at +0x34(7dw), WaitRegMem at
// +0x50(9dw) after the 7-dword NOP label packet — the offset arithmetic pins which patch targets
// which packet kind). Those offsets are a RECORD OF prosper's builder sizes at the time of the RE,
// not constants the guest computes: the guest patches the pointers the builders returned, so they
// move with the builders. ReleaseMem has been 9 dwords (#750) and is now 8 (#1748) with no effect
// here — measured live on DOLL (PPSA17942) after #1748: 1333/1334/1333 calls to the three patchers
// and ZERO `patch refused`, with the patched header reading 0xc0061060 (IT_NOP, R_RELEASE_MEM,
// len 8). `patch_check` is what makes that safe; keep it. Signature is (cmd, address) — the
// fence-builder disassembly passes exactly
// two args; the varying a2..a4 seen under GFXLOG are deterministic register residue from the PLT
// thunks. Leaving these as no-ops was the RenderThread stall: the GPU-side label writes all
// targeted address 0 (skipped), so the engine's CPU-side poll of the label never completed and
// "GameThread timed out waiting for RenderThread after 120.00 secs" fired. Each patcher verifies
// the packet's own header sub-op before writing — a mismatch means the RE drifted, so it logs
// loudly (once) and refuses to corrupt the stream. CONFIDENCE: HIGH (disassembly + live capture
// + offset arithmetic all agree).
HLE(agc_patch_write_data_addr) {  // fPSCdQxgpSw (cmd, address): WriteData payload [1..2] = address
    auto* cmd = (uint32_t*)(uintptr_t)a0; if (!cmd) return 0;
    if (!patch_target_writable(a0, 4 * sizeof(uint32_t), "WriteDataPatchAddress")) return 0;
    if (!patch_check(cmd, R_WRITE_DATA, "WriteDataPatchAddress")) return 0;
    cmd[2] = (uint32_t)(a1 & 0xffffffffu); cmd[3] = (uint32_t)(a1 >> 32u);
    prosper_fence_journal_record((uint64_t)(uintptr_t)cmd, a1);   // #312: target set post-build
    return 0;
}
HLE(agc_patch_wait_reg_mem_addr) {  // 3KDcnM3lrcU (cmd, address): WaitRegMem payload [0..1] = address
    auto* cmd = (uint32_t*)(uintptr_t)a0; if (!cmd) return 0;
    if (!patch_target_writable(a0, 3 * sizeof(uint32_t), "WaitRegMemPatchAddress")) return 0;
    if (!patch_check(cmd, R_WAIT_MEM_64, "WaitRegMemPatchAddress")) return 0;
    cmd[1] = (uint32_t)(a1 & 0xffffffffu); cmd[2] = (uint32_t)(a1 >> 32u);
    prosper_fence_journal_record((uint64_t)(uintptr_t)cmd, a1);   // #312: target set post-build
    return 0;
}
HLE(agc_patch_release_mem_addr) {  // 0fWWK5uG9rQ (cmd, address): ReleaseMem payload [0..1] = address
    auto* cmd = (uint32_t*)(uintptr_t)a0; if (!cmd) return 0;
    if (!patch_target_writable(a0, 4 * sizeof(uint32_t), "ReleaseMemPatchAddress")) return 0;
    if (!patch_check(cmd, R_RELEASE_MEM, "ReleaseMemPatchAddress")) return 0;
    cmd[1] = (uint32_t)(a1 & 0xffffffffu); cmd[2] = (uint32_t)(a1 >> 32u);
    uint32_t len = ((cmd[0] >> 16) & 0x3fffu) + 2;
    // Re-snapshot the destination for the #312 generation identity. Every packet this can be handed
    // at runtime is one agc_cb_release_mem just built, i.e. 8 dwords, keeping only the high half;
    // the >= 9 arm is defensive tolerance for the historical shape, not a live path (a replayed
    // capture never re-enters the HLE — gpu_replay executes recorded dwords directly).
    // Both tails reach cmd[7]/cmd[8], past the 4-dword header span probed above (#2157).
    if (len >= 9 && patch_target_writable(a0, 9 * sizeof(uint32_t), "ReleaseMemPatchAddress")) {
        uint64_t build_pre = label_build_pre(a1, cmd[3] == 1 ? 4 : 8);
        cmd[7] = (uint32_t)build_pre; cmd[8] = (uint32_t)(build_pre >> 32);
    } else if (len >= 8 && len < 9 &&
               patch_target_writable(a0, 8 * sizeof(uint32_t), "ReleaseMemPatchAddress")) {
        cmd[7] = (uint32_t)(label_build_pre(a1, cmd[3] == 1 ? 4 : 8) >> 32);
    }
    prosper_fence_journal_record((uint64_t)(uintptr_t)cmd, a1);   // #312: target set post-build
    return 0;
}

// sceAgcDriverGetResourceRegistrationMaxNameLength. Dead Cells asks for this before formatting
// every resource name into a dynamic stack buffer. The generic success stub left *out untouched;
// stale stack data became a multi-gigabyte alloca and faulted at eboot+0x172cebd (#539). Its
// registration configuration passes 0xfc as the maximum, matching the driver-visible limit here.
// The error value is inherited from the PS4 resource-registration ABI; PS5 retains the API family.
// CONFIDENCE: HIGH on the pointer/output contract and 0xfc value (live caller + core), MED on error.
HLE(agc_driver_get_resource_registration_max_name_length) {
    if (!a0)
        return (uint64_t)(int64_t)(int32_t)0x80D19013u;
    *(uint32_t*)(uintptr_t)a0 = 0xfcu;
    return 0;
}

// sceAgcDriverQueryResourceRegistrationUserMemoryRequirements. The API returns the opaque backing
// store required by ResourceRegistration::init for the requested resource and owner capacities.
// Prosper keeps the registry on the host and does not consume this guest block, so use a stable,
// conservative layout estimate rather than exposing host implementation details. Most importantly,
// always initialize the size_t output: the former success stub left Dead Cells' stack poison in it,
// intermittently turning this allocation into a multi-gigabyte texture-pool request (#660).
// CONFIDENCE: HIGH on ABI/output/error; MED on opaque record sizes (irrelevant until init consumes it).
HLE(agc_driver_query_resource_registration_user_memory_requirements) {
    if (!a0)
        return (uint64_t)(int64_t)(int32_t)0x80D19005u;

    constexpr uint64_t kHeaderBytes = 0x100;
    constexpr uint64_t kResourceBytes = 0x40;
    constexpr uint64_t kOwnerBytes = 0x20;
    constexpr uint64_t kAlignment = 0x40;
    const uint64_t required = kHeaderBytes + (uint32_t)a1 * kResourceBytes
                            + (uint32_t)a2 * kOwnerBytes;
    *(uint64_t*)(uintptr_t)a0 = (required + kAlignment - 1) & ~(kAlignment - 1);
    return 0;
}

// sceAgcDriverRegisterOwner / RegisterResource publish 32-bit opaque handles through their first
// argument. A Sonic Origins startup trace pins both ABIs: RegisterOwner(out, name, userData, ...),
// followed by RegisterResource(out, type, base, bytes, name, owner). The former generic-success
// tracers left the two adjacent stack outputs untouched. Prosper does not expose Razor resource
// inspection yet, so metadata remains guest-owned; stable non-zero IDs are the observable runtime
// contract needed by callers and by later query APIs. CONFIDENCE: HIGH on args/output width from the
// live PS5 title callsites; MED on invalid-pointer error until the PS5 error enum is published.
namespace {
std::atomic<uint32_t> g_agc_owner_handle{1};
std::atomic<uint32_t> g_agc_resource_handle{1};

uint32_t next_agc_registration_handle(std::atomic<uint32_t>& counter) {
    uint32_t handle = counter.fetch_add(1, std::memory_order_relaxed);
    if (handle == 0) handle = counter.fetch_add(1, std::memory_order_relaxed);
    return handle;
}
}
HLE(agc_driver_register_owner) {
    if (!a0) return (uint64_t)(int64_t)(int32_t)0x80D19005u;
    *(uint32_t*)(uintptr_t)a0 = next_agc_registration_handle(g_agc_owner_handle);
    return 0;
}
HLE(agc_driver_register_resource) {
    if (!a0) return (uint64_t)(int64_t)(int32_t)0x80D19005u;
    *(uint32_t*)(uintptr_t)a0 = next_agc_registration_handle(g_agc_resource_handle);
    return 0;
}

// sceAgcDriverInitResourceRegistration(void* userMemory, size_t userMemoryBytes,
//                                      uint32_t ownerCapacity, ...)
// The one member of the registration family above that was never registered, and the one
// QueryResourceRegistrationUserMemoryRequirements names as the consumer of the block it sizes.
// Darksiders II (PPSA23806) calls it during startup; unregistered, it fell to the dispatcher's 0.
//
// The argument layout is LIVE-CAPTURED (PPSA23806, 2026-09-09) and cross-checked against the Query
// call that sized the block in the SAME run, which is what pins it rather than a guess:
//     Query(resources=100000, owners=96) -> required=0x61b500
//     Init (a0=0x2080000000, a1=0x61b500, a2=0x60, a3=0xffffffffffffffff, ...)
// a1 is exactly Query's answer, so a1 is the block SIZE in bytes; a2 is exactly Query's owner
// count. The resource capacity is not passed -- it is implied by the size, and re-deriving it
// returns the request exactly: (0x61b500 - 0x100 - 96*0x20) / 0x40 = 100000. (An earlier version of
// this comment said 100008 and invented an intermediate 0x61b4c0; 0x100 + 100000*0x40 + 96*0x20 is
// 0x61b500 already, and 0x40-aligned, so no rounding occurs. Corrected in review of #3508.)
//
// HOW MUCH THAT CROSS-CHECK IS WORTH, stated honestly because the first draft overstated it: the
// `required` value came from prosper's OWN Query handler, so the guest passing it back confirms it
// echoes what we told it -- not that a1 is a size according to Sony. What it does establish is that
// a1 carries the byte count prosper handed out and a2 the owner count it was asked with, which is
// what this handler needs in order to validate rather than to lay anything out. The independent
// part of the evidence is the register capture itself, not the arithmetic.
// a3 is an all-ones sentinel, not a count. a4 DIFFERED between two runs of the same route
// (...68e3 vs ...69a3), so it is caller-indeterminate scratch and is deliberately not read -- the
// same trap sceKernelMapFlexibleMemory's a4 carries.
//
// prosper keeps the registry on the HOST: the Query comment above states the guest block is never
// consumed, and RegisterOwner/RegisterResource hand out host-side counter handles. So this call
// validates its inputs and succeeds; it lays nothing out in guest memory, because there is no
// guest-visible layout to honour.
// CONFIDENCE: HIGH on a0/a1/a2 (captured, and cross-checked against Query in the same run).
// CONFIDENCE: LOW on a3 and on the error code, which is inherited from the siblings above.
HLE(agc_driver_init_resource_registration) {
    if (!a0) return (uint64_t)(int64_t)(int32_t)0x80D19005u;
    // A block too small to hold even the header the sizing call accounts for cannot be the block
    // Query described. Nothing stricter is enforced: prosper does not lay the block out, so a
    // tighter bound would reject valid callers on behalf of a layout it does not implement.
    if (a1 < 0x100) return (uint64_t)(int64_t)(int32_t)0x80D19005u;
    return 0;
}

// sceAgcCbDispatch (NID k3GhuSNmBLU) — compute dispatch.
// The authoritative PS5 3.20 export name is sceAgcCbDispatch. Arguments a1-a3 are dispatch
// dimensions and a4 is ShaderDispatchModifier. Modifier.USE_THREAD_DIMENSIONS (bit 5) defines the
// units: Dead Cells passes 0x21 and total thread counts matching its V# records, while Blasphemous 2
// passes 0x1 and UE4 workgroup counts (240x135 groups of 8x8 for a 1920x1080 copy). Preserve the raw
// dimensions here; the executor applies the modifier using the retained local-size registers.
// Kyty's Gen4 GraphicsDispatchDirect is a differently named API and is not an oracle for this Gen5
// builder. DOLL's first real frame issues ~535 of
// these (UE4's compute prologue: GPUScene build, clears, culling) before any graphics draw. Appending
// the packet keeps the stream faithful; the CommandProcessor retains it for ordered submit execution.
// CONFIDENCE: HIGH (PS5 symbol table + live kernels, register state, modifier, and descriptor sizes).
//
// What the three dispatch builders put into COMPUTE_DISPATCH_INITIATOR: five fields of the modifier
// (ORDERED_APPEND_ENBL and _MODE, USE_THREAD_DIMENSIONS, TUNNEL_ENABLE, CS_W32_EN),
// COMPUTE_SHADER_EN and ORDER_MODE. A title may pass 0 (Uncharted does): its dispatches run all the
// same. CONFIDENCE: HIGH (libSceAgc 3.20 masks with 0xa038; a console's own packets,
// agcbuild_*DispatchIndirect_* in tests/data/console_oracle, turn 0x22222222 into 0x2061 and 2
// into 0x41).
static uint32_t dispatch_initiator(uint64_t modifier) {
    return (static_cast<uint32_t>(modifier) & 0xa038u) | 0x41u;
}
HLE(agc_cb_dispatch) {  // (buf, dimension_x, dimension_y, dimension_z, dispatch_modifier)
    uint32_t* cmd; if (!begin_packet(a0, kDwDispatch, IT_NOP, R_DISPATCH_DIRECT, &cmd)) return 0;
    cmd[1] = (uint32_t)a1; cmd[2] = (uint32_t)a2; cmd[3] = (uint32_t)a3;
    cmd[4] = dispatch_initiator(a4);
    cmd[5] = 0;
    return (uint64_t)(uintptr_t)cmd;
}

// Indirect work is built as three ordered commands: select a graphics/compute argument base,
// synchronize the command-buffer parser with prior shader writes, then consume an offset from that
// base. Astro Bot's live callsites pin the ABI as (dcb, shaderType, baseAddress) followed by
// (dcb, byteOffset, modifier); shaderType is 0 for indexed graphics and 1 for compute. Preserve the
// address and offset in semantic packets so the executor can read the arguments only after earlier
// compute dispatches have completed and written them back to guest memory.
HLE(agc_dcb_set_base_indirect_args) {
    if (a1 > 1) return 0;
    uint32_t* cmd; if (!begin_packet(a0, 4, IT_NOP, R_SET_BASE_INDIRECT_ARGS, &cmd)) return 0;
    cmd[1] = static_cast<uint32_t>(a1);
    cmd[2] = static_cast<uint32_t>(a2);
    cmd[3] = static_cast<uint32_t>(a2 >> 32u);
    return reinterpret_cast<uint64_t>(cmd);
}
HLE(agc_dcb_stall_command_buffer_parser) {
    uint32_t* cmd; if (!begin_packet(a0, kDwStallCbParser, IT_NOP, R_STALL_COMMAND_BUFFER_PARSER, &cmd)) return 0;
    cmd[1] = 0;
    return reinterpret_cast<uint64_t>(cmd);
}
HLE(agc_dcb_draw_index_indirect) {
    uint32_t* cmd;
    if (!begin_console_sized(a0, 4, kDwDrawIndexIndirect, IT_NOP, R_DRAW_INDEX_INDIRECT, &cmd))
        return 0;
    cmd[1] = static_cast<uint32_t>(a1);
    cmd[2] = static_cast<uint32_t>(a2);
    cmd[3] = static_cast<uint32_t>(a2 >> 32u);
    return reinterpret_cast<uint64_t>(cmd);
}
// sceAgcDcbDrawIndirect (NID 1q1titRBL6o) — the NON-indexed indirect draw, and the sibling that had
// no handler at all until #2929. The dispatcher's default answered 0, which the AGC builders read as
// "no packet was appended" and which nothing downstream reports: the draw left the command stream
// with no reject line, no `[compute] skip`, and only a single one-shot `[prosper] unimplemented:`
// line naming the NID. 49 of the 54 corpus dumps carry the import; Little Nightmares II (PPSA02154)
// and Sifu (PPSA03001) are confirmed live callers.
//
// Same ABI as the indexed sibling — (dcb, byteOffset, shaderDrawModifier), the offset being relative
// to the graphics argument base a preceding sceAgcDcbSetBaseIndirectArgs(dcb, 0, addr) selected — so
// the payload is identical. What differs is at the far end of the pointer: the argument buffer holds
// the four-dword non-indexed form (vertexCount, instanceCount, startVertex, startInstance), not the
// five-dword indexed one, and no index buffer participates. That is why this gets its own sub-op
// instead of a flag on R_DRAW_INDEX_INDIRECT: reusing the indexed decode would read a fifth dword
// the guest never wrote and then reject the draw for having no index base.
// CONFIDENCE: HIGH on the signature (identical operand list to the indexed sibling, whose ABI Astro
// Bot's live callsites pin) and on the argument-buffer layout (the published non-indexed indirect
// argument structure, identical across GCN/RDNA and every graphics API that exposes it).
HLE(agc_dcb_draw_indirect) {
    uint32_t* cmd;
    if (!begin_console_sized(a0, 4, kDwDrawIndirect, IT_NOP, R_DRAW_INDIRECT, &cmd)) return 0;
    cmd[1] = static_cast<uint32_t>(a1);
    cmd[2] = static_cast<uint32_t>(a2);
    cmd[3] = static_cast<uint32_t>(a2 >> 32u);
    return reinterpret_cast<uint64_t>(cmd);
}
// sceAgcDcbDrawIndexIndirectMulti / sceAgcDcbDrawIndirectMulti: (dcb, byte offset from the argument
// base, count is in memory, count, count address, stride, ShaderDrawModifier). The first six are where
// the console's own packets put its marker arguments (console_oracle, agcbuild_Dcb*IndirectMulti_*);
// Resident Evil Requiem's two callers show the seventh, and set the third exactly when they pass an
// address. Four RE Engine and Team Ninja titles draw with these, and every such draw was lost while
// the calls were unregistered. The packet is the hardware's. The console wraps it in two writes of a
// register that the CPU side never reads back; a NOP stands in for those six dwords.
uint64_t build_indirect_series(uint64_t dcb, uint32_t offset, bool count_in_memory, uint32_t count,
                               uint64_t count_addr, uint32_t stride, uint64_t modifier,
                               bool indexed) {
    auto registers = gpu::IndirectDrawRegisters::from_modifier(modifier);
    if (!indexed) registers.start_index = 0;
    // Bits 3-8 and 24-28 have been zero so far. One of them must ask for the number of the draw,
    // which a game that sets it needs. CONFIDENCE: LOW on where, so say so instead of guessing.
    constexpr uint64_t kUnread = (0x3full << 3) | (0x1full << 24);
    if ((modifier & kUnread) != 0) {
        static std::atomic<int> reported{0};
        if (reported.fetch_add(1) < 8)
            fprintf(stderr, "[agc] multi draw: modifier 0x%llx asks for something nobody reads\n",
                    (unsigned long long)modifier);
    }
    const auto words = gpu::encode_indirect_series(
        offset, registers,
        {.max_draws = count, .stride = stride, .count_addr = count_in_memory ? count_addr : 0},
        indexed);
    uint32_t* cmd;
    const uint32_t op = indexed ? gpu::IT_DRAW_INDEX_INDIRECT_MULTI : gpu::IT_DRAW_INDIRECT_MULTI;
    const uint32_t draw = 1u + (uint32_t)words.size();
    if (!begin_console_sized(dcb, draw, 16, op, 0, &cmd)) return 0;
    cmd[0] = PM4(draw, op, 0);
    std::copy(words.begin(), words.end(), cmd + 1);
    cmd[draw] = PM4(16 - draw, IT_NOP, 0);
    return reinterpret_cast<uint64_t>(cmd);
}
HLE9(agc_dcb_draw_index_indirect_multi) {
    (void)a7, (void)a8;
    return build_indirect_series(a0, (uint32_t)a1, (a2 & 1u) != 0, (uint32_t)a3, a4, (uint32_t)a5,
                                 a6, true);
}
HLE9(agc_dcb_draw_indirect_multi) {
    (void)a7, (void)a8;
    return build_indirect_series(a0, (uint32_t)a1, (a2 & 1u) != 0, (uint32_t)a3, a4, (uint32_t)a5,
                                 a6, false);
}
// sceAgcDcbCopyData / sceAgcAcbCopyData: (cb, destination, its cache policy, destination address,
// source, its cache policy, source address or value, copy 64 bits, confirm the write). The fields are
// where the console puts its marker arguments (console_oracle, agcbuild_*CopyData_*); on the graphics
// ring both selectors come doubled, with a low bit the console's packet does not show. The three that
// follow the sixth are read from the callers of two games, which all ask for the GPU clock.
// CONFIDENCE: HIGH for that use, MED for the last argument.
uint64_t build_copy_data(uint64_t cb, uint32_t to, uint32_t to_policy, uint64_t to_addr,
                         uint32_t from, uint32_t from_policy, uint64_t from_value, uint32_t wide,
                         uint32_t confirm) {
    uint32_t* cmd;
    if (!begin_packet(cb, kDwCopyData, gpu::IT_COPY_DATA, 0, &cmd)) return 0;
    cmd[1] = (from & 0xfu) | ((to & 0xfu) << 8) | ((from_policy & 3u) << 13) | ((wide & 1u) << 16) |
             ((confirm & 1u) << 20) | ((to_policy & 3u) << 25);
    cmd[2] = (uint32_t)from_value;
    cmd[3] = (uint32_t)(from_value >> 32u);
    cmd[4] = (uint32_t)to_addr;
    cmd[5] = (uint32_t)(to_addr >> 32u);
    return reinterpret_cast<uint64_t>(cmd);
}
HLE9(agc_dcb_copy_data) {
    return build_copy_data(a0, (uint32_t)a1 >> 1, (uint32_t)a2, a3, (uint32_t)a4 >> 1, (uint32_t)a5,
                           a6, (uint32_t)a7, (uint32_t)a8);
}
HLE9(agc_acb_copy_data) {
    return build_copy_data(a0, (uint32_t)a1, (uint32_t)a2, a3, (uint32_t)a4, (uint32_t)a5, a6,
                           (uint32_t)a7, (uint32_t)a8);
}
HLE(agc_dcb_dispatch_indirect) {
    uint32_t* cmd; if (!begin_packet(a0, kDwDispatchIndirect, IT_NOP, R_DISPATCH_INDIRECT, &cmd)) return 0;
    cmd[1] = static_cast<uint32_t>(a1);
    cmd[2] = dispatch_initiator(a2);
    cmd[3] = 0;
    return reinterpret_cast<uint64_t>(cmd);
}

// sceAgcAcbDispatchIndirect (NID j3EtxFkSIhQ) — the same operation on the ASYNC COMPUTE ring, and
// NOT the same packet. `a1` is the argument buffer's whole 64-bit GPU virtual address, not a byte
// offset, because there is nothing on that ring for an offset to be relative to: libSceAgc 3.20
// exports 35 sceAgcAcb* entry points and none of them sets an indirect-argument base — the library's
// only setter is sceAgcDcbSetBaseIndirectArgs, which takes a Dcb. CONFIDENCE: HIGH (the absence of
// an ACB SetBase is a property of the 3.20 export table, and Astro Bot's live stream is decisive:
// its q=2 DispatchIndirect packets carried exactly the LOW 32 BITS of the four argument allocations
// its Dcb announces at full width in the same run — 0x5074063c0, 0x5074063e0, 0x50740a520,
// 0x50740a540 — so the argument is an address whose upper half this builder used to drop.)
//
// Sharing agc_dcb_dispatch_indirect for both NIDs truncated that address to 32 bits and then
// resolved it against the DCB's base, which is zero on the async ring: every async indirect dispatch
// resolved to an unmapped low address and was skipped for the life of the process (#3218).
HLE(agc_acb_dispatch_indirect) {
    uint32_t* cmd;
    if (!begin_packet(a0, kDwAcbDispatchIndirect, IT_NOP, R_DISPATCH_INDIRECT_ADDR, &cmd)) return 0;
    cmd[1] = static_cast<uint32_t>(a1);
    cmd[2] = static_cast<uint32_t>(a1 >> 32u);
    cmd[3] = dispatch_initiator(a2);
    cmd[4] = 0;
    return reinterpret_cast<uint64_t>(cmd);
}

// AGC command-buffer size queries (GTA V / PPSA04263, RAGE, issue #1137). A GetSize returns how many
// BYTES a command will occupy so the guest can size its DrawCommandBuffer before building. RAGE's
// render thread (eboot+0x2bfef.. / +0x2bffd..) sums these across a workload, some used directly as a
// byte accumulator and some converted to dwords via (n+3)>>2, then rounds up to a 128-byte boundary
// and allocates the guest DCB (AgcDcb.bottom..top). Stubbed to 0 the guest allocates a 128-byte buffer
// and the builders overflow it -> corrupt submit -> RAGE fatal, before any GPU frame. Each returns the
// matching builder's dword count * 4 (see the begin_packet(a0, N, ...) sizes below); the invariant is
// only that reserved >= written, so a builder prosper hasn't implemented (Rewind) still reserves safely.
// CONFIDENCE: MED — units (bytes) and the sum/allocate contract are pinned from live render-thread
// disassembly; exact per-command dword counts mirror prosper's own builders.
HLE(agc_dcb_jump_get_size)        { (void)a0; return kDwJump * 4u; }
HLE(agc_dcb_acquire_mem_get_size) { (void)a0; return kDwAcquireMem * 4u; }
HLE(agc_dcb_rewind_get_size)      { (void)a0; return 2u * 4u; }   // PM4 REWIND, 2 dwords (reserve-only)
HLE(agc_cb_eop_action_get_size)   { (void)a0; return kDwReleaseMem * 4u; }

// #1756: the rest of the GetSize family whose builder prosper HAS. libSceAgc 3.20 exports 65
// GetSize functions; prosper implemented 4 of them (plus Rewind and Nop) and left the other 59 to
// the generic unimplemented path, which returns **0**. Zero is the worst possible answer here: a
// guest that sizes its command buffer from GetSize reserves NOTHING and the matching builder then
// overruns it. That is the same failure #1748 hit with an off-by-one, and #1137 hit before that
// ("Stubbed to 0 the guest allocates a 128-byte buffer and the builders overflow it -> corrupt
// submit -> RAGE fatal") — each time found by a crash in one title and fixed one NID at a time.
//
// Each of these returns the DWORD COUNT PROSPER'S OWN BUILDER EMITS, which is correct by
// construction and needs no hardware size: the guest reserves exactly what prosper will write, so
// the pair is self-consistent even where prosper's encoding differs from the real packet. That is
// also why this is the safe half of the audit — the unsafe half (a guest with the sizes INLINED,
// which cannot be told anything) is what PROSPER_DCBFULL exists to detect.
//
// The argument of the size-carrying ones is the count, measured on a console (#4757). The GetSize functions whose builder prosper does not implement are answered in
// hle_agc_getsize.cpp, with the size the console's own library returns for each.
// CONFIDENCE: HIGH on the contract (GetSize == builder emission) and on each NID (3.20 firmware
// export table); the dword counts are prosper's own and are asserted against the builders by
// test_agc_getsize.
HLE(agc_set_register_range_get_size) {
    return 8u + 4u * (uint64_t)(uint32_t)a0;
}
HLE(agc_set_registers_get_size) {
    return 12u * (uint64_t)(uint32_t)a0;
}
HLE(agc_write_data_get_size) {
    return 4u * (5u + (uint64_t)(uint32_t)a0);
}
// The size of a wait: 0 = 32 bits, 1 = 64 bits, as the wait builders take it.
HLE(agc_wait_get_size) {
    return agc_wait_reg_mem_bytes(a0);
}
HLE(agc_draw_index_get_size)          { (void)a0; return kDwDrawIndex * 4u; }
HLE(agc_draw_index_auto_get_size)     { (void)a0; return kDwDrawIndexAuto * 4u; }
HLE(agc_draw_index_offset_get_size)   { (void)a0; return kDwDrawIndexOffset * 4u; }
HLE(agc_draw_index_indirect_get_size) { (void)a0; return kDwDrawIndexIndirect * 4u; }
HLE(agc_draw_indirect_get_size)       { (void)a0; return kDwDrawIndirect * 4u; }
HLE(agc_dispatch_get_size)            { (void)a0; return kDwDispatch * 4u; }

// sceAgcQueueEndOfPipeActionPatchData (MlEw1feXcjg) — the DATA half of the ReleaseMem patch pair.
//
// `sceAgcQueueEndOfPipeActionPatchAddress` was already implemented (agc_patch_release_mem_addr);
// its sibling was not, so a packet built with a placeholder value got the right DESTINATION and kept
// the wrong VALUE. GTA V calls this 9,126 times in 150 s of its story route, with a1 running 1, 2,
// 3, … — an end-of-pipe fence sequence — and every one of them was discarded (#2707).
//
// Payload layout is prosper's own builder's, not an inferred PM4 one (agc_cb_release_mem above):
//   cmd[1..2] address   cmd[3] data_sel   cmd[4..5] data   cmd[6] action   cmd[7] build_pre-hi
// so this writes cmd[4..5] exactly as the address patch writes cmd[1..2].
//
// Deliberately does NOT touch the fence journal: `prosper_fence_journal_record` keys on the
// destination ADDRESS, which the address patch already recorded. Recording again here with a DATA
// value would enter a fence value where an address is expected.
// CONFIDENCE: HIGH on the dword offsets (read from the builder in this file, and the packet is
// re-validated as R_RELEASE_MEM before any write); MED on the argument order, which is taken from
// the sibling's (cmd, value) shape and the observed call pattern rather than from a published
// prototype.
HLE(agc_patch_release_mem_data) {
    auto* cmd = (uint32_t*)(uintptr_t)a0; if (!cmd) return 0;
    if (!patch_target_writable(a0, 6 * sizeof(uint32_t), "ReleaseMemPatchData")) return 0;
    if (!patch_check(cmd, R_RELEASE_MEM, "ReleaseMemPatchData")) return 0;
    const uint32_t pre_lo = cmd[4], pre_hi = cmd[5];
    cmd[4] = (uint32_t)(a1 & 0xffffffffu);
    cmd[5] = (uint32_t)(a1 >> 32u);
    if (getenv("PROSPER_GFXLOG"))
        // Print data_sel and the PRE-patch payload as well as the new value, so the run proves the
        // write landed AND that it changed something -- a success line that only echoes its own
        // argument cannot distinguish "patched" from "patched with what was already there".
        fprintf(stderr, "[agc] ReleaseMemPatchData cmd=%p data_sel=%u pre=0x%08x%08x data=0x%llx\n",
                (const void*)cmd, cmd[3], pre_hi, pre_lo, (unsigned long long)a1);
    return 0;
}

// libSceAgc::Ikfdt-rIqCE — the jump-target patcher: fill in a Jump packet's target and length.
//
//   Ikfdt-rIqCE(packet, cache_policy, target_addr, target_size_dwords)
//
// Argument roles come from the guest's own disassembly — five direct call sites reached through the
// adapter at eboot+0x1df090, each forming rdi=packet, esi=cache policy (observed 0 and 2), rdx=target
// command-buffer address, ecx=size in dwords — and are confirmed by the live values below.
//
// THE PACKET IS OURS, AND THAT MATTERS MORE THAN THE NAME. A public catalogue labels this NID
// `sceAgcJumpPatchSetTarget`, but that literal string hashes to `2BS4EtAaF28` (the separate
// three-argument 3.20 export), so this is documented under its NID as the extended/cache-policy form
// until a matching SDK header settles the spelling.
//
// Kyty's handler for this same NID validates IT_INDIRECT_BUFFER and writes cmd[1] address-low
// preserving low control bits, cmd[2] address-high, and cmd[3] as cache policy in bits 28..29 with
// size in bits 0..19. **Copying that here would corrupt the stream.** prosper's sceAgcDcbJump does not
// emit IT_INDIRECT_BUFFER; it emits this project's custom IT_NOP/R_JUMP, whose payload the decoder
// reads as [1..2]=target lo/hi, [3]=dword COUNT, [4]=predicated flag (pm4_decode.cpp R_JUMP). Kyty's
// cmd[3] store would therefore land a policy-packed value on top of the segment's dword count.
//
// So the shape was measured before anything was written. A routed run with a probe that reported the
// header and patched nothing (PPSA04263, Linux) answered identically at 402 of 403 call sites. The
// residual is one stable non-Jump header per run, refused rather than patched (#2715), so the
// malformed-command-graph confounder is removed for the recognised 402 and NOT for that one:
//
//   [agc] JumpPatchTarget PROBE #0 cmd=0x203dfc5eb0 hdr=0xc0031078 op=0x10 r=0x1e count=3
//         shape=IT_NOP/R_JUMP(ours) payload=00000000,00000000,00000000,00000000
//         | policy=0x2 target=0x203dfe0080 ndw=0x23c7 -- NOT patched
//
// Two things that log settles. The packet is **ours** (`op=0x10 IT_NOP`, `r=0x1e R_JUMP`), so the
// layout below is the right one; and its payload arrives **all zero**, so the guest creates the Jump
// empty and relies on this call to fill it. Without this handler prosper folded an R_JUMP with
// target=0 and dword count=0 — a jump to nothing — which is exactly the "prosper can fold a command
// graph different from the one the guest built" confounder (#2711 Q5).
//
// The header's PREDICATE bit is deliberately NOT touched: predication is owned by
// sceAgcSetPacketPredication on this same packet, and the composite segments this title jumps to are
// predicated (#319). It lived in cmd[4] until #3676 shrank the packet to the hardware's four
// dwords; the rule is unchanged, only its home. Cache policy has no
// field in the R_JUMP representation and prosper's own sceAgcDcbJump likewise records no policy, so it
// is logged rather than stored — a slot invented for it here would be read by nothing.
// CONFIDENCE: HIGH on the argument roles and the packet shape (both measured); MED on cache policy
// being safely ignorable, which holds only while the decoder has no policy semantics.
// #2715 forensics: say what the refused location actually is, on the cold refusal path.
//
// Exactly one call per run hands this handler a non-Jump header (0x3e718000, PM4 type 0),
// bit-identically across runs. The candidates are a recycled ring, a pointer that is not a packet
// start, and a second packet shape sharing this NID, and the header alone cannot separate them.
//
// READ THE REGISTRY MISS CORRECTLY -- this is the part that has already misled once. When
// `in_known_dcb` says no, that is NOT "this is not a command buffer". `remember_dcb_extent` has a
// single call site (`set_regs_indirect`), the array is `thread_local`, and it holds four FIFO slots
// that evict oldest-first. So a miss means only "not among <=4 recently registered extents on this
// thread that had a RegsIndirect packet built into them" -- a narrow negative that carries almost no
// information about whether the bytes are a command stream. Occupancy is printed so the reader can
// see how weak the negative is, rather than inferring strength it does not have.
//
// The back-scan is therefore run in BOTH branches, because it is the evidence that actually settles
// the question: an AGC stream is self-identifying at the dword level (`PM4()` type-3 headers, and
// prosper's own 2-dword NOP markers), so a type-3 header sitting just behind `cmd` says "command
// buffer" far more reliably than the registry says "not one".
//
// Reads are bounded by what has already been PROVEN accessible: clamped to the ring when one supplies
// bounds, and otherwise gated dword-by-dword on the same guest probe, stopping at the first refusal.
// A forensic dump that itself faults would replace the question with a different one.
inline void jump_patch_refusal_detail(const uint32_t* cmd, uint64_t policy, uint64_t target, uint64_t ndw) {
    static std::atomic<int> budget{0};
    if (budget.fetch_add(1, std::memory_order_relaxed) >= 4) return;

    const auto p = (uintptr_t)cmd;
    const DcbExtent* ring = nullptr;
    unsigned occupied = 0;
    for (const auto& e : g_dcb_extents) {
        if (e.bottom) ++occupied;
        if (!ring && e.bottom && p >= e.bottom && p < e.top) ring = &e;
    }

    float as_float = 0.0f;
    memcpy(&as_float, &cmd[0], sizeof(as_float));
    fprintf(
        stderr,
        "[agc] JumpPatchTarget REFUSED-DETAIL cmd=%p hdr=0x%08x type=%u (as f32 %.9g)\n"
        "      writable-via=%s (registry %u/%u slots used, single call site, thread-local FIFO --\n"
        "                       a MISS does NOT mean 'not a command buffer')\n"
        "      args: policy=0x%llx target=0x%llx ndw=%llu -> target-in-registry=%s "
        "target-writable=%s\n",
        (const void*)cmd, cmd[0], (unsigned)(cmd[0] >> 30), (double)as_float,
        ring ? "DCB-ring-registry HIT" : "guest_writable OS probe (registry MISS)", occupied,
        (unsigned)kDcbExtentSlots, (unsigned long long)policy, (unsigned long long)target,
        (unsigned long long)ndw, in_known_dcb((uintptr_t)target, 4) ? "YES" : "no",
        gpu::guest_store_allowed(target, 4) ? "YES" : "no");

    // Walk back for the nearest type-3 header and ask whether its own length covers `cmd`. A hit that
    // spans us means this pointer is mid-packet; a hit that stops exactly at `cmd` means `cmd` is a
    // packet BOUNDARY in a live stream, which is the recycled-ring reading.
    constexpr size_t kBack = 64;
    auto read_dw = [&](ptrdiff_t off, uint32_t* out) -> bool {
        const uintptr_t a = p + (uintptr_t)(off * (ptrdiff_t)sizeof(uint32_t));
        if (ring) {
            if (a < ring->bottom || a + sizeof(uint32_t) > ring->top) return false;
        } else if (!gpu::guest_store_allowed((uint64_t)a, (uint32_t)sizeof(uint32_t)))
            return false;
        memcpy(out, (const void*)a, sizeof(uint32_t));
        return true;
    };
    if (ring) {
        const auto* base = (const uint32_t*)ring->bottom;
        const size_t ring_dw = (size_t)(ring->top - ring->bottom) / sizeof(uint32_t);
        const size_t at = (size_t)(cmd - base);
        fprintf(stderr, "      ring=[0x%llx,0x%llx) dw %zu of %zu (byte off 0x%zx)\n",
                (unsigned long long)ring->bottom, (unsigned long long)ring->top,
                at, ring_dw, at * sizeof(uint32_t));
    }
    bool found = false;
    for (ptrdiff_t back = 1; back <= (ptrdiff_t)kBack; ++back) {
        uint32_t w = 0;
        if (!read_dw(-back, &w)) break;
        if ((w >> 30) != 3u) continue;
        const uint32_t len = ((w >> 16) & 0x3fffu) + 2u;   // PM4() encodes len-2
        const uint32_t op  = (w >> 8) & 0xffu;
        const uint32_t r   = (w >> 2) & (R_NUM - 1u);
        const char* rel = ((ptrdiff_t)len == back) ? "ENDS EXACTLY AT cmd (cmd is a packet BOUNDARY)"
                        : ((ptrdiff_t)len > back)  ? "SPANS cmd (cmd is MID-PACKET)"
                                                   : "stops short of cmd";
        fprintf(stderr, "      back-scan: type3 at cmd-%td hdr=0x%08x op=0x%x r=0x%x (%s) len=%u -- %s\n",
                back, w, op, r, op == IT_NOP ? dcb_subop_name(r) : "non-NOP", len, rel);
        found = true;
        break;
    }
    if (!found)
        fprintf(stderr, "      back-scan: no type-3 header found within %zu readable dwords behind cmd\n", kBack);

    fprintf(stderr, "      window:");
    for (ptrdiff_t i = -8; i < 12; i++) {
        uint32_t w = 0;
        if (!read_dw(i, &w)) { fprintf(stderr, " |x@%+td|", i); continue; }
        fprintf(stderr, " %s%08x%s", i == 0 ? "[" : "", w, i == 0 ? "]" : "");
    }
    fprintf(stderr, "\n");
}

HLE(agc_jump_patch_target) {
    auto* cmd = (uint32_t*)(uintptr_t)a0; if (!cmd) return 0;
    // FOUR dwords: this handler reads cmd[0] and writes cmd[1..3], and the span contract above is the
    // dwords each handler actually TOUCHES rather than the packet's nominal length. Since #3676 that
    // is also the whole packet -- and cmd[0] must survive UNCHANGED, because the header now carries
    // sceAgcSetPacketPredication's PREDICATE bit.
    if (!patch_target_writable(a0, 4u * sizeof(uint32_t), "JumpPatchTarget")) return 0;
    if (!patch_check(cmd, R_JUMP, "JumpPatchTarget")) { jump_patch_refusal_detail(cmd, a1, a2, a3); return 0; }
    const uint32_t pre_lo = cmd[1], pre_hi = cmd[2], pre_ndw = cmd[3];
    cmd[1] = (uint32_t)(a2 & 0xffffffffu);
    cmd[2] = (uint32_t)(a2 >> 32u);
    cmd[3] = (uint32_t)a3;
    if (getenv("PROSPER_GFXLOG"))
        // Print the PRE-patch payload next to the new one: a success line that only echoes its own
        // argument cannot distinguish "patched" from "patched with what was already there", and here
        // the pre-state is the evidence that the guest really did leave the packet empty.
        fprintf(stderr, "[agc] JumpPatchTarget cmd=%p pre=(0x%08x%08x,ndw=%u) "
                        "target=0x%llx ndw=%u policy=0x%llx\n",
                (const void*)cmd, pre_hi, pre_lo, pre_ndw,
                (unsigned long long)a2, (uint32_t)a3, (unsigned long long)a1);
    return 0;
}

HLE(agc_dispatch_indirect_get_size)   { (void)a0; return kDwDispatchIndirect * 4u; }
HLE(agc_acb_dispatch_indirect_get_size) { (void)a0; return kDwAcbDispatchIndirect * 4u; }
HLE(agc_dma_data_get_size)            { (void)a0; return kDwDmaData * 4u; }
HLE(agc_event_write_get_size)         { (void)a0; return kDwEventWrite * 4u; }
HLE(agc_set_index_buffer_get_size)    { (void)a0; return kDwSetIndexBuffer * 4u; }
HLE(agc_set_index_count_get_size)     { (void)a0; return kDwSetIndexCount * 4u; }
HLE(agc_set_index_size_get_size)      { (void)a0; return kDwSetIndexSize * 4u; }
HLE(agc_set_num_instances_get_size)   { (void)a0; return kDwSetNumInstances * 4u; }
HLE(agc_stall_cb_parser_get_size)     { (void)a0; return kDwStallCbParser * 4u; }
HLE(agc_set_register_direct_get_size) { (void)a0; return kDwSetRegisterDirect * 4u; }
HLE(agc_set_regs_indirect_get_size)   { (void)a0; return kDwSetRegsIndirect * 4u; }
// sceAgcCbNopGetSize(numDwords): the NOP is exactly the requested dword count (min 1). arg in a0.
HLE(agc_cb_nop_get_size)          { uint32_t n = (uint32_t)a0; if (n == 0) n = 1; return (uint64_t)n * 4u; }

void register_agc_hle() {
    #define RN(nid, fn) Hle::register_fn(nid, (HleFn)(fn), nid)
    #define RN_SUBMIT(nid, fn) Hle::register_fn(nid, (HleFn)(fn), nid, &prosper_gpu_submit_scope_end)
    // Same, but with the real exported name for logs and hle_calls. Separate from RN_SUBMIT
    // because the rest of this file registers the NID as its own display name by convention.
    #define RN_SUBMIT_NAMED(nid, fn, name) Hle::register_fn(nid, (HleFn)(fn), name, &prosper_gpu_submit_scope_end)
    RN("VEGu4dixjUg", agc_dcb_jump_get_size);        // sceAgcDcbJumpGetSize (#1137)
    RN("-vnlTPPXPrw", agc_dcb_acquire_mem_get_size); // sceAgcDcbAcquireMemGetSize
    RN("ewobAQeMo5k", agc_dcb_acquire_mem_get_size); // sceAgcAcbAcquireMemGetSize (same size)
    RN("QIXCsbipds0", agc_dcb_rewind_get_size);      // sceAgcDcbRewindGetSize
    RN("hL7C0IRpWZI", agc_cb_eop_action_get_size);   // sceAgcCbQueueEndOfPipeActionGetSize
    RN("bxGoVxpdSPQ", agc_set_register_range_get_size);   // sceAgcCbSetShRegisterRangeDirectGetSize
    RN("JOWmDrl+j20", agc_set_register_range_get_size);   // sceAgcCbSetUcRegisterRangeDirectGetSize
    RN("yUBESvCCJ4I", agc_set_registers_get_size);   // sceAgcCbSetShRegistersDirectGetSize
    RN("TGEZzUWLbrc", agc_set_registers_get_size);   // sceAgcCbSetUcRegistersDirectGetSize
    RN("p9tI+yTvx68", agc_write_data_get_size);   // sceAgcDcbWriteDataGetSize
    RN("idlaArvdXEs", agc_wait_get_size);   // sceAgcAcbWaitOnAddressGetSize
    RN("43WJ08sSugE", agc_wait_get_size);   // sceAgcDcbWaitOnAddressGetSize
    // #1756: GetSize for every builder prosper has. NIDs from the PS5 3.20 libSceAgc export table.
    RN("6ee9Hd3EWXQ", agc_draw_index_get_size);          // sceAgcDcbDrawIndexGetSize
    RN("WrdP9Zxx3lQ", agc_draw_index_auto_get_size);     // sceAgcDcbDrawIndexAutoGetSize
    RN("qMlfB1ZhMDc", agc_draw_index_offset_get_size);   // sceAgcDcbDrawIndexOffsetGetSize
    RN("mStuvI0zOtc", agc_draw_index_indirect_get_size); // sceAgcDcbDrawIndexIndirectGetSize
    RN("cxPZ4Wgvdj8", agc_draw_indirect_get_size);       // sceAgcDcbDrawIndirectGetSize (#2929)
    RN("Abendgtz+3o", agc_dispatch_get_size);            // sceAgcCbDispatchGetSize
    RN("MlEw1feXcjg", agc_patch_release_mem_data);      // ReleaseMem packet: set the data payload
    RN("Ikfdt-rIqCE", agc_jump_patch_target);            // Jump packet: fill in target + dword count (#2711 Q5)
    RN("w8HVkEeXPv8", agc_dispatch_indirect_get_size);   // sceAgcDcbDispatchIndirectGetSize
    RN("PxKWV2fVAps", agc_acb_dispatch_indirect_get_size);   // sceAgcAcbDispatchIndirectGetSize
    RN("2ccJz9LQI+w", agc_dma_data_get_size);            // sceAgcDcbDmaDataGetSize
    RN("M0ttm8h7SKA", agc_dma_data_get_size);            // sceAgcAcbDmaDataGetSize
    RN("C4l9fB17t8w", agc_event_write_get_size);         // sceAgcDcbEventWriteGetSize
    RN("Y-5vneiBtzk", agc_event_write_get_size);         // sceAgcAcbEventWriteGetSize
    RN("j4emHHndCPY", agc_set_index_buffer_get_size);    // sceAgcDcbSetIndexBufferGetSize
    RN("mljzuGDZRQ4", agc_set_index_count_get_size);     // sceAgcDcbSetIndexCountGetSize
    RN("ca4KPvp0qLQ", agc_set_index_size_get_size);      // sceAgcDcbSetIndexSizeGetSize
    RN("6DFuRKT4C9w", agc_set_num_instances_get_size);   // sceAgcDcbSetNumInstancesGetSize
    RN("+u6dKSLWM2o", agc_stall_cb_parser_get_size);     // sceAgcDcbStallCommandBufferParserGetSize
    RN("QhPDD513V0w", agc_set_register_direct_get_size); // sceAgcDcbSetShRegisterDirectGetSize
    RN("1DeUNpRIDDA", agc_set_register_direct_get_size); // sceAgcDcbSetCxRegisterDirectGetSize
    RN("aP1Ki9G3++4", agc_set_register_direct_get_size); // sceAgcDcbSetUcRegisterDirectGetSize
    RN("nNlUtdDDvZ0", agc_set_regs_indirect_get_size);   // sceAgcDcbSetShRegistersIndirectGetSize
    RN("GBCh3zCihoU", agc_set_regs_indirect_get_size);   // sceAgcDcbSetCxRegistersIndirectGetSize
    RN("UQGTw4xRlcM", agc_set_regs_indirect_get_size);   // sceAgcDcbSetUcRegistersIndirectGetSize
    RN("t7PlZ9nt5Lc", agc_cb_nop_get_size);          // sceAgcCbNopGetSize
    RN("f3dg2CSgRKY", agc_create_shader);   // sceAgcCreateShader — populates the shader registry
    RN("dolOmWH+huQ", agc_get_fused_shader_size); // sceAgcGetFusedShaderSize (Pathless SDK)
    RN("nQT5kYLv0cg", agc_get_fused_shader_size); // sceAgcGetFusedShaderSize (PS5 3.20)
    RN("nApJjpKNBl4", agc_fuse_shader_halves);    // sceAgcFuseShaderHalves (PS5 3.20)
    RN("fd5Bp5tGTgo", agc_fuse_shader_halves);    // older observed SDK alias
    RN("AOLcoIkQDgM", agc_driver_query_resource_registration_user_memory_requirements);
    RN("uJziRsODk1c", agc_driver_get_resource_registration_max_name_length);
    RN("X-Nm5KLREeg", agc_driver_register_owner);
    RN("W5z4eZrjEas", agc_driver_register_resource);
    RN("F0Y42t-3e18", agc_driver_init_resource_registration);
    RN("V++UgBtQhn0", agc_get_data_packet_payload);          // data packet -> register-bank payload
    RN("n2fD4A+pb+g", agc_cb_set_sh_register_range_direct);  // SET_SH_REG range packet
    RN("UZbQjYAwwXM", agc_cb_set_sh_registers_direct);       // non-contiguous SET_SH_REG packets
    RN("MDLD5Ly94Xk", agc_cb_set_uc_register_range_direct);   // sceAgcCbSetUcRegisterRangeDirect
    RN("03RZmELWWzw", agc_cb_set_uc_registers_direct);   // sceAgcCbSetUcRegistersDirect
    RN("D9sr1xGUriE", agc_create_prim_state);                // prim registers from gs specials
    // CreateInterpolantMapping changed NID across SDK revisions. PS5 3.20 names pdEV7bI6COI;
    // Cobra imports dbOlWdppb4o, and its eboot wrapper at +0x3b2780 proves the same
    // (regs[32], producer type 2, pixel type 1) ABI before copying all 32 records into the Cx bank.
    // Leaving that alias on the generic success stub advertised 32 unwritten stack records and
    // made coincidental junk offsets program real registers.
    RN("pdEV7bI6COI", agc_create_interpolant_mapping);       // PS5 3.20
    RN("dbOlWdppb4o", agc_create_interpolant_mapping_sdk_alias); // Cobra/DQ SDK revision
    RN("HV4j+E0MBHE", agc_create_interpolant_mapping_old);   // older observed revision
    RN("TRO721eVt4g", agc_dcb_reset_queue);
    RN("+kSrjIVxKFE", agc_dcb_push_marker);
    RN("QhCbS4X9Rl8", agc_dcb_push_marker);  // sceAgcDcbSetMarker (same native marker packet)
    RN("H7uZqCoNuWk", agc_dcb_pop_marker);
    RN("qj7QZpgr9Uw", agc_dcb_context_state);
    RN("tSBxhAPyytQ", agc_dcb_set_num_instances);
    RN("MWiElSNE8j8", agc_dcb_wait_safe_for_rendering);
    RN("LHFXRrlTPD8", agc_dcb_set_cx_register_direct);
    RN("pFLArOT53+w", agc_dcb_set_sh_register_direct);
    RN("w4-d0n60hdo", agc_dcb_set_uc_register_direct);
    RN("ZvwO9euwYzc", agc_dcb_set_cx_regs_indirect);
    RN("-HOOCn0JY48", agc_dcb_set_sh_regs_indirect);
    RN("hvUfkUIQcOE", agc_dcb_set_uc_regs_indirect);
    RN("GIIW2J37e70", agc_dcb_set_index_size);
    RN("Yw0jKSqop+E", agc_dcb_draw_index_auto);
    RN("q88lQ+GP5Yk", agc_dcb_draw_index);      // sceAgcDcbDrawIndex (see handler comment)
    // Gen5 indexed-draw path (issue #232, DOLL/UE4 geometry — was unimplemented->0, all draws dropped).
    RN("l4fM9K-Lyks", agc_dcb_set_index_buffer); // sceAgcDcbSetIndexBuffer
    RN("8N2tmT3jmC8", agc_dcb_set_index_count);  // sceAgcDcbSetIndexCount
    RN("B+aG9DUnTKA", agc_dcb_draw_index_offset);// sceAgcDcbDrawIndexOffset
    RN("h9z6+0hEydk", agc_suspend_point);       // sceAgcSuspendPoint — no-op OK
    // Command-buffer call + GPU predication (#319 — the DOLL backbuffer-composite path).
    RN("xSAR0LTcRKM", agc_dcb_jump);               // sceAgcDcbJump (call-with-length)
    RN("e1DFTg+Sd8U", agc_acb_jump);   // sceAgcAcbJump
    RN("bbFueFP+J4k", agc_dcb_set_predication);    // sceAgcDcbSetPredication (window begin/end)
    RN("w6Dj1VJt5qY", agc_set_packet_predication); // sceAgcSetPacketPredication (mark jump packet)
    RN("aJf+j5yntiU", agc_dcb_event_write);
    RN("57labkp+rSQ", agc_dcb_acquire_mem);
    RN("wr23dPKyWc0", agc_cb_release_mem);
    RN("i1jyy49AjXU", agc_dcb_write_data);
    RN("VmW0Tdpy420", agc_dcb_wait_reg_mem);
    // Async-compute command-buffer builders share the packet encodings with their DCB siblings.
    // Astro Bot builds producer fences on ACBs and waits for them from its graphics DCB; dropping
    // these calls leaves the consumer queue permanently parked on labels that can never be written.
    RN("JrtiDtKeS38", agc_dcb_reset_queue);       // sceAgcAcbResetQueue
    RN("cpCILPya5Zk", agc_dcb_push_marker);       // sceAgcAcbPushMarker
    RN("6mFxkVqdmbQ", agc_dcb_pop_marker);        // sceAgcAcbPopMarker
    RN("KT-hTp-Ch14", agc_dcb_acquire_mem);       // sceAgcAcbAcquireMem
    RN("cFazmnXpJOE", agc_dcb_event_write);       // sceAgcAcbEventWrite
    Hle::register_typed("htn36gPnBk4", agc_acb_wait_reg_mem, "sceAgcAcbWaitRegMem");
    // sceAgcAcbWriteData — the WriteData member of this same ACB set, omitted when the others landed.
    // Syberia: Remastered (PPSA30140, Unity/IL2CPP) builds its ACB fence cluster with it; dropping the
    // call left the label permanently unwritten and parked Unity's main thread in the guest's own
    // poll loop (`mov (%rdx),%rsi; cmp %rcx,%rsi; jne .-3` at eboot+0x1152b7e3) after 1 flip. The
    // guest never reached a second present. Sharing the DCB builder unblocks the boot to its profile
    // menu. ABI verified against the DCB sibling by the num_dwords guard below staying silent across
    // a full boot: a shifted ABI would land garbage in a5 and trip the loud REJECT.
    // CONFIDENCE: MED (matches the five ACB builders above; sceAgcAcbDmaData is the known exception
    // that needed its own shifted-ABI handler, so re-check if a title ever trips the reject here).
    RN("eZ4+17OQz4Q", agc_dcb_write_data);        // sceAgcAcbWriteData
    // Indirect-register patch helpers (SetAddress patches cmd[2..3]; AddRegisters patches cmd[1]).
    // Per register class, so each patcher can verify the packet's own header sub-op before writing
    // (#1650) — a single shared handler cannot, because the class is carried by the NID alone.
    RN("vcmNN+AAXnY", agc_patch_set_address_cx); RN("d-6uF9sZDIU", agc_patch_add_registers_cx); // Cx
    RN("Qrj4c+61z4A", agc_patch_set_address_sh); RN("z2duB-hHQSM", agc_patch_add_registers_sh); // Sh
    RN("6lNcCp+fxi4", agc_patch_set_address_uc); RN("vRoArM9zaIk", agc_patch_add_registers_uc); // Uc
    // ...PatchSetNumRegisters: the SET (non-accumulating) count patcher of the same family (#305).
    RN("whb1RL7K4Ss", agc_patch_set_num_registers_cx);   // sceAgcSetCxRegIndirectPatchSetNumRegisters
    RN("nCUgItdN2ms", agc_patch_set_num_registers_sh);   // sceAgcSetShRegIndirectPatchSetNumRegisters
    RN("fRG-JOH5+sI", agc_patch_set_num_registers_uc);   // sceAgcSetUcRegIndirectPatchSetNumRegisters
    RN("LtTouSCZjHM", agc_cb_nop);              // sceAgcCbNop — append padding dwords (#117)
    // Sync-packet address patchers + compute dispatch (issue #213 — the DOLL per-draw fence
    // cluster; RE write-up at each handler). These OVERRIDE the glog no-op thunks (map insert
    // order: register_agc_hle runs after the glog registration, same as WmAc2MEj6Io).
    RN("fPSCdQxgpSw", agc_patch_write_data_addr);    // WriteData packet: set destination address
    RN("3KDcnM3lrcU", agc_patch_wait_reg_mem_addr);  // WaitRegMem packet: set label address
    RN("0fWWK5uG9rQ", agc_patch_release_mem_addr);   // ReleaseMem packet: set label address
    RN("k3GhuSNmBLU", agc_cb_dispatch);              // sceAgcCbDispatch (dimensions x/y/z, modifier)
    RN("RmaJwLtc8rY", agc_dcb_set_base_indirect_args);       // graphics/compute indirect base
    RN("u2T2DiA5hRI", agc_dcb_stall_command_buffer_parser); // parser visibility barrier
    RN("ypVBz4uPKcQ", agc_dcb_draw_index_indirect_multi);
    RN("kUlvghKs-mA", agc_dcb_draw_indirect_multi);
    RN("1rZSWUv1IRc", agc_dcb_copy_data);
    RN("qzMN2XKGA4k", agc_acb_copy_data);
    RN("t1vNu082-jM", agc_dcb_draw_index_indirect);         // indexed indirect draw
    RN("1q1titRBL6o", agc_dcb_draw_indirect);               // sceAgcDcbDrawIndirect (#2929)
    RN("CtB+A9-VxO0", agc_dcb_dispatch_indirect);           // sceAgcDcbDispatchIndirect (offset)
    RN("j3EtxFkSIhQ", agc_acb_dispatch_indirect);           // sceAgcAcbDispatchIndirect (address)
    RN("WmAc2MEj6Io", agc_dcb_dma_data);        // sceAgcDcbDmaData — append DMA_DATA packet (#117/#312)
    RN("-RnpfpxIhec", agc_acb_dma_data);        // sceAgcAcbDmaData — async-compute sibling (#312)
    RN("IxYiarKlXxM", agc_patch_dma_data_dst);  // sceAgcDmaDataPatchSetDstAddressOrOffset
    RN("cdDRpqcFGbU", agc_patch_dma_data_src);  // sceAgcDmaDataPatchSetSrcAddressOrOffsetOrImmediate
    RN("YUeqkyT7mEQ", agc_dcb_set_flip);        // sceAgcDcbSetFlip (Kyty LibGraphicsDriver.cpp:98)
    // Completion labels stay private until the handler has returned into its generated import
    // trampoline. This per-NID checkpoint ends the submit scope immediately before guest return.
    RN_SUBMIT("UglJIZjGssM", agc_driver_submit_dcb);   // sceAgcDriverSubmitDcb -> CommandProcessor replay
    RN_SUBMIT("gSRnr79F8tQ", agc_driver_submit_acb);   // sceAgcDriverSubmitAcb -> ordered compute replay
    RN_SUBMIT_NAMED("6UzEidRZwkg", agc_driver_submit_multi_dcbs, "sceAgcDriverSubmitMultiDcbs");
    RN_SUBMIT_NAMED("HF3YllT3mXU", agc_driver_submit_multi_acbs, "sceAgcDriverSubmitMultiAcbs");
    // sceAgcCbBranch and its family (#2173, #4540). The branch is a builder, not a submit, so it
    // carries no submit-scope return hook. It takes twelve arguments, so its handler is guest-ABI:
    // see agc_cb_branch for why neither the (HleFn) cast nor a declared signature reaches all twelve
    // on Windows.
    // GetSize is registered in the same change as the packet, as the #1756 rule requires: a guest
    // that asks reserves exactly the 0x38 bytes the builder writes.
    Hle::register_guest_abi("w1KFAHVqpaU", agc_cb_branch, "sceAgcCbBranch");
    Hle::register_fn("uZW-mqsxkrM", (HleFn)agc_cb_branch_get_size, "sceAgcCbBranchGetSize");
    Hle::register_fn("GXBlM-ekzrI", (HleFn)agc_branch_patch_set_compare_address,
                     "sceAgcBranchPatchSetCompareAddress");
    Hle::register_fn("xb8VgcXQhvI", (HleFn)agc_branch_patch_set_then_target,
                     "sceAgcBranchPatchSetThenTarget");
    Hle::register_fn("QmfvaYpsOcI", (HleFn)agc_branch_patch_set_else_target,
                     "sceAgcBranchPatchSetElseTarget");
#undef RN_SUBMIT_NAMED
#undef RN_SUBMIT
#undef RN
}

}  // namespace prosper
