// exec_image_win.cpp — Windows host backing for the guest-execution substrate.
//
// The Windows sibling of exec_image_linux.cpp. It implements the same exec_image.hpp contract with
// Win32 primitives instead of POSIX: VirtualAlloc for fixed-address guest mappings, a Vectored
// Exception Handler (VEH) instead of a SIGSEGV/SIGILL handler, and CONTEXT register access instead
// of ucontext. The guest is System V AMD64; the host is Microsoft x64. Emitted import stubs marshal
// guest calls into the host ABI, and prosper_call_guest_sysv marshals host calls into the guest ABI.
//
// STATUS (2026-07-14): runtime-verified through repeated GC cycles and the native live Vulkan
// renderer. Remaining work is tracked in docs/platforms/PORTING.md "Windows", including physical-memory
// alias fidelity, float/XMM import arguments, and deeper frontend/gameplay validation. Diagnostics
// that depend on Linux perf_event / ptrace (PROSPER_HWBP/HWWATCH/PEEK/DUMPAT) remain absent. A small
// one-shot int3 logger (`PROSPER_WIN_BP=off[,off...]`) is available for native branch-order probes.
#ifdef _WIN32

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00   // GetCurrentThreadStackLimits (Windows 8+)
#endif

#include "host/image/exec_image.hpp"
#include "host/image/process_entry.hpp"
#include "host/image/module_start_params.hpp"
#include "host/image/guest_executable.hpp"
#include "host/image/runtime_module_load.hpp"
#include "host/image/stub_append_batch.hpp"
#include "host/image/win_data_watch.hpp"
#include "host/fault/rbp_chain.hpp"   // guest_frames_from_rbp: the shared frame-pointer walk
#include "host/fault/guest_stack_scan.hpp"   // the scan-based sibling, shared by both platforms
#include "host/fault/win_recovery.hpp"
#include "host/platform/off_stack_faults.hpp"
#include "host/platform/immortal.hpp"   // #2613: registries a guest thread can reach after exit()
#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "host/tls/thread_pointer_load.hpp"
#include "host/x86/monitorx.hpp"
#include "host/x86/sse4a.hpp"
#include "host/x86/x86_read_decode.hpp"
#include "hle/dispatch/nid.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/import_data_seed.hpp"   // #3529: initial value of an unresolved DATA import
#include "host/abi/sysv_ms_bridge.hpp"    // #2955: signature-driven SysV->MS x64 import bridge
#include "host/image/boot_program.hpp"   // #1659: shared guest-module labelling (BOOT_* bases)
#include "host/symbols/il2cpp_symbols.hpp" // #2551: name the C# method containing an IL2CPP address

#include <windows.h>
#include <bcrypt.h>
#include <pthread.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <iterator>
#include <map>
#include <mutex>
#include <atomic>
#include <limits>
#include <string>
#include <vector>

// Host→guest SysV call trampoline. The guest is System V AMD64; the host is Microsoft x64. On
// Linux/macOS a GuestInitFn is tagged __attribute__((sysv_abi)) so the compiler marshals the call,
// but on Windows that attribute breaks MinGW SEH unwinding and PROSPER_SYSV_ABI is empty — so a
// plain C call `((GuestInitFn)f)(argc, argp)` passes args in the MS x64 registers (rcx/rdx) while
// the guest reads the SysV registers (rdi/rsi). The guest then acts on garbage argc/argp and jumps
// wild (observed: a module_start crash landing in host data). This shim moves argc→rdi, argp→rsi
// (SysV) and calls the guest, saving the MS x64 callee-saved registers the SysV callee is free to
// clobber (rsi, rdi, and xmm6–xmm15); rbx/rbp/r12–r15 are callee-saved in both ABIs. Returns the
// guest's rax. run_entry does the equivalent inline (it jmp's and never returns); this is the
// call-and-return path used for the init/module_start functions.
extern "C" uint64_t prosper_call_guest_sysv(uint64_t fn, uint64_t argc, uint64_t argp);
extern "C" uint64_t prosper_call_guest_sysv4(uint64_t fn, uint64_t a0, uint64_t a1,
                                               uint64_t a2, uint64_t a3);
__asm__(
    ".text\n"
    ".p2align 4\n"
    ".globl prosper_call_guest_sysv\n"
    "prosper_call_guest_sysv:\n"
    "    pushq %rbp\n"
    "    movq  %rsp, %rbp\n"
    "    pushq %rsi\n"
    "    pushq %rdi\n"
    "    subq  $176, %rsp\n"           // 10*16 for xmm6-15 (+16 slack); keeps rsp 16-aligned at the call
    "    movaps %xmm6,    0(%rsp)\n"
    "    movaps %xmm7,   16(%rsp)\n"
    "    movaps %xmm8,   32(%rsp)\n"
    "    movaps %xmm9,   48(%rsp)\n"
    "    movaps %xmm10,  64(%rsp)\n"
    "    movaps %xmm11,  80(%rsp)\n"
    "    movaps %xmm12,  96(%rsp)\n"
    "    movaps %xmm13, 112(%rsp)\n"
    "    movaps %xmm14, 128(%rsp)\n"
    "    movaps %xmm15, 144(%rsp)\n"
    "    movq  %rcx, %rax\n"           // MS x64: rcx=fn, rdx=argc, r8=argp
    "    movq  %rdx, %rdi\n"           // argc -> SysV arg0
    "    movq  %r8,  %rsi\n"           // argp -> SysV arg1
    "    callq *%rax\n"
    "    movaps    0(%rsp), %xmm6\n"
    "    movaps   16(%rsp), %xmm7\n"
    "    movaps   32(%rsp), %xmm8\n"
    "    movaps   48(%rsp), %xmm9\n"
    "    movaps   64(%rsp), %xmm10\n"
    "    movaps   80(%rsp), %xmm11\n"
    "    movaps   96(%rsp), %xmm12\n"
    "    movaps  112(%rsp), %xmm13\n"
    "    movaps  128(%rsp), %xmm14\n"
    "    movaps  144(%rsp), %xmm15\n"
    "    addq  $176, %rsp\n"
    "    popq  %rdi\n"
    "    popq  %rsi\n"
    "    popq  %rbp\n"
    "    retq\n"
);

// Four-argument host->guest bridge used by registered Sony callbacks.  Microsoft x64 passes
// fn/a0/a1/a2 in rcx/rdx/r8/r9 and a3 at [entry-rsp+0x28]; the PS5 callback reads the four payload
// arguments from rdi/rsi/rdx/rcx.  Preserve every register that is nonvolatile to the Windows caller
// but volatile to a SysV callee, exactly as the two-argument module-init bridge above does.
__asm__(".text\n"
        ".p2align 4\n"
        ".globl prosper_call_guest_sysv4\n"
        "prosper_call_guest_sysv4:\n"
        "    pushq %rbp\n"
        "    movq  %rsp, %rbp\n"
        "    pushq %rsi\n"
        "    pushq %rdi\n"
        "    subq  $176, %rsp\n"
        "    movaps %xmm6,    0(%rsp)\n"
        "    movaps %xmm7,   16(%rsp)\n"
        "    movaps %xmm8,   32(%rsp)\n"
        "    movaps %xmm9,   48(%rsp)\n"
        "    movaps %xmm10,  64(%rsp)\n"
        "    movaps %xmm11,  80(%rsp)\n"
        "    movaps %xmm12,  96(%rsp)\n"
        "    movaps %xmm13, 112(%rsp)\n"
        "    movaps %xmm14, 128(%rsp)\n"
        "    movaps %xmm15, 144(%rsp)\n"
        "    movq  %rcx, %rax\n"   // callback address
        "    movq  %r9,  %r10\n"   // save a2 before r9 is reused
        "    movq  %rdx, %rdi\n"   // a0 -> SysV rdi
        "    movq  %r8,  %rsi\n"   // a1 -> SysV rsi
        "    movq  %r10, %rdx\n"   // a2 -> SysV rdx
        "    movq  48(%rbp), %rcx\n"   // a3 -> SysV rcx (5th MS argument)
        "    xorl  %ebp, %ebp\n"   // where the guest's own stack walker stops
        "    callq *%rax\n"
        "    movaps    0(%rsp), %xmm6\n"
        "    movaps   16(%rsp), %xmm7\n"
        "    movaps   32(%rsp), %xmm8\n"
        "    movaps   48(%rsp), %xmm9\n"
        "    movaps   64(%rsp), %xmm10\n"
        "    movaps   80(%rsp), %xmm11\n"
        "    movaps   96(%rsp), %xmm12\n"
        "    movaps  112(%rsp), %xmm13\n"
        "    movaps  128(%rsp), %xmm14\n"
        "    movaps  144(%rsp), %xmm15\n"
        "    addq  $176, %rsp\n"
        "    popq  %rdi\n"
        "    popq  %rsi\n"
        "    popq  %rbp\n"
        "    retq\n");

namespace prosper {

namespace {
// #2613 static-destruction ordering canary. Declared BEFORE every registry in this file, so the
// reverse-order static destruction pass destroys it AFTER all of them: once this flag reads true,
// every object in this translation unit that still had a static destructor has already run it.
// tests/host/image/test_exit_registry_lifetime.cpp reads it to prove its own exit-time probe really ran after
// this TU's destruction. Constant-initialized atomic: no dynamic init, no destructor.
std::atomic<bool> g_exec_image_statics_destroyed{false};
struct ExecImageDestructionCanary {
    ExecImageDestructionCanary() noexcept {
        g_exec_image_statics_destroyed.store(false, std::memory_order_relaxed);
    }
    ~ExecImageDestructionCanary() {
        g_exec_image_statics_destroyed.store(true, std::memory_order_release);
    }
};
ExecImageDestructionCanary g_exec_image_destruction_canary;

std::atomic<GuestExecutionThreadEnterTestHook> g_guest_execution_enter_test_hook{nullptr};
std::atomic<void*> g_guest_execution_enter_test_opaque{nullptr};
}

// A guest function pointer: called by host code (init arrays, entry) but obeys the guest's SysV ABI.
using GuestInitFn = PROSPER_SYSV_ABI void (*)(uint64_t argc, uint64_t argp);

namespace {
    uint64_t g_base = 0, g_stub_base = 0, g_stub_size = 0, g_nstubs = 0;
    // Import-DATA aperture (#3529): base, per-slot stride and how many slots are committed.
    uint64_t g_data_base = 0, g_data_stride = 0, g_ndata = 0;
    uint64_t g_image_end = 0;   // g_base + max_vaddr: end of the guest module's mapped range
    // PROSPER_NULL_PAGE: back low-address null-field READS with zero (parity with the Linux SIGSEGV
    // handler). Windows reserves the bottom 64 KiB [0,0x10000) as the null dead-zone and VirtualAlloc
    // cannot map it, so instead of committing a zero page we emulate the faulting read (zero the
    // destination register, advance past the instruction). Set once; default off, matching Linux.
    const bool g_null_page = getenv("PROSPER_NULL_PAGE") != nullptr;
    volatile long g_null_page_count = 0;
    // Diagnostic switches consulted from several sites below: one helper per switch. Each call
    // reads the environment LIVE, exactly as the call sites did before, so a test that arms the
    // switch with _putenv_s after an earlier load still sees it. Caching would change semantics
    // (src/diagnostics/env_cache.hpp) and a function-local static is invisible to
    // tools/env/check_cached_env.py; these are cold boot and module-load paths, so stay live.
    bool sse4a_log_enabled() {
        return getenv("PROSPER_SSE4A_LOG") != nullptr;
    }
    bool stubdump_enabled() {
        return getenv("PROSPER_STUBDUMP") != nullptr;
    }
    NidDb*   g_nid_db = nullptr;

    // Per-thread recovery point. A guest fault on the armed thread is turned into a longjmp back to
    // run_entry / run_guest_inits (see the VEH). thread_local is correct: the VEH runs on the
    // faulting thread. Keyed implicitly by being thread_local (no tid needed, unlike the Linux path
    // which must dodge a guest %fs — Windows has no guest %fs swap).
    //
    // We use an explicit native no-unwind recovery bridge, NOT the CRT setjmp/longjmp. The Windows CRT
    // longjmp performs a full SEH stack UNWIND (RtlUnwindEx) from the longjmp site back to the setjmp
    // frame. Our recovery longjmps ACROSS a guest frame and the hand-written prosper_call_guest_sysv
    // trampoline — neither has Windows .pdata/.xdata unwind info — so RtlUnwindEx walks into frames it
    // cannot describe and blows the stack (STATUS_STACK_OVERFLOW 0xC00000FD) instead of recovering.
    // Compiler builtins are not a portable replacement: native Clang saves an unbiased frame address
    // but restores it directly into the biased Windows RBP (#4265). Save actual host registers instead.
    thread_local host::WinRecoveryState t_recovery;
    thread_local volatile int t_armed = 0;

    // Fault state latched by the VEH for the BootResult / init-fault report (single-threaded boot use).
    volatile int g_trap_kind = 0;   // 0 none, 2 access-violation, 3 illegal-instruction
    uint64_t g_fault_addr = 0, g_fault_rip = 0;
    uint64_t g_rax=0,g_rbx=0,g_rcx=0,g_rdx=0,g_rsi=0,g_rdi=0,g_rbp=0,g_rsp=0;
    uint64_t g_r8=0,g_r9=0,g_r10=0,g_r11=0,g_r12=0,g_r13=0,g_r14=0,g_r15=0;

    struct WinDiagBreakpoint {
        uint64_t addr = 0;
        uint8_t original = 0;
        volatile LONG armed = 0;
    };
    WinDiagBreakpoint g_diag_bps[16];
    size_t g_diag_bp_count = 0;
    bool g_diag_bp_repeat = false;
    thread_local WinDiagBreakpoint* t_diag_bp_rearm = nullptr;

    // Intel hosts raise #UD for every AMD SSE4a instruction. A dense animation-unpack loop in
    // Astro contains 48 EXTRQs per iteration. More importantly, Windows builds the #UD dispatch
    // frame below the interrupted RSP and can overwrite the guest's SysV red zone before VEH runs.
    // Translate register-form EXTRQs into a nearby code cache before guest entry. Five-byte forms
    // detour directly; four-byte forms consume a bounded fail-closed VEX/EXTRQ suffix and give every
    // overwritten instruction boundary its own exception-free near-jump entry.
    constexpr size_t kSse4aFastpathCacheSize = 4 * 1024 * 1024;
    constexpr size_t kSse4aFastpathSlotSize = 1024;
    constexpr size_t kSse4aFastpathMaxPatches = 8192;
    constexpr size_t kSse4aFastpathMaxChain = 8;
    uint8_t* g_sse4a_fastpath_cache = nullptr;
    size_t g_sse4a_fastpath_used = 0;
    uint8_t* g_sse4a_chain_cache = nullptr;
    size_t g_sse4a_chain_used = 0;
    uint64_t g_sse4a_fastpath_sites[kSse4aFastpathMaxPatches]{};
    volatile LONG g_sse4a_fastpath_count = 0;

    // Astro Bot PPSA21564's EXTRQs live in two unwind-described vector-unpack functions. GNU objdump
    // independently confirms every address below as an instruction boundary. The exact function
    // digests prevent these offsets from ever being applied to another build: load-time x86 rewriting
    // must use a verified manifest, never a byte-pattern scan through arbitrary executable data.
    // CONFIDENCE: HIGH (exact guest disassembly + SHA-256 identity + live first-level execution).
    constexpr uint64_t kAstroSse4aSites[] = {
        0x82e6, 0x82ef, 0x82f4, 0x830b, 0x8348, 0x838f, 0x83e1, 0x83e6,
        0x8405, 0x841d, 0x842e, 0x8480, 0x849b, 0x84b1, 0x84ba, 0x8516,
        0x88b3, 0x88b8, 0x88d1, 0x88e0, 0x8917, 0x891c, 0x8963, 0x8968,
        0x899c, 0x89a1, 0x89cd, 0x89de, 0x89e8, 0x8a10, 0x8a45, 0x8a50,
        0x8a5b, 0x8aa5, 0x8ab0, 0x8aed, 0x8af8, 0x8b05, 0x8b1f, 0x8b42,
        0x8b58, 0x8b77, 0x8b7c, 0x8b9d, 0x8ba8, 0x8bd4, 0x8be2, 0x8c0e,
        0xacbb, 0xacc6, 0xacd7, 0xad02, 0xad3a, 0xad6f, 0xad9a, 0xade2,
        0xae00, 0xae0e, 0xae17, 0xae25, 0xae37, 0xae66, 0xaeb1, 0xaee8,
        0xb15c, 0xb167, 0xb187, 0xb196, 0xb1c8, 0xb1cc, 0xb20f, 0xb213,
        0xb23d, 0xb251, 0xb265, 0xb278, 0xb280, 0xb2ab, 0xb2b6, 0xb2cf,
        0xb4d2, 0xb4db, 0xb4e4, 0xb4e9, 0xb4f8, 0xb50c, 0xb52d, 0xb531,
        0xb549, 0xb557, 0xb55c, 0xb565, 0xb56e, 0xb577, 0xb57c, 0xb593,
    };
    struct Sse4aManifestRange {
        uint64_t vaddr;
        size_t size;
        uint8_t sha256[32];
    };
    constexpr Sse4aManifestRange kAstroSse4aRanges[] = {
        {0x76e0, 0x1bd0,
         {0x52,0xc9,0x9c,0xad,0x71,0xe4,0xd1,0xa5,0xdb,0x75,0xfd,0x76,0x0c,0x6f,0x0b,0x41,
          0xe6,0x41,0xb4,0x52,0x5f,0xea,0x6f,0x86,0x8d,0xaa,0x7d,0x47,0x24,0x5d,0x0b,0x63}},
        {0xa250, 0x1680,
         {0xf8,0x2a,0x12,0x11,0x03,0x76,0x4b,0x6d,0x19,0x2f,0xa6,0x10,0x7e,0x25,0x4a,0xc4,
          0x85,0x8a,0x4c,0x6b,0x01,0xb6,0x82,0x45,0x4b,0x1b,0x32,0x79,0x7e,0x7b,0x15,0xbd}},
    };

    // Thread-stack registry (portable; mirrors the Linux one) so GC/thread code gets real bounds.
    // #2613: immortal — win_thread_trampoline's tail calls unregister_thread_stack() while the
    // process may already be running its exit handlers. See host/immortal.hpp.
    Immortal<std::map<uint64_t, std::pair<uint64_t, uint64_t>>> g_stacks;
    Immortal<std::mutex> g_smx;
    static_assert(std::is_trivially_destructible_v<decltype(g_stacks)> &&
                  std::is_trivially_destructible_v<decltype(g_smx)>,
                  "#2613: the guest thread-stack registry must register no static destructor -- a "
                  "guest thread reaches it from the trampoline tail while the process is exiting");

    // Module initialization may attach a frontend-owned thread to IL2CPP before run_entry switches
    // to its dedicated guest stack. Keep the init thread's native stack registered for that
    // thread's lifetime, then remove it before Windows can recycle the native TID.
    struct InitThreadStackRegistration {
        uint64_t native_tid = 0;
        ~InitThreadStackRegistration() {
            if (!native_tid) return;
            std::lock_guard<std::mutex> lk(*g_smx);
            g_stacks->erase(native_tid);
        }
    };
    thread_local InitThreadStackRegistration t_init_stack_registration;

    std::vector<std::pair<uint64_t, uint64_t>> g_modstart_param_ranges;
    ModuleStartDescriptor g_modstart_desc = kModuleStartDescriptor;

    inline uint64_t cur_tid() { return (uint64_t)GetCurrentThreadId(); }
    inline uint64_t page_up(uint64_t v) { return (v + 0xfffull) & ~0xfffull; }

    // The unimplemented-import stub's return checkpoint: stash rax, run the pending-guest-exception
    // hook, restore rax. prosper_on_unimpl returns an integer and takes no float, so this local copy
    // needs none of the signature handling the real bridge does.
    size_t emit_hle_return_checkpoint(uint8_t* p, uint64_t return_hook = 0) {
        size_t o = 0;
        p[o++] = 0x48; p[o++] = 0x89; p[o++] = 0x44; p[o++] = 0x24; p[o++] = 0x20;
                                                                        // mov [rsp+0x20],rax
        const uint64_t checkpoint = (uint64_t)(uintptr_t)&dispatch_pending_guest_exception;
        p[o++] = 0x49; p[o++] = 0xBB; memcpy(p + o, &checkpoint, 8); o += 8;
                                                                        // movabs r11,checkpoint
        p[o++] = 0x41; p[o++] = 0xFF; p[o++] = 0xD3;                    // call r11
        if (return_hook) {
            p[o++] = 0x49; p[o++] = 0xBB; memcpy(p + o, &return_hook, 8); o += 8;
                                                                        // movabs r11,return_hook
            p[o++] = 0x41; p[o++] = 0xFF; p[o++] = 0xD3;                // call r11
        }
        p[o++] = 0x48; p[o++] = 0x8B; p[o++] = 0x44; p[o++] = 0x24; p[o++] = 0x20;
                                                                        // mov rax,[rsp+0x20]
        return o;
    }
    // Import-stub machine code. Unlike Linux (where host ABI == guest SysV, so the stub is a bare
    // tail-jump with args intact), Windows handlers are Microsoft x64, so the stub is a TRAMPOLINE
    // that re-places the guest's SysV arguments before calling the handler. The bytes themselves are
    // chosen by host/abi/sysv_ms_bridge.cpp, which is compiled on every platform so the placement
    // rules can be asserted and EXECUTED by a test that does not need a Windows host (#2955); the
    // registry supplies the handler's declared signature, without which a floating-point argument —
    // and every argument after it — cannot be placed at all.
    size_t emit_impl(uint8_t* p, uint64_t fn, uint64_t return_hook,
                     const abi::CallSignature& signature, bool guest_abi) {
        abi::BridgeParams params;
        params.handler     = fn;
        params.checkpoint  = (uint64_t)(uintptr_t)&dispatch_pending_guest_exception;
        params.return_hook = return_hook;
        params.guest_abi   = guest_abi;
        params.signature   = signature;
        return abi::emit_sysv_to_ms_bridge(p, params);
    }
    size_t emit_unimpl(uint8_t* p, uint32_t idx, uint64_t fn) {
        size_t o = 0;
        p[o++] = 0x48; p[o++] = 0x83; p[o++] = 0xEC; p[o++] = 0x28;    // sub rsp,0x28 (shadow + align)
        p[o++] = 0x48; p[o++] = 0x8B; p[o++] = 0x54; p[o++] = 0x24; p[o++] = 0x28;
                                                                        // mov rdx,[rsp+0x28] (guest return)
        p[o++] = 0x4C; p[o++] = 0x8D; p[o++] = 0x44; p[o++] = 0x24; p[o++] = 0x28;
                                                                        // lea r8,[rsp+0x28] (guest rsp)
        p[o++] = 0xB9; memcpy(p + o, &idx, 4); o += 4;                 // mov ecx,idx  (MS 1st arg)
        p[o++] = 0x48; p[o++] = 0xB8; memcpy(p + o, &fn, 8); o += 8;   // movabs rax,fn
        p[o++] = 0xFF; p[o++] = 0xD0;                                  // call rax  (prosper_on_unimpl)
        o += emit_hle_return_checkpoint(p + o);
        p[o++] = 0x48; p[o++] = 0x83; p[o++] = 0xC4; p[o++] = 0x28;    // add rsp,0x28
        p[o++] = 0xC3;                                                 // ret
        return o;
    }

    // Is [addr] readable right now? VirtualQuery-based, so the fault reporter never nests a fault.
    bool addr_readable(uint64_t addr) {
        MEMORY_BASIC_INFORMATION mbi;
        if (!VirtualQuery((LPCVOID)(uintptr_t)addr, &mbi, sizeof mbi)) return false;
        if (mbi.State != MEM_COMMIT) return false;
        DWORD ok = PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE
                 | PAGE_WRITECOPY | PAGE_EXECUTE_WRITECOPY;
        return (mbi.Protect & ok) != 0 && !(mbi.Protect & PAGE_GUARD);
    }
    void arm_diag_breakpoints() {
        static bool initialized = false;
        if (initialized) return;
        initialized = true;
        const char* spec = getenv("PROSPER_WIN_BP");
        if (!spec || !*spec) return;
        g_diag_bp_repeat = getenv("PROSPER_WIN_BP_REPEAT") != nullptr;
        const char* p = spec;
        while (*p && g_diag_bp_count < sizeof(g_diag_bps) / sizeof(g_diag_bps[0])) {
            char* end = nullptr;
            uint64_t addr = strtoull(p, &end, 0);
            if (end == p) break;
            if (addr < g_base) addr += g_base;  // match Linux PROSPER_BP's eboot-offset convention
            if (addr_readable(addr)) {
                WinDiagBreakpoint& bp = g_diag_bps[g_diag_bp_count++];
                bp.addr = addr;
                bp.original = *(uint8_t*)(uintptr_t)addr;
                *(uint8_t*)(uintptr_t)addr = 0xcc;
                FlushInstructionCache(GetCurrentProcess(), (const void*)(uintptr_t)addr, 1);
                InterlockedExchange(&bp.armed, 1);
                fprintf(stderr, "[winbp] armed at eboot+0x%llx\n",
                        (unsigned long long)(addr - g_base));
            }
            p = end;
            while (*p == ',' || *p == ';' || *p == ' ') ++p;
        }
    }
    bool addr_executable(uint64_t addr) {
        MEMORY_BASIC_INFORMATION mbi;
        if (!VirtualQuery((LPCVOID)(uintptr_t)addr, &mbi, sizeof mbi)) return false;
        if (mbi.State != MEM_COMMIT || (mbi.Protect & PAGE_GUARD)) return false;
        const DWORD protection = mbi.Protect & 0xff;
        return protection == PAGE_EXECUTE || protection == PAGE_EXECUTE_READ ||
               protection == PAGE_EXECUTE_READWRITE || protection == PAGE_EXECUTE_WRITECOPY;
    }

    // Does the instruction at p carry an %fs segment-override prefix (0x64)? Scans the legacy
    // prefixes and REX; stops at the opcode. Used to tell a drifted-guest-%fs fault (Windows zeroed
    // the FS base at a kernel transition) apart from a genuine fault, so we only retry fs accesses.
    bool insn_is_fs_relative(const uint8_t* p) {
        for (int i = 0; i < 8; i++) {
            uint8_t b = p[i];
            if (b == 0x64) return true;                               // fs override
            if (b==0x66||b==0x67||b==0xF0||b==0xF2||b==0xF3||         // opnd/addr size, lock, rep
                b==0x2E||b==0x36||b==0x3E||b==0x26||b==0x65) continue; // other segment overrides
            if ((b & 0xF0) == 0x40) continue;                        // REX
            return false;                                            // opcode reached; no fs prefix
        }
        return false;
    }
    void dump_fault_bytes(uint64_t start, int n) {
        for (int i = 0; i < n; i++) {
            uint64_t a = start + i;
            if (addr_readable(a)) fprintf(stderr, " %02x", *(const uint8_t*)(uintptr_t)a);
            else { fprintf(stderr, " (unmapped@0x%llx)", (unsigned long long)a); return; }
        }
    }
    std::string trap_detail() {
        char b[256];
        const char* knd = g_trap_kind == 3 ? "ILLEGAL-INSN" : "ACCESS-VIOLATION";
        // Attribute the fault rip. A rip inside the guest module maps to eboot+off; a rip OUTSIDE it is
        // host code (an HLE handler / renderer callback the guest called into) — resolve it against its
        // own loaded module so the offset is addr2line-able (guest-base subtraction would be nonsense).
        if (g_base && g_fault_rip >= g_base && (!g_image_end || g_fault_rip < g_image_end)) {
            snprintf(b, sizeof b, "%s at addr=0x%llx  rip=0x%llx (eboot+0x%llx)", knd,
                     (unsigned long long)g_fault_addr, (unsigned long long)g_fault_rip,
                     (unsigned long long)(g_fault_rip - g_base));
        } else {
            HMODULE hmod = nullptr;
            char modname[MAX_PATH] = {0};
            if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                   GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                   (LPCSTR)(uintptr_t)g_fault_rip, &hmod) && hmod) {
                char full[MAX_PATH] = {0};
                if (GetModuleFileNameA(hmod, full, sizeof full)) {
                    const char* bn = strrchr(full, '\\');
                    snprintf(modname, sizeof modname, "%s", bn ? bn + 1 : full);
                }
                snprintf(b, sizeof b, "%s at addr=0x%llx  rip=0x%llx (host %s+0x%llx)", knd,
                         (unsigned long long)g_fault_addr, (unsigned long long)g_fault_rip,
                         modname[0] ? modname : "?", (unsigned long long)(g_fault_rip - (uintptr_t)hmod));
            } else {
                snprintf(b, sizeof b, "%s at addr=0x%llx  rip=0x%llx (host, unresolved)", knd,
                         (unsigned long long)g_fault_addr, (unsigned long long)g_fault_rip);
            }
        }
        return b;
    }

    // PROSPER_NULL_PAGE (Windows): emulate a low-address (<64 KiB) DATA READ as returning zero, so the
    // guest's null-terminated chain walks (e.g. UE's frame-pointer backtrace / init parse loops that
    // read [null+off] and test for 0) proceed exactly as they do on Linux with a mmap'd zero page.
    // Windows cannot map the reserved null dead-zone, so we decode the faulting instruction and zero its
    // destination register instead. Handles ONLY the forms where writing the FULL destination to zero is
    // provably correct: `mov r32/r64, [mem]` (0x8B, 32-bit zero-extends, 64-bit with REX.W) and
    // movzx/movsx r, r/m8|16 (0F B6/B7/BE/BF — always full-width dest). 16-bit (0x66) and 8-bit (0x8A)
    // partial-register forms, writes, execute-at-null, and any unrecognized opcode fall through to the
    // normal fault path — so a genuine wild read is never silently masked. Returns true if it emulated.
    bool try_emulate_null_read(CONTEXT* c, uint64_t fault_addr, ULONG access_type) {
        if (!g_null_page) return false;
        if (access_type != 0) return false;               // reads only (1=write, 8=execute must still fault)
        if (fault_addr >= 0x10000ull) return false;       // only the 16 low pages, like Linux
        if (fault_addr == c->Rip) return false;           // instruction fetch at null is a real endpoint
        const uint8_t* p = (const uint8_t*)(uintptr_t)c->Rip;
        if (!addr_readable((uint64_t)(uintptr_t)p)) return false;
        int reg = 0, insn_len = 0;
        // Decode via the shared, unit-tested x86 read decoder (only forms where zeroing the full dest is
        // correct for a zero source). 15 = max x86-64 instruction length; Rip is executable so it is mapped.
        if (!decode_low_read_dest(p, 15, &reg, &insn_len)) return false;
        // Zero the full destination register (correct for REX.W/32-bit mov and movzx/movsx of a 0 source).
        DWORD64* creg[16] = { &c->Rax, &c->Rcx, &c->Rdx, &c->Rbx, &c->Rsp, &c->Rbp, &c->Rsi, &c->Rdi,
                              &c->R8, &c->R9, &c->R10, &c->R11, &c->R12, &c->R13, &c->R14, &c->R15 };
        *creg[reg] = 0;
        c->Rip += (uint64_t)insn_len;
        long n = InterlockedIncrement(&g_null_page_count);
        if (getenv("PROSPER_NULL_PAGE_LOG") && n <= 64) {
            uint64_t off = (g_base && c->Rip >= g_base && (!g_image_end || c->Rip < g_image_end))
                         ? c->Rip - g_base : 0;
            fprintf(stderr, "[nullpage] #%ld addr=0x%llx rip=eboot+0x%llx (read->0)\n",
                    n, (unsigned long long)fault_addr, (unsigned long long)off);
        }
        return true;
    }

    // AMD SSE4a INSERTQ/EXTRQ emulation (used by the PS5 guest; #UD on Intel hosts and the Intel ISA
    // exposed by Rosetta). Decode from Rip, mutate the xmm regs in CONTEXT, advance Rip. Mirrors the
    // Linux emulator but reads/writes CONTEXT.Xmm* instead of fpregs. The load-time EXTRQ translator
    // below avoids this live-exception path for primary-image sites on Windows.
    bool try_emulate_sse4a(CONTEXT* c, size_t* decoded_size = nullptr) {
        const uint8_t* p = (const uint8_t*)(uintptr_t)c->Rip;
        if (!addr_readable(c->Rip)) return false;
        size_t i = 0; uint8_t pfx = 0, rex = 0;
        if (p[i] == 0x66 || p[i] == 0xF2) pfx = p[i++];
        if ((p[i] & 0xF0) == 0x40) rex = p[i++];
        if (p[i++] != 0x0F) return false;
        uint8_t op = p[i++];
        if (op != 0x78 && op != 0x79) return false;
        uint8_t modrm = p[i++];
        if ((modrm >> 6) != 3) return false;
        int reg = ((modrm >> 3) & 7) | ((rex & 4) ? 8 : 0);
        int rm  = (modrm & 7)       | ((rex & 1) ? 8 : 0);
        M128A* xmm = &c->FltSave.XmmRegisters[0];   // 16 x {Low, High}
        auto lo  = [&](int n) { return (uint64_t)xmm[n].Low; };
        auto set = [&](int n, uint64_t v) { xmm[n].Low = (ULONGLONG)v; };
        bool insertq = (pfx == 0xF2);
        uint32_t len, idx;
        if (op == 0x78)   { len = p[i++]; idx = p[i++]; }
        else if (insertq) { uint64_t cc = (uint64_t)xmm[rm].High; len = (uint32_t)(cc & 0x3f); idx = (uint32_t)((cc >> 8) & 0x3f); }
        else              { uint64_t cc = (uint64_t)xmm[rm].Low;  len = (uint32_t)(cc & 0x3f); idx = (uint32_t)((cc >> 8) & 0x3f); }
        len &= 0x3f; idx &= 0x3f;
        if (insertq) set(reg, sse4a_insertq(lo(reg), lo(rm), len, idx));
        else {
            int dr = (op == 0x78) ? rm : reg;
            set(dr, sse4a_extrq(lo(dr), len, idx));
            // AMD documents EXTRQ's upper qword as undefined. Preserve prosper's established trap
            // behavior; Astro's packed-vector kernels keep live data in the neighboring lane.
        }
        c->Rip += i;
        if (decoded_size) *decoded_size = i;
        return true;
    }

    bool sse4a_fastpath_site(uint64_t site) {
        const LONG count = InterlockedCompareExchange(&g_sse4a_fastpath_count, 0, 0);
        for (LONG i = 0; i < count; ++i)
            if (g_sse4a_fastpath_sites[i] == site) return true;
        return false;
    }

    // Return the exact register-form EXTRQ length that the code-cache expansion implements. The
    // instruction has a mandatory 66 prefix, an optional REX byte, 0F 79, and register-only ModRM.
    // Immediate forms and INSERTQ stay in the VEH emulator.
    size_t sse4a_fastpath_candidate_bytes(const uint8_t* p) {
        if (p[0] != 0x66) return 0;
        if ((p[1] & 0xf0) == 0x40)
            return p[2] == 0x0f && p[3] == 0x79 && (p[4] >> 6) == 3 ? 5 : 0;
        return p[1] == 0x0f && p[2] == 0x79 && (p[3] >> 6) == 3 ? 4 : 0;
    }

    size_t sse4a_fastpath_candidate(uint64_t site) {
        if (!addr_readable(site) || !addr_readable(site + 4)) return 0;
        return sse4a_fastpath_candidate_bytes((const uint8_t*)(uintptr_t)site);
    }

    // Minimal fail-closed decoder for the location-independent AVX instructions immediately after
    // a four-byte EXTRQ. It accepts only the register/stack-memory VEX forms exercised by the guest
    // unpack kernels; RIP-relative memory, branches, and unknown opcodes cannot be relocated.
    size_t patchable_vex_length(uint64_t site) {
        if (!addr_readable(site) || !addr_readable(site + 14)) return 0;
        const uint8_t* p = (const uint8_t*)(uintptr_t)site;
        size_t i = 0;
        if (p[0] == 0xc5) i = 2;
        else if (p[0] == 0xc4) i = 3;
        else return 0;
        const uint8_t opcode = p[i++];
        switch (opcode) {
            case 0x62: case 0x6a: case 0x6f: case 0x72: case 0x73: case 0x7f:
            case 0xf3: break;
            default: return 0;
        }
        const uint8_t modrm = p[i++];
        const unsigned mod = modrm >> 6;
        const unsigned rm = modrm & 7;
        if (mod != 3) {
            if (mod == 0 && rm == 5) return 0; // RIP-relative: copying would change its address
            if (rm == 4) {
                const uint8_t sib = p[i++];
                if (mod == 0 && (sib & 7) == 5) i += 4;
            }
            if (mod == 1) ++i;
            else if (mod == 2) i += 4;
        }
        if (opcode == 0x72 || opcode == 0x73) ++i;
        return i <= 15 ? i : 0;
    }

    struct Sse4aPatchInsn {
        uint64_t site = 0;
        size_t size = 0;
        bool extrq = false;
    };
    struct Sse4aPatchPlan {
        Sse4aPatchInsn insns[kSse4aFastpathMaxChain]{};
        size_t count = 0;
        size_t span = 0;
        size_t extrq_count = 0;
    };

    // A four-byte instruction cannot hold a five-byte near detour by itself. Build a bounded suffix
    // chain until the final instruction is at least five bytes. Every four-byte boundary becomes the
    // high E9 byte of the preceding rel32 and simultaneously starts its own full near jump. Thus a
    // direct branch to any consumed successor remains exception-free; no permanent INT3/VEH redirect
    // can recreate the Windows exception-frame red-zone corruption this translation exists to avoid.
    Sse4aPatchPlan sse4a_patch_plan(uint64_t site) {
        Sse4aPatchPlan plan{};
        uint64_t cursor = site;
        size_t size = sse4a_fastpath_candidate(cursor);
        bool extrq = size != 0;
        if (!extrq) return plan;
        for (;;) {
            if (plan.count == kSse4aFastpathMaxChain) return {};
            plan.insns[plan.count++] = {cursor, size, extrq};
            plan.span += size;
            plan.extrq_count += extrq;
            if (size >= 5) return plan;
            if (size != 4) return {};
            cursor += size;
            size = sse4a_fastpath_candidate(cursor);
            extrq = size != 0;
            if (!size) {
                size = patchable_vex_length(cursor);
                extrq = false;
            }
            if (!size) return {};
        }
    }

    bool emit_sse4a_fastpath(const Sse4aPatchPlan& plan) {
        if (!plan.count || !plan.span) return false;
        const bool consumes_successors = plan.count > 1;
        uint8_t* selected_cache = consumes_successors
            ? g_sse4a_chain_cache : g_sse4a_fastpath_cache;
        size_t& selected_used = consumes_successors
            ? g_sse4a_chain_used : g_sse4a_fastpath_used;
        const size_t cache_bytes = plan.count * kSse4aFastpathSlotSize;
        if (!selected_cache || selected_used + cache_bytes > kSse4aFastpathCacheSize ||
            InterlockedCompareExchange(&g_sse4a_fastpath_count, 0, 0) >
                (LONG)kSse4aFastpathMaxPatches - (LONG)plan.count)
            return false;

        uint8_t* first_code = selected_cache + selected_used;
        const uintptr_t cache_begin = (uintptr_t)first_code & ~(uintptr_t)0xfff;
        const uintptr_t cache_end = ((uintptr_t)first_code + cache_bytes + 0xfff) &
                                    ~(uintptr_t)0xfff;
        const size_t cache_protect_size = cache_end - cache_begin;
        DWORD old_cache_protection = 0;
        if (!VirtualProtect((void*)cache_begin, cache_protect_size, PAGE_EXECUTE_READWRITE,
                            &old_cache_protection))
            return false;
        selected_used += cache_bytes;
        auto abandon_slots = [&] {
            selected_used -= cache_bytes;
            DWORD ignored = 0;
            VirtualProtect((void*)cache_begin, cache_protect_size,
                           old_cache_protection, &ignored);
            return false;
        };

        size_t entry_sizes[kSse4aFastpathMaxChain]{};
        int32_t detours[kSse4aFastpathMaxChain]{};
        const uint64_t resume = plan.insns[0].site + plan.span;
        for (size_t entry = 0; entry < plan.count; ++entry) {
            uint8_t* code = first_code + entry * kSse4aFastpathSlotSize;
            size_t o = 0;
            bool overflow = false;
            auto byte = [&](uint8_t value) {
                if (o < kSse4aFastpathSlotSize) code[o] = value;
                else overflow = true;
                ++o;
            };
            auto movq_xmm_to_gpr = [&](unsigned xmm, unsigned gpr) {
                byte(0x66); byte((uint8_t)(0x48 | (xmm >= 8 ? 4 : 0)));
                byte(0x0f); byte(0x7e);
                byte((uint8_t)(0xc0 | ((xmm & 7) << 3) | gpr));
            };
            auto pinsrq_gpr_to_xmm = [&](unsigned xmm, unsigned gpr) {
                byte(0x66);
                byte((uint8_t)(0x48 | (xmm >= 8 ? 4 : 0) | (gpr >= 8 ? 1 : 0)));
                byte(0x0f); byte(0x3a); byte(0x22);
                byte((uint8_t)(0xc0 | ((xmm & 7) << 3) | (gpr & 7)));
                byte(0x00);
            };
            auto emit_extract = [&](unsigned value_xmm, unsigned control_xmm) {
                movq_xmm_to_gpr(value_xmm, 0);
                movq_xmm_to_gpr(control_xmm, 1);
                byte(0x89); byte(0xca);
                byte(0xc1); byte(0xe9); byte(0x08);
                byte(0x83); byte(0xe1); byte(0x3f);
                byte(0x48); byte(0xd3); byte(0xe8);
                byte(0x83); byte(0xe2); byte(0x3f);
                byte(0x85); byte(0xd2);
                byte(0x74); const size_t no_mask_jump = o++; // jz .no_mask
                byte(0x89); byte(0xd1);
                byte(0x48); byte(0xc7); byte(0xc2);
                byte(0xff); byte(0xff); byte(0xff); byte(0xff);
                byte(0x48); byte(0xd3); byte(0xe2);
                byte(0x48); byte(0xf7); byte(0xd2);
                byte(0x48); byte(0x21); byte(0xd0);
                if (no_mask_jump < kSse4aFastpathSlotSize)
                    code[no_mask_jump] = (uint8_t)(o - (no_mask_jump + 1));
                pinsrq_gpr_to_xmm(value_xmm, 0);
            };
            auto emit_prologue = [&] {
                byte(0x48); byte(0x8d); byte(0x64); byte(0x24); byte(0x80);
                byte(0x9c); byte(0x50); byte(0x51); byte(0x52);
            };
            auto emit_epilogue = [&] {
                byte(0x5a); byte(0x59); byte(0x58); byte(0x9d);
                byte(0x48); byte(0x8d); byte(0xa4); byte(0x24);
                byte(0x80); byte(0x00); byte(0x00); byte(0x00);
            };

            for (size_t i = entry; i < plan.count; ++i) {
                const Sse4aPatchInsn& insn = plan.insns[i];
                const uint8_t* bytes = (const uint8_t*)(uintptr_t)insn.site;
                if (!insn.extrq) {
                    if (o + insn.size > kSse4aFastpathSlotSize)
                        return abandon_slots();
                    memcpy(code + o, bytes, insn.size);
                    o += insn.size;
                    continue;
                }
                const uint8_t rex = insn.size == 5 ? bytes[1] : 0;
                const uint8_t modrm = bytes[insn.size - 1];
                const unsigned destination =
                    ((modrm >> 3) & 7u) | ((rex & 4u) ? 8u : 0u);
                const unsigned control = (modrm & 7u) | ((rex & 1u) ? 8u : 0u);
                emit_prologue();
                emit_extract(destination, control);
                emit_epilogue();
            }
            byte(0xe9);
            const int64_t back_delta = (int64_t)resume -
                (int64_t)((uint64_t)(uintptr_t)code + o + 4);
            if (overflow || o + sizeof(int32_t) > kSse4aFastpathSlotSize ||
                back_delta < std::numeric_limits<int32_t>::min() ||
                back_delta > std::numeric_limits<int32_t>::max())
                return abandon_slots();
            const int32_t back_rel = (int32_t)back_delta;
            memcpy(code + o, &back_rel, sizeof(back_rel));
            o += sizeof(back_rel);
            entry_sizes[entry] = o;

            const uint64_t source = plan.insns[entry].site;
            const int64_t detour_delta =
                (int64_t)(uint64_t)(uintptr_t)code - (int64_t)(source + 5);
            if (detour_delta < std::numeric_limits<int32_t>::min() ||
                detour_delta > std::numeric_limits<int32_t>::max())
                return abandon_slots();
            detours[entry] = (int32_t)detour_delta;
            if (entry + 1 < plan.count &&
                (plan.insns[entry].size != 4 ||
                 plan.insns[entry + 1].site != source + 4 ||
                 ((uint32_t)detours[entry] >> 24) != 0xe9))
                return abandon_slots();
        }

        for (size_t i = 0; i < plan.count; ++i)
            FlushInstructionCache(GetCurrentProcess(),
                                  first_code + i * kSse4aFastpathSlotSize,
                                  entry_sizes[i]);
        for (size_t i = 0; i < plan.count; ++i) {
            const LONG record =
                InterlockedCompareExchange(&g_sse4a_fastpath_count, 0, 0);
            g_sse4a_fastpath_sites[record] = plan.insns[i].site;
            MemoryBarrier();
            InterlockedIncrement(&g_sse4a_fastpath_count);
        }

        // Gate every entry before touching overlapping rel32 bytes. Install from the final entry
        // backwards: writing an earlier detour's high E9 byte can then only rewrite an already-live
        // successor opcode with the same value, never expose a half-written successor jump.
        for (size_t i = 0; i < plan.count; ++i) {
            *(volatile uint8_t*)(uintptr_t)plan.insns[i].site = 0xcc;
            FlushInstructionCache(GetCurrentProcess(),
                                  (const void*)(uintptr_t)plan.insns[i].site, 1);
        }
        const Sse4aPatchInsn& final = plan.insns[plan.count - 1];
        for (size_t i = 5; i < final.size; ++i)
            *(volatile uint8_t*)(uintptr_t)(final.site + i) = 0x90;
        for (size_t i = plan.count; i-- > 0;) {
            memcpy((void*)(uintptr_t)(plan.insns[i].site + 1), &detours[i],
                   sizeof(detours[i]));
            *(volatile uint8_t*)(uintptr_t)plan.insns[i].site = 0xe9;
        }
        FlushInstructionCache(GetCurrentProcess(),
                              (const void*)(uintptr_t)plan.insns[0].site, plan.span);

        DWORD ignored_cache_protection = 0;
        if (!VirtualProtect((void*)cache_begin, cache_protect_size, PAGE_EXECUTE_READ,
                            &ignored_cache_protection)) {
            fprintf(stderr, "[sse4a] warning: code cache remained writable (error=%lu)\n",
                    (unsigned long)GetLastError());
        }
        if (sse4a_log_enabled())
            fprintf(stderr,
                    "[sse4a] fastpath eboot+0x%llx span=%zu entries=%zu extrq=%zu cache=%p\n",
                    (unsigned long long)(plan.insns[0].site - g_base), plan.span,
                    plan.count, plan.extrq_count, first_code);
        return true;
    }

    bool try_handle_sse4a_fastpath_breakpoint(CONTEXT* c, uint64_t exception_address) {
        uint64_t site = exception_address;
        if (!sse4a_fastpath_site(site) && c->Rip && sse4a_fastpath_site(c->Rip - 1))
            site = c->Rip - 1;
        if (!sse4a_fastpath_site(site)) return false;
        while (*(volatile uint8_t*)(uintptr_t)site == 0xcc) YieldProcessor();
        c->Rip = site;
        return true;
    }

    bool sha256_matches(const uint8_t* data, size_t size, const uint8_t expected[32]) {
        if (!data || size > std::numeric_limits<ULONG>::max()) return false;
        BCRYPT_ALG_HANDLE algorithm = nullptr;
        if (BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM,
                                        nullptr, 0) < 0)
            return false;
        uint8_t digest[32]{};
        const NTSTATUS status = BCryptHash(
            algorithm, nullptr, 0, const_cast<PUCHAR>(data), (ULONG)size,
            digest, (ULONG)sizeof(digest));
        BCryptCloseAlgorithmProvider(algorithm, 0);
        return status >= 0 && memcmp(digest, expected, sizeof(digest)) == 0;
    }

    bool astrobot_sse4a_manifest(const LoadedImage& img,
                                 std::vector<uint64_t>& sites) {
        for (const Sse4aManifestRange& range : kAstroSse4aRanges) {
            if (range.vaddr < img.min_vaddr || range.vaddr > img.max_vaddr ||
                range.size > img.max_vaddr - range.vaddr)
                return false;
            const uint8_t* bytes = img.at(img.base + range.vaddr);
            if (!sha256_matches(bytes, range.size, range.sha256)) return false;
        }
        sites.assign(std::begin(kAstroSse4aSites), std::end(kAstroSse4aSites));
        return true;
    }

    uint64_t executable_end_for(const LoadedImage& img, uint64_t vaddr) {
        for (const LoadedImage::Prot& protection : img.prot) {
            if (!protection.x || protection.vaddr >= img.max_vaddr) continue;
            const uint64_t remaining = img.max_vaddr - protection.vaddr;
            const uint64_t protection_end = protection.size > remaining
                ? img.max_vaddr : protection.vaddr + protection.size;
            if (vaddr < protection.vaddr || vaddr >= protection_end)
                continue;
            return protection_end;
        }
        return 0;
    }

    // Runs before any of the image's own code can, for a preloaded and a runtime-loaded module.
    void redirect_thread_pointer_loads(const LoadedImage& img) {
        const uint32_t displacement = guest_tls_gs_displacement();
        if (!displacement) return;
        size_t rewritten = 0;
        for (const LoadedImage::Prot& protection : img.prot) {
            if (!protection.x || protection.vaddr < img.min_vaddr) continue;
            const uint64_t end = executable_end_for(img, protection.vaddr);
            if (!end) continue;
            auto* code =
                reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(img.base + protection.vaddr));
            rewritten += rewrite_thread_pointer_loads(
                code, static_cast<size_t>(end - protection.vaddr), displacement);
        }
        if (rewritten)
            fprintf(stderr, "[tls] %zu thread-pointer loads at 0x%llx read a TLS slot\n", rewritten,
                    static_cast<unsigned long long>(img.base));
    }

    // Windows constructs an exception-dispatch frame below the interrupted RSP. PS5 code follows
    // the SysV ABI and may keep live values in the 128-byte red zone there, so discovering SSE4a
    // through a live #UD can corrupt guest locals before VEH is entered. Translate only instruction
    // boundaries supplied by an independently verified exact-module manifest while the primary image
    // is still single-threaded. Five-byte forms are self-contained. Four-byte forms are accepted only
    // when the fail-closed successor decoder closes an all-near-jump chain.
    size_t prepatch_sse4a(const LoadedImage& img,
                          const std::vector<uint64_t>& verified_sites) {
        if (verified_sites.empty()) return 0;
        const LONG before = InterlockedCompareExchange(&g_sse4a_fastpath_count, 0, 0);
        // Validate the complete manifest before modifying a byte. This also makes a stale manifest
        // fail closed if a title update changes one instruction or executable-segment boundary.
        if (!std::is_sorted(verified_sites.begin(), verified_sites.end()) ||
            std::adjacent_find(verified_sites.begin(), verified_sites.end()) !=
                verified_sites.end())
            return 0;
        for (uint64_t vaddr : verified_sites) {
            if (vaddr < img.min_vaddr) return 0;
            const uint64_t executable_end = executable_end_for(img, vaddr);
            if (!executable_end) return 0;
            const uint64_t site = img.base + vaddr;
            const Sse4aPatchPlan plan = sse4a_patch_plan(site);
            if (!plan.count || plan.span > executable_end - vaddr) return 0;
            for (size_t i = 0; i < plan.count; ++i) {
                if (!plan.insns[i].extrq) continue;
                const uint64_t consumed_vaddr = plan.insns[i].site - img.base;
                if (!std::binary_search(verified_sites.begin(), verified_sites.end(),
                                        consumed_vaddr))
                    return 0;
            }
        }

        size_t patched = 0;
        for (uint64_t vaddr : verified_sites) {
            const uint64_t site = img.base + vaddr;
            if (sse4a_fastpath_site(site)) continue; // consumed by an earlier verified chain
            const Sse4aPatchPlan plan = sse4a_patch_plan(site);
            if (!plan.count || !emit_sse4a_fastpath(plan)) continue;
            patched += plan.extrq_count;
        }
        const size_t sites = (size_t)(
            InterlockedCompareExchange(&g_sse4a_fastpath_count, 0, 0) - before);
        if (sites || sse4a_log_enabled())
            fprintf(stderr,
                    "[sse4a] prepatched %zu verified entry points for %zu EXTRQ instructions before guest entry\n",
                    sites, patched);
        return sites;
    }

    // The VEH resumes at this assembly thunk instead of entering a compiled function directly. Its
    // entry contract is deliberately not a normal call frame: RSP is 16-byte aligned and there is no
    // return address. The thunk allocates the Microsoft-x64 32-byte home area, then makes a normal,
    // aligned call into the compiled helper. Native restore never returns across the foreign guest
    // frames, so the missing caller frame is immaterial. The recorded alignment makes the contract
    // regression-testable on Windows rather than relying on current compiler tolerance (#633).
    extern "C" {
        // The handwritten thunk names this C symbol directly. GCC 15 otherwise gives the
        // anonymous-namespace definition an internal assembler name and leaves it unresolved.
        volatile uint64_t prosper_veh_recover_call_rsp_mod16
            __asm__("prosper_veh_recover_call_rsp_mod16") = ~uint64_t{0};
        void prosper_veh_recover_thunk();
    }
    extern "C" __attribute__((noinline, noreturn)) void prosper_veh_recover_longjmp() {
        host::prosper_win_recovery_restore(&t_recovery);
        __builtin_unreachable();
    }
    __asm__(
        ".text\n"
        ".p2align 4\n"
        ".globl prosper_veh_recover_thunk\n"
        "prosper_veh_recover_thunk:\n"
        "    subq $32, %rsp\n"       // MS-x64 shadow space; preserves 16-byte call-site alignment
        "    movq %rsp, %rax\n"
        "    andq $15, %rax\n"
        "    movq %rax, prosper_veh_recover_call_rsp_mod16(%rip)\n"
        "    callq prosper_veh_recover_longjmp\n"
        "    ud2\n"
    );

    // Tracked-mapping state probe for the lazy-commit fault path (defined in hle_kernel_mem.cpp):
    // 0 = untracked/gap, 1 = reserved, 2 = committed, 3 = sparse direct-memory page.
    extern "C" int prosper_reserved_range_state(uint64_t addr);
    extern "C" int prosper_try_commit_dmem(uint64_t addr, uint64_t len, int write);
    extern "C" int prosper_try_commit_reserved_placeholder(uint64_t addr, uint64_t len);

    // A page that prosper closed, in the order of the Linux handler: a compute result that waits for
    // its first reader, then the write watch, then a page that another thread has opened meanwhile.
    bool handle_closed_page(const host::OffStackFault& fault) {
        return host::deferred_guest_result_handle_fault(fault.address,
                                                        guest_va_in_module_code(fault.rip)) ||
               (fault.write && host::guest_write_watch_handle_fault(fault.address)) ||
               host::deferred_guest_result_fault_settled(fault.address, fault.write);
    }

    LONG CALLBACK veh(EXCEPTION_POINTERS* ep) {
        CONTEXT* c = ep->ContextRecord;
        DWORD code = ep->ExceptionRecord->ExceptionCode;
        if (code == EXCEPTION_SINGLE_STEP && t_diag_bp_rearm) {
            WinDiagBreakpoint* bp = t_diag_bp_rearm;
            *(uint8_t*)(uintptr_t)bp->addr = 0xcc;
            FlushInstructionCache(GetCurrentProcess(), (const void*)(uintptr_t)bp->addr, 1);
            InterlockedExchange(&bp->armed, 1);
            t_diag_bp_rearm = nullptr;
            c->EFlags &= ~0x100ull;
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if (code == EXCEPTION_BREAKPOINT) {
            if (try_handle_sse4a_fastpath_breakpoint(
                    c, (uint64_t)(uintptr_t)ep->ExceptionRecord->ExceptionAddress))
                return EXCEPTION_CONTINUE_EXECUTION;
            for (size_t i = 0; i < g_diag_bp_count; ++i) {
                WinDiagBreakpoint& bp = g_diag_bps[i];
                if ((c->Rip != bp.addr && c->Rip != bp.addr + 1) ||
                    InterlockedExchange(&bp.armed, 0) != 1) continue;
                const uint64_t addr = bp.addr;
                *(uint8_t*)(uintptr_t)addr = bp.original;
                FlushInstructionCache(GetCurrentProcess(), (const void*)(uintptr_t)addr, 1);
                fprintf(stderr, "[winbp] hit eboot+0x%llx tid=%lu rax=%llx rbx=%llx rcx=%llx "
                                "rdx=%llx rsi=%llx rdi=%llx r8=%llx r9=%llx r12=%llx r13=%llx "
                                "r14=%llx r15=%llx rbp=%llx rsp=%llx\n",
                        (unsigned long long)(addr - g_base), (unsigned long)cur_tid(),
                        (unsigned long long)c->Rax, (unsigned long long)c->Rbx,
                        (unsigned long long)c->Rcx, (unsigned long long)c->Rdx,
                        (unsigned long long)c->Rsi, (unsigned long long)c->Rdi,
                        (unsigned long long)c->R8, (unsigned long long)c->R9,
                        (unsigned long long)c->R12, (unsigned long long)c->R13,
                        (unsigned long long)c->R14, (unsigned long long)c->R15,
                        (unsigned long long)c->Rbp, (unsigned long long)c->Rsp);
                auto qword = [&](uint64_t p) -> uint64_t {
                    return p && addr_readable(p) && addr_readable(p + 7)
                        ? *(const uint64_t*)(uintptr_t)p : 0;
                };
                fprintf(stderr, "[winbp] mem [rdx]=%llx [rdx+10]=%llx [r8]=%llx [r9]=%llx "
                                "[r12]=%llx [r13]=%llx\n",
                        (unsigned long long)qword(c->Rdx), (unsigned long long)qword(c->Rdx + 0x10),
                        (unsigned long long)qword(c->R8), (unsigned long long)qword(c->R9),
                        (unsigned long long)qword(c->R12), (unsigned long long)qword(c->R13));
                auto ascii = [&](uint64_t p, char out[33]) {
                    size_t n = 0;
                    while (n < 32 && addr_readable(p + n)) {
                        unsigned char ch = *(const unsigned char*)(uintptr_t)(p + n);
                        if (!ch) break;
                        if (ch < 0x20 || ch > 0x7e) { n = 0; break; }
                        out[n++] = (char)ch;
                    }
                    out[n] = 0;
                };
                char s12[33], s15[33], s9[33], s_node[33];
                ascii(c->R12, s12); ascii(c->R15, s15); ascii(c->R9, s9);
                ascii(qword(c->Rdx + 0x10), s_node);
                fprintf(stderr,
                        "[winbp] str r12=\"%s\" r15=\"%s\" r9=\"%s\" [rdx+10]=\"%s\"\n",
                        s12, s15, s9, s_node);
                if (g_diag_bp_repeat) {
                    t_diag_bp_rearm = &bp;
                    c->EFlags |= 0x100ull;
                }
                c->Rip = addr;  // replay the restored instruction
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        if (code == EXCEPTION_ILLEGAL_INSTRUCTION) {
            // Only exact, independently verified load-time manifests may rewrite an EXTRQ. (The
            // thread-pointer rewrite above matches bytes, but it replaces a load with a load.)
            // An unmanifested EXTRQ remains a one-shot CONTEXT emulation on every execution; never
            // turn an arbitrary #UD address into a permanent detour based on bytes alone.
            if (try_emulate_sse4a(c)) return EXCEPTION_CONTINUE_EXECUTION;
            // An Intel host has no MONITORX/MWAITX: step over them (host/x86/monitorx.hpp).
            if (addr_readable(c->Rip)) {
                if (const size_t length =
                        monitorx_mwaitx_length((const uint8_t*)(uintptr_t)c->Rip)) {
                    c->Rip += length;
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
            }
        }
        // Lazy-commit inside a guest-RESERVED range — parity with the Linux SIGSEGV handler. The guest
        // reserves a virtual range then touches pages it believes committed (its binned allocator relies
        // on a commit protocol real HW satisfies but our HLE doesn't fully replicate). If the faulting
        // read/write address is one the memory HLE tracks as reserved-but-uncommitted, commit the 16 KiB
        // guest page and retry. Windows reservations can be only one guest page long; committing a
        // 64 KiB allocation-granularity span would cross that reservation and fail with ERROR_INVALID_ADDRESS.
        // Gated to tracked-reserved addresses (state 1) and non-execute accesses
        // (ExceptionInformation[0]!=8) so a genuine wild access / bad instruction fetch still faults.
        if (code == EXCEPTION_ACCESS_VIOLATION && ep->ExceptionRecord->NumberParameters >= 2 &&
            ep->ExceptionRecord->ExceptionInformation[0] != 8) {
            uint64_t a = (uint64_t)ep->ExceptionRecord->ExceptionInformation[1];
            // PROSPER_NULL_PAGE parity: a low-address null-field read returns zero (emulated). Kept before
            // the other handlers because it is cheap and strictly scoped to reads below 64 KiB.
            if (try_emulate_null_read(c, a, (ULONG)ep->ExceptionRecord->ExceptionInformation[0]))
                return EXCEPTION_CONTINUE_EXECUTION;
            // Normally off_stack_fault has seen it. Here the stack is already written to, so when the
            // helper is gone or failed, no page may be left closed for the next one.
            if (handle_closed_page(
                    {a, c->Rip, ep->ExceptionRecord->ExceptionInformation[0] == 1})) {
                if (!host::off_stack_faults_running()) {
                    host::guest_write_watch_stop_closing_pages();
                    host::deferred_guest_results_stop_hiding();
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // Direct-memory views are allowed below the historical 64 GiB GPU-VA window. Astro's
            // texture-streaming allocator, for example, receives a sparse view near 12 GiB and can
            // place a libc heap object across a 16 KiB page boundary there. The helper performs the
            // strict tracked-view/protection checks, so an address floor would only reject a valid
            // first touch and turn it into an unhandled access violation.
            if (prosper_try_commit_dmem(
                    a, 1, ep->ExceptionRecord->ExceptionInformation[0] == 1))
                return EXCEPTION_CONTINUE_EXECUTION;
            if (a >= 0x1000000000ull && prosper_reserved_range_state(a) == 1) {
                void* page = (void*)(uintptr_t)(a & ~(uint64_t)0x3fff);
                if (prosper_try_commit_reserved_placeholder(
                        (uint64_t)(uintptr_t)page, 0x4000) ||
                    VirtualAlloc(page, 0x4000, MEM_COMMIT, PAGE_READWRITE))
                    return EXCEPTION_CONTINUE_EXECUTION;   // re-execute against the now-committed page
            }
        }
        // Guest %fs base drift: Windows zeroes the user FS base on every kernel transition, so a
        // guest fs-relative TLS access can fault at a low linear address after a context switch /
        // syscall even though the guest TCB is fine. If the faulting instruction is fs-relative and
        // our guest TP just needs re-applying, do so and retry — costing one fault per kernel-transition
        // boundary, not per access. Runs BEFORE the t_armed gate so guest worker threads get it too.
        if (code == EXCEPTION_ACCESS_VIOLATION && addr_readable(c->Rip) &&
            insn_is_fs_relative((const uint8_t*)(uintptr_t)c->Rip) && guest_fs_reapply())
            return EXCEPTION_CONTINUE_EXECUTION;
        // Guest `int $0x41` (opcode CD 41) is RAGE's software breakpoint / assert trap (GTA V,
        // PPSA04263). This mirrors the Linux path at exec_image_linux.cpp:2257 and #1138, which
        // Windows never received -- the platforms disagreed, and only the fatal one shipped here.
        //
        // On PS5 an int with a userspace-illegal vector raises #GP; with no debugger attached the
        // kernel's trap handler returns past it, so the title continues into its OWN error-reporting
        // and recovery code. Windows instead raises an ACCESS_VIOLATION whose faulting address is
        // -1 (there is no such address; it is how a software interrupt with no mapping surfaces),
        // and with nothing skipping it the guest thread dies.
        //
        // Measured on PPSA04263 before this change: the Story-Mode route reached ~2880 frames and
        // then took `code=0xc0000005 rip=<guest> addr=0xffffffffffffffff` with `cd 41` at rip.
        //
        // Runs BEFORE the t_armed gate, like the %fs re-apply above, because the trap fires on guest
        // worker threads that were never armed. Only fires for a rip inside the guest image whose
        // bytes really are CD 41, so no other title is affected (none emit int 0x41). Disable with
        // PROSPER_NO_INT41_SKIP to get the fatal path back for debugging, matching Linux.
        if (code == EXCEPTION_ACCESS_VIOLATION && g_base && c->Rip >= g_base &&
            // BOTH bytes are validated, not just the first. This test runs on EVERY access
            // violation whose rip is in the guest image -- not only on int41 faults -- so it
            // speculatively reads ins[1] at arbitrary guest rips. addr_readable is a single
            // VirtualQuery on the page containing its argument (:343), so a rip on the last byte of
            // a committed page would leave ins[1] on an uncommitted successor and fault INSIDE the
            // VEH: a nested exception rather than a clean diagnostic. Linux avoids this differently
            // -- it bounds by an explicit g_base + 4 GiB band and argues the 2-byte read is safe
            // within it -- so the Windows version needs its own second check rather than inheriting
            // that argument. (Review finding on #2423.)
            (!g_image_end || c->Rip < g_image_end) &&
            addr_readable(c->Rip) && addr_readable(c->Rip + 1)) {
            const auto* ins = (const uint8_t*)(uintptr_t)c->Rip;
            static const bool int41_skip = getenv("PROSPER_NO_INT41_SKIP") == nullptr;
            if (int41_skip && ins[0] == 0xCDu && ins[1] == 0x41u) {
                static std::atomic<int> logged{0};
                if (logged.fetch_add(1) < 8)
                    fprintf(stderr, "[int41] guest int $0x41 (debugbreak) at eboot+0x%llx -> skipped\n",
                            (unsigned long long)(c->Rip - g_base));
                c->Rip += 2;   // advance past the 2-byte int instruction
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        if (code != EXCEPTION_ACCESS_VIOLATION && code != EXCEPTION_ILLEGAL_INSTRUCTION &&
            code != EXCEPTION_IN_PAGE_ERROR && code != EXCEPTION_PRIV_INSTRUCTION &&
            code != EXCEPTION_DATATYPE_MISALIGNMENT)
            return EXCEPTION_CONTINUE_SEARCH;   // not a guest fault we own
        // PROSPER_VEHLOG: surface a fault we're about to decline (unarmed thread → the process will die
        // without a RUN ENDED report). This is the only visibility into a guest worker-thread crash.
        if (getenv("PROSPER_VEHLOG")) {
            uint64_t fa = (ep->ExceptionRecord->NumberParameters >= 2)
                        ? (uint64_t)ep->ExceptionRecord->ExceptionInformation[1] : 0;
            fprintf(stderr, "[veh] tid=%lu code=0x%lx rip=0x%llx addr=0x%llx armed=%d rstate=%d\n",
                    (unsigned long)cur_tid(), (unsigned long)code, (unsigned long long)c->Rip,
                    (unsigned long long)fa, (int)t_armed, prosper_reserved_range_state(fa));
            if (!t_armed) {
                fprintf(stderr,
                        "[veh] regs rax=%016llx rbx=%016llx rcx=%016llx rdx=%016llx "
                        "rsi=%016llx rdi=%016llx\n",
                        (unsigned long long)c->Rax, (unsigned long long)c->Rbx,
                        (unsigned long long)c->Rcx, (unsigned long long)c->Rdx,
                        (unsigned long long)c->Rsi, (unsigned long long)c->Rdi);
                fprintf(stderr,
                        "[veh] regs rbp=%016llx rsp=%016llx r8=%016llx r9=%016llx "
                        "r10=%016llx r11=%016llx r12=%016llx r13=%016llx "
                        "r14=%016llx r15=%016llx\n",
                        (unsigned long long)c->Rbp, (unsigned long long)c->Rsp,
                        (unsigned long long)c->R8, (unsigned long long)c->R9,
                        (unsigned long long)c->R10, (unsigned long long)c->R11,
                        (unsigned long long)c->R12, (unsigned long long)c->R13,
                        (unsigned long long)c->R14, (unsigned long long)c->R15);
                fprintf(stderr, "[veh] bytes@rip:");
                dump_fault_bytes(c->Rip, 24);
                fprintf(stderr, "\n[veh] executable stack candidates:");
                unsigned candidates = 0;
                for (uint64_t offset = 0; offset < 0x400; offset += sizeof(uint64_t)) {
                    const uint64_t slot = c->Rsp + offset;
                    if (!addr_readable(slot)) break;
                    const uint64_t value = *(const uint64_t*)(uintptr_t)slot;
                    if (!addr_executable(value)) continue;
                    fprintf(stderr, " +0x%llx=0x%llx", (unsigned long long)offset,
                            (unsigned long long)value);
                    if (++candidates == 24) break;
                }
                fprintf(stderr, "\n");
                dump_guest_exception_trace();
            }
        }
        if (!t_armed) return EXCEPTION_CONTINUE_SEARCH;   // worker thread with no recovery point

        g_trap_kind = (code == EXCEPTION_ILLEGAL_INSTRUCTION) ? 3 : 2;
        g_fault_rip = c->Rip;
        g_fault_addr = (ep->ExceptionRecord->NumberParameters >= 2)
                     ? (uint64_t)ep->ExceptionRecord->ExceptionInformation[1] : 0;
        g_rax=c->Rax; g_rbx=c->Rbx; g_rcx=c->Rcx; g_rdx=c->Rdx; g_rsi=c->Rsi; g_rdi=c->Rdi;
        g_rbp=c->Rbp; g_rsp=c->Rsp; g_r8=c->R8; g_r9=c->R9; g_r10=c->R10; g_r11=c->R11;
        g_r12=c->R12; g_r13=c->R13; g_r14=c->R14; g_r15=c->R15;
        // Resume at the explicit recovery thunk. Its entry contract is RSP%16==0; it creates the
        // MS-x64 shadow space and a normal call frame before entering compiled code.
        c->Rsp &= ~(uint64_t)0xf;
        c->Rip = (DWORD64)(uintptr_t)&prosper_veh_recover_thunk;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
} // namespace

bool map_image(const LoadedImage& img, std::string* err) {
    auto fail = [&](const char* s){ if (err) *err = s; return false; };
    void* want = (void*)(uintptr_t)(img.base + img.min_vaddr);
    size_t sz  = img.mem.size();
    void* got = VirtualAlloc(want, sz, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
    if (!got || got != want) return fail("VirtualAlloc image at guest base failed");
    memcpy(got, img.mem.data(), sz);
    redirect_thread_pointer_loads(img);
    if (!g_base) {
        g_base = img.base;
        g_image_end = img.base + img.max_vaddr;   // guest module extent, for host-vs-guest fault attribution
        const uint64_t cache_address =
            (img.base + img.max_vaddr + 0xffffull) & ~0xffffull;
        g_sse4a_fastpath_cache = (uint8_t*)VirtualAlloc(
            (void*)(uintptr_t)cache_address, kSse4aFastpathCacheSize,
            MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
        if (g_sse4a_fastpath_cache != (void*)(uintptr_t)cache_address) {
            if (g_sse4a_fastpath_cache)
                VirtualFree(g_sse4a_fastpath_cache, 0, MEM_RELEASE);
            g_sse4a_fastpath_cache = nullptr;
            fprintf(stderr, "[sse4a] trap-free cache unavailable; using VEH emulation\n");
        }
        // Four-byte instructions overlap the following entry's E9 opcode with the high byte of the
        // preceding rel32. This fixed-distance cache gives those detours the required 0xE9 high byte.
        if (img.base > 0x16800000ull) {
            const uint64_t chain_cache_address =
                (img.base - 0x16800000ull) & ~0xffffull;
            g_sse4a_chain_cache = (uint8_t*)VirtualAlloc(
                (void*)(uintptr_t)chain_cache_address, kSse4aFastpathCacheSize,
                MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
            if (g_sse4a_chain_cache != (void*)(uintptr_t)chain_cache_address) {
                const DWORD allocation_error = GetLastError();
                if (g_sse4a_chain_cache)
                    VirtualFree(g_sse4a_chain_cache, 0, MEM_RELEASE);
                g_sse4a_chain_cache = nullptr;
                fprintf(stderr, "[sse4a] chain cache unavailable at 0x%llx (error=%lu)\n",
                        (unsigned long long)chain_cache_address,
                        (unsigned long)allocation_error);
            }
        }
        std::vector<uint64_t> verified_sites = img.verified_sse4a_sites;
        if (verified_sites.empty() && astrobot_sse4a_manifest(img, verified_sites))
            fprintf(stderr,
                    "[sse4a] matched Astro Bot's exact verified EXTRQ manifest (%zu sites)\n",
                    verified_sites.size());
        prepatch_sse4a(img, verified_sites);
    }
    return true;
}

// The one place a slot's stub bytes are chosen. install_stubs and append_stubs (#639) must emit
// byte-identical stubs for the same slot, or a runtime-loaded module's imports would take a
// different path into the HLE than the pre-linked ones.
static size_t emit_one_stub(uint8_t* slot, const ImportSlot& s, uint32_t idx, size_t capacity) {
    // lookup_ADDRESS, not lookup (#3272): this value is only ever patched into the emitted stub as a
    // jump target, never invoked from here, so the calling convention of the handler behind it is
    // none of this function's business -- and `lookup` now refuses the guest-ABI handlers precisely
    // because it hands back a type that claims one. `guest_abi_nid` below is what actually decides
    // the stub's shape for those.
    const void* fn = Hle::lookup_address(s.nid);
    const uint64_t return_hook = (uint64_t)(uintptr_t)Hle::return_hook_of(s.nid);
    // Stage, then copy. The bridge's length depends on the handler's declared signature, and a stub
    // that does not fit its slot must be REPORTED rather than written: emitting straight into the
    // table would already have overrun the next slot by the time the caller compared the length.
    uint8_t staged[abi::kMaxBridgeBytes];
    const size_t emitted =
        fn ? emit_impl(staged, (uint64_t)(uintptr_t)fn, return_hook, Hle::signature_of_nid(s.nid),
                       Hle::guest_abi_nid(s.nid))
           : emit_unimpl(staged, idx, (uint64_t)&prosper_on_unimpl);
    if (emitted <= capacity) memcpy(slot, staged, emitted);
    return emitted;
}

bool install_stubs(const std::vector<ImportSlot>& slots, uint64_t stub_base,
                   uint64_t stub_size, std::string* err) {
    auto fail = [&](const char* s){ if (err) *err = s; return false; };
    if (stub_size < 96) return fail("stub_size too small for Windows ABI bridge (need >= 96)");
    if (!g_nid_db) g_nid_db = new NidDb();
    dispatch_init(&slots, g_nid_db);

    uint64_t n = slots.size();
    // RESERVE the whole stub aperture up front, then COMMIT only the pages the current slots need.
    // Windows places a MEM_RESERVE at 64 KiB allocation granularity (lpAddress rounds DOWN), so a
    // later reservation starting at the 4 KiB-aligned end of this one would round back INTO it and
    // fail with ERROR_INVALID_ADDRESS — append_stubs (#639) could then never extend the table.
    // MEM_COMMIT is page-granular inside an existing reservation, so growth is committing, not
    // reserving. The aperture is the same [BOOT_STUB, BOOT_STUB_END) window guest_module_name
    // already labels STUB and callback_fs.hpp already treats as stubs-only.
    if (!VirtualAlloc((void*)(uintptr_t)stub_base, kStubApertureBytes, MEM_RESERVE, PAGE_NOACCESS))
        return fail("VirtualAlloc stub aperture reservation failed");
    if (n == 0) { g_stub_base = stub_base; g_stub_size = stub_size; g_nstubs = 0; return true; }
    uint64_t region = page_up(n * stub_size);
    if (region > kStubApertureBytes) return fail("import stub table exceeds the stub aperture");
    void* got = VirtualAlloc((void*)(uintptr_t)stub_base, region, MEM_COMMIT, PAGE_EXECUTE_READWRITE);
    if (!got || got != (void*)(uintptr_t)stub_base) return fail("VirtualAlloc stub region failed");

    uint8_t* base = (uint8_t*)got;
    for (uint64_t i = 0; i < n; i++) {
        const size_t emitted = emit_one_stub(base + i * stub_size, slots[i], (uint32_t)i,
                                             (size_t)stub_size);
        if (emitted > stub_size) return fail("generated Windows ABI bridge exceeds stub_size");
    }
    g_stub_base = stub_base; g_stub_size = stub_size; g_nstubs = n;
    // Keep the stack-address-to-import diagnostic available on every execution host. The fingerprint
    // tool reports return addresses inside this table; index/off/name output makes those frames useful
    // without relying on a Linux-only boot.
    if (stubdump_enabled()) {
        for (uint64_t i = 0; i < n; i++) {
            const std::string& nm = g_nid_db ? g_nid_db->resolve(slots[i].nid) : std::string();
            fprintf(stderr, "[stub] #%llu off=0x%llx %s::%s %s\n", (unsigned long long)i,
                    (unsigned long long)(i * stub_size), slots[i].lib.c_str(), slots[i].nid.c_str(), nm.c_str());
        }
    }
    return true;
}

bool append_stubs(const std::vector<ImportSlot>& slots, size_t first_new, std::string* err) {
    auto fail = [&](const char* s){ if (err) *err = s; return false; };
    if (!g_stub_size) return fail("append_stubs before install_stubs");
    const uint64_t n = slots.size();
    if (first_new > n || first_new != g_nstubs) return fail("append_stubs: slot table is not an extension");
    if (first_new == n) return true;
    if (n > kStubApertureBytes / g_stub_size)
        return fail("import stub table exceeds the stub aperture");
    const uint64_t mapped_end = page_up(g_nstubs * g_stub_size);
    const uint64_t need_end   = page_up(n * g_stub_size);
    if (g_stub_base > std::numeric_limits<uint64_t>::max() - need_end)
        return fail("import stub table address overflows");

    // Refuse the whole suffix before committing pages or touching the old table's padding.
    // Pass the scratch capacity, not the destination stride: invalid bridges report 257 bytes.
    std::vector<detail::StagedStub<abi::kMaxBridgeBytes>> staged;
    if (!detail::stage_stub_suffix(staged, first_new, slots.size(), g_stub_size,
            [&slots](auto& bytes, size_t i) {
                return emit_one_stub(bytes.data(), slots[i], (uint32_t)i, bytes.size());
            }, "generated Windows ABI bridge exceeds staging capacity",
            "generated Windows ABI bridge exceeds stub_size", err)) return false;
    // Commit only the pages the new slots need, inside the aperture install_stubs reserved. The
    // already-committed pages are never re-committed with different protection: relocated guest
    // code holds addresses inside them.
    if (need_end > mapped_end) {
        void* want = (void*)(uintptr_t)(g_stub_base + mapped_end);
        void* got = VirtualAlloc(want, need_end - mapped_end, MEM_COMMIT, PAGE_EXECUTE_READWRITE);
        if (!got || got != want) return fail("VirtualAlloc stub region extension failed");
    }
    detail::publish_stub_suffix(staged, g_stub_base, g_stub_size, first_new);
    g_nstubs = n;
    dispatch_grow_slots(&slots);   // publish only after every new stub is written
    if (stubdump_enabled())
        for (uint64_t i = first_new; i < n; i++) {
            const std::string& nm = g_nid_db ? g_nid_db->resolve(slots[i].nid) : std::string();
            fprintf(stderr, "[stub] +#%llu off=0x%llx %s::%s %s\n", (unsigned long long)i,
                    (unsigned long long)(i * g_stub_size), slots[i].lib.c_str(),
                    slots[i].nid.c_str(), nm.c_str());
        }
    return true;
}

bool redirect_stub(uint64_t slot, uint64_t target) {
    if (slot >= g_nstubs || g_stub_size < 16 || g_stub_size % 8) return false;
    detail::redirect_stub_bytes(
        reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(g_stub_base + slot * g_stub_size)),
        g_stub_size, target);
    return true;
}

// --- import-DATA aperture (#3529) ------------------------------------------------------------
//
// One zero-filled READWRITE (never EXECUTE) slot per unresolved STT_OBJECT import, so a guest read
// of an unimplemented Sony variable sees zero and a guest write cannot reach the executable stub
// table. Reserve/commit is split exactly as install_stubs does it, and for the same reason: a
// 64 KiB-granular reservation made later at this one's 4 KiB-aligned end would round back into it.
bool install_import_data(const std::vector<ImportSlot>& slots, uint64_t data_base,
                         uint64_t stride, std::string* err) {
    auto fail = [&](const char* s){ if (err) *err = s; return false; };
    if (!data_base) return fail("import-data base is 0");
    if (!stride) return fail("import-data stride is 0");
    const uint64_t n = slots.size();
    if (!VirtualAlloc((void*)(uintptr_t)data_base, kImportDataApertureBytes, MEM_RESERVE,
                      PAGE_NOACCESS))
        return fail("VirtualAlloc import-data aperture reservation failed");
    if (n == 0) { g_data_base = data_base; g_data_stride = stride; g_ndata = 0; return true; }
    const uint64_t region = page_up(n * stride);
    if (region > kImportDataApertureBytes) return fail("import data table exceeds its aperture");
    void* got = VirtualAlloc((void*)(uintptr_t)data_base, region, MEM_COMMIT, PAGE_READWRITE);
    if (!got || got != (void*)(uintptr_t)data_base) return fail("VirtualAlloc import data failed");
    // Freshly committed pages are zero-filled. Zero is the value for everything prosper cannot
    // answer honestly; the few Sony variables it CAN answer are written here (import_data_seed.hpp).
    for (uint64_t i = 0; i < n; i++)
        seed_import_data(slots[i].nid, (uint8_t*)got + i * stride, (size_t)stride);
    g_data_base = data_base; g_data_stride = stride; g_ndata = n;
    if (stubdump_enabled())
        for (uint64_t i = 0; i < n; i++) {
            const std::string& nm = g_nid_db ? g_nid_db->resolve(slots[i].nid) : std::string();
            fprintf(stderr, "[import-data] #%llu at 0x%llx %s::%s %s\n", (unsigned long long)i,
                    (unsigned long long)(data_base + i * stride), slots[i].lib.c_str(),
                    slots[i].nid.c_str(), nm.c_str());
        }
    return true;
}

bool append_import_data(const std::vector<ImportSlot>& slots, size_t first_new, std::string* err) {
    auto fail = [&](const char* s){ if (err) *err = s; return false; };
    const uint64_t n = slots.size();
    // NOTHING TO APPEND IS SUCCESS, and this test must come BEFORE the aperture requirement below.
    // runtime_load_start_module calls this unconditionally, and an embedder that only ever called
    // install_stubs has no data aperture at all -- which described every runtime PRX load, including
    // the hermetic `runtime_prx_load` test, until this order was fixed. Requiring an aperture in
    // order to append zero slots to it made the aperture a hard prerequisite of ALL runtime module
    // loading. Raised in review of #3541.
    if (first_new == n && first_new == g_ndata) return true;
    if (!g_data_stride) return fail("append_import_data before install_import_data");
    if (first_new > n || first_new != g_ndata)
        return fail("append_import_data: slot table is not an extension");
    const uint64_t mapped_end = page_up(g_ndata * g_data_stride);
    const uint64_t need_end   = page_up(n * g_data_stride);
    if (need_end > kImportDataApertureBytes) return fail("import data table exceeds its aperture");
    if (need_end > mapped_end) {
        void* want = (void*)(uintptr_t)(g_data_base + mapped_end);
        void* got = VirtualAlloc(want, need_end - mapped_end, MEM_COMMIT, PAGE_READWRITE);
        if (!got || got != want) return fail("VirtualAlloc import data extension failed");
    }
    for (uint64_t i = first_new; i < n; i++)
        seed_import_data(slots[i].nid,
                         (uint8_t*)(uintptr_t)(g_data_base + i * g_data_stride),
                         (size_t)g_data_stride);
    g_ndata = n;
    if (stubdump_enabled())
        for (uint64_t i = first_new; i < n; i++) {
            const std::string& nm = g_nid_db ? g_nid_db->resolve(slots[i].nid) : std::string();
            fprintf(stderr, "[import-data] +#%llu at 0x%llx %s::%s %s\n", (unsigned long long)i,
                    (unsigned long long)(g_data_base + i * g_data_stride), slots[i].lib.c_str(),
                    slots[i].nid.c_str(), nm.c_str());
        }
    return true;
}

uint64_t import_data_addr(uint64_t idx) {
    return g_data_stride ? g_data_base + idx * g_data_stride : 0;
}

void install_sigaltstack() {}   // Windows delivers exceptions on the runtime's own guard stack

void install_trap_handler() {
    static bool installed = false;
    if (installed) return;
    installed = true;
    AddVectoredExceptionHandler(1 /*first*/, veh);
    // Pages may only be closed under a guest whose red zone survives the fault.
    if (host::start_off_stack_faults(handle_closed_page))
        host::guest_write_watch_set_fault_onstack(true);
}

int recovery_thunk_call_rsp_mod16() {
    return prosper_veh_recover_call_rsp_mod16 == ~uint64_t{0}
         ? -1 : (int)prosper_veh_recover_call_rsp_mod16;
}

uint64_t sse4a_fastpath_patch_count() {
    return (uint64_t)InterlockedCompareExchange(&g_sse4a_fastpath_count, 0, 0);
}

// Diagnostics that need Linux perf_event / int3 patching are unavailable on Windows.
void arm_hwbp_this_thread() {}

void guest_execution_thread_enter(bool primary) {
    // Register the OS thread handle here rather than at the call sites, because there are TWO paths
    // into guest code on the primary thread and only one of them was covered. run_guest_inits()
    // executes every module_start/.init_array entry BEFORE run_entry() is ever reached, so a
    // registration placed in run_entry leaves the whole init phase unreachable by
    // sceKernelRaiseException -- which is exactly the window #2139 is about. Both paths call this
    // function, and register_current_thread_handle is idempotent (it closes and replaces an existing
    // duplicate), so registering here is safe and complete.
    register_guest_execution_thread_handle();
    // PROSPER_HWWATCH_ABS: a data write-watch is per thread, and this is the one boundary every
    // guest thread passes through.
    win_data_watch_arm_current_thread();
    // Windows has no perf_event HWBP backend. Keep that platform contract unchanged while exposing
    // the same guest-entry boundary to CPU-only tests and future Windows diagnostics.
    if (auto hook = g_guest_execution_enter_test_hook.load(std::memory_order_acquire))
        hook(primary, g_guest_execution_enter_test_opaque.load(std::memory_order_acquire));
}

void set_guest_execution_thread_enter_test_hook(GuestExecutionThreadEnterTestHook hook,
                                                void* opaque) {
    if (!hook) {
        g_guest_execution_enter_test_hook.store(nullptr, std::memory_order_release);
        g_guest_execution_enter_test_opaque.store(nullptr, std::memory_order_release);
        return;
    }
    g_guest_execution_enter_test_opaque.store(opaque, std::memory_order_release);
    g_guest_execution_enter_test_hook.store(hook, std::memory_order_release);
}

uint64_t stub_addr(uint64_t idx) { return g_stub_base + idx * g_stub_size; }
uint64_t hle_guest_return_address(uint64_t entry_rsp) {
    if (!entry_rsp) return 0;
    const uint64_t immediate = *(const uint64_t*)(uintptr_t)entry_rsp;
    const bool from_stub = g_stub_size && immediate >= g_stub_base &&
                           (immediate - g_stub_base) / g_stub_size < g_nstubs;
    // The SysV-to-MS bridge consumes 0x58 bytes and CALLS the HLE handler. Including that call's
    // return slot, the original guest return address is 0x60 bytes above the handler-entry RSP.
    if (from_stub) return *(const uint64_t*)(uintptr_t)(entry_rsp + 0x60);
    return immediate;
}
uint64_t invoke_stub(uint64_t idx) {
    if (idx >= g_nstubs) return 0;
    return ((HleFn)(uintptr_t)stub_addr(idx))(0, 0, 0, 0, 0, 0);
}

// MinGW/MSVC both provide the linker-synthesised image base, so this needs no psapi dependency.
extern "C" IMAGE_DOS_HEADER __ImageBase;

namespace {
// The guest-code filter both recoverers share. guest_module_name is the same classifier
// describe_code_address uses, so a frame reported here and a frame in a fault backtrace can never
// disagree about what is guest code. STUB addresses are dropped too: an import stub is prosper's own
// synthesized trampoline, and naming it as the caller answers the question with the mechanism
// instead of the call site.
bool is_guest_call_site(uint64_t a) {
    const char* module = prosper::guest_module_name(a);
    return std::strcmp(module, "mapped/host") != 0 && std::strcmp(module, "STUB") != 0;
}
}  // namespace

int guest_frames_on_stack(uint64_t rsp_seed, uint64_t* out, int max) {
    if (!out || max <= 0 || rsp_seed <= 0x10000) return 0;

    // Bound the scan by the guest thread's own registered stack when it has one, so the walk stops
    // at the real top rather than at an arbitrary window. Without a registration -- the main thread
    // before it is registered, or a thread the guest created behind our back -- fall back to a fixed
    // window, which is why the cap is applied in both branches.
    constexpr uint64_t kWindow = 64 * 1024;
    uint64_t limit = rsp_seed + kWindow;
    void* stack_base = nullptr;
    size_t stack_size = 0;
    if (guest_stack_for_current_thread(&stack_base, &stack_size) && stack_size) {
        const uint64_t top = (uint64_t)(uintptr_t)stack_base + stack_size;
        if (top > rsp_seed && top < limit) limit = top;
    }
    return prosper::host::scan_stack_for_returns(rsp_seed, limit, out, max,
                                                 &addr_readable, &is_guest_call_site);
}

int guest_frames_from_rbp(uint64_t rbp_seed, uint64_t* out, int max) {
    if (!out || max <= 0 || rbp_seed <= 0x10000) return 0;
    // Sibling of the Linux implementation; same walker, same classifier, different readable probe
    // (VirtualQuery here, a pipe write there). Keeping both on host/fault/rbp_chain.hpp is what stops
    // the two platforms' answers to "who called this?" from drifting.
    uint64_t frames[64];
    const int cap = max < 64 ? max * 4 : 64;
    const int walked = prosper::host::walk_rbp_chain(rbp_seed, frames,
                                                     cap > 64 ? 64 : cap, &addr_readable);
    int kept = 0;
    for (int i = 0; i < walked && kept < max; ++i) {
        if (!is_guest_call_site(frames[i])) continue;
        bool duplicate = false;
        for (int j = 0; j < kept; ++j) duplicate |= out[j] == frames[i];
        if (duplicate) continue;
        out[kept++] = frames[i];
    }
    return kept;
}

std::string describe_code_address(uint64_t address) {
    char text[160];
    const char* module = prosper::guest_module_name(address);
    if (std::strcmp(module, "mapped/host") != 0) {
        std::snprintf(text, sizeof text, "%s+0x%llx", module,
                      (unsigned long long)prosper::guest_module_offset(address));
        // #2551 — see the identical note in exec_image_linux.cpp. Kept in step deliberately: this
        // function is the shared guest-address label, and a platform that omitted the annotation
        // would report the same fault two different ways.
        return std::string(text) + prosper::il2cpp::annotation_for_guest_va(address);
    }
    const auto* dos = &__ImageBase;
    const auto base = (uint64_t)(uintptr_t)dos;
    const auto* nt = (const IMAGE_NT_HEADERS*)((const uint8_t*)dos + dos->e_lfanew);
    if (nt->Signature == IMAGE_NT_SIGNATURE && address >= base &&
        address < base + nt->OptionalHeader.SizeOfImage) {
        std::snprintf(text, sizeof text, "prosper+0x%llx", (unsigned long long)(address - base));
        return text;
    }
    // Some other loaded module (a system DLL, a driver shim). Name it rather than printing a bare
    // pointer -- "which DLL" is usually the whole answer for a frame that is not ours.
    HMODULE owner = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCWSTR)(uintptr_t)address, &owner) && owner) {
        wchar_t wide[MAX_PATH]{};
        if (GetModuleFileNameW(owner, wide, MAX_PATH)) {
            const wchar_t* leaf = wcsrchr(wide, L'\\');
            leaf = leaf ? leaf + 1 : wide;
            char narrow[96]{};
            WideCharToMultiByte(CP_UTF8, 0, leaf, -1, narrow, sizeof narrow - 1, nullptr, nullptr);
            std::snprintf(text, sizeof text, "%s+0x%llx", narrow,
                          (unsigned long long)(address - (uint64_t)(uintptr_t)owner));
            return text;
        }
    }
    std::snprintf(text, sizeof text, "host:0x%llx", (unsigned long long)address);
    return text;
}

bool exec_image_statics_destroyed() {   // #2613, see the canary at the top of this file
    return g_exec_image_statics_destroyed.load(std::memory_order_acquire);
}

void register_thread_stack(uint64_t tid, void* base, uint64_t size) {
    std::lock_guard<std::mutex> lk(*g_smx); (*g_stacks)[tid] = { (uint64_t)base, size };
}
void unregister_thread_stack(uint64_t tid) {
    std::lock_guard<std::mutex> lk(*g_smx); g_stacks->erase(tid);
}
// Handles are objects of their own here, and one stops resolving once its thread is gone.
void guest_thread_begins(uint64_t) {}
bool guest_thread_ended(uint64_t) {
    return false;
}
bool guest_stack_for_thread(uint64_t tid, void** base, size_t* size) {
    auto lookup = [&](uint64_t key) {
        std::lock_guard<std::mutex> lk(*g_smx);
        auto it = g_stacks->find(key);
        if (it == g_stacks->end()) return false;
        if (base) *base = (void*)(uintptr_t)it->second.first;
        if (size) *size = (size_t)it->second.second;
        return true;
    };
    if (lookup(tid)) return true;

    // Frontends enter the guest from std::thread. winpthreads cannot always translate that
    // implicit handle with pthread_gethandle(), but a self-query has an unambiguous native ID.
    if (tid == (uint64_t)pthread_self() && lookup(cur_tid())) return true;

    // Windows workers are registered by native thread id because exception delivery and stack
    // limits use Win32 APIs, while the guest sees winpthreads' small pthread_t handle. Translate
    // that handle before looking up another thread's stack. Without this, scePthreadAttrGet(target)
    // missed every worker and IL2CPP's collector scanned the caller's stack instead.
    HANDLE thread = (HANDLE)pthread_gethandle((pthread_t)tid);
    if (!thread || thread == INVALID_HANDLE_VALUE) return false;
    const DWORD native_tid = GetThreadId(thread);
    return native_tid != 0 && native_tid != tid && lookup(native_tid);
}
bool guest_stack_for_current_thread(void** base, size_t* size) {
    return guest_stack_for_thread(cur_tid(), base, size);
}

void set_module_start_param_ranges(const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
    g_modstart_param_ranges = ranges;
}

bool prepare_configured_process_entry(std::string* error) {
    if (process_entry_context().stack) return true;
    return prepare_process_entry(guest_entry_arguments(getenv("PROSPER_GUEST_ARGS")),
                                 getenv("PROSPER_GUEST_ENV"), error);
}

size_t run_guest_inits(const std::vector<uint64_t>& fns) {
    std::string entry_error;
    if (!prepare_configured_process_entry(&entry_error)) {
        std::fprintf(stderr, "[prosper] guest process arguments unavailable before init: %s\n",
                     entry_error.c_str());
        return 0;
    }
    if (!fns.empty()) guest_execution_thread_enter(/*primary=*/true);
    ULONG_PTR stack_lo = 0, stack_hi = 0;
    GetCurrentThreadStackLimits(&stack_lo, &stack_hi);
    if (stack_lo && stack_hi > stack_lo) {
        const uint64_t native_tid = cur_tid();
        register_thread_stack(native_tid, (void*)stack_lo, (uint64_t)(stack_hi - stack_lo));
        t_init_stack_registration.native_tid = native_tid;
    }
    guest_tls_activate_thread();   // give this (main) thread its guest %fs TCB before running guest code
    size_t ok = 0;
    for (uint64_t f : fns) {
        g_trap_kind = 0; t_armed = 1;
        uint64_t argc = 0, argp = 0;
        for (auto& r : g_modstart_param_ranges)
            if (f >= r.first && f < r.second) { argc = 0x10; argp = (uint64_t)&g_modstart_desc; break; }
        if (host::prosper_win_recovery_save(&t_recovery) == 0) {
            call_guest_module_entry(f, argc, argp, 0);
            ok++;
        }
        t_armed = 0;
        if (g_trap_kind) {
            fprintf(stderr, "[prosper] init fn 0x%llx faulted (%s); continuing\n",
                    (unsigned long long)f, trap_detail().c_str());
            fprintf(stderr, "[prosper]   rax=%016llx rbx=%016llx rcx=%016llx rdx=%016llx\n"
                            "[prosper]   rsi=%016llx rdi=%016llx rbp=%016llx rsp=%016llx\n"
                            "[prosper]   r8 =%016llx r9 =%016llx r10=%016llx r11=%016llx\n"
                            "[prosper]   r12=%016llx r13=%016llx r14=%016llx r15=%016llx\n",
                    (unsigned long long)g_rax,(unsigned long long)g_rbx,(unsigned long long)g_rcx,
                    (unsigned long long)g_rdx,(unsigned long long)g_rsi,(unsigned long long)g_rdi,
                    (unsigned long long)g_rbp,(unsigned long long)g_rsp,(unsigned long long)g_r8,
                    (unsigned long long)g_r9,(unsigned long long)g_r10,(unsigned long long)g_r11,
                    (unsigned long long)g_r12,(unsigned long long)g_r13,(unsigned long long)g_r14,
                    (unsigned long long)g_r15);
            fprintf(stderr, "[prosper]   bytes@rip-8:"); dump_fault_bytes(g_fault_rip - 8, 24);
            fprintf(stderr, "  (rip=0x%llx)\n", (unsigned long long)g_fault_rip);
            fprintf(stderr, "[prosper]   bytes@entry:"); dump_fault_bytes(f, 24);
            fprintf(stderr, "  (entry=0x%llx)\n", (unsigned long long)f);
        }
    }
    return ok;
}

BootResult run_entry(const LoadedImage& img) {
    BootResult r;
    std::string entry_error;
    if (!prepare_configured_process_entry(&entry_error)) {
        r.kind = 2;
        r.detail = entry_error;
        return r;
    }
    const ProcessEntryContext context = process_entry_context();
    void* stk = context.stack;
    const size_t STK = context.stack_bytes;
    register_thread_stack(cur_tid(), stk, STK);
    guest_execution_thread_enter(/*primary=*/true);
    arm_diag_breakpoints();
    trace_guest_thread_lifecycle(true, (uint64_t)pthread_self(), cur_tid(), stk, STK);
    // Reuse the guest-backed crt0 vector already visible to eager module initializers. Native
    // getargv and the entry argument must identify the same array, including exact LoadExec data.
    uint64_t sp = context.stack_pointer, rdi = sp, rsi = 0;

    // Describe the switched guest stack in the TEB. We `mov %rsp` to `stk` below, but Windows still
    // thinks the thread's stack is the original host-thread stack (NT_TIB.StackBase/StackLimit). When
    // a guest fault (e.g. the SSE4a INSERTQ/EXTRQ trap) dispatches, ntdll's KiUserExceptionDispatcher
    // compares the (guest) rsp against the (host) StackLimit, decides the stack is exhausted, and
    // raises STATUS_STACK_OVERFLOW (0xC00000FD) instead of delivering the exception to our VEH — so the
    // very first trap after boot killed the process. Point the TEB at the real guest stack for the
    // duration of guest execution; restore it on the recovery path (back on the host stack). This is
    // the standard requirement for running on a manually-allocated stack on Windows.
    NT_TIB* tib = (NT_TIB*)NtCurrentTeb();
    void* teb_save_base = tib->StackBase, *teb_save_limit = tib->StackLimit;

    g_trap_kind = 0; g_fault_addr = 0; g_fault_rip = 0; t_armed = 1;
    if (host::prosper_win_recovery_save(&t_recovery) == 0) {
        tib->StackBase  = (void*)((uintptr_t)stk + STK);   // high end (grows down toward StackLimit)
        tib->StackLimit = stk;                             // low end of the committed guest stack
        guest_tls_activate_thread();   // (re-)apply this thread's guest %fs base immediately before entry
                                       // (idempotent; no syscall on the re-apply path, so fs survives to the jmp)
        register uint64_t e  asm("rax") = img.entry;
        register uint64_t s  asm("r8")  = sp;
        register uint64_t d  asm("r9")  = rdi;
        register uint64_t si asm("r10") = rsi;
        __asm__ volatile(
            "mov %%r8, %%rsp\n\t" "mov %%r9, %%rdi\n\t" "mov %%r10, %%rsi\n\t"
            "xor %%rbp, %%rbp\n\t" "jmp *%%rax\n\t"
            : : "r"(e), "r"(s), "r"(d), "r"(si) : "memory");
        r.kind = 0; r.detail = "entry returned";
    } else {
        tib->StackBase = teb_save_base; tib->StackLimit = teb_save_limit;   // back on the host stack
        r.kind = g_trap_kind; r.detail = trap_detail();
        r.fault_addr = g_fault_addr; r.fault_rip = g_fault_rip;
        r.rbp = g_rbp; r.rsp = g_rsp; r.rax = g_rax; r.rdi = g_rdi;
        r.rsi = g_rsi; r.rdx = g_rdx; r.rbx = g_rbx;
        t_armed = 1;
        if (host::prosper_win_recovery_save(&t_recovery) == 0) {
            uint64_t bp = g_rbp;
            for (int i = 0; i < 24 && bp > 0x10000; i++) {
                if (!addr_readable(bp) || !addr_readable(bp + 8)) break;
                uint64_t ret = *(uint64_t*)(uintptr_t)(bp + 8);
                if (ret) r.backtrace.push_back(ret);
                uint64_t nbp = *(uint64_t*)(uintptr_t)bp;
                if (nbp <= bp) break;
                bp = nbp;
            }
        }
        t_armed = 0;
    }
    trace_guest_thread_lifecycle(false, (uint64_t)pthread_self(), cur_tid(), stk, STK);
    unregister_thread_stack(cur_tid());
    return r;
}

} // namespace prosper
#endif // _WIN32
