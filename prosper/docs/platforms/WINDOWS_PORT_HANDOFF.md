---
kind: status
status: current
---

# Windows native port — handoff (2026-07-16)

For users of the prebuilt archive, start with `WINDOWS_RELEASE.md`. This document is the engineering
build, validation, and debugging handoff.

The Windows native core boots The Messenger (`PPSA24651`) through IL2CPP and repeated GC
stop-the-world cycles, drives real GPU draws, and presents 1920x1080 frames. The fence-field,
binary-file-read, and asynchronous-GC blockers were fixed in #672, #673, and #678 respectively.
Issue #683 adds and validates the SDL3/Vulkan window, audio and controller frontends plus the normal
sampled screenshot tool. Its native fresh-save route now reaches a fully lit first-level frame at
1920x1080 and exits cleanly. During that acceptance run, #688 exposed and fixed a stale Windows
readability stub that allowed a null dynamic-fetch table to reach a host dereference.

## What works today

The guest, on Windows (MinGW, native), reproducibly:
- Boots through SELF/ELF load → multi-module link → `module_start` init → guest `%fs` TLS.
- Spawns the full Unity thread ecosystem (Job.Worker 0–12, Background Job.Worker 0–15,
  AssetGarbageCollectorHelper ×13, Loading.AsyncRead, BatchDeleteObjects, …).
- Streams assets (positioned file IO), reaches VideoOut display setup (1920×1080, 3 buffers),
  registers flip/vblank/EOP equeues, and does an initial `GpuFlip` of buffer 0.
- Compiles 36 real shaders and submits GPU command buffers; the executor decodes real PM4
  (`WriteData`/`ReleaseMem`/`WaitRegMem`) and delivers flip/vblank/EOP events.
- Delivers IL2CPP's exception-type `0x1e` asynchronously on the requested target thread, allowing
  repeated GC stop-the-world suspend/resume cycles to complete.
- Runs the shared live Vulkan renderer and presents 1920x1080 frames on an NVIDIA host. This predates
  #1270 (2026-07-24), which is platform-independent: `prosper-app` now defaults to GPU present (the
  renderer's device is adopted and its front-buffer image is blitted straight to the swapchain, no CPU
  round-trip) on Windows exactly as on Linux, with the CPU present/readback path as the
  `PROSPER_APP_GPU_PRESENT=0` fallback.
- Builds SDL3 with native Win32 video, WASAPI audio, XInput/HIDAPI controllers, and Vulkan support.

### Current GC delivery model (#690)

Do not reintroduce `SuspendThread`/`SetThreadContext` as the normal exception path. Restoring a context
captured inside a native wait after waking it resumes stale `ntdll` state. Windows now queues the stop,
wakes the target's registered wait, and runs the guest handler cooperatively at an HLE boundary on a
dedicated alternate stack. `PROSPER_WIN_LEGACY_EXC=1` is the diagnostic opt-out.

Wait registrations are per nesting level, not merely per thread. The GC callback performs its own
semaphore waits, so a single thread-local registration lets the inner wait erase the still-live outer
wait. Condition interruption also increments its sequence before waking, which closes the wake-before-
`WaitOnAddress` race. Run `test_win_exception_delivery.exe` after touching any of these paths; its
nested-wait case deliberately holds the handler after the inner wait returns and proves the outer wait
is still discoverable. `PROSPER_APP_STALL_DUMP_MS=<milliseconds>` makes `prosper-app` dump the bounded
exception ring when presented-frame progress stops, and `PROSPER_VEHLOG=1` adds fatal worker context.

`PROSPER_SYNC_RING=<events>` retains the last N synchronisation events (wait-enter / wait-wake /
signal / broadcast / interrupt) in a lock-free ring, dumped by `prosper-app`'s timed guest-state dump
alongside the thread snapshot. It exists for the case a thread snapshot cannot explain: a TOTAL guest
deadlock, where the snapshot shows where all ~76 threads stopped but nothing shows how they got there,
and once the deadlock is complete there is nothing left running to log anything. Use it, not
`PROSPER_SYNCLOG`, when the failure is timing sensitive -- it is plain stores rather than `fprintf`,
so it does not serialise the very race being studied. Size it for the run: Blue Prince emits ~200k
events in the 100 s before it deadlocks, and a small ring drops exactly the objects of interest (the
ones whose last activity is OLDEST). The dump header reports the true total and the retained window,
so a truncated history is visible rather than silently passing as complete. Correlate it with the
snapshot using `tools/re/waitgraph.py`, which builds the wait-for graph -- each parked thread against
the thread that last woke its object -- and names the roots and any cycle.

Validation on 2026-07-16: 30 consecutive exception-suite passes and 12/12 fresh-save Blasphemous 2
Windows boots reached 360 presented frames with no stall or early exit. This validates boot/GC stability,
not the title-to-menu graphics transition; tiled 2D compute storage writeback remains tracked in #787.

Merged PRs that got it here (all `#ifdef _WIN32` — Linux/macOS unaffected, CI green on all 4 platforms):
- **#624** substrate: `exec_image_win.cpp` (VirtualAlloc mapping, VEH fault handler, SysV↔MS-x64 stub
  trampoline, host→guest SysV call trampoline `prosper_call_guest_sysv`, `__builtin_setjmp` recovery,
  TEB stack bounds), memory HLE (`hle_kernel_mem.cpp`), guest `%fs` TLS via FSGSBASE + VEH re-apply.
- **#628** lazy-commit reserved pages + guest worker-thread trampoline (SysV ABI + `%fs` TLS).
- **#655** build+init the live Vulkan renderer on Windows (CMake `find_package(Vulkan)` into `if(WIN32)`).
- **#658** reserve-alignment >64 KiB, worker-thread stack registration, sync diagnostics.
- **#663** `sceKernelWaitOnAddress` on the **native Win32 futex** (`WaitOnAddress`/`WakeByAddress*`) —
  fixed a lost-wakeup (global condition_variable + `notify_one`) that made the boot nondeterministic.
- **#665** positioned/vectored file IO (`pread`/`pwrite`/`*v`) via `ReadFile`/`WriteFile`+`OVERLAPPED`
  — unblocked Unity asset streaming (they'd returned -1).
- **#667** `futex_wake` (GPU RELEASE_MEM/EOP → `wake_label_waiters`) via native `WakeByAddressAll`
  (was a no-op on Windows) + native wait registers `futex_wait_enter/exit`.
- **#664** HDR support tracking issue (benign `sceSystemServiceGetHdrToneMapLuminance` stub).

## Resolved blocker (#672): GPU fence fields were garbage on Windows

The guest submits SubmitDcb #1 (a **sync-only** Dcb, 0 draws) and then wedges before submitting the
first **draw** Dcb. The executor logs:

```
[agc] WaitRegMem #0 NOT satisfied at fold time: [0x21a9fb40008]&0x0 = 0x0, func=3 ref=0x21a97f679a8 — dependency violated
```

Compare the very first `ReleaseMem`/`WaitRegMem` fence pair, Linux (renders 330 frames) vs Windows:

```
LINUX  : ReleaseMem action=0x28 dst=0x1 addr=0x…41da8 data_sel=0x2          data=0x1
         WaitRegMem  func=3 addr=0x…41da8 ref=0x1          mask=0xffffffff
WINDOWS: ReleaseMem action=0x28 dst=0x1 addr=0x…40008 data_sel=0x21a97f679a8 data=0x28
         WaitRegMem  func=3 addr=0x…40008 ref=0x21a97f679a8 mask=0x0
```

On Linux `data_sel=0x2, data=0x1, mask=0xffffffff` (a normal "write 1, wait for ==1" fence). On Windows
`data_sel`/`data`/`ref`/`mask` are garbage (`data_sel` is a heap *address*, `mask=0`). So the fence
writes the wrong value / the wait can never be satisfied → the guest's render thread never proceeds to
draws. **Rendering is gated entirely on decoding these fence fields correctly.**

### Confirmed root cause: stack-argument ABI in HLE handlers (args 7+)

The fence builders read their high arguments off the stack via `__builtin_frame_address(0)`:

- `agc_cb_release_mem` (`hle_agc.cpp` ~line 438): `volatile uint64_t* fp = __builtin_frame_address(0);
  uint64_t data_sel = fp[2], data = fp[3];`  (Sony ABI: `data_sel` = 7th arg, `data` = 8th arg, both
  passed on the **guest stack**, not in the 6 arg registers.)
- `agc_acb_dma_data` (~line 395): same pattern, `fp[2]`/`fp[3]` = `src_imm`/`num_bytes`.
- Likely the WaitRegMem builder and any other HLE reading a 7th/8th arg.

This `fp[2]/fp[3]` offset is **calibrated for the Linux import stub, which is a bare tail-`jmp`** — so
the guest's stack (return address at `[rsp]`, stack args 7,8 just above) is directly under the handler's
frame. **The Windows import stub is different**: `emit_impl` (`exec_image_win.cpp`) does
`sub rsp,0x38; mov [rsp+0x20],r8; …; call rax` — it converts SysV→MS-x64 and **`call`s** the handler,
inserting the stub's frame + 32-byte shadow space + the stub return address between the handler and the
guest's stack args. So in the handler, `__builtin_frame_address(0)` + `fp[2]/fp[3]` point into the
stub's shadow space / saved registers — **not** the guest's 7th/8th args. Hence garbage
`data_sel`/`data` (and the mislabeled `ref`/`mask`, which the same packet derives).

This is the same *class* as the already-fixed host→guest ABI bugs (`run_guest_inits`, the worker-thread
entry), but for the **guest→host** direction and specifically for **stack-passed args beyond the 6
registers**. The 6 register args are converted correctly by the stub (that's why everything else works);
only handlers that reach past arg 6 into the guest stack are affected.

### Implemented fix and validation

`emit_impl` now copies guest stack args 7-9 into the standard Microsoft-x64 outgoing argument slots;
Linux's guest-FS swap stub re-pushes the same three arguments with valid SysV alignment. Fixed-arity AGC
handlers take explicit args 7-9 instead of decoding compiler frames. `test_hle_stack_args` calls a real
generated stub with nine sentinels and checks alignment/return value; `test_agc_submit` checks the actual
ReleaseMem/WaitRegMem packet fields.

Native runtime validation: `data_sel=2 data=1`, `ref=1 mask=ffffffff`, no `NOT satisfied`, SubmitDcb #1
completes. The later #673 metadata and #678 GC-delivery blockers are also resolved; do not reopen the
solved fence investigation when diagnosing a later Windows failure.

## Full frontend build and validation (native Windows, MinGW)

### Native Clang TLS profile (#4078)

Clang cannot capture SysV variadics on a Windows target. This profile therefore uses the existing
same-sysroot GCC **only** for the three trivial guest capture frames and the two independent test
compiler readers. Formatting, capture/checkpoints, assertions and nontrivial TLS remain on Clang.
The producers have no TLS, global initialization, destructor ownership or SEH cleanup. Their actual
arguments/header dependencies are retained locally for build-identity auditing; they are not exported
into diagnostic cases. The registered ABI tests execute all three real printf-family stubs with both
integer and floating-point stack overflow. This is not a new assembly/va_list implementation.

WinLibs GCC16.1 POSIX UCRT has a reproduced C++ TLS lifetime defect: its emulated TLS allocation
is freed from winpthreads cleanup before the C++ destructor runs. This can crash concurrent warm
shader-key lookups with diagnostic exports armed. Shared linkage does not correct the measured
failure. Do not disable scratch/export to claim correctness.

The opt-in native Windows GNU-ABI Clang profile uses existing LLVM and MinGW installations and
selects native TLS explicitly. It installs nothing and requires a **new owned build directory**:

```powershell
cmake -S prosper -B prosper/build-native-clang -G Ninja `
  '-DCMAKE_TOOLCHAIN_FILE=cmake/windows-native-clang.cmake' `
  -DPROSPER_NATIVE_CLANG_ROOT=<EXISTING_LLVM_ROOT> `
  -DPROSPER_NATIVE_MINGW_ROOT=<EXISTING_MINGW_ROOT> `
  -DCMAKE_BUILD_TYPE=Release -DPROSPER_APP=OFF `
  -DGAME_DUMP=<DUMP_ROOT>/PPSA24651-app0
cmake --build prosper/build-native-clang -j6 --target test_native_tls_lifetime
ctest --test-dir prosper/build-native-clang --no-tests=error -R '^native_tls_lifetime$' --output-on-failure
```

`native_tls_lifetime` asserts 800 constructor/destructor pairs plus bounded payload ownership under
allocation pressure. It runs without prosper_core, GPU or game execution and does not waive the
ordinary shader-cache/export regressions. Inspect actual compile/link commands and TLS lowering,
not only the requested profile name. An otherwise identical Clang `-femulated-tls` control reproduces
the failure; native TLS passes the standalone reproduction. The legacy GCC recipes below remain
historical/diagnostic on the affected runtime, not a claim that GCC16.1 is lifetime-safe.

The normal interactive path is now one command from the repository root. It configures the full
SDL3 video/audio/controller build when needed and then launches the title in the native window:

```powershell
.\prosper\scripts\run-windows.ps1 .\PPSA24651-app0
```

Use `-TestPattern -Frames 120` for a no-game swapchain smoke, or `-NoBuild` after the first build.
The explicit commands below remain the diagnostic recipe when compiler or CMake configuration needs
to be controlled directly.

Required tools are WinLibs MinGW-w64 UCRT `gcc/g++.exe`, Ninja, CMake, and a Vulkan SDK with
`VULKAN_SDK` set. Configure the window, SDL3 audio/controller, live renderer, and screenshot tool
directly from PowerShell:

```powershell
$wlb = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin"
cmake -S prosper -B prosper/build-mingw-app -G Ninja `
  -DCMAKE_BUILD_TYPE=RelWithDebInfo `
  -DCMAKE_C_COMPILER="$wlb\gcc.exe" -DCMAKE_CXX_COMPILER="$wlb\g++.exe" `
  -DPROSPER_APP=ON -DPROSPER_AUDIO_SDL3=ON -DPROSPER_PAD_SDL3=ON `
  -DGAME_DUMP=<DUMP_ROOT>/PPSA24651-app0
cmake --build prosper/build-mingw-app -j 8
```

Smoke-test the actual SDL window and Vulkan swapchain without a game, then run the game frontend:

```powershell
prosper/build-mingw-app/prosper-app.exe --test-pattern --frames 120
$env:PROSPER_GUEST_ARGS = '-force-gfx-direct'
prosper/build-mingw-app/prosper-app.exe --dump <DUMP_ROOT>/PPSA24651-app0
```

For unattended evidence, `screenshot.exe` uses Windows Imaging Component to write normal PNGs and
creates missing output directories. The following is the measured fresh-save acceptance route. It
samples every ten seconds to keep the evidence compact while retaining boot, menu, loading, fade, and
fully lit first-level milestones:

```powershell
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$env:PROSPER_PAD_SCRIPT = '@<REPO_ROOT>/prosper/scripts/messenger/reach-first-level-windows.pad'
$env:PROSPER_PAD_SCRIPT_LOG = '1'
$env:PROSPER_SAVEDATA_DIR = "$env:TEMP/prosper-messenger-$stamp"
prosper/build-mingw-app/screenshot.exe <DUMP_ROOT>/PPSA24651-app0 `
  --seconds 10 --count 36 --out "$env:USERPROFILE/Downloads/messenger-windows-$stamp" `
  --min-distinct-frames 25 --min-pixel-distinct-frames 10 --require-composited-frame
```

Use `--seconds 1 --count 360` when a complete one-frame-per-second sequence is more useful than a
compact acceptance sample. The validated 2026-07-14 run completed 36/36 captures at 360.3 seconds,
reported 36 distinct source frames and 23 distinct pixel frames, and showed the fully lit level in
the final PNG with process exit 0.

Use a new `PROSPER_SAVEDATA_DIR` for every fresh-save route validation. The manifest and PNG count
prove capture health; inspect the final PNGs too, because delivered input does not prove that the
intended game state was reached. Wall-time routes are renderer-speed sensitive, so use the dedicated
Windows route for native full rendering and keep `PROSPER_PAD_SCRIPT_LOG=1` enabled.

## Core diagnostics build

This smaller Git Bash recipe remains useful when only `boot_trace` and verbose core diagnostics are
needed. It shares the same compiler and Vulkan SDK prerequisites as the full build above:

```bash
WLB="$HOME/AppData/Local/Microsoft/WinGet/Packages/BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe/mingw64/bin"
export PATH="$WLB:$PATH"   # + the Ninja package bin
cmake -S prosper -B prosper/build-mingw-vk -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_C_COMPILER="$WLB/gcc.exe" -DCMAKE_CXX_COMPILER="$WLB/g++.exe" \
  -DGAME_DUMP=<DUMP_ROOT>/PPSA24651-app0     # VULKAN_SDK must be in env
cmake --build prosper/build-mingw-vk --target boot_trace -j8
```

Run from Git Bash (guest-fs is default-on on Windows):

```bash
cd prosper/build-mingw-vk
PROSPER_GFXLOG=1 PROSPER_GUEST_ARGS=-force-gfx-direct PROSPER_RENDER=1 \
  PROSPER_FRAME_DIR=/some/dir ./boot_trace.exe <DUMP_ROOT>/PPSA24651-app0
```

Performance diagnostics: set `PROSPER_RENDER_TIMING=1` for aggregate graphics/compute stage timings, or
`PROSPER_RENDER_TIMING=detail` to include slow individual texture decodes. The output and bucket definitions
are documented in `FRONTEND_APP.md`; rolling `[render-window]` lines cover the latest 25 operations rather
than averaging away the current scene. Use `PROSPER_RENDER_TIMING_DETAIL_MIN_SUBMIT=N` to defer detailed
texture lines until the scene being profiled. Backend output also reports transient Vulkan memory-pool statistics;
use `PROSPER_NO_MEMORY_POOL=1` for a direct allocate/free A/B run, or `PROSPER_MEMORY_POOL_MB=<MiB>` to
override the default 512 MiB graphics budget. Compute allocations use a separate budget: 640 MiB of the PC's
memory, and on a discrete GPU also an eighth of the card (at most 3 GiB). `PROSPER_COMPUTE_MEMORY_POOL_MB=<MiB>` sets each of the two. Graphics shader translation is cached by shader
bytes plus descriptor-interface semantics; `PROSPER_NO_SHADER_CACHE=1` disables it for comparison and
`PROSPER_SHADER_CACHE_MB=<MiB>` overrides its 128 MiB budget. Timing windows report shader hits/misses and
miss compilation time. Run `test_shader_recompile_cache` after changing the key or recompiler contract.
Frontend windows also report texture resource uses as `textures` and callback-local duplicate decodes
avoided as `reused`, plus exact-byte cross-submit `texture_cache` hits/misses/invalidations. The persistent
cache covers guest-backed linear/tiled 2D `Unorm8` (1-4 components) and BC1-BC7 sampled textures. Its
default ceiling is one eighth of host physical memory, clamped to 1-2 GiB; use
`PROSPER_NO_TEXTURE_DECODE_CACHE=1` for an A/B or `PROSPER_TEXTURE_DECODE_CACHE_MB=<MiB>` to change the
budget. Do not infer descriptor-table
identity from shader/user-SGPR values alone:
pointed-to guest memory is mutable, and that cache experiment stalled Messenger at its loading screen.
See `FRONTEND_APP.md` for the invalidation requirement.

Immutable shader span/dispatch/interpolation analysis is separately byte-validated and bounded to
64 MiB. `PROSPER_NO_SHADER_ANALYSIS_CACHE=1` restores direct analysis for an A/B;
`PROSPER_SHADER_ANALYSIS_CACHE_MB=<MiB>` changes the bound. This cache never stores concrete user
SGPR or descriptor-table contents.

Diagnostics (env, all off by default): `PROSPER_GFXLOG` (`[gfx]`/`[agc]` PM4 decode + the `NOT satisfied`
fence log), `PROSPER_EVLOG` (`[ev]` equeue/flip/EOP), `PROSPER_SYNCLOG` (`[sync]` WaitOnAddress/Wake with
native thread id + validated guest caller, `[sync2]` cond/sema/EventFlag), `PROSPER_EXCLOG` (GC exception
raise/deliver/resume), `PROSPER_MEMLOG`, `PROSPER_VEHLOG`, and boot_trace `[memclass]`. Compare with a
known-good Linux capture when separating cross-platform frontend faults from shared renderer faults. For a
long boot, `PROSPER_SYNCLOG_DELAY_MS=N` suppresses the high-volume `[sync2]` stream until N milliseconds
after the first synchronization call, retaining normal progression before the suspected boundary.
`PROSPER_SYNCLOG_PTHREAD=0xN` restricts `[sync2]` records to one guest pthread when a full trace perturbs
the title; pair it with the app's guest-thread checkpoint to obtain the pthread id.
`PROSPER_SYNCLOG_COND_ONLY=1` further suppresses semaphore and event-flag records while retaining raw
condition waits/signals/broadcasts.
`PROSPER_SYNCLOG_SEMA_ONLY=1` instead keeps semaphore records. With a pthread filter, the last semaphore
that thread waits on becomes the focus, so matching signals from other threads are retained automatically.

## Gotchas learned (so the next agent doesn't relearn them)

- **A thread joined from a static destructor can deadlock against the CRT's own exit table, and the
  usual suspects are the wrong ones.** `main` was red on Windows MinGW for a day with
  `capture_tunables (Timeout)` — a hang with no assertion output. The recorded hypothesis was the
  natural one, and it was **falsified**: the writer thread was neither unjoined nor waiting on a
  signal that never arrived. `gdb` on the hung process put it inside `fprintf`:

  ```
  Thread 1 (main)    _execute_onexit_table -> ~InteractiveFrameBundle -> std::thread::join
  Thread 2 (writer)  __pformat_float -> __gdtoa -> __Balloc_D2A -> dtoa_lock -> atexit
                     -> _register_onexit_function -> RtlEnterCriticalSection   [blocked]
  ```

  MinGW's float formatting lazily registers an `atexit` handler the first time `__gdtoa` allocates,
  taking the CRT onexit-table critical section — the lock the exiting main thread already holds
  while walking that table. Linux never sees it: the mechanism is MinGW's `gdtoa`.

  **The general rule: a thread still doing work while another thread runs static destructors must
  not touch anything that can lazily initialise CRT state.** `%f` is the one that bit us; any first
  use of a facility that registers cleanup would do. Prefer integer formatting on such a thread, and
  prefer draining worker threads explicitly before `main` returns over relying on a destructor to
  join them. Fixed in #3470 / PR #3492.

- Windows resets the user `%fs` base to 0 on every kernel transition; guest TLS survives only via the
  VEH `wrfsbase` re-apply (`hle_kernel_mem.cpp`/`guest_tls.cpp`). Native FSGSBASE (`rd/wrfsbase`,
  `WaitOnAddress`, `WakeByAddress*`) works and needs `-lsynchronization` (linked into `prosper_core`).
  - **That re-apply is fault-driven, so anything that SWALLOWS the fault silently breaks guest TLS.**
    `PROSPER_NULL_PAGE` did exactly that until #2112: Windows cannot map the reserved bottom 64 KiB, so
    the VEH emulates a faulting low-address read by zeroing the destination register and stepping over
    the instruction — and `decode_low_read_dest` treated the `0x64`/`0x65` segment prefixes as ignorable,
    so a drifted-base `%fs` read looked like a read of a guest null field. The distinction is about
    meaning, not encoding: with no override the faulting linear address IS what the guest computed, so a
    sub-64-KiB fault really is a null-field read; with an FS/GS override it is `segbase + offset`, so a
    low fault means *our* base is wrong and the guest's offset was small. Fixed by declining FS/GS in the
    decoder; CS/DS/ES/SS stay ignorable because x86-64 forces those bases to zero.
  - **Do not restate #2112's original diagnosis: it said page 0 is "mapped and readable" on Windows so
    the `%fs` read *succeeds* and returns zeros.** That is the Linux mechanism. On Windows the read does
    fault; the null-page *emulator* then answered it. The conclusion ("`PROSPER_NULL_PAGE` and the
    fault-driven re-apply are mutually incompatible") was right, but the route to it was not — and the
    route is what tells you where the fix goes. `PROSPER_NULL_PAGE_LOG=1` settles it in one run: a
    `[nullpage]` line whose rip is the instruction *after* the faulting `%fs` access is the signature.
  - The symptom does not look like a TLS bug, which is why it cost a title's whole boot: the emulated
    read succeeds, and the crash lands on the *next* instruction at a nonsense address
    (`0xfffffffffffffff0` = `[rax-0x10]` with `rax` fabricated to 0), pointing at the guest rather than
    at us.
- CRT `longjmp` does an SEH unwind that cannot cross guest/asm frames. Windows uses the explicit
  `host/fault/win_recovery.*` no-unwind bridge, saving actual Microsoft-x64 host registers. Do not
  substitute compiler `__builtin_setjmp/longjmp`: native Clang's saved frame address can differ from
  its actual biased RBP, breaking the resumed caller's local accesses (#4265).
- `boot_trace` on Windows is nondeterministic-crash-prone ONLY if a diagnostic reads raw stack words —
  the sync-caller scanner is `VirtualQuery`-guarded now; keep any new stack-walk guarded.
- Windows file descriptors must use binary mode for guest assets. Text-mode reads can translate
  bytes and corrupt metadata even when the same path works on Linux (#673).
- Asynchronous GC delivery must wake a target blocked in `WaitOnAddress`; rewriting its context alone
  is insufficient because it may never return to guest code (#678).
- Dynamic-fetch constant folding must reject unreadable guest ranges on every host. The native
  renderer exercises this path; an unconditional Windows readability stub caused #688.
- **The two call directions are NOT symmetric, and only one of them is handled for you.**
  `guest -> host` conversion happens in the emitted import-stub trampoline. **Nothing converts a call
  going `host -> guest`.** So any host code that calls through a guest function pointer must route
  through `prosper_call_guest_sysv` / `prosper_call_guest_sysv4` (`exec_image_win.cpp`) — a direct
  call compiles as MS-x64 (`rcx/rdx/r8`) into guest code reading SysV (`rdi/rsi/rdx`), and the
  arguments arrive **shifted by one position**.
  - This is invisible at the type level, which is why it survives review: `PROSPER_SYSV_ABI` is
    **empty on every platform today** (the attribute conflicts with MinGW's SEH unwinding, see
    `dispatch.hpp`), so a pointer declared with it looks like it carries the convention and does not.
  - Symptom shape: the guest dereferences one of our scalars as a pointer and dies on the primary
    thread, taking every thread waiting on it down too — so it presents as a *total deadlock*, not as
    an ABI bug. That is #2194 / #2200, which is what stopped Blue Prince reaching gameplay on Windows.
  - Diagnose it by capturing **both sides of the same call**: what prosper passed, and what the guest
    received. `[dcbfull] need=7 cb=0x… user=0x20108ddf50` against a fault report reading
    `rdi=0x7 rsi=0x40000000 rdx=0x7` shows the shift directly — our second argument in the guest's
    third register — rather than leaving it to inference.
  - **Read the bool return as ONE BYTE.** SysV returns `bool` in `AL` with the upper bits of `RAX`
    unspecified; a guest epilogue of `setbe al` leaves them dirty, so testing all 64 bits gives a
    wrong answer intermittently.
  - As of #2200 a sweep found no other direct `host -> guest` call in the HLE. One adjacent gap is
    worth knowing rather than rediscovering: NGS2 `SystemRender` fires guest waveform-block callbacks
    on Linux only — non-Linux registers the plain handler and those callbacks **do not fire at all**
    (`hle_audio.cpp:3607`). That is a missing feature, not a mis-converted call.
- `sceKernelMprotect` on Windows accepts guest memory the VA tracker (`g_maps`) does not own, but
  **only inside a fixed guest MODULE-CODE aperture** — the eboot, the PRXes, the plugin and
  runtime-PRX pools (`guest_va_in_module_code`). Those images are mapped by the exec substrate's
  `VirtualAlloc`, so they never enter `g_maps`, and a title mprotecting its own segment must succeed
  the way POSIX `mprotect` does (#2101: The Messenger abandoned AGC device init over the refusal).
  Everything else still fails: `MEM_FREE`, `MEM_RESERVE` with no tracker backing, a tracked mapping
  the tracker calls uncommitted over committed host pages, and any committed page outside every
  module aperture. **`guest_module_name(a) != "mapped/host"` is the wrong test for this** — it also
  matches `[BOOT_STUB, BOOT_STUB_END)`, which is prosper's OWN emitted import trampolines, committed
  by `install_stubs`' plain `VirtualAlloc` and therefore untracked exactly like a module image; using
  it let a guest strip execute permission from every HLE entry point (#2144 F2).
- The tracker snapshot that decides all of the above (`tracked_mapping_slices`) must be the *complete*
  coverage of the span. Returning early on the first untracked hole silently reclassified every tracked
  slice above it (#2144 F1), and **two** consumers read that vector for completeness, not one:
  `tracked_slices_back_host_reservation` in the `MEM_RESERVE` arm, and — less obviously —
  `next_slice_base` in the `MEM_COMMIT` arm, which is *derived from the vector* and collapses to
  `region_end` when it is truncated, so the untracked gap handed to the aperture test is a different
  range than it should be. Reason about both before changing that function; a safety argument covering
  only the first one is the shape of mistake that produced #2144 in the first place.
- Accepting a tracker-backed `MEM_RESERVE` region is **not** a relaxation. `win_protect`'s own
  precondition comment (added 2026-07-18 in `536b64bd`, well before #2117) already states it: reserved
  pages take a tracking-only protection change, matching the POSIX `PROT_NONE` reservation path. The
  `MEM_RESERVE` arm pushes nothing into `committed`, so no `VirtualProtect` runs for it at all — the
  entire effect is a success return plus `k_mprotect`'s `retrack_prot` on a range the tracker already
  owns. Truncation never implemented a narrower *policy*; it just made that arm unreachable whenever
  anything untracked preceded the reservation.
- Note that #2117 narrowed the allowance during review: its PR body still describes the withdrawn first
  cut, which accepted any committed page.

- **The host's own allocations must not live in the guest's address range, and by default on
  Windows they did.** A PE linked with `HIGH_ENTROPY_VA` — the default for current binutils and for
  lld — has the base of its bottom-up allocations (main-thread stack, PEB/TEBs, heaps, then every
  later `VirtualAlloc(NULL)`) drawn from the low terabyte, which is exactly where the guest's
  range `[16 GiB, 1008 GiB)` lives. So the host's memory sat at a different place inside the
  guest's range on every launch. Most of the time nothing notices. A UE4 title notices one launch
  in five or so: its 512 GiB MallocBinned3 arena must cover `[0x7c00000000, 0xa000000000)`
  wherever it is placed, a host allocation there gets the reservation refused, and the title
  deadlocks in its allocator bootstrap before printing anything (#4426).
  The fix has two halves, and the second exists because of the first. **(1)** An executable that
  boots a guest is linked through `prosper_hosts_a_guest()` (`prosper/CMakeLists.txt`), which
  clears the flag; its bottom-up allocations then start below 16 MiB and the guest's range starts
  out empty. **(2)** `boot_program()` first reserves whatever is free below 4 GiB at that moment
  (`host::confine_host_allocations_above_4gib`), so an allocation that needs fresh address space
  from then on — a new thread's stack above all, and guest thread stacks are host allocations —
  lands in `[4 GiB, 16 GiB)`: above the values that code taking guest addresses reads as
  immediates, below what the guest places.
  What to keep in mind.
  - The symptom that should send you here is *placement that varies between launches of the same
    binary* — an arena at `0x7c00000000` on one run and `0x2000000000` on the next was this, one
    notch short of fatal.
  - **(2) is best effort, not a floor.** What existed before the boot stays below 4 GiB: the main
    thread's stack, the frontend's early allocations, and any heap segment already there, which
    keeps serving small allocations. It runs once, so low address space freed later is not
    reserved again. Measured on Kena: 15-16 thread stacks stayed below 4 GiB and 93-126 landed in
    `[4, 16)` GiB; which threads the 15-16 are was not traced.
  - **Low host memory is live memory.** A truncated or byte-shifted guest pointer in
    `[64 KiB, 4 GiB)` can now land on the host's pre-boot stacks and heap instead of faulting, where
    a position-independent Linux build has nothing mapped there. Keep it in mind when a corruption
    shows up only on Windows.
  - **Guest requests below 4 GiB meet the host's reservation.** A fixed guest reservation there
    fails and a hinted one is placed elsewhere; a path that commits at the hint without reserving
    (`sceKernelBatchMap`'s flexible op, through `win_commit`) can still commit pages INSIDE that
    reservation. No title is known to ask for any of these.
  - **Host-placed guest memory is now always low.** The few guest-visible allocations prosper
    places with an unconstrained host call (the primary guest stack, `win_commit(0, …)`, the legacy
    reserve fallback) land low on every launch — in `[4, 16)` GiB, or in a hole below 4 GiB that
    the best-effort reservation left — instead of at a random point of the low terabyte. Two
    consumers have address floors above that and would ignore such a pointer:
    `hle_audio.cpp` drops a waveform block pointer below 8 GiB, and `agc_shader_layout.cpp` skips a
    buffer descriptor whose base is below 64 GiB. Neither is known to be handed such memory.
  - **The host has `[4, 16)` GiB, 12 GiB, to itself.** prosper's own SSE4a chain cache is a fixed
    allocation just under 16 GiB and fails soft if the host got there first. Past 16 GiB the host's
    lowest-first allocations spill into the gaps of the guest's FIXED map — between module bases,
    then the import-stub window, then the runtime-PRX pool — not into the automatic window. Nobody
    has measured a long session against that (3 GiB at 14 s of a Kena boot); reserving the guest's
    range up front is #4513.
  - The instrument for "what is in the guest's range" is `host::query_guest_range_occupancy`; a
    huge reservation that cannot be placed now prints it (`[memhle] reserve FAILED …`).

## Ruled out

- **Clearing `HIGH_ENTROPY_VA` for EVERY executable is the fix for the guest-range collision.**
  Rejected by the test suite the first time it ran (#4426). It does keep the guest's range free,
  but it also drops every host stack and heap below 4 GiB, and eight tests failed — `EopWrite`,
  `WaitBarrier`, `IndirectDispatchDeviceRoute`, `guest_mapping_lease` and four
  `shader_recompile_cache` cases — each passing again with only that header bit set back in the
  same binary. They hand host buffers to code that takes guest addresses, and that code tells an
  address from an immediate by "above 4 GiB" in places (`dma_data_address_source`, for one). The
  same would have applied to a guest thread's stack, which is a host allocation. Hence a per-target
  flag plus the boot-time reservation described under *Gotchas*, not a global link option.
- **A positive `fprintf` character count proves a Windows diagnostic write succeeded.** Falsified
  by the native large-seek fixture on 2026-10-02 (MinGW GCC 16.1/UCRT): redirected to a read-only
  regular-file descriptor, `fprintf` returned 19 while setting `errno=EBADF` (9). The independent
  sink oracle is the native write refusal, not the formatter's return convention. With only the
  HLE seek's errno restoration removed, the registered test fails its EINVAL assertion (0/1, exit 1);
  restoring identical source passes the seek/file/sync subset (3/3, exit 0). This is a diagnostic
  control and guest-error result, not a game or graphics observation (#4137, #4147).
