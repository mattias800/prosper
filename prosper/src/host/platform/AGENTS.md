# `prosper/src/host/platform/` — process-wide host primitives with no OS-integration deps

The small pieces of *host* behaviour that the core needs but that must not drag a window system, a
graphics API, or a frontend into `prosper_core`: cooperative lifecycle signals, a precise sleep, the
POSIX shims Windows lacks, a raw-syscall escape hatch, `host_crt.hpp` (which C runtime's dialect
to spell a request in), `immortal.hpp` for objects that must outlive static destruction, and
`shared_workers.hpp`, the one set of helper threads that large copies and conversions are split over.

The unifying constraint is the dependency arrow `FRONTEND_APP.md` describes: everything here is
callable from `prosper_core`, from the offscreen backend, from `boot_trace`, from `tools/screenshot`
and from `prosper-app` alike, so **nothing here may include Vulkan, SDL, or anything under
`frontends/`**. Signals are declared here and *observed* by whoever cares; the frontend sets them.
That is why the files are deliberately tiny and header-plus-one-source: a dependency added here is
one every consumer inherits.

Two of them are shutdown-related and are easy to confuse:

- **`lifecycle.hpp`** — boolean cooperative signals (`prosper_request_stop`, pause/resume). "Please
  wind down at your next boundary." Nothing is forced; a signal nobody polls does nothing, which is
  exactly the situation `run_entry` is still in.
- **`gpu_submit_gate.hpp`** — a *counted region* plus a bounded drain, for the case where asking
  nicely is not enough. It exists because the frontend cannot join the guest thread and so exits with
  `_Exit` while that thread may be inside a GPU submission; closing the gate refuses new submissions
  so the drain can reach zero (#3225). It bounds that window rather than closing it, and its own
  header says so — do not let it be described as the fix for the missing join.

One of them is half something else, and worth knowing before you go looking:
**`precise_sleep.hpp` also holds this family's PURE ARITHMETIC** — deadline conversion, poll
cadence, saturating guest-interval conversion — extracted from the callers in `src/hle/kernel/` and
`src/hle/sync/` that use it. That is not scope creep. The arithmetic those callers need is mostly guarded by
`#ifdef _WIN32` or buried inside an `HLE()` body, so in its original home it could not be compiled
on a POSIX host at all, let alone driven through its saturating and out-of-range cases; here it is
`constexpr`, platform-neutral, and exercised by `tests/host/platform/test_precise_sleep.cpp` with a
fake clock on every platform. Put the next one here too rather than inline at a call site.

**`cache_directory.hpp`** names the one place for files that only save time on a later launch: the driver's
pipelines, translated shaders.

**`allocator_tuning.hpp`** makes glibc keep freed memory, so that per-frame buffers do not page-fault
every frame. The frontends that render call it first in `main`.

**`detached_thread.hpp`** starts a thread nobody joins. Use it, not `std::thread(...).detach()`, for any
thread that can end while the process runs: on Windows the latter can make a later, unrelated thread
never run (#5630). A thread that loops until process exit is not affected.

**`mapping_class.hpp`** answers two questions straight from the OS. Is an address `MEM_PRIVATE` or a
`MEM_MAPPED` section view? Windows `GetWriteWatch` covers only the former, so the answer bounds what a
fault-free write watch could ever track (the `[validation-census]` exit summary; diagnostic only). And how far
does the allocation, or the free run, around an address reach? The Windows flexible-memory search places guest
memory with that answer, so a change there can move guest mappings. Neither may walk a view's pages (#5596).

**`host_entropy.hpp`** is the host CSPRNG (getentropy / BCryptGenRandom) behind every HLE that
hands the guest random bytes. Use it rather than another per-file BCryptGenRandom copy.
**`file_lock.hpp`** is flock(2) on an open descriptor, whole-file, on every host.

**`null_device.hpp`** opens the host null device read-only above stdio, for an HLE object that
needs a real descriptor but answers its own reads (the guest's served `/dev/urandom`).

**`shared_count_atomics.cpp`** has no header. It replaces two libstdc++ functions so that `std::shared_ptr`
counts are atomic on MinGW, where the library's own lose updates; it is empty on every other toolchain.

**`delayed_call.hpp`** runs small pieces of work a little later on one shared thread: guest timers and
file-read completions. Use it rather than a sleeping thread per event.

**`off_stack_faults.hpp`** makes page faults on guest threads safe on Windows, where the system
otherwise writes the fault's record into the guest's red zone. A helper process
(`tools/fault_helper`, started next to the executable) is attached as the debugger and moves the
thread to a stack of its own. Every debugger event stops the whole process, and on a busy machine
until its last thread has been scheduled: faults, thread starts and exits must stay rare. One
debugger at a time, so set `PROSPER_NO_FAULT_HELPER=1` to run under gdb, or to compare without it.

**`hidden_pages.hpp`** is what a kept compute result needs from the host: change page protection,
write and compare bytes through the backing file, and a lock that is safe inside a fault handler.
`kCanHidePages` is false where the host cannot do it. The rules are in `src/host/memory`.

**`host_work_stack.hpp`** runs heavy host work on a stack of prosper's own when the guest thread
calling in has little left: a job system's 64 KiB fiber cannot hold the renderer's frames, and running
off its end overwrites the neighbouring fiber. Wrap any library call that may render or compile.

**This folder is also where the host-platform seam grows**: one interface per OS service (virtual
memory, futex, threads, fibers, fault install, clocks, files) with one backend file per OS, so
`src/hle`, `src/loader`, `src/self` and `src/gpu` stop carrying `#ifdef _WIN32` arms. The design,
the measured current state and the migration order are in `docs/architecture/HOST_PLATFORM_SEAM.md`; the
`platform-ifdef` ratchet rule stops new arms appearing outside `src/host`.

New code belongs here only if it is genuinely process-wide, genuinely host-level, and genuinely free
of OS-integration dependencies. Per-platform *image* mapping and execution live in `src/host/image/`;
memory and TLS have their own sibling folders.
