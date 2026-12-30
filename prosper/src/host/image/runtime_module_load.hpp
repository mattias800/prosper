// runtime_module_load.hpp — real runtime PRX loading for sceKernelLoadStartModule (#639).
//
// Before this, "loading" a PRX only ever resolved a path against the fixed set `boot_program`
// linked BEFORE guest entry; anything else was reported ENOENT (#146's honest answer to a
// capability prosper did not have). That is fine for a title that preloads every module it uses,
// and wrong for one whose code lives in modules chosen while it runs: R-Type Delta: HD Boosted
// (PPSA26414) ships 24 per-stage PRXs under /app0/prx/ and its eboot is only a shell, so the very
// first sceKernelLoadStartModule miss left it calling a NULL DLLLoadStart (#1591).
//
// This maps, relocates, links and starts such a module at the point the guest asks for it — the
// same passes `link_program` runs at boot, applied to one module against the already-linked
// program. What it deliberately does NOT do, and why:
//
//   * It binds functions that earlier modules import, by sending their stubs to the new module: the
//     console binds a function at its first call. Hades II, Nikoderiko and others are linked against
//     FMOD and load it themselves. A VARIABLE that an earlier module imports keeps its own zeroed
//     storage; the load says how many there are.
//   * It does not model unload. sceKernelStopUnloadModule is out of scope here; a repeat load of
//     the same path returns the cached handle rather than re-running module_start.
//   * A module needing INITIAL-EXEC TLS (R_X86_64_TPOFF64) cannot be given static TLS space after
//     threads exist. Those relocations are left unapplied by apply_relocations and reported here,
//     loudly, rather than silently baked to a wrong offset. General-dynamic TLS works.
//   * Module identity is the BASENAME, because that is what the PS5's own namespace uses and what
//     sceKernelLoadStartModule's caller checks first (module_handle_for_path, #147). Two modules
//     with the same basename in different directories therefore alias to one handle, and a runtime
//     path whose basename matches a pre-linked module resolves to that module instead of loading.
//     Pre-existing semantics; #639 only makes them reachable for guest-composed paths.
#pragma once
#include <cstdint>
#include <string>

namespace prosper {

struct Program;

// Enable runtime loading against the booted program. Called once by boot_program after the fixed
// module set is linked, mapped, stubbed and initialised. `p` must outlive the run: the loader
// appends to its import-slot table and its TLS templates.
void runtime_module_loader_init(Program* p);

// Load and start the PRX named by a GUEST path (e.g. "/app0/prx/title_Release.prx").
//
// Returns 0 on success with *out_handle set to the module handle sceKernelDlsym accepts, or a
// SCE_KERNEL_ERROR_* code:
//   0x80020002 ENOENT   — no such file (unchanged from the pre-#639 behaviour)
//   0x80020016 EINVAL   — bad arguments / the loader is not initialised
//   0x8002000c ENOMEM   — no free base slot, or the image does not fit one
//   0x80020008 ENOEXEC  — the file is not a loadable module
// `args`/`argp` are the guest's own sceKernelLoadStartModule arguments and are passed to
// module_start; `guest_fs` is the guest thread pointer to run guest code on (0 = run on the
// current %fs, which is correct when the guest-%fs gate is off). *out_res, when non-null,
// receives module_start's return value.
uint64_t runtime_load_start_module(const char* guest_path, uint64_t args, uint64_t argp,
                                   uint64_t guest_fs, int32_t* out_res, uint64_t* out_handle);

// Run, once, the init functions a LinkInput::init_on_load module had held back at boot. `guest_path` is matched by basename, case-insensitively. A module with nothing pending
// (never deferred, or already started) is a no-op, so the guest's repeat loads stay idempotent.
void run_deferred_module_init(const char* guest_path, uint64_t args, uint64_t argp,
                              uint64_t guest_fs);

// Test/diagnostic: how many modules the runtime loader has loaded so far.
// Call one module initializer through the platform's guest ABI bridge, passing (argc, argp, NULL).
// DT_INIT uses the third argument as an optional alternate module_start function; NULL selects the
// module's ordinary entry. Preserve host registers and install the guest's %fs for the duration when
// `guest_fs` is nonzero. Plain init_array constructors ignore these arguments.
uint64_t call_guest_module_entry(uint64_t fn, uint64_t args, uint64_t argp, uint64_t guest_fs);

size_t runtime_loaded_module_count();

} // namespace prosper
