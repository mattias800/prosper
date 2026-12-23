// test_c11_sync_bookkeeping — the C11 `_Mtx_*` / `_Cnd_*` handlers must keep the SAME PER-OBJECT
// BOOKKEEPING their libkernel counterparts keep, not merely share their slot resolution
// (#2619, #2623).
//
// WHY THIS IS A SEPARATE FILE FROM test_c11_thread_slots. That file guards #2596: the handlers must
// RESOLVE a statically-initialised slot instead of skipping it. This one guards what #2596 did not
// give them — the state each libkernel body maintains ALONGSIDE the operation. Every arm here passes
// on the #2596 code and fails on the bookkeeping being absent, which is exactly why the two must not
// be merged: a suite that resolves slots correctly can be completely blind to the accounting.
//
// THE PRIMARY EVIDENCE, because it is what decided the return values below and it settles the one
// question #2619 left open. The shipped guest `libc.prx` of PPSA24651 was flattened
// (`tools/il2cpp/prx_to_elf.py`), each C11 export located by NID in its dynsym, each body decoded
// (`tools/re/edis.py`), and each PLT thunk taken to its import through the JMPREL slot
// (`tools/re/stub_nid_map.py`) rather than by adjacency:
//
//   _Mtx_destroy   @0x5e60, 11 bytes:  push rbp; mov rbp,rsp; call -> scePthreadMutexDestroy;
//                                      pop rbp; ret
//   _Cnd_destroy   @0x5660, 11 bytes:  push rbp; mov rbp,rsp; call -> scePthreadCondDestroy;
//                                      pop rbp; ret
//   _Cnd_wait      @0x5670, 13 bytes:  … call -> scePthreadCondWait; XOR EAX,EAX; pop rbp; ret
//   _Thrd_yield    @0x4ee0, 11 bytes:  push rbp; mov rbp,rsp; call -> scePthreadYield; pop rbp; ret
//
// The `_Cnd_wait` line is the recorded #2596 reading, re-derived here byte for byte, and it is this
// method's positive control: a decode that reproduces a result someone else measured independently
// is a decode that resolved the right symbol.
//
// THE DESTROY PAIR'S RETURN VALUE IS NOT A CONTRACT, and this file used to say the opposite. The
// two are ELEVEN bytes, not thirteen — there is no `xor eax,eax` — and an earlier revision read
// that absence as "THE DESTROY PAIR FORWARDS libkernel's answer". It does not follow, and the module
// settles it in BOTH directions with two functions sixteen bytes apart:
//
//   _Thrd_yield  @0x4ee0  554889e5 e8f7061100 5dc3  ->  scePthreadYield   ISO: void thrd_yield(void)
//   _Thrd_equal  @0x4ef0  554889e5 e8f7061100 5dc3  ->  scePthreadEqual   ISO: int  thrd_equal(...)
//
// Byte-for-byte identical bodies, opposite ISO C11 return types — and `_Thrd_equal` can only return
// its value by leaving `scePthreadEqual`'s result in eax, so one of these forwards and the other has
// nothing to forward, with nothing in the bytes to tell them apart. `_Tss_create` / `_Tss_set` /
// `_Tss_get` are the same shape and also forward (already recorded in hle_kernel.cpp, above the
// `k_sce_key_delete` alias). pthread_slot.hpp carries the full table (#2636).
//
// A SECOND EARLIER REVISION claimed the byte shape tracked the published C11 return type across
// "all thirteen" of the module's C11 exports. That is withdrawn too: the thirteen were the twelve
// mutex/condvar primitives plus the one control that supported the conclusion, and the exports left
// outside the set contain at least six counterexamples. It is recorded rather than deleted because
// it is the failure mode worth remembering — a universal asserted over a set assembled alongside the
// conclusion tests the discriminator, not the domain.
//
// What survives is narrower and is labelled as such: the ISO C11 signatures of `mtx_destroy` and
// `cnd_destroy`, plus the fact that 0 of the destroy pair's 30 call sites in `.text` read the value.
//
// So both destroy handlers answer 0, and what #2619 asked to be established is established on the
// OBJECT rather than on a number: the guest wrapper's single call is to `scePthreadCondDestroy`, so
// #2168's EBUSY refusal is part of `_Cnd_destroy`'s behaviour too, and §4 asserts it — as a
// non-retirement, which is the form in which it is observable at all.
//
// WHAT EACH ARM KILLS. Every row below was MEASURED — mutation applied, rebuilt, re-run — and the
// counts are what the run printed, not what the author expected:
//   M1  restore the old private `m_mtx_destroy` body (bare `if (a0 && *(void**)P(a0))` +
//       `retire_sync_object`, no `pt_claim_slot`)
//                                    -> FAIL (4): all four discriminating arms of §1. §2/§3/§4 pass.
//   M2  restore the old private `m_cnd_destroy` body (no claim, no busy check)
//                                    -> FAIL (4): §2's three, plus §4's "none of the three retired
//                                       anything" arm. §4's Sony and POSIX refusals still PASS —
//                                       only the C11 body lost the check, which is the divergence,
//                                       and a suite that could not show that would not be testing
//                                       parity. §4's `_Cnd_destroy` VALUE arm also passes, because
//                                       the old body returned 0 as well; that arm is M2b's, not
//                                       M2's, and the pair is what separates the two questions.
//   M2b make `m_cnd_destroy` publish `kSceKernelErrorEBUSY` on a refusal instead of 0 — the
//       pre-correction #2636 behaviour, and the "right number, wrong convention" failure this area
//       keeps producing
//                                    -> FAIL (1): §4's `_Cnd_destroy` value arm, and ONLY that one.
//                                       So the value arm and the retirement arm are measurably
//                                       independent: M2 moves one and not the other, M2b the
//                                       reverse. Neither is a second spelling of the other, and a
//                                       suite asserting only "the object survived" would accept a
//                                       libkernel-encoded value through a C11-spelled door.
//   M3  drop `guest_cond_advance` from `guest_cond_signal_slot`/`guest_cond_broadcast_slot` (the
//       SHARED bodies, so both spellings lose it)
//                                    -> FAIL (3): all three of §3, the Sony parity arm included.
//   M4  route `m_cnd_signal`/`m_cnd_broadcast` back through the bare resolver — advance kept for the
//       Sony spelling only, i.e. the exact #2623(1) divergence
//                                    -> FAIL (2): §3's two C11 arms. The Sony parity arm PASSES.
//   M5  drop `GuestCondWaiterScope` from the shared `guest_cond_wait_slot`
//                                    -> FAIL (4): §4's Sony and POSIX refusals, the "none of the
//                                       three retired anything" arm, and the wake control — with no
//                                       waiter counted the condvar is retired out from under the
//                                       parked thread, so the later broadcast resolves a poisoned
//                                       slot and nobody is ever woken. That cascade IS the bug,
//                                       expressed as a failed assertion instead of a hang. The
//                                       `_Cnd_destroy` value arm passes here BY DESIGN: 0 is the
//                                       answer whether the destroy refused or retired, which is
//                                       precisely why the refusal is asserted on the object.
//   M6  give `m_cnd_wait` back its own body (resolve + `interruptible_cond_wait`, no scope) — the
//       exact #2623(2) divergence
//                                    -> FAIL (4): the same four. §1, §2 and §3 pass.
//   M7  make `guest_cond_waiter_leave` a no-op, so the count leaks
//                                    -> FAIL (1): §4's last arm, and only that one.
//   M8  restore the pre-#2626 `m_mtx_lock` body, `(void)guest_mutex_lock_slot(a0); return 0;`
//                                    -> FAIL (2): §6's destroyed-slot arm and its EDEADLK arm.
//                                       §1-§5 pass, which is the point of putting §6 here rather
//                                       than folding it into an existing section.
//   M9  `return guest_mutex_lock_slot(a0) ? 4 : 0` — every refusal becomes `_Thrd_error`
//                                    -> FAIL (1): the EDEADLK arm ONLY.
//   M10 `return guest_mutex_lock_slot(a0) ? 3 : 0` — every refusal becomes `_Thrd_busy`
//                                    -> FAIL (1): the destroyed-slot arm ONLY.
//   M11 give `m_mtx_unlock` the same transform, i.e. break the #1983/#2596 discard fence
//                                    -> FAIL (1): §6's `_Mtx_unlock` arm, and only that one.
//   M12 `(void)guest_mutex_lock_slot(a0); return 4;` — report an error on EVERY lock
//                                    -> FAIL (3): §6's success control, the ERRORCHECK setup
//                                       control, and the EDEADLK arm.
//
// M9/M10 ARE THE PAIR THAT MATTERS in §6, for the reason M3/M4 matter in §3: `_Mtx_lock`'s contract
// is a two-way mapping, not "zero or error", and each of those mutations satisfies one half of it.
// A suite asserting only that a failed lock is non-zero would pass under both. M8 fails both arms,
// M9 and M10 fail exactly one each, and the arms they fail are different — so the two arms are
// measurably independent rather than two spellings of one assertion. M11 and M12 exist for the M7
// reason: without them §6's `_Mtx_unlock` arm and its success control would be rows no mutation
// kills, and a row nothing kills has never been shown to test anything.
//
// M3/M4 are a deliberate pair, and the pair is the evidence: the first breaks the shared body so
// BOTH spellings lose the behaviour, the second breaks only the C11 one. §3 separates them, so §3
// is testing cross-spelling parity rather than merely that the feature exists.
//
// M5/M6 ARE NOT SEPARATED BY THIS FILE, and saying so is the honest form of the same claim: §4's
// only waiter parks through the C11 spelling, so both mutations produce the identical four
// failures. What separates them is the pre-existing `cond_destroy_busy` suite, which parks a SONY
// waiter — measured: it fails 3 arms under M5 and passes completely under M6. So the shared-body
// regression is caught there and the C11-only one is caught here, and neither file is redundant.
//
// M7 exists because every other arm in §4 survives it: without it, §4's closing arm would be a row
// no mutation kills, which is a row that has never been shown to test anything.
//
// §6 IS A RETURN-VALUE SECTION, and it is in this file rather than in a new one because #2626 is
// the same divergence as everything above it, one level further out: the C11 spelling and the Sony
// spelling reach one shared body and must describe its refusals identically, each in its own
// convention. See pthread_slot.hpp for the three conventions and the guest bytes that fix them.
//
// HANG SAFETY. §4 parks a real thread on a condvar. It is DETACHED and every wait is bounded: a
// regression in this area is a thread that never wakes, and expressing that as a hang burns ctest's
// timeout and gets misread as machine load on a box that routinely runs at load 30+.

#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "hle/sync/pthread_slot.hpp"
#include "hle/kernel/sce_errno.hpp"
#include "hle/sync/sync_retire.hpp"
#include "host/platform/detached_thread.hpp"

#include <atomic>
#include <cerrno>       // §6's construction control asserts EBUSY from a real trylock
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <pthread.h>
#include <thread>

using namespace prosper;

static int fails = 0;
#define CHECK(c, m) do { if (!(c)) { printf("  [FAIL] %s\n", m); fails++; } \
                         else       { printf("  [ok]   %s\n", m); } } while (0)

namespace {

HleFn mtx_init = nullptr, mtx_lock = nullptr, mtx_unlock = nullptr, mtx_destroy = nullptr;
HleFn cnd_init = nullptr, cnd_signal = nullptr, cnd_broadcast = nullptr, cnd_wait = nullptr,
      cnd_destroy = nullptr;
HleFn sce_mtx_lock = nullptr, sce_mtx_destroy = nullptr;
HleFn sce_cnd_signal = nullptr, sce_cnd_destroy = nullptr, posix_cnd_destroy = nullptr;

uint64_t call1(HleFn fn, void* slot) { return fn((uint64_t)(uintptr_t)slot, 0, 0, 0, 0, 0); }
uint64_t call2(HleFn fn, void* a, void* b) {
    return fn((uint64_t)(uintptr_t)a, (uint64_t)(uintptr_t)b, 0, 0, 0, 0);
}

// §4's parked waiter. File-scope storage so a detached worker can never outlive it.
void* g_park_cnd = nullptr;
void* g_park_mtx = nullptr;
std::atomic<int> g_parked{0};
std::atomic<int> g_woke{0};

void* park_in_c11_wait(void*) {
    mtx_lock((uint64_t)(uintptr_t)&g_park_mtx, 0, 0, 0, 0, 0);
    g_parked.store(1, std::memory_order_release);
    cnd_wait((uint64_t)(uintptr_t)&g_park_cnd, (uint64_t)(uintptr_t)&g_park_mtx, 0, 0, 0, 0);
    g_woke.store(1, std::memory_order_release);
    mtx_unlock((uint64_t)(uintptr_t)&g_park_mtx, 0, 0, 0, 0, 0);
    return nullptr;
}

// Generous, and only ever used for CONTROLS ("did the worker reach its wait"). Not a timing
// assertion — a tight bound would only turn machine load into a red build.
bool spin_until(const std::atomic<int>& flag, int seconds) {
    for (int i = 0; i < seconds * 1000 && !flag.load(std::memory_order_acquire); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return flag.load(std::memory_order_acquire) != 0;
}

bool broadcast_until_awake(void* cnd_slot, void* mtx_slot, const std::atomic<int>& flag) {
    for (int i = 0; i < 300 && !flag.load(std::memory_order_acquire); ++i) {
        mtx_lock((uint64_t)(uintptr_t)mtx_slot, 0, 0, 0, 0, 0);
        cnd_broadcast((uint64_t)(uintptr_t)cnd_slot, 0, 0, 0, 0, 0);
        mtx_unlock((uint64_t)(uintptr_t)mtx_slot, 0, 0, 0, 0, 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return flag.load(std::memory_order_acquire) != 0;
}

// #2635 workers own their slots and deadline storage. Even an expired timed call can block if
// its absolute-deadline pointer is mistakenly interpreted as a relative interval. Main never
// joins or takes a blocking handshake lock; a failed rescue exits before static HLE teardown.
struct C11TimedArm {
    void* mutex = nullptr;
    void* cond = nullptr;
    int64_t deadline[2]{};
    std::atomic<int> entered{0}, done{0}, stop{0};
    uint64_t result = ~0ULL, lock_result = ~0ULL, unlock_result = ~0ULL;
    int probe = -1;
    int64_t elapsed_ms = -1;  // written by the worker before done's release store
#ifdef _WIN32
    bool recorded_owner = false;
#endif
    // Normal access follows the mutex discipline; atomic storage also keeps a broken wait that
    // returns without reacquiring from introducing a data race in the failure path of this test.
    std::atomic<int> predicate{0};
    bool saw_predicate = false;  // read only after done's release/acquire
};

bool c11_deadline(HleFn get_time, int64_t (&deadline)[2], int milliseconds) {
    int64_t tv[2]{};
    if (get_time((uint64_t)(uintptr_t)tv, 0, 0, 0, 0, 0) != 0 ||
        tv[1] < 0 || tv[1] >= 1'000'000) return false;
    deadline[0] = tv[0] + milliseconds / 1000;
    deadline[1] = tv[1] * 1000 + (milliseconds % 1000) * 1'000'000LL;
    deadline[0] += deadline[1] / 1'000'000'000LL;
    deadline[1] %= 1'000'000'000LL;
    return true;
}

template<class Work>
void start_c11_worker(const std::shared_ptr<C11TimedArm>& arm, Work work) {
    try {
        // Not std::thread(...).detach(): these workers end at once, and on Windows that form can
        // lose a later worker (#5630).
        prosper::host::start_detached_thread([arm, work] {
            work(*arm);
            // No slot, HLE object, or result access follows this store.
            arm->done.store(1);
        });
    } catch (...) {
        CHECK(false, "C11 control: the detached worker starts");
        fflush(stdout);
        std::_Exit(1);
    }
}

void finish_c11_worker(const std::shared_ptr<C11TimedArm>& arm, HleFn broadcast) {
    if (spin_until(arm->done, 3)) return;
    CHECK(false, "C11 control: the timed worker completes within its safety bound");
    arm->stop.store(1);
    const auto rescue_end = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!arm->done.load() &&
           std::chrono::steady_clock::now() < rescue_end) {
        if (arm->cond) call1(broadcast, &arm->cond);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!arm->done.load()) {
        CHECK(false, "C11 control: rescue drains the worker before any object or static teardown");
        fflush(stdout);
        std::_Exit(1);
    }
}

}  // namespace

int main() {
    printf("== test_c11_sync_bookkeeping ==\n");
    register_builtin_hle();

    const auto by_name = [](const char* n) { return Hle::lookup(nid_hash(n)); };
    mtx_init          = by_name("_Mtx_init");
    mtx_lock          = by_name("_Mtx_lock");
    mtx_unlock        = by_name("_Mtx_unlock");
    mtx_destroy       = by_name("_Mtx_destroy");
    cnd_init          = by_name("_Cnd_init");
    cnd_signal        = by_name("_Cnd_signal");
    cnd_broadcast     = by_name("_Cnd_broadcast");
    cnd_wait          = by_name("_Cnd_wait");
    cnd_destroy       = by_name("_Cnd_destroy");
    sce_mtx_lock      = by_name("scePthreadMutexLock");
    sce_mtx_destroy   = by_name("scePthreadMutexDestroy");
    sce_cnd_signal    = by_name("scePthreadCondSignal");
    sce_cnd_destroy   = by_name("scePthreadCondDestroy");
    posix_cnd_destroy = by_name("pthread_cond_destroy");
    const bool all = mtx_init && mtx_lock && mtx_unlock && mtx_destroy && cnd_init && cnd_signal &&
                     cnd_broadcast && cnd_wait && cnd_destroy && sce_mtx_lock && sce_mtx_destroy &&
                     sce_cnd_signal && sce_cnd_destroy && posix_cnd_destroy;
    CHECK(all, "control: both spellings of every handler under test are registered");
    if (!all) { printf("== FAIL (%d) ==\n", fails); return 1; }

    // ===== 1. _Mtx_destroy CLAIMS and POISONS the slot (#2619) ================================
    // The old body read the slot with a bare truthiness test and never wrote to it, so the slot went
    // on naming quarantined storage. Three consequences, all asserted here: a second destroy retired
    // the SAME block again (a double free ~30 s later, from an unrelated call), a later lock through
    // either spelling resolved a destroyed object, and a slot already carrying the destroyed poison
    // 0xDEA passed the truthiness test and had 0xDEA itself handed to `free`.
    printf("-- _Mtx_destroy claims the slot, so a repeat destroy retires nothing --\n");
    {
        void* slot = nullptr;
        CHECK(mtx_init((uint64_t)(uintptr_t)&slot, 0, 0, 0, 0, 0) == 0 && slot != nullptr,
              "control: _Mtx_init produces an object");
        void* const object = slot;

        const uint64_t before = retired_sync_object_count();
        call1(mtx_destroy, &slot);
        CHECK(retired_sync_object_count() == before + 1,
              "control: the first _Mtx_destroy retires the object exactly once (true before this "
              "change too -- it is the positive control the arms below are measured against)");
        CHECK(slot != object && slot != nullptr,
              "the slot NO LONGER NAMES the retired storage, and was not merely cleared to NULL -- "
              "it holds the destroyed poison, so a later use is refused rather than self-initialised");

        // #2619 scenario 2, in its cross-spelling form, and it must come BEFORE any Sony destroy
        // touches this slot. An earlier revision put it last, where `scePthreadMutexDestroy` had
        // already claimed and poisoned the slot itself — so the refusal was produced by the arm
        // above it rather than by the handler under test, and it passed under the mutation. Order
        // is load-bearing here, not stylistic.
        CHECK(call1(sce_mtx_lock, &slot) == prosper::hle::kSceKernelErrorEINVAL,
              "scePthreadMutexLock REFUSES a slot the C11 spelling destroyed -- the use-after-destroy "
              "#2170 closed for the Sony spelling was still open through _Mtx_destroy");

        const uint64_t after_first = retired_sync_object_count();
        call1(mtx_destroy, &slot);
        CHECK(retired_sync_object_count() == after_first,
              "a SECOND _Mtx_destroy on the same slot retires NOTHING -- it used to hand the same "
              "block to the quarantine twice, which frees it twice ~30 s apart (#2619 scenario 1)");

        call1(sce_mtx_destroy, &slot);
        CHECK(retired_sync_object_count() == after_first,
              "...and a scePthreadMutexDestroy after it retires nothing either, so the two spellings "
              "agree about a slot that is already destroyed");
    }

    // ===== 2. _Cnd_destroy does the same ======================================================
    // Same defect, same shape, separate arm: the two handlers had separate private bodies, so a fix
    // to one proves nothing about the other. (Measured: M1 leaves every arm of §2 green.)
    printf("-- _Cnd_destroy claims the slot too --\n");
    {
        void* slot = nullptr;
        CHECK(cnd_init((uint64_t)(uintptr_t)&slot, 0, 0, 0, 0, 0) == 0 && slot != nullptr,
              "control: _Cnd_init produces an object");
        void* const object = slot;

        const uint64_t before = retired_sync_object_count();
        CHECK(call1(cnd_destroy, &slot) == 0, "control: destroying an idle condvar succeeds");
        CHECK(retired_sync_object_count() == before + 1 && slot != object && slot != nullptr,
              "the slot no longer names the retired condvar");

        const uint64_t after_first = retired_sync_object_count();
        call1(cnd_destroy, &slot);
        CHECK(retired_sync_object_count() == after_first,
              "a second _Cnd_destroy retires NOTHING (it used to double-retire the same block)");
        call1(sce_cnd_destroy, &slot);
        CHECK(retired_sync_object_count() == after_first,
              "...and neither does a scePthreadCondDestroy behind it");
    }

    // ===== 3. the missed-wakeup generation, through BOTH spellings (#2623 divergence 1) =========
    // `guest_cond_advance` is the guard that lets `interruptible_cond_clock_timedwait` recover a
    // signal that lands between two slices of a converted non-realtime deadline. Its only production
    // reader is that slice-boundary race, which no test can schedule — so the counter is read
    // directly. That is not a weaker assertion than a behavioural one: the counter is written by
    // exactly one function, whose only callers are the two bodies under test, so nothing else in
    // this process can move it.
    printf("-- _Cnd_signal / _Cnd_broadcast bump the missed-wakeup generation --\n");
    {
        void* slot = nullptr;   // a static sentinel: self-initialises on first use, like the guest's
        call1(cnd_signal, &slot);
        CHECK(slot != nullptr, "control: the static cnd_t slot self-initialised (#2596)");
        auto* cond = (pthread_cond_t*)slot;

        const uint64_t g0 = guest_cond_generation(cond);
        call1(cnd_signal, &slot);
        CHECK(guest_cond_generation(cond) == g0 + 1,
              "_Cnd_signal ADVANCES the generation -- a guest signalling through the C11 spelling "
              "and "
              "waiting through the Sony one saw a stale generation and could lose the wakeup");
        const uint64_t g1 = guest_cond_generation(cond);
        call1(cnd_broadcast, &slot);
        CHECK(guest_cond_generation(cond) == g1 + 1, "_Cnd_broadcast advances it too");
        // The parity arm, and the reason M3 and M4 are separable: it asserts the answer does not
        // depend on which spelling asked (#1873). It passes under M4 and fails under M3.
        const uint64_t g2 = guest_cond_generation(cond);
        call1(sce_cnd_signal, &slot);
        CHECK(guest_cond_generation(cond) == g2 + 1, "...and scePthreadCondSignal advances it by "
                                                     "exactly the same amount on the same object");
    }

    // ===== 4. a thread parked in _Cnd_wait blocks EVERY spelling of cond destroy (#2623 div. 2) ==
    // #2168 made cond-destroy refuse a condvar with waiters, and #2596 opened a new route to a
    // waiter the check could not see: a null cond slot could not park at all before it, and can
    // after. So a destroy retired the object out from under a parked thread — #2168's exact failure
    // through a different door. All three destroy spellings are asserted, because the whole thesis
    // is that they agree.
    printf("-- a C11 waiter is visible to the cond-destroy busy check, through every spelling --\n");
    {
        pthread_t t{};
        CHECK(pthread_create(&t, nullptr, park_in_c11_wait, nullptr) == 0,
              "control: the C11 waiter thread starts");
        pthread_detach(t);
        CHECK(spin_until(g_parked, 5), "control: the waiter reached its _Cnd_wait");
        // The waiter has published `g_parked` before entering the wait, so give it a moment to get
        // inside. `GuestCondWaiterScope` is entered before `interruptible_cond_wait`, so this is a
        // bound on the scope being taken, not on the park completing.
        std::this_thread::sleep_for(std::chrono::milliseconds(200));

        // `before` and `object` are captured BEFORE the first destroy attempt, deliberately. An
        // earlier revision took the count just above the `_Cnd_destroy` arm, and when the two
        // preceding destroys were the ones that failed they had already retired the condvar and
        // poisoned the slot — so `_Cnd_destroy` found nothing to retire and the "retired NOTHING"
        // arm PASSED, in the exact run where the behaviour it names was broken. A count that can be
        // satisfied by the object having already gone is not a count of anything.
        const uint64_t before = retired_sync_object_count();
        void* const object = g_park_cnd;
        CHECK(object != nullptr, "control: the waiter self-initialised the static cnd_t slot");

        CHECK(call1(sce_cnd_destroy, &g_park_cnd) == prosper::hle::kSceKernelErrorEBUSY,
              "scePthreadCondDestroy refuses with the encoded EBUSY while a C11 wait is parked on it");
        CHECK(call1(posix_cnd_destroy, &g_park_cnd) ==
                  static_cast<uint64_t>(prosper::hle::FreeBsdErrno::EBusy),
              "...pthread_cond_destroy refuses with the bare EBUSY, same object, same instant");
        // The C11 spelling answers 0 — and this arm pins the CONVENTION rather than the refusal.
        // Its guest wrapper's eleven bytes do not establish a forwarded result (see the block at the
        // head of this file and pthread_slot.hpp, #2636), so there is no value here with which to
        // express a refusal; publishing the encoded EBUSY instead would put a libkernel-encoded
        // value through a C11-spelled door, which is what this arm fails on. It is NOT the arm that
        // catches a missing busy check — the old private body returned 0 too — and saying so is the
        // point: the refusal is observable only on the OBJECT, which is the next arm's job.
        CHECK(call1(cnd_destroy, &g_park_cnd) == 0,
              "...and _Cnd_destroy answers 0, the same as its _Mtx_destroy sibling and not a "
              "libkernel-encoded EBUSY");
        // THE load-bearing arm of the section, for all three spellings and for the C11 one in
        // particular: a destroy that refused must not have retired the condvar or cleared the slot.
        CHECK(retired_sync_object_count() == before && g_park_cnd == object,
              "...and NONE of the three retired anything: the slot still names the same live condvar "
              "the thread is parked in, rather than storage sitting in the quarantine with its "
              "clock started");

        CHECK(broadcast_until_awake(&g_park_cnd, &g_park_mtx, g_woke),
              "control: the waiter still wakes on a broadcast (a wait that never returns would be a "
              "worse defect than the one being fixed)");
        // Once the waiter has left, the refusal must clear — otherwise the fix would be a permanent
        // EBUSY, which is the leak `GuestCondWaiterScope`'s RAII exists to prevent.
        for (int i = 0; i < 500 && call1(sce_cnd_destroy, &g_park_cnd) != 0; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(retired_sync_object_count() > before,
              "...and the destroy SUCCEEDS once the waiter has left: the refusal is a live waiter "
              "count, not a one-way latch");
    }

    // ===== 5. the Windows guest-mutex ownership map (#2623 divergence 3) ========================
    // NOT EXECUTED ON THIS HOST, and said plainly rather than skipped silently. The ownership map is
    // `#ifdef _WIN32` (native POSIX implements the ERRORCHECK contract in pthreads, and routing every
    // guest lock through one process-global map there throttles synchronisation-heavy titles —
    // #719/#793). The C11 lock/unlock reached `interruptible_mutex_lock` / `pthread_mutex_unlock`
    // directly and never touched `guest_mutex_acquired` / `guest_mutex_released`, so on Windows a
    // static mutex first locked through the C11 spelling stayed registered with `owner == 0`. The fix
    // is structural — `m_mtx_lock`/`m_mtx_unlock` now call the same body `scePthreadMutexLock`/
    // `Unlock` call — and this arm confirms it on the platform where it is observable.
    printf("-- the C11 lock records ownership in the Windows guest-mutex map --\n");
#ifdef _WIN32
    {
        void* slot = nullptr;
        call1(mtx_lock, &slot);
        CHECK(slot != nullptr, "control: the static mtx_t slot self-initialised");
        CHECK(win_guest_mutex_owned_by_current_thread_for_test(slot),
              "_Mtx_lock records this thread as the owner, so a same-thread relock is refused by "
              "prosper's own check rather than by winpthreads' raw EDEADLK");
        call1(mtx_unlock, &slot);
        CHECK(!win_guest_mutex_owned_by_current_thread_for_test(slot),
              "_Mtx_unlock clears it, so a later scePthreadMutexLock is not refused against a stale "
              "owner");
    }
#else
    printf("  [skip] Windows-only: the guest-mutex ownership map does not exist on this host, and "
           "an arm that cannot fail is not an arm\n");
#endif

    // ===== 6. _Mtx_lock REPORTS a failed lock, in the C11 convention (#2626) ====================
    // The handler used to be `(void)guest_mutex_lock_slot(a0); return 0;` — every refusal the shared
    // body computes was discarded and the guest's `std::mutex::lock()` was told it holds a lock it
    // does not. The shipped wrapper does not discard: `_Mtx_lock` (0x5e80, 29 bytes) compares
    // scePthreadMutexLock's ENCODED result against 0x8002000b and maps 0->0, EDEADLK->3, else->4.
    // See pthread_slot.hpp for the decode and its two controls.
    //
    // THIS IS A DIVERGENCE ARM, not merely a return-value arm. linker.cpp resolves an import against
    // sibling guest modules before falling to an HLE stub, so a title shipping `sce_module/libc.prx`
    // got the mapping from its own wrapper and a title without one got the unconditional 0 — the
    // same question answered differently depending on the title's packaging (#1873).
    //
    // THE TWO ARMS BELOW PUSH IN OPPOSITE DIRECTIONS ON PURPOSE, because "non-zero" is not the
    // contract and an implementation that collapsed the two codes would pass a suite that only
    // checked one of them:
    //   * an implementation returning `_Thrd_error`(4) for every refusal fails the EDEADLK arm;
    //   * an implementation returning `_Thrd_busy`(3) for every refusal fails the destroyed arm;
    //   * the original unconditional 0 fails both;
    //   * returning the Sony encoding (0x80020016) or the bare errno (22) fails both.
    printf("-- _Mtx_lock maps a failed lock onto a _Thrd_* code instead of reporting success --\n");
    {
        void* slot = nullptr;
        CHECK(mtx_init((uint64_t)(uintptr_t)&slot, 0, 0, 0, 0, 0) == 0 && slot != nullptr,
              "control: _Mtx_init produces an object");
        CHECK(call1(mtx_lock, &slot) == 0,
              "control: a lock that SUCCEEDS still reports _Thrd_success(0) -- the fix must not turn "
              "the ordinary path into an error, and this is the arm that would catch it");
        call1(mtx_unlock, &slot);

        call1(mtx_destroy, &slot);
        // `ensure_mutex` refuses the destroyed poison, so the shared body answers EINVAL(22) and
        // nothing is locked. 4, not 0: the guest is entitled to find out.
        CHECK(call1(mtx_lock, &slot) == 4,
              "_Mtx_lock on a DESTROYED slot reports _Thrd_error(4) -- it used to report success for "
              "a lock that never happened, which is the #2626 false success");
        // The parity half: the identical refusal, through the Sony door, in the Sony convention.
        // Both spellings must describe the SAME condition — only the encoding differs.
        CHECK(call1(sce_mtx_lock, &slot) == prosper::hle::kSceKernelErrorEINVAL,
              "...and scePthreadMutexLock reports the encoded EINVAL for the same slot at the same "
              "instant, so the two conventions disagree about the ENCODING and nothing else");
        // The #1983/#2596 fence, asserted rather than assumed: `_Mtx_unlock` is 13 bytes ending
        // `xor eax,eax`, so its unconditional 0 is the shipped contract and #2626 must not "fix" it
        // by symmetry. This arm fails if someone gives unlock the same treatment.
        CHECK(call1(mtx_unlock, &slot) == 0,
              "...while _Mtx_unlock STILL returns 0 for the same destroyed slot -- its wrapper discards "
              "the result, so an unconditional 0 is its contract and not an oversight");
    }

    // The EDEADLK -> _Thrd_busy(3) arm. It needs a mutex that actually answers EDEADLK, and the two
    // hosts reach that condition through different code, so it is constructed twice rather than
    // skipped on one of them — a mapping asserted in only one direction has never been shown to be
    // a mapping. Both constructions assert the same thing: 3, and specifically NOT 4.
    printf("-- ...and EDEADLK maps to _Thrd_busy(3), not to _Thrd_error(4) --\n");
#ifdef _WIN32
    {
        // Windows: `ensure_mutex` forces ERRORCHECK and registers the object, so the shared body's
        // own `guest_mutex_self_deadlock` fires BEFORE `interruptible_mutex_lock`. Taking that route
        // is not an implementation detail here, it is hang safety: winpthreads' cooperative poller
        // spins on trylock, and a same-thread relock that reached it would never return.
        void* slot = nullptr;
        CHECK(call1(mtx_lock, &slot) == 0, "control: the first _Mtx_lock on a static slot succeeds");
        CHECK(call1(mtx_lock, &slot) == 3,
              "a same-thread relock reports _Thrd_busy(3) -- the guest can distinguish 'would "
              "deadlock' from 'invalid', and only 3 lets it");
        CHECK(call1(sce_mtx_lock, &slot) == prosper::hle::kSceKernelErrorEDEADLK,
              "...and the Sony spelling reports the encoded EDEADLK for the same relock");
        call1(mtx_unlock, &slot);
    }
#else
    {
        // POSIX: `guest_mutex_self_deadlock` is a no-op here (#719/#793 — routing every guest lock
        // through one process-global map throttles synchronisation-heavy titles), so the natural
        // path above cannot produce EDEADLK on this host and an arm written that way would silently
        // assert nothing. Construct the condition BY HAND instead: an ERRORCHECK mutex installed
        // straight into the slot. `ensure_mutex` returns any non-sentinel value untouched, so the
        // shared body reaches `pthread_mutex_lock`, which owes EDEADLK to the owner on relock.
        pthread_mutex_t errorcheck;
        pthread_mutexattr_t attr;
        pthread_mutexattr_init(&attr);
        pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_ERRORCHECK);
        CHECK(pthread_mutex_init(&errorcheck, &attr) == 0,
              "control: an ERRORCHECK mutex is constructible on this host");
        pthread_mutexattr_destroy(&attr);

        void* slot = &errorcheck;   // above 0x1000, so not a static sentinel — used as-is
        CHECK(call1(mtx_lock, &slot) == 0,
              "control: the first _Mtx_lock takes the hand-built ERRORCHECK mutex");
        // The positive control for the CONSTRUCTION, not for the mapping: if this host's pthreads
        // did not answer EDEADLK the arm below would be asserting against a condition that never
        // occurred, and it would fail rather than pass vacuously.
        CHECK(pthread_mutex_trylock(&errorcheck) == EBUSY,
              "control: the mutex is genuinely held, so the relock below is a real self-deadlock");
        CHECK(call1(mtx_lock, &slot) == 3,
              "a same-thread relock of an ERRORCHECK mutex reports _Thrd_busy(3) -- an implementation "
              "that answered _Thrd_error(4) for every refusal would turn a recoverable condition "
              "into an uncaught std::system_error");
        CHECK(call1(sce_mtx_lock, &slot) == prosper::hle::kSceKernelErrorEDEADLK,
              "...and the Sony spelling reports the encoded EDEADLK for the same relock, which is the "
              "constant the guest's own wrapper compares against");
        CHECK(slot == (void*)&errorcheck,
              "control: the slot still names the hand-built object, so every arm above operated on "
              "it rather than on something ensure_mutex manufactured");
        pthread_mutex_unlock(&errorcheck);
        pthread_mutex_destroy(&errorcheck);
    }
#endif

    // ===== 7–9. The remaining C11 acquisition/wait spellings perform real operations (#2635) ===
    // Three independent registry assertions discriminate the original missing handlers. Keeping
    // the existing sections above running also retains their valid-input controls on that source.
    const HleFn try_lock = by_name("_Mtx_trylock");
    const HleFn timed_lock = by_name("_Mtx_timedlock");
    const HleFn timed_wait = by_name("_Cnd_timedwait");
    CHECK(try_lock, "_Mtx_trylock is registered");
    CHECK(timed_lock, "_Mtx_timedlock is registered");
    CHECK(timed_wait, "_Cnd_timedwait is registered");
    const HleFn sce_init = by_name("scePthreadMutexInit");
    const HleFn sce_try = by_name("scePthreadMutexTrylock");
    const HleFn sce_unlock = by_name("scePthreadMutexUnlock");
    const HleFn sce_cond_init = by_name("scePthreadCondInit");
    const HleFn sce_broadcast = by_name("scePthreadCondBroadcast");
    const HleFn get_time = by_name("gettimeofday");
    const bool controls = sce_init && sce_try && sce_unlock && sce_cond_init && sce_broadcast && get_time;
    CHECK(controls, "C11 control: Sony synchronization and guest wall-clock entry points are registered");
    if (controls) {
        const auto make_arm = [&] {
            auto arm = std::make_shared<C11TimedArm>();
            // Sony's default is ERRORCHECK. _Mtx_init is recursive, and Linux static slots are
            // NORMAL: either would conceal the ownership refusals and native acquisition probe.
            if (call1(sce_init, &arm->mutex) != 0 || !arm->mutex ||
                sce_cond_init((uint64_t)(uintptr_t)&arm->cond, 0, 0, 0, 0, 0) != 0 || !arm->cond ||
                !c11_deadline(get_time, arm->deadline, -1000)) {
                CHECK(false, "C11 control: ERRORCHECK objects and an expired guest deadline are constructed");
                fflush(stdout);
                std::_Exit(1);
            }
            return arm;
        };
        // Several arms destroy the object on purpose before this runs, and a second destroy of an
        // already-destroyed object is EINVAL, as on the console (#2168). The point of the cleanup is the
        // absence of EBUSY (a live waiter, a held mutex), so success and "already destroyed" both pass.
        const auto retired = [](uint64_t rc) { return rc == 0 || rc == 0x80020016ull; };
        const auto cleanup = [&](const std::shared_ptr<C11TimedArm>& arm) {
            CHECK(retired(call1(sce_cnd_destroy, &arm->cond)),
                  "C11 cleanup: completed waits leave no live waiter count");
            // A wait that returns holds the mutex again, and a console refuses to destroy a held mutex
            // (EBUSY), so release it first; unlocking a free ERRORCHECK mutex is a harmless EPERM.
            call1(sce_unlock, &arm->mutex);
            CHECK(retired(call1(sce_mtx_destroy, &arm->mutex)),
                  "C11 cleanup: the drained mutex can be retired");
        };

        // Any possibly blocking acquisition goes on a worker, including trylock's contention arm:
        // aliasing it to an ordinary lock must produce a bounded failure, not hang this controller.
        const auto lock_arm = [&](HleFn fn, bool timed, bool held, bool destroyed,
                                  uint64_t expected, const char* label) {
            auto arm = make_arm();
            if (destroyed) call1(sce_mtx_destroy, &arm->mutex);
            if (held && call1(sce_try, &arm->mutex) != 0) {
                CHECK(false, "C11 control: the controller really holds the contended mutex");
                cleanup(arm);
                return;
            }
            const auto invoke = [fn, timed, destroyed, sce_unlock](C11TimedArm& state) {
                state.entered.store(1);
                state.result = fn((uint64_t)(uintptr_t)&state.mutex,
                                  timed ? (uint64_t)(uintptr_t)state.deadline : 0, 0, 0, 0, 0);
                if (!destroyed) {
#ifdef _WIN32
                    state.recorded_owner = win_guest_mutex_owned_by_current_thread_for_test(state.mutex);
#endif
                    state.probe = pthread_mutex_trylock((pthread_mutex_t*)state.mutex);
                    // If a false-success handler took nothing, this probe acquired it. Always
                    // unlock: ERRORCHECK refuses another thread's ownership without changing it.
                    state.unlock_result = call1(sce_unlock, &state.mutex);
                }
            };
            start_c11_worker(arm, invoke);
            if (held) {
                CHECK(spin_until(arm->done, 3), "C11 contention: refusal returns while the other owner holds the mutex");
                CHECK(call1(sce_unlock, &arm->mutex) == 0, "C11 control: the controller releases its held mutex");
            }
            finish_c11_worker(arm, sce_broadcast);
            CHECK(arm->result == expected, label);
            if (expected == 0) {
                CHECK(arm->probe == EBUSY && arm->unlock_result == 0,
                      "C11 acquisition: success actually owns the mutex and can release it");
#ifdef _WIN32
                CHECK(arm->recorded_owner, "C11 acquisition: the shared Windows ownership map records the new spelling");
#endif
            } else if (held) {
                CHECK(arm->probe == EBUSY && arm->unlock_result == prosper::hle::kSceKernelErrorEPERM,
                      "C11 contention: refusal leaves ownership with the original holder");
            }
            if (held) {
                arm->done.store(0);
                arm->result = ~0ULL;
                arm->probe = -1;
                arm->unlock_result = ~0ULL;
                start_c11_worker(arm, invoke);
                finish_c11_worker(arm, sce_broadcast);
                CHECK(arm->result == 0 && arm->probe == EBUSY && arm->unlock_result == 0,
                      "C11 recovery: the same handler really acquires the same mutex after contention ends");
#ifdef _WIN32
                CHECK(arm->recorded_owner, "C11 recovery: the Windows ownership map also records the retry");
#endif
            }
            if (!destroyed) {
                CHECK(call1(sce_try, &arm->mutex) == 0,
                      "C11 recovery: the mutex remains acquirable after success or refusal");
                call1(sce_unlock, &arm->mutex);
            }
            cleanup(arm);
        };
        if (try_lock) {
            lock_arm(try_lock, false, false, false, 0, "_Mtx_trylock acquires a free mutex");
            lock_arm(try_lock, false, true, false, 3, "_Mtx_trylock maps real contention to _Thrd_busy(3)");
            lock_arm(try_lock, false, false, true, 4, "_Mtx_trylock maps a destroyed slot to _Thrd_error(4)");
        }
        if (timed_lock) {
            lock_arm(timed_lock, true, false, false, 0,
                     "_Mtx_timedlock still acquires a free mutex with an expired absolute deadline");
            lock_arm(timed_lock, true, true, false, 2, "_Mtx_timedlock maps expiration under contention to _Thrd_timedout(2)");
            lock_arm(timed_lock, true, false, true, 4, "_Mtx_timedlock maps a destroyed slot to _Thrd_error(4)");
            // A TIMED self-relock of an ERRORCHECK mutex is libthr's mutex_self_lock() with an
            // abstime: it waits out the deadline and reports ETIMEDOUT, which _Mtx_timedlock maps
            // to _Thrd_timedout(2). Only the UNTIMED relock is EDEADLK (_Mtx_lock's busy(3) above).
            // This arm used to expect error(4) -- glibc's immediate EDEADLK, inherited rather than
            // established for the console (#4133). Two deadlines: an expired one (the answer), and
            // one 60 ms out (that the answer is EARNED by waiting, not returned at once -- a body
            // that just renamed EDEADLK to ETIMEDOUT passes the first arm and fails this one).
            for (const int deadline_ms : { -1000, 60 }) {
                auto arm = make_arm();
                // The deadline is built INSIDE the worker, after `begin` is read. Built on the
                // controller before the thread starts, every millisecond of thread start-up would
                // come off the measured wait, and load would make a correct body fail the bound.
                start_c11_worker(arm, [timed_lock, sce_try, sce_unlock, get_time,
                                       deadline_ms](C11TimedArm& state) {
                    state.lock_result = call1(sce_try, &state.mutex);
                    if (state.lock_result == 0) {
                        const auto begin = std::chrono::steady_clock::now();
                        if (c11_deadline(get_time, state.deadline, deadline_ms))
                            state.result = timed_lock((uint64_t)(uintptr_t)&state.mutex,
                                                       (uint64_t)(uintptr_t)state.deadline, 0, 0, 0, 0);
                        state.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - begin).count();
                    }
                    state.probe = pthread_mutex_trylock((pthread_mutex_t*)state.mutex);
                    state.unlock_result = call1(sce_unlock, &state.mutex);
                });
                finish_c11_worker(arm, sce_broadcast);
                if (deadline_ms < 0) {
                    CHECK(arm->lock_result == 0 && arm->result == 2,
                          "_Mtx_timedlock maps an expired ERRORCHECK self-relock to _Thrd_timedout(2), "
                          "as libthr does -- not glibc's immediate EDEADLK -> _Thrd_error(4)");
                } else {
                    // Lower bound only, with slack for the guest clock's microsecond rounding. The
                    // wait starts after `begin`, so load can only make it LONGER -- this arm cannot
                    // flake under ctest -j.
                    CHECK(arm->lock_result == 0 && arm->result == 2 && arm->elapsed_ms >= 50,
                          "_Mtx_timedlock waits out a future deadline on an ERRORCHECK self-relock "
                          "before reporting _Thrd_timedout(2)");
                }
                CHECK(arm->probe == EBUSY && arm->unlock_result == 0,
                      "C11 timed self-relock: the timeout preserves the original acquisition and permits cleanup");
                cleanup(arm);
            }
        }
        // The same shared body through the Sony spelling, which takes a RELATIVE microsecond
        // timeout and encodes its result: a self-relock is the encoded ETIMEDOUT, not the
        // encoded EDEADLK this path used to report (#4133).
        if (const HleFn sce_timed = by_name("scePthreadMutexTimedlock")) {
            auto arm = make_arm();
            start_c11_worker(arm, [sce_timed, sce_try, sce_unlock](C11TimedArm& state) {
                state.lock_result = call1(sce_try, &state.mutex);
                if (state.lock_result == 0)
                    state.result = sce_timed((uint64_t)(uintptr_t)&state.mutex, 0, 0, 0, 0, 0);
                state.probe = pthread_mutex_trylock((pthread_mutex_t*)state.mutex);
                state.unlock_result = call1(sce_unlock, &state.mutex);
            });
            finish_c11_worker(arm, sce_broadcast);
            CHECK(arm->lock_result == 0 && arm->result == prosper::hle::kSceKernelErrorETIMEDOUT,
                  "scePthreadMutexTimedlock reports an ERRORCHECK self-relock as encoded ETIMEDOUT "
                  "(0x8002003c), not encoded EDEADLK");
            CHECK(arm->probe == EBUSY && arm->unlock_result == 0,
                  "Sony timed self-relock: the timeout preserves the original acquisition and permits cleanup");
            cleanup(arm);
        } else {
            CHECK(false, "scePthreadMutexTimedlock is registered");
        }

        // Deadline conversion failures must reach both callers without acquiring anything. Each
        // malformed arm is followed by a valid operation on the very same slot and worker storage.
        for (const bool condition : { false, true }) {
            const HleFn fn = condition ? timed_wait : timed_lock;
            if (!fn) continue;
            for (const bool null_deadline : { true, false }) {
                auto arm = make_arm();
                arm->deadline[0] = std::numeric_limits<int64_t>::max();
                arm->deadline[1] = 1'000'000'000LL;  // normalization would overflow signed seconds
                start_c11_worker(arm, [fn, condition, null_deadline, sce_unlock](C11TimedArm& state) {
                    const uint64_t deadline = null_deadline ? 0 : (uint64_t)(uintptr_t)state.deadline;
                    state.result = condition
                        ? fn((uint64_t)(uintptr_t)&state.cond, (uint64_t)(uintptr_t)&state.mutex,
                             deadline, 0, 0, 0)
                        : fn((uint64_t)(uintptr_t)&state.mutex, deadline, 0, 0, 0, 0);
                    state.probe = pthread_mutex_trylock((pthread_mutex_t*)state.mutex);
                    state.unlock_result = call1(sce_unlock, &state.mutex);
                });
                finish_c11_worker(arm, sce_broadcast);
                CHECK(arm->result == 4, null_deadline
                      ? "C11 timed caller: a null absolute-deadline pointer reports error(4)"
                      : "C11 timed caller: signed deadline normalization overflow reports error(4)");
                CHECK(arm->probe == 0 && arm->unlock_result == 0,
                      "C11 invalid deadline: refusal leaves the mutex unacquired and the native probe is cleaned");

                CHECK(c11_deadline(get_time, arm->deadline, -1000),
                      "C11 deadline recovery: a valid expired guest deadline is restored");
                arm->done.store(0);
                arm->result = ~0ULL;
                arm->probe = -1;
                arm->unlock_result = ~0ULL;
                start_c11_worker(arm, [fn, condition, sce_try, sce_unlock](C11TimedArm& state) {
                    if (condition) state.lock_result = call1(sce_try, &state.mutex);
                    if (!condition || state.lock_result == 0)
                        state.result = condition
                            ? fn((uint64_t)(uintptr_t)&state.cond, (uint64_t)(uintptr_t)&state.mutex,
                                 (uint64_t)(uintptr_t)state.deadline, 0, 0, 0)
                            : fn((uint64_t)(uintptr_t)&state.mutex, (uint64_t)(uintptr_t)state.deadline,
                                 0, 0, 0, 0);
                    state.probe = pthread_mutex_trylock((pthread_mutex_t*)state.mutex);
                    state.unlock_result = call1(sce_unlock, &state.mutex);
                });
                finish_c11_worker(arm, sce_broadcast);
                CHECK(arm->result == (condition ? 2U : 0U) && arm->probe == EBUSY && arm->unlock_result == 0,
                      "C11 deadline recovery: the same slot accepts a valid operation and retains real ownership");
                cleanup(arm);
            }
        }

        if (timed_wait) {
            const auto cond_arm = [&](bool owned, bool destroyed_cond, bool destroyed_mutex,
                                      uint64_t expected, const char* label) {
                auto arm = make_arm();
                if (destroyed_cond) call1(sce_cnd_destroy, &arm->cond);
                if (destroyed_mutex) call1(sce_mtx_destroy, &arm->mutex);
                start_c11_worker(arm, [owned, destroyed_mutex, timed_wait, sce_try, sce_unlock](C11TimedArm& state) {
                    if (owned) state.lock_result = call1(sce_try, &state.mutex);
                    state.entered.store(1);
                    if (!owned || state.lock_result == 0)
                        state.result = timed_wait((uint64_t)(uintptr_t)&state.cond,
                                                  (uint64_t)(uintptr_t)&state.mutex,
                                                  (uint64_t)(uintptr_t)state.deadline, 0, 0, 0);
                    if (!destroyed_mutex) {
#ifdef _WIN32
                        state.recorded_owner = win_guest_mutex_owned_by_current_thread_for_test(state.mutex);
#endif
                        state.probe = pthread_mutex_trylock((pthread_mutex_t*)state.mutex);
                        state.unlock_result = call1(sce_unlock, &state.mutex);
                    }
                });
                finish_c11_worker(arm, sce_broadcast);
                if (owned) CHECK(arm->lock_result == 0, "C11 wait control: the worker owns its ERRORCHECK mutex");
                CHECK(arm->result == expected, label);
                if (!destroyed_mutex) {
                    CHECK(arm->probe == (owned ? EBUSY : 0) && arm->unlock_result == 0,
                          "C11 wait: ownership is preserved or reacquired, and an unexpected probe acquisition is cleaned");
#ifdef _WIN32
                    CHECK(arm->recorded_owner == owned, "C11 wait: the Windows map preserves or reacquires the correct ownership");
#endif
                    CHECK(call1(sce_try, &arm->mutex) == 0, "C11 wait recovery: the mutex is usable after the refusal");
                    call1(sce_unlock, &arm->mutex);
                }
                cleanup(arm);
            };
            cond_arm(true, false, false, 2, "_Cnd_timedwait maps an owned expired wait to _Thrd_timedout(2)");
            cond_arm(false, false, false, 5, "_Cnd_timedwait maps an unowned ERRORCHECK mutex to the guest's EPERM result(5)");
            cond_arm(true, true, false, 4, "_Cnd_timedwait maps a destroyed condition slot to _Thrd_error(4)");
            cond_arm(false, false, true, 4, "_Cnd_timedwait maps a destroyed mutex slot to _Thrd_error(4)");

            auto arm = make_arm();
            start_c11_worker(arm, [timed_wait, sce_try, sce_unlock, get_time](C11TimedArm& state) {
                state.lock_result = call1(sce_try, &state.mutex);
                const bool deadline_ok = c11_deadline(get_time, state.deadline, 10000);
                state.entered.store(1);
                const auto safety_end = std::chrono::steady_clock::now() + std::chrono::seconds(4);
                if (state.lock_result == 0 && deadline_ok) {
                    while (!state.predicate.load() &&
                           !state.stop.load() &&
                           std::chrono::steady_clock::now() < safety_end) {
                        state.result = timed_wait((uint64_t)(uintptr_t)&state.cond,
                                                  (uint64_t)(uintptr_t)&state.mutex,
                                                  (uint64_t)(uintptr_t)state.deadline, 0, 0, 0);
                        if (state.result != 0) break;
                    }
                    state.saw_predicate = state.predicate.load() != 0;
                }
#ifdef _WIN32
                state.recorded_owner = win_guest_mutex_owned_by_current_thread_for_test(state.mutex);
#endif
                state.unlock_result = call1(sce_unlock, &state.mutex);
            });
            CHECK(spin_until(arm->entered, 3), "C11 signal control: the worker enters with a guest-wall-clock deadline");
            bool acquired = false;
            const auto handshake_end = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (!arm->done.load() &&
                   std::chrono::steady_clock::now() < handshake_end) {
                if (call1(sce_try, &arm->mutex) == 0) { acquired = true; break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            CHECK(acquired, "_Cnd_timedwait really releases its owned mutex so a signaller can acquire it");
            if (acquired) {
                CHECK(call1(sce_cnd_destroy, &arm->cond) == prosper::hle::kSceKernelErrorEBUSY,
                      "C11 wait bookkeeping: the timed waiter remains visible to the destroy-busy check");
                arm->predicate.store(1);
                call1(sce_cnd_signal, &arm->cond);
                CHECK(call1(sce_unlock, &arm->mutex) == 0, "C11 signal control: the signaller releases before waiting for completion");
            } else {
                arm->stop.store(1);
            }
            finish_c11_worker(arm, sce_broadcast);
            CHECK(arm->lock_result == 0 && arm->result == 0 && arm->saw_predicate && arm->unlock_result == 0,
                  "_Cnd_timedwait observes a protected predicate after signal and reacquires its mutex");
#ifdef _WIN32
            CHECK(arm->recorded_owner, "C11 signalled wait: the Windows ownership map records reacquisition");
#endif
            CHECK(call1(sce_try, &arm->mutex) == 0, "C11 signalled-wait recovery: its mutex remains usable");
            call1(sce_unlock, &arm->mutex);
            cleanup(arm);
        }
    }

    if (fails) printf("== FAIL (%d) ==\n", fails);
    else       printf("== PASS ==\n");
    return fails ? 1 : 0;
}
