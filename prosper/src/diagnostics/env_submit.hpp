// env_submit.hpp — diagnostic switches re-read once per SUBMIT, for per-draw paths.
//
// WHY THIS EXISTS, and why it is not `env_cache.hpp`.
//
// `PROSPER_ENV_ON` samples getenv once for the life of the process. That is correct for a
// boot-time switch and wrong for any variable a test arms at runtime: the read is frozen before
// the arm, and such a test does not fail, it goes VACUOUS. `tools/env/check_cached_env.py` refuses
// those names for exactly that reason, which leaves them as live `getenv` calls -- and several of
// them sit on per-DRAW paths. Measured with tools/getenv_probe over a **240 s** routed Grand Theft
// Auto V window after #3705 had cached everything that could be cached, diagnostics in their
// default state: 33,852,129 `getenv` calls, of which `PROSPER_GFXLOG` is 7.51 M and
// `PROSPER_RENDER_TIMING` 5.95 M, both read per draw per stage. (A 340 s window of the same route
// gives 58.3 M / 13.4 M / 10.0 M -- so quote a window with any of these.) `getenv` itself is
// 1.92% of the render thread in the retained native profile, and a name that is ABSENT -- the
// normal state of a diagnostic switch -- costs a full scan of the environment, so the misses are
// the expensive ones.
//
// THE CONTRACT, established from the arming sites rather than assumed. Every test that arms one of
// these names does so BETWEEN operations and then calls the production path:
//
//     set_env("PROSPER_RENDER_TIMING", "1");
//     render_draws_rgba(...);                       // tests/gpu/test_texture_sample_render.cpp:712
//     const auto timing = backend_render_timing_stats();
//
// So the weakest requirement that keeps those tests non-vacuous is: **a change must be visible at
// the next submit, and need not be visible part-way through one**. That is what this samples. It
// is deliberately NOT a claim that mid-submit visibility is unnecessary in general.
//
// ALL OF THE FOLLOWING IS FOR PROGRAMS THAT DO NOT ANNOUNCE their setting changes: tests and tools.
// prosper-app does, see announce_setting_changes().
//
// THE FALLBACK IS THE OLD BEHAVIOUR, and that is the point. Outside every `SubmitEnvScope` this
// macro is a plain live `getenv` -- so it narrows to the scoped region and changes nothing
// anywhere else. That matters because `build_stage_table` and `realize_draw_item` are also reached
// from `realize_retained_draw`, `diagnose_resource_provenance` and several tests that call them
// directly. Without the fallback each of those would sample once and hold that value until some
// unrelated thread happened to open a submit -- process-lifetime behaviour on exactly the paths
// nobody was thinking about, which is #2214 again with extra steps. With it, adding a scope is an
// opt-in optimisation and forgetting one costs speed, never correctness.
//
// WHY THE GENERATION IS GLOBAL AND THE CACHE IS PER THREAD. `realize_gpustate_draws_parallel`
// realizes a submit's draws on worker threads. A thread_local generation would be bumped only on
// the submitting thread, so every worker would sample once and never again -- process-lifetime
// behaviour for exactly the threads that do the per-draw work. The generation is therefore one
// atomic counter; each call site keeps its own thread_local (generation, value) pair, so a worker
// re-reads the first time it observes a new submit and not afterwards. Two submits genuinely in
// flight at once can therefore make a worker re-sample mid-submit: that is more eager than the
// contract, never less, so it cannot hide an arm.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace prosper::diag {

namespace detail {
// Monotone window id. Bumped on every scope entry, so entering invalidates every site's cache. Once
// changes are announced, bumped only by settings_changed().
inline std::atomic<uint64_t>& submit_env_generation() {
    static std::atomic<uint64_t> generation{1};
    return generation;
}
// How many scopes are open anywhere. Zero -> read live.
inline std::atomic<int>& submit_env_depth() {
    static std::atomic<int> depth{0};
    return depth;
}
// Set by a program that changes no setting while a game runs, or says so when it does.
inline std::atomic<bool>& settings_announced() {
    static std::atomic<bool> announced{false};
    return announced;
}
}  // namespace detail

// From here on every switch is read once and kept, on all threads, inside a submit and outside. A
// game that submits 40 times a frame otherwise reads each switch 40 times a frame, at every call
// site and on every thread: 6.5 % of the submit thread's time in Kena on Windows (#5779).
// Whoever changes a setting afterwards calls settings_changed().
inline void settings_changed() {
    detail::submit_env_generation().fetch_add(1, std::memory_order_relaxed);
}
inline void announce_setting_changes() {
    settings_changed();   // what an earlier submit read does not count
    detail::settings_announced().store(true, std::memory_order_relaxed);
}

// The current sampling window, or 0 when no scope is open.
inline uint64_t submit_env_window() {
    if (detail::settings_announced().load(std::memory_order_relaxed))
        return detail::submit_env_generation().load(std::memory_order_relaxed);
    if (detail::submit_env_depth().load(std::memory_order_relaxed) <= 0) return 0;
    return detail::submit_env_generation().load(std::memory_order_relaxed);
}

// RAII at the top of a submit, and around the pending writes a new submit lands before it is let in.
// Nesting is harmless: an inner scope starts another sampling window,
// which is still no weaker than the per-submit contract above.
struct SubmitEnvScope {
    SubmitEnvScope() {
        if (!detail::settings_announced().load(std::memory_order_relaxed)) settings_changed();
        detail::submit_env_depth().fetch_add(1, std::memory_order_relaxed);
    }
    ~SubmitEnvScope() { detail::submit_env_depth().fetch_sub(1, std::memory_order_relaxed); }
    SubmitEnvScope(const SubmitEnvScope&) = delete;
    SubmitEnvScope& operator=(const SubmitEnvScope&) = delete;
};

// The read behind the two macros below. prosper changes its own environment before the guest starts,
// and tests do so between submits, never while another thread reads it.
inline const char* read_switch(const char* name) {
    return std::getenv(name);   // NOLINT(concurrency-mt-unsafe): nobody edits it concurrently
}

// What `read` answers, asked again once per submit and thread, and at every call outside a submit. Each
// lambda has its own memory, so it must depend on nothing but the environment.
template <typename Read>
auto once_per_submit(Read read) {
    static_assert(std::is_empty_v<Read>, "a capture or a function pointer would share one answer");
    static thread_local uint64_t seen = 0;
    static thread_local decltype(read()) value{};
    const uint64_t now = submit_env_window();
    if (now == 0) return read();
    if (seen != now) {
        value = read();
        seen = now;
    }
    return value;
}

}  // namespace prosper::diag

// Presence check re-sampled once per submit per thread, and read live outside any submit. THE UNIT
// IS THE CALL SITE, as it is for PROSPER_ENV_ON: each textual expansion owns its own thread_local
// pair, so two sites reading the same name sample independently and neither can freeze the other.
#define PROSPER_ENV_ON_PER_SUBMIT(name)                                                            \
    (prosper::diag::once_per_submit([] { return prosper::diag::read_switch(name) != nullptr; }))

// The value, for a switch that carries one. Only its absence is remembered, the usual and expensive
// case; a switch that is set is read live, so no pointer into the environment is kept.
#define PROSPER_ENV_VALUE_PER_SUBMIT(name)                                                         \
    (PROSPER_ENV_ON_PER_SUBMIT(name) ? prosper::diag::read_switch(name) : nullptr)
