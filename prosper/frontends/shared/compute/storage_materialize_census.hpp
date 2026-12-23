#pragma once

#include "diagnostics/env_cache.hpp"
#include "diagnostics/exit_census.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// How a dispatch's storage images are filled from guest bytes on the CPU, and which surfaces the
// image cache may hold. Counters and exit reports only; `live_compute.cpp` does the work.
namespace prosper::frontend {

// WHY a path that could have stayed on the GPU refused, counted WHERE THE HOST COPY HAPPENS and
// weighted by the bytes that copy moves.
//
// Two sites use this, and they answer two halves of one question: why a compute dispatch could not
// SEED from the renderer's device image, and why its result could not go BACK into one. Both
// already named the reason on a per-binding trace line, and neither had an aggregate -- which is
// the difference between knowing a path is narrow and knowing WHICH of its conditions to widen.
//
// Weighted by bytes rather than by count on purpose: a reason that refuses many small bindings is
// not the one to widen, and a count-only histogram cannot tell the two apart.
struct RefusalCensus {
    // Bounded so an unexpected flood of distinct reasons cannot turn a census into an unbounded
    // allocation. Reasons come from a fixed set of string literals; the cap is a backstop.
    static constexpr size_t kMaxReasons = 64;

    std::mutex mutex;
    std::map<std::string, std::pair<uint64_t, uint64_t>> rows;   // reason -> {copies, bytes}

    void note(const char* reason, uint64_t bytes) {
        const std::string key = reason ? reason : "null";
        std::lock_guard<std::mutex> lock(mutex);
        if (rows.size() >= kMaxReasons && rows.find(key) == rows.end()) return;
        auto& row = rows[key];
        row.first += 1;
        row.second += bytes;
    }

    // Biggest first, because that is the order somebody acts in. Prints nothing when empty, so a
    // run that never reached the path stays silent instead of reporting a zero.
    void report(const char* headline) {
        std::vector<std::pair<std::string, std::pair<uint64_t, uint64_t>>> snapshot;
        {
            std::lock_guard<std::mutex> lock(mutex);
            snapshot.assign(rows.begin(), rows.end());
        }
        if (snapshot.empty()) return;
        std::sort(snapshot.begin(), snapshot.end(),
                  [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
        std::fputs(headline, stderr);
        for (const auto& row : snapshot)
            std::fprintf(stderr, "  %s=%.1fMiB/%lluc", row.first.c_str(),
                         row.second.second / (1024.0 * 1024.0),
                         (unsigned long long)row.second.first);
        std::fputc('\n', stderr);
    }
};

// Never destroyed, deliberately, and this is a contract rather than a preference. `exit_census.hpp`
// requires that a report not read an object with a non-trivial destructor: the flush runs from
// `std::atexit`, which interleaves with `__cxa_atexit` static destruction in an order no
// registration site controls. One `std::map` member is enough to register a destructor for the
// whole object, and the report then reads a destroyed container. Leaking one fixed-size object per
// process is the no-destroy idiom the exit-report registry itself uses.
inline RefusalCensus& seed_refusal_census() {
    static RefusalCensus* census = new RefusalCensus();
    return *census;
}

inline RefusalCensus& destination_refusal_census() {
    static RefusalCensus* census = new RefusalCensus();
    return *census;
}

struct StorageMaterializeCounters {
    std::atomic<uint64_t> exact_n{0}, exact_b{0}, unpack_n{0}, unpack_b{0}, seed_n{0}, seed_b{0};
    std::atomic<uint64_t> direct_n{0};
    std::atomic<uint64_t> direct_b{0};
    // Bounded so a streaming title cannot turn a census into an unbounded allocation.
    std::atomic<uint64_t> not_persistent{0}, persistent_not_skipped{0};
    std::atomic<uint64_t> not_candidate{0}, candidate_refused{0}, not_candidate_owned{0};
    std::mutex distinct_mutex;
    std::set<std::pair<uint64_t, uint64_t>> distinct;
};
// Never destroyed, for the reason `exit_reports.hpp` states and this file's own report proves:
// the `[storage-materialize]` report takes `distinct_mutex` and reads `distinct` at exit, and the
// flush runs from `std::atexit`, which is LIFO against the `__cxa_atexit` entry this static
// registers.
//
// It is the `std::set` specifically, not the whole struct: the atomics are trivially destructible
// and `std::mutex`'s destructor is trivial too, so a struct holding only those registers no
// destructor at all. One member with a non-trivial destructor registers one for the object, and
// then the report reads a destroyed container. It survives today only because the report happens
// to touch `size()` and libstdc++ leaves the node count intact -- which stops being true the
// moment the report iterates, or the build defines `_GLIBCXX_ASSERTIONS`.
//
// Lazy registration alone does NOT fix this. It changes which report runs after which destructor,
// and no registration site controls that ordering. (#3872 review.)
inline StorageMaterializeCounters& storage_materialize_counters() {
    static StorageMaterializeCounters* c = new StorageMaterializeCounters();
    return *c;
}

inline bool report_storage_materialize() {
    auto& c = storage_materialize_counters();
    const uint64_t en = c.exact_n.load(std::memory_order_relaxed);
    const uint64_t un = c.unpack_n.load(std::memory_order_relaxed);
    const uint64_t dn = c.direct_n.load();
    if (!(en + un + dn)) return false;
    const double MiB = 1024.0 * 1024.0;
    std::fprintf(
        stderr,
        "[storage-materialize] RUN TOTAL bindings=%llu "
        "exact-copy=%llu (%.1f%%, %.1f MiB) "
        "texel-unpack=%llu (%.1f%%, %.1f MiB) "
        "direct-detile=%llu (%.1f%%, %.1f MiB) "
        "seed-copy=%llu (%.1f MiB) distinct-sources=%llu "
        "not-persistent=%llu (never-asked=%llu of which renderer-owned=%llu, "
        "cache-refused=%llu) "
        "persistent-not-skipped=%llu\n",
        (unsigned long long)en + un + dn, (unsigned long long)en, 100.0 * en / (en + un + dn),
        c.exact_b.load(std::memory_order_relaxed) / MiB, (unsigned long long)un,
        100.0 * un / (en + un + dn), c.unpack_b.load(std::memory_order_relaxed) / MiB,
        (unsigned long long)dn, 100.0 * dn / (en + un + dn), c.direct_b.load() / MiB,
        (unsigned long long)c.seed_n.load(std::memory_order_relaxed),
        c.seed_b.load(std::memory_order_relaxed) / MiB,
        (unsigned long long)[&] {
            std::lock_guard<std::mutex> lock(c.distinct_mutex);
            return c.distinct.size();
        }(),
        (unsigned long long)c.not_persistent.load(std::memory_order_relaxed),
        (unsigned long long)c.not_candidate.load(std::memory_order_relaxed),
        (unsigned long long)c.not_candidate_owned.load(std::memory_order_relaxed),
        (unsigned long long)c.candidate_refused.load(std::memory_order_relaxed),
        (unsigned long long)c.persistent_not_skipped.load(std::memory_order_relaxed));
    // WHY the GPU seed path refused, biggest first: the line above says how much is copied, this one
    // says which condition to widen to stop copying it.
    seed_refusal_census().report(
        "[gpu-seed-refused] RUN TOTAL why the renderer-owned bindings took a CPU round trip:");
    std::fflush(stderr);
    return true;
}

// The [storage-materialize] line at exit.
inline void register_storage_materialize_census() {
    static const bool once = [] {
        prosper::diagnostics::register_census("PROSPER_NO_STORAGE_MATERIALIZE_CENSUS",
                                              report_storage_materialize);
        return true;
    }();
    (void)once;
}

// PROSPER_COMPUTE_STORAGE_GATE_CENSUS=1: why a storage surface is or is not a cache candidate,
// grouped BY GEOMETRY. The [compute-transfer-gates] detail line answers the same question, but only
// for a program pair selected by hash -- which cannot be supplied until you already know which
// surface matters. Astro Bot's tiling is 75% one geometry (3840x2160 bpe=8, tiled 766x and detiled
// only 12x in 55 s), so the key that finds it is the surface, not the program.
inline bool storage_gate_census_enabled() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
    return PROSPER_ENV_ON("PROSPER_COMPUTE_STORAGE_GATE_CENSUS");
}

inline std::mutex g_storage_gate_mutex;
inline std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::array<uint64_t, 8>>
    g_storage_gate_rows;

inline void dump_storage_gate_census() {
    std::lock_guard<std::mutex> lk(g_storage_gate_mutex);
    std::fprintf(stderr, "[storage-gate-census] by geometry:\n");
    for (const auto& kv : g_storage_gate_rows) {
        const auto& c = kv.second;
        std::fprintf(stderr,
                     "  %ux%u bpe=%u evaluated=%llu renderer_owned=%llu dcc_safe=%llu "
                     "poison_verify=%llu exact=%llu write_only=%llu persistent=%llu "
                     "CANDIDATE=%llu\n",
                     std::get<0>(kv.first), std::get<1>(kv.first), std::get<2>(kv.first),
                     (unsigned long long)c[0], (unsigned long long)c[1], (unsigned long long)c[2],
                     (unsigned long long)c[3], (unsigned long long)c[4], (unsigned long long)c[5],
                     (unsigned long long)c[6], (unsigned long long)c[7]);
    }
}

}   // namespace prosper::frontend
