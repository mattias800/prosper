#pragma once

// One set of helper threads for the whole process, for splitting a copy or a conversion that is too
// large for one core. They are started once and sleep between jobs: a set of threads per call cost
// 3% of the submit thread in Syberia's hotel lobby (2026-12-25), and more on the kernel's side.
#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace prosper::host {

// Runs task(ctx, 0) .. task(ctx, tasks - 1), each exactly once, on the caller and on helpers, and
// returns when all have finished. Any thread may call, several at a time. A task that throws ends the
// process.
void run_shared_tasks(unsigned tasks, void (*task)(void* ctx, unsigned index), void* ctx);

template <class Task>
void run_shared_tasks(unsigned tasks, Task&& task) {
    using Plain = std::remove_reference_t<Task>;
    run_shared_tasks(
        tasks, [](void* ctx, unsigned index) { (*static_cast<Plain*>(ctx))(index); },
        const_cast<std::remove_const_t<Plain>*>(&task));
}

// body(begin, end) over `parts` ranges of equal size that cover [0, count).
template <class Body>
void run_shared_ranges(size_t count, unsigned parts, Body&& body) {
    if (!count) return;
    parts = std::max(1u, parts);
    const size_t chunk = (count + parts - 1) / parts;
    run_shared_tasks(static_cast<unsigned>((count + chunk - 1) / chunk), [&](unsigned index) {
        const size_t begin = index * chunk;
        body(begin, std::min(count, begin + chunk));
    });
}

}   // namespace prosper::host
