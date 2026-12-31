// What a dispatch's fence wait tells the diagnostics: its cost, a SLOW line, and the history that
// the gpu-lost alarm reads.
#pragma once
#include "diagnostics/perf/gpu_loss.hpp"
#include "diagnostics/perf/perf_ledger.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "host/memory/gpu_completion.hpp"
#include "shared/compute/stalled_dispatch_dump.hpp"

#include <vulkan/vulkan.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>

namespace prosper::frontend {
inline diagnostics::perf::GpuWork gpu_work(const gpu::ComputeItem& item) {
    return {.program = item.code_addr,
            .submit = item.submit_no,
            .index = item.dispatch_index,
            .order = item.command_order,
            .groups = {item.launch.groups_x, item.launch.groups_y, item.launch.groups_z}};
}

// Right after the submission of `item`, which signals completion `number`; 0 when it has none.
inline void note_dispatch_submitted(const gpu::ComputeItem& item, uint64_t number) {
    recent_dispatches().add(item);
    if (!number) return;
    host::note_gpu_work_submitted(number);
    diagnostics::perf::note_gpu_work_started(gpu_work(item), number);
}

// A chained dispatch that did not complete, with `behind` more after it.
inline void note_dispatch_unfinished(uint64_t program, uint64_t submit_no, uint64_t order,
                                     VkResult result, size_t behind) {
    std::fprintf(stderr,
                 "[compute] a dispatch of 0x%llx (submit %llu, order %llu) did not finish: "
                 "result=%d, %zu more behind it. Live compute stops here.\n",
                 static_cast<unsigned long long>(program),
                 static_cast<unsigned long long>(submit_no), static_cast<unsigned long long>(order),
                 static_cast<int>(result), behind);
}

// `item` is the dispatch whose call returned the loss, `site` where the GPU stopped, when known.
inline void note_dispatch_loss(const gpu::ComputeItem& item, const char* stage,
                               const std::optional<gpu::BreadcrumbSite>& site) {
    diagnostics::perf::note_gpu_loss(gpu_work(item), stage, host::last_gpu_completion());
    const gpu::ComputeItem* hung = recent_dispatches().find(site);
    const std::string where = hung ? dump_stalled_dispatch(*hung) : std::string{};
    if (!where.empty()) recent_dispatches().write_history(*hung, where);
}

// A LONG wait is reported even when it succeeds. An amdgpu context reset SIGNALS pending fences, so
// a dispatch the kernel watchdog killed returns VK_SUCCESS here and the loss surfaces only at the
// NEXT submit. Duration separates them: a killed job sits at roughly the kernel's timeout, a real
// one is sub-millisecond.
inline void note_compute_fence_wait(const gpu::ComputeItem& item, std::chrono::nanoseconds waited,
                                    int vk_result) {
    diagnostics::perf::add_cost(diagnostics::perf::Cost::GpuWaitCompute,
                                static_cast<uint64_t>(waited.count()));
    const double ms = std::chrono::duration<double, std::milli>(waited).count();
    diagnostics::perf::note_gpu_wait(gpu_work(item), ms, vk_result == 0);
    note_stalled_dispatch(item, waited);
    if (ms < 100.0) return;
    static std::atomic<int> slow{0};
    const int n = slow.fetch_add(1);
    if (n >= 24 && (n & 255) != 0) return;
    std::fprintf(stderr,
                 "[compute] SLOW fence wait %.1f ms result=%d program=0x%llx "
                 "submit=%llu dispatch=%llu order=%llu groups=%ux%ux%u\n",
                 ms, vk_result, static_cast<unsigned long long>(item.code_addr),
                 static_cast<unsigned long long>(item.submit_no),
                 static_cast<unsigned long long>(item.dispatch_index),
                 static_cast<unsigned long long>(item.command_order), item.launch.groups_x,
                 item.launch.groups_y, item.launch.groups_z);
}
}   // namespace prosper::frontend
