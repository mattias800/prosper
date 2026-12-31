// Announces the guest memory that a dispatch stored to by address (ADR 0042). No output of the dispatch
// names it: the shader noted it in the table's `Written` part, which is back in host memory by now.
#pragma once

#include "gpu/capture/writer_provenance.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/memory/guest_memory_table.hpp"
#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/direct_memory_export.hpp"
#include "host/memory/gpu_result_read_census.hpp"

namespace prosper::frontend {
// `noted`: the notes are back. A dispatch that failed after it reached the GPU has stored all the same,
// and without its notes that may have been anywhere.
inline void publish_stores_by_address(const prosper::gpu::ComputeItem& item, bool noted) {
    using namespace prosper::gpu;
    if (!item.resources || !stores_by_address(item.spirv, *item.resources)) return;
    if (!noted) {
        prosper::host::bring_all_guest_results_home();   // opens what the GPU already copied
        for (const prosper::host::DirectMemoryRun& run : prosper::host::direct_memory_runs())
            notify_guest_gpu_write(run.addr, run.bytes);
        return;
    }
    set_guest_gpu_write_origin("compute-writeback(by-address)");
    for (const GuestRange& range :
         take_guest_table_writes(*item.resources, prosper::host::direct_memory_runs())) {
        // An earlier result was copied home here by the GPU, and its pages are still closed. What they
        // hold now is newer than what is kept.
        prosper::host::drop_deferred_guest_bytes(range.addr, range.bytes);
        notify_guest_gpu_write(range.addr, range.bytes);
        prosper::host::gpu_result_read_census_publish(range.addr, range.bytes,
                                                      prosper::host::GpuResultKind::Buffer);
        if (writer_provenance_enabled())
            record_guest_write(GuestWriterKind::ComputeBuffer, range.addr, range.bytes,
                               item.submit_no, item.dispatch_index, item.command_order,
                               item.code_addr);
    }
    set_guest_gpu_write_origin(nullptr);
}
}   // namespace prosper::frontend
