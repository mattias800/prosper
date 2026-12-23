#pragma once

#include "host/memory/deferred_guest_result.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace prosper::host {

// Diagnostic (PROSPER_GPU_RESULT_READ_CENSUS=1, Linux with memory protection keys): of the bytes
// prosper writes back to guest memory after a compute dispatch, who reads them before they are
// overwritten? It changes nothing the guest sees and is off by default.
//
// Mechanism. Each written-back page gets a memory protection key instead of a new page protection,
// so the write watch keeps its own mprotect state (mprotect preserves the key). Key rights are per
// thread: a thread without a reader scope has no access, so guest code and HLE code fault on their
// first access and are recorded; the submit thread declares what it is doing with a
// GpuResultReaderScope and faults once per page and reader kind.
//
// What it cannot see, and says so instead of guessing: ranges that are not direct memory
// (`untracked`), a page whose first access was outside the bytes the dispatch wrote (`neighbour`),
// and reads by the submit thread after a guest thread already opened the page.
enum class GpuResultReader : uint8_t {
    Compute = 0,    // realization, upload or validation for a later dispatch
    Graphics = 1,   // realization, upload or validation for a later draw
    Submit = 2,     // PM4 decode, indirect arguments, WAIT_REG_MEM, DMA, everything else
    kScopeCount = 3,
    GuestCpu = 3,   // guest module code
    OtherHost = 4,  // HLE and any other prosper thread without a scope
    CpuWrite = 5,   // the first guest or HLE access was a store: the page is the CPU's from there
    Neighbour = 6,   // first access hit the page outside the written bytes; fate unknown afterwards
    kCount = 7,
    Unrecorded = 0xfe,   // scope only: access allowed and not recorded (the writeback itself)
    None = 0xff,
};

// GuestLayoutImage: the dispatch already produced the guest's bytes in a mapped buffer, so the
// writeback is one copy. PackedImage: the CPU converts, tiles or places rows first.
enum class GpuResultKind : uint8_t {
    Buffer = 0,
    GuestLayoutImage = 1,
    PackedImage = 2,
    kCount = 3
};

bool gpu_result_read_census_enabled();
// Test seam: arm without the environment. Returns false where protection keys are unavailable.
bool gpu_result_read_census_enable_for_test();

class GpuResultReaderScope {
public:
    explicit GpuResultReaderScope(GpuResultReader reader)
        : label_(exchange_guest_result_reader(label_of(reader))) {
        if (gpu_result_read_census_enabled()) enter(reader);
    }
    ~GpuResultReaderScope() {
        if (active_) leave();
        exchange_guest_result_reader(label_);
    }
    GpuResultReaderScope(const GpuResultReaderScope&) = delete;
    GpuResultReaderScope& operator=(const GpuResultReaderScope&) = delete;

private:
    static GuestResultReader label_of(GpuResultReader reader) {
        switch (reader) {
            case GpuResultReader::Compute: return GuestResultReader::Compute;
            case GpuResultReader::Graphics: return GuestResultReader::Graphics;
            case GpuResultReader::None: return GuestResultReader::OtherHost;
            default: return GuestResultReader::Submit;
        }
    }
    GuestResultReader label_;
    void enter(GpuResultReader reader);
    void leave();
    bool active_ = false;
    GpuResultReader previous_ = GpuResultReader::None;
    uint32_t previous_rights_ = 0;
};

// The writeback of one result is complete: [addr, addr+bytes) now holds a new version. The version
// it replaces is closed and charged to whoever read it. Call inside an Unrecorded scope.
void gpu_result_read_census_publish(uint64_t addr, uint64_t bytes, GpuResultKind kind);

// A host copy that the kernel performs (process_vm_readv) passes protection keys, so its caller
// reports it. A host write opens the pages: the guest syscall that follows must not see EFAULT.
void gpu_result_read_census_note_host_read(uint64_t addr, uint64_t bytes);
void gpu_result_read_census_note_host_write(uint64_t addr, uint64_t bytes);

// SIGSEGV with the protection-key bit set. True when the page is ours and is now accessible to the
// interrupted thread. Runs on the host %fs. The interrupted thread's scope is read from its saved
// key rights, not from a thread-local: a copy worker spawned inside a scope inherits the rights only.
bool gpu_result_read_census_handle_fault(uint64_t addr, uint64_t rip, bool write, bool guest_code,
                                         const void* signal_context);

// Totals over versions already closed, split by the exact set of readers (bit = GpuResultReader).
struct GpuResultReadTotals {
    std::array<std::array<uint64_t, 1u << static_cast<size_t>(GpuResultReader::kCount)>,
               static_cast<size_t>(GpuResultKind::kCount)>
        bytes{};
    std::array<uint64_t, static_cast<size_t>(GpuResultKind::kCount)> published_bytes{};
    std::array<uint64_t, static_cast<size_t>(GpuResultKind::kCount)> publications{};
    uint64_t untracked_bytes = 0;
    uint64_t open_bytes = 0;   // versions still live, not in `bytes`
    uint64_t guest_faults = 0, host_faults = 0, scope_faults = 0;
};
GpuResultReadTotals gpu_result_read_census_totals();
std::string gpu_result_read_census_report();
void gpu_result_read_census_reset_for_test();

}   // namespace prosper::host
