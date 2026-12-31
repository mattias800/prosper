#pragma once

#include "host/memory/gpu_completion.hpp"
#include "host/platform/hidden_pages.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace prosper::host {

// The bytes a GPU dispatch produced for a guest range, kept where the GPU left them until somebody
// looks. The guest pages are made inaccessible through every alias; the first touch copies the
// touched part and opens it. A result that is overwritten before anybody looks is never copied.
// Design and proof: docs/gpu/DEFERRED_GUEST_RESULTS.md.
//
// Contract:
//   * `source` is host memory that nobody writes again while `owner` is alive, once the dispatch that
//     fills it is complete. It may still be running when the result is registered: `ready` names it
//     then (gpu_completion.hpp), and bringing bytes home waits for it. That calls no Vulkan and
//     takes one lock.
//   * Any ordinary load or store, from guest code or from prosper, may hit a hidden page at any
//     time. It faults, and the fault handler makes it good. What must NOT meet a hidden page is a
//     system call: the kernel answers EFAULT. Code that hands a guest pointer to the kernel calls
//     guest_write_watch_notify_host_write (kernel writes) or bring_guest_bytes_home (kernel reads).
//     Where a dispatch may finish while the call runs, GuestBufferInKernel also keeps it open.
//   * One lock guards all state here (SignalSafeLock). Its holder never allocates, prints or touches
//     guest memory, so a thread may fault while it holds any other lock, malloc's included.
//   * Where pages cannot be hidden, defer_guest_result returns false and the caller writes back at
//     once. Everything else in this file is then a cheap no-op.
enum class GuestResultReader : uint8_t {
    GuestCpu,   // guest module code
    OtherHost,   // HLE and other prosper threads, by fault
    Compute,
    Graphics,
    Submit,   // the submit thread, by what it is doing
    HostCall,   // ahead of a system call on a guest buffer
    HostWrite,   // ahead of a store by prosper that may leave some of the bytes
    Mapping,   // the guest unmapped, remapped or re-protected the range
    Budget,   // too much host memory held; the oldest results go home first
    Neighbour,   // a page the next result shares with bytes beside it
    kCount
};

struct DeferredGuestResult {
    uint64_t addr = 0;
    size_t bytes = 0;
    const uint8_t* source = nullptr;   // `bytes` bytes in guest layout
    std::shared_ptr<void> owner;   // keeps `source` alive and unchanged
    size_t owner_bytes = 0;   // what the owner holds, for the budget
    uint64_t gpu_handle = 0, gpu_offset = 0;   // the device's name for `source`, for later binding
    uint64_t ready = 0;   // the dispatch that writes `source`, 0 when it is complete
};

// The memory behind direct memory (hidden_pages.hpp says what the handle is) and its size. A guest physical address below the size is an offset
// into it. The write watch gives other guest memory a made-up physical address above it; results
// there have no second way in and are written back at once.
void deferred_guest_results_set_backing(BackingHandle backing, uint64_t size, uint64_t first = 0);
// The same handle, its size and which backing of this process it is.
struct DirectMemoryBacking {
    BackingHandle fd = kNoBacking;
    uint64_t bytes = 0, serial = 0;   // physical [first, bytes) is backed
    uint64_t first = 0;
};
DirectMemoryBacking direct_memory_backing();
bool deferred_guest_results_enabled();
// False: no page is closed, and none will be. "Enabled" may end while pages are still closed.
bool guest_results_may_be_hidden();

// Which guest addresses show which physical pages. `protection` is in mmap's PROT_ bits. `map` comes
// after the mapping exists; `unmap` before it goes away, `reprotect` after it changed.
void deferred_guest_results_map(uint64_t addr, uint64_t bytes, uint64_t phys, int protection);
void deferred_guest_results_unmap(uint64_t addr, uint64_t bytes);
void deferred_guest_results_reprotect(uint64_t addr, uint64_t bytes, int protection);
// For the write watch, which holds its own lock: change the protection of the pages that are not
// hidden and remember `read_only` for those that are. False: nothing is hidden, nothing was done.
bool hidden_guest_pages_take_protection(uint64_t addr, uint64_t bytes, bool read_only,
                                        int protection, int& result);

// Take over the writeback of one result and name it: no two results get the same number.
// 0: nothing changed and the caller must copy.
uint64_t defer_guest_result(const DeferredGuestResult& result);

// Moves when a result is hidden behind guest pages or a mapping of direct memory changes. While it
// stands still, a range that was brought home stays home and guest_range_in_direct_memory answers
// the same.
uint64_t guest_view_serial();
// Bytes that readers made this module copy to guest memory so far, all of them together.
uint64_t guest_result_bytes_copied_home();

// add_pending_gpu_write for [addr, addr+bytes) and for every other address at which the guest sees the
// same memory: it may read a result through another one than it named for the dispatch. False when not
// all of them could be noted; then the caller has to wait for the dispatch itself.
bool add_pending_gpu_write_in_all_views(uint64_t addr, uint64_t bytes, uint64_t number);

// Whether a page of the range still hides a result that nobody has copied or promised home.
bool guest_pages_hide_results(uint64_t addr, uint64_t bytes);
// Copy home every deferred byte in [addr, addr+bytes) and open the pages.
void bring_guest_bytes_home(uint64_t addr, uint64_t bytes, GuestResultReader reader);
// The same by the GPU, for a dispatch that works on such memory in place. In two steps, because a
// reader waits for the dispatch as soon as it is promised, with the lock held that every other call
// here needs:
//  1. plan_guest_results_home names the copies for one range of whole pages, and the caller records
//     them. What the GPU cannot copy, or does not fit into `copies`, is brought home here.
//  2. promise_guest_results_home, for all ranges at once, right ahead of the submit as `number`
//     (gpu_completion.hpp). The pages stay closed, and whoever touches them waits for that number.
//     False: a page went home or was replaced since step 1; nothing is promised, plan again.
// If the submit fails, put_guest_results_home does the copies instead of the GPU, once everything
// submitted earlier is complete; then the caller reports `number` as complete.
struct GuestResultHomeCopy {
    uint64_t addr = 0, bytes = 0;
    uint64_t gpu_handle = 0, gpu_offset = 0;
    std::shared_ptr<void> owner;
    uint64_t phys = 0;
    const uint8_t* source = nullptr;
    uint32_t slot = 0, index = 0;   // for this module only
};
struct GuestPagesInPlace {
    uint64_t addr = 0, bytes = 0;
    bool written = false;   // the results no longer say what the memory holds
};
uint32_t plan_guest_results_home(const GuestPagesInPlace& range,
                                 std::span<GuestResultHomeCopy> copies);
// The same for every page that hides a result, for a dispatch that may read any of guest memory. The
// copies name physical pages; their `addr` is zero.
uint32_t plan_all_guest_results_home(std::span<GuestResultHomeCopy> copies);
bool promise_guest_results_home(std::span<const GuestPagesInPlace> ranges,
                                std::span<const GuestResultHomeCopy> copies, uint64_t number);
void put_guest_results_home(std::span<const GuestResultHomeCopy> copies);
// The same for a physical range: ahead of a write that goes through the backing file.
void bring_guest_physical_home(uint64_t phys, uint64_t bytes, GuestResultReader reader);
// The caller is about to replace [addr, addr+bytes) completely: pages it covers in full are opened
// without a copy.
void drop_deferred_guest_bytes(uint64_t addr, uint64_t bytes);

// The physical range gets new contents that are not the result (released and zeroed): forget it.
void drop_deferred_guest_physical(uint64_t phys, uint64_t bytes);
// For a permission query: the range has a hidden page, and every page of it is direct memory that
// the guest may access this way. The operating system would answer "no access" for it.
bool hidden_guest_range_allows(uint64_t addr, uint64_t bytes, bool write);

// For the time of a system call on a guest buffer: brings it home, and results that arrive for it
// meanwhile are written back at once.
class GuestBufferInKernel {
public:
    GuestBufferInKernel(const void* buffer, uint64_t bytes);
    ~GuestBufferInKernel();
    GuestBufferInKernel(const GuestBufferInKernel&) = delete;
    GuestBufferInKernel& operator=(const GuestBufferInKernel&) = delete;

private:
    bool registered_ = false, overflow_ = false;
};

struct GuestResultView {
    const uint8_t* bytes = nullptr;
    std::shared_ptr<void> owner;
    uint64_t version = 0;   // what defer_guest_result returned for it
    uint64_t gpu_handle = 0, gpu_offset = 0;
    uint64_t ready = 0;
    // Ahead of the CPU reading `bytes`; work on the GPU is ordered by its barriers.
    void wait() const { wait_for_gpu_completion(ready, GpuCompletionReader::KeptResult); }
};
// [addr, addr+bytes) lies whole inside one deferred result and nobody has touched any of it.
bool find_deferred_guest_result(uint64_t addr, uint64_t bytes, GuestResultView& view);

// A page fault: SIGSEGV on the host %fs, or Windows' off-stack handler. True: the page was hidden and is open now, retry the access.
bool deferred_guest_result_handle_fault(uint64_t addr, bool guest_code);
// After every other owner of the fault declined: the page allows this access by now, because another
// thread opened it between the access and the handler. The same fault again and again, while no page
// changes its protection, is a real one and answers false.
bool deferred_guest_result_fault_settled(uint64_t addr, bool write);

// Owners whose results are all home or replaced are parked, because the last touch may come from a
// signal handler. The thread that made them destroys them here.
void release_finished_guest_results();
// Everything home, every owner released: before the device or the backing goes away.
void bring_all_guest_results_home();
// A host call failed with EFAULT and the guest is about to hear of it. While results are kept, that
// may be a system call on a guest buffer that nobody brought home: say so, with `where` it surfaced.
void note_host_call_refused_guest_memory(const char* where);

// Ahead of destroying the device that holds the results: bring all home and take no more.
void deferred_guest_results_stop();
// The same when pages can no longer be closed safely. Runs in a fault handler, so it releases no
// owner: deferred_guest_results_stop does that.
void deferred_guest_results_stop_hiding();

struct DeferredGuestResultStats {
    uint64_t deferred_results = 0, deferred_bytes = 0;
    uint64_t eager_results = 0, eager_bytes = 0;   // written back at once
    uint64_t unread_bytes = 0;   // replaced before anybody looked
    uint64_t home_by_gpu_bytes = 0;   // promise_guest_results_home
    std::array<uint64_t, static_cast<size_t>(GuestResultReader::kCount)> home_bytes{},
        home_events{};
    uint64_t held_bytes = 0, held_peak = 0;   // host memory kept alive by owners
    uint64_t live_bytes = 0;   // deferred now
    uint64_t faults = 0;
    uint64_t protect_calls = 0, protect_bytes = 0, protect_ns = 0;
    uint64_t declined = 0;   // wanted to defer, could not
    uint64_t split_lookups = 0;   // a consumer's range began in one result and ended elsewhere
    uint64_t refused_writes = 0;   // the backing file refused bytes: data lost
    uint64_t refused_calls = 0;   // see note_host_call_refused_guest_memory
};
DeferredGuestResultStats deferred_guest_result_stats();
void note_eager_guest_writeback(uint64_t bytes);
std::string deferred_guest_result_report();
void deferred_guest_results_set_budget_for_test(uint64_t bytes);

// What the calling thread is doing, for the reader columns above: Compute, Graphics or Submit on the
// submit thread, OtherHost everywhere else. Returns the previous value.
GuestResultReader exchange_guest_result_reader(GuestResultReader reader);

}   // namespace prosper::host
