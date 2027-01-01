// deferred_guest_result.cpp -- see the header for the contract.
//
// Lock order: the write watch's mutex, then g_lock. A fault takes only g_lock. Everything done under
// g_lock works on storage reserved beforehand: no allocation, no stdio, no guest memory access.
#include "host/memory/deferred_guest_result.hpp"

#include "host/memory/direct_memory_export.hpp"

#include "diagnostics/env_cache.hpp"
#include "diagnostics/exit_census.hpp"
#include "host/memory/gpu_result_read_census.hpp"
#include "host/memory/guest_memory_map.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "host/platform/hidden_pages.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <thread>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>

namespace prosper::host {
namespace {

constexpr uint64_t kPage = 0x1000;
constexpr int kProtRead = 1, kProtWrite = 2;   // mmap's bits, the same on every POSIX host
// Hiding a range costs a system call per alias and a fault for the first reader; below this size
// the copy is cheaper.
constexpr uint64_t kMinimumPages = 16;
// A sequential reader opens doubling chunks, so a full read of a large result takes a few faults.
constexpr uint32_t kFirstChunkPages = 16, kLargestChunkPages = 1024;
constexpr uint64_t kDefaultBudget = 1u << 30;
constexpr uint64_t kFaultPatienceNs = 20'000'000'000u;
constexpr size_t kReaders = static_cast<size_t>(GuestResultReader::kCount);
// All of direct memory (16 GiB and its first 64 KiB). A larger backing is not deferred.
constexpr uint64_t kMaxBackingPages = kCanHidePages ? ((16ull << 30) + 0x10000) / kPage : 1;
constexpr uint32_t kSlots = 4096, kMaxAliases = 65536, kMaxInKernel = 1024, kMaxSpans = 8;

struct Alias {
    uint64_t addr, bytes, phys;
    int protection;
};
// One physical page. slot 0: at home. Otherwise the page's bytes are page `index` of that result.
struct Page {
    uint32_t slot;
    // `copied`: the GPU has put them home, once the slot's `home_ready` is done; still closed.
    uint32_t index : 30, copied : 1, read_only : 1;
};
struct Span {
    uint64_t phys, bytes, addr;
};
struct Slot {
    DeferredGuestResult made;
    uint64_t version = 0;
    uint64_t first_page_offset = 0;   // of page index 0 in the source
    uint64_t home_ready = 0;   // the last dispatch that copied pages home
    bool superseded = false;   // a dispatch changed copied pages: the memory counts, not `made`
    uint32_t live_pages = 0, chunk_pages = 0, span_count = 0;
    Span spans[kMaxSpans] = {};   // the whole pages it was given
};
struct InKernel {
    const void* scope;
    uint64_t phys, bytes;
};

// An alias in the order of physical addresses.
struct PhysicalOrder {
    uint64_t phys, furthest_end;   // the largest physical end of this entry and all before it
    uint32_t alias;
};

struct State {
    Alias aliases[kMaxAliases];   // sorted by addr, disjoint
    uint32_t alias_count = 0;
    PhysicalOrder by_phys[kMaxAliases];   // of `aliases`, while by_phys_ready
    bool by_phys_ready = false;
    uint32_t scans_since_change = 0;
    bool aliases_complete = true;
    Slot slots[kSlots + 1];   // 0 is "no result"
    uint32_t free_slots[kSlots], free_count = 0;
    uint32_t finished[kSlots], finished_count = 0;
    InKernel in_kernel[kMaxInKernel];
    uint32_t in_kernel_count = 0, in_kernel_overflow = 0;
    Page pages[kMaxBackingPages];   // by physical page; costs memory only where it is touched
    uint64_t backing_first = 0, backing_bytes = 0, budget = kDefaultBudget, next_version = 1,
             hidden_pages = 0;
    BackingHandle backing = kNoBacking;
    uint64_t backing_serial = 0;
    DeferredGuestResultStats stats;
};
// Never destroyed: a guest thread may fault during exit. In static storage, because a mapping made
// at the first guest mapping could take the address the guest is about to ask for.
State& make_state() {
    alignas(State) static unsigned char storage[sizeof(State)];
    auto* s = new (storage) State;
    for (uint32_t i = 0; i < kSlots; ++i) s->free_slots[s->free_count++] = kSlots - i;
    return *s;
}
State& state() {
    static State& value = make_state();
    return value;
}

SignalSafeLock g_lock;
// Lets every hook on a hot path return without the lock when nothing is hidden.
std::atomic<uint64_t> g_hidden_pages{0};
std::atomic<uint64_t> g_view_serial{1};
void views_changed() {
    g_view_serial.fetch_add(1, std::memory_order_release);
}
std::atomic<uint64_t> g_mapping_serial{1};
void mappings_changed() {
    g_mapping_serial.fetch_add(1, std::memory_order_release);
}
std::atomic<bool> g_stopped{false};
std::atomic<uint64_t> g_eager_results{0}, g_eager_bytes{0};
std::atomic<uint64_t> g_refused_calls{0};
// Set under g_lock, printed by whoever gives the lock back: its holder must not wait for a terminal.
std::atomic<bool> g_lost_bytes{false};
GuestResultReader current_reader() {   // kept as value + 1: a new thread's word is 0
    const uint64_t word = thread_word(ThreadWord::ResultReader);
    return word ? static_cast<GuestResultReader>(word - 1) : GuestResultReader::OtherHost;
}

void unlock() {
    g_lock.unlock();
    if (g_lost_bytes.load(std::memory_order_relaxed) &&
        g_lost_bytes.exchange(false, std::memory_order_relaxed))
        signal_safe_message(
            "[guest-results] ERROR: the file behind direct memory refused a compute "
            "result; the guest now reads wrong bytes there\n");
}
struct Locked {
    Locked() {
        while (!g_lock.lock()) {}
    }
    ~Locked() { unlock(); }
};

// The backing for readers without the lock, whose two system calls a frame asked for 100,000 times.
// Writers hold the lock. An odd `turn_` is a change in progress.
class PublishedBacking {
public:
    void store(const DirectMemoryBacking& now) {
        turn_.fetch_add(1, std::memory_order_acq_rel);
        std::atomic_thread_fence(std::memory_order_release);
        fd_.store(now.fd, std::memory_order_relaxed);
        bytes_.store(now.bytes, std::memory_order_relaxed);
        serial_.store(now.serial, std::memory_order_relaxed);
        first_.store(now.first, std::memory_order_relaxed);
        turn_.fetch_add(1, std::memory_order_release);
    }
    DirectMemoryBacking load() const {
        for (;;) {
            const uint64_t turn = turn_.load(std::memory_order_acquire);
            const DirectMemoryBacking seen{
                fd_.load(std::memory_order_relaxed), bytes_.load(std::memory_order_relaxed),
                serial_.load(std::memory_order_relaxed), first_.load(std::memory_order_relaxed)};
            std::atomic_thread_fence(std::memory_order_acquire);
            if (!(turn & 1) && turn_.load(std::memory_order_relaxed) == turn) return seen;
            std::this_thread::yield();
        }
    }

private:
    std::atomic<uint64_t> turn_{0};
    std::atomic<BackingHandle> fd_{kNoBacking};
    std::atomic<uint64_t> bytes_{0}, serial_{0}, first_{0};
};
PublishedBacking g_published_backing;

bool nothing_hidden() {
    return g_hidden_pages.load(std::memory_order_acquire) == 0;
}
uint64_t page_down(uint64_t value) {
    return value & ~(kPage - 1);
}
uint64_t page_up(uint64_t value) {
    return (value + kPage - 1) & ~(kPage - 1);
}

// Joins neighbouring pages that want the same protection into one system call.
class Protector {
public:
    explicit Protector(State& s) : s_(s) {}
    ~Protector() { flush(); }
    void add(uint64_t addr, uint64_t bytes, int protection) {
        if (bytes_ && addr == addr_ + bytes_ && protection == protection_) {
            bytes_ += bytes;
            return;
        }
        flush();
        addr_ = addr;
        bytes_ = bytes;
        protection_ = protection;
    }
    bool flush() {
        if (!bytes_) return complete_;
        const uint64_t start = signal_safe_now_ns();
        complete_ = protect_pages(addr_, bytes_, protection_) && complete_;
        s_.stats.protect_ns += signal_safe_now_ns() - start;
        ++s_.stats.protect_calls;
        s_.stats.protect_bytes += bytes_;
        bytes_ = 0;
        return complete_;
    }

private:
    State& s_;
    uint64_t addr_ = 0, bytes_ = 0;
    int protection_ = 0;
    bool complete_ = true;
};

// The first alias that ends after `addr`.
Alias* alias_after(State& s, uint64_t addr) {
    return std::partition_point(s.aliases, s.aliases + s.alias_count,
                                [&](const Alias& a) { return a.addr + a.bytes <= addr; });
}
// fn(addr, bytes, phys, alias) for the direct memory in [begin, end), in address order.
template <class Fn>
void for_guest_range(State& s, uint64_t begin, uint64_t end, Fn&& fn) {
    for (Alias* a = alias_after(s, begin); a != s.aliases + s.alias_count && a->addr < end; ++a) {
        const uint64_t lo = std::max(begin, a->addr), hi = std::min(end, a->addr + a->bytes);
        if (lo < hi) fn(lo, hi - lo, a->phys + (lo - a->addr), *a);
    }
}
// Called with every change of `aliases`.
void aliases_changed(State& s) {
    s.by_phys_ready = false;
    s.scans_since_change = 0;
}
void order_by_phys(State& s) {
    for (uint32_t i = 0; i < s.alias_count; ++i) s.by_phys[i] = {s.aliases[i].phys, 0, i};
    std::sort(s.by_phys, s.by_phys + s.alias_count,
              [](const PhysicalOrder& a, const PhysicalOrder& b) { return a.phys < b.phys; });
    uint64_t furthest = 0;
    for (PhysicalOrder* at = s.by_phys; at != s.by_phys + s.alias_count; ++at)
        at->furthest_end = furthest = std::max(furthest, at->phys + s.aliases[at->alias].bytes);
    s.by_phys_ready = true;
}
// The aliases that hold some of [begin, end), in the order of their addresses, written to `out`.
// Returns how many, or UINT32_MAX when only a scan can tell.
template <size_t Most>
uint32_t aliases_of_phys(State& s, uint64_t begin, uint64_t end, std::array<uint32_t, Most>& out) {
    // Sorting costs about as much as this many scans, and a game that loads changes the list often.
    constexpr uint32_t kScansBeforeSorting = 16;
    if (!s.by_phys_ready && (s.alias_count <= Most || ++s.scans_since_change < kScansBeforeSorting))
        return UINT32_MAX;
    if (!s.by_phys_ready) order_by_phys(s);
    uint32_t count = 0;
    for (const PhysicalOrder* at =
             std::partition_point(s.by_phys, s.by_phys + s.alias_count,
                                  [&](const PhysicalOrder& entry) { return entry.phys < end; });
         at != s.by_phys && (at - 1)->furthest_end > begin;) {
        --at;
        if (at->phys + s.aliases[at->alias].bytes <= begin) continue;
        if (count == Most) return UINT32_MAX;
        out[count++] = at->alias;
    }
    std::sort(out.begin(), out.begin() + count);
    return count;
}
// fn(addr, bytes, phys, alias) for every guest view of physical [phys, phys+bytes), in address order.
template <class Fn>
void for_views(State& s, uint64_t phys, uint64_t bytes, Fn&& fn) {
    const auto visit = [&](const Alias& a) {
        const uint64_t lo = std::max(phys, a.phys), hi = std::min(phys + bytes, a.phys + a.bytes);
        if (lo < hi) fn(a.addr + (lo - a.phys), hi - lo, lo, a);
    };
    std::array<uint32_t, 64> found;
    const uint32_t count = aliases_of_phys(s, phys, phys + bytes, found);
    if (count == UINT32_MAX)
        for (uint32_t i = 0; i < s.alias_count; ++i) visit(s.aliases[i]);
    else
        for (uint32_t i = 0; i < count; ++i) visit(s.aliases[found[i]]);
}
Page* page_of(State& s, uint64_t phys) {
    return phys < s.backing_bytes ? &s.pages[phys / kPage] : nullptr;
}

void set_hidden_pages(State& s, uint64_t count) {
    s.hidden_pages = count;
    g_hidden_pages.store(count, std::memory_order_release);
}
void leave_slot(State& s, uint32_t index, uint32_t pages) {
    Slot& slot = s.slots[index];
    slot.live_pages -= pages;
    s.stats.live_bytes -= pages * kPage;
    if (slot.live_pages) return;
    s.stats.held_bytes -= slot.made.owner_bytes;
    s.finished[s.finished_count++] = index;   // the owner is destroyed by its own thread
}

void note_refused_write(State& s, uint64_t bytes) {
    s.stats.refused_writes += bytes;
    g_lost_bytes.store(true, std::memory_order_relaxed);
}

// Give every view of these pages, none of them hidden any more, the protection the guest asked for
// less what the write watch holds back.
void show(State& s, uint64_t phys, uint64_t bytes) {
    Protector protector(s);
    for_views(s, phys, bytes, [&](uint64_t addr, uint64_t size, uint64_t at, const Alias& alias) {
        for (uint64_t done = 0; done < size; done += kPage) {
            const bool read_only = page_of(s, at + done)->read_only;
            protector.add(addr + done, kPage,
                          read_only ? alias.protection & ~kProtWrite : alias.protection);
        }
    });
    protector.flush();
    notify_guest_page_protection_changed();
}

std::atomic<uint64_t> g_copied_home{0};

// Copy the hidden pages in physical [phys, phys+bytes) home and open them; page-aligned. The copy
// goes through the backing file, so every view stays closed until the bytes are there and no other
// thread can see half of it.
void bring_home(State& s, uint64_t phys, uint64_t bytes, GuestResultReader reader) {
    const uint64_t end = std::min(phys + bytes, s.backing_bytes);
    bool any = false;
    while (phys < end) {
        const Page first = *page_of(s, phys);
        if (!first.slot) {
            phys += kPage;
            continue;
        }
        uint64_t next = phys + kPage;
        while (next < end) {
            const Page& page = *page_of(s, next);
            if (page.slot != first.slot || page.copied != first.copied ||
                page.index != first.index + (next - phys) / kPage)
                break;
            next += kPage;
        }
        const Slot& slot = s.slots[first.slot];
        const uint64_t size = next - phys;
        wait_for_gpu_completion(first.copied ? slot.home_ready : slot.made.ready,
                                GpuCompletionReader::Home);
        if (!first.copied &&
            !write_backing(s.backing, phys,
                           slot.made.source + slot.first_page_offset + first.index * kPage, size))
            note_refused_write(s, size);
        for (uint64_t at = phys; at < next; at += kPage) page_of(s, at)->slot = 0;
        if (!first.copied) {
            s.stats.home_bytes[static_cast<size_t>(reader)] += size;
            g_copied_home.fetch_add(size, std::memory_order_relaxed);
        }
        leave_slot(s, first.slot, static_cast<uint32_t>(size / kPage));
        show(s, phys, size);
        // Last: as long as a page is still closed, nothing_hidden() must not say otherwise.
        set_hidden_pages(s, s.hidden_pages - size / kPage);
        any = true;
        phys = next;
    }
    if (any) ++s.stats.home_events[static_cast<size_t>(reader)];
}

// The pages get other contents: forget the results that lived there and open the pages.
void forget(State& s, uint64_t phys, uint64_t bytes) {
    const uint64_t end = std::min(phys + bytes, s.backing_bytes);
    while (phys < end) {
        Page* page = page_of(s, phys);
        if (!page->slot) {
            phys += kPage;
            continue;
        }
        const uint64_t begin = phys;
        for (; phys < end && page_of(s, phys)->slot; phys += kPage) {
            page = page_of(s, phys);
            // A copy that is still under way must not land on what replaces these bytes.
            if (page->copied)
                wait_for_gpu_completion(s.slots[page->slot].home_ready, GpuCompletionReader::Home);
            leave_slot(s, page->slot, 1);
            page->slot = 0;
        }
        s.stats.unread_bytes += phys - begin;
        show(s, begin, phys - begin);
        set_hidden_pages(s, s.hidden_pages - (phys - begin) / kPage);   // last, as in bring_home
    }
}

// Physical [phys, phys+bytes) is about to be replaced: whole pages are forgotten, a page it only
// partly covers goes home first.
void prepare_overwrite(State& s, uint64_t phys, uint64_t bytes) {
    const uint64_t end = phys + bytes, lo = page_up(phys), hi = page_down(end);
    if (phys < lo) bring_home(s, page_down(phys), kPage, GuestResultReader::Neighbour);
    if (hi < end && hi >= page_down(phys)) bring_home(s, hi, kPage, GuestResultReader::Neighbour);
    if (lo < hi) forget(s, lo, hi - lo);
}

// The spans of a guest range that is direct memory from end to end.
bool resolve(State& s, uint64_t addr, uint64_t bytes, Span (&spans)[kMaxSpans], uint32_t& count) {
    uint64_t cursor = addr;
    count = 0;
    bool usable = s.backing >= 0 && s.aliases_complete;
    for_guest_range(s, addr, addr + bytes,
                    [&](uint64_t at, uint64_t size, uint64_t phys, const Alias&) {
                        if (at != cursor || count == kMaxSpans || phys + size > s.backing_bytes)
                            usable = false;
                        if (!usable) return;
                        spans[count++] = {phys, size, at};
                        cursor += size;
                    });
    return usable && cursor == addr + bytes;
}

void bring_range_home(State& s, uint64_t begin, uint64_t end, GuestResultReader reader) {
    for_guest_range(s, begin, end, [&](uint64_t, uint64_t size, uint64_t phys, const Alias&) {
        bring_home(s, page_down(phys), page_up(phys + size) - page_down(phys), reader);
    });
}

void insert_alias(State& s, const Alias& alias) {
    views_changed();
    if (s.alias_count == kMaxAliases) {
        mappings_changed();
        s.aliases_complete = false;   // an unknown view cannot be hidden: stop deferring
        return;
    }
    Alias* at = alias_after(s, alias.addr);
    std::memmove(at + 1, at, static_cast<size_t>(s.aliases + s.alias_count - at) * sizeof *at);
    *at = alias;
    ++s.alias_count;
    aliases_changed(s);
}
// Make `addr` a border between two entries when it lies inside one.
void split_alias(State& s, uint64_t addr) {
    Alias* a = alias_after(s, addr);
    if (a == s.aliases + s.alias_count || a->addr >= addr) return;
    if (s.alias_count == kMaxAliases)   // the upper part will be forgotten, so leave nothing hidden
        bring_home(s, page_down(a->phys), page_up(a->phys + a->bytes) - page_down(a->phys),
                   GuestResultReader::Mapping);
    const uint64_t lower = addr - a->addr;
    const Alias upper{addr, a->bytes - lower, a->phys + lower, a->protection};
    a->bytes = lower;
    aliases_changed(s);
    insert_alias(s, upper);
}
void remove_aliases(State& s, uint64_t begin, uint64_t end) {
    views_changed();
    split_alias(s, begin);
    split_alias(s, end);
    Alias* first = alias_after(s, begin);
    Alias* last = first;
    while (last != s.aliases + s.alias_count && last->addr < end) ++last;
    std::memmove(first, last, static_cast<size_t>(s.aliases + s.alias_count - last) * sizeof *last);
    s.alias_count -= static_cast<uint32_t>(last - first);
    aliases_changed(s);
}

bool in_kernel_now(const State& s, const Span* spans, uint32_t count) {
    if (s.in_kernel_overflow) return true;
    for (uint32_t i = 0; i < s.in_kernel_count; ++i)
        for (uint32_t k = 0; k < count; ++k)
            if (s.in_kernel[i].phys < page_up(spans[k].phys + spans[k].bytes) &&
                page_down(spans[k].phys) < s.in_kernel[i].phys + s.in_kernel[i].bytes)
                return true;
    return false;
}

// Hand the whole pages of `span` to slot `index` and hide those that were open.
bool hide(State& s, const Span& span, uint32_t index, uint64_t first_page,
          const GuestWriteWatchPublication& watch) {
    uint64_t open_begin = 0, open_end = 0;
    uint64_t replaced = 0;
    for (uint64_t done = 0; done < span.bytes; done += kPage) {
        Page* page = page_of(s, span.phys + done);
        if (page->slot) {
            leave_slot(s, page->slot, 1);
            s.stats.unread_bytes += kPage;
            ++replaced;
        } else {
            if (open_begin == open_end) open_begin = span.phys + done;
            open_end = span.phys + done + kPage;
            page->read_only = watch.page_read_only(span.addr + done);
        }
        page->slot = index;
        page->index = static_cast<uint32_t>((span.addr + done - first_page) / kPage) & 0x3fffffffu;
        page->copied = 0;
    }
    set_hidden_pages(s, s.hidden_pages + span.bytes / kPage - replaced);
    views_changed();
    if (open_begin == open_end) return true;
    // Before the pages close, so that whoever finds them closed also finds the generation moved.
    // guest_memory_map.hpp asks for the other order because of remembered answers; these are about
    // what the guest may do, which hiding does not change.
    notify_guest_page_protection_changed();
    // Pages in between may be hidden already; closing them again is harmless and saves calls.
    Protector protector(s);
    for_views(s, open_begin, open_end - open_begin,
              [&](uint64_t addr, uint64_t size, uint64_t, const Alias&) {
                  protector.add(addr, size, 0);
              });
    return protector.flush();
}

bool register_report() {
    diagnostics::register_census("PROSPER_NO_GUEST_RESULT_CENSUS", [] {
        const std::string report = deferred_guest_result_report();
        std::fputs(report.c_str(), stderr);
        return !report.empty();
    });
    return true;
}

void bring_slot_home(State& s, uint32_t index) {
    const Slot& slot = s.slots[index];
    for (uint32_t k = 0; k < slot.span_count && slot.live_pages; ++k)
        bring_home(s, slot.spans[k].phys, slot.spans[k].bytes, GuestResultReader::Mapping);
}
void bring_results_home(State& s) {
    for (uint32_t i = 1; i <= kSlots && s.hidden_pages; ++i)
        if (s.slots[i].live_pages) bring_slot_home(s, i);
}

// Oldest results first, a chunk per lock hold, until the owners fit the budget again.
void enforce_budget(uint64_t newest) {
    for (;;) {
        const Locked locked;
        State& s = state();
        if (s.stats.held_bytes <= s.budget) return;
        const Slot* oldest = nullptr;
        for (uint32_t i = 1; i <= kSlots; ++i)
            if (s.slots[i].live_pages && s.slots[i].version != newest &&
                (!oldest || s.slots[i].version < oldest->version))
                oldest = &s.slots[i];
        if (!oldest) return;
        const auto index = static_cast<uint32_t>(oldest - s.slots);
        uint32_t left = kLargestChunkPages;
        for (uint32_t k = 0; k < oldest->span_count && left; ++k)
            for (uint64_t at = 0; at < oldest->spans[k].bytes && left; at += kPage)
                if (page_of(s, oldest->spans[k].phys + at)->slot == index) {
                    uint64_t run = kPage;
                    while (--left && at + run < oldest->spans[k].bytes &&
                           page_of(s, oldest->spans[k].phys + at + run)->slot == index)
                        run += kPage;
                    bring_home(s, oldest->spans[k].phys + at, run, GuestResultReader::Budget);
                    at += run - kPage;
                }
    }
}

}   // namespace

void deferred_guest_results_set_backing(BackingHandle backing, uint64_t size, uint64_t first) {
    const uint64_t pages = backing != kNoBacking ? size / kPage : 0;
    if (pages > kMaxBackingPages)
        std::fprintf(stderr,
                     "[guest-results] direct memory of %llu pages is larger than the page "
                     "table: every compute result is written back at once\n",
                     static_cast<unsigned long long>(pages));
    const bool usable = pages && pages <= kMaxBackingPages;
    const Locked locked;
    State& s = state();
    // Under one lock hold, so that no result arrives for a backing that is about to go. The owners
    // stay parked: this may be a guest thread, and only the device's own thread may destroy them.
    bring_results_home(s);
    s.backing = usable ? backing : kNoBacking;
    ++s.backing_serial;
    views_changed();
    mappings_changed();
    s.backing_bytes = usable ? pages * kPage : 0;
    s.backing_first = usable ? first : 0;
    g_published_backing.store({s.backing, s.backing_bytes, s.backing_serial, s.backing_first});
}

DirectMemoryBacking direct_memory_backing() {
    return g_published_backing.load();
}

bool guest_range_in_direct_memory(uint64_t addr, uint64_t bytes, uint64_t& phys) {
    if (!kCanHidePages || !addr || !bytes || addr > UINT64_MAX - bytes) return false;
    const Locked locked;
    State& s = state();
    uint64_t cursor = addr;
    bool one_run = s.backing >= 0 && s.aliases_complete;
    for_guest_range(s, addr, addr + bytes,
                    [&](uint64_t at, uint64_t size, uint64_t at_phys, const Alias&) {
                        if (cursor == addr) phys = at_phys;
                        one_run = one_run && at == cursor && at_phys == phys + (at - addr);
                        cursor = at + size;
                    });
    return one_run && cursor == addr + bytes && phys + bytes <= s.backing_bytes;
}

bool add_pending_gpu_write_in_all_views(uint64_t addr, uint64_t bytes, uint64_t number) {
    if (!add_pending_gpu_write(addr, bytes, number)) return false;
    if (!kCanHidePages) return true;
    const Locked locked;
    State& s = state();
    bool all = s.aliases_complete;
    for_guest_range(s, addr, addr + bytes,
                    [&](uint64_t at, uint64_t size, uint64_t phys, const Alias&) {
                        for_views(s, phys, size,
                                  [&](uint64_t view, uint64_t part, uint64_t from, const Alias&) {
                                      if (view == at + (from - phys)) return;   // the one named
                                      all = all && add_pending_gpu_write(view, part, number);
                                  });
                    });
    return all;
}

size_t guest_direct_memory_pieces(uint64_t addr, uint64_t bytes, std::span<DirectMemoryRun> out) {
    if (!kCanHidePages || !addr || !bytes || addr > UINT64_MAX - bytes || out.empty()) return 0;
    const Locked locked;
    State& s = state();
    if (s.backing < 0 || !s.aliases_complete) return 0;
    uint64_t cursor = addr;
    size_t count = 0;
    bool whole = true;
    for_guest_range(s, addr, addr + bytes,
                    [&](uint64_t at, uint64_t size, uint64_t phys, const Alias&) {
                        whole = whole && at == cursor && phys + size <= s.backing_bytes;
                        cursor = at + size;
                        if (!whole) return;
                        DirectMemoryRun* last = count ? &out[count - 1] : nullptr;
                        if (last && last->phys + last->bytes == phys)
                            last->bytes += size;
                        else if (count < out.size())
                            out[count++] = {at, size, phys};
                        else
                            whole = false;
                    });
    return whole && cursor == addr + bytes ? count : 0;
}

std::vector<DirectMemoryRun> direct_memory_runs() {
    std::vector<DirectMemoryRun> runs;
    if (!kCanHidePages) return runs;
    // The fault handler takes this lock too, so nothing allocates while it is held.
    for (size_t needed = 256; needed > runs.size();) {
        runs.assign(needed, {});
        size_t count = 0;
        {
            const Locked locked;
            State& s = state();
            if (s.backing < 0 || !s.aliases_complete) return {};
            for_guest_range(s, 0, UINT64_MAX,
                            [&](uint64_t at, uint64_t size, uint64_t phys, const Alias&) {
                                DirectMemoryRun* last =
                                    count && count <= runs.size() ? &runs[count - 1] : nullptr;
                                if (last && last->addr + last->bytes == at &&
                                    last->phys + last->bytes == phys) {
                                    last->bytes += size;
                                    return;
                                }
                                if (count < runs.size()) runs[count] = {at, size, phys};
                                ++count;
                            });
        }
        needed = count;
        if (count <= runs.size()) runs.resize(count);
    }
    return runs;
}

bool deferred_guest_results_enabled() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
    static const bool disabled = PROSPER_ENV_ON("PROSPER_NO_DEFERRED_GUEST_RESULTS");
    // The census guards the same pages for its own purpose; its answers need the eager writeback.
    return !disabled && !g_stopped.load(std::memory_order_relaxed) &&
           !gpu_result_read_census_enabled() && kCanHidePages && can_hide_pages_now();
}

bool guest_results_may_be_hidden() {
    return !nothing_hidden() || deferred_guest_results_enabled();
}

void deferred_guest_results_map(uint64_t addr, uint64_t bytes, uint64_t phys, int protection) {
    if (!kCanHidePages || !addr || !bytes || addr > UINT64_MAX - bytes || phys > UINT64_MAX - bytes)
        return;
    const Locked locked;
    State& s = state();
    remove_aliases(s, addr, addr + bytes);   // an address that was replaced without an unmap
    // The new view shows the backing as it is, so what is deferred there goes home first.
    bring_home(s, page_down(phys), page_up(phys + bytes) - page_down(phys),
               GuestResultReader::Mapping);
    // A heap that grows page by page stays one entry where its physical memory allows it.
    Alias* const below = alias_after(s, addr - 1);
    if (below != s.aliases + s.alias_count && below->addr + below->bytes == addr &&
        below->phys + below->bytes == phys && below->protection == protection) {
        below->bytes += bytes;
        aliases_changed(s);
        views_changed();
    } else {
        insert_alias(s, {addr, bytes, phys, protection});
    }
    mappings_changed();
}

void deferred_guest_results_unmap(uint64_t addr, uint64_t bytes) {
    if (!kCanHidePages || !addr || !bytes || addr > UINT64_MAX - bytes) return;
    const Locked locked;
    State& s = state();
    // Open the pages even in the view that goes away: the caller may find that it cannot unmap.
    bring_range_home(s, addr, addr + bytes, GuestResultReader::Mapping);
    if (alias_after(s, addr) == s.aliases + s.alias_count ||
        alias_after(s, addr)->addr >= addr + bytes)
        return;   // no direct memory: nobody's picture of it changes
    remove_aliases(s, addr, addr + bytes);
    mappings_changed();
}

void deferred_guest_results_reprotect(uint64_t addr, uint64_t bytes, int protection) {
    if (!kCanHidePages || !addr || !bytes || addr > UINT64_MAX - bytes - kPage) return;
    const uint64_t begin = page_down(addr), end = page_up(addr + bytes);
    const Locked locked;
    State& s = state();
    // Under one lock hold: a result that arrives must see either the old or the new state whole.
    bring_range_home(s, begin, end, GuestResultReader::Mapping);
    split_alias(s, begin);
    split_alias(s, end);
    for (Alias* a = alias_after(s, begin); a != s.aliases + s.alias_count && a->addr < end; ++a)
        a->protection = protection;
}

bool hidden_guest_pages_take_protection(uint64_t addr, uint64_t bytes, bool read_only,
                                        int protection, int& result) {
    if (nothing_hidden()) return false;
    const Locked locked;
    State& s = state();
    Protector protector(s);
    uint64_t cursor = addr;
    for_guest_range(s, addr, addr + bytes,
                    [&](uint64_t at, uint64_t size, uint64_t phys, const Alias&) {
                        if (cursor < at) protector.add(cursor, at - cursor, protection);
                        for (uint64_t done = 0; done < size; done += kPage) {
                            Page* page = page_of(s, phys + done);
                            if (page && page->slot)
                                page->read_only = read_only;
                            else
                                protector.add(at + done, std::min(kPage, size - done), protection);
                        }
                        cursor = at + size;
                    });
    if (cursor < addr + bytes) protector.add(cursor, addr + bytes - cursor, protection);
    result = protector.flush() ? 0 : -1;
    return true;
}

GuestResultReader exchange_guest_result_reader(GuestResultReader reader) {
    const GuestResultReader previous = current_reader();
    set_thread_word(ThreadWord::ResultReader, static_cast<uint64_t>(reader) + 1);
    return previous;
}

bool guest_pages_hide_results(uint64_t addr, uint64_t bytes) {
    if (nothing_hidden() || !addr || !bytes || addr > UINT64_MAX - bytes) return false;
    const Locked locked;
    State& s = state();
    bool hides = false;
    for_guest_range(s, addr, addr + bytes,
                    [&](uint64_t, uint64_t size, uint64_t phys, const Alias&) {
                        const uint64_t end = std::min(phys + size, s.backing_bytes);
                        for (; phys < end && !hides; phys = page_down(phys) + kPage) {
                            const Page* page = page_of(s, phys);
                            hides = page && page->slot && !page->copied;
                        }
                    });
    return hides;
}

namespace {
// Names the copies for physical [here, end), which the guest sees from `addr` on (0: nobody asked).
void plan_pages_home(State& s, uint64_t addr, uint64_t here, uint64_t end,
                     std::span<GuestResultHomeCopy> copies, uint32_t& count) {
    const uint64_t begin = here;
    for (uint64_t next = here; here < end; here = next) {
        next = here + kPage;
        const Page first = *page_of(s, here);
        if (!first.slot || first.copied) continue;
        for (; next < end; next += kPage) {
            const Page& page = *page_of(s, next);
            if (page.slot != first.slot || page.copied ||
                page.index != first.index + (next - here) / kPage)
                break;
        }
        const Slot& slot = s.slots[first.slot];
        if (!slot.made.gpu_handle || count == copies.size()) {
            bring_home(s, here, next - here, GuestResultReader::Compute);
            continue;
        }
        const uint64_t offset = slot.first_page_offset + first.index * kPage;
        copies[count++] = {addr ? addr + (here - begin) : 0, next - here,     slot.made.gpu_handle,
                           slot.made.gpu_offset + offset,    slot.made.owner, here,
                           slot.made.source + offset,        first.slot,      first.index};
    }
}
}   // namespace

uint32_t plan_guest_results_home(const GuestPagesInPlace& range,
                                 std::span<GuestResultHomeCopy> copies) {
    const auto [addr, bytes, written] = range;
    if (nothing_hidden() || !addr || !bytes || addr > UINT64_MAX - bytes) return 0;
    uint32_t count = 0;
    const Locked locked;
    State& s = state();
    for_guest_range(
        s, addr, addr + bytes, [&](uint64_t at, uint64_t size, uint64_t phys, const Alias&) {
            plan_pages_home(s, at, phys, std::min(phys + size, s.backing_bytes), copies, count);
        });
    return count;
}

uint32_t plan_all_guest_results_home(std::span<GuestResultHomeCopy> copies) {
    uint32_t count = 0;
    for (uint32_t i = 1; i <= kSlots && !nothing_hidden(); ++i) {
        const Locked locked;
        State& s = state();
        const Slot& slot = s.slots[i];
        // A page belongs to one slot, so what another slot's span shares with this one is planned once.
        for (uint32_t k = 0; k < slot.span_count && slot.live_pages; ++k) {
            const uint64_t first = slot.spans[k].phys;
            for (uint64_t at = first, end = first + slot.spans[k].bytes; at < end;) {
                uint64_t next = at;
                while (next < end && page_of(s, next)->slot == i) next += kPage;
                if (next != at) plan_pages_home(s, 0, at, next, copies, count);
                at = next + kPage;
            }
        }
    }
    return count;
}

bool promise_guest_results_home(std::span<const GuestPagesInPlace> ranges,
                                std::span<const GuestResultHomeCopy> copies, uint64_t number) {
    if (nothing_hidden()) return copies.empty();
    const Locked locked;
    State& s = state();
    const auto for_pages = [&s](const GuestResultHomeCopy& copy, auto&& fn) {
        for (uint64_t done = 0; done < copy.bytes; done += kPage)
            fn(*page_of(s, copy.phys + done), copy.index + done / kPage);
    };
    bool as_planned = true;
    for (const GuestResultHomeCopy& copy : copies) {
        as_planned = as_planned && s.slots[copy.slot].made.owner == copy.owner;
        for_pages(copy, [&](const Page& page, uint64_t index) {
            as_planned =
                as_planned && page.slot == copy.slot && !page.copied && page.index == index;
        });
    }
    if (!as_planned) return false;
    for (const GuestResultHomeCopy& copy : copies)
        for_pages(copy, [](Page& page, uint64_t) { page.copied = 1; });
    const auto for_hidden = [&](const GuestPagesInPlace& range, auto&& fn) {
        for_guest_range(s, range.addr, range.addr + range.bytes,
                        [&](uint64_t, uint64_t size, uint64_t phys, const Alias&) {
                            const uint64_t end = std::min(phys + size, s.backing_bytes);
                            for (; phys < end; phys += kPage)
                                if (const Page& page = *page_of(s, phys); page.slot) fn(page);
                        });
    };
    for (const GuestPagesInPlace& range : ranges)
        for_hidden(range, [&](const Page& page) { as_planned = as_planned && page.copied; });
    if (!as_planned) {   // a result that was not there yet; the lock is held, so nobody saw this
        for (const GuestResultHomeCopy& copy : copies)
            for_pages(copy, [](Page& page, uint64_t) { page.copied = 0; });
        return false;
    }
    for (const GuestPagesInPlace& range : ranges)
        if (range.written)
            for_hidden(range, [&](const Page& page) { s.slots[page.slot].superseded = true; });
    for (const GuestResultHomeCopy& copy : copies) {
        s.slots[copy.slot].home_ready = number;
        s.stats.home_by_gpu_bytes += copy.bytes;
    }
    return true;
}

void put_guest_results_home(std::span<const GuestResultHomeCopy> copies) {
    // Without the lock: whoever holds it may be waiting for exactly this. The pages are closed and
    // promised, so nobody else moves them.
    const State& s = state();
    for (const GuestResultHomeCopy& copy : copies)
        if (!write_backing(s.backing, copy.phys, copy.source, copy.bytes))
            g_lost_bytes.store(true, std::memory_order_relaxed);
}

uint64_t guest_result_bytes_copied_home() {
    return g_copied_home.load(std::memory_order_relaxed);
}

uint64_t defer_guest_result(const DeferredGuestResult& made) {
    if (!deferred_guest_results_enabled() || !made.source || !made.owner || !made.addr ||
        made.addr > UINT64_MAX - made.bytes - kPage)
        return 0;
    const uint64_t lo = page_up(made.addr), hi = page_down(made.addr + made.bytes);
    if (hi <= lo || (hi - lo) / kPage < kMinimumPages) return 0;
    static const bool registered = register_report();
    (void)registered;
    release_finished_guest_results();
    DeferredGuestResult result = made;   // copied here: the owner's count changes outside the lock
    const GuestWriteWatchPublication watch(made.addr, made.bytes);
    if (!watch) return 0;
    uint64_t version = 0;
    {
        const Locked locked;
        State& s = state();
        Span spans[kMaxSpans];
        uint32_t count = 0;
        bool usable = resolve(s, made.addr, made.bytes, spans, count) && s.free_count &&
                      !in_kernel_now(s, spans, count);
        for (uint32_t k = 0; usable && k < count; ++k)
            usable = !((spans[k].addr ^ spans[k].phys) & (kPage - 1)) &&
                     (k == 0 || !(spans[k].addr & (kPage - 1)));
        if (!usable) {
            ++s.stats.declined;
            return 0;
        }
        const uint32_t index = s.free_slots[--s.free_count];
        Slot& slot = s.slots[index];
        slot.made = std::move(result);
        version = slot.version = s.next_version++;
        slot.first_page_offset = lo - made.addr;
        slot.live_pages = static_cast<uint32_t>((hi - lo) / kPage);
        slot.chunk_pages = kFirstChunkPages;
        slot.span_count = 0;
        slot.home_ready = 0;
        slot.superseded = false;
        s.stats.live_bytes += hi - lo;
        s.stats.held_bytes += made.owner_bytes;
        s.stats.held_peak = std::max(s.stats.held_peak, s.stats.held_bytes);
        ++s.stats.deferred_results;
        s.stats.deferred_bytes += made.bytes;
        bool hidden = true;
        for (uint32_t k = 0; k < count; ++k) {
            const Span& span = spans[k];
            const uint8_t* source = made.source + (span.addr - made.addr);
            const uint64_t from = std::max(span.addr, lo);
            const uint64_t to = std::min(span.addr + span.bytes, hi);
            // The partial pages at the ends hold other bytes too, so they are written now.
            const auto write_edge = [&](uint64_t offset, uint64_t bytes) {
                wait_for_gpu_completion(made.ready, GpuCompletionReader::Home);
                bring_home(s, page_down(span.phys + offset), kPage, GuestResultReader::Neighbour);
                if (!write_backing(s.backing, span.phys + offset, source + offset, bytes))
                    note_refused_write(s, bytes);
            };
            if (span.addr < from) write_edge(0, from - span.addr);
            if (to < span.addr + span.bytes)
                write_edge(to - span.addr, span.addr + span.bytes - to);
            const Span whole{span.phys + (from - span.addr), to - from, from};
            slot.spans[slot.span_count++] = whole;
            hidden = hide(s, whole, index, lo, watch) && hidden;
        }
        if (!hidden)   // some view still shows the old bytes: make them right at once
            for (uint32_t k = 0; k < slot.span_count; ++k)
                bring_home(s, slot.spans[k].phys, slot.spans[k].bytes, GuestResultReader::Mapping);
    }
    enforce_budget(version);
    return version;
}

uint64_t direct_memory_mapping_serial() {
    return g_mapping_serial.load(std::memory_order_acquire);
}

uint64_t guest_view_serial() {
    return g_view_serial.load(std::memory_order_acquire);
}

void bring_guest_bytes_home(uint64_t addr, uint64_t bytes, GuestResultReader reader) {
    await_pending_gpu_writes(addr, bytes);   // what the GPU stores there itself
    if (nothing_hidden() || !addr || !bytes || addr > UINT64_MAX - bytes - kPage) return;
    const Locked locked;
    bring_range_home(state(), page_down(addr), page_up(addr + bytes), reader);
}

GuestBufferInKernel::GuestBufferInKernel(const void* buffer, uint64_t bytes) {
    const uint64_t addr = reinterpret_cast<uintptr_t>(buffer);
    if (!addr || !bytes || addr > UINT64_MAX - bytes - kPage || !guest_results_may_be_hidden())
        return;
    const Locked locked;
    State& s = state();
    if (s.backing < 0) return;
    for_guest_range(s, page_down(addr), page_up(addr + bytes),
                    [&](uint64_t, uint64_t size, uint64_t phys, const Alias&) {
                        const uint64_t begin = page_down(phys),
                                       length = page_up(phys + size) - begin;
                        if (s.in_kernel_count < kMaxInKernel) {
                            s.in_kernel[s.in_kernel_count++] = {this, begin, length};
                        } else if (!overflow_) {
                            overflow_ =
                                true;   // no room to name it: nothing is deferred until this ends
                            ++s.in_kernel_overflow;
                        }
                        registered_ = true;
                        bring_home(s, begin, length, GuestResultReader::HostCall);
                    });
}

GuestBufferInKernel::~GuestBufferInKernel() {
    if (!registered_) return;
    const Locked locked;
    State& s = state();
    for (uint32_t i = 0; i < s.in_kernel_count;)
        if (s.in_kernel[i].scope == this)
            s.in_kernel[i] = s.in_kernel[--s.in_kernel_count];
        else
            ++i;
    if (overflow_) --s.in_kernel_overflow;
}

void bring_guest_physical_home(uint64_t phys, uint64_t bytes, GuestResultReader reader) {
    if (nothing_hidden() || !bytes || phys > UINT64_MAX - bytes - kPage) return;
    const Locked locked;
    bring_home(state(), page_down(phys), page_up(phys + bytes) - page_down(phys), reader);
}

void drop_deferred_guest_physical(uint64_t phys, uint64_t bytes) {
    if (nothing_hidden() || !bytes || phys > UINT64_MAX - bytes - kPage) return;
    const Locked locked;
    prepare_overwrite(state(), phys, bytes);
}

void drop_deferred_guest_bytes(uint64_t addr, uint64_t bytes) {
    if (nothing_hidden() || !addr || !bytes || addr > UINT64_MAX - bytes - kPage) return;
    const Locked locked;
    State& s = state();
    for_guest_range(s, addr, addr + bytes,
                    [&](uint64_t, uint64_t size, uint64_t phys, const Alias&) {
                        prepare_overwrite(s, phys, size);
                    });
}

bool hidden_guest_range_allows(uint64_t addr, uint64_t bytes, bool write) {
    if (nothing_hidden() || !addr || !bytes || addr > UINT64_MAX - bytes) return false;
    const Locked locked;
    State& s = state();
    uint64_t cursor = addr;
    bool allowed = true, any_hidden = false;
    for_guest_range(s, addr, addr + bytes,
                    [&](uint64_t at, uint64_t size, uint64_t phys, const Alias& alias) {
                        if (at != cursor || !(alias.protection & (write ? kProtWrite : kProtRead)))
                            allowed = false;
                        cursor = at + size;
                        for (uint64_t page = page_down(phys); page < phys + size && !any_hidden;
                             page += kPage) {
                            const Page* entry = page_of(s, page);
                            any_hidden = entry && entry->slot;
                        }
                    });
    return allowed && any_hidden && cursor == addr + bytes;
}

bool find_deferred_guest_result(uint64_t addr, uint64_t bytes, GuestResultView& view) {
    view = {};   // before the lock: it may hold the last reference to an owner
    if (nothing_hidden() || !addr || !bytes || addr > UINT64_MAX - bytes) return false;
    const Locked locked;
    State& s = state();
    uint32_t index = 0;
    uint64_t offset = 0;   // of `addr` in the result's source
    uint64_t cursor = addr;
    bool whole = s.backing >= 0;
    struct Edge {
        uint64_t phys, want, bytes;
    } edges[2] = {};   // open pages at the two ends
    uint32_t edge_count = 0;
    for_guest_range(
        s, addr, addr + bytes, [&](uint64_t at, uint64_t size, uint64_t phys, const Alias&) {
            if (at != cursor || phys + size > s.backing_bytes) whole = false;
            cursor = at + size;
            // Most textures asked about have no kept result: their third open page answers.
            for (uint64_t done = 0; done < size && whole;) {
                const uint64_t here = phys + done, want = at + done - addr;
                const uint64_t step = std::min(page_down(here) + kPage - here, size - done);
                const Page* page = page_of(s, here);
                done += step;
                if (!page || !page->slot) {
                    if (edge_count == 2) {
                        whole = false;
                        continue;
                    }
                    edges[edge_count++] = {here, want, step};
                    continue;
                }
                const uint64_t have = s.slots[page->slot].first_page_offset + page->index * kPage +
                                      (here & (kPage - 1));
                if (!index) {
                    index = page->slot;
                    whole = whole && have >= want;
                    offset = have - want;
                } else if (page->slot != index || have != offset + want) {
                    whole = false;
                }
            }
        });
    if (!index) return false;
    const Slot& slot = s.slots[index];
    whole =
        whole && !slot.superseded && cursor == addr + bytes && offset + bytes <= slot.made.bytes;
    for (uint32_t i = 0; whole && i < edge_count; ++i) {
        // Only the result's own partial end pages were ever open; there the guest may have written.
        const uint64_t at = offset + edges[i].want;
        const uint64_t where = slot.made.addr + at;
        wait_for_gpu_completion(slot.made.ready, GpuCompletionReader::KeptResult);
        whole = (where < page_up(slot.made.addr) ||
                 where >= page_down(slot.made.addr + slot.made.bytes)) &&
                backing_equals(s.backing, edges[i].phys, slot.made.source + at, edges[i].bytes);
    }
    if (!whole) {
        ++s.stats.split_lookups;
        return false;
    }
    view.bytes = slot.made.source + offset;
    view.version = slot.version;
    view.gpu_handle = slot.made.gpu_handle;
    view.gpu_offset = slot.made.gpu_offset + offset;
    view.ready = slot.made.ready;
    view.owner = slot.made.owner;
    return true;
}

bool deferred_guest_result_handle_fault(uint64_t addr, bool guest_code) {
    if (nothing_hidden() || !g_lock.lock(kFaultPatienceNs)) return false;
    State& s = state();
    const Alias* alias = alias_after(s, addr);
    bool handled = false;
    if (alias != s.aliases + s.alias_count && alias->addr <= addr) {
        const uint64_t here = page_down(alias->phys + (addr - alias->addr));
        const Page* page = page_of(s, here);
        if (page && page->slot) {
            const uint32_t slot = page->slot;
            const uint64_t chunk = uint64_t{s.slots[slot].chunk_pages} * kPage;
            const uint64_t begin = here & ~(chunk - 1), end = begin + chunk;
            s.slots[slot].chunk_pages = std::min(s.slots[slot].chunk_pages * 2, kLargestChunkPages);
            ++s.stats.faults;
            // Only this result's pages: a neighbour has its own reader.
            uint64_t from = here, to = here + kPage;
            while (from > begin && page_of(s, from - kPage)->slot == slot) from -= kPage;
            while (to < std::min(end, s.backing_bytes) && page_of(s, to)->slot == slot) to += kPage;
            bring_home(s, from, to - from,
                       guest_code ? GuestResultReader::GuestCpu : current_reader());
            handled = true;
        }
    }
    unlock();
    return handled;
}

bool deferred_guest_result_fault_settled(uint64_t addr, bool write) {
    // Asked even when nothing is kept any more: another thread may have opened the page just now.
    // A thread may read one address after every new result and lose the race for the page each time.
    // Only faults that repeat while no page changed its protection say that nobody will open it.
    // One word per thread: a mix of the two in the upper bits, and how often it came back.
    const uint64_t mixed =
        (addr ^ (guest_mapping_generation() * 0x9e3779b97f4a7c15u)) * 0xff51afd7ed558ccdu &
        ~uint64_t{0xff};
    const uint64_t last = thread_word(ThreadWord::SettledFault);
    const uint64_t repeats = (last & ~uint64_t{0xff}) == mixed ? (last & 0xff) + 1 : 0;
    set_thread_word(ThreadWord::SettledFault, mixed | std::min<uint64_t>(repeats, 0xff));
    if (repeats >= 64 || !g_lock.lock(kFaultPatienceNs)) return false;
    State& s = state();
    const Alias* alias = alias_after(s, addr);
    const bool settled = s.stats.deferred_results && alias != s.aliases + s.alias_count &&
                         alias->addr <= addr &&
                         (alias->protection & (write ? kProtWrite : kProtRead)) != 0;
    unlock();
    return settled;
}

void release_finished_guest_results() {
    for (;;) {
        std::shared_ptr<void> owners[16];
        uint32_t count = 0;
        {
            const Locked locked;
            State& s = state();
            while (s.finished_count && count < std::size(owners)) {
                const uint32_t index = s.finished[--s.finished_count];
                owners[count++] = std::move(s.slots[index].made.owner);
                s.free_slots[s.free_count++] = index;
            }
        }
        if (!count) return;
    }
}

void bring_all_guest_results_home() {
    for (uint32_t i = 1; i <= kSlots && !nothing_hidden(); ++i) {
        const Locked locked;
        if (state().slots[i].live_pages) bring_slot_home(state(), i);
    }
    release_finished_guest_results();
}

void deferred_guest_results_stop() {
    g_stopped.store(true, std::memory_order_relaxed);
    bring_all_guest_results_home();
}

void deferred_guest_results_stop_hiding() {
    g_stopped.store(true, std::memory_order_relaxed);
    if (nothing_hidden() || !g_lock.lock(kFaultPatienceNs)) return;
    bring_results_home(state());
    unlock();
}

void note_host_call_refused_guest_memory(const char* where) {
    if (nothing_hidden()) return;
    const uint64_t times = g_refused_calls.fetch_add(1, std::memory_order_relaxed);
    if (times >= 8) return;
    const int error = errno;
    std::fprintf(
        stderr,
        "[guest-results] %s: a host call answered EFAULT while compute results are kept out "
        "of guest memory. If the guest's pointer was good, that call needs a "
        "GuestBufferInKernel (docs/gpu/DEFERRED_GUEST_RESULTS.md)%s\n",
        where, times == 7 ? "; no more of these lines" : "");
    errno = error;
}

void note_eager_guest_writeback(uint64_t bytes) {
    static const bool registered = register_report();
    (void)registered;
    g_eager_results.fetch_add(1, std::memory_order_relaxed);
    g_eager_bytes.fetch_add(bytes, std::memory_order_relaxed);
}

DeferredGuestResultStats deferred_guest_result_stats() {
    const Locked locked;
    DeferredGuestResultStats stats = state().stats;
    stats.eager_results = g_eager_results.load(std::memory_order_relaxed);
    stats.eager_bytes = g_eager_bytes.load(std::memory_order_relaxed);
    stats.refused_calls = g_refused_calls.load(std::memory_order_relaxed);
    return stats;
}

std::string deferred_guest_result_report() {
    constexpr const char* kNames[kReaders] = {"guest-cpu", "other-host", "compute",    "graphics",
                                              "submit",    "host-call",  "host-write", "mapping",
                                              "budget",    "neighbour"};
    constexpr double kMib = 1024.0 * 1024.0;
    const DeferredGuestResultStats stats = deferred_guest_result_stats();
    if (!stats.deferred_results && !stats.eager_results) return {};
    const auto count = [](uint64_t value) { return static_cast<unsigned long long>(value); };
    char line[768];
    std::snprintf(
        line, sizeof line,
        "[guest-results] compute results: written back at once %.1f MiB (%llu), kept on "
        "the GPU side %.1f MiB (%llu, %llu more declined), of which never read %.1f MiB, "
        "still kept %.1f MiB; host memory held for them %.1f MiB at most; copied on demand "
        "(MiB/times):",
        stats.eager_bytes / kMib, count(stats.eager_results), stats.deferred_bytes / kMib,
        count(stats.deferred_results), count(stats.declined), stats.unread_bytes / kMib,
        stats.live_bytes / kMib, stats.held_peak / kMib);
    std::string out = line;
    for (size_t reader = 0; reader < kReaders; ++reader) {
        std::snprintf(line, sizeof line, " %s=%.2f/%llu", kNames[reader],
                      stats.home_bytes[reader] / kMib, count(stats.home_events[reader]));
        out += line;
    }
    std::snprintf(line, sizeof line, " by-gpu=%.2f", stats.home_by_gpu_bytes / kMib);
    out += line;
    std::snprintf(
        line, sizeof line,
        "\n[guest-results] page protection: %llu calls over %.1f MiB took %.1f ms, faults "
        "%llu; lookups that met only part of one result %llu; bytes the backing refused "
        "%llu; host calls that answered EFAULT meanwhile %llu\n",
        count(stats.protect_calls), stats.protect_bytes / kMib, stats.protect_ns / 1e6,
        count(stats.faults), count(stats.split_lookups), count(stats.refused_writes),
        count(stats.refused_calls));
    return out + line;
}

void deferred_guest_results_set_budget_for_test(uint64_t bytes) {
    const Locked locked;
    state().budget = bytes ? bytes : kDefaultBudget;
}

}   // namespace prosper::host
