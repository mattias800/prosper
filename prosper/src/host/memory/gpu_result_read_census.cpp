// gpu_result_read_census.cpp -- see the header for the question and the mechanism.
#include "host/memory/gpu_result_read_census.hpp"

#include "diagnostics/env_cache.hpp"
#include "diagnostics/exit_census.hpp"
#include "host/memory/guest_write_watch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__) && defined(__x86_64__)
#include <cpuid.h>
#include <cstring>
#include <sys/mman.h>
#include <ucontext.h>
#endif

namespace prosper::host {
namespace {

constexpr uint64_t kPage = 0x1000;
constexpr size_t kScopes = static_cast<size_t>(GpuResultReader::kScopeCount);
constexpr size_t kKeys = size_t{1} << kScopes;   // one key per set of scopes that have read a page
constexpr size_t kReaders = static_cast<size_t>(GpuResultReader::kCount);
constexpr size_t kMasks = size_t{1} << kReaders;
constexpr size_t kMaxAliases = 4;
constexpr size_t kMaxSites = 48;

constexpr const char* kReaderNames[kReaders] = {"compute",    "graphics",  "submit",   "guest-cpu",
                                                "other-host", "cpu-write", "neighbour"};
constexpr const char* kKindNames[] = {"buffer", "guest-layout-image", "packed-image"};

struct Page {
    std::array<uint64_t, kMaxAliases> alias{};
    std::array<uint32_t, kMaxAliases> protection{};
    uint8_t aliases = 0;
    uint8_t readers = 0;   // GpuResultReader bits
    uint8_t kind = 0;
    bool live = false;   // a published version whose fate is not charged yet
    bool watched = false;   // the page carries one of our keys
    uint16_t lo = 0, hi = 0;   // written bytes in the page
    uint32_t range = 0;
};

struct Range {
    uint64_t addr = 0, bytes = 0, versions = 0;
    uint8_t kind = 0;
    std::array<uint64_t, kReaders> read_bytes{};
    uint64_t closed_bytes = 0, unread_bytes = 0;
};

struct Site {
    uint64_t rip = 0, faults = 0;
    bool guest = false, write = false;
};

struct Census {
    std::mutex mutex;
    std::unordered_map<uint64_t, Page> by_phys;
    std::unordered_map<uint64_t, uint64_t> phys_by_page;   // guest page -> physical page
    std::vector<Range> ranges;
    std::unordered_map<uint64_t, uint32_t> range_index;
    GpuResultReadTotals totals;
    std::array<Site, kMaxSites> sites{};
    size_t site_count = 0;
    bool self_tested = false;
    uint64_t sites_dropped = 0;
    std::array<int, kKeys> keys{};
    std::vector<GuestDirectPageAlias> scratch;
    std::chrono::steady_clock::time_point last_report{};
};
// Never destroyed: the exit report and a late guest fault may both run after static destruction.
Census& census() {
    static Census* value = new Census;
    return *value;
}

std::atomic<bool> g_enabled{false};
thread_local GpuResultReader t_reader = GpuResultReader::None;

#if defined(__linux__) && defined(__x86_64__)
uint32_t read_rights() {
    uint32_t eax = 0, edx = 0;
    asm volatile(".byte 0x0f,0x01,0xee" : "=a"(eax), "=d"(edx) : "c"(0));
    return eax;
}
void write_rights(uint32_t rights) {
    asm volatile(".byte 0x0f,0x01,0xef" : : "a"(rights), "c"(0), "d"(0) : "memory");
}
bool allocate_keys(std::array<int, kKeys>& keys) {
    for (int& key : keys) {
        key = pkey_alloc(0, PKEY_DISABLE_ACCESS);
        if (key < 0) return false;
    }
    return true;
}
// The kernel saves key rights as state component 9 of the standard-format XSAVE area it puts in the
// signal frame. A clear component bit means the initial value, which grants everything.
uint32_t saved_rights(const void* signal_context) {
    static const uint32_t offset = [] {
        uint32_t a = 0, b = 0, c = 0, d = 0;
        return __get_cpuid_count(0xd, 9, &a, &b, &c, &d) ? b : 0u;
    }();
    const auto* context = static_cast<const ucontext_t*>(signal_context);
    if (!offset || !context || !context->uc_mcontext.fpregs) return 0;
    const auto* area = reinterpret_cast<const uint8_t*>(context->uc_mcontext.fpregs);
    uint64_t components = 0;
    std::memcpy(&components, area + 512, sizeof components);
    if (!(components >> 9 & 1u)) return 0;
    uint32_t rights = 0;
    std::memcpy(&rights, area + offset, sizeof rights);
    return rights;
}
#else
constexpr uint32_t PKEY_DISABLE_ACCESS = 1, PKEY_DISABLE_WRITE = 2;
uint32_t saved_rights(const void*) {
    return 0;
}
uint32_t read_rights() {
    return 0;
}
void write_rights(uint32_t) {}
bool allocate_keys(std::array<int, kKeys>&) {
    return false;
}
#endif

// Rights of a thread in `reader`: it may read a page that its own kind has already read, and may
// write none, so its first read and any store are recorded. Outside every scope: no access.
uint32_t rights_for(const Census& c, uint32_t current, GpuResultReader reader) {
    for (size_t set = 0; set < kKeys; ++set) {
        uint32_t bits = PKEY_DISABLE_ACCESS;
        if (reader == GpuResultReader::Unrecorded)
            bits = 0;
        else if (static_cast<size_t>(reader) < kScopes && (set >> static_cast<size_t>(reader) & 1u))
            bits = PKEY_DISABLE_WRITE;
        const unsigned shift = static_cast<unsigned>(c.keys[set]) * 2;
        current = (current & ~(3u << shift)) | (bits << shift);
    }
    return current;
}

// The inverse of rights_for: which scope a thread with these rights is in.
GpuResultReader scope_of(const Census& c, uint32_t rights) {
    for (size_t reader = 0; reader < kScopes; ++reader) {
        const unsigned shift = static_cast<unsigned>(c.keys[size_t{1} << reader]) * 2;
        if (!(rights >> shift & PKEY_DISABLE_ACCESS)) return static_cast<GpuResultReader>(reader);
    }
    return GpuResultReader::None;
}

void set_key(const Page& page, int key) {
    for (size_t i = 0; i < page.aliases; ++i)
        (void)guest_write_watch_set_page_key(page.alias[i], page.protection[i], key);
}

// Charge a version to the readers seen since it was published.
void close_version(Census& c, Page& page) {
    if (!page.live) return;
    const uint64_t bytes = page.hi - page.lo;
    c.totals.bytes[page.kind][page.readers] += bytes;
    c.totals.open_bytes -= bytes;
    Range& range = c.ranges[page.range];
    range.closed_bytes += bytes;
    if (!page.readers) range.unread_bytes += bytes;
    for (size_t reader = 0; reader < kReaders; ++reader)
        if (page.readers >> reader & 1u) range.read_bytes[reader] += bytes;
    page.live = false;
}

void open_page(Page& page) {
    if (!page.watched) return;
    set_key(page, 0);
    page.watched = false;
}

void note_site(Census& c, uint64_t rip, bool guest, bool write) {
    for (size_t i = 0; i < c.site_count; ++i)
        if (c.sites[i].rip == rip && c.sites[i].write == write) {
            ++c.sites[i].faults;
            return;
        }
    if (c.site_count == kMaxSites) {
        ++c.sites_dropped;
        return;
    }
    c.sites[c.site_count++] = {rip, 1, guest, write};
}

bool enable() {
    Census& c = census();
    std::lock_guard lock(c.mutex);
    if (g_enabled.load(std::memory_order_relaxed)) return true;
    if (!allocate_keys(c.keys)) {
        std::fprintf(stderr,
                     "[gpu-result-reads] NOT ARMED: this host has no %zu free memory "
                     "protection keys; the census reports nothing\n",
                     kKeys);
        return false;
    }
    g_enabled.store(true, std::memory_order_release);
    return true;
}

std::string format_report(Census& c);

// One read that must be seen, made outside prosper's own accounting.
void self_test(uint64_t addr) {
    const uint64_t before = gpu_result_read_census_totals().host_faults;
    uint8_t value = 0;
    std::thread([&] {
        const GpuResultReaderScope outside(GpuResultReader::None);   // drop the inherited rights
        value = *reinterpret_cast<const volatile uint8_t*>(static_cast<uintptr_t>(addr));
    }).join();
    const uint64_t after = gpu_result_read_census_totals().host_faults;
    std::fprintf(stderr,
                 "[gpu-result-reads] self-test: a read of the first result from a thread "
                 "without a scope was %s (value 0x%02x)\n",
                 after > before ? "recorded" : "NOT RECORDED -- the census is blind", value);
}

}   // namespace

bool gpu_result_read_census_enabled() {
    static const bool requested = [] {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
        const char* value = PROSPER_ENV_VALUE("PROSPER_GPU_RESULT_READ_CENSUS");
        if (!value || !*value || *value == '0' || !enable()) return false;
        diagnostics::register_census(nullptr, [] {
            std::fputs(gpu_result_read_census_report().c_str(), stderr);
            return true;
        });
        std::fprintf(stderr, "[gpu-result-reads] armed\n");
        return true;
    }();
    return requested || g_enabled.load(std::memory_order_relaxed);
}

bool gpu_result_read_census_enable_for_test() {
    return enable();
}

void GpuResultReaderScope::enter(GpuResultReader reader) {
    active_ = true;
    previous_ = t_reader;
    previous_rights_ = read_rights();
    t_reader = reader;
    write_rights(rights_for(census(), previous_rights_, reader));
}

void GpuResultReaderScope::leave() {
    write_rights(previous_rights_);
    t_reader = previous_;
}

void gpu_result_read_census_publish(uint64_t addr, uint64_t bytes, GpuResultKind kind) {
    if (!bytes || !gpu_result_read_census_enabled()) return;
    Census& c = census();
    bool first = false;
    std::string periodic;
    {
        std::lock_guard lock(c.mutex);
        const size_t k = static_cast<size_t>(kind);
        if (!guest_write_watch_collect_page_aliases(addr, bytes, c.scratch)) {
            c.totals.untracked_bytes += bytes;
            return;
        }
        first = !c.self_tested && t_reader == GpuResultReader::Unrecorded;
        c.self_tested |= first;
        c.totals.published_bytes[k] += bytes;
        ++c.totals.publications[k];
        const uint64_t identity = addr * 0x9e3779b97f4a7c15ull ^ bytes * 4 ^ k;
        const auto [index, inserted] =
            c.range_index.try_emplace(identity, static_cast<uint32_t>(c.ranges.size()));
        if (inserted) c.ranges.push_back({addr, bytes, 0, static_cast<uint8_t>(k), {}, 0, 0});
        ++c.ranges[index->second].versions;
        // Entries of one physical page are not adjacent, so start every page first, then add aliases.
        for (const GuestDirectPageAlias& entry : c.scratch) {
            if (entry.alias != entry.page) continue;
            Page& page = c.by_phys[entry.phys];
            close_version(c, page);
            page.aliases = 0;
            page.readers = 0;
            page.kind = static_cast<uint8_t>(k);
            page.range = index->second;
            page.lo = static_cast<uint16_t>(entry.page < addr ? addr - entry.page : 0);
            page.hi = static_cast<uint16_t>(std::min(kPage, addr + bytes - entry.page));
            page.live = true;
            c.totals.open_bytes += page.hi - page.lo;
        }
        for (const GuestDirectPageAlias& entry : c.scratch) {
            Page& page = c.by_phys[entry.phys];
            c.phys_by_page[entry.alias & ~(kPage - 1)] = entry.phys;
            const auto end = page.alias.begin() + page.aliases;
            if (std::find(page.alias.begin(), end, entry.alias) != end) continue;
            if (page.aliases == kMaxAliases) continue;
            page.alias[page.aliases] = entry.alias;
            page.protection[page.aliases++] = entry.protection;
        }
        for (const GuestDirectPageAlias& entry : c.scratch) {
            if (entry.alias != entry.page) continue;
            Page& page = c.by_phys[entry.phys];
            set_key(page, c.keys[0]);
            page.watched = true;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - c.last_report > std::chrono::seconds(20)) {
            c.last_report = now;
            periodic = format_report(c);
        }
    }
    if (!periodic.empty()) std::fputs(periodic.c_str(), stderr);
    if (first) self_test(addr);
}

bool gpu_result_read_census_handle_fault(uint64_t addr, uint64_t rip, bool write, bool guest_code,
                                         const void* signal_context) {
    if (!g_enabled.load(std::memory_order_acquire)) return false;
    Census& c = census();
    std::lock_guard lock(c.mutex);
    const auto physical = c.phys_by_page.find(addr & ~(kPage - 1));
    if (physical == c.phys_by_page.end()) return false;
    Page& page = c.by_phys[physical->second];
    // Another thread opened the page between this fault and the lock: retry the access. A page that
    // is open but still faults is an alias we do not own; give it back to the ordinary handler.
    if (!page.watched)
        return guest_write_watch_set_page_key(addr & ~(kPage - 1), page.protection[0], 0);
    const GpuResultReader scope = scope_of(c, saved_rights(signal_context));
    const bool scoped = static_cast<size_t>(scope) < kScopes && !guest_code;
    const uint64_t offset = addr & (kPage - 1);
    const bool inside = offset >= page.lo && offset < page.hi;
    if (scoped)
        ++c.totals.scope_faults;
    else if (guest_code)
        ++c.totals.guest_faults;
    else
        ++c.totals.host_faults;
    if (scoped && !write) {
        // A copy that starts before the written bytes still reaches them, so the submit thread's
        // reads are charged by page. Only its own kind gains access; guest code keeps faulting.
        page.readers |= static_cast<uint8_t>(1u << static_cast<size_t>(scope));
        set_key(page, c.keys[page.readers & (kKeys - 1)]);
        return true;
    }
    if (!scoped) note_site(c, rip, guest_code, write);
    // A store by the submit thread is another GPU-side write: it only ends the version. Every other
    // access hands the page to the CPU, and what follows is not observed.
    if (!scoped) {
        const GpuResultReader reader = !inside      ? GpuResultReader::Neighbour
                                       : write      ? GpuResultReader::CpuWrite
                                       : guest_code ? GpuResultReader::GuestCpu
                                                    : GpuResultReader::OtherHost;
        page.readers |= static_cast<uint8_t>(1u << static_cast<size_t>(reader));
    }
    close_version(c, page);
    open_page(page);
    return true;
}

namespace {
template <class Fn>
void for_live_pages(uint64_t addr, uint64_t bytes, Fn&& fn) {
    if (!bytes || !g_enabled.load(std::memory_order_acquire) ||
        t_reader == GpuResultReader::Unrecorded)
        return;
    Census& c = census();
    std::lock_guard lock(c.mutex);
    for (uint64_t page = addr & ~(kPage - 1); page < addr + bytes; page += kPage) {
        const auto physical = c.phys_by_page.find(page);
        if (physical == c.phys_by_page.end()) continue;
        fn(c, c.by_phys[physical->second]);
    }
}
}   // namespace

void gpu_result_read_census_note_host_read(uint64_t addr, uint64_t bytes) {
    const size_t reader = static_cast<size_t>(t_reader) < kScopes
                              ? static_cast<size_t>(t_reader)
                              : static_cast<size_t>(GpuResultReader::OtherHost);
    for_live_pages(addr, bytes, [&](Census& c, Page& page) {
        if (!page.live) return;
        page.readers |= static_cast<uint8_t>(1u << reader);
        if (page.watched && reader < kScopes) set_key(page, c.keys[page.readers & (kKeys - 1)]);
    });
}

void gpu_result_read_census_note_host_write(uint64_t addr, uint64_t bytes) {
    for_live_pages(addr, bytes, [](Census& c, Page& page) {
        close_version(c, page);
        open_page(page);
    });
}

GpuResultReadTotals gpu_result_read_census_totals() {
    Census& c = census();
    std::lock_guard lock(c.mutex);
    return c.totals;
}

namespace {
void append(std::string& out, const char* format, auto... values) {
    char line[512];
    const int n = std::snprintf(line, sizeof line, format, values...);
    if (n > 0) out.append(line, std::min<size_t>(static_cast<size_t>(n), sizeof line - 1));
}

std::string format_report(Census& c) {
    constexpr double kMib = 1024.0 * 1024.0;
    std::string out;
    append(out,
           "[gpu-result-reads] TOTAL published buffer=%.1fMiB/%llu guest-layout-image=%.1fMiB/%llu "
           "packed-image=%.1fMiB/%llu untracked=%.1fMiB still-open=%.1fMiB faults guest=%llu "
           "other-host=%llu submit=%llu\n",
           c.totals.published_bytes[0] / kMib, (unsigned long long)c.totals.publications[0],
           c.totals.published_bytes[1] / kMib, (unsigned long long)c.totals.publications[1],
           c.totals.published_bytes[2] / kMib, (unsigned long long)c.totals.publications[2],
           c.totals.untracked_bytes / kMib, c.totals.open_bytes / kMib,
           (unsigned long long)c.totals.guest_faults, (unsigned long long)c.totals.host_faults,
           (unsigned long long)c.totals.scope_faults);
    for (size_t kind = 0; kind < c.totals.bytes.size(); ++kind) {
        uint64_t closed = 0;
        for (uint64_t bytes : c.totals.bytes[kind]) closed += bytes;
        append(out,
               "[gpu-result-reads] %s closed=%.1fMiB by exact reader set (MiB):", kKindNames[kind],
               closed / kMib);
        for (size_t mask = 0; mask < kMasks; ++mask) {
            if (!c.totals.bytes[kind][mask] && mask) continue;
            std::string name;
            for (size_t reader = 0; reader < kReaders; ++reader)
                if (mask >> reader & 1u)
                    name += (name.empty() ? "" : "+") + std::string(kReaderNames[reader]);
            append(out, " %s=%.2f", mask ? name.c_str() : "nobody",
                   c.totals.bytes[kind][mask] / kMib);
        }
        out += '\n';
    }
    std::vector<const Range*> order;
    order.reserve(c.ranges.size());
    for (const Range& range : c.ranges) order.push_back(&range);
    const size_t shown = std::min<size_t>(order.size(), 24);
    std::partial_sort(
        order.begin(), order.begin() + static_cast<ptrdiff_t>(shown), order.end(),
        [](const Range* a, const Range* b) { return a->closed_bytes > b->closed_bytes; });
    for (size_t i = 0; i < shown; ++i) {
        const Range& r = *order[i];
        append(out,
               "[gpu-result-reads] range #%zu/%zu %s addr=0x%llx bytes=%llu versions=%llu "
               "closed=%.1fMiB nobody=%.1f",
               i + 1, order.size(), kKindNames[r.kind], (unsigned long long)r.addr,
               (unsigned long long)r.bytes, (unsigned long long)r.versions, r.closed_bytes / kMib,
               r.unread_bytes / kMib);
        for (size_t reader = 0; reader < kReaders; ++reader)
            append(out, " %s=%.1f", kReaderNames[reader], r.read_bytes[reader] / kMib);
        out += '\n';
    }
    for (size_t i = 0; i < c.site_count; ++i)
        append(out, "[gpu-result-reads] site rip=0x%llx %s %s faults=%llu\n",
               (unsigned long long)c.sites[i].rip, c.sites[i].guest ? "guest" : "host",
               c.sites[i].write ? "write" : "read", (unsigned long long)c.sites[i].faults);
    if (c.sites_dropped)
        append(out, "[gpu-result-reads] %llu further site faults not listed\n",
               (unsigned long long)c.sites_dropped);
    return out;
}
}   // namespace

std::string gpu_result_read_census_report() {
    Census& c = census();
    std::lock_guard lock(c.mutex);
    return format_report(c);
}

void gpu_result_read_census_reset_for_test() {
    Census& c = census();
    std::lock_guard lock(c.mutex);
    for (auto& [phys, page] : c.by_phys) open_page(page);
    c.by_phys.clear();
    c.phys_by_page.clear();
    c.ranges.clear();
    c.range_index.clear();
    c.totals = {};
    c.site_count = 0;
    c.sites_dropped = 0;
}

}   // namespace prosper::host
