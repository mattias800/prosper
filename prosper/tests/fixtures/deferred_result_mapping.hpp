#pragma once
// Direct memory with two guest views and the page-fault path the emulator uses, for tests of results
// that stay with the GPU (host/memory/deferred_guest_result.hpp). Linux and Windows.
#if defined(__linux__)
#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/guest_write_watch.hpp"

#include <csignal>
#include <cstdint>
#include <fcntl.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace prosper::test {

// True while the fault path runs on this thread; a test may count what happens there.
inline thread_local bool in_fault_handler = false;

// The emulator's answer to a fault on guest memory, for as long as this lives.
class GuestFaultHandler {
public:
    GuestFaultHandler() {
        static char stack[256 * 1024];
        stack_t alternate{};
        alternate.ss_sp = stack;
        alternate.ss_size = sizeof stack;
        struct sigaction action{};
        action.sa_sigaction = on_fault;
        action.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
        ok_ = sigaltstack(&alternate, nullptr) == 0 && sigaction(SIGSEGV, &action, &previous_) == 0;
        host::guest_write_watch_set_fault_onstack(true);
    }
    ~GuestFaultHandler() { sigaction(SIGSEGV, &previous_, nullptr); }
    GuestFaultHandler(const GuestFaultHandler&) = delete;
    GuestFaultHandler& operator=(const GuestFaultHandler&) = delete;
    bool ok() const { return ok_; }

private:
    static void on_fault(int, siginfo_t* info, void* context) {
        in_fault_handler = true;
        const bool owned = owns(info, context);
        in_fault_handler = false;
        if (!owned)
            _exit(3);   // a real fault: fail the test instead of looping (77 would mean "skipped")
    }
    static bool owns(siginfo_t* info, void* context) {
        const auto* uc = static_cast<ucontext_t*>(context);
        const bool write = uc->uc_mcontext.gregs[REG_ERR] & 2;
        const uint64_t addr = reinterpret_cast<uint64_t>(info->si_addr);
        return host::deferred_guest_result_handle_fault(addr, /*guest_code=*/true) ||
               (write && host::guest_write_watch_handle_fault(addr)) ||
               host::deferred_guest_result_fault_settled(addr, write);
    }

    bool ok_ = false;
    struct sigaction previous_{};
};

// What a page really allows, asked of the kernel; a system call does not run the fault path.
inline bool page_readable(const uint8_t* at) {
    int fds[2];
    if (pipe(fds) != 0) return false;
    const bool ok = write(fds[1], at, 1) == 1;
    close(fds[0]);
    close(fds[1]);
    return ok;
}
inline bool page_writable(uint8_t* at) {
    int fds[2];
    if (pipe(fds) != 0) return false;
    const uint8_t same = *const_cast<const volatile uint8_t*>(at);
    const bool ok = write(fds[1], &same, 1) == 1 && read(fds[0], at, 1) == 1;
    close(fds[0]);
    close(fds[1]);
    return ok;
}

class DeferredResultMapping {
public:
    static constexpr uint64_t kPhys = 0x100000, kGuestPage = 0x4000;   // the console's page

    explicit DeferredResultMapping(uint64_t size) : size_(size) {
        fd_ = memfd_create("results", MFD_ALLOW_SEALING);
        ok_ = faults_.ok() && fd_ >= 0 && ftruncate(fd_, static_cast<off_t>(kPhys + size)) == 0;
        host::deferred_guest_results_set_backing(fd_, kPhys + size);
        for (uint8_t*& view : view_) view = map();
    }
    ~DeferredResultMapping() {
        host::bring_all_guest_results_home();
        for (uint8_t* view : view_) unmap(view);
        host::deferred_guest_results_set_backing(-1, 0);
        close(fd_);
    }
    DeferredResultMapping(const DeferredResultMapping&) = delete;
    DeferredResultMapping& operator=(const DeferredResultMapping&) = delete;

    bool ok() const { return ok_ && view_[0] && view_[1]; }
    uint8_t* view(int i) const { return view_[i]; }
    void unmap_view(int i) { unmap(std::exchange(view_[i], nullptr)); }
    uint8_t* map() {
        return map([](uint64_t page) { return page; });
    }
    // A view that shows the 16 KiB pages of the memory in another order.
    template <typename Order>
    uint8_t* map(Order&& shown_at) {
        const uint64_t pages = size_ / kGuestPage;
        void* room =
            mmap(nullptr, size_ + kGuestPage, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (room == MAP_FAILED) return nullptr;
        const uint64_t skew =
            (kGuestPage - reinterpret_cast<uint64_t>(room) % kGuestPage) % kGuestPage;
        uint8_t* view = static_cast<uint8_t*>(room) + skew;
        // One mapping for each run of pages.
        for (uint64_t first = 0, past = 0; first * kGuestPage < size_; first = past) {
            const uint64_t phys = kPhys + shown_at(first) * kGuestPage;
            for (past = first + 1; past < pages && shown_at(past) == shown_at(past - 1) + 1;)
                ++past;
            uint8_t* at = view + first * kGuestPage;
            const uint64_t bytes = (past < pages ? past * kGuestPage : size_) - first * kGuestPage;
            if (mmap(at, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd_,
                     static_cast<off_t>(phys)) == MAP_FAILED)
                return nullptr;
            host::deferred_guest_results_map(reinterpret_cast<uint64_t>(at), bytes, phys, 3);
            host::guest_write_watch_notify_direct_mapping_added(reinterpret_cast<uint64_t>(at),
                                                                bytes, phys, 3);
        }
        return view;
    }
    // Lets the 16 KiB guest page at `at` show page `shown` of the memory from now on.
    bool remap(uint8_t* at, uint64_t shown) const {
        const auto addr = reinterpret_cast<uint64_t>(at);
        const uint64_t phys = kPhys + shown * kGuestPage;
        host::guest_write_watch_notify_direct_mapping_removed(addr, kGuestPage);
        if (mmap(at, kGuestPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd_,
                 static_cast<off_t>(phys)) == MAP_FAILED)
            return false;
        host::deferred_guest_results_map(addr, kGuestPage, phys, 3);
        host::guest_write_watch_notify_direct_mapping_added(addr, kGuestPage, phys, 3);
        return true;
    }
    void unmap(uint8_t* view) const {
        if (!view) return;
        host::guest_write_watch_notify_direct_mapping_removed(reinterpret_cast<uint64_t>(view),
                                                              size_);
        munmap(view, size_);
    }
    // The byte the guest would read if nothing had been brought home.
    uint8_t backing(uint64_t offset) const {
        uint8_t value = 0;
        return pread(fd_, &value, 1, static_cast<off_t>(kPhys + offset)) == 1 ? value : 0;
    }
    // Replaces bytes behind every view, as a hole punched into the backing does.
    bool overwrite_backing(uint64_t offset, uint64_t bytes, uint8_t value) const {
        const std::vector<uint8_t> source(bytes, value);
        return pwrite(fd_, source.data(), bytes, static_cast<off_t>(kPhys + offset)) ==
               static_cast<ssize_t>(bytes);
    }
    void unmap_pages(uint8_t* view) const { unmap(view); }
    // Takes the first `bytes` of a view away; the announcement comes first.
    static void unmap_start(uint8_t* view, uint64_t bytes) { munmap(view, bytes); }
    // Other memory, all zero, at an address inside a view. The view is not told.
    static bool replace(uint8_t* at, uint64_t bytes) {
        return mmap(at, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS | MAP_FIXED, -1,
                    0) != MAP_FAILED;
    }
    // From here on the backing file refuses every write, as a machine out of memory would.
    bool refuse_backing_writes() const { return fcntl(fd_, F_ADD_SEALS, F_SEAL_FUTURE_WRITE) == 0; }

private:
    GuestFaultHandler faults_;   // first in, last out: the views may fault until they are gone
    uint64_t size_;
    int fd_ = -1;
    bool ok_ = false;
    uint8_t* view_[2] = {};
};

}   // namespace prosper::test
#elif defined(_WIN32)
#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "host/platform/hidden_pages.hpp"
#include "host/platform/off_stack_faults.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace prosper::test {

inline thread_local bool in_fault_handler = false;

class GuestFaultHandler {
public:
    GuestFaultHandler() : ok_(host::start_off_stack_faults(on_fault)) {
        host::guest_write_watch_set_fault_onstack(ok_);
    }
    GuestFaultHandler(const GuestFaultHandler&) = delete;
    GuestFaultHandler& operator=(const GuestFaultHandler&) = delete;
    bool ok() const { return ok_; }

private:
    static bool on_fault(const host::OffStackFault& fault) {
        in_fault_handler = true;
        const bool owned =
            host::deferred_guest_result_handle_fault(fault.address, /*guest_code=*/true) ||
            (fault.write && host::guest_write_watch_handle_fault(fault.address)) ||
            host::deferred_guest_result_fault_settled(fault.address, fault.write);
        in_fault_handler = false;
        return owned;
    }
    bool ok_ = false;
};

inline DWORD page_protection(const uint8_t* at) {
    MEMORY_BASIC_INFORMATION info{};
    return VirtualQuery(at, &info, sizeof info) && info.State == MEM_COMMIT ? info.Protect : 0;
}
inline bool page_readable(const uint8_t* at) {
    return page_protection(at) & (PAGE_READONLY | PAGE_READWRITE);
}
inline bool page_writable(uint8_t* at) {
    (void)*const_cast<const volatile uint8_t*>(at);   // as on Linux: opens a hidden page
    return page_protection(at) & PAGE_READWRITE;
}

class DeferredResultMapping {
public:
    // Views can begin at every 64 KiB only, so that is what stands for a guest page here.
    static constexpr uint64_t kPhys = 0x100000, kGuestPage = 0x10000;

    explicit DeferredResultMapping(uint64_t size) : size_(size) {
        section_ = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
                                      static_cast<DWORD>(kPhys + size), nullptr);
        all_ = static_cast<uint8_t*>(host::map_section_out_of_the_way(section_, kPhys + size));
        host::deferred_guest_results_set_backing(
            static_cast<host::BackingHandle>(reinterpret_cast<uintptr_t>(all_)), kPhys + size,
            kPhys);   // as in a game, where direct memory begins later than the section
        for (uint8_t*& view : view_) view = map();
    }
    ~DeferredResultMapping() {
        host::bring_all_guest_results_home();
        for (uint8_t* view : view_) unmap(view);
        host::deferred_guest_results_set_backing(host::kNoBacking, 0);
        if (all_) UnmapViewOfFile(all_);
        CloseHandle(section_);
    }
    DeferredResultMapping(const DeferredResultMapping&) = delete;
    DeferredResultMapping& operator=(const DeferredResultMapping&) = delete;

    bool ok() const { return faults_.ok() && all_ && view_[0] && view_[1]; }
    uint8_t* view(int i) const { return view_[i]; }
    void unmap_view(int i) { unmap(std::exchange(view_[i], nullptr)); }
    uint8_t* map() {
        // In two halves side by side, so that `replace` can change the second.
        for (int tries = 0; tries < 16; ++tries) {
            void* const place = VirtualAlloc(nullptr, kGap + size_, MEM_RESERVE, PAGE_NOACCESS);
            VirtualFree(place, 0, MEM_RELEASE);
            auto* const view = static_cast<uint8_t*>(place) + kGap;   // never beside another view
            if (!map_half(view, 0)) continue;
            if (!map_half(view, size_ / 2)) {
                UnmapViewOfFile(view);
                continue;
            }
            host::deferred_guest_results_map(reinterpret_cast<uint64_t>(view), size_, kPhys, 3);
            host::guest_write_watch_notify_direct_mapping_added(reinterpret_cast<uint64_t>(view),
                                                                size_, kPhys, 3);
            return view;
        }
        return nullptr;
    }
    // A view that shows the pages of the memory in another order.
    template <typename Order>
    uint8_t* map(Order&& shown_at) {
        for (int tries = 0; tries < 16; ++tries) {
            void* const place = VirtualAlloc(nullptr, kGap + size_, MEM_RESERVE, PAGE_NOACCESS);
            VirtualFree(place, 0, MEM_RELEASE);
            auto* const view = static_cast<uint8_t*>(place) + kGap;
            uint64_t page = 0;
            while (page < size_ / kGuestPage && map_page(view + page * kGuestPage, shown_at(page)))
                ++page;
            if (page == size_ / kGuestPage) return view;
            while (page--) unmap_page(view + page * kGuestPage);
        }
        return nullptr;
    }
    // Lets the page at `at`, in a view made that way, show page `shown` of the memory from now on.
    bool remap(uint8_t* at, uint64_t shown) const {
        unmap_page(at);
        return map_page(at, shown);
    }
    void unmap_pages(uint8_t* view) const {
        for (uint64_t page = 0; page < size_ / kGuestPage; ++page)
            unmap_page(view + page * kGuestPage);
    }
    void unmap(uint8_t* view) const {
        if (!view) return;
        host::guest_write_watch_notify_direct_mapping_removed(reinterpret_cast<uint64_t>(view),
                                                              size_);
        UnmapViewOfFile(view);
        if (!UnmapViewOfFile(view + size_ / 2)) VirtualFree(view + size_ / 2, 0, MEM_RELEASE);
    }
    uint8_t backing(uint64_t offset) const { return all_[kPhys + offset]; }
    bool overwrite_backing(uint64_t offset, uint64_t bytes, uint8_t value) const {
        std::fill_n(all_ + kPhys + offset, bytes, value);
        return true;
    }
    static void unmap_start(uint8_t* view, uint64_t) { UnmapViewOfFile(view); }
    static bool replace(uint8_t* at, uint64_t bytes) {
        return UnmapViewOfFile(at) &&
               VirtualAlloc(at, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    }
    bool refuse_backing_writes() const { return false; }

private:
    static constexpr uint64_t kGap = 0x10000;
    bool map_page(uint8_t* at, uint64_t shown) const {
        const uint64_t phys = kPhys + shown * kGuestPage;
        if (!MapViewOfFileEx(section_, FILE_MAP_ALL_ACCESS, 0, static_cast<DWORD>(phys), kGuestPage,
                             at))
            return false;
        const auto addr = reinterpret_cast<uint64_t>(at);
        host::deferred_guest_results_map(addr, kGuestPage, phys, 3);
        host::guest_write_watch_notify_direct_mapping_added(addr, kGuestPage, phys, 3);
        return true;
    }
    static void unmap_page(uint8_t* at) {
        host::guest_write_watch_notify_direct_mapping_removed(reinterpret_cast<uint64_t>(at),
                                                              kGuestPage);
        UnmapViewOfFile(at);
    }
    bool map_half(uint8_t* view, uint64_t offset) const {
        return MapViewOfFileEx(section_, FILE_MAP_ALL_ACCESS, 0, static_cast<DWORD>(kPhys + offset),
                               size_ / 2, view + offset);
    }

    GuestFaultHandler faults_;
    uint64_t size_;
    HANDLE section_ = nullptr;
    uint8_t* all_ = nullptr;
    uint8_t* view_[2] = {};
};

}   // namespace prosper::test
#endif
