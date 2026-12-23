#pragma once
// Direct memory with two guest views and the page-fault path the emulator uses, for tests of results
// that stay with the GPU (host/memory/deferred_guest_result.hpp). Linux only.
#if defined(__linux__)
#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/guest_write_watch.hpp"

#include <csignal>
#include <cstdint>
#include <fcntl.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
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

class DeferredResultMapping {
public:
    static constexpr uint64_t kPhys = 0x100000;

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
    uint8_t* map() {
        void* view = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, kPhys);
        if (view == MAP_FAILED) return nullptr;
        host::deferred_guest_results_map(reinterpret_cast<uint64_t>(view), size_, kPhys, 3);
        host::guest_write_watch_notify_direct_mapping_added(reinterpret_cast<uint64_t>(view), size_,
                                                            kPhys, 3);
        return static_cast<uint8_t*>(view);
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
#endif
