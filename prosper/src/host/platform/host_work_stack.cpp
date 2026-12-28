#include "host/platform/host_work_stack.hpp"

#include "host/image/exec_image.hpp"

#include <array>
#include <atomic>
#include <cstdio>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#define PROSPER_WORK_STACK_SYMBOL "_prosper_run_on_stack"
#else
#define PROSPER_WORK_STACK_SYMBOL "prosper_run_on_stack"
#endif

extern "C" void prosper_run_on_stack(void* top, void (*run)(void*), void* context,
                                     uintptr_t* guest_sp);

// The frame pointer keeps the caller's stack, so a debugger walks across the switch. The registers a
// call preserves go onto the caller's stack too, and `guest_sp` says where that ends: together they
// are everything a collector looks for on a thread stopped inside the work.
__asm__(".text\n"
        ".p2align 4\n"
        ".globl " PROSPER_WORK_STACK_SYMBOL "\n" PROSPER_WORK_STACK_SYMBOL ":\n"
        "    pushq %rbp\n"
        "    movq %rsp, %rbp\n"
#ifdef _WIN32
        "    pushq %rbx\n    pushq %r12\n    pushq %r13\n    pushq %r14\n    pushq %r15\n"
        "    movq %rsp, (%r9)\n"
        "    movq %rcx, %rsp\n"
        "    movq %r8, %rcx\n"
        "    subq $32, %rsp\n"
        "    call *%rdx\n"
#else
        "    pushq %rbx\n    pushq %r12\n    pushq %r13\n    pushq %r14\n    pushq %r15\n"
        "    movq %rsp, (%rcx)\n"
        "    movq %rdi, %rsp\n"
        "    movq %rdx, %rdi\n"
        "    call *%rsi\n"
#endif
        "    movq %rbp, %rsp\n"
        "    popq %rbp\n"
        "    ret\n");

namespace prosper::host {
namespace {

constexpr size_t kStackBytes = size_t{8} << 20;
constexpr size_t kGuardBytes = size_t{64} << 10;

uintptr_t stack_pointer() {
    return reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
}

// Where each work stack lies and what guest stack pointer its thread left behind (0: not in use).
// A suspend handler looks here for the thread it interrupted, so it takes no lock and no thread
// local: it may run while the thread's locals are the guest's.
struct WorkStackEntry {
    std::atomic<uintptr_t> base{0};
    uintptr_t guest_sp = 0;
};
constexpr size_t kWorkStackEntries = 1024;
std::array<WorkStackEntry, kWorkStackEntries> g_work_stacks;

// One per thread that needed it, unmapped with the thread.
class WorkStack {
public:
    WorkStack() {
        map();
        if (!base_) return;
        for (WorkStackEntry& entry : g_work_stacks) {
            uintptr_t unused = 0;
            if (!entry.base.compare_exchange_strong(unused, reinterpret_cast<uintptr_t>(base_)))
                continue;
            entry_ = &entry;
            return;
        }
        std::fprintf(stderr, "[host-stack] more than %zu threads need a stack of prosper's own\n",
                     kWorkStackEntries);
    }
    ~WorkStack() {
        if (!base_) return;
        if (entry_) entry_->base.store(0);
#ifdef _WIN32
        VirtualFree(base_, 0, MEM_RELEASE);
#else
        munmap(base_, kStackBytes);
#endif
    }
    WorkStack(const WorkStack&) = delete;
    WorkStack& operator=(const WorkStack&) = delete;

    bool holds(uintptr_t sp) const {
        const auto low = reinterpret_cast<uintptr_t>(base_);
        return base_ && sp >= low && sp - low < kStackBytes;
    }
    uint8_t* low() const { return base_ ? base_ + kGuardBytes : nullptr; }
    uint8_t* top() const { return base_ ? base_ + kStackBytes : nullptr; }
    uintptr_t* guest_sp() { return entry_ ? &entry_->guest_sp : &unlisted_guest_sp_; }

private:
    void map() {
#ifdef _WIN32
        base_ = static_cast<uint8_t*>(
            VirtualAlloc(nullptr, kStackBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        DWORD old = 0;
        if (base_) VirtualProtect(base_, kGuardBytes, PAGE_NOACCESS, &old);
#else
        void* mapped =
            mmap(nullptr, kStackBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapped == MAP_FAILED) return;
        base_ = static_cast<uint8_t*>(mapped);
        mprotect(base_, kGuardBytes, PROT_NONE);
#endif
    }
    uint8_t* base_ = nullptr;
    WorkStackEntry* entry_ = nullptr;
    uintptr_t unlisted_guest_sp_ = 0;
};

WorkStack& work_stack() {
    static thread_local WorkStack stack;
    return stack;
}

// Set while work runs there: a thread that never needed the stack is not given one by asking.
thread_local bool t_on_work_stack = false;

void announce(size_t room) {
    static std::atomic<uint32_t> said{0};
    if (said.fetch_add(1, std::memory_order_relaxed) == 0)
        std::fprintf(
            stderr,
            "[host-stack] a guest thread submits with %zu KiB of stack left: graphics work "
            "runs on prosper's own stack\n",
            room >> 10);
}

}   // namespace

size_t guest_stack_room() {
    if (t_on_work_stack) return SIZE_MAX;
    void* base = nullptr;
    size_t size = 0;
    if (!guest_stack_for_current_thread(&base, &size) || !size) return SIZE_MAX;
    const uintptr_t sp = stack_pointer();
    const auto low = reinterpret_cast<uintptr_t>(base);
    return sp >= low && sp - low < size ? sp - low : 0;
}

uint64_t guest_stack_pointer(uint64_t sp) {
    for (const WorkStackEntry& entry : g_work_stacks) {
        const uintptr_t base = entry.base.load(std::memory_order_relaxed);
        if (base && sp >= base && sp - base < kStackBytes) return entry.guest_sp;
    }
    return sp;
}

bool call_on_host_work_stack(void (*run)(void*), void* context) {
    if (t_on_work_stack) return false;
    WorkStack& stack = work_stack();
    if (!stack.top() || stack.holds(stack_pointer())) return false;
    announce(guest_stack_room());
    t_on_work_stack = true;
#ifdef _WIN32
    // Stack probes and exception dispatch check the stack pointer against these.
    auto* tib = reinterpret_cast<NT_TIB*>(NtCurrentTeb());
    void* const old_base = tib->StackBase;
    void* const old_limit = tib->StackLimit;
    tib->StackBase = stack.top();
    tib->StackLimit = stack.low();
    prosper_run_on_stack(stack.top(), run, context, stack.guest_sp());
    tib->StackBase = old_base;
    tib->StackLimit = old_limit;
#else
    prosper_run_on_stack(stack.top(), run, context, stack.guest_sp());
#endif
    t_on_work_stack = false;
    return true;
}

}   // namespace prosper::host
