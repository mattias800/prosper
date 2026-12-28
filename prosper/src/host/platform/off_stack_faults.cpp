// The half of off_stack_faults.hpp that lives in this process.
#include "host/platform/off_stack_faults.hpp"

#if defined(_WIN32)

#include "diagnostics/env_cache.hpp"
#include "diagnostics/exit_census.hpp"
#include "host/platform/hidden_pages.hpp"
#include "host/platform/off_stack_fault_protocol.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <atomic>
#include <cerrno>
#include <cpuid.h>
#include <cstdio>
#include <new>
#include <string>

namespace prosper::host {
namespace {

using namespace off_stack_fault;

constexpr uint32_t kExtendedStateBytes = 12288;   // what the thunk reserves
Shared* g_shared = nullptr;
OffStackFaultHandler g_handler = nullptr;
HANDLE g_helper = nullptr;
std::atomic<bool> g_running{false};
std::atomic<uint64_t> g_declined{0};

// Would the access succeed now? Another thread may have opened the page since the fault.
bool access_allowed(const OffStackFault& fault) {
    MEMORY_BASIC_INFORMATION at{};
    constexpr DWORD kWritable =
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    constexpr DWORD kReadable = kWritable | PAGE_READONLY | PAGE_EXECUTE_READ;
    return VirtualQuery(reinterpret_cast<const void*>(fault.address), &at, sizeof at) &&
           at.State == MEM_COMMIT && !(at.Protect & PAGE_GUARD) &&
           (at.Protect & (fault.write ? kWritable : kReadable));
}

bool extended_state_fits() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & bit_OSXSAVE) &&
           __get_cpuid_count(0xd, 0, &a, &b, &c, &d) && b <= kExtendedStateBytes;
}

std::wstring helper_path() {
    std::wstring path(32768, L'\0');
    path.resize(GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size())));
    const size_t slash = path.find_last_of(L"\\/");
    return path.substr(0, slash == std::wstring::npos ? 0 : slash + 1) +
           L"prosper-fault-helper.exe";
}

// The helper inherits the shared memory and the error output, and nothing else.
bool launch(HANDLE shared) {
    SIZE_T bytes = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
    std::string storage(bytes, '\0');
    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof startup;
    startup.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(startup.lpAttributeList, 1, 0, &bytes)) return false;
    HANDLE inherited[2] = {shared, nullptr};
    HANDLE& errors = inherited[1];
    const HANDLE self = GetCurrentProcess(), own_errors = GetStdHandle(STD_ERROR_HANDLE);
    if (!own_errors || own_errors == INVALID_HANDLE_VALUE ||
        !DuplicateHandle(self, own_errors, self, &errors, 0, TRUE, DUPLICATE_SAME_ACCESS))
        errors = nullptr;
    if (errors) {
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdError = errors;
    }
    const std::wstring path = helper_path();
    std::wstring command = L"\"" + path + L"\" " + std::to_wstring(GetCurrentProcessId()) + L" " +
                           std::to_wstring(reinterpret_cast<uintptr_t>(shared));
    PROCESS_INFORMATION started{};
    const bool ok =
        UpdateProcThreadAttribute(startup.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                  inherited, (errors ? 2 : 1) * sizeof(HANDLE), nullptr, nullptr) &&
        CreateProcessW(path.c_str(), command.data(), nullptr, nullptr, TRUE,
                       EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW | HIGH_PRIORITY_CLASS,
                       nullptr, nullptr, &startup.StartupInfo, &started);
    DeleteProcThreadAttributeList(startup.lpAttributeList);
    if (errors) CloseHandle(errors);
    if (!ok) return false;
    CloseHandle(started.hThread);
    g_helper = started.hProcess;
    return true;
}

}   // namespace

// Entered from the helper with RSP at a Record. Saves every register the handler may change, calls
// it on this stack, puts them back and returns to the faulting instruction with its own stack
// pointer and flags.
extern "C" void prosper_off_stack_fault_thunk();
extern "C" void prosper_off_stack_fault(const Record* record) {
    const OffStackFault fault{record->address, record->rip, record->write != 0};
    // The thread may be between a failed call and the look at its error.
    const DWORD last_error = GetLastError();
    const int saved_errno = errno;
    // Repeating it on the word of VirtualQuery must end some time, should that word be wrong.
    constexpr uint32_t kRepeats = 8;
    static struct {
        uint64_t rip, address;
        uint32_t times;
    } repeated[kSlots];
    auto& last = repeated[record->slot];
    bool handled = g_handler(fault);
    if (handled) {
        last = {};
    } else if (access_allowed(fault)) {
        if (last.rip != fault.rip || last.address != fault.address)
            last = {fault.rip, fault.address, 0};
        handled = last.times++ < kRepeats;
    }
    errno = saved_errno;
    SetLastError(last_error);
    if (handled) return;
    g_declined.fetch_add(1, std::memory_order_relaxed);
    g_shared->declined[record->slot] = {fault.rip, fault.address};
}
__asm__(R"(
    .text
    .globl prosper_off_stack_fault_thunk
prosper_off_stack_fault_thunk:
    pushq %rax
    pushq %rcx
    pushq %rdx
    pushq %rbx
    pushq %rbp
    pushq %rsi
    pushq %rdi
    pushq %r8
    pushq %r9
    pushq %r10
    pushq %r11
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    cld
    movq %rsp, %rbx
    subq $12288, %rsp
    andq $-64, %rsp
    movq %rsp, %r12
    xorl %eax, %eax
    leaq 512(%rsp), %rdi
    movl $8, %ecx
    rep stosq
    movl $-1, %eax
    movl $-1, %edx
    xsave64 (%r12)
    leaq 120(%rbx), %rcx
    subq $64, %rsp
    call prosper_off_stack_fault
    movl $-1, %eax
    movl $-1, %edx
    xrstor64 (%r12)
    movq %rbx, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %r11
    popq %r10
    popq %r9
    popq %r8
    popq %rdi
    popq %rsi
    popq %rbp
    popq %rbx
    popq %rdx
    popq %rcx
    popq %rax
    iretq
)");

namespace {

const char* start(OffStackFaultHandler handler) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
    if (PROSPER_ENV_ON("PROSPER_NO_FAULT_HELPER")) return "PROSPER_NO_FAULT_HELPER is set";
    if (IsDebuggerPresent()) return "a debugger is attached";
    if (!extended_state_fits()) return "the processor's register state is larger than expected";
    SECURITY_ATTRIBUTES inherit{sizeof inherit, nullptr, TRUE};
    HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, &inherit, PAGE_READWRITE, 0,
                                        sizeof(Shared), nullptr);
    void* view = section ? MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, 0) : nullptr;
    // From the top, where no guest mapping goes.
    void* stacks =
        VirtualAlloc(nullptr, kSlots * kStackBytes, MEM_RESERVE | MEM_TOP_DOWN, PAGE_NOACCESS);
    if (!view || !stacks) return "no memory for it";
    g_shared = new (view) Shared;
    g_shared->thunk = reinterpret_cast<uintptr_t>(&prosper_off_stack_fault_thunk);
    g_shared->stacks = reinterpret_cast<uintptr_t>(stacks);
    g_handler = handler;
    if (!launch(section)) return "prosper-fault-helper.exe did not start";
    CloseHandle(section);
    while (g_shared->state.load(std::memory_order_acquire) == kStarting)
        if (WaitForSingleObject(g_helper, 1) != WAIT_TIMEOUT) break;
    if (g_shared->state.load(std::memory_order_acquire) != kRunning)
        return "the helper could not attach";
    g_running.store(true, std::memory_order_release);
    diagnostics::register_census(nullptr, [] {
        // Each of these stopped the whole process for 30 to 120 us.
        std::fprintf(
            stderr,
            "[fault-helper] handled=%llu declined=%llu undelivered=%llu other-exceptions=%llu\n",
            static_cast<unsigned long long>(g_shared->delivered.load()),
            static_cast<unsigned long long>(g_declined.load()),
            static_cast<unsigned long long>(g_shared->undelivered.load()),
            static_cast<unsigned long long>(g_shared->other.load()));
        return true;
    });
    return nullptr;
}

}   // namespace

bool start_off_stack_faults(OffStackFaultHandler handler) {
    static const char* const refusal = [&] {
        const char* why = start(handler);
        if (why)
            std::fprintf(stderr,
                         "[fault-helper] off: %s. Guest pages cannot be tracked, so results are "
                         "copied and compared in full\n",
                         why);
        return why;
    }();
    return !refusal;
}

bool off_stack_faults_running() {
    if (!g_running.load(std::memory_order_acquire)) return false;
    const bool gone = WaitForSingleObject(g_helper, 0) != WAIT_TIMEOUT;
    if (!gone && !g_shared->undelivered.load(std::memory_order_relaxed)) return true;
    if (g_running.exchange(false))
        signal_safe_message(gone ? "[fault-helper] ERROR: the helper process went away. Guest "
                                   "pages are no longer tracked\n"
                                 : "[fault-helper] ERROR: a fault could not be moved. Guest pages "
                                   "are no longer tracked\n");   // a fault handler may ask
    return false;
}

void cover_off_stack_faults(uint64_t begin, uint64_t end) {
    if (!g_shared || begin >= end) return;
    uint64_t seen = g_shared->begin.load(std::memory_order_relaxed);
    while (begin < seen && !g_shared->begin.compare_exchange_weak(seen, begin)) {}
    seen = g_shared->end.load(std::memory_order_relaxed);
    while (end > seen && !g_shared->end.compare_exchange_weak(seen, end)) {}
}

bool on_off_stack_fault_stack(uint64_t stack_pointer) {
    return g_shared && stack_pointer - g_shared->stacks < kSlots * kStackBytes;
}

unsigned long suspend_outside_fault_handler(void* thread) {
    for (int tries = 0;; ++tries) {
        const DWORD previous = SuspendThread(thread);
        if (previous != 0) return previous;
        CONTEXT at{};
        at.ContextFlags = CONTEXT_CONTROL;
        if (!GetThreadContext(thread, &at)) return 0;
        if (!on_off_stack_fault_stack(at.Rsp) && !thread_uses_signal_safe_lock(GetThreadId(thread)))
            return 0;
        if (tries == 10000) return 1;
        ResumeThread(thread);
        Sleep(0);
    }
}

bool stop_off_stack_fault_helper_for_test() {
    return g_helper && TerminateProcess(g_helper, 0) &&
           WaitForSingleObject(g_helper, 5000) == WAIT_OBJECT_0;
}

}   // namespace prosper::host

#else

namespace prosper::host {
bool start_off_stack_faults(OffStackFaultHandler) {
    return false;
}
bool off_stack_faults_running() {
    return false;
}
void cover_off_stack_faults(uint64_t, uint64_t) {}
bool on_off_stack_fault_stack(uint64_t) {
    return false;
}
bool stop_off_stack_fault_helper_for_test() {
    return false;
}
}   // namespace prosper::host

#endif
