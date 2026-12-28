// prosper-fault-helper <process id> <shared memory handle>
//
// Attaches to a prosper process as its debugger so that a page fault can be handled without writing
// to the faulting thread's stack; src/host/platform/off_stack_faults.hpp says why. prosper starts
// it, and it ends with prosper. It answers one kind of event itself, an access violation inside the
// covered range, and otherwise hides that a debugger is there.
#include "host/platform/off_stack_fault_protocol.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cstdlib>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace prosper::host::off_stack_fault;

struct Thread {
    HANDLE handle = nullptr;
    uint32_t slot = kSlots;   // none yet
};

class Helper {
public:
    Helper(DWORD pid, Shared* shared) : pid_(pid), shared_(shared) {
        for (uint32_t slot = kSlots; slot-- > 0;) free_.push_back(slot);
    }

    int run() {
        if (!DebugActiveProcess(pid_)) {
            shared_->error = GetLastError();
            shared_->state.store(kFailed, std::memory_order_release);
            return 1;
        }
        DebugSetProcessKillOnExit(FALSE);
        for (;;) {
            DEBUG_EVENT event{};
            if (!WaitForDebugEvent(&event, INFINITE)) return 1;
            DWORD answer = DBG_CONTINUE;
            switch (event.dwDebugEventCode) {
                case CREATE_PROCESS_DEBUG_EVENT:
                    process_ = event.u.CreateProcessInfo.hProcess;
                    threads_[event.dwThreadId].handle = event.u.CreateProcessInfo.hThread;
                    if (event.u.CreateProcessInfo.hFile)
                        CloseHandle(event.u.CreateProcessInfo.hFile);
                    break;
                case CREATE_THREAD_DEBUG_EVENT:
                    threads_[event.dwThreadId].handle = event.u.CreateThread.hThread;
                    break;
                case EXIT_THREAD_DEBUG_EVENT: forget(event.dwThreadId); break;
                case LOAD_DLL_DEBUG_EVENT:
                    if (event.u.LoadDll.hFile) CloseHandle(event.u.LoadDll.hFile);
                    break;
                case EXCEPTION_DEBUG_EVENT:
                    if (!event.u.Exception.dwFirstChance) return unhandled(event);
                    // It leaves too little stack to come back to, so go before anybody has seen it.
                    if (event.u.Exception.ExceptionRecord.ExceptionCode == EXCEPTION_STACK_OVERFLOW)
                        return let_it_crash(event, DBG_EXCEPTION_NOT_HANDLED);
                    answer = on_exception(event);
                    if (answer != DBG_CONTINUE)
                        shared_->other.fetch_add(1, std::memory_order_relaxed);
                    break;
                case EXIT_PROCESS_DEBUG_EVENT:
                    ContinueDebugEvent(event.dwProcessId, event.dwThreadId, DBG_CONTINUE);
                    return 0;
                default: break;
            }
            ContinueDebugEvent(event.dwProcessId, event.dwThreadId, answer);
        }
    }

private:
    void forget(DWORD id) {
        const auto thread = threads_.find(id);
        if (thread == threads_.end()) return;
        if (thread->second.slot != kSlots) {
            shared_->declined[thread->second.slot] = {};
            free_.push_back(thread->second.slot);
        }
        threads_.erase(thread);
    }

    DWORD on_exception(const DEBUG_EVENT& event) {
        const EXCEPTION_RECORD& record = event.u.Exception.ExceptionRecord;
        constexpr DWORD kThreadName = 0x406d1388;
        switch (record.ExceptionCode) {
            case EXCEPTION_BREAKPOINT:
                if (attached_) return DBG_EXCEPTION_NOT_HANDLED;
                // Windows' own, once it has reported every thread and module.
                attached_ = true;
                shared_->state.store(kRunning, std::memory_order_release);
                return DBG_CONTINUE;
            // Raised only because a debugger is there; without one the call would simply return.
            case EXCEPTION_INVALID_HANDLE:
            case kThreadName: return DBG_CONTINUE;
            case EXCEPTION_ACCESS_VIOLATION:
                if (record.NumberParameters >= 2 && record.ExceptionInformation[0] <= 1 &&
                    deliver(event.dwThreadId, record.ExceptionInformation[1],
                            record.ExceptionInformation[0] == 1))
                    return DBG_CONTINUE;
                return DBG_EXCEPTION_NOT_HANDLED;
            default: return DBG_EXCEPTION_NOT_HANDLED;
        }
    }

    bool deliver(DWORD id, uint64_t address, bool write) {
        if (address < shared_->begin.load(std::memory_order_acquire) ||
            address >= shared_->end.load(std::memory_order_acquire))
            return false;
        Thread& thread = threads_[id];
        CONTEXT context{};
        context.ContextFlags = CONTEXT_CONTROL;
        if (!thread.handle || !GetThreadContext(thread.handle, &context)) return undelivered();
        if (context.Rsp - shared_->stacks < kSlots * kStackBytes) return false;   // in the handler
        if (thread.slot == kSlots) {
            if (free_.empty()) return undelivered();
            const uint64_t base = shared_->stacks + free_.back() * kStackBytes;
            // The lowest page stays closed: an overflow faults instead of reaching a neighbour.
            if (!VirtualAllocEx(process_, reinterpret_cast<void*>(base + 0x1000),
                                kStackBytes - 0x1000, MEM_COMMIT, PAGE_READWRITE))
                return undelivered();
            thread.slot = free_.back();
            free_.pop_back();
        }
        const Shared::Declined declined = std::exchange(shared_->declined[thread.slot], {});
        if (declined.rip == context.Rip && declined.address == address) return false;
        const uint64_t top = shared_->stacks + (thread.slot + 1) * kStackBytes - sizeof(Record);
        const Record record{context.Rip,   context.SegCs, context.EFlags, context.Rsp,
                            context.SegSs, address,       write ? 1u : 0, thread.slot};
        if (!WriteProcessMemory(process_, reinterpret_cast<void*>(top), &record, sizeof record,
                                nullptr))
            return undelivered();
        context.Rsp = top;
        context.Rip = shared_->thunk;
        if (!SetThreadContext(thread.handle, &context)) return undelivered();
        shared_->delivered.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool undelivered() {
        shared_->undelivered.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    // Nobody handled this exception. Windows skips the program's own crash report while a debugger is
    // attached, so leave first and let it happen again: a faulting instruction does so by itself,
    // for a raised exception the thread is sent into RaiseException.
    int unhandled(const DEBUG_EVENT& event) {
        const EXCEPTION_RECORD& record = event.u.Exception.ExceptionRecord;
        constexpr DWORD kGccThrow = 0x20474343;   // returns, and the runtime calls terminate()
        switch (record.ExceptionCode) {
            case EXCEPTION_ACCESS_VIOLATION:
            case EXCEPTION_ILLEGAL_INSTRUCTION:
            case EXCEPTION_IN_PAGE_ERROR:
            case EXCEPTION_PRIV_INSTRUCTION:
            case EXCEPTION_DATATYPE_MISALIGNMENT:
            case EXCEPTION_INT_DIVIDE_BY_ZERO:
            case kGccThrow: return let_it_crash(event, DBG_CONTINUE);
            case STATUS_STACK_BUFFER_OVERRUN:   // __fastfail: no program hears of it
                return let_it_crash(event, DBG_EXCEPTION_NOT_HANDLED);
            default: break;
        }
        const HANDLE thread = threads_[event.dwThreadId].handle;
        CONTEXT context{};
        context.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
        if (!thread || !GetThreadContext(thread, &context))
            return let_it_crash(event, DBG_EXCEPTION_NOT_HANDLED);
        // An int3 happens again at its own place. A breakpoint from RaiseException does not.
        uint8_t instruction = 0;
        if (record.ExceptionCode == EXCEPTION_BREAKPOINT &&
            ReadProcessMemory(process_, record.ExceptionAddress, &instruction, 1, nullptr) &&
            instruction == 0xcc) {
            context.Rip = reinterpret_cast<uintptr_t>(record.ExceptionAddress);
            SetThreadContext(thread, &context);
            return let_it_crash(event, DBG_CONTINUE);
        }
        context.Rip = reinterpret_cast<uintptr_t>(&RaiseException);   // the same in every process
        context.Rsp = (context.Rsp & ~uint64_t{15}) - 8;   // as after a call
        context.Rcx = record.ExceptionCode;
        context.Rdx = EXCEPTION_NONCONTINUABLE;
        context.R8 = context.R9 = 0;
        SetThreadContext(thread, &context);
        return let_it_crash(event, DBG_CONTINUE);
    }

    int let_it_crash(const DEBUG_EVENT& event, DWORD answer) {
        const HANDLE thread = threads_[event.dwThreadId].handle;
        if (thread) SuspendThread(thread);
        ContinueDebugEvent(event.dwProcessId, event.dwThreadId, answer);
        const HANDLE again = OpenThread(THREAD_SUSPEND_RESUME, FALSE, event.dwThreadId);
        DebugActiveProcessStop(pid_);
        if (again) ResumeThread(again);
        return 0;
    }

    DWORD pid_;
    Shared* shared_;
    HANDLE process_ = nullptr;
    bool attached_ = false;
    std::unordered_map<DWORD, Thread> threads_;
    std::vector<uint32_t> free_;
};

}   // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const DWORD pid = std::strtoul(argv[1], nullptr, 10);
    auto* const section = reinterpret_cast<HANDLE>(std::strtoull(argv[2], nullptr, 10));
    auto* const shared = static_cast<Shared*>(MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, 0));
    if (!shared || shared->size != sizeof(Shared)) return 3;
    return Helper(pid, shared).run();
}
