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
                    if (!event.u.Exception.dwFirstChance && is_fault(event))
                        return let_it_crash(event);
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
    static bool is_fault(const DEBUG_EVENT& event) {
        switch (event.u.Exception.ExceptionRecord.ExceptionCode) {
            case EXCEPTION_ACCESS_VIOLATION:
            case EXCEPTION_ILLEGAL_INSTRUCTION:
            case EXCEPTION_IN_PAGE_ERROR:
            case EXCEPTION_PRIV_INSTRUCTION:
            case EXCEPTION_DATATYPE_MISALIGNMENT:
            case EXCEPTION_INT_DIVIDE_BY_ZERO: return true;
            default: return false;
        }
    }

    void forget(DWORD id) {
        const auto thread = threads_.find(id);
        if (thread == threads_.end()) return;
        if (thread->second.slot != kSlots) {
            shared_->declined[thread->second.slot].store(0, std::memory_order_relaxed);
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
                if (event.u.Exception.dwFirstChance && record.NumberParameters >= 2 &&
                    record.ExceptionInformation[0] <= 1 &&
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
        if (!thread.handle) return false;
        if (thread.slot == kSlots) {
            if (free_.empty()) return false;
            const uint64_t base = shared_->stacks + free_.back() * kStackBytes;
            // The lowest page stays closed: an overflow faults instead of reaching a neighbour.
            if (!VirtualAllocEx(process_, reinterpret_cast<void*>(base + 0x1000),
                                kStackBytes - 0x1000, MEM_COMMIT, PAGE_READWRITE))
                return false;
            thread.slot = free_.back();
            free_.pop_back();
        }
        if (shared_->declined[thread.slot].exchange(0, std::memory_order_acquire)) return false;
        CONTEXT context{};
        context.ContextFlags = CONTEXT_CONTROL;
        if (!GetThreadContext(thread.handle, &context)) return false;
        if (context.Rsp - shared_->stacks < kSlots * kStackBytes) return false;   // in the handler
        const uint64_t top = shared_->stacks + (thread.slot + 1) * kStackBytes - sizeof(Record);
        const Record record{context.Rip,   context.SegCs, context.EFlags, context.Rsp,
                            context.SegSs, address,       write ? 1u : 0, thread.slot};
        if (!WriteProcessMemory(process_, reinterpret_cast<void*>(top), &record, sizeof record,
                                nullptr))
            return false;
        context.Rsp = top;
        context.Rip = shared_->thunk;
        if (!SetThreadContext(thread.handle, &context)) return false;
        shared_->delivered.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // Nobody handled this fault. Windows skips the program's own crash report while a debugger is
    // attached, so leave first and let the instruction fault again.
    int let_it_crash(const DEBUG_EVENT& event) {
        const HANDLE thread = threads_[event.dwThreadId].handle;
        if (thread) SuspendThread(thread);
        ContinueDebugEvent(event.dwProcessId, event.dwThreadId, DBG_CONTINUE);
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
