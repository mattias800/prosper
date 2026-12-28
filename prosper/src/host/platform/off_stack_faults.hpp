#pragma once

#include <cstdint>

// Page faults whose report leaves the faulting thread's stack alone.
//
// Windows writes the record of a fault right below the stack pointer before any handler in the
// process runs, and has no alternate stack for it. Guest code may keep live values in the 128 bytes
// below its stack pointer (the System V red zone), so a page can only be closed under a guest where
// that write does not happen. A debugger hears about a fault before the record is written. So on
// Windows a small helper process (tools/fault_helper) attaches to this one as its debugger. For a
// fault inside a covered range it moves the thread to a stack of its own, where the handler below
// runs, and the thread then repeats the faulting instruction. Everything else goes on as if no
// debugger were there. Linux and macOS have signal stacks and need none of this: there
// start_off_stack_faults answers false.
namespace prosper::host {

struct OffStackFault {
    uint64_t address, rip;
    bool write;
};
// Runs on the faulting thread, which may hold any lock, malloc's included: no allocation, no stdio,
// no access to a covered page. False: this fault is not ours, let the ordinary handlers see it.
using OffStackFaultHandler = bool (*)(const OffStackFault& fault);

// Starts the helper once per process; later calls answer what the first one did. False where the
// helper is missing, PROSPER_NO_FAULT_HELPER is set, or a debugger is attached already.
bool start_off_stack_faults(OffStackFaultHandler handler);
// Still true? Not when the helper went away or a fault could not be moved. That is for good: such
// faults reach the ordinary handlers, with the damage described above.
bool off_stack_faults_running();
// Faults in [begin, end) are ours. Ranges grow into one: covering more than needed is harmless.
void cover_off_stack_faults(uint64_t begin, uint64_t end);
// Whether a stack pointer lies on one of the handler stacks: such a thread is inside the handler
// and must not be redirected.
bool on_off_stack_fault_stack(uint64_t stack_pointer);
#ifdef _WIN32
// SuspendThread's answer, with the thread anywhere but on a handler stack or at a SignalSafeLock.
// From the first it is about to return to the instruction that faulted, and a new context would be
// lost or corrupt the handler. With the second in its hands it would leave every fault waiting.
// The handler is short; a thread that stays in it is reported as suspended by someone else.
unsigned long suspend_outside_fault_handler(void* thread);
#endif

bool stop_off_stack_fault_helper_for_test();

}   // namespace prosper::host
