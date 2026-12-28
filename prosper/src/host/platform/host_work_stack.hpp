// A roomy stack for host work that starts on a guest stack.
//
// Guest threads and fibers run on the stacks the game gave them, and so does every library call they
// make. A job system hands out 64 KiB each, packed side by side; prosper's renderer and shader
// recompiler have single frames of 20 to 50 KiB. Demon's Souls submits from such a worker: the call
// ran off the end and wrote over the next worker's locals, which then crashed far away from here.
#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <type_traits>
#include <utility>

namespace prosper::host {

// What the calling thread has left below its stack pointer, as far as the thread's own stack goes.
// Zero on a stack that is not the one the thread was registered with, which for a guest thread is a
// fiber's. SIZE_MAX on a thread the guest does not own.
size_t guest_stack_room();

// Room enough for the deepest host work. A thread that has it stays where it is: a garbage collector
// that stops the thread scans from the stack pointer to the registered base.
inline constexpr size_t kHostWorkRoom = size_t{1} << 20;

// Calls `run(context)` on this thread's own host stack. False, without calling it, when the thread
// is on that stack already or none could be made.
bool call_on_host_work_stack(void (*run)(void*), void* context);

// The guest stack pointer of a thread stopped at `sp`: `sp` itself, or where the thread left its own
// stack when `sp` is on a work stack. For a suspend handler, which reports it to a collector that
// scans up to the registered base. Takes no lock and reads no thread local.
uint64_t guest_stack_pointer(uint64_t sp);

// Never inlined: merged into the caller, the work's frame would be taken from the guest's stack before
// anything asked whether it fits there.
template <class Work>
[[gnu::noinline]] std::invoke_result_t<Work&> work_on_this_stack(Work& work) {
    return work();
}

// Runs `work` where it has room and returns its result; what it throws arrives here too.
template <class Work>
std::invoke_result_t<Work&> with_host_work_stack(Work&& work) {
    using Result = std::invoke_result_t<Work&>;
    static_assert(std::is_trivially_copyable_v<Result> && !std::is_void_v<Result>);
    if (guest_stack_room() >= kHostWorkRoom) return work_on_this_stack(work);
    struct Call {
        std::remove_reference_t<Work>* work;
        Result result{};
        std::exception_ptr thrown;
    } call{&work, {}, nullptr};
    const auto run = [](void* context) {
        auto& self = *static_cast<Call*>(context);
        try {
            self.result = (*self.work)();
        } catch (...) { self.thrown = std::current_exception(); }
    };
    if (!call_on_host_work_stack(run, &call)) return work_on_this_stack(work);
    if (call.thrown) std::rethrow_exception(call.thrown);
    return call.result;
}

}   // namespace prosper::host
