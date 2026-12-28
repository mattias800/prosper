#pragma once

// Runs small pieces of work a little later, all on one thread, in the order they fall due.
//
// For guest timers and completion events, which come by the hundred per second while a game loads. A
// thread for each costs its creation and exit, and on Windows both stop the whole process for as
// long as the fault helper (off_stack_faults.hpp) needs to hear of them.
#include <chrono>
#include <functional>

namespace prosper::host {

// `body` runs once, no earlier than `delay` from now. It holds up every later call while it runs, so
// it may post, lock briefly and call this again, but not sleep or wait for another delayed call. An
// exception escaping it ends the process. Throws std::system_error if the thread cannot be started.
void call_after(std::chrono::nanoseconds delay, std::function<void()> body);

}   // namespace prosper::host
