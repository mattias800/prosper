// detached_thread: start a thread nobody will join.
//
// Use this instead of `std::thread(...).detach()` for a thread that can END while the process runs.
// That form creates the thread joinable and detaches it afterwards. If the thread has already ended
// by then, winpthreads (GCC 16.1.0 on Windows) recycles its record while the OS thread is still
// exiting, and the exiting thread then cleans up the record's NEXT owner: some later, unrelated
// detached thread never runs its function, or the process crashes (#5630). Creating the thread detached
// avoids the window. On other hosts the two forms are equivalent.
#pragma once
#include <functional>

namespace prosper::host {

// Runs `body` on a new detached thread. Throws std::system_error if the thread cannot be created,
// as std::thread does. An exception escaping `body` terminates the process, also as std::thread.
void start_detached_thread(std::function<void()> body);

}   // namespace prosper::host
