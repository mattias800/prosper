// The destructors of the guest's thread-specific keys. The host library would run them on the way out
// of the thread, after the guest's thread-local storage has been left; they are guest code like any
// other. Windows registers a thunk with the host library instead, so nothing is recorded there.
#pragma once

#include <cstdint>

#include <pthread.h>

namespace prosper::host::abi {

// Zero for a key without one, and when the key is deleted.
void set_guest_key_destructor(pthread_key_t key, uint64_t destructor);

// On the host %fs, before the exiting thread's guest storage goes.
void run_guest_key_destructors();

}   // namespace prosper::host::abi
