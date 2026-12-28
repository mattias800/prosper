// guest_entry.hpp — a test function entered the way guest code is entered.
//
// Handlers that call back into the guest use its System V convention on every host. A plain test
// function has the host's convention, which is another one on Windows, so it cannot stand in for a
// guest routine there. `GuestEntry<fn>::enter` can: it takes the guest's registers, and it overwrites
// the registers a System V routine may overwrite but a Windows one may not, so a handler that calls
// its guest as a host function loses its own variables here as it does under a real title.
//
// The entry owns nothing and reaches `fn` through a volatile pointer, so nothing with a destructor
// can be inlined into it (see PROSPER_GUEST_ABI in hle/dispatch/dispatch.hpp).
#pragma once

#include "hle/dispatch/dispatch.hpp"

#include <cstdint>

namespace prosper::test {

template <auto Fn>
struct GuestEntry;

template <class R, class... A, R (*Fn)(A...)>
struct GuestEntry<Fn> {
    static PROSPER_GUEST_ABI R enter(A... args) {
        R (*volatile host)(A...) = Fn;
#if defined(_WIN32) && defined(__x86_64__)
        __asm__ volatile("movq $-1, %%rsi\n\tmovq $-1, %%rdi\n\t"
                         "pcmpeqd %%xmm6, %%xmm6\n\tpcmpeqd %%xmm7, %%xmm7\n\t"
                         "pcmpeqd %%xmm8, %%xmm8\n\tpcmpeqd %%xmm9, %%xmm9"
                         :
                         :
                         : "rsi", "rdi", "xmm6", "xmm7", "xmm8", "xmm9");
#endif
        return host(args...);
    }
    static uint64_t address() { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&enter)); }
};

}   // namespace prosper::test
