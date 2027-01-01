#pragma once

#include <cstdint>

namespace prosper {

// The thread control block prosper gives each guest thread; %fs points at it while guest code runs.
// guest_tls.cpp writes it and the import stubs read it. Offsets are from the thread pointer.
inline constexpr uint32_t kGuestTcbSize = 0x200;
inline constexpr uint32_t kGuestTcbHostFsOffset = 0x100;   // this thread's host %fs
inline constexpr uint32_t kGuestTcbMagicOffset = 0x108;
inline constexpr uint32_t kGuestTcbMagic = 0x50524F53u;   // "PROS": this block is prosper's

// Answers that never change during a thread's life. Zero until the thread first asks, when the
// handler publishes its answer here; from then on the import stub returns the word directly.
//
// This is about more than the cost of the call. Guest spin locks ask for the calling thread's id
// while they hold their lock byte, and retry without a pause. On the console the id is one load; when
// it was a full host call, the lock byte was held nearly all the time and the thread that could have
// let the others go on almost never got it. Ninja Gaiden 4 hung that way in most of its launches.
enum class GuestThreadWord : uint8_t { kNone, kThreadId, kSelf };
inline constexpr uint32_t guest_thread_word_offset(GuestThreadWord word) {
    return word == GuestThreadWord::kThreadId ? 0x110u : 0x118u;
}

}   // namespace prosper
