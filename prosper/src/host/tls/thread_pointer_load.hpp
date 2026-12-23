#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

// Rewrites the guest's thread-pointer loads for a host that cannot keep the guest's %fs base.
//
// Compilers for the PS5 reach initial-exec thread-locals through one instruction, `mov %fs:0, %reg`,
// and then address relative to %reg. Windows clears the user %fs base whenever a thread sleeps or is
// switched out, so there each such load raised an access violation that the vectored handler
// repaired and retried. `mov %gs:disp32, %reg` has the same length and the host's %gs is never
// disturbed, so the same register can be loaded from a slot at a fixed %gs displacement instead.
//
// The nine bytes are `64 REX.W 8B modrm 25 00000000`, optionally after 0x66 padding, which stays
// valid. Only the prefix and the displacement change. Any other %fs access (a store, a nonzero
// displacement, a narrower load, an index register) is left alone and still takes the fault path.
//
// The code is scanned as bytes, not decoded from entry points: 67 of the 72 bits are fixed, so the
// sequence does not turn up by chance in other code or in constants.
// CONFIDENCE: HIGH. All 3710 absolute 64-bit %fs operands in nine local titles have this form.
namespace prosper {

inline constexpr size_t kThreadPointerLoadBytes = 9;

inline bool is_thread_pointer_load(const uint8_t* p) {
    static constexpr uint8_t kNoDisplacement[4] = {};
    return p[0] == 0x64 &&   // %fs override
           (p[1] & 0xfa) == 0x48 &&   // REX.W, no index extension (R and B are free)
           p[2] == 0x8b &&   // mov r64, r/m64
           (p[3] & 0xc7) == 0x04 &&   // mod=00, a SIB byte follows; any destination
           p[4] == 0x25 &&   // no base, no index: absolute disp32
           std::memcmp(p + 5, kNoDisplacement, sizeof kNoDisplacement) == 0;
}

// Call only while no thread can be executing [code, code + size). Returns the number rewritten.
inline size_t rewrite_thread_pointer_loads(uint8_t* code, size_t size, uint32_t gs_displacement) {
    size_t rewritten = 0;
    uint8_t* p = code;
    uint8_t* const end = code + size;
    while (static_cast<size_t>(end - p) >= kThreadPointerLoadBytes) {
        const size_t starts = static_cast<size_t>(end - p) - kThreadPointerLoadBytes + 1;
        p = static_cast<uint8_t*>(std::memchr(p, 0x64, starts));
        if (!p) break;
        if (!is_thread_pointer_load(p)) {
            ++p;
            continue;
        }
        p[0] = 0x65;   // %gs override
        std::memcpy(p + 5, &gs_displacement, sizeof gs_displacement);
        p += kThreadPointerLoadBytes;
        ++rewritten;
    }
    return rewritten;
}

// The %gs displacement at which every activated guest thread finds its thread pointer, or 0 when
// there is none. Defined on Windows only (guest_tls.cpp).
uint32_t guest_tls_gs_displacement();

}   // namespace prosper
