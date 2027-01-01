#pragma once

#include "host/tls/guest_tcb_layout.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace prosper {

// Emit the Linux/macOS import stub that calls a host handler with the host FS base, then restores
// the guest FS base. Kept in a header so its machine-code contract can be checked without executing
// instructions that require FSGSBASE support.
inline size_t emit_guest_fs_swap_stub(uint8_t* p, uint32_t idx, uint64_t fn, bool unimpl) {
    uint8_t* s = p;
    if (unimpl) { *p++ = 0xBF; std::memcpy(p, &idx, 4); p += 4; }             // mov edi, idx
    *p++ = 0x49; *p++ = 0xBA; std::memcpy(p, &fn, 8); p += 8;                // movabs r10, fn
    *p++=0xF3; *p++=0x49; *p++=0x0F; *p++=0xAE; *p++=0xC3;
    *p++ = 0x41;
    *p++ = 0x81;
    *p++ = 0xBB;
    uint32_t mo = kGuestTcbMagicOffset;
    std::memcpy(p, &mo, 4);
    p += 4;
    uint32_t magic = kGuestTcbMagic;
    std::memcpy(p, &magic, 4);
    p += 4;
    *p++=0x75; uint8_t* jne_rel = p++;
    // Save r11 and re-push args 10/9/8/7. Five qwords align the handler call site; the saved r11
    // is at [handler_rsp+0x28].
    *p++=0x41; *p++=0x53;
    *p++=0xFF; *p++=0x74; *p++=0x24; *p++=0x28;
    *p++=0xFF; *p++=0x74; *p++=0x24; *p++=0x28;
    *p++=0xFF; *p++=0x74; *p++=0x24; *p++=0x28;
    *p++=0xFF; *p++=0x74; *p++=0x24; *p++=0x28;
    *p++ = 0x49;
    *p++ = 0x8B;
    *p++ = 0x83;
    uint32_t ho = kGuestTcbHostFsOffset;
    std::memcpy(p, &ho, 4);
    p += 4;
    *p++=0xF3; *p++=0x48; *p++=0x0F; *p++=0xAE; *p++=0xD0;
    *p++=0x41; *p++=0xFF; *p++=0xD2;
    *p++=0x48; *p++=0x83; *p++=0xC4; *p++=0x20;
    *p++=0x41; *p++=0x5B;
    *p++=0xF3; *p++=0x49; *p++=0x0F; *p++=0xAE; *p++=0xD3;
    *p++=0xC3;
    *jne_rel = static_cast<uint8_t>(p - (jne_rel + 1));
    *p++=0x41; *p++=0xFF; *p++=0xE2;
    return static_cast<size_t>(p - s);
}

// Bytes emit_guest_thread_word_stub needs.
inline constexpr size_t kGuestThreadWordStubBytes = 105;

// The import stub of a call whose answer is one of the thread's own words: return the word when the
// current block is prosper's and the word has been published, else call the handler as usual.
inline size_t emit_guest_thread_word_stub(uint8_t* p, GuestThreadWord word, uint64_t fn) {
    uint8_t* s = p;
    const uint32_t magic_offset = kGuestTcbMagicOffset;
    const uint32_t magic = kGuestTcbMagic;
    const uint32_t word_offset = guest_thread_word_offset(word);
    *p++ = 0x64;
    *p++ = 0x81;
    *p++ = 0x3C;
    *p++ = 0x25;   // cmp dword fs:[],imm
    std::memcpy(p, &magic_offset, 4);
    p += 4;
    std::memcpy(p, &magic, 4);
    p += 4;
    *p++ = 0x75;
    uint8_t* not_ours = p++;   // jne call
    *p++ = 0x64;
    *p++ = 0x48;
    *p++ = 0x8B;
    *p++ = 0x04;
    *p++ = 0x25;   // mov rax, fs:[]
    std::memcpy(p, &word_offset, 4);
    p += 4;
    *p++ = 0x48;
    *p++ = 0x85;
    *p++ = 0xC0;   // test rax, rax
    *p++ = 0x74;
    uint8_t* not_published = p++;   // je call
    *p++ = 0xC3;   // ret
    *not_ours = static_cast<uint8_t>(p - (not_ours + 1));
    *not_published = static_cast<uint8_t>(p - (not_published + 1));
    p += emit_guest_fs_swap_stub(p, 0, fn, false);
    return static_cast<size_t>(p - s);
}

} // namespace prosper
