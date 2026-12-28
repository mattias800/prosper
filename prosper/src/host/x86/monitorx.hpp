#pragma once
#include <cstddef>
#include <cstdint>

// AMD MONITORX / MWAITX: "watch this cache line" and "sleep until it is written, an interrupt
// arrives or a timer runs out". PS5 guest code is compiled for Zen 2 and uses them in short locks
// (Wwise's sound engine does, in the titles that showed this). Intel processors raise #UD.
//
// The wait may end for any reason, so a program must check its condition again afterwards (AMD64
// Architecture Programmer's Manual, Volume 3, publication 24594: MWAITX). Doing nothing is
// therefore a correct implementation of both: the guest sees an early wake-up and looks again.
// Neither instruction changes a register or a flag.
namespace prosper {

// Length of the MONITORX (0F 01 FA) or MWAITX (0F 01 FB) at `p`, or 0 when it is something else.
// Reads the third byte only after the first two matched.
inline size_t monitorx_mwaitx_length(const uint8_t* p) {
    return p[0] == 0x0F && p[1] == 0x01 && (p[2] == 0xFA || p[2] == 0xFB) ? 3 : 0;
}

} // namespace prosper
