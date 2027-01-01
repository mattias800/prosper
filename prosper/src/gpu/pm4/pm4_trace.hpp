// PROSPER_PM4_TRACE=FIRST:LAST prints every command folded in that range of stream orders: its raw
// words, its marker text and the registers it sets. PROSPER_REGWATCH finds the order to look around.
// PROSPER_PM4_TRACE=word:HEX prints the commands around the first three uses of a word
// (word:HEX@ORDER: from that order on, word:HEX@ms:T: T ms after the first command; word:context-state= finds saves, restores and resets), for work that
// happens once: a colour target's address is its CB_COLOR_BASE, the address >> 8.
#pragma once
#include "gpu/pm4/pm4_decode.hpp"

namespace prosper::gpu {
// `depth`: how many jumps deep the command is.
void trace_pm4_command(const Pm4Command& command, int depth);
}   // namespace prosper::gpu
