#pragma once
#include <cstdint>
#include <functional>
#include <vector>
namespace prosper::gpu {
// The compile attempt in which a pixel module computes with its guest wave: EXEC starts without the
// helper lanes, S_WQM widens a mask to whole quads, V_READFIRSTLANE reads the first active lane, and
// the module asks the host for maximal reconvergence and full quads.
bool native_fragment_collective_retry_active();
// Asks for that attempt if this one fails.
void request_native_fragment_collective_retry();
// Asks for it whatever this one returns: a value in this module needs the wave.
void require_native_fragment_collectives();
// The same before anything is emitted. True: that attempt follows, and this one can stop here.
bool skip_to_native_fragment_collectives();
// Whether that attempt follows for certain, so that whatever this one still emits is thrown away.
bool native_fragment_collectives_awaited();
std::vector<uint32_t>
recompile_native_fragment_collectives(const std::function<std::vector<uint32_t>()>& compile,
                                      bool& needed);
} // namespace prosper::gpu
