// Compiled programs whose V_READFIRSTLANE_B32 gives each lane its own value, with nothing that
// shows the active lanes agree.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace prosper::diagnostics::perf {
struct AlarmFiring;
struct WindowSample;

struct OwnLaneReadProgram {
    std::string stage;
    uint32_t wave_size = 0;
    uint64_t compilations = 0;
    uint64_t reads = 0;   // static sites
    std::string sites;   // the first few, "s4=v2@12"
};
using OwnLaneReadInventory = std::map<uint64_t, OwnLaneReadProgram>;

// One selected module with at least one such site. `program.compilations` is ignored.
void note_own_lane_readfirst(uint64_t address, const OwnLaneReadProgram& program);
// One line for each program up to `limit`, then how many programs were left out.
std::string format_own_lane_readfirst_summary(const OwnLaneReadInventory&, size_t limit);
void append_own_lane_readfirst_alarm(std::vector<AlarmFiring>&, const WindowSample&);
}   // namespace prosper::diagnostics::perf
