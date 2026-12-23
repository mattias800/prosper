// Compiled programs with float arithmetic whose launch FLOAT_MODE the host does not promise to
// follow: a device without the SPIR-V control, a mode SPIR-V cannot say, or an unknown mode.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace prosper::diagnostics::perf {
struct AlarmFiring;
struct WindowSample;

struct UnrealizedFloatProgram {
    std::string stage;
    std::string mode;   // "0xc0" or "unknown"
    std::string missing;   // comma-separated: device properties, FLOAT_MODE fields
    uint64_t compilations = 0;
};
using UnrealizedFloatInventory = std::map<uint64_t, UnrealizedFloatProgram>;

// One selected module. `program.compilations` is ignored.
void note_unrealized_float_mode(uint64_t address, const UnrealizedFloatProgram& program);
// One line for each program up to `limit`, then how many programs were left out.
std::string format_unrealized_float_summary(const UnrealizedFloatInventory&, size_t limit);
void append_unrealized_float_alarm(std::vector<AlarmFiring>&, const WindowSample&);
}   // namespace prosper::diagnostics::perf
