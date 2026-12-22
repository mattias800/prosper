// Compiled programs that read a guest register prosper holds no value for and get zero instead.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace prosper::diagnostics::perf {
struct AlarmFiring;
struct WindowSample;

// The order of gpu::MissingReadCause and of the Counter::MissingRead* block.
inline constexpr std::array<const char*, 4> kMissingReadCauseNames = {
    "never-loaded", "launch-unsupplied", "launch-unknown", "lost-write"};

struct MissingReadProgram {
    std::string stage;
    uint64_t compilations = 0;
    std::array<uint64_t, kMissingReadCauseNames.size()> reads{};   // static read sites
    std::string sites;   // the first few, "s4@12:lost-write"
};
using MissingReadInventory = std::map<uint64_t, MissingReadProgram>;

// One selected module with at least one such read. `program.compilations` is ignored.
void note_missing_register_reads(uint64_t address, const MissingReadProgram& program);
// "reads=3 never-loaded=0 launch-unsupplied=0 launch-unknown=1 lost-write=2"
std::string missing_read_counts(const std::array<uint64_t, kMissingReadCauseNames.size()>&);
// One line for each program up to `limit`, then how many programs were left out.
std::string format_missing_read_summary(const MissingReadInventory&, size_t limit);
void append_missing_read_alarm(std::vector<AlarmFiring>&, const WindowSample&);
}   // namespace prosper::diagnostics::perf
