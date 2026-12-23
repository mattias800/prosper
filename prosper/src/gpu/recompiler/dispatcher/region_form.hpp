// region_form.hpp -- how the dispatcher emitted a region: as structured control flow, or as the
// loop around a switch, and why.
//
// A dispatcher region without synchronized common phases has no need for the switch: its branches
// are decided inside the case, so its groups can run in ordinary SPIR-V ifs and loops
// (structured_groups.hpp). Every region that keeps the switch says why, and RegionFormCapture (the
// tests, `shader_inspect --dispatch-form`) reads it. Nothing reads the records back into emission.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace prosper::gpu::dispatcher {

enum class SwitchReason : uint8_t {
    None,   // the region is structured control flow
    Requested,   // PROSPER_DISPATCH_SWITCH, or SwitchFormScope
    TripBound,   // PROSPER_CFG_TRIP_BOUND counts switch iterations
    Synchronized,   // the wave is not one host subgroup: every lane meets after each case
    SubgroupPhase,   // a graphics service whose phase reads lanes parked in another case
    ExitPastEnd,   // a branch leaves the region for code after s_endpgm
    DeadGroups,   // some code is unreachable; only the switch compiles, and may refuse, such code
    Nesting,   // the branches do not nest into ifs and loops; `detail` says where
    Count
};
const char* switch_reason_name(SwitchReason reason);

// A module's OpModuleProcessed for each structured region: this and the guest pc of its entry.
inline constexpr const char* kStructuredDispatchMarker = "Prosper.StructuredDispatch=";

struct RegionFormRecord {
    uint32_t entry_pc = 0;
    bool graphics = false;
    SwitchReason reason = SwitchReason::None;
    std::string detail;
    size_t groups = 0;   // cases of the switch form
    uint32_t loops = 0, ifs = 0;   // of the structured form

    bool structured() const { return reason == SwitchReason::None; }
};

// While alive, collects the form of every region this thread emits, in order. Captures nest; an
// inner one takes the records.
class RegionFormCapture {
public:
    RegionFormCapture();
    ~RegionFormCapture();
    RegionFormCapture(const RegionFormCapture&) = delete;
    RegionFormCapture& operator=(const RegionFormCapture&) = delete;
    const std::vector<RegionFormRecord>& records() const { return records_; }

private:
    std::vector<RegionFormRecord> records_;
    std::vector<RegionFormRecord>* previous_ = nullptr;
};
void record_region_form(RegionFormRecord record);

// While alive, this thread emits the switch form, so that one process can compare the two. Live
// runs choose it with PROSPER_DISPATCH_SWITCH. Both go when the switch no longer serves these
// regions.
class SwitchFormScope {
public:
    SwitchFormScope();
    ~SwitchFormScope();
    SwitchFormScope(const SwitchFormScope&) = delete;
    SwitchFormScope& operator=(const SwitchFormScope&) = delete;

private:
    bool previous_ = false;
};
bool switch_form_requested();

}   // namespace prosper::gpu::dispatcher
