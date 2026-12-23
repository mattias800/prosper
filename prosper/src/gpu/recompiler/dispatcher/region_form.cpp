// region_form.cpp -- the records of which form each dispatcher region took, and the request for the
// switch form.
#include "gpu/recompiler/dispatcher/region_form.hpp"

#include "gpu/recompiler/compiler_choices.hpp"

#include <cstdio>
#include <utility>

namespace prosper::gpu::dispatcher {
namespace {

thread_local std::vector<RegionFormRecord>* g_capture = nullptr;
thread_local bool g_switch_form = false;

// Says once that the comparison arm is on, so a log shows which arm it is.
bool announce_switch_form() {
    std::fprintf(stderr, "[dispatch-switch] every dispatcher region uses the switch form\n");
    return true;
}

}   // namespace

const char* switch_reason_name(SwitchReason reason) {
    switch (reason) {
        case SwitchReason::None: return "none";
        case SwitchReason::Requested: return "requested";
        case SwitchReason::TripBound: return "trip-bound";
        case SwitchReason::Synchronized: return "synchronized";
        case SwitchReason::SubgroupPhase: return "subgroup-phase";
        case SwitchReason::ExitPastEnd: return "exit-past-end";
        case SwitchReason::DeadGroups: return "dead-groups";
        case SwitchReason::Nesting: return "nesting";
        case SwitchReason::Count: break;
    }
    return "?";
}

RegionFormCapture::RegionFormCapture() : previous_(g_capture) {
    g_capture = &records_;
}
RegionFormCapture::~RegionFormCapture() {
    g_capture = previous_;
}
void record_region_form(RegionFormRecord record) {
    if (g_capture) g_capture->push_back(std::move(record));
}

SwitchFormScope::SwitchFormScope() : previous_(std::exchange(g_switch_form, true)) {}
SwitchFormScope::~SwitchFormScope() {
    g_switch_form = previous_;
}
bool switch_form_requested() {
    if (g_switch_form) return true;
    if (!dispatch_switch_from_environment()) return false;
    static const bool announced = announce_switch_form();
    return announced;
}

}   // namespace prosper::gpu::dispatcher
