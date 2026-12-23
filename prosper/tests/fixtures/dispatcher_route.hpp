// dispatcher_route.hpp -- which route a recompiled module took, read from the module itself.
//
// The CFG dispatcher runs a region as a loop around a switch, or as structured control flow marked
// with an OpModuleProcessed (src/gpu/recompiler/dispatcher/region_form.hpp). A test that names its
// route counts regions of either form: OpSwitch alone says nothing about the second one, neither
// that the dispatcher was used nor that it was not.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>

namespace prosper::test {

struct DispatcherRegions {
    size_t structured = 0, switched = 0;
    size_t total() const { return structured + switched; }
};

inline DispatcherRegions dispatcher_regions(std::span<const uint32_t> module) {
    constexpr uint32_t kOpSwitch = 251, kOpModuleProcessed = 330;
    // kStructuredDispatchMarker, spelled out: that header's namespace collides with names tests
    // use. test_region_form fails when the two drift apart.
    constexpr std::string_view marker = "Prosper.StructuredDispatch=";
    DispatcherRegions regions;
    for (size_t at = 5; at < module.size();) {
        const size_t words = module[at] >> 16;
        if (!words || words > module.size() - at) return {};
        const uint32_t opcode = module[at] & 0xffffu;
        regions.switched += opcode == kOpSwitch;
        regions.structured += opcode == kOpModuleProcessed &&
                              (words - 1) * sizeof(uint32_t) > marker.size() &&
                              !std::memcmp(&module[at + 1], marker.data(), marker.size());
        at += words;
    }
    return regions;
}

inline bool uses_dispatcher(std::span<const uint32_t> module) {
    return dispatcher_regions(module).total() != 0;
}

}   // namespace prosper::test
