// validity_source.hpp -- who answers DispatchValidity for the regions compiled while a scope is
// alive. A seam for tests and shader_inspect: without a scope the plan's own solvers answer, and
// nothing in the emulator opens one.
#pragma once

#include <cstddef>
#include <cstdint>

namespace prosper::gpu::dispatcher {

enum class ValiditySource : uint8_t {
    Plan,   // the relay marks the solvers carry beside their tags
    Analysis,   // ir/analysis, solved over the region's blocks (guest_validity.hpp)
};

class ValiditySourceScope {
public:
    explicit ValiditySourceScope(ValiditySource source);
    ~ValiditySourceScope();
    ValiditySourceScope(const ValiditySourceScope&) = delete;
    ValiditySourceScope& operator=(const ValiditySourceScope&) = delete;
    static ValiditySourceScope* active();

    ValiditySource source() const { return source_; }

    size_t regions = 0;
    // Regions the analysis had no graph for, which the plan's solvers answered after all.
    size_t fallbacks = 0;
    double microseconds = 0;   // spent on the tags and the validity together
    double analysis_microseconds = 0;   // the part of it spent in the analysis

private:
    ValiditySource source_;
    ValiditySourceScope* previous_;
};

}   // namespace prosper::gpu::dispatcher
