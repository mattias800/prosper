#include "gpu/recompiler/rdna2_vector_scalar_results.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <algorithm>

namespace prosper::gpu {
ScalarResults vector_scalar_results(const Rdna2Inst& in, bool wave32) {
    ScalarResults results;   // a lane mask has one word per 32 lanes; everything else has one
    switch (in.fmt) {
        case Rdna2Format::VOP1:
        case Rdna2Format::VOP2:
        case Rdna2Format::VOP3:
        case Rdna2Format::VOPC: break;
        default: return results;
    }
    for_each_scalar_write(
        in,
        [&](int base, uint32_t width) {
            if (results.count < results.ranges.size())
                results.ranges[results.count++] = {base, wave32 ? 1u : width};
        },
        wave32);
    const auto mask = [&](int base) {
        if (results.count < results.ranges.size())
            results.ranges[results.count++] = {base, wave32 ? 1u : 2u};
    };
    // In Wave32 a compare may name VCC_HI alone, and VCC_LO keeps what it holds.
    const bool high = wave32 && in.fmt == Rdna2Format::VOPC && in.dst.value == 107;
    if (writes_vcc_as_mask(in)) mask(high ? 107 : 106);
    if (rdna2_instruction_may_change_exec(in)) mask(126);
    return results;
}

ScalarValueRegisters::ScalarValueRegisters(const std::vector<Rdna2Inst>& program) {
    constexpr int kLaunchSgprs = 48;   // user data and system words, whichever the stage
    std::fill_n(holds_.begin(), kLaunchSgprs, true);
    for (const Rdna2Inst& in : program) {
        const bool lane_read = rdna2_lane_read_writes_sgpr(in);   // of a spilled number, maybe
        if (!lane_read && vector_scalar_results(in, false).count != 0) continue;
        for_each_scalar_write(in, [&](int base, uint32_t width) {
            for (int reg = base; reg < base + static_cast<int>(width); ++reg)
                if (reg >= 0 && reg < static_cast<int>(holds_.size()))
                    holds_[static_cast<size_t>(reg)] = true;
        });
    }
}

bool ScalarValueRegisters::replaced_by(const Rdna2Inst& in) const {
    for (const auto& result : vector_scalar_results(in, false))
        for (int reg = result.base; reg < result.base + static_cast<int>(result.width); ++reg)
            if (reg >= 0 && reg < static_cast<int>(holds_.size()) &&
                holds_[static_cast<size_t>(reg)])
                return true;
    return false;
}
}   // namespace prosper::gpu
