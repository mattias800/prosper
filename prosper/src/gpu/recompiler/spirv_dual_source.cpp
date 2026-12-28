#include "gpu/recompiler/spirv_dual_source.hpp"

#include <cstddef>
#include <unordered_set>

namespace prosper::gpu {

std::vector<uint32_t> with_dual_source_output(const std::vector<uint32_t>& spirv) {
    constexpr size_t kHeader = 5;
    if (spirv.size() < kHeader) return spirv;
    constexpr uint32_t kOpVariable = 59, kOpDecorate = 71, kOutput = 3;
    constexpr uint32_t kLocation = 30, kIndex = 32;
    const auto each = [&](const auto& visit) {
        for (size_t at = kHeader; at < spirv.size();) {
            const uint32_t count = spirv[at] >> 16u;
            if (!count || count > spirv.size() - at) return false;
            visit(at, spirv[at] & 0xffffu, count);
            at += count;
        }
        return true;
    };
    std::unordered_set<uint32_t> outputs;
    if (!each([&](size_t at, uint32_t op, uint32_t count) {
            if (op == kOpVariable && count >= 4 && spirv[at + 3] == kOutput)
                outputs.insert(spirv[at + 2]);
        }))
        return spirv;
    std::vector<uint32_t> out;
    out.reserve(spirv.size() + 4);
    out.assign(spirv.begin(), spirv.begin() + kHeader);
    (void)each([&](size_t at, uint32_t op, uint32_t count) {
        const auto first = spirv.begin() + static_cast<std::ptrdiff_t>(at);
        out.insert(out.end(), first, first + count);
        if (op != kOpDecorate || count != 4 || spirv[at + 2] != kLocation || spirv[at + 3] != 1u ||
            !outputs.contains(spirv[at + 1]))
            return;
        out.back() = 0u;
        out.insert(out.end(), {4u << 16u | kOpDecorate, spirv[at + 1], kIndex, 1u});
    });
    return out;
}

}   // namespace prosper::gpu
