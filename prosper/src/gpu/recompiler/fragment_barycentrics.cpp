#include "gpu/recompiler/fragment_barycentrics.hpp"

#include "gpu/recompiler/rdna2_launch_vgprs.hpp"
#include "gpu/recompiler/rdna2_launch_word_use.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <vector>

namespace prosper::gpu {
namespace {

constexpr uint32_t kPullModelField = 3;   // three words of another plane, geometry route only
constexpr uint32_t kFirstLinearField = 4, kBarycentricFieldCount = 7;
constexpr uint32_t kCapabilityFragmentBarycentric = 5284;

// Never destroyed: a compile may outlive static teardown.
struct State {
    std::mutex mutex;
    std::optional<PixelBarycentrics> support;
    std::set<uint64_t> announced, altered;
};
State& state() {
    static State* const instance = new State;
    return *instance;
}

thread_local const char* withheld_rule = nullptr;

bool sample_field(uint32_t field) {
    return field == 0 || field == kFirstLinearField;
}

// The words the program reads other than through VINTRP, whether or not they can be bound.
std::array<uint32_t, 2> demanded_words(const PixelSystemInputMapping& inputs,
                                       const std::vector<Rdna2Inst>& program,
                                       InterpolationWordUse::Lanes lanes) {
    std::array<uint32_t, 2> demanded{};
    if (!(inputs.ena & inputs.addr & PixelSystemInputMapping::kBarycentricFields)) return demanded;
    const InterpolationWordUse use(program);
    uint32_t vgpr = 0;
    for (uint32_t field = 0; field < kBarycentricFieldCount; ++field) {
        const uint32_t bit = 1u << field;
        if (!(inputs.addr & bit)) continue;
        if ((inputs.ena & bit) && field != kPullModelField)
            for (uint32_t component = 0; component < 2; ++component)
                if (use.reads_entry_word(vgpr + component, lanes)) demanded[component] |= bit;
        vgpr += kPixelLaunchFieldWidths[field];
    }
    return demanded;
}

}   // namespace

void publish_pixel_barycentrics(PixelBarycentrics supported) {
    const std::lock_guard lock(state().mutex);
    auto& value = state().support;
    value = value ? std::min(*value, supported) : supported;
}
PixelBarycentrics published_pixel_barycentrics() {
    const std::lock_guard lock(state().mutex);
    return state().support.value_or(PixelBarycentrics::Unavailable);
}
void reset_pixel_barycentrics_for_test() {
    const std::lock_guard lock(state().mutex);
    state().support.reset();
}

BarycentricWords barycentric_words(const PixelSystemInputMapping& inputs,
                                   const std::vector<Rdna2Inst>& program,
                                   InterpolationWordUse::Lanes lanes) {
    BarycentricWords words;
    words.demanded = demanded_words(inputs, program, lanes);
    if (inputs.barycentrics == PixelBarycentrics::Unavailable) return words;
    std::array<bool, 2> builtin_taken{};   // PERSP, LINEAR
    for (uint32_t field = 0; field < kBarycentricFieldCount; ++field) {
        const uint32_t bit = 1u << field;
        if (!((words.demanded[0] | words.demanded[1]) & bit)) continue;
        bool& taken = builtin_taken[field >= kFirstLinearField ? 1 : 0];
        if (taken ||
            (sample_field(field) && inputs.barycentrics != PixelBarycentrics::PerPixelAndSample))
            continue;
        taken = true;
        for (uint32_t component = 0; component < 2; ++component)
            words.bound[component] |= words.demanded[component] & bit;
    }
    return words;
}

const char* primitive_barycentric_refusal(uint32_t vgt_primitive_type) {
    constexpr uint32_t kTriangleList = 4, kTriangleStrip = 6;
    return vgt_primitive_type == kTriangleList || vgt_primitive_type == kTriangleStrip
               ? nullptr
               : "barycentric-primitive-type";
}

BarycentricWithheldScope::BarycentricWithheldScope(const char* rule) : previous_(withheld_rule) {
    withheld_rule = rule;
}
BarycentricWithheldScope::~BarycentricWithheldScope() {
    withheld_rule = previous_;
}
void BarycentricWithheldScope::set(const char* rule) {
    withheld_rule = rule;
}

bool announce_unbound_barycentrics(uint64_t program_address, PixelBarycentrics offered,
                                   uint32_t fields) {
    if (!fields) return false;
    constexpr size_t kLimit = 64;
    const std::lock_guard lock(state().mutex);
    auto& seen = state().announced;
    if (seen.size() >= kLimit || !seen.insert(program_address).second) return false;
    std::fprintf(stderr,
                 "[launch-input-unbound] stage=fragment program=0x%llx barycentric-fields=0x%x "
                 "cause=%s; see #5519\n",
                 static_cast<unsigned long long>(program_address), fields,
                 offered == PixelBarycentrics::Unavailable
                     ? (withheld_rule ? withheld_rule : "the device has no BaryCoordKHR")
                     : "one module cannot bind these fields together, or no sample-rate shading");
    return true;
}

bool announce_altered_interpolation(uint64_t program_address,
                                    const std::vector<Rdna2Inst>& program) {
    const auto pc = InterpolationWordUse(program).altered_interpolation();
    if (!pc) return false;
    constexpr size_t kLimit = 64;
    const std::lock_guard lock(state().mutex);
    auto& seen = state().altered;
    if (seen.size() >= kLimit || !seen.insert(program_address).second) return false;
    std::fprintf(stderr,
                 "[interpolation-altered] stage=fragment program=0x%llx pc=%u cause=V_INTERP reads "
                 "I/J that the program changed; the attribute is interpolated at the launch "
                 "position; see #5519\n",
                 static_cast<unsigned long long>(program_address), *pc);
    return true;
}

bool spirv_reads_barycentrics(std::span<const uint32_t> spirv) {
    constexpr uint32_t kOpCapability = 17, kHeaderWords = 5;
    for (size_t at = kHeaderWords; at + 1 < spirv.size(); at += 2) {
        if (spirv[at] != ((2u << 16) | kOpCapability)) return false;   // capabilities come first
        if (spirv[at + 1] == kCapabilityFragmentBarycentric) return true;
    }
    return false;
}

}   // namespace prosper::gpu
