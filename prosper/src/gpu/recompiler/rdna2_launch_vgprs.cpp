#include "gpu/recompiler/rdna2_launch_vgprs.hpp"

#include "gpu/recompiler/fragment_barycentrics.hpp"
#include "gpu/recompiler/rdna2_launch_word_use.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

namespace prosper::gpu {
namespace {

// Whether this backend binds a value for an ENABLED PS input field. Each answer names the shell
// code that binds it in recompile_fragment; anything else stays a placeholder.
bool pixel_field_supplied(const PixelSystemInputMapping& inputs, uint32_t field,
                          bool interpolation_geometry) {
    if (field <= 6)
        return interpolation_geometry;   // system_interpolation_component; and see below
    if (field >= 8 && field <= 11) return true;      // guest_pixel_position_component
    if (field == 12)                                 // fragment_front_face_word
        return inputs.front_face_encoding == FragmentFrontFaceEncoding::SignedFloat ||
               inputs.front_face_encoding == FragmentFrontFaceEncoding::AllBits;
    if (field == 13) return true;                    // fragment_ancillary_layer_bits
    // 7 LINE_STIPPLE_TEX, 14 SAMPLE_COVERAGE and 15 POS_FIXED_PT have no binding yet.
    return false;
}

// CONFIDENCE: MED -- no published RDNA2 table gives the ANCILLARY layout. Layer at 26:16 is read by
// Kena's V_BFE_U32(v2, 16, 11) and the sample number at 11:8 by GTA V's V_BFE_U32(v2, 8, 1) (#5518).
constexpr uint32_t kAncillaryLayerBits = 0x07ff0000u, kAncillarySampleBits = 0x00000f00u;

}   // namespace

uint32_t ancillary_bound_bits(const PixelSystemInputMapping& inputs) {
    return kAncillaryLayerBits | (inputs.single_sample ? kAncillarySampleBits : 0u);
}

bool announce_unbound_ancillary_bits(uint64_t program_address, uint32_t bits) {
    if (!bits) return false;
    struct State {
        std::mutex mutex;
        std::set<std::pair<uint64_t, uint32_t>> seen;
    };
    static State* const state =
        new State;   // never destroyed: a compile may outlive static teardown
    constexpr size_t kLimit = 64;
    const std::lock_guard lock(state->mutex);
    if (state->seen.size() >= kLimit || !state->seen.insert({program_address, bits}).second)
        return false;
    std::fprintf(stderr,
                 "[launch-input-unbound] stage=fragment program=0x%llx field=ANCILLARY bits=0x%08x "
                 "effect=read-as-zero%s; see #5160\n",
                 static_cast<unsigned long long>(program_address), bits,
                 bits & kAncillarySampleBits ? " (sample number of a draw not proved single-sample)"
                                             : "");
    return true;
}

std::vector<LaunchVgpr> pixel_launch_vgprs(const PixelSystemInputMapping& inputs,
                                           bool interpolation_geometry,
                                           const std::vector<Rdna2Inst>* program,
                                           InterpolationWordUse::Lanes barycentric_lanes) {
    std::vector<LaunchVgpr> out;
    out.reserve(32);   // the sixteen fields total 24 words
    uint32_t vgpr = 0;
    // Without the geometry stage the I/J words come from BaryCoordKHR, and only where the program
    // reads them: barycentric_component.
    const auto barycentric = program && !interpolation_geometry
                                 ? barycentric_words(inputs, *program, barycentric_lanes)
                                 : BarycentricWords{};
    for (uint32_t field = 0; field < kPixelLaunchFields; ++field) {
        const uint32_t bit = 1u << field;
        if (!(inputs.addr & bit)) continue;
        LaunchVgprState state = !(inputs.ena & bit) ? LaunchVgprState::Reserved
                                : pixel_field_supplied(inputs, field, interpolation_geometry)
                                    ? LaunchVgprState::Supplied
                                    : LaunchVgprState::Unsupplied;
        if (state == LaunchVgprState::Supplied && field == 13 &&
            (!program ||
             (launch_word_bits_read(*program, vgpr, 64) & ~ancillary_bound_bits(inputs))))
            state = LaunchVgprState::Partial;
        for (uint32_t component = 0; component < kPixelLaunchFieldWidths[field]; ++component) {
            LaunchVgpr word{vgpr + component, field, component, state};
            if (component < 2 && (barycentric.demanded[component] & bit)) {
                word.demanded = true;
                if (barycentric.bound[component] & bit) word.state = LaunchVgprState::Supplied;
            }
            out.push_back(word);
        }
        vgpr += kPixelLaunchFieldWidths[field];
    }
    return out;
}

bool pixel_launch_profile_known(const PixelSystemInputMapping& inputs) {
    return (inputs.ena & 0xffffu) != 0 && (inputs.ena & ~inputs.addr) == 0 && inputs.canonical();
}

bool launch_profile_complete(const std::vector<LaunchVgpr>& inventory) {
    return std::none_of(inventory.begin(), inventory.end(), [](const LaunchVgpr& word) {
        return word.state == LaunchVgprState::Partial;
    });
}

std::vector<LaunchVgpr> compute_launch_vgprs(uint32_t tidig_comp_cnt) {
    // TIDIG_COMP_CNT is a two-bit field; 3 loads the same three components as 2.
    const uint32_t components = std::min(tidig_comp_cnt, 2u) + 1;
    std::vector<LaunchVgpr> out;
    out.reserve(components);
    for (uint32_t component = 0; component < components; ++component)
        out.push_back({component, component, 0, LaunchVgprState::Supplied});
    return out;
}

const char* pixel_launch_field_name(uint32_t field) {
    static constexpr const char* names[kPixelLaunchFields] = {
        "persp_sample",  "persp_center",  "persp_centroid",  "persp_pull_model",
        "linear_sample", "linear_center", "linear_centroid", "line_stipple_tex",
        "pos_x",         "pos_y",         "pos_z",           "pos_w",
        "front_face",    "ancillary",     "sample_coverage", "pos_fixed_pt"};
    return field < kPixelLaunchFields ? names[field] : "unknown";
}

const char* launch_vgpr_state_name(LaunchVgprState state) {
    switch (state) {
        case LaunchVgprState::Reserved: return "reserved";
        case LaunchVgprState::Unsupplied: return "unsupplied";
        case LaunchVgprState::Supplied: return "supplied";
        case LaunchVgprState::Partial: return "partial";
    }
    return "unknown";
}

}   // namespace prosper::gpu
