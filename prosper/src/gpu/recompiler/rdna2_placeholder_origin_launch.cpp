#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_launch_vgprs.hpp"
#include <vector>
#include <utility>
#include <string>
#include <cstdint>
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"

#include <algorithm>
#include <vector>
#include "gpu/recompiler/rdna2_reg_state.hpp"
#include <memory>

namespace prosper::gpu {
void seed_placeholder_origins(RegState& rs, const std::vector<Rdna2Inst>& instructions,
                              const std::vector<LaunchVgpr>* launch, bool native_interpolation) {
    auto p = std::make_shared<PlaceholderOriginProgram>();
    p->instructions = instructions;
    if (launch) p->vectors = *launch;
    p->vector_profile_known = launch != nullptr;
    p->native_interpolation = native_interpolation;
    p->wave_size = rs.vector_wave_size;
    p->entry_full_exec = rs.exec && !rs.exec_narrowed;
    for (const auto& [word, value] : rs.vreg)
        if (value) p->supplied_vectors.insert(word);
    for (const auto& [word, value] : rs.sreg)
        if (value) p->supplied_scalars.insert(word);
    for (const auto& [word, value] : rs.sreg_input)
        if (value) p->supplied_scalars.insert(word);
    rs.placeholder_origin_program = std::move(p);
}

void configure_compute_placeholder_origins(RegState& rs, const ComputeShaderConfig& config) {
    if (!rs.placeholder_origin_program) return;
    // Copy on configuration: copies of an earlier RegState retain their producing inventory.
    auto p = std::make_shared<PlaceholderOriginProgram>(*rs.placeholder_origin_program);
    // The registers of an observed dispatch. The size of an indirect one is not known here, and it
    // has no part in which scalars the hardware loads.
    constexpr uint32_t kObserved =
        ComputeDispatchLaunchState::kInitiator | ComputeDispatchLaunchState::kNumThreadX |
        ComputeDispatchLaunchState::kNumThreadY | ComputeDispatchLaunchState::kNumThreadZ;
    p->scalar_profile_known = (config.dispatch_launch.known & kObserved) == kObserved;
    int end = static_cast<int>(config.user_sgprs.size());
    end += config.tgid_x_en + config.tgid_y_en + config.tgid_z_en + config.tg_size_en;
    for (int word = 0; word < end; ++word) p->loaded_scalars.insert(word);
    rs.placeholder_origin_program = std::move(p);
}

void configure_pixel_placeholder_origins(RegState& rs, const std::vector<LaunchVgpr>& inventory,
                                         bool known, const PixelParameterLaunch* parameter_launch) {
    if (!rs.placeholder_origin_program) return;
    auto p = std::make_shared<PlaceholderOriginProgram>(*rs.placeholder_origin_program);
    p->vectors = inventory;
    p->vector_profile_known = known;
    // The user words, PRIM_MASK, and then at most these: wave count, provoking vertex, collision wave
    // and scratch offset. RSRC2 enables them, and they follow each other without a gap.
    // CONFIDENCE: HIGH -- RDNA2 ISA 3.12.2, and the margin is twice the number of those words.
    constexpr int kMostUserWords = 32, kOptionalSystemWords = 8;
    p->unloaded_scalars_from = kMostUserWords + 1 + kOptionalSystemWords;
    if (parameter_launch) {
        if (const auto word = pixel_parameter_sgpr(*parameter_launch)) {
            for (uint32_t reg = 0; reg <= *word; ++reg) p->loaded_scalars.insert(reg);
            p->prim_mask = static_cast<int>(*word);
            p->unloaded_scalars_from = p->prim_mask + 1 + kOptionalSystemWords;
        }
        // This names the known user/first-system prefix, not numerical values. Which of the
        // optional system words follow stays unknown.
    }
    rs.placeholder_origin_program = std::move(p);
}

// A merged wave has its system words in s0 to s7 and at most 32 user words after them. Nothing else
// is loaded, VCC included.
void configure_merged_ngg_placeholder_origins(RegState& rs) {
    if (!rs.placeholder_origin_program) return;
    auto p = std::make_shared<PlaceholderOriginProgram>(*rs.placeholder_origin_program);
    constexpr int kSystemWords = 8, kMostUserWords = 32;
    p->unloaded_scalars_from = kSystemWords + kMostUserWords;
    rs.placeholder_origin_program = std::move(p);
}

std::string format_placeholder_origins(const PlaceholderRoots& roots) {
    static constexpr const char* names[] = {"unloaded",
                                            "launch-input",
                                            "spill",
                                            "unknown-launch",
                                            "lost-definition",
                                            "unmodelled-transfer",
                                            "trace-budget",
                                            "unreachable",
                                            "unproved-memory-result",
                                            "unproved-strong-read",
                                            "unmodelled-scalar-publication"};
    // The roots that refuse a program come first: a relative read names a hundred registers, and the
    // log cuts the line long before the one that matters.
    std::vector<PlaceholderRoot> ordered(roots.begin(), roots.end());
    const auto unloaded = std::ranges::stable_partition(ordered, [](const PlaceholderRoot& root) {
        return root.origin != PlaceholderOrigin::Unloaded;
    });
    constexpr std::ptrdiff_t kUnloadedShown = 8;
    const std::ptrdiff_t hidden = std::ranges::ssize(unloaded) - kUnloadedShown;
    if (hidden > 0) ordered.resize(ordered.size() - static_cast<size_t>(hidden));
    std::string out;
    for (const auto& root : ordered) {
        if (!out.empty()) out += ';';
        out += "origin=";
        out += names[static_cast<unsigned>(root.origin)];
        out += " word=";
        switch (root.word.file) {
            case PlaceholderFile::Scalar: out += 's'; break;
            case PlaceholderFile::Vector: out += 'v'; break;
            case PlaceholderFile::Spill: out += "spill-v"; break;
            case PlaceholderFile::Scc: out += "scc"; break;
            case PlaceholderFile::AddtidSlot: out += "addtid-slot-"; break;
        }
        if (root.word.file != PlaceholderFile::Scc) out += std::to_string(root.word.reg);
        if (root.word.lane >= 0) out += ":" + std::to_string(root.word.lane);
        out += root.pc == UINT32_MAX ? " at=entry" : " at=" + std::to_string(root.pc);
    }
    if (hidden > 0) out += ";unloaded-more=" + std::to_string(hidden);
    return out;
}
} // namespace prosper::gpu
