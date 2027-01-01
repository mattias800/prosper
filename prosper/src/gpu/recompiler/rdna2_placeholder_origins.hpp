// Named roots of fabricated words; admission consumes typed roots, never diagnostic strings.
#pragma once
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_launch_vgprs.hpp"
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

namespace prosper::gpu {
struct RegState;
struct SpirvCompute;
struct ComputeShaderConfig;
enum class PlaceholderOrigin {
    Unloaded,
    LaunchInput,
    Spill,
    UnknownLaunch,
    LostDefinition,
    UnmodelledTransfer,
    TraceBudget,
    Unreachable,
    UnprovedMemoryResult,
    UnprovedStrongRead,
    UnmodelledScalarPublication
};
// AddtidSlot: the LDS dwords one ds_write_addtid_b32 offset names (reg), in a program whose LDS
// serves nothing but such spills.
enum class PlaceholderFile { Scalar, Vector, Spill, Scc, AddtidSlot };
struct PlaceholderWord {
    PlaceholderFile file = PlaceholderFile::Scalar;
    int reg = 0;
    int lane = -1;
    auto operator<=>(const PlaceholderWord&) const = default;
};
struct PlaceholderRoot {
    PlaceholderOrigin origin = PlaceholderOrigin::UnknownLaunch;
    PlaceholderWord word;
    uint32_t pc = UINT32_MAX;
    auto operator<=>(const PlaceholderRoot&) const = default;
};
using PlaceholderRoots = std::set<PlaceholderRoot>;
struct PlaceholderOriginObservations {
    // Whoever changes anything below names the instruction it is about: kept traces rest on these facts.
    static constexpr uint32_t kAnyInstruction = UINT32_MAX;
    void note_change(uint32_t pc) { changes.push_back(pc); }
    std::vector<uint32_t> changes;
    bool native_entry_checked = false;
    std::set<int> supplied_special_words;
    std::map<uint32_t, bool> genuine_resources;
    std::set<uint32_t> native_inputs;
    std::map<uint32_t, std::set<int>> image_addresses;
    std::map<uint32_t, std::set<int>> relative_words;
    std::set<uint32_t> unbounded_relative;
    std::map<uint32_t, bool> arbitrary_memory_results;
    // V_READFIRSTLANE pcs whose result the word analysis calls Arbitrary: nothing fixed which lane it
    // takes, and prosper holds what those lanes have.
    std::unordered_set<uint32_t> arbitrary_first_lanes;
    // Instructions whose scalar words and spill slots the word analysis calls Arbitrary at worst.
    std::unordered_set<uint32_t> arbitrary_scalar_reads;
};
namespace detail {
struct PlaceholderTraceShape;
class PlaceholderTraceMemo;
}
struct PlaceholderOriginProgram {
    std::vector<Rdna2Inst> instructions;
    std::vector<LaunchVgpr> vectors;
    std::set<int> supplied_vectors, supplied_scalars, loaded_scalars;
    int prim_mask = -1;   // the SGPR a pixel wave finds PRIM_MASK in, where that is known
    bool vector_profile_known = false, scalar_profile_known = false;
    // No SGPR from here on is loaded, whatever else is unknown of the launch.
    int unloaded_scalars_from = 108;
    bool native_interpolation = false, entry_full_exec = false;
    uint32_t wave_size = 64;
    // Observations of existing publications, not new validity or resource facts.
    std::shared_ptr<PlaceholderOriginObservations> observations =
        std::make_shared<PlaceholderOriginObservations>();
    // Built by the first trace and rebuilt when it no longer describes this program (a copy). A
    // program belongs to one compile, so to one thread.
    mutable std::shared_ptr<const detail::PlaceholderTraceShape> trace_shape;
    mutable std::shared_ptr<detail::PlaceholderTraceMemo> trace_memo;   // likewise
};
void seed_placeholder_origins(RegState&, const std::vector<Rdna2Inst>&,
                              const std::vector<LaunchVgpr>*, bool native_interpolation);
void configure_compute_placeholder_origins(RegState&, const ComputeShaderConfig&);
void configure_pixel_placeholder_origins(RegState&, const std::vector<LaunchVgpr>&,
                                         bool profile_known,
                                         const PixelParameterLaunch* parameter_launch = nullptr);
void configure_merged_ngg_placeholder_origins(RegState&);
void note_placeholder_resources(const SpirvCompute&, const RegState&, const Rdna2Inst&);
void note_placeholder_native_input(const SpirvCompute&, const RegState&, const Rdna2Inst&);
void note_placeholder_image_addresses(const RegState&, const Rdna2Inst&);
void note_placeholder_memory_contract(const SpirvCompute&, const RegState&, const Rdna2Inst&,
                                      const struct ScalarSourceMarks&);
PlaceholderRoots placeholder_roots_before(const PlaceholderOriginProgram&, uint32_t pc,
                                          const std::vector<PlaceholderWord>&);
std::string format_placeholder_origins(const PlaceholderRoots&);
// `not_hard`: VGPRs for which something better than this walk has shown that the lanes `in` reads hold
// at worst what a register that was never loaded holds. Each is its own unloaded root.
// A trace that ends in no root says that each definition reaching the read is the guest's. What may be
// unfixed all the same is which lanes took part in them. Where the word analysis says that the scalar
// words and spill slots read at `pc` are Arbitrary at worst, such a root becomes an unloaded word.
void name_arbitrary_scalars(PlaceholderRoots& roots, const PlaceholderOriginProgram&, uint32_t pc);
PlaceholderRoots fresh_placeholder_roots(const RegState&, const Rdna2Inst&,
                                         const PlaceholderOriginProgram* fallback = nullptr,
                                         const std::set<int>& not_hard = {});
PlaceholderRoots loop_placeholder_roots(const RegState&, uint32_t header,
                                        const std::vector<int>& words,
                                        const PlaceholderOriginProgram* fallback = nullptr);
std::string fresh_placeholder_origins(const RegState&, const Rdna2Inst&,
                                      const PlaceholderOriginProgram* fallback = nullptr);
std::string loop_placeholder_origins(const RegState&, uint32_t header,
                                     const std::vector<int>& words,
                                     const PlaceholderOriginProgram* fallback = nullptr);
} // namespace prosper::gpu
