// fragment_barycentrics.hpp -- BaryCoordKHR as the source of a pixel launch's I/J words (#5519).
//
// GFX10 loads SPI_PS_INPUT_ENA fields 0..6 as barycentric pairs: I and J are the weights of the
// primitive's second and third vertex. SPIR-V's BaryCoordKHR holds the same weights as (.y, .z), and
// BaryCoordNoPerspKHR those of the LINEAR fields. Most programs only feed the pair to VINTRP, which
// this backend interpolates itself; the words matter for a program that also reads the registers.
//
// PixelBarycentrics (rdna2_to_spirv.hpp) is the compile input. This header is its device side and
// the choice of the words one program needs.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_launch_word_use.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu {

// Publish what the rasterizing device ENABLED, after it was created. Nothing published means
// Unavailable; several devices answer with the least of them.
void publish_pixel_barycentrics(PixelBarycentrics supported);
PixelBarycentrics published_pixel_barycentrics();
void reset_pixel_barycentrics_for_test();

// Masks of SPI_PS_INPUT_ENA fields per component ([0] = I, [1] = J).
struct BarycentricWords {
    std::array<uint32_t, 2> demanded{};   // the program can read it other than through VINTRP
    // The demanded words the module binds: at most one PERSP and one LINEAR field, because a
    // SPIR-V entry point may name a BuiltIn once.
    std::array<uint32_t, 2> bound{};
};
// `lanes` selects what counts as a read. Observed keeps the words out of a program that never sees
// them; a program refused that way is compiled once more with Kept (recompile_fragment).
BarycentricWords barycentric_words(const PixelSystemInputMapping& inputs,
                                   const std::vector<Rdna2Inst>& program,
                                   InterpolationWordUse::Lanes lanes);

// Why a draw of this VGT_PRIMITIVE_TYPE gets no BaryCoordKHR, or null. The weights are the guest's
// for triangle lists and strips. Measured on RADV against the hardware's own I/J
// (VK_AMD_shader_explicit_vertex_parameter): a fan's are rotated in provoking-first mode, a line's
// and a point's are unrelated, and lists and strips agree whatever the provoking vertex is.
const char* primitive_barycentric_refusal(uint32_t vgt_primitive_type);

// Names, for compiles on this thread, the rule that withheld the device's barycentrics from the
// draw; announce_unbound_barycentrics prints it. `rule` is a static string or null.
class BarycentricWithheldScope {
public:
    explicit BarycentricWithheldScope(const char* rule);
    ~BarycentricWithheldScope();
    BarycentricWithheldScope(const BarycentricWithheldScope&) = delete;
    BarycentricWithheldScope& operator=(const BarycentricWithheldScope&) = delete;
    void set(const char* rule);

private:
    const char* previous_;
};

// Says on stderr, once per program and at most 64 times, that a program reads I/J words this draw
// cannot supply. `fields` names them. False when nothing was printed.
bool announce_unbound_barycentrics(uint64_t program_address, PixelBarycentrics offered,
                                   uint32_t fields);

// Says on stderr, once per program and at most 64 times, that a V_INTERP reads I/J the program
// changed (InterpolationWordUse::altered_interpolation): the attribute comes out unshifted.
bool announce_altered_interpolation(uint64_t program_address,
                                    const std::vector<Rdna2Inst>& program);

// Whether a stored module needs the device feature.
bool spirv_reads_barycentrics(std::span<const uint32_t> spirv);

}   // namespace prosper::gpu
