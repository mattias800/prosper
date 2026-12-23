#pragma once
// The VGPRs a guest wave starts with (#5146): which ones RDNA2 hardware loads before the first
// instruction, and which of those the recompiler's backend actually supplies a value for.
//
// One inventory per stage, derived only from the producing launch registers. The stage shells bind
// the SUPPLIED and PARTIAL words into RegState::vreg before seed_vector_word_definedness runs.
// PARTIAL reports the existing incomplete ANCILLARY binding; it does not claim a complete
// architectural word or repair that backend gap (#5160). Every other
// VGPR -- never loaded, reserved by ADDR only, or loaded by hardware but not supplied here -- keeps
// its placeholder mark. A predicate formed from a loaded-but-unsupplied word is refused instead of
// reading a zero; one formed from a word hardware never loads, and nothing wrote, reads an
// arbitrary value that a zero faithfully stands for (#5174, ScalarSourceMarks::arbitrary).
//
// Pixel stage (RDNA2 ISA 70648, PS input VGPRs; SPI_PS_INPUT_ENA / SPI_PS_INPUT_ADDR): sixteen
// fields packed in field order. ADDR reserves each field's width even when ENA is clear, so a
// driver can keep later VGPR numbers stable; ENA alone says what hardware loads.
// Compute stage (COMPUTE_PGM_RSRC2.TIDIG_COMP_CNT): v0 = thread id X, v1 = Y when the count is
// at least 1, v2 = Z when it is at least 2. GFX10 loads each component into its own VGPR.
#include "gpu/recompiler/rdna2_launch_word_use.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include <cstdint>
#include <vector>

namespace prosper::gpu {

enum class LaunchVgprState : uint8_t {
    // ADDR reserves the slot but ENA is clear: hardware loads nothing into it.
    Reserved,
    // Hardware loads the word, but this backend has no value for it. A fresh predicate is refused.
    Unsupplied,
    // Hardware loads the word and the stage shell binds the same value.
    Supplied,
    // The shell binds only part of the hardware word (ANCILLARY, #5160) and the program can read a
    // bit outside that part. Preserve the binding, but report its incomplete coverage honestly.
    Partial,
};

struct LaunchVgpr {
    uint32_t vgpr = 0;
    uint32_t field = 0;   // PS input field 0..15, or compute thread-id component 0..2
    uint32_t component = 0;   // word within a multi-word PS field
    LaunchVgprState state = LaunchVgprState::Reserved;
    // An I/J word that the program reads other than through VINTRP, in a module without the
    // geometry stage. Not asked for any other word.
    bool demanded = false;
};

inline constexpr uint32_t kPixelLaunchFields = 16;
// VGPR width of each PS input field, in field order (ISA 70648; matches Mesa's ac_shader_args).
inline constexpr uint8_t kPixelLaunchFieldWidths[kPixelLaunchFields] = {2, 2, 2, 3, 2, 2, 2, 1,
                                                                        1, 1, 1, 1, 1, 1, 1, 1};

// `interpolation_geometry` is FragmentInterpolationLayout::requires_geometry: the generated
// geometry stage publishes barycentric planes (fields 0..6). Without it, native VINTRP lowering
// reads the attribute directly, so the I/J words are Supplied only where `program` reads them
// otherwise and `inputs.barycentrics` offers them (fragment_barycentrics.hpp).
// `program`, when given, also settles whether the partly bound ANCILLARY word is complete for it.
std::vector<LaunchVgpr>
pixel_launch_vgprs(const PixelSystemInputMapping& inputs, bool interpolation_geometry,
                   const std::vector<Rdna2Inst>* program = nullptr,
                   InterpolationWordUse::Lanes barycentric_lanes = InterpolationWordUse::Observed);
// The ANCILLARY bits the fragment shell binds to the value hardware loads. Layer is a real input.
// The sample number is the zero the shell leaves there, which is the hardware value exactly when
// the raster state is proved to have one sample.
uint32_t ancillary_bound_bits(const PixelSystemInputMapping& inputs);
// Says on stderr, once per program and at most 64 times, that a program reads ANCILLARY bits the
// shell leaves zero. False when nothing was printed.
bool announce_unbound_ancillary_bits(uint64_t program_address, uint32_t bits);
std::vector<LaunchVgpr> compute_launch_vgprs(uint32_t tidig_comp_cnt);

// Whether every VGPR outside a launch inventory's loaded words is known not to be loaded (#5174).
// Unknown: an empty pixel ENA (not a PS launch hardware performs; it is how an unrecorded mapping
// reads), an ENA bit outside ADDR (no slot), and a partial profile -- one whose inventory binds a
// loaded word only in part (ANCILLARY, #5160). The #5174 decision keeps all of them hard.
bool pixel_launch_profile_known(const PixelSystemInputMapping& inputs);
bool launch_profile_complete(const std::vector<LaunchVgpr>& inventory);

const char* pixel_launch_field_name(uint32_t field);
const char* launch_vgpr_state_name(LaunchVgprState state);

}   // namespace prosper::gpu
