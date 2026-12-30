// A texture read whose T# holds no texture. The console returns zeros there and runs the program, so the
// stage gets a null Texture (address and size 0) at the instruction's own pc.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace prosper::gpu {
class SkippableInstructionQuery;
struct ShaderResource;
struct SrtUse;

// Whether `opcode` returns texels that went through DST_SEL.
bool mimg_op_returns_selected_texels(uint32_t opcode);
// Whether `t8` reads as zeros for the instruction. For one that returns texels, constant-zero selectors
// are enough; any other also looks at the fields that are left.
bool t8_is_null_for_op(const std::array<uint32_t, 8>& t8, bool texel_read);

enum class TextureSlot : uint8_t {
    Null,   // the guest bound no texture
    Unwritten,   // words that are no T#, where the program may go around the read (#4796)
    Refused,   // anything else, which stays without a resource
};
struct TextureSlotAnswer {
    TextureSlot slot = TextureSlot::Refused;
    const char* reason = nullptr;   // of Unwritten
    bool pure_read = false;   // the instruction reads, and writes no memory
};
// Judges a T# of which image_descriptor_reject_reason() said `reject`, null for a well-formed one. `code` is the program.
TextureSlotAnswer judge_rejected_texture(const SrtUse& use, const char* reject,
                                         const uint32_t* code, size_t dwords,
                                         SkippableInstructionQuery& skippable);
// The resource for either of the first two, in the shape the instruction reads.
ShaderResource null_texture_resource(const SrtUse& use);
}   // namespace prosper::gpu
