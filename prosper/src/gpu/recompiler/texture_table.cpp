#include "gpu/recompiler/texture_table.hpp"
#include "gpu/recompiler/rdna2_table_load_reach.hpp"
#include "gpu/recompiler/scalar_offset_form.hpp"
#include "gpu/resources/shader_resources.hpp"

namespace prosper::gpu {
namespace {
constexpr uint32_t kTextureBytes = 32, kSgprNull = 125;
}

std::optional<TextureTableShape> texture_table_shape(std::span<const Rdna2Inst> ins, size_t at,
                                                     bool wave32) {
    const Rdna2Inst& in = ins[at];
    if (in.fmt != Rdna2Format::SMEM || (in.opcode != 0x03 && in.opcode != 0x0b)) return {};
    const Operand& offset = in.src[1];
    if ((offset.kind != OperandKind::SGPR && offset.kind != OperandKind::Special) ||
        offset.value == static_cast<int>(kSgprNull))
        return {};
    const ScalarOffsetForm form = scalar_offset_form(ins, at, offset.value, wave32);
    if (form.multiple < kTextureBytes || form.multiple % 4u) return {};
    return TextureTableShape{form.multiple, static_cast<int32_t>(form.constant)};
}

std::map<uint32_t, TextureTableUse> texture_table_uses(const std::vector<Rdna2Inst>& ins,
                                                       const ShaderResourceTable* resources,
                                                       bool wave32) {
    std::map<uint32_t, TextureTableUse> uses;
    if (!resources) return uses;
    for (const ShaderResource& resource : resources->resources)
        if (resource.fetch_pc != UINT32_MAX && resource.fetch_pc >> 31)
            uses[resource.fetch_pc & 0xfffffu].elements.push_back(resource.fetch_pc >> 20 & 0x7ffu);
        else if (resource.heap_records)
            uses[resource.fetch_pc];
    for (auto use = uses.begin(); use != uses.end();) {
        for (size_t at = 0; at < ins.size(); ++at) {
            const auto shape = texture_table_shape(ins, at, wave32);
            if (!shape || !table_load_reaches_read(ins, ins[at].pc, use->first, wave32)) continue;
            use->second.load_pc = ins[at].pc;
            use->second.shape = *shape;
        }
        use = use->second.load_pc == UINT32_MAX ? uses.erase(use) : std::next(use);
    }
    return uses;
}
}   // namespace prosper::gpu
