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
    if (uses.empty()) return uses;
    const DescriptorSources sources(ins, wave32);
    std::map<uint32_t, TextureTableShape> loads;
    for (size_t at = 0; at < ins.size(); ++at)
        if (const auto shape = texture_table_shape(ins, at, wave32))
            loads.emplace(ins[at].pc, *shape);
    for (auto use = uses.begin(); use != uses.end();) {
        auto load = loads.end();
        if (const auto pc = sources.load_of(use->first))
            load = loads.find(*pc);
        else if (!sources.reached(use->first) && !loads.empty())
            load = std::prev(loads.end());   // it never runs: any of them will do
        if (load == loads.end()) {
            use = uses.erase(use);
            continue;
        }
        use->second.load_pc = load->first;
        use->second.shape = load->second;
        ++use;
    }
    return uses;
}
}   // namespace prosper::gpu
