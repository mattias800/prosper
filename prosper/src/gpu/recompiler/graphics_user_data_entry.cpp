// graphics_user_data_entry.cpp -- see graphics_user_data_entry.hpp.
#include "gpu/recompiler/graphics_user_data_entry.hpp"

#include "gpu/memory/guest_memory_table.hpp"
#include "gpu/recompiler/ir/analysis/value_uses.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu {

void load_graphics_user_data(SpirvCompute& b, RegState& rs, const std::vector<Rdna2Inst>& ins,
                             const ShaderResourceTable* table) {
    const ShaderResource* resource = graphics_user_data(table);
    if (!resource) return;
    const bool pixel = b.guest_stage == GuestShaderStage::Fragment;
    const uint32_t base = pixel ? kPixelUserSgprBase : kMergedVertexUserSgprBase;
    const ir::analysis::ValueUses uses(ins, {b.wave_size, pixel});
    const bool by_address = guest_table_resource(*table, GuestTableResource::Directory) != nullptr;
    for (uint32_t word = 0; word < resource->size / 4; ++word) {
        const uint32_t reg = base + word;
        if (!by_address && !uses.at_entry().test(reg)) continue;
        rs.sreg_input[static_cast<int>(reg)] = b.cbuf_load(b.uconst(word), resource->binding);
        // The word is the same in every lane of the wave, but it is no ballot of this wave: as a
        // per-lane mask it has the problem of a word loaded from memory.
        if (pixel) rs.sreg_memory_pattern.insert(static_cast<int>(reg));
    }
}

}   // namespace prosper::gpu
