// image_chosen_texture.cpp -- an image instruction whose texture the program picks from a table.
#include "gpu/recompiler/ir/lower/image_case_routes.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_unresolved_operand.hpp"
#include "gpu/recompiler/texture_table.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <vector>

namespace prosper::gpu {
void SpirvCompute::keep_texture_table_offset(const RegState& rs, const Rdna2Inst& in) {
    const bool chooses = std::ranges::any_of(
        texture_tables, [&](const auto& use) { return use.second.load_pc == in.pc; });
    if (!chooses) return;
    const auto offset = rs.sreg.find(in.src[1].value);
    if (offset == rs.sreg.end()) return;
    uint32_t& held = texture_table_offsets[in.pc];
    if (!held) held = function_var(t_u32, t_ptr_fn_selector);
    store_function(held, offset->second);
}

namespace ir {
namespace {
// A table holds the textures of many instructions. One of another shape than this instruction's is
// never its choice: the ISA (8.2.4) has the instruction name the shape of its T#.
bool shape_is_the_instructions(const Rdna2Inst& in, const ShaderResource& texture) {
    switch (in.mimg_dim) {
        case kDim1d:
        case kDim1dArray:
            return texture.img_dim != 2u && texture.img_dim != 3u && texture.height == 1u;
        case 2u:
        case 3u: return texture.img_dim == in.mimg_dim;
        default: return texture.img_dim != 2u && texture.img_dim != 3u;
    }
}
}   // namespace

bool ImageCaseRoutes::choose_from_heap() {
    // The other pipelines do not have the set of the heaps' images.
    const bool dispatch = b.is_compute && !b.ngg_workgroup_shell && !b.ngg_one_lane;
    if (!(b.is_fragment || dispatch) || b.is_fragment_packet()) {
        name_unresolved_operand(b, in.pc, "texture-heap-in-another-stage");
        return false;
    }
    const auto use = b.texture_tables.find(in.pc);
    const auto held = use == b.texture_tables.end()
                          ? b.texture_table_offsets.end()
                          : b.texture_table_offsets.find(use->second.load_pc);
    if (held == b.texture_table_offsets.end()) {
        name_unresolved_operand(b, in.pc, "texture-heap-offset-not-kept");
        return false;
    }
    if (use->second.shape.stride != res->heap_stride) {
        name_unresolved_operand(b, in.pc, "texture-heap-of-another-stride");
        return false;
    }
    b.choose_heap_texture(*res, use->second.shape, b.load_function(b.t_u32, held->second));
    return true;
}

// Every lane of a wave takes the same case, as the T# is in scalar registers, so a sample may still
// take its level from the pixels next to it.
std::optional<bool> ImageCaseRoutes::chosen_texture(ImageResourceRequirement requirement) {
    const auto use = b.texture_tables.find(in.pc);
    if (use == b.texture_tables.end()) return std::nullopt;
    const TextureTableUse& table = use->second;
    const auto held = b.texture_table_offsets.find(table.load_pc);
    if (held == b.texture_table_offsets.end() ||
        requirement == ImageResourceRequirement::StorageOnly) {
        name_unresolved_operand(b, in.pc, "texture-table-offset-not-kept");
        return refuse_here();
    }
    const uint32_t offset = b.load_function(b.t_u32, held->second);

    std::vector<uint32_t> labels;
    std::vector<uint32_t> operands{offset, b.id()};   // the selector and the default case
    for (const uint32_t element : table.elements) {
        labels.push_back(b.id());
        operands.push_back(static_cast<uint32_t>(table.shape.first) + element * table.shape.stride);
        operands.push_back(labels.back());
    }
    const uint32_t merge = b.id();
    b.put(b.code, Op_SelectionMerge, {merge, 0});
    b.putv(b.code, Op_Switch, operands);

    const RegState before = rs;
    std::map<int, uint32_t> results;   // by VGPR, the variable that holds what a case wrote
    const auto run = [&](uint32_t label, const ShaderResource& texture, bool null) {
        rs = before;
        b.emit_label(label);
        ImageCaseRoutes one{{b, rs, in, ok, allow_wave}, allow_smem, rt};
        one.res = &texture;
        if (null) {
            const std::array<uint32_t, 4> zero{b.uconst(0), b.uconst(0), b.uconst(0), b.uconst(0)};
            one.d16_float_resource = true;
            one.write_mimg_results(zero.data());
        } else {
            one.lower_resolved(true);
        }
        if (!ok) return;
        for (const auto& [reg, value] : rs.vreg) {
            const auto old = before.vreg.find(reg);
            if (old != before.vreg.end() && old->second == value) continue;
            uint32_t& held_result = results[reg];
            if (!held_result) held_result = b.function_var(b.t_u32, b.t_ptr_fn_selector);
            b.store_function(held_result, value);
        }
        b.put(b.code, Op_Branch, {merge});
    };
    const ShaderResource* any = nullptr;
    // An element without a texture reads zero, as a null T# does. So does one of another shape.
    for (size_t i = 0; i < table.elements.size() && ok; ++i) {
        const ShaderResource* texture =
            rt->image_by_fetch_pc(texture_table_element_pc(in.pc, table.elements[i]), requirement);
        if (!texture) return refuse_here();
        any = texture;
        run(labels[i], *texture, !shape_is_the_instructions(in, *texture));
    }
    if (ok && any) run(operands[1], *any, true);
    if (!ok) return true;
    b.emit_label(merge);
    for (const auto& [reg, variable] : results) rs.vreg[reg] = b.load_function(b.t_u32, variable);
    return true;
}
}   // namespace ir
}   // namespace prosper::gpu
