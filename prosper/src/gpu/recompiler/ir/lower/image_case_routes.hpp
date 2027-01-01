// image_case_routes.hpp — MIMG: descriptor resolution, admission and the sampled-image accesses.
//
// Moved out of emit_alu. Coordinate values are ir/ops definitions reached through the
// image_*_lowering.hpp adapters; what is here decides which resource and which access an instruction
// gets, and refuses the shapes nothing models. The storage-image, BVH and unresolved-descriptor
// routes keep their own files.
#pragma once

#include "gpu/recompiler/ir/lower/image_one_row.hpp"
#include "gpu/recompiler/ir/lower/lowering_context.hpp"
#include "gpu/recompiler/rdna2_sampled_array.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <cstdint>
#include <optional>

namespace prosper::gpu::ir {

struct ImageCaseRoutes : LoweringContext {
    bool allow_smem;
    const ShaderResourceTable* rt;
    // The guest's 1D instruction when `in` is its 2D form (image_one_row.hpp).
    const Rdna2Inst* one_row = nullptr;

    // Filled by lower(): the resource and what its format allows.
    const ShaderResource* res = nullptr;
    bool uint_texture = false, d16_float_resource = false;
    SampledArrayContract array_contract{};
    // Filled by the three sampled-image admission routes, read by the accesses.
    bool is_sample = false, is_zero_mip_load = false, is_load = false, is_sample_l = false;
    bool is_sample_lz = false, is_sample_b = false, is_gather_lz = false, is_gather = false;
    bool is_implicit_gather = false;
    bool is_gather_l = false, is_sample_l_o = false;
    bool is_sample_c_lz = false, is_gather_lz_o = false, is_sample_lz_o = false;
    bool is_gather_c_lz = false, is_gather_c_lz_o = false;
    bool is_sample_d = false, is_sample_c = false, is_sample_o = false;
    bool dim3d = false, dim_msaa = false, dimcube = false, single_sample_fetch = false;
    uint32_t dynamic_mip_vgpr = 0, materialized_mip_levels = 0;
    bool dynamic_mip_load = false, msaa_array_fetch = false, normalize_sampler_coordinates = false;

    static constexpr uint32_t SQ_DIM_2D = 1u;
    static constexpr uint32_t SQ_DIM_3D = 2u;
    static constexpr uint32_t SQ_DIM_2D_ARRAY = 5u;   // (x, y, layer) -- #2265

    bool lower();
    // The instruction once `res` is known; `for_this_pc`: by its pc, not by its registers.
    bool lower_resolved(bool for_this_pc);
    // An instruction whose texture the program picks from a table. Nullopt: it does not.
    std::optional<bool> chosen_texture(ImageResourceRequirement requirement);
    // The same with `res`, a heap: its element for this instruction. False: the program lost it.
    bool choose_from_heap();

    uint32_t vread(int r);
    // The VGPR of address operand `k`, or a constant of image_one_row.hpp. `vread` takes both.
    int cvg(uint32_t k);
    bool write_mimg_results(const uint32_t out[4]);
    std::optional<bool> resinfo();
    // Sampled images: three admissions in order, then one access. A value is the instruction's
    // final answer; nullopt goes on.
    bool sampled();
    std::optional<bool> classify_sampled_operation();
    std::optional<bool> resolve_mip_operand();
    std::optional<bool> admit_address_form();
    bool msaa_address_form() const;
    // A draw's colour cube is a real cube image (cube_sampling.hpp).
    bool reads_cube_image() const;
    std::optional<bool> sample_cube(uint32_t (&out)[4]);
    std::optional<bool> sample_volume(uint32_t (&out)[4]);
    std::optional<bool> sample_compare(uint32_t (&out)[4]);
    std::optional<bool> gather(uint32_t (&out)[4]);
    std::optional<bool> sample_planar(uint32_t (&out)[4]);
};

}   // namespace prosper::gpu::ir
