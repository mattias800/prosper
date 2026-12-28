// fragment_export_state.cpp -- see fragment_export_state.hpp.
#include "gpu/state/fragment_export_state.hpp"

#include "gpu/recompiler/spirv_dual_source.hpp"
#include "gpu/state/vk_translate.hpp"

#include <atomic>
#include <cstdio>

namespace prosper::gpu {

FragmentOutputClass color_format_output_class(uint32_t vk_format) {
    switch (static_cast<VkFormat>(vk_format)) {
        case VkFormat::R8_UINT:
        case VkFormat::R8G8_UINT:
        case VkFormat::R8G8B8A8_UINT:
        case VkFormat::B8G8R8A8_UINT:
        case VkFormat::A2R10G10B10_UINT_PACK32:
        case VkFormat::A2B10G10R10_UINT_PACK32:
        case VkFormat::R16_UINT:
        case VkFormat::R16G16_UINT:
        case VkFormat::R16G16B16A16_UINT:
        case VkFormat::R32_UINT:
        case VkFormat::R32G32_UINT:
        case VkFormat::R32G32B32A32_UINT: return FragmentOutputClass::Uint;
        case VkFormat::R8_SINT:
        case VkFormat::R8G8_SINT:
        case VkFormat::R8G8B8A8_SINT:
        case VkFormat::B8G8R8A8_SINT:
        case VkFormat::R16_SINT:
        case VkFormat::R16G16_SINT:
        case VkFormat::R16G16B16A16_SINT:
        case VkFormat::R32_SINT:
        case VkFormat::R32G32_SINT:
        case VkFormat::R32G32B32A32_SINT: return FragmentOutputClass::Sint;
        default: return FragmentOutputClass::Float;
    }
}

namespace {
std::atomic<bool> stencil_export_supported{false};

// What the one Vulkan reference of a face stands for, the way resolve_pipeline_state chose it.
StencilExport face_reference(const ResolvedPipelineState& pipeline, uint32_t face) {
    bool ones = false, test = false, op = false;
    for (const uint32_t raw : pipeline.raw_stencil_op[face]) {
        ones |= raw == 2u;
        test |= raw == 3u;
        op |= raw == 4u;
    }
    if (ones) return StencilExport::Unused;   // the constant 0xff
    return op && !test ? StencilExport::OpValue : StencilExport::TestValue;
}
}   // namespace

void publish_stencil_export_support(bool supported) {
    stencil_export_supported.store(supported, std::memory_order_relaxed);
}

StencilExport stencil_export_use(const ResolvedPipelineState& pipeline) {
    // Only a draw that enables an exported value gets an answer, so that every other draw keeps
    // the compile key it has always had.
    if (!pipeline.stencil_test_val_export_enable && !pipeline.stencil_op_val_export_enable)
        return StencilExport::Refused;
    if (!pipeline.stencil_enable) return StencilExport::Unused;
    const auto exported = [&](uint32_t face) {
        const StencilExport reference = face_reference(pipeline, face);
        const bool replaced =
            (reference == StencilExport::TestValue && pipeline.stencil_test_val_export_enable) ||
            (reference == StencilExport::OpValue && pipeline.stencil_op_val_export_enable);
        return replaced ? reference : StencilExport::Unused;
    };
    // The shader's value replaces the reference of both faces. Without BACKFACE_ENABLE the back
    // state is a copy of the front one.
    const StencilExport front = exported(0);
    const StencilExport back = exported(1);
    if (front == StencilExport::Unused && back == StencilExport::Unused) return front;
    if (front != back || !stencil_export_supported.load(std::memory_order_relaxed)) {
        static std::atomic_flag logged = ATOMIC_FLAG_INIT;
        if (!logged.test_and_set())
            std::fprintf(stderr,
                         "[stencil-export] a draw takes its stencil reference from the pixel "
                         "shader and cannot be drawn: %s\n",
                         front != back ? "the two faces want different values"
                                       : "the device has no VK_EXT_shader_stencil_export");
        return StencilExport::Refused;
    }
    return front;
}

bool blends_second_color(const ResolvedPipelineState& pipeline) {
    const auto& target = pipeline.color_targets[0];
    return target.blend_enable &&
           color_format_output_class(target.format) == FragmentOutputClass::Float &&
           (blend_factor_reads_second_color(target.src_color_blend_factor) ||
            blend_factor_reads_second_color(target.dst_color_blend_factor) ||
            blend_factor_reads_second_color(target.src_alpha_blend_factor) ||
            blend_factor_reads_second_color(target.dst_alpha_blend_factor));
}

FragmentExportFormats fragment_export_formats(const ResolvedPipelineState& pipeline) {
    FragmentOutputClass classes[8]{};
    for (uint32_t mrt = 0; mrt < 8u && mrt < pipeline.color_targets.size(); ++mrt) {
        uint32_t format = pipeline.color_targets[mrt].format;
        // Direct/synthetic states populate only the named MRT0/MRT1 fields.
        if (!format && mrt == 0) format = pipeline.color0_format;
        if (!format && mrt == 1) format = pipeline.color1_format;
        classes[mrt] = color_format_output_class(format);
    }
    if (blends_second_color(pipeline)) classes[1] = classes[0];
    auto formats = make_fragment_export_formats(pipeline.spi_shader_col_format, classes);
    formats.stencil = stencil_export_use(pipeline);
    return formats;
}

} // namespace prosper::gpu
