// Whether a renderer-held colour target can serve a compute shader's sampled view of the same
// address: bound in place (direct_sampled_rtt_compatible), or copied byte for byte from the CPU
// snapshot (sampled_rtt_snapshot_byte_compatible). Declared in live_compute.hpp.
#include "gpu/capture/color_target_formats.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_target_format.hpp"
#include <cstdint>

namespace prosper::frontend {

bool direct_sampled_rtt_compatible(prosper::gpu::DataFormat format, uint32_t components,
                                   prosper::gpu::LiveTargetPixelFormat target_format,
                                   bool float_sampled_values) {
    using prosper::gpu::DataFormat;
    using prosper::gpu::LiveTargetPixelFormat;
    const auto* row = prosper::gpu::color_target_format(target_format);
    // A signed view would need a signed sampled image, which compute modules do not declare.
    const bool exact = row && row->view == format && row->components == components &&
                       !prosper::gpu::color_target_is_sint(*row);
    // The renderer's RGBA8 fallback already stores the numeric UNORM value. Expanding each byte to
    // uint16 as byte*257 and reading R16_UNORM produces exactly byte/255 again. Vulkan performs
    // that UNORM-to-float conversion for normalized sampling and integer-coordinate OpImageFetch,
    // so either operation may consume the canonical RGBA8 image. Coordinate/extent compatibility
    // is checked separately before a renderer image is borrowed.
    const bool equivalent_unorm_values = float_sampled_values && components == 4 &&
                                         format == DataFormat::Unorm16 &&
                                         target_format == LiveTargetPixelFormat::Rgba8Unorm;
    return exact || equivalent_unorm_values;
}

namespace {
// R11G11B10_FLOAT and 10_11_11_UINT are one layout.
constexpr prosper::gpu::DataFormat format_of_the_same_word(prosper::gpu::DataFormat format) {
    using prosper::gpu::DataFormat;
    return format == DataFormat::Uint10_11_11 ? DataFormat::Float10_11_11 : DataFormat::Unknown;
}
}   // namespace

bool sampled_rtt_snapshot_byte_compatible(prosper::gpu::DataFormat format, uint32_t components,
                                          prosper::gpu::LiveTargetPixelFormat target_format) {
    using prosper::gpu::DataFormat;
    using prosper::gpu::LiveTargetPixelFormat;
    const auto* held = prosper::gpu::color_target_format(target_format);
    // The renderer keeps these float targets in the guest's own format, so an unsigned view of the
    // same texel size reads the guest's own bits. R11G11B10 is left out: a view of another type
    // reads guest memory instead (see the packed-view check in execute_item).
    const bool keeps_float_bits =
        held && (held->view == DataFormat::Float16 || held->view == DataFormat::Float32);
    if ((format == DataFormat::Uint2_10_10_10 && components == 4) ||
        (format == DataFormat::Uint10_11_11 && components == 3))
        return held && held->bytes == 4 &&
               (keeps_float_bits || held->view == format_of_the_same_word(format) ||
                held->view == DataFormat::Unorm8 || prosper::gpu::color_target_keeps_bytes(*held));
    if (keeps_float_bits && components != 3 &&
        (format == DataFormat::Uint8 || format == DataFormat::Uint16 ||
         format == DataFormat::Uint32) &&
        prosper::gpu::data_format_bytes(format) * components == held->bytes)
        return true;
    if (format == DataFormat::Unorm5_6_5 && components == 3)
        return held && held->bytes == 2 &&
               (keeps_float_bits || held->view == DataFormat::Unorm8 ||
                prosper::gpu::color_target_keeps_bytes(*held));
    // A packed 10-bit texel is one word, which such a four-byte target holds as it is.
    if (format == DataFormat::Unorm2_10_10_10 && components == 4)
        return held && held->bytes == 4 &&
               (keeps_float_bits || held->view == DataFormat::Unorm8 ||
                prosper::gpu::color_target_keeps_bytes(*held));
    // The formats that compute uploads in the guest's own texel layout. One-channel UNORM8 is left
    // out: it is widened to RGBA8 on the way.
    const bool uploaded_as_it_is = format == DataFormat::Uint8 || format == DataFormat::Uint16 ||
                                   format == DataFormat::Uint32 || format == DataFormat::Float32 ||
                                   format == DataFormat::Unorm16 || format == DataFormat::Float16 ||
                                   (format == DataFormat::Unorm8 && components != 1);
    if (format == DataFormat::Float10_11_11 && components == 3)
        return prosper::frontend::target_bytes_match(target_format, format, components);
    if (uploaded_as_it_is && components != 3 &&
        prosper::frontend::target_bytes_match(target_format, format, components))
        return true;
    return (components == 1 && (format == DataFormat::Float32 || format == DataFormat::Uint32) &&
            target_format == LiveTargetPixelFormat::R32Float) ||
           (components == 4 && (format == DataFormat::Float32 || format == DataFormat::Uint32) &&
            target_format == LiveTargetPixelFormat::Rgba32Float) ||
           (components == 2 && (format == DataFormat::Float32 || format == DataFormat::Uint32) &&
            target_format == LiveTargetPixelFormat::Rg32Float) ||
           (components == 2 && format == DataFormat::Float16 &&
            target_format == LiveTargetPixelFormat::Rg16Float) ||
           (components == 1 && format == DataFormat::Float16 &&
            target_format == LiveTargetPixelFormat::R16Float);
}

}   // namespace prosper::frontend
