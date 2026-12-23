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

bool sampled_rtt_snapshot_byte_compatible(prosper::gpu::DataFormat format, uint32_t components,
                                          prosper::gpu::LiveTargetPixelFormat target_format) {
    using prosper::gpu::DataFormat;
    using prosper::gpu::LiveTargetPixelFormat;
    // A packed 10-bit texel is one word, which a four-byte integer target holds as it is.
    if ((format == DataFormat::Unorm2_10_10_10 || format == DataFormat::Uint2_10_10_10) &&
        components == 4) {
        const auto* row = prosper::gpu::color_target_format(target_format);
        return row && prosper::gpu::color_target_is_integer(*row) && row->bytes == 4;
    }
    if ((format == DataFormat::Uint8 || format == DataFormat::Uint16 ||
         format == DataFormat::Uint32 || format == DataFormat::Float32) &&
        components != 3 &&
        prosper::frontend::integer_target_bytes_match(target_format, format, components))
        return true;
    return (components == 1 && (format == DataFormat::Float32 || format == DataFormat::Uint32) &&
            target_format == LiveTargetPixelFormat::R32Float) ||
           (components == 4 && (format == DataFormat::Float32 || format == DataFormat::Uint32) &&
            target_format == LiveTargetPixelFormat::Rgba32Float) ||
           (components == 2 && format == DataFormat::Float16 &&
            target_format == LiveTargetPixelFormat::Rg16Float) ||
           (components == 1 && format == DataFormat::Float16 &&
            target_format == LiveTargetPixelFormat::R16Float);
}

}   // namespace prosper::frontend
