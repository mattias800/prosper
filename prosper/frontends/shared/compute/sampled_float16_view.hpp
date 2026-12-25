// Whether live compute samples a guest FP16 texture in its native format (R16F, RG16F, RGBA16F)
// or through the historical RGBA8 UNORM conversion.
#pragma once

#include <cstdint>

namespace prosper::frontend {

struct SampledFloat16Source {
    uint32_t components = 4;            // the T#'s channel count
    bool renderer_owned = false;        // the live renderer holds this texture's pixels
    bool renderer_same_format = false;  // ...in this very format
    bool bound_in_place = false;   // the renderer's own image, or a volume of it, is the source
};

// FP16 data keeps its format. The RGBA8 conversion clamps every channel to [0, 1] and keeps 8 bits
// of it: UE4's foreground circle of confusion (negative) became "no blur" (Kena, KENA_STATUS.md), and
// Astro Bot's light probes lost everything brighter than 1 (#4738). The conversion remains for a
// texture the renderer holds in some other format, whose bytes cannot be read as halves, and for
// three channels, because three-channel optimal images are not universally supported.
constexpr bool sample_float16_natively(const SampledFloat16Source& source) {
    if (source.components == 0 || source.components == 3 || source.components > 4) return false;
    return !source.renderer_owned || source.renderer_same_format ||
           (source.components == 4 && source.bound_in_place);
}

} // namespace prosper::frontend
