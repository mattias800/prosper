#pragma once

#include <string>

namespace prosper::gpu {
struct Writer;
struct Reader;
struct GpuCaptureFile;
// v82: draw count and one byte per draw, then failed-draw count and bytes. The byte is
// GraphicsFloatMode::clamp_passes_nan; an older capture leaves it false.
bool write_vertex_clamp_modes(Writer&, const GpuCaptureFile&, std::string&);
bool read_vertex_clamp_modes(Reader&, GpuCaptureFile&, std::string&);
}   // namespace prosper::gpu
