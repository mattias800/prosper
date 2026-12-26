#pragma once

#include <string>

namespace prosper::gpu {
struct Writer;
struct Reader;
struct GpuCaptureFile;
// v83: the tiling, level and mip-tail placement of every 3D colour target of every draw, then of
// every failed draw. Without them a replay cannot prove where a slice lies in guest memory and
// refuses to draw into the volume at all, so a colour grading table or a fog volume replays as
// whatever the capture found in memory. An older capture leaves the layout unknown.
bool capture_has_volume_layouts(const GpuCaptureFile&);
bool write_volume_layouts(Writer&, const GpuCaptureFile&, std::string&);
bool read_volume_layouts(Reader&, GpuCaptureFile&, std::string&);
}   // namespace prosper::gpu
