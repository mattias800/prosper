#include "gpu/capture/serialize/vertex_clamp_codec.hpp"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/capture/serialize/capture_codecs.hpp"

#include <cstdint>

namespace prosper::gpu {
namespace {
template <class Records>
bool write(Writer& w, const Records& records) {
    w.u32(static_cast<uint32_t>(records.size()));
    for (const auto& record : records) {
        if (!record.vertex_float_mode.canonical()) return false;
        w.u8(record.vertex_float_mode.clamp_passes_nan);
    }
    return true;
}
template <class Records>
bool read(Reader& r, Records& records) {
    uint32_t count = 0;
    if (!r.u32(count) || count != records.size()) return false;
    for (auto& record : records) {
        uint8_t passes = 0;
        if (!r.u8(passes) || passes > 1) return false;
        record.vertex_float_mode.clamp_passes_nan = passes != 0;
        if (!record.vertex_float_mode.canonical()) return false;
    }
    return true;
}
}   // namespace

bool write_vertex_clamp_modes(Writer& w, const GpuCaptureFile& c, std::string& error) {
    if (write(w, c.draws) && write(w, c.failure_diagnostics)) return true;
    error = "invalid vertex clamp mode";
    return false;
}
bool read_vertex_clamp_modes(Reader& r, GpuCaptureFile& c, std::string& error) {
    if (read(r, c.draws) && read(r, c.failure_diagnostics)) return true;
    error = "invalid vertex clamp mode";
    return false;
}
}   // namespace prosper::gpu
