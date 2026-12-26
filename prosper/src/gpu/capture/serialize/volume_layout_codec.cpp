// volume_layout_codec.cpp -- see volume_layout_codec.hpp.
#include "gpu/capture/serialize/volume_layout_codec.hpp"

#include "gpu/capture/gpu_capture.hpp"
#include "gpu/capture/serialize/capture_codecs.hpp"

#include <algorithm>
#include <cstdint>

namespace prosper::gpu {
namespace {

constexpr uint8_t kLayoutKnown = 1u;
constexpr uint8_t kInMipTail = 2u;
// CB_COLOR*_ATTRIB3.COLOR_SW_MODE is five bits wide, CB_COLOR*_VIEW.MIP_LEVEL four.
constexpr uint32_t kMaxTileMode = 31;
constexpr uint32_t kMaxMipLevel = 15;

}   // namespace

bool capture_has_volume_layouts(const GpuCaptureFile& c) {
    const auto any = [](const auto& records) {
        return std::ranges::any_of(records, [](const auto& record) {
            return std::ranges::any_of(record.color_targets, [](const auto& target) {
                return target.selected_mip_depth && target.native_layout_known;
            });
        });
    };
    return any(c.draws) || any(c.failure_diagnostics);
}

bool write_volume_layouts(Writer& w, const GpuCaptureFile& c, std::string& error) {
    const auto write = [&](const auto& records) {
        w.u32(static_cast<uint32_t>(records.size()));
        for (const auto& record : records)
            for (const auto& target : record.color_targets) {
                if (!target.selected_mip_depth) continue;
                if (target.tile_mode > kMaxTileMode || target.mip_level > kMaxMipLevel)
                    return false;
                w.u8(static_cast<uint8_t>((target.native_layout_known ? kLayoutKnown : 0u) |
                                          (target.in_mip_tail ? kInMipTail : 0u)));
                w.u8(static_cast<uint8_t>(target.tile_mode));
                w.u8(static_cast<uint8_t>(target.mip_level));
            }
        return true;
    };
    if (write(c.draws) && write(c.failure_diagnostics)) return true;
    error = "invalid volume target layout";
    return false;
}

bool read_volume_layouts(Reader& r, GpuCaptureFile& c, std::string& error) {
    const auto read = [&](auto& records) {
        uint32_t count = 0;
        if (!r.u32(count) || count != records.size()) return false;
        for (auto& record : records)
            for (auto& target : record.color_targets) {
                if (!target.selected_mip_depth) continue;
                uint8_t flags = 0;
                uint8_t tile_mode = 0;
                uint8_t mip_level = 0;
                if (!r.u8(flags) || !r.u8(tile_mode) || !r.u8(mip_level)) return false;
                if (flags > (kLayoutKnown | kInMipTail) || tile_mode > kMaxTileMode ||
                    mip_level > kMaxMipLevel)
                    return false;
                target.native_layout_known = (flags & kLayoutKnown) != 0;
                target.in_mip_tail = (flags & kInMipTail) != 0;
                target.tile_mode = tile_mode;
                target.mip_level = mip_level;
            }
        return true;
    };
    if (read(c.draws) && read(c.failure_diagnostics)) return true;
    error = "invalid volume target layout";
    return false;
}

}   // namespace prosper::gpu
