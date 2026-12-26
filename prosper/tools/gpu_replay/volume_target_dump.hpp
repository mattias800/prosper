#pragma once
// --dump-volume-target ADDR PATH: what a 3D colour target (a grading table, a fog volume) holds when
// the replay is over. No other option shows one: an output image is one 2D surface.

#include "fixtures/render_runner.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace prosper::gpu::replay_tool {

struct VolumeTargetDump {
    uint64_t address = 0;
    std::string path;
};

// Writes the volume as tight rows, slice after slice, and names its extent and VkFormat.
inline bool dump_volume_target(const VolumeTargetDump& dump) {
    const auto address = static_cast<unsigned long long>(dump.address);
    for (const auto& [key, image] : prosper::test::persistent_color_target_cache()) {
        if (key.id != dump.address || !key.volume_depth) continue;
        std::vector<uint8_t> texels;
        std::string error;
        if (!prosper::test::readback_persistent_color_target(key.id, key.width, key.height,
                                                             key.format, texels, error,
                                                             key.volume_depth, nullptr, false)) {
            std::fprintf(stderr, "gpu_replay: volume target %llx cannot be read: %s\n", address,
                         error.c_str());
            return false;
        }
        std::ofstream out(dump.path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(texels.data()),
                  static_cast<std::streamsize>(texels.size()));
        if (!out) {
            std::fprintf(stderr, "gpu_replay: cannot write %s\n", dump.path.c_str());
            return false;
        }
        std::fprintf(stderr, "[gpureplay] dumped volume target %llx %ux%ux%u format=%u bytes=%zu\n",
                     address, key.width, key.height, key.volume_depth,
                     static_cast<unsigned>(key.format), texels.size());
        return true;
    }
    std::fprintf(stderr,
                 "gpu_replay: no draw left a volume target at %llx (set "
                 "PROSPER_GPU_REPLAY_LIVE_TARGETS=1, which keeps targets on the GPU)\n",
                 address);
    return false;
}

}   // namespace prosper::gpu::replay_tool
