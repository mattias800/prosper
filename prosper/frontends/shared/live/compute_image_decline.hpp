// The stderr line for an image binding that makes a compute dispatch refuse. It names both sides of
// the decision: the guest resource, and the image type the SHADER declares.
#pragma once
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace prosper::frontend {

inline std::string describe_declared_image(const gpu::SpirvDescriptorBinding* declared) {
    if (!declared) return "shader{unreflected}";
    // UINT32_MAX means "no OpTypeImage reflected", which is not a Dim.
    const std::string dim =
        declared->image_dim == UINT32_MAX ? "?" : std::to_string(declared->image_dim);
    const auto flag = [](bool set) { return set ? "1" : "0"; };
    return "shader{dim=" + dim + " arrayed=" + flag(declared->image_arrayed) +
           " ms=" + flag(declared->image_multisampled) + " depth=" + flag(declared->image_depth) +
           " storage=" + flag(declared->kind == gpu::SpirvDescriptorKind::StorageImage) +
           " atomic=" + flag(declared->atomic_access) + "}";
}

// Once per guest address. `overwrite_gap` says why the program does not prove a full overwrite of
// an image that a volume claims; null when that was not asked.
inline void report_declined_compute_image(uint64_t program, const gpu::ShaderResource* r,
                                          const gpu::SpirvDescriptorBinding* declared,
                                          const char* why, const char* overwrite_gap) {
    static std::vector<uint64_t> warned;
    const uint64_t key = r ? r->gpu_addr : 0;
    if (std::find(warned.begin(), warned.end(), key) != warned.end()) return;
    warned.push_back(key);
    std::fprintf(stderr,
                 "[compute] program 0x%llx image 0x%llx %ux%ux%u dim=%u class=%u fmt=%u comps=%u "
                 "tile=%u size=%u %s: %s%s%s -> dispatch skipped (#590)\n",
                 static_cast<unsigned long long>(program), static_cast<unsigned long long>(key),
                 r ? r->width : 0u, r ? r->height : 0u, r ? r->depth : 0u, r ? r->img_dim : 0u,
                 r ? static_cast<unsigned>(r->cls) : 0u, r ? static_cast<unsigned>(r->format) : 0u,
                 r ? r->num_components : 0u, r ? r->tile_mode : 0u, r ? r->size : 0u,
                 describe_declared_image(declared).c_str(), why,
                 overwrite_gap ? "; no full overwrite: " : "", overwrite_gap ? overwrite_gap : "");
}

}   // namespace prosper::frontend
