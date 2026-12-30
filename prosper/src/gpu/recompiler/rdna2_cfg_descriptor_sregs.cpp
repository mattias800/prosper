// The dispatcher keeps direct entry descriptors until a real scalar write retires them.
#include "gpu/recompiler/rdna2_cfg_descriptor_sregs.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <cstdint>
#include <set>
#include <utility>
namespace prosper::gpu {
std::set<int> cfg_direct_descriptor_sregs(const ShaderResourceTable* rt,
                                          std::pair<int, int> system_sgprs) {
    // Direct user-data descriptors are deliberately absent from the initial scalar SSA map: their
    // identity lives in the resource table, and presence in sreg means shader code overwrote them.
    // The dispatcher persists every referenced SGPR in a Function variable, so recover that
    // distinction per block until the first static write; otherwise a direct V# such as UE4's s[8:11]
    // looks rewritten merely because the dispatcher loaded its zero-initialized backing variable.
    std::set<int> direct_descriptor_sregs;
    if (rt) {
        for (const auto& resource : rt->resources) {
            if (resource.srt_offset != 0xFFFFFFFFu || resource.sgpr_base == 0xFFFFFFFFu) continue;
            const uint32_t words = (resource.cls == ResourceClass::Texture ||
                                    resource.cls == ResourceClass::StorageImage)
                                       ? 8u
                                       : 4u;
            // CONFIDENCE: HIGH -- a user-data pointer has a resource too, and its two registers may be
            // the last of the user data. What follows holds a workgroup id, never descriptor words. A
            // merged NGG stage has its launch words first (Onimusha 0x21a40da700: s[0:3] reused).
            for (uint32_t word = 0; word < words; ++word)
                if (const int reg = static_cast<int>(resource.sgpr_base + word);
                    reg < system_sgprs.first || reg >= system_sgprs.second)
                    direct_descriptor_sregs.insert(reg);
        }
    }

    return direct_descriptor_sregs;
}
}   // namespace prosper::gpu
