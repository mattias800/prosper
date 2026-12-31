// Sampled textures the guest rewrites between uses -- decoded movie frames, an interface the CPU
// draws. Keeping their texels pays nothing back: each use would compare, untile and upload the whole
// image again. The GPU copies or untiles these from the guest's own pages instead
// (fixtures/guest_page_detile.h).
#pragma once
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <vulkan/vulkan.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>

namespace prosper::test {
struct GpuDetileUpload;
}

namespace prosper::frontend::submit_renderer {

// Tells a texture that keeps changing from one that changed once.
class ChangingTextures {
public:
    // The kept texels no longer match guest memory. True: do not renew them, let the GPU read the
    // pages. Now and then false all the same, so that an image that has come to rest is kept again.
    bool changed(size_t identity);
    void unchanged(size_t identity);

private:
    struct Seen {
        uint8_t score = 0;   // two up for a change, one down for a use without one
        uint8_t on_gpu = 0;   // uses in a row the kept texels have been left behind
    };
    std::unordered_map<size_t, Seen> seen_;
};
ChangingTextures& changing_textures();

// The kept texels of this texture are out of date: whether the GPU should untile it from here on.
// Only for a large 2D image whose texels an upload of `format` holds unchanged: `guest_texels`, or RGBA8.
// One with more levels than one needs a `chain`, which says where they are.
// PROSPER_NO_CHANGING_TEXTURE_DETILE=1 renews the kept texels on the CPU as before (the A/B switch),
// and so does any diagnostic that reads or replaces the untiled bytes on the CPU.
bool left_to_the_gpu(const prosper::gpu::ShaderResource& resource, VkFormat format,
                     bool guest_texels, const prosper::gpu::MipChainPlan* chain, size_t identity);

// The upload that does it, or null: then the CPU has to.
std::shared_ptr<prosper::test::GpuDetileUpload>
upload_guest_pages(const prosper::gpu::ShaderResource& resource, uint64_t address, VkFormat format,
                   const prosper::gpu::MipChainPlan* chain);

}   // namespace prosper::frontend::submit_renderer
