// PROSPER_TESTTEX: replaces a sampled texture's decoded texels with a known pattern.
#pragma once
#include "gpu/resources/shader_resources.hpp"
#include <cstdint>
#include <vector>
#include <vulkan/vulkan.h>

namespace prosper::frontend::submit_renderer {

// Overwrites level zero in `pixels` when the switch, PROSPER_TESTTEX_BINDING and
// PROSPER_TESTTEX_DRAW select this texture. "zero" clears it; any other value draws a gradient and
// a checker. Run it after every decode step, or the real texels overwrite the pattern (#522).
void apply_synthetic_texture(std::vector<uint8_t>& pixels, VkFormat format,
                             const prosper::gpu::ShaderResource& resource, uint32_t width,
                             uint32_t height, uint64_t draw_index);

} // namespace prosper::frontend::submit_renderer
