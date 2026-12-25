// The renderer keeps some guest colour formats folded into RGBA8 UNORM (backend_color_format): the
// 16-bit UNORM/SNORM, 2_10_10_10 and SNORM8 formats among them. The values survive to eight bits per
// channel and the guest's bits do not. A compute view that reads bits needs those back.
#pragma once
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <array>
#include <cstdint>
#include <vulkan/vulkan_core.h>

namespace prosper::frontend {

// Whether the renderer's texels are the guest's own bits. A BGRA order is undone for readers and an
// sRGB target keeps its encoded bytes. An unrecorded guest format is no evidence of folding.
bool live_target_holds_guest_bits(VkFormat guest_format, VkFormat host_format);

enum class FoldedTarget : uint8_t {
    Unfolded,   // nothing to do: the texels are the guest's, or the view reads numbers
    Restored,   // the snapshot now holds the guest's texels, as an integer format
    GuestMemory,   // read guest memory: it is current, or the target is a stale occupant of it
    Lost   // the view is of this target and its bits cannot be made again
};

// Prepare a CPU snapshot for a compute view of `view` x `components`. A restored channel has the
// eight bits the renderer kept; it is the nearest value of the guest's format to it. A store keeps
// the texels it does not write, so a storage view needs the guest's bits whatever its format is.
FoldedTarget restore_folded_target_bits(prosper::gpu::LiveTargetSnapshot& snapshot,
                                        prosper::gpu::DataFormat view, uint32_t components,
                                        bool storage);

// The end of the line that refuses a view of such a target: what the guest rendered, and the holder.
std::array<char, 96> lost_bits_detail(const prosper::gpu::LiveTargetSnapshot& held,
                                      uint64_t program);

// One line per program and address: the texels this store does not write come from guest memory,
// because the renderer holds no form of them that has the guest's bits.
void report_store_over_lost_bits(const prosper::gpu::ShaderResource& view,
                                 const prosper::gpu::LiveTargetSnapshot& held, uint64_t program);

// One line per program and address: this dispatch waits for the GPU and copies a renderer image
// through the CPU, and why the image could not be bound or copied on the GPU instead.
void report_renderer_image_cpu_copy(const prosper::gpu::ShaderResource& view,
                                    const prosper::gpu::LiveTargetSnapshot& held, uint64_t program,
                                    bool storage, const char* why_not_in_place);

// Names, once per format, a guest target format that the renderer keeps as 8-bit RGBA: values outside
// 0..1 and steps finer than 1/255 are lost, for every later reader.
void announce_folded_target(VkFormat guest);

}   // namespace prosper::frontend
