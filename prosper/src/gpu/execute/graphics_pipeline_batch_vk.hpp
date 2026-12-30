#pragma once
// Compiling the graphics pipelines a pass is missing side by side. The driver's compile is by far
// the longest thing a draw can wait for (Dragon Quest VII on an RTX 4090: 893 pipelines, 63 s, all
// on the submit thread), and a scene that comes into view brings dozens at once.
#include "host/platform/shared_workers.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace prosper::gpu {

// A pipeline description together with everything it points at, so that it outlives the draw it was
// built for. Shader modules, layout and render pass are handles: the caller keeps those alive.
class OwnedGraphicsPipelineInfo {
public:
    OwnedGraphicsPipelineInfo() = default;
    OwnedGraphicsPipelineInfo(const OwnedGraphicsPipelineInfo&) = delete;   // points into itself
    OwnedGraphicsPipelineInfo& operator=(const OwnedGraphicsPipelineInfo&) = delete;

    // False when the description holds something this class does not copy. Nothing is dropped
    // silently: the caller then creates that pipeline at once from its own description.
    [[nodiscard]] bool copy_from(const VkGraphicsPipelineCreateInfo& source) {
        info_ = source;
        return !source.pNext && !source.pTessellationState && copy_stages(source) &&
               copy(source.pVertexInputState, vertex_input_, info_.pVertexInputState) &&
               !vertex_input_.vertexBindingDescriptionCount &&
               !vertex_input_.vertexAttributeDescriptionCount &&
               copy(source.pInputAssemblyState, input_assembly_, info_.pInputAssemblyState) &&
               copy(source.pRasterizationState, rasterization_, info_.pRasterizationState) &&
               copy(source.pMultisampleState, multisample_, info_.pMultisampleState) &&
               !multisample_.pSampleMask &&
               copy(source.pDepthStencilState, depth_stencil_, info_.pDepthStencilState) &&
               copy(source.pViewportState, viewport_state_, info_.pViewportState) &&
               copy_array(viewport_state_.viewportCount, viewport_state_.pViewports, viewports_) &&
               copy_array(viewport_state_.scissorCount, viewport_state_.pScissors, scissors_) &&
               copy(source.pColorBlendState, blend_, info_.pColorBlendState) &&
               copy_array(blend_.attachmentCount, blend_.pAttachments, attachments_) &&
               copy(source.pDynamicState, dynamic_, info_.pDynamicState) &&
               copy_array(dynamic_.dynamicStateCount, dynamic_.pDynamicStates, dynamic_states_);
    }

    const VkGraphicsPipelineCreateInfo& info() const { return info_; }

private:
    template <class State>
    static bool copy(const State* source, State& own, const State*& pointer) {
        if (!source) return true;
        own = *source;
        pointer = &own;
        return !source->pNext;
    }

    template <class Item, size_t Capacity>
    static bool copy_array(uint32_t count, const Item*& pointer, std::array<Item, Capacity>& own) {
        if (!count || !pointer) return true;
        if (count > Capacity) return false;
        std::copy_n(pointer, count, own.begin());
        pointer = own.data();
        return true;
    }

    bool copy_stages(const VkGraphicsPipelineCreateInfo& source) {
        if (!source.stageCount || source.stageCount > stages_.size()) return false;
        std::copy_n(source.pStages, source.stageCount, stages_.begin());
        info_.pStages = stages_.data();
        for (uint32_t i = 0; i < source.stageCount; ++i) {
            VkPipelineShaderStageCreateInfo& stage = stages_[i];
            if (stage.pSpecializationInfo || std::strcmp(stage.pName, "main") != 0) return false;
            stage.pName = "main";
            if (!stage.pNext) continue;
            const auto* size =
                static_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(
                    stage.pNext);
            if (size->sType !=
                    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO ||
                size->pNext)
                return false;
            subgroup_sizes_[i] = *size;
            stage.pNext = &subgroup_sizes_[i];
        }
        return true;
    }

    VkGraphicsPipelineCreateInfo info_{};
    std::array<VkPipelineShaderStageCreateInfo, 3> stages_{};
    std::array<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo, 3> subgroup_sizes_{};
    VkPipelineVertexInputStateCreateInfo vertex_input_{};
    VkPipelineInputAssemblyStateCreateInfo input_assembly_{};
    VkPipelineViewportStateCreateInfo viewport_state_{};
    std::array<VkViewport, 1> viewports_{};
    std::array<VkRect2D, 1> scissors_{};
    VkPipelineRasterizationStateCreateInfo rasterization_{};
    VkPipelineMultisampleStateCreateInfo multisample_{};
    VkPipelineDepthStencilStateCreateInfo depth_stencil_{};
    VkPipelineColorBlendStateCreateInfo blend_{};
    std::array<VkPipelineColorBlendAttachmentState, 8> attachments_{};
    VkPipelineDynamicStateCreateInfo dynamic_{};
    std::array<VkDynamicState, 32> dynamic_states_{};
};

inline VkResult create_graphics_pipeline(VkDevice device, VkPipelineCache cache,
                                         const VkGraphicsPipelineCreateInfo& info,
                                         VkPipeline& pipeline) {
    return vkCreateGraphicsPipelines(device, cache, 1, &info, nullptr, &pipeline);
}

// Creates every item's `pipeline` from its `info` and sets its `result`; returns when all are done.
// `cache` must be one the driver synchronizes itself, which is the default.
template <class Items>
void create_graphics_pipelines(VkDevice device, VkPipelineCache cache, Items& items) {
    host::run_shared_tasks(static_cast<unsigned>(items.size()), [&](unsigned index) {
        auto& item = items[index];
        item.result = create_graphics_pipeline(device, cache, item.info.info(), item.pipeline);
    });
}

}   // namespace prosper::gpu
