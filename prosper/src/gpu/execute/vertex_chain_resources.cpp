// vertex_chain_resources.cpp -- one resource table for a vertex program that runs as two halves.
#include "gpu/execute/gpu_execute.hpp"

#include <cstdint>
#include <memory>
#include <utility>

namespace prosper::gpu {

std::shared_ptr<ShaderResourceTable>
merge_vertex_chain_resource_tables(const std::shared_ptr<ShaderResourceTable>& prolog,
                                   const std::shared_ptr<ShaderResourceTable>& main,
                                   uint32_t main_pc_offset) {
    if (!prolog && !main) return nullptr;
    auto merged = std::make_shared<ShaderResourceTable>();
    if (prolog) {
        merged->resources = prolog->resources;
        merged->vertices_per_instance = prolog->vertices_per_instance;
        merged->vertex_wave64 = prolog->vertex_wave64;
    }
    if (main) {
        merged->vertex_wave64 |= main->vertex_wave64;
        if (!merged->vertices_per_instance)
            merged->vertices_per_instance = main->vertices_per_instance;
        merged->resources.reserve(merged->resources.size() + main->resources.size());
        for (ShaderResource resource : main->resources) {
            if (resource.fetch_pc != 0xFFFFFFFFu) {
                if (resource.fetch_pc > UINT32_MAX - main_pc_offset) return nullptr;
                resource.fetch_pc += main_pc_offset;
            }
            merged->resources.push_back(std::move(resource));
        }
    }
    assign_convention_bindings(*merged, 2u);
    return merged;
}

}   // namespace prosper::gpu
