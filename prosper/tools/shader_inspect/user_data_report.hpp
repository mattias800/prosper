// user_data_report.hpp -- the user SGPRs a recorded graphics program reads as values
// (gpu/resources/graphics_user_data.hpp): whether the recording holds the buffer that supplies
// them, and `shader_inspect --supply-user-data`, which builds it from the recorded registers.
#pragma once

#include "gpu/diagnostics/refused_graphics_inputs.hpp"
#include "gpu/diagnostics/refused_shader_inputs.hpp"
#include "gpu/execute/graphics_user_data.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "missing_reads_report.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace prosper::tools {

// Zero for a stage that has its own launch values: compute, and an NGG subgroup.
inline uint32_t recorded_value_words(const gpu::RefusedShaderInputs& inputs) {
    using Compiler = gpu::RefusedGraphicsCompiler;
    if (!inputs.graphics) return 0;
    const auto& g = *inputs.graphics;
    std::vector<uint32_t> code = g.invocation.code;
    if (g.selector == Compiler::VertexChain) {
        const auto prolog = gpu::rdna2_vertex_prolog_info(code.data(), code.size());
        if (!prolog.valid) return 0;
        code.resize(prolog.prefix_dwords);
        code.insert(code.end(), g.chain.begin(), g.chain.end());
    } else if (g.selector != Compiler::Vertex && g.selector != Compiler::Fragment) {
        return 0;
    }
    return gpu::graphics_value_words(
        code, g.selector != Compiler::Fragment ? gpu::GraphicsValueStage::Vertex
              : g.invocation.wave32            ? gpu::GraphicsValueStage::PixelWave32
                                               : gpu::GraphicsValueStage::PixelWave64);
}

// Adds the buffer to a recording made before it existed. False when the recording has no use for
// it, or does not say what the launch loads. Prints a line when the recorded count is zero.
inline bool supply_recorded_user_data(gpu::RefusedShaderInputs& inputs) {
    if (!recorded_value_words(inputs)) return false;
    auto supplied = std::make_shared<gpu::RefusedGraphicsInputs>(*inputs.graphics);
    auto& invocation = supplied->invocation;
    const bool pixel = inputs.stage == "ps";
    const uint32_t bank = pixel ? 2 : 0;
    const auto& launch = supplied->launch;
    if (gpu::graphics_user_data(&invocation.resources) || !launch.observed ||
        !(launch.rsrc2_available >> bank & 1u) ||
        (invocation.has_resources && invocation.resources.resources.empty()))
        return false;
    const uint32_t count = recorded_user_sgprs(launch.rsrc2[bank]);
    if (!count) {
        std::printf("inputs-user-data-not-supplied reason=recorded-user-sgpr-count-zero%s\n",
                    pixel ? ""
                          : " (the live draw then uses the range the program's header declares, "
                            "which a recording does not hold)");
        return false;
    }
    if (count > launch.user_data[bank].size()) return false;
    gpu::append_graphics_user_data(invocation.resources, {launch.user_data[bank].data(), count},
                                   pixel);
    const auto& bytes = invocation.resources.owned_host_data.back();
    gpu::CompileCaseBlob blob;
    blob.size = bytes->size();
    blob.bytes = bytes;
    gpu::CompileCaseResourceBacking backing;
    backing.host.blob = static_cast<uint32_t>(invocation.blobs.size());
    invocation.blobs.push_back(std::move(blob));
    invocation.backing.push_back(std::move(backing));
    invocation.has_resources = true;
    inputs.graphics = std::move(supplied);
    return true;
}

// Silent for a program that reads no user SGPR as a value.
inline void print_user_data(const gpu::RefusedShaderInputs& inputs, bool from_registers) {
    const uint32_t wanted = recorded_value_words(inputs);
    if (!wanted) return;
    std::string names;
    const uint32_t base =
        inputs.stage == "ps" ? gpu::kPixelUserSgprBase : gpu::kMergedVertexUserSgprBase;
    for (uint32_t word = 0; word < gpu::kMaxGraphicsUserWords; ++word)
        if (wanted >> word & 1u)
            names += (names.empty() ? "s" : ",s") + std::to_string(base + word);
    const auto& invocation = inputs.graphics->invocation;
    const uint32_t held =
        invocation.has_resources ? gpu::graphics_user_words(&invocation.resources) : 0;
    std::printf("inputs-user-data values=%s words=%u source=%s\n", names.c_str(), held,
                !held            ? "none"
                : from_registers ? "recorded-registers"
                                 : "recorded-table");
}

}   // namespace prosper::tools
