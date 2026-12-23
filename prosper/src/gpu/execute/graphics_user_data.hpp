// graphics_user_data.hpp -- gives a graphics stage's table the draw's user SGPR words, when its
// program reads any of them as a value (gpu/resources/graphics_user_data.hpp).
#pragma once

#include "gpu/resources/graphics_user_data.hpp"   // IWYU pragma: export

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace prosper::gpu {
struct AgcShaderHeader;
struct DecodedShader;
struct GpuState;
struct ShaderResourceTable;

// The answer for a program on its own. Opaque; one lives beside each decoded program.
struct GraphicsValueWordsMemo;
std::shared_ptr<GraphicsValueWordsMemo> make_graphics_value_words_memo();

// The programs of one stage: `main` is the second half of a vertex chain and null without one.
// It lives for one call, and copies no owner: it is built for every stage of every draw.
struct GraphicsStageProgram {
    const std::shared_ptr<const DecodedShader>& code;
    const std::shared_ptr<const DecodedShader>& main;
    size_t prolog_dwords = 0;   // the part of `code` that runs before `main`
    const AgcShaderHeader* header = nullptr;   // of a vertex stage: its declared user-data range
};

// The wave size of a pixel shader is the draw's; the vertex shell has one.
enum class GraphicsValueStage { Vertex, PixelWave64, PixelWave32 };

// Bit i: the stage reads its user SGPR i as a value. Solved once per program, or per chain.
uint32_t graphics_value_words(const GraphicsStageProgram&, GraphicsValueStage);
// The same for one code stream, solved at every call. For tools.
uint32_t graphics_value_words(std::span<const uint32_t> code, GraphicsValueStage);

// The resource with these words, at the first binding above the table's others.
void append_graphics_user_data(ShaderResourceTable&, std::span<const uint32_t> words, bool pixel);

// Appends the resource to `table`, and creates the table when there is none. The other bindings
// keep their numbers. A table that is empty refuses its draw, and stays empty.
void attach_graphics_user_data(std::shared_ptr<ShaderResourceTable>& table, const GpuState&,
                               const GraphicsStageProgram&, GraphicsValueStage);
}   // namespace prosper::gpu
