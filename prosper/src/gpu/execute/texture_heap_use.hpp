// The image instructions whose texture comes from a texture heap (resources/texture_heap.hpp).
#pragma once
#include <cstdint>
#include <span>

namespace prosper::gpu {
struct ShaderResourceTable;
struct SrtUse;
inline constexpr int kTextureHeapUse = 7;   // SrtUse::kind

// Adds one resource for each such instruction among `uses` for which a renderer serves the heap.
void add_texture_heaps(ShaderResourceTable& table, std::span<const SrtUse> uses);
// Whether `use` is one element of a table that add_texture_heaps() gave a heap, or the heap itself.
bool texture_heap_serves(const ShaderResourceTable& table, const SrtUse& use);
}   // namespace prosper::gpu
