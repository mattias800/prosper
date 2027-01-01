// A texture heap: a guest array of T#s that a shader indexes with a number only the GPU knows, too long
// for a binding per element (texture_table.hpp).
//
// The renderer keeps every texture of a heap in one descriptor set for the whole run. That set has an
// array of images per view shape and one buffer of slot numbers. Each heap owns a region of that buffer:
// entry `region + element` is the slot of the element's image in the array of the heap's shape. Slot 0
// is an image of zeros, which stands for an element that holds no texture.
//
// A second buffer has a word per entry too. A compute program sets the word of each entry it reads, so
// that the renderer knows which textures of a table with thousands anybody looks at. Programs of draws do
// not: a fragment program that writes memory loses the early depth test.
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

namespace prosper::gpu {
inline constexpr uint32_t kTextureHeapDescriptorSet = 3;
inline constexpr uint32_t kTextureHeapSlotsBinding = 0;
inline constexpr uint32_t kTextureHeapReadsBinding = 4;
// The binding of a shape's array of images is one more than its number.
enum class TextureHeapShape : uint32_t { Plane = 0, Planes = 1, Cube = 2 };
inline constexpr uint32_t kTextureHeapShapes = 3;
constexpr uint32_t texture_heap_images_binding(TextureHeapShape shape) {
    return 1u + static_cast<uint32_t>(shape);
}
// The shape an image instruction with dimension `mimg_dim` reads, if a heap may hold it.
constexpr std::optional<TextureHeapShape> texture_heap_shape(uint32_t mimg_dim) {
    switch (mimg_dim) {
        case 1: return TextureHeapShape::Plane;
        case 3: return TextureHeapShape::Cube;
        case 5: return TextureHeapShape::Planes;
        default: return std::nullopt;
    }
}

struct TextureHeap {
    uint64_t first = 0;   // guest address of element 0's T#
    uint32_t stride = 0, records = 0;
    TextureHeapShape shape = TextureHeapShape::Plane;
    bool operator==(const TextureHeap&) const = default;
};
// Of the slot buffer, 16 MiB. A game may declare a million elements and read the list in every shape,
// which takes a region for each (Ninja Gaiden 4).
inline constexpr uint32_t kTextureHeapSlotEntries = 1u << 22;
inline constexpr uint32_t kMaxTextureHeaps = 64;
inline constexpr uint32_t kMaxTextureHeapLevels = 16;   // what a T# can declare

// The region of `heap` in the slot buffer, which it keeps for the run: compiled modules hold the number.
// 0 when no renderer serves heaps, or there is no room for another.
uint32_t texture_heap_region(const TextureHeap& heap);
// The heap that owns `region`.
std::optional<TextureHeap> texture_heap_at(uint32_t region);

// Whether the device can index the arrays. The renderer says so once.
void serve_texture_heaps(bool served);
bool texture_heaps_served();
}   // namespace prosper::gpu
