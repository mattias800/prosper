// A texture heap keeps one region of the slot buffer for the whole run (texture_heap.hpp).
#include "gpu/resources/texture_heap.hpp"

#include <gtest/gtest.h>

using namespace prosper::gpu;

// Ninja Gaiden 4 declares one list of a million T#s and reads it as cubes, as planes and as arrays.
TEST(TextureHeapRegions, AListOfAMillionHasARegionInEveryShape) {
    TextureHeap list{.first = 0x4077000540u, .stride = 32, .records = 1'000'000};
    EXPECT_EQ(texture_heap_region(list), 0u) << "nobody serves heaps yet";
    serve_texture_heaps(true);
    uint32_t end = 1;
    for (const auto shape :
         {TextureHeapShape::Cube, TextureHeapShape::Plane, TextureHeapShape::Planes}) {
        list.shape = shape;
        const uint32_t region = texture_heap_region(list);
        EXPECT_GE(region, end);
        EXPECT_LE(region + list.records, kTextureHeapSlotEntries);
        EXPECT_EQ(texture_heap_region(list), region) << "compiled modules hold the number";
        EXPECT_EQ(texture_heap_at(region), list);
        end = region + list.records;
    }
    list.first += 32;
    list.records = kTextureHeapSlotEntries;
    EXPECT_EQ(texture_heap_region(list), 0u);
    serve_texture_heaps(false);
}
