#pragma once
// What the game's texture heaps hold (gpu/resources/texture_heap.hpp), kept in step with guest memory:
// reads the T#s of a heap, uploads each texture once and follows later changes of either.
#include "gpu/resources/texture_heap.hpp"
#include "gpu/texture/texture_heap_vk.hpp"

#include <cstdint>
#include <memory>

namespace prosper::frontend::submit_renderer {

struct TextureHeapStats {
    uint64_t textures = 0;   // held now
    uint64_t uploads = 0;   // since the start, those of changed textures included
    uint64_t tables_read = 0;
    uint64_t same = 0;   // pages were written, but with the bytes they had
    uint64_t woken = 0;   // a program read a texture whose changes had not been followed
};

class TextureHeapContents {
public:
    TextureHeapContents(prosper::gpu::TextureHeapStore& store, bool (*can_sample_blocks)(VkFormat));
    ~TextureHeapContents();
    TextureHeapContents(const TextureHeapContents&) = delete;
    TextureHeapContents& operator=(const TextureHeapContents&) = delete;

    // Makes the images of the heap with `region` those that guest memory holds now, before the draws
    // that follow. `span` changes when guest memory may have changed; a heap is read once per span.
    // `drawn`: for a draw, whose programs do not say which elements they read.
    void refresh(uint32_t region, uint64_t span, bool drawn);
    TextureHeapStats stats() const;
    // Whether a program may read a texture that starts at `address`: it did, or draws use the heap.
    bool reads(uint64_t address) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}   // namespace prosper::frontend::submit_renderer
