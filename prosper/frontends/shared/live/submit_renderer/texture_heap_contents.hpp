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
};

class TextureHeapContents {
public:
    TextureHeapContents(prosper::gpu::TextureHeapStore& store, bool (*can_sample_blocks)(VkFormat));
    ~TextureHeapContents();
    TextureHeapContents(const TextureHeapContents&) = delete;
    TextureHeapContents& operator=(const TextureHeapContents&) = delete;

    // Makes the images of the heap with `region` those that guest memory holds now, before the draws
    // that follow. `span` changes when guest memory may have changed; a heap is read once per span.
    void refresh(uint32_t region, uint64_t span);
    TextureHeapStats stats() const;
    // Whether a texture of a heap starts at `address`.
    bool reads(uint64_t address) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}   // namespace prosper::frontend::submit_renderer
