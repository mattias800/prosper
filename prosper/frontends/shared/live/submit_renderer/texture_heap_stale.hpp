#pragma once
// Which textures of the heaps show old bytes: the renderer drew their picture, and a heap has what
// guest memory holds, which does not have that picture. `[texture-heap] stale` names each once, and a
// line at exit counts the draws that went unseen.
namespace prosper::frontend::submit_renderer {
class TextureHeapContents;
void note_stale_heap_textures(const TextureHeapContents& contents);
}   // namespace prosper::frontend::submit_renderer
