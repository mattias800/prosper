// image_compares.hpp -- which kept images were compared with guest memory byte by byte before use.
//
// A dispatch may use an image again when guest memory still holds what it was filled from. The journal
// of GPU writes or a write watch says so for nothing; otherwise the whole image is compared. The run
// ends with the images that cost most ([image-compares]).
#pragma once
#include <cstdint>

namespace prosper::frontend {

struct ImageCompare {
    uint64_t address = 0, bytes = 0;
    uint32_t width = 0, height = 0, depth = 0;
    bool storage = false, unchanged = false;
    // What the write watch said: 'n' there was none, 'd' written since, 'u' it could not tell.
    char watch = 'n';
};
void note_image_compare(const ImageCompare& compare);

}   // namespace prosper::frontend
