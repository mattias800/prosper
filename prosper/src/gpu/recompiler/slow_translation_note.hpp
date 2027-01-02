// Says which program kept a thread busy with its translation, and how many passes that
// took. Half a second is a hitch that is worth a line. The time of all programs together is in
// the shader-compile alarm (src/diagnostics/perf).
#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace prosper::gpu {
class SlowTranslationNote {
public:
    explicit SlowTranslationNote(uint64_t program);
    ~SlowTranslationNote();
    SlowTranslationNote(const SlowTranslationNote&) = delete;
    SlowTranslationNote& operator=(const SlowTranslationNote&) = delete;
    // Another pass over a body of the program of this thread's note begins: a further attempt at all of
    // it, or the next part of one.
    static void pass(size_t instructions);
    // One line without its end, or nothing for a translation that took less than half a second.
    std::string text(std::chrono::duration<double> took) const;

private:
    uint64_t program_;
    SlowTranslationNote* previous_;
    std::chrono::steady_clock::time_point begin_ = std::chrono::steady_clock::now();
    size_t instructions_ = 0;
    uint32_t passes_ = 0;
    std::string starts_;   // of the passes, in seconds from the begin
};
}   // namespace prosper::gpu
