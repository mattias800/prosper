// PROSPER_WATCH_CONSTANTS=<buffer bytes>:<byte offset>:<words> -- logs the constants a pixel shader is
// given, each time they change. A black or blown-out picture can be what the game asked for: its fade,
// its exposure, a flag. The values over time tell that from a defect in prosper.
//
// The buffer is named by its size, because a program's address differs from run to run. Take size and
// offset from a frame bundle (`gpu_replay --inspect-only` and the program's own loads).
#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

namespace prosper::gpu {

struct ShaderResourceTable;

class DrawConstantWatch {
public:
    struct Selector {
        uint32_t buffer_bytes = 0, offset = 0, words = 0;
    };
    static constexpr uint32_t kMostWords = 16;

    // Nullopt for anything but three positive whole numbers (the offset may be 0) that name whole words
    // inside the buffer.
    static std::optional<Selector> parse(const char* text);

    explicit DrawConstantWatch(Selector selector) : selector_(selector) {}

    // The values when a buffer of that size is among the table's constants and they differ from the
    // last ones seen; else empty.
    std::vector<uint32_t> changed(const ShaderResourceTable& resources);

private:
    Selector selector_;
    std::mutex mutex_;
    std::vector<uint32_t> last_;
};

// Logs to stderr, at most kMostLines lines. Nothing without the switch.
void watch_draw_constants(uint64_t program, const ShaderResourceTable* resources);

}   // namespace prosper::gpu
