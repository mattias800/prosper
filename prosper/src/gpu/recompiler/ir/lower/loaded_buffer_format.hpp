// The FORMAT and DST_SEL of a buffer descriptor that only the running shader knows.
#pragma once
#include <cstdint>
#include <functional>

namespace prosper::gpu {
struct SpirvCompute;
}

namespace prosper::gpu::ir {
class LoadedBufferFormat {
public:
    // `word3` is the descriptor's.
    LoadedBufferFormat(SpirvCompute& b, uint32_t word3);

    [[nodiscard]] uint32_t known() const { return known_; }   // as a bool
    [[nodiscard]] uint32_t bytes() const { return bytes_; }   // of an element

    // What result register `k` gets. `start` is the element's address modulo 4, and `load` gives the
    // dword that holds the byte so many bytes after it.
    uint32_t component(uint32_t k, uint32_t start,
                       const std::function<uint32_t(uint32_t)>& load) const;

private:
    [[nodiscard]] uint32_t field(uint32_t word, uint32_t offset, uint32_t bits) const;

    SpirvCompute& b;
    uint32_t word3, format, known_, bytes_, layout, kind, count, one;
};
}   // namespace prosper::gpu::ir
