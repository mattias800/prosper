#include "gpu/diagnostics/draw_constant_watch.hpp"

#include "diagnostics/env_cache.hpp"
#include "gpu/memory/guest_readable.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace prosper::gpu {

std::optional<DrawConstantWatch::Selector> DrawConstantWatch::parse(const char* text) {
    if (!text) return std::nullopt;
    uint32_t numbers[3]{};
    for (int i = 0; i < 3; ++i) {
        if (*text < '0' || *text > '9') return std::nullopt;
        char* end = nullptr;
        const unsigned long long value = std::strtoull(text, &end, 0);
        if (value > UINT32_MAX || *end != (i < 2 ? ':' : '\0')) return std::nullopt;
        numbers[i] = static_cast<uint32_t>(value);
        text = end + 1;
    }
    const Selector selector{numbers[0], numbers[1], numbers[2]};
    if (!selector.words || selector.words > kMostWords || selector.offset % 4 ||
        uint64_t{selector.offset} + uint64_t{selector.words} * 4 > selector.buffer_bytes)
        return std::nullopt;
    return selector;
}

std::vector<uint32_t> DrawConstantWatch::changed(const ShaderResourceTable& resources) {
    for (const ShaderResource& resource : resources.resources) {
        if (resource.cls != ResourceClass::ConstantBuffer ||
            resource.size != selector_.buffer_bytes)
            continue;
        const uint32_t bytes = selector_.words * 4;
        const uint8_t* source = nullptr;
        if (resource.host_data) {
            if (uint64_t{selector_.offset} + bytes > resource.host_data_size) continue;
            source = resource.host_data + selector_.offset;
        } else {
            const uint64_t address = resource.gpu_addr + selector_.offset;
            if (!guest_readable(address, bytes)) continue;
            source = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(address));
        }
        std::vector<uint32_t> now(selector_.words);
        std::memcpy(now.data(), source, bytes);
        const std::lock_guard<std::mutex> lock(mutex_);
        if (now == last_) return {};
        return last_ = now;
    }
    return {};
}

void watch_draw_constants(uint64_t program, const ShaderResourceTable* resources) {
    static DrawConstantWatch* const watch = [] {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): process-lifetime read of a diagnostic switch
        const char* const text = PROSPER_ENV_VALUE("PROSPER_WATCH_CONSTANTS");
        if (!text) return static_cast<DrawConstantWatch*>(nullptr);
        const auto selector = DrawConstantWatch::parse(text);
        std::fprintf(stderr, "[constants] %s: %s\n", text,
                     selector ? "watched"
                              : "NOT watched, expected <buffer bytes>:<offset>:<words>");
        return selector ? new DrawConstantWatch(*selector) : nullptr;
    }();
    if (!watch || !resources) return;
    const std::vector<uint32_t> values = watch->changed(*resources);
    if (values.empty()) return;
    constexpr uint32_t kMostLines = 20000;
    static std::atomic<uint32_t> lines{0};
    if (lines.fetch_add(1, std::memory_order_relaxed) >= kMostLines) return;
    static const auto start = std::chrono::steady_clock::now();
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::string text;
    for (const uint32_t word : values) {
        char one[48];
        std::snprintf(one, sizeof one, " %g(%08x)", static_cast<double>(std::bit_cast<float>(word)),
                      word);
        text += one;
    }
    std::fprintf(stderr, "[constants] +%.2fs ps=0x%llx:%s\n", seconds,
                 static_cast<unsigned long long>(program), text.c_str());
}

}   // namespace prosper::gpu
