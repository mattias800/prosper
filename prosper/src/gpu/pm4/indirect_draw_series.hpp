// indirect_draw_series.hpp -- DRAW_INDIRECT_MULTI and DRAW_INDEX_INDIRECT_MULTI: one packet, many draws.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include "gpu/pm4/indirect_draw_registers.hpp"

namespace prosper::gpu {

// The arguments of draw N lie N strides after those of draw 0. The guest may keep the number of draws
// in memory, where a culling pass writes it; the packet's own count is then the most there can be.
struct IndirectDrawSeries {
    uint32_t max_draws = 0;
    uint32_t stride = 0;
    uint64_t count_addr = 0;   // 0: the packet's count is the count

    [[nodiscard]] constexpr bool present() const { return max_draws != 0 || stride != 0; }
};

// The nine words after the header, as the console builds them (console_oracle,
// agcbuild_DcbDraw*IndirectMulti_*): argument offset, the two location words of the single draw, the
// draw-number word, count, count address (two words), stride, draw initiator.
inline constexpr size_t kIndirectSeriesWords = 9;
inline constexpr uint32_t kNoUserRegister = 0x280;   // what the console writes for "nobody wants it"

namespace indirect_series_detail {
constexpr uint32_t kDrawNumberEnable = 1u << 31;
constexpr uint32_t kCountInMemory = 1u << 30;
constexpr uint32_t kStartIndexEnable = 1u << 28;
}   // namespace indirect_series_detail

constexpr std::array<uint32_t, kIndirectSeriesWords>
encode_indirect_series(uint32_t offset, const IndirectDrawRegisters& registers,
                       const IndirectDrawSeries& series, bool indexed) {
    using namespace indirect_series_detail;
    const auto location = [](uint32_t reg) { return reg != 0 ? reg : kNoUserRegister; };
    return {offset,
            location(registers.base_vertex) | (registers.start_index << 16),
            location(registers.start_instance) |
                (registers.start_index != 0 ? kStartIndexEnable : 0u),
            location(registers.draw_number) |
                (registers.draw_number != 0 ? kDrawNumberEnable : 0u) |
                (series.count_addr != 0 ? kCountInMemory : 0u),
            series.max_draws,
            static_cast<uint32_t>(series.count_addr),
            static_cast<uint32_t>(series.count_addr >> 32u),
            series.stride,
            indexed ? 0u : 2u};
}

struct DecodedIndirectSeries {
    uint32_t offset = 0;
    IndirectDrawRegisters registers;
    IndirectDrawSeries series;
};

constexpr std::optional<DecodedIndirectSeries>
decode_indirect_series(std::span<const uint32_t> words, bool indexed) {
    using namespace indirect_series_detail;
    if (words.size() != kIndirectSeriesWords) return std::nullopt;
    DecodedIndirectSeries out;
    out.offset = words[0];
    out.registers = IndirectDrawRegisters::from_packet(words[1], words[2]);
    if (!indexed) out.registers.start_index = 0;
    if ((words[3] & kDrawNumberEnable) != 0)
        out.registers.draw_number = IndirectDrawRegisters::user_register(words[3] & 0xffffu);
    out.series.max_draws = words[4];
    if ((words[3] & kCountInMemory) != 0)
        out.series.count_addr = (words[5] | (uint64_t{words[6]} << 32u)) & ~uint64_t{3};
    out.series.stride = words[7];
    return out;
}

}   // namespace prosper::gpu
