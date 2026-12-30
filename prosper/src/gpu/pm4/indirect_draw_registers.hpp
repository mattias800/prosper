// indirect_draw_registers.hpp -- where an indirect draw's start values reach the shader.
#pragma once

#include <cstdint>

#include "gpu/pm4/pm4_registers.hpp"

namespace prosper::gpu {

// An indirect draw takes its start vertex, start index and start instance from guest memory. The
// command processor writes each one into the user-data register the packet names, and only there: the
// vertex and instance numbers a shader is launched with still count from zero, and a program that
// wants the start values adds the registers itself. A start value whose register is not named
// reaches nobody.
//
// Each member is an offset in the SH register file; 0 means the draw names no register.
struct IndirectDrawRegisters {
    uint32_t base_vertex = 0;
    uint32_t start_index = 0;   // DRAW_INDEX_INDIRECT only
    uint32_t start_instance = 0;
    uint32_t draw_number = 0;   // the *_MULTI packets only: which draw of the packet this one is

    [[nodiscard]] constexpr bool any() const {
        return base_vertex != 0 || start_index != 0 || start_instance != 0 || draw_number != 0;
    }

    // The register a packet's location word names, or 0 for one outside the user registers.
    static constexpr uint32_t user_register(uint32_t location) {
        const uint32_t first = agc::Pm4::SPI_SHADER_USER_DATA_GS_0;
        return location >= first && location < first + 32u ? location : 0u;
    }

    // From the ShaderDrawModifier sceAgcDcbDrawIndirect / sceAgcDcbDrawIndexIndirect take. Bits 0-2
    // say which values the shader wants; five bits each from 9, 14 and 19 number the user registers.
    // CONFIDENCE: HIGH. The console builds DRAW_INDEX_INDIRECT with START_INDX_LOC 0x8c + 8 for
    // 0x22222222 and START_INST_LOC 0x8c + 8 for 0x...44444444 (console_oracle,
    // agcbuild_DcbDraw*Indirect_*), and a live title's modifiers (0x40080005, 0x40180405, 0x40280805,
    // 0x40380c05, 0x40481005) number consecutive pairs with this layout: 0/1, 2/3, 4/5, 6/7, 8/9.
    static constexpr IndirectDrawRegisters from_modifier(uint64_t modifier) {
        const auto named = [modifier](uint32_t wanted_bit, uint32_t first_bit) -> uint32_t {
            if (((modifier >> wanted_bit) & 1u) == 0) return 0;
            return agc::Pm4::SPI_SHADER_USER_DATA_GS_0 +
                   static_cast<uint32_t>((modifier >> first_bit) & 0x1fu);
        };
        return {.base_vertex = named(0, 9),
                .start_index = named(1, 14),
                .start_instance = named(2, 19)};
    }

    // From the two location words of a hardware DRAW_INDIRECT / DRAW_INDEX_INDIRECT packet:
    // BASE_VTX_LOC and START_INDX_LOC, then START_INST_LOC and START_INDX_ENABLE. The console writes
    // 0x280 for a value nobody wants, which is outside the user registers.
    static constexpr IndirectDrawRegisters from_packet(uint32_t locations, uint32_t instance) {
        constexpr uint32_t kStartIndexEnable = 1u << 28;
        return {.base_vertex = user_register(locations & 0xffffu),
                .start_index =
                    (instance & kStartIndexEnable) != 0 ? user_register(locations >> 16u) : 0u,
                .start_instance = user_register(instance & 0xffffu)};
    }
};

}   // namespace prosper::gpu
