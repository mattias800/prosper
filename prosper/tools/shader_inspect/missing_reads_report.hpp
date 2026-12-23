// missing_reads_report.hpp -- `shader_inspect --missing-reads`: every guest register the replayed
// module reads as zero because prosper holds no value for it
// (src/gpu/recompiler/rdna2_missing_register_reads.hpp), beside what the recorded launch registers
// say hardware loads there.
#pragma once

#include "gpu/diagnostics/refused_graphics_inputs.hpp"
#include "gpu/diagnostics/refused_shader_inputs.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/recompiler/rdna2_missing_register_reads.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace prosper::tools {

// The user SGPRs a graphics stage loads; the PS and GS registers have the same layout.
inline uint32_t recorded_user_sgprs(uint32_t rsrc2) {
    namespace P = agc::Pm4;
    return (rsrc2 >> P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_SHIFT &
            P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MASK) |
           (rsrc2 >> P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MSB_SHIFT & 1u) << 5;
}

// What the recorded registers say about SGPR `reg` at launch.
inline std::string recorded_launch_sgpr(const gpu::RefusedShaderInputs& inputs, int reg) {
    if (!inputs.graphics) {
        const auto& config = inputs.compute;
        const int users = static_cast<int>(config.user_sgprs.size());
        const int system =
            config.tgid_x_en + config.tgid_y_en + config.tgid_z_en + config.tg_size_en;
        return reg < users ? "user-data" : reg < users + system ? "system" : "past-known-system";
    }
    const auto& launch = inputs.graphics->launch;
    const bool pixel = inputs.stage == "ps";
    // An ES/NGG program is launched from the GS bank; the first eight SGPRs are system words.
    const uint32_t bank = pixel ? 2 : 0;
    const int base = pixel ? 0 : 8;
    if (!launch.observed || !(launch.rsrc2_available >> bank & 1u)) return "unrecorded";
    const uint32_t rsrc2 = launch.rsrc2[bank];
    const int users = static_cast<int>(recorded_user_sgprs(rsrc2));
    if (reg < base) return "system";
    if (reg >= base + users) return "past-user-data";
    const int word = reg - base;
    if (!(launch.available[bank] >> word & 1u)) return "user-data-unwritten";
    char text[40];
    std::snprintf(text, sizeof text, "user-data:0x%x", launch.user_data[bank][word]);
    return text;
}

inline void print_missing_reads(const gpu::RefusedShaderInputs& inputs,
                                const gpu::MissingRegisterReadCapture& capture) {
    for (const auto& read : capture.reads()) {
        const bool scalar = read.file == gpu::PlaceholderFile::Scalar;
        std::printf("missing-reads reg=%c%d pc=%u cause=%s launch=%s\n", scalar ? 's' : 'v',
                    read.reg, read.pc, gpu::missing_read_cause_name(read.cause),
                    scalar ? recorded_launch_sgpr(inputs, read.reg).c_str() : "-");
    }
    std::printf("missing-reads-end stage=%s reads=%zu\n", inputs.stage.c_str(),
                capture.reads().size());
}

}   // namespace prosper::tools
