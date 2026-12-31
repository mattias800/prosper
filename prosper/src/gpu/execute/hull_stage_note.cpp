#include "gpu/execute/hull_stage_note.hpp"
#include "gpu/diagnostics/refused_shader_dump.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/pm4/command_processor.hpp"
#include "gpu/pm4/pm4_registers.hpp"

#include <cstddef>
#include <cstdio>
#include <mutex>
#include <set>
#include <string>

namespace prosper::gpu {
namespace {
void append_set_registers(std::string& text, const char* file, const RegisterFile& registers,
                          uint32_t first, uint32_t last) {
    for (uint32_t offset = first; offset <= last; ++offset) {
        const auto at = registers.find(offset);
        if (at == registers.end()) continue;
        char item[48];
        std::snprintf(item, sizeof item, " %s%03x=%08x", file, offset, at->second);
        text += item;
    }
}
}   // namespace

void note_hull_stage(const GpuState& state, uint64_t hs_address, uint64_t es_address) {
    namespace P = prosper::agc::Pm4;
    constexpr size_t kMaxPrograms = 32;
    static std::mutex mutex;
    static std::set<uint64_t> noted;
    if (!hs_address) return;
    {
        const std::lock_guard lock(mutex);
        if (noted.size() >= kMaxPrograms || !noted.insert(hs_address).second) return;
    }
    std::string text;
    append_set_registers(text, "sh", state.sh, P::SPI_SHADER_PGM_CHKSUM_HS,
                         P::SPI_SHADER_USER_DATA_HS_0 + 31u);
    append_set_registers(text, "sh", state.sh, P::SPI_SHADER_PGM_LO_LS, P::SPI_SHADER_PGM_HI_LS);
    append_set_registers(text, "cx", state.cx, 0x286u, 0x287u);   // VGT_HOS_MAX/MIN_TESS_LEVEL
    append_set_registers(text, "cx", state.cx, P::VGT_TESS_DISTRIBUTION, P::VGT_TF_PARAM);
    append_set_registers(text, "uc", state.uc, P::VGT_HS_OFFCHIP_PARAM - 2u,
                         P::VGT_TF_MEMORY_BASE + 4u);
    std::fprintf(stderr, "[hull-stage] hs=0x%llx es=0x%llx%s\n",
                 static_cast<unsigned long long>(hs_address),
                 static_cast<unsigned long long>(es_address), text.c_str());
    const size_t dwords = native_shader_source_dwords(hs_address, kMaxShaderDwords);
    if (dwords)
        note_refused_shader("hs", hs_address,
                            // NOLINTNEXTLINE(performance-no-int-to-ptr): a guest address
                            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(hs_address)),
                            dwords, "es=" + std::to_string(es_address) + text);
}
}   // namespace prosper::gpu
