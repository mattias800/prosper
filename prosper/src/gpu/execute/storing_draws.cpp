#include "gpu/execute/storing_draws.hpp"

#include "diagnostics/env_cache.hpp"
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/diagnostics/lost_draw_programs.hpp"
#include "gpu/execute/draw_index_source.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/ngg_draw_admission.hpp"
#include "gpu/execute/ngg_draw_indices.hpp"
#include "gpu/execute/ngg_live_draw.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/pm4/vgt_shader_stages.hpp"
#include "gpu/recompiler/vertex_store_program.hpp"
#include "gpu/state/pixel_shader_effect.hpp"
#include "gpu/state/render_state.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace prosper::gpu {
namespace {
namespace P = prosper::agc::Pm4;
using Registers = VertexStoreRegisters;

uint32_t reg(const RegisterFile& file, uint32_t offset) {
    const auto at = file.find(offset);
    return at == file.end() ? 0u : at->second;
}

// A program made here. It stays, because its address is its name everywhere else.
class MadeProgram {
public:
    explicit MadeProgram(const std::vector<uint32_t>& words) : header_{} {
        const size_t bytes = words.size() * sizeof(uint32_t);
        code_.reset(static_cast<uint32_t*>(::operator new(bytes, kAlign)));
        std::memcpy(code_.get(), words.data(), bytes);
        header_.code = code_.get();
        header_.header_size = sizeof header_;
        header_.shader_size = static_cast<uint32_t>(bytes);
    }
    [[nodiscard]] uint64_t address() const { return reinterpret_cast<uintptr_t>(code_.get()); }
    [[nodiscard]] const AgcShaderHeader& header() const { return header_; }

private:
    static constexpr std::align_val_t kAlign{256};   // COMPUTE_PGM_LO names it in these steps
    struct Free {
        void operator()(uint32_t* at) const { ::operator delete(at, kAlign); }
    };
    std::unique_ptr<uint32_t, Free> code_;
    AgcShaderHeader header_;
};

struct SourceProgram {
    std::shared_ptr<const std::vector<uint32_t>> words;
    bool stores = false;
    uint32_t user_data_end = 0;   // of the range its header declares, in registers
    struct Made {
        VertexStoreLaunch launch;
        std::unique_ptr<MadeProgram> program;
        const char* refusal = nullptr;
    };
    std::vector<Made> made;
};

class Programs {
public:
    // The program at an address as it is now: its memory may hold another one by the next draw.
    SourceProgram* at(uint64_t address) {
        const auto* header =
            static_cast<const AgcShaderHeader*>(prosper_agc_shader_header_for_code(address));
        const size_t dwords = header ? registered_shader_dwords(*header, address) : 0;
        if (!dwords) return nullptr;
        const std::span code(reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(address)),
                             dwords);
        const uint32_t range_end = declared_range_end(*header);
        const auto same = [&](const SourceProgram& program) {
            return program.user_data_end == range_end && std::ranges::equal(*program.words, code);
        };
        if (known_.size() >= kMostAddresses) known_.clear();
        SourceProgram*& known = known_[address];
        if (known && same(*known)) return known;
        // One for each text: a game that moves its programs around makes no new ones here.
        uint64_t hash = code.size();
        for (const uint32_t word : code) hash = (hash ^ word) * 0x100000001b3ull;
        auto& versions = by_text_[hash];
        for (const auto& version : versions)
            if (same(*version)) return known = version.get();
        auto& added = versions.emplace_back(std::make_unique<SourceProgram>());
        added->words = std::make_shared<const std::vector<uint32_t>>(code.begin(), code.end());
        added->stores = program_stores_to_memory(*added->words);
        added->user_data_end = range_end;
        return known = added.get();
    }
    const SourceProgram::Made& made(SourceProgram& source, const VertexStoreLaunch& launch) {
        for (const auto& made : source.made)
            if (made.launch.guest_user_registers == launch.guest_user_registers &&
                made.launch.indexed == launch.indexed && made.launch.wave32 == launch.wave32)
                return made;
        const VertexStoreProgram program = vertex_program_as_dispatch(*source.words, launch);
        auto& added = source.made.emplace_back();
        added.launch = launch;
        added.refusal = program.refusal;
        if (!program.refusal) {
            added.program = std::make_unique<MadeProgram>(program.words);
            headers_[added.program->address()] = &added.program->header();
        }
        return added;
    }
    [[nodiscard]] const AgcShaderHeader* header(uint64_t address) const {
        const auto found = headers_.find(address);
        return found == headers_.end() ? nullptr : found->second;
    }

private:
    static uint32_t declared_range_end(const AgcShaderHeader& header) {
        const auto at = reinterpret_cast<uintptr_t>(header.specials);
        return at && guest_readable(at, sizeof(AgcShaderSpecials))
                   ? header.specials->user_data_range_end
                   : 0;
    }
    static constexpr size_t kMostAddresses = 4096;
    std::map<uint64_t, SourceProgram*> known_;
    std::map<uint64_t, std::vector<std::unique_ptr<SourceProgram>>> by_text_;
    std::map<uint64_t, const AgcShaderHeader*> headers_;
};

std::mutex& programs_mutex() {
    static std::mutex mutex;
    return mutex;
}
Programs& programs() {
    static Programs all;
    return all;
}

bool shows_nothing(const GpuState& state) {
    // The masks alone settle it for nearly every draw.
    if (reg(state.cx, P::CB_TARGET_MASK) & reg(state.cx, P::CB_SHADER_MASK)) return false;
    const ResolvedPipelineState pipeline = resolve_pipeline_state(extract_render_state(state));
    return !has_depth_stencil_side_effect(pipeline) &&
           std::ranges::none_of(pipeline.color_targets,
                                [](const auto& target) { return target.write_mask != 0; });
}

// The index buffer as the entry reads it: one number per record.
std::array<uint32_t, 4> index_buffer(uint64_t address, uint32_t count, uint32_t element_bytes) {
    constexpr uint32_t kUint8 = 5, kUint16 = 11, kUint32 = 20, kIdentity = 0xfac;
    const uint32_t format = element_bytes == 4 ? kUint32 : element_bytes == 2 ? kUint16 : kUint8;
    return {static_cast<uint32_t>(address),
            static_cast<uint32_t>(address >> 32u & 0xffffu) | element_bytes << 16u, count,
            format << 12u | kIdentity};
}

struct Converted {
    GpuState::Dispatch dispatch;   // without groups where no primitive is complete
    const char* refusal = nullptr;
};

// The vertices of complete primitives: the hardware drops the rest of a list.
uint32_t complete_vertices(const GpuState& state, uint32_t count) {
    constexpr uint32_t kLines = 2, kTriangles = 4;
    const uint32_t type =
        reg(state.uc, P::VGT_PRIMITIVE_TYPE) & P::VGT_PRIMITIVE_TYPE_PRIM_TYPE_MASK;
    return type == kTriangles ? count - count % 3 : type == kLines ? count - count % 2 : count;
}

// Whether an index cuts a strip. It names no vertex, so a dispatch would run one too many.
bool has_restart_index(const GpuState& state, const DrawIndexSource& indices, uint32_t count) {
    const NggIndexRestart restart = read_ngg_index_restart(state);
    if (!restart.enabled) return false;
    const uint64_t bytes = uint64_t{count} * indices.element_bytes;
    if (bytes > UINT32_MAX || !guest_readable(indices.addr, static_cast<uint32_t>(bytes)))
        return true;
    const auto* at = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(indices.addr));
    const uint32_t cut = indices.element_bytes == 4
                             ? restart.value
                             : restart.value & ((1u << (8 * indices.element_bytes)) - 1);
    for (uint32_t i = 0; i < count; ++i, at += indices.element_bytes) {
        uint32_t index = 0;
        std::memcpy(&index, at, indices.element_bytes);
        if (index == cut) return true;
    }
    return false;
}

// The user registers that the program starts with. More than it reads do no harm.
uint32_t user_registers(const GpuState& state, const SourceProgram& source, bool wave32) {
    const uint32_t count =
        gs_loaded_user_sgprs(reg(state.sh, P::SPI_SHADER_PGM_RSRC2_GS), source.user_data_end);
    const uint32_t all = std::max(count, source.user_data_end);
    return all <= Registers::kMostGuestUser
               ? all
               : ngg_program_user_sgprs(source.words, count, source.user_data_end, wave32);
}

Converted convert(const GpuState::Draw& draw, const GpuState& state, SourceProgram& source) {
    const VgtShaderStages stages{reg(state.cx, P::VGT_SHADER_STAGES_EN)};
    if (!stages.primgen_enabled() || stages.gs_enabled())
        return {{}, "stores-without-target:geometry-stage"};
    if (draw.indirect || draw.series_count_addr) return {{}, "stores-without-target:indirect"};
    DrawIndexSource indices;
    if (draw.indexed) {
        indices = resolve_draw_index_source(state, draw, draw.index_count, 0);
        if (!indices.addr || !indices.element_bytes)
            return {{}, "stores-without-target:index-buffer"};
        if (has_restart_index(state, indices, draw.index_count))
            return {{}, "stores-without-target:primitive-restart"};
    }
    const uint32_t count = complete_vertices(state, draw.index_count);
    if (!count) return {};
    VertexStoreLaunch launch;
    launch.indexed = draw.indexed;
    launch.wave32 = stages.gs_wave32();
    launch.guest_user_registers = user_registers(state, source, launch.wave32);
    uint32_t user_data[2] = {};
    if (!read_ngg_user_data_address(state, user_data))
        if (const auto pc = program_reads_user_data_address(*source.words)) {
            static std::atomic<uint32_t> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < 8)
                std::fprintf(
                    stderr,
                    "[storing-draws] a program reads the address of its user data at pc %u, "
                    "but no register has given one\n",
                    *pc);
            return {{}, "stores-without-target:user-data-address"};
        }
    const SourceProgram::Made& made = programs().made(source, launch);
    if (made.refusal) return {{}, made.refusal};

    auto registers = std::make_shared<GpuState>(state);
    registers->draws.clear();
    registers->dispatches.clear();
    RegisterFile& sh = registers->sh;
    const uint64_t code = made.program->address();
    const uint32_t users = Registers::kGuestUser + launch.guest_user_registers;
    sh.set(P::COMPUTE_PGM_LO, static_cast<uint32_t>(code >> 8u));
    sh.set(P::COMPUTE_PGM_HI, static_cast<uint32_t>(code >> 40u));
    // Both stages keep the float mode, IEEE and clamp bits at the same place.
    sh.set(P::COMPUTE_PGM_RSRC1, reg(state.sh, P::SPI_SHADER_PGM_RSRC1_GS) & 0x00bfffffu);
    sh.set(P::COMPUTE_PGM_RSRC2, users << P::COMPUTE_PGM_RSRC2_USER_SGPR_SHIFT |
                                     1u << P::COMPUTE_PGM_RSRC2_TGID_X_EN_SHIFT |
                                     1u << P::COMPUTE_PGM_RSRC2_TGID_Y_EN_SHIFT);
    sh.set(P::COMPUTE_PGM_RSRC3, 0u);
    sh.set(P::COMPUTE_NUM_THREAD_X, launch.lanes());
    sh.set(P::COMPUTE_NUM_THREAD_Y, 1u);
    sh.set(P::COMPUTE_NUM_THREAD_Z, 1u);
    std::array<uint32_t, Registers::kGuestUser> own{};
    if (draw.indexed)
        std::ranges::copy(index_buffer(indices.addr, count, indices.element_bytes),
                          own.begin() + Registers::kIndexBuffer);
    own[launch.indexed ? Registers::kIndexedUserDataLow : Registers::kUserDataLow] = user_data[0];
    own[launch.indexed ? Registers::kIndexedUserDataHigh : Registers::kUserDataHigh] = user_data[1];
    own[Registers::kVertexCount] = count;
    own[Registers::kVertexOffset] = draw.has_vertex_offset_override
                                        ? static_cast<uint32_t>(draw.indirect_vertex_offset)
                                        : extract_render_state(state).ge_indx_offset;
    for (uint32_t i = 0; i < own.size(); ++i) sh.set(P::COMPUTE_USER_DATA_0 + i, own[i]);
    for (uint32_t i = 0; i < launch.guest_user_registers; ++i)
        sh.set(P::COMPUTE_USER_DATA_0 + Registers::kGuestUser + i,
               reg(state.sh, P::SPI_SHADER_USER_DATA_GS_0 + i));

    Converted out;
    out.dispatch.threads_x = (count + launch.lanes() - 1) / launch.lanes();
    out.dispatch.threads_y = draw.instance_count;
    out.dispatch.threads_z = 1;
    out.dispatch.modifier =
        launch.wave32 ? 1ull << P::COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_SHIFT : 0ull;
    out.dispatch.state = std::move(registers);
    out.dispatch.command_order = draw.command_order;
    return out;
}
}   // namespace

void run_storing_draws_as_dispatches(GpuState& submit) {
    if (submit.draws.empty() || PROSPER_ENV_ON("PROSPER_NO_STORING_DRAWS")) return;
    const std::scoped_lock lock(programs_mutex());
    const size_t dispatches = submit.dispatches.size();
    std::vector<GpuState::Draw> kept;
    size_t taken = 0;
    for (size_t i = 0; i < submit.draws.size(); ++i) {
        GpuState::Draw& draw = submit.draws[i];
        const auto stays = [&] {
            if (taken) kept.push_back(std::move(draw));
        };
        // A draw without a state of its own takes the submit's, which is that of its end.
        // The counts of an indirect draw come later.
        if (!draw.state || (!draw.indirect && (!draw.index_count || !draw.instance_count)) ||
            !shows_nothing(*draw.state)) {
            stays();
            continue;
        }
        const RenderState render = extract_render_state(*draw.state);
        SourceProgram* const vertex = render.es_addr ? programs().at(render.es_addr) : nullptr;
        SourceProgram* const pixel = render.ps_addr ? programs().at(render.ps_addr) : nullptr;
        // The program of an earlier draw may still be bound: one that is wanted for its stores asks for it.
        if (pixel && pixel->stores && !pixel_shader_cannot_affect_draw(*draw.state, true)) {
            const bool both = vertex && vertex->stores;
            RenderState alone = render;
            if (both || !draw_without_targets(alone)) {
                static std::atomic<int> reports{0};
                if (!both && reports.fetch_add(1) < 16)
                    std::fprintf(stderr,
                                 "[storing-draw] ps=0x%llx has no target to take its size from: "
                                 "scissor=%d (%d,%d)-(%d,%d)\n",
                                 static_cast<unsigned long long>(render.ps_addr),
                                 render.has_scissor, render.scissor_left, render.scissor_top,
                                 render.scissor_right, render.scissor_bottom);
                note_lost_draw_program("ps", render.ps_addr,
                                       both ? "stores-without-target:both-programs"
                                            : "stores-without-target:no-scissor");
            } else {
                draw.only_pixels_store = true;
            }
        }
        if (!vertex || !vertex->stores) {
            stays();
            continue;
        }
        Converted converted = convert(draw, *draw.state, *vertex);
        if (converted.refusal || !converted.dispatch.threads_x) {
            if (converted.refusal) note_lost_draw_program("es", render.es_addr, converted.refusal);
            stays();
            continue;
        }
        if (!taken++)
            kept.assign(std::make_move_iterator(submit.draws.begin()),
                        std::make_move_iterator(submit.draws.begin() + static_cast<long>(i)));
        submit.dispatches.push_back(std::move(converted.dispatch));
    }
    if (!taken) return;
    submit.draws = std::move(kept);
    std::ranges::inplace_merge(submit.dispatches,
                               submit.dispatches.begin() + static_cast<long>(dispatches), {},
                               &GpuState::Dispatch::command_order);
}

bool draw_without_targets(RenderState& render) {
    // The pass has that size and no image at all. Nanite draws its virtual shadow maps, whose pages lie
    // anywhere in a pool, with a scissor of 16384.
    constexpr int32_t kLargest = 16384;   // maxFramebufferWidth of desktop devices
    if (!render.has_scissor || render.scissor_right <= 0 || render.scissor_bottom <= 0 ||
        render.scissor_right > kLargest || render.scissor_bottom > kLargest)
        return false;
    render.color_targets = {};
    render.color0_base = render.color1_base = 0;
    render.color0_format = render.color1_format = 0;
    render.color1_width = render.color1_height = 0;
    render.color0_has_clear = false;
    render.cb_color_control = (render.cb_color_control &
                               ~(P::CB_COLOR_CONTROL_MODE_MASK << P::CB_COLOR_CONTROL_MODE_SHIFT)) |
                              P::CB_COLOR_CONTROL_MODE_NORMAL << P::CB_COLOR_CONTROL_MODE_SHIFT;
    render.color0_width = static_cast<uint32_t>(render.scissor_right);
    render.color0_height = static_cast<uint32_t>(render.scissor_bottom);
    return true;
}

const AgcShaderHeader* storing_draw_header(uint64_t code_addr) {
    const std::scoped_lock lock(programs_mutex());
    return programs().header(code_addr);
}

}   // namespace prosper::gpu
