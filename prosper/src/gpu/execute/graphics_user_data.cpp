// graphics_user_data.cpp -- see graphics_user_data.hpp.
#include "gpu/execute/graphics_user_data.hpp"

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/ngg_draw_admission.hpp"
#include "gpu/execute/shader_cache_internal.hpp"
#include "gpu/memory/guest_memory_table.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/recompiler/ir/analysis/value_uses.hpp"
#include "gpu/resources/graphics_user_data.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <utility>

namespace prosper::gpu {

struct GraphicsValueWordsMemo {
    std::once_flag solved;
    uint32_t pixel_wave64 = 0, pixel_wave32 = 0, vertex = 0;
    uint32_t of(GraphicsValueStage stage) const {
        return stage == GraphicsValueStage::Vertex        ? vertex
               : stage == GraphicsValueStage::PixelWave32 ? pixel_wave32
                                                          : pixel_wave64;
    }
};

std::shared_ptr<GraphicsValueWordsMemo> make_graphics_value_words_memo() {
    return std::make_shared<GraphicsValueWordsMemo>();
}

namespace {

static_assert(kMaxGraphicsUserWords == kUserSgprs);

uint32_t value_words(const std::vector<Rdna2Inst>& ins, uint32_t wave_size, bool pixel) {
    const ir::analysis::ValueUses uses(ins, {wave_size, pixel});
    const uint32_t base = pixel ? kPixelUserSgprBase : kMergedVertexUserSgprBase;
    uint32_t words = 0;
    for (uint32_t i = 0; i < kMaxGraphicsUserWords; ++i)
        words |= uint32_t(uses.at_entry().test(base + i)) << i;
    return words;
}

// A pixel shader with a jump table is compiled once per target, without the jump.
std::vector<std::vector<Rdna2Inst>> compiled_programs(std::span<const uint32_t> code,
                                                      const std::vector<Rdna2Inst>& ins) {
    std::vector<std::vector<Rdna2Inst>> programs;
    const PcrelDispatchInfo dispatch = rdna2_pcrel_dispatch_info(code.data(), code.size());
    for (const uint32_t target : std::set(dispatch.target_pcs.begin(), dispatch.target_pcs.end())) {
        programs.push_back(ins);
        if (!rdna2_specialize_pcrel_dispatch(programs.back(), dispatch, target)) return {ins};
    }
    if (programs.empty()) programs.push_back(ins);
    return programs;
}

// The wave sizes are the ones the shells ask with: a mask is one word at 32 and two at 64, so the
// other size would find uses the module does not have. The vertex shell knows only 64.
void solve(std::span<const uint32_t> code, GraphicsValueWordsMemo& memo) {
    std::vector<Rdna2Inst> ins;
    const size_t dwords = rdna2_walk(code.data(), code.size(), ins);
    memo.vertex = value_words(ins, 64, false);
    const bool wave64 = rdna2_fragment_compiles_wave64(code.data(), dwords);
    for (const auto& program : compiled_programs(code, ins)) {
        memo.pixel_wave32 |= value_words(program, 32, true);
        memo.pixel_wave64 |= value_words(program, wave64 ? 64 : 32, true);
    }
}

// Whether both name one program. A weak owner keeps its control block, so no later program can have
// the same one, and no reference is counted.
bool same_program(const std::weak_ptr<const DecodedShader>& known,
                  const std::shared_ptr<const DecodedShader>& program) {
    return !known.owner_before(program) && !program.owner_before(known);
}

// A chain's answer belongs to both programs. Draws are realized on few threads, and each keeps its
// own copy, so that no draw takes a lock for it.
uint32_t chain_value_words(const GraphicsStageProgram& program) {
    struct Entry {
        std::weak_ptr<const DecodedShader> code, main;
        uint32_t words = 0;
    };
    constexpr size_t kMaxEntries = 1024;
    thread_local std::map<std::pair<const DecodedShader*, const DecodedShader*>, Entry> cache;
    const std::pair key{program.code.get(), program.main.get()};
    const auto found = cache.find(key);
    // A program that was freed can leave its address to another one.
    if (found != cache.end() && same_program(found->second.code, program.code) &&
        same_program(found->second.main, program.main))
        return found->second.words;
    const auto& prolog = program.code->code;
    const auto end =
        prolog.begin() + static_cast<ptrdiff_t>(std::min(program.prolog_dwords, prolog.size()));
    std::vector<uint32_t> linked(prolog.begin(), end);
    linked.insert(linked.end(), program.main->code.begin(), program.main->code.end());
    GraphicsValueWordsMemo memo;
    solve(linked, memo);
    if (cache.size() >= kMaxEntries) cache.clear();
    cache[key] = {program.code, program.main, memo.vertex};
    return memo.vertex;
}

// The range is absolute: its end counts from the first user SGPR whatever its start is.
uint32_t declared_user_words(const AgcShaderHeader* header) {
    if (!header || !header->specials ||
        !guest_readable(reinterpret_cast<uintptr_t>(header->specials), sizeof(AgcShaderSpecials)))
        return 0;
    return header->specials->user_data_range_end;
}

// How many user SGPRs the launch loads; zero when the draw does not say.
uint32_t loaded_user_words(const RegisterFile& sh, bool pixel, const AgcShaderHeader* header) {
    namespace P = prosper::agc::Pm4;
    const auto rsrc2 = sh.find(pixel ? P::SPI_SHADER_PGM_RSRC2_PS : P::SPI_SHADER_PGM_RSRC2_GS);
    if (rsrc2 == sh.end()) return 0;
    // CONFIDENCE: HIGH -- USER_SGPR and USER_SGPR_MSB are at the same bits in both registers.
    static_assert(P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_SHIFT ==
                      P::SPI_SHADER_PGM_RSRC2_GS_USER_SGPR_SHIFT &&
                  P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MSB_SHIFT ==
                      P::SPI_SHADER_PGM_RSRC2_GS_USER_SGPR_MSB_SHIFT);
    uint32_t count = ngg_rsrc2_gs_user_sgprs(rsrc2->second);
    if (!pixel && !count) count = gs_loaded_user_sgprs(rsrc2->second, declared_user_words(header));
    return count <= kMaxGraphicsUserWords ? count : 0;
}

uint32_t free_binding(const ShaderResourceTable& table, bool pixel) {
    // Bindings 2 and 3 are the two buffers every shell declares.
    uint32_t next = pixel ? kPsBindingBase : 4u;
    for (const ShaderResource& resource : table.resources)
        if (resource.binding != kComputeInternalGdsBinding)
            next = std::max(next, resource.binding + 1);
    return next == kComputeInternalGdsBinding ? next + 1 : next;
}

}   // namespace

uint32_t graphics_value_words(const GraphicsStageProgram& program, GraphicsValueStage stage) {
    if (!program.code) return 0;
    if (program.main) return chain_value_words(program);
    GraphicsValueWordsMemo& memo = *program.code->value_words;
    std::call_once(memo.solved, [&] { solve(program.code->code, memo); });
    return memo.of(stage);
}

uint32_t graphics_value_words(std::span<const uint32_t> code, GraphicsValueStage stage) {
    GraphicsValueWordsMemo memo;
    solve(code, memo);
    return memo.of(stage);
}

void append_graphics_user_data(ShaderResourceTable& table, std::span<const uint32_t> words,
                               bool pixel) {
    auto bytes = std::make_shared<std::vector<uint8_t>>(words.size_bytes());
    std::memcpy(bytes->data(), words.data(), bytes->size());
    ShaderResource resource;
    resource.cls = ResourceClass::ConstantBuffer;
    resource.format = DataFormat::Uint32;
    resource.num_components = 1;
    resource.srt_offset = kGraphicsUserDataSrtOffset;
    resource.size = static_cast<uint32_t>(bytes->size());
    resource.host_data = bytes->data();
    resource.host_data_size = bytes->size();
    resource.binding = free_binding(table, pixel);
    table.owned_host_data.push_back(std::move(bytes));
    table.resources.push_back(resource);
}

void attach_graphics_user_data(std::shared_ptr<ShaderResourceTable>& table, const GpuState& state,
                               const GraphicsStageProgram& program, GraphicsValueStage stage) {
    namespace P = prosper::agc::Pm4;
    const bool pixel = stage != GraphicsValueStage::Vertex;
    if (table && table->resources.empty()) return;
    // A load by guest address can start from any of them.
    const bool by_address = table && guest_table_resource(*table, GuestTableResource::Directory);
    const uint32_t read = by_address ? ~0u : graphics_value_words(program, stage);
    if (!read) return;   // nearly every draw
    const uint32_t loaded = loaded_user_words(state.sh, pixel, program.header);
    if (!(read & (loaded == 32 ? ~0u : (1u << loaded) - 1u))) return;
    uint32_t words[kUserSgprs];
    read_user_sgprs(state.sh, pixel ? P::SPI_SHADER_USER_DATA_PS_0 : P::SPI_SHADER_USER_DATA_GS_0,
                    words);
    if (!table) table = std::make_shared<ShaderResourceTable>();
    // As many words as the launch loads, so that the size is the draw's and not the program's.
    append_graphics_user_data(*table, {words, loaded}, pixel);
}

}   // namespace prosper::gpu
