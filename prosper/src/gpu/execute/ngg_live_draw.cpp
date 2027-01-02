// ngg_live_draw.cpp -- see ngg_live_draw.hpp.
#include "gpu/execute/ngg_live_draw.hpp"

#include "diagnostics/exit_reports.hpp"
#include "gpu/execute/shader_cache_internal.hpp"
#include "gpu/execute/shader_variants.hpp"

#include "gpu/pm4/command_processor.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/state/graphics_float_mode.hpp"
#include "gpu/recompiler/ngg_subgroup_abi.hpp"
#include "gpu/recompiler/compiler_choices.hpp"
#include "gpu/recompiler/float32_rte_support.hpp"
#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace prosper::gpu {

namespace {

namespace P = prosper::agc::Pm4;

constexpr size_t kStageEntries = 64;
constexpr uint32_t kMaxWaves = 8;   // four Wave64 or eight Wave32 guest waves (256 threads)

uint64_t mix(uint64_t hash, uint64_t value) {
    for (unsigned i = 0; i < 8; ++i)
        hash = (hash ^ ((value >> (8 * i)) & 0xffu)) * 1099511628211ull;
    return hash;
}

uint64_t interpolation_hash(const FragmentInterpolationLayout& layout) {
    uint64_t hash = 1469598103934665603ull;
    for (const auto& locations : layout.parameter_locations)
        for (uint32_t location : locations) hash = mix(hash, location);
    for (uint32_t location : layout.system_locations) hash = mix(hash, location);
    hash = mix(hash, layout.attribute_mask);
    hash = mix(hash, layout.smooth_mask);
    hash = mix(hash, layout.passthrough_mask);
    hash = mix(hash, layout.flat_mask);
    hash = mix(hash, (layout.requires_geometry ? 1u : 0u) | (layout.valid ? 2u : 0u));
    return hash;
}

// The resource table's half of the stage key. The per-resource part is built by the SAME code as
// the ordinary shader cache's key (append_shader_resource_compile_keys), with the shell's stage
// (compute) and its program (the linked chain), so the two partitions cannot drift: every
// data-dependent admission the emitter reads -- snapshot sizes and validity, scalar-buffer and
// table contracts, null markers -- is in it, and no address or content byte is.
// ShaderResourceTable::vertices_per_instance is not: a merged program gets its counts from the draw.
struct ResourceKey {
    bool present = false;
    std::vector<std::pair<uint32_t, uint32_t>> owned_raw;
    std::vector<ShaderResourceCompileKey> resources;
    bool operator==(const ResourceKey&) const = default;
};

ResourceKey resource_key(const ShaderResourceTable* table,
                         const std::shared_ptr<const std::vector<uint32_t>>& program) {
    ResourceKey key;
    if (!table) return key;
    key.present = true;
    key.owned_raw = table->owned_raw_snapshot_requirements;
    append_shader_resource_compile_keys(ShaderProgramStage::Compute, *table, program,
                                        key.resources);
    return key;
}

std::vector<uint32_t> pixel_input_shape(const PixelInputMapping* mapping) {
    std::vector<uint32_t> out;
    if (!mapping) return out;
    out.assign(mapping->controls.begin(), mapping->controls.end());
    out.insert(out.end(), {mapping->valid_mask, mapping->passthrough_mask, mapping->consumed_mask,
                           mapping->consumed_known ? 1u : 0u});
    return out;
}

// Everything a compiled stage depends on besides W (see the header's CACHING note).
struct StageKey {
    GraphicsFloatMode float_mode{};
    bool float32_rte = false;
    uint32_t float_mode_support = 0;
    std::vector<uint32_t> program;   // the linked chain, compared exactly
    ResourceKey resources;
    std::vector<uint32_t> pixel_inputs;   // pixel_input_shape()
    uint32_t user_sgprs = 0, lds_granules = 0, layer_slices = 0, depth_slice_fanout = 0;
    uint32_t wave_lanes = 64;
    uint8_t topology = 0, route = 0, float_transport = 0;
    bool native_wave64 = false, provoking_vertex_last = false, layer_from_pos1 = false;
    bool count_violations = false, interpolation = false, user_data_address = false;
    bool rect_list = false, edge_flag_from_pos1 = false;
    NggVertexDistances distances;
    uint64_t interpolation_layout = 0;
    bool operator==(const StageKey&) const = default;
};

// The fields that differ, as one list. A field that no line names here is "other".
std::string stage_key_differences(const StageKey& a, const StageKey& b) {
    std::vector<std::string> names;
    StageKey rest = a;
    const auto field = [&](const char* name, auto member) {
        if (!(a.*member == b.*member)) names.emplace_back(name);
        rest.*member = b.*member;
    };
    field("code", &StageKey::program);
    field("pixel_inputs", &StageKey::pixel_inputs);
    field("user_sgprs", &StageKey::user_sgprs);
    field("lds_granules", &StageKey::lds_granules);
    field("topology", &StageKey::topology);
    field("route", &StageKey::route);
    field("user_data_address", &StageKey::user_data_address);
    field("float_mode", &StageKey::float_mode);
    if (a.resources.owned_raw != b.resources.owned_raw) names.emplace_back("owned_raw");
    append_resource_key_differences(a.resources.resources, b.resources.resources, names);
    rest.resources = b.resources;
    if (!(rest == b) || a.resources.present != b.resources.present) names.emplace_back("other");
    std::string list;
    for (const std::string& name : names) list += (list.empty() ? "" : "+") + name;
    return list.empty() ? "nothing (the module had left the cache)" : list;
}

struct StageKeyHash {
    size_t operator()(const StageKey& key) const {
        uint64_t hash = 1469598103934665603ull;
        for (uint32_t word : key.program) hash = mix(hash, word);
        for (const ShaderResourceCompileKey& r : key.resources.resources)
            hash = mix(hash, (uint64_t{r.binding} << 32) ^ r.fetch_pc ^ (uint64_t{r.cls} << 48));
        for (uint32_t word : key.pixel_inputs) hash = mix(hash, word);
        hash = mix(hash, (uint64_t{key.user_sgprs} << 32) | key.layer_slices);
        hash = mix(hash, key.lds_granules ^ (uint64_t{key.depth_slice_fanout} << 32));
        hash = mix(hash, key.wave_lanes);
        hash = mix(hash, key.float_mode.available);
        hash = mix(hash, key.float_mode.value);
        hash = mix(hash, key.float_mode.ieee_mode);
        hash = mix(hash, key.float_mode.fp16_overflow.available);
        hash = mix(hash, key.float_mode.fp16_overflow.saturate);
        hash = mix(hash, key.float32_rte);
        hash = mix(hash, key.float_mode_support);
        hash = mix(hash, key.interpolation_layout);
        hash = mix(hash, key.distances.clip | (uint32_t{key.distances.cull} << 8) |
                             (uint32_t{key.distances.vector[0]} << 16) |
                             (uint32_t{key.distances.vector[1]} << 18) |
                             (uint32_t{key.edge_flag_from_pos1} << 20));
        hash = mix(
            hash, key.topology | (key.route << 8) | (key.float_transport << 16) |
                      (uint64_t{key.native_wave64} << 24) |
                      (uint64_t{key.provoking_vertex_last} << 25) |
                      (uint64_t{key.layer_from_pos1} << 26) |
                      (uint64_t{key.count_violations} << 27) | (uint64_t{key.interpolation} << 28) |
                      (uint64_t{key.user_data_address} << 29) | (uint64_t{key.rect_list} << 30));
        return static_cast<size_t>(hash);
    }
};

struct StageEntry {
    std::mutex compile;   // held while one W compiles; other entries proceed in parallel
    std::array<std::shared_ptr<const NggSubgroupStages>, kMaxWaves + 1> stages{};
    std::array<std::string, kMaxWaves + 1> refusal{};   // cached refusal per W
    std::array<bool, kMaxWaves + 1> attempted{};
    uint64_t last_use = 0;
};

struct Cache {
    std::mutex mutex;
    uint64_t clock = 0;
    std::unordered_map<StageKey, std::shared_ptr<StageEntry>, StageKeyHash> stages;
    NggLiveDrawCacheStats stats;
    std::map<uint64_t, StageKey> modules;   // the last key that gave each shell, by its hash
    std::map<std::string, uint64_t> repeat_fields;   // what differed when a shell was made again
    uint64_t repeats = 0;
};

// The most frequent reasons first.
std::string repeated_stage_fields(const Cache& c, size_t limit) {
    std::vector<std::pair<std::string, uint64_t>> rows(c.repeat_fields.begin(),
                                                       c.repeat_fields.end());
    std::ranges::sort(rows, [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    std::string list;
    for (size_t i = 0; i < rows.size() && i < limit; ++i)
        list += (i ? ", " : "") + rows[i].first + ": " + std::to_string(rows[i].second);
    return list;
}

// The caller holds the cache's mutex. Names the key's fields once they cost 64, 1024, ... translations.
void note_made_stages(Cache& c, const StageKey& key, uint64_t shell_hash, double ms) {
    const auto [had, first] = c.modules.try_emplace(shell_hash, key);
    if (first) return;
    const std::string fields = stage_key_differences(had->second, key);
    had->second = key;
    if (c.repeat_fields.size() < 256 || c.repeat_fields.contains(fields)) ++c.repeat_fields[fields];
    if (++c.repeats < 64 || !std::has_single_bit(c.repeats) || std::countr_zero(c.repeats) % 4 != 2)
        return;
    std::fprintf(stderr,
                 "[perf-alarm] rule=shader-variants stage=ngg variants=%llu of %zu modules "
                 "last-compile-ms=%.1f changed=%s\n",
                 static_cast<unsigned long long>(c.stats.stage_compiles), c.modules.size(), ms,
                 repeated_stage_fields(c, 4).c_str());
}

Cache& cache() {
    static auto* const instance = new Cache;   // the exit report may come after static destruction
    return *instance;
}

// This route is not in the [shader-compiles] summary. Many more translations than modules means that
// the key holds something the module does not depend on (#5771).
void report_stage_cache() {
    const NggLiveDrawCacheStats stats = ngg_live_draw_cache_stats();
    if (!stats.stage_compiles) return;
    std::fprintf(stderr,
                 "[ngg-stages] %llu draws found their stages, %llu translated them in %.0f ms "
                 "into %llu different modules; %llu evictions of %zu entries\n",
                 static_cast<unsigned long long>(stats.stage_hits),
                 static_cast<unsigned long long>(stats.stage_compiles), stats.compile_ms,
                 static_cast<unsigned long long>(stats.stage_modules),
                 static_cast<unsigned long long>(stats.stage_evictions), kStageEntries);
    const std::lock_guard lock(cache().mutex);
    if (cache().repeats)
        std::fprintf(stderr, "[ngg-stages]   %llu gave a module again; only changed: %s\n",
                     static_cast<unsigned long long>(cache().repeats),
                     repeated_stage_fields(cache(), 12).c_str());
}

uint64_t last_use_of(const std::shared_ptr<StageEntry>& entry) {
    return entry->last_use;
}

template <typename Map>
void evict(Map& map, size_t bound, uint64_t* evictions) {
    while (map.size() > bound) {
        auto oldest = map.begin();
        for (auto it = std::next(map.begin()); it != map.end(); ++it)
            if (last_use_of(it->second) < last_use_of(oldest->second)) oldest = it;
        map.erase(oldest);
        if (evictions) ++*evictions;
    }
}

// The rule a compiler refusal ("reason=<name> ...") names, as a string that lives for the process.
const char* intern_reason(const std::string& text) {
    static std::mutex mutex;
    static std::set<std::string> names;
    std::string name = "ngg-compile-refused";
    const size_t at = text.find("reason=");
    if (at != std::string::npos) {
        const size_t begin = at + 7;
        const size_t end = text.find(' ', begin);
        name = text.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
        if (name.empty()) name = "ngg-compile-refused";
    }
    const std::lock_guard lock(mutex);
    return names.insert(std::move(name)).first->c_str();
}

uint32_t reg(const RegisterFile& file, uint32_t offset, const char* name, const char** missing) {
    const auto it = file.find(offset);
    if (it == file.end()) {
        if (missing && !*missing) *missing = name;
        return 0;
    }
    return it->second;
}

}   // namespace

NggDrawRegisters read_ngg_draw_registers(const GpuState& state, uint32_t primitive_type) {
    NggDrawRegisters r;
    r.float_mode = graphics_float_mode(state, GraphicsHardwareStage::Geometry);
    const char** m = &r.missing;
    r.vgt_shader_stages_en = reg(state.cx, P::VGT_SHADER_STAGES_EN, "VGT_SHADER_STAGES_EN", m);
    r.vgt_gs_onchip_cntl = reg(state.cx, P::VGT_GS_ONCHIP_CNTL, "VGT_GS_ONCHIP_CNTL", m);
    r.ge_cntl = reg(state.uc, P::GE_CNTL, "GE_CNTL", m);
    r.ge_max_output_per_subgroup =
        reg(state.cx, P::GE_MAX_OUTPUT_PER_SUBGROUP, "GE_MAX_OUTPUT_PER_SUBGROUP", m);
    r.vgt_gs_max_vert_out = reg(state.cx, P::VGT_GS_MAX_VERT_OUT, "VGT_GS_MAX_VERT_OUT", m);
    r.vgt_esgs_ring_itemsize =
        reg(state.cx, P::VGT_ESGS_RING_ITEMSIZE, "VGT_ESGS_RING_ITEMSIZE", m);
    r.spi_shader_pgm_rsrc2_gs =
        reg(state.sh, P::SPI_SHADER_PGM_RSRC2_GS, "SPI_SHADER_PGM_RSRC2_GS", m);
    r.vgt_gs_out_prim_type = reg(state.cx, P::VGT_GS_OUT_PRIM_TYPE, "VGT_GS_OUT_PRIM_TYPE", m);
    // Reset value 0 when absent.
    r.vgt_gs_instance_cnt = reg(state.cx, P::VGT_GS_INSTANCE_CNT, nullptr, nullptr);
    r.pa_su_sc_mode_cntl = reg(state.cx, P::PA_SU_SC_MODE_CNTL, nullptr, nullptr);
    r.pa_cl_vs_out_cntl = reg(state.cx, P::PA_CL_VS_OUT_CNTL, nullptr, nullptr);
    r.pa_cl_clip_cntl = reg(state.cx, P::PA_CL_CLIP_CNTL, nullptr, nullptr);
    r.spi_ps_input_ena = reg(state.cx, P::SPI_PS_INPUT_ENA, nullptr, nullptr);
    r.primitive_type = primitive_type;
    return r;
}

std::shared_ptr<const std::vector<uint32_t>> ngg_linked_chain(const uint32_t* prolog,
                                                              size_t prefix_dwords,
                                                              const uint32_t* main,
                                                              size_t main_dwords) {
    // No prolog: an NGG VS that is its own primitive shader runs as one program (#3135 P7).
    if (!prolog != !prefix_dwords || !main || !main_dwords) return nullptr;
    static std::mutex mutex;
    // A few programs draw nearly everything, and finding where one ends decodes all of it. The same
    // words need that once: these hold everything the answer below was made from.
    struct Recent {
        std::vector<uint32_t> prefix, main;
        std::shared_ptr<const std::vector<uint32_t>> chain;
    };
    static std::deque<Recent> recent;
    const auto same = [](const std::vector<uint32_t>& kept, const uint32_t* now, size_t dwords) {
        return kept.size() == dwords && std::equal(kept.begin(), kept.end(), now);
    };
    {
        const std::lock_guard lock(mutex);
        for (const Recent& r : recent)
            if (same(r.main, main, main_dwords) && same(r.prefix, prolog, prefix_dwords))
                return r.chain;
    }
    const size_t main_span = rdna2_recompile_code_span(main, main_dwords);
    if (!main_span) return nullptr;
    std::vector<uint32_t> words;
    if (prolog) words.assign(prolog, prolog + prefix_dwords);
    words.insert(words.end(), main, main + main_span);
    static std::map<std::vector<uint32_t>,
                    std::pair<std::shared_ptr<const std::vector<uint32_t>>, uint64_t>>
        chains;
    static uint64_t clock = 0;
    const std::lock_guard lock(mutex);
    auto& slot = chains[words];
    if (!slot.first) slot.first = std::make_shared<const std::vector<uint32_t>>(words);
    slot.second = ++clock;
    while (chains.size() > 16u) {
        auto oldest = chains.begin();
        for (auto it = std::next(chains.begin()); it != chains.end(); ++it)
            if (it->second.second < oldest->second.second) oldest = it;
        chains.erase(oldest);
    }
    const auto chain = chains[words].first;
    if (recent.size() >= 16u) recent.pop_back();
    recent.push_front(
        {prolog ? std::vector<uint32_t>(prolog, prolog + prefix_dwords) : std::vector<uint32_t>{},
         std::vector<uint32_t>(main, main + main_dwords), chain});
    return chain;
}

bool read_ngg_user_data(const GpuState& state, uint32_t count, std::vector<uint32_t>* words) {
    words->assign(count, 0u);
    for (uint32_t k = 0; k < count; ++k) {
        const auto it = state.sh.find(P::SPI_SHADER_USER_DATA_GS_0 + k);
        if (it == state.sh.end()) return false;
        (*words)[k] = it->second;
    }
    return true;
}

bool read_ngg_user_data_address(const GpuState& state, uint32_t words[2]) {
    const auto lo = state.sh.find(P::SPI_SHADER_USER_DATA_ADDR_LO_GS);
    const auto hi = state.sh.find(P::SPI_SHADER_USER_DATA_ADDR_HI_GS);
    if (lo == state.sh.end() || hi == state.sh.end() || (!lo->second && !hi->second)) return false;
    words[0] = lo->second;
    words[1] = hi->second;
    return true;
}

bool ngg_program_reads_user_data_address(const std::shared_ptr<const std::vector<uint32_t>>& linked,
                                         uint32_t user_sgprs, bool wave32) {
    if (!linked || linked->empty()) return false;
    // Keyed by the shared program (ngg_linked_chain hands out one copy per content), which the
    // entry also owns, so an address is never reused for other words while it is cached.
    static std::mutex mutex;
    static std::map<std::tuple<std::shared_ptr<const std::vector<uint32_t>>, uint32_t, bool>, bool>
        cache;
    {
        const std::lock_guard lock(mutex);
        if (const auto found = cache.find({linked, user_sgprs, wave32}); found != cache.end())
            return found->second;
    }
    std::vector<Rdna2Inst> ins;
    rdna2_walk(linked->data(), linked->size(), ins);
    NggSubgroupAbiLaunch launch;
    launch.user_sgprs = user_sgprs;
    launch.wave32 = wave32;
    const bool reads = analyze_ngg_subgroup_abi(ins, launch).reason == "ngg-abi-read-s0-s1";
    const std::lock_guard lock(mutex);
    if (cache.size() >= 64u) cache.clear();
    cache[{linked, user_sgprs, wave32}] = reads;
    return reads;
}

uint32_t ngg_program_user_sgprs(const std::shared_ptr<const std::vector<uint32_t>>& linked,
                                uint32_t count, uint32_t range_end, bool wave32) {
    if (!linked || linked->empty() || range_end <= count || range_end > kNggShellMaxPushWords)
        return count;
    static std::mutex mutex;
    static std::map<
        std::tuple<std::shared_ptr<const std::vector<uint32_t>>, uint32_t, uint32_t, bool>,
        uint32_t>
        cache;
    const auto key = std::make_tuple(linked, count, range_end, wave32);
    {
        const std::lock_guard lock(mutex);
        if (const auto found = cache.find(key); found != cache.end()) return found->second;
    }
    std::vector<Rdna2Inst> ins;
    rdna2_walk(linked->data(), linked->size(), ins);
    NggSubgroupAbiLaunch launch;
    launch.user_sgprs = count;
    launch.wave32 = wave32;
    // s0:s1 is supplied separately when known; assume it here so its refusal cannot hide a user
    // SGPR read that comes later.
    launch.user_data_address_known = true;
    const NggSubgroupAbiFacts facts = analyze_ngg_subgroup_abi(ins, launch);
    const int reg = facts.refused_sgpr;
    const uint32_t needed = facts.reason == "ngg-abi-read-undefined-sgpr" &&
                                    reg >= static_cast<int>(8u + count) &&
                                    reg < static_cast<int>(8u + range_end)
                                ? range_end
                                : count;
    const std::lock_guard lock(mutex);
    if (cache.size() >= 64u) cache.clear();
    cache[key] = needed;
    return needed;
}

NggLiveDrawResult realize_ngg_live_draw(const NggLiveDrawInput& input,
                                        const NggHostCapabilities& host) {
    NggLiveDrawResult result;
    const NggDrawAdmission admission = admit_ngg_draw(input.registers, input.facts, host);
    result.applies = admission.applies;
    result.strip = admission.shape.topology == NggInputTopology::TriangleStrip;
    result.indexed = admission.shape.indices != nullptr;
    if (!admission.applies) return result;
    const auto refuse = [&](const char* reason, std::string detail = {}) {
        result.refusal = reason;
        result.detail = std::move(detail);
        result.draw.reset();
        return result;
    };
    if (!admission.ok()) return refuse(admission.refusal);
    if (!input.user_data_complete || input.user_data.size() != admission.user_sgprs)
        return refuse("ngg-user-data-unavailable");
    if (!input.linked || input.linked->empty()) return refuse("ngg-program-unavailable");
    // The user SGPRs the program actually reads: the RSRC2_GS count, or its whole user-data range.
    const uint32_t user_sgprs =
        ngg_program_user_sgprs(input.linked, admission.user_sgprs, input.facts.user_data_range_end,
                               admission.limits.wave_lanes == 32u);
    const std::vector<uint32_t>& user_data =
        user_sgprs == admission.user_sgprs ? input.user_data : input.user_data_range;
    if (user_data.size() != user_sgprs) return refuse("ngg-user-data-unavailable");
    // s0:s1 costs two push words, so it is supplied only to a program that reads it (#4735
    // review): a program with 31-32 user SGPRs that never touches s0:s1 keeps its admission.
    const bool supply_address = input.user_data_address_known &&
                                ngg_program_reads_user_data_address(
                                    input.linked, user_sgprs, admission.limits.wave_lanes == 32u);
    if (supply_address && user_sgprs + 2u > kNggShellMaxPushWords)
        return refuse("ngg-user-sgpr-count");
    // The geometry stage between the raster vertex stage and the pixel shader: explicit
    // interpolation, a rectangle's fourth corner, or both.
    const bool rect_list = admission.rect_list;
    const bool interpolation = input.interpolation.requires_geometry || rect_list;
    if (interpolation && !input.interpolation.valid) return refuse("ngg-interpolation-invalid");

    StageKey key;
    key.float_mode = input.registers.float_mode;
    key.float32_rte = float32_rte_admitted();
    key.float_mode_support = published_float_mode_support();
    key.program = *input.linked;
    key.resources = resource_key(input.resources, input.linked);
    key.pixel_inputs = pixel_input_shape(input.pixel_inputs);
    key.user_sgprs = user_sgprs;
    key.lds_granules = admission.lds_granules;
    key.layer_slices = admission.layer_slices;
    key.depth_slice_fanout = admission.depth_slice_fanout;
    key.topology = static_cast<uint8_t>(admission.topology);
    key.route = static_cast<uint8_t>(admission.route);
    key.float_transport = static_cast<uint8_t>(input.float_transport.profile);
    key.native_wave64 = admission.native_wave64;
    key.wave_lanes = admission.limits.wave_lanes;
    key.provoking_vertex_last = admission.provoking_vertex_last;
    key.layer_from_pos1 = admission.layer_from_pos1;
    key.distances = admission.distances;
    key.edge_flag_from_pos1 = admission.edge_flag_from_pos1;
    key.count_violations = admission.count_violations;
    key.interpolation = interpolation;
    key.rect_list = rect_list;
    key.interpolation_layout = interpolation ? interpolation_hash(input.interpolation) : 0u;
    key.user_data_address = supply_address;

    NggSubgroupDrawRequest request;
    request.shell.float_mode = input.registers.float_mode;
    request.resources = input.resources;
    request.shell.rsrc2_gs_lds_size = admission.lds_granules;
    request.shell.user_sgprs = user_sgprs;
    request.shell.native_wave64 = admission.native_wave64;
    request.shell.user_data_address_known = supply_address;
    request.limits = admission.limits;
    request.shape = admission.shape;
    request.raster.topology = admission.topology;
    request.raster.provoking_vertex_last = admission.provoking_vertex_last;
    request.raster.layer_from_pos1 = admission.layer_from_pos1;
    request.raster.distances = admission.distances;
    request.raster.edge_flag_from_pos1 = admission.edge_flag_from_pos1;
    request.raster.layer_slices = admission.layer_slices;
    request.raster.route = admission.route;
    request.raster.pixel_inputs = input.pixel_inputs;
    request.raster.float_transport = input.float_transport;
    request.raster.count_violations = admission.count_violations;
    // A depth array is replayed per slice; the base draw is the slice-0 replay, so a consumer that
    // knows nothing of the replay draws slice 0's primitives only, never the others into it.
    if (admission.depth_slice_fanout) request.raster.layer_select = true;
    if (admission.route == NggLayerRoute::InterpolationGeometry)
        request.raster.reserved_locations = input.interpolation.attribute_mask;
    if (interpolation) {
        const FragmentInterpolationLayout layout = input.interpolation;
        const FloatTransportConfig transport = input.float_transport;
        request.interpolation_geometry = [layout, transport,
                                          rect_list](const NggRasterCommitInterface& i) {
            return recompile_interpolation_geometry(layout, false, rect_list, transport, false,
                                                    i.layer_location);
        };
    }
    request.push_constants = user_data;
    if (supply_address)
        request.push_constants.insert(request.push_constants.end(), input.user_data_address,
                                      input.user_data_address + 2);
    request.diagnostic = {RecompileDiagnosticStage::Vertex, input.program_address};

    request.linked_code = key.program.data();
    request.dwords = key.program.size();
    static std::once_flag reported;
    std::call_once(reported, [] { diagnostics::register_exit_report(report_stage_cache); });
    Cache& c = cache();
    std::shared_ptr<StageEntry> entry;
    {
        const std::lock_guard lock(c.mutex);
        auto& slot = c.stages[key];
        if (!slot) slot = std::make_shared<StageEntry>();
        slot->last_use = ++c.clock;
        entry = slot;
        evict(c.stages, kStageEntries, &c.stats.stage_evictions);
    }

    request.geometry = cached_ngg_geometry(request.shape, request.limits, request.budget);

    const auto stages_for = [&](uint32_t waves,
                                std::string* why) -> std::shared_ptr<const NggSubgroupStages> {
        if (!waves || waves > kMaxWaves) {
            if (why) *why = "reason=ngg-draw-stages-unavailable";
            return nullptr;
        }
        const std::lock_guard compile_lock(entry->compile);
        if (!entry->attempted[waves]) {
            CompilerChoiceSet choices;
            choices.set(CompilerChoice::Float32Rte, key.float32_rte);
            choices.set(CompilerChoice::FloatModeSupport, key.float_mode_support);
            CompilerChoiceScope supplied(choices);
            using Clock = std::chrono::steady_clock;
            const auto start = Clock::now();
            entry->stages[waves] =
                compile_ngg_subgroup_stages(request, waves, &entry->refusal[waves]);
            entry->attempted[waves] = true;
            const double ms =
                std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            const std::lock_guard lock(c.mutex);
            ++c.stats.stage_compiles;
            c.stats.compile_ms += ms;
            if (entry->stages[waves])
                note_made_stages(c, key, entry->stages[waves]->shell_hash, ms);
            c.stats.stage_modules = c.modules.size();
        } else {
            const std::lock_guard lock(c.mutex);
            ++c.stats.stage_hits;
        }
        if (!entry->stages[waves] && why) *why = entry->refusal[waves];
        return entry->stages[waves];
    };
    std::string why;
    auto draw = assemble_ngg_subgroup_draw(request, stages_for, &why);
    if (!draw) return refuse(intern_reason(why), why);
    if (const char* device = ngg_device_refusal(*draw, host)) return refuse(device);
    if (result.strip || result.indexed) {
        const std::lock_guard lock(c.mutex);
        c.stats.strip_draws += result.strip ? 1u : 0u;
        c.stats.indexed_draws += result.indexed ? 1u : 0u;
    }
    result.draw = std::move(draw);
    // The per-slice replay shares this one description: each slice's item selects its layer at
    // draw time (DrawItem::ngg_layer_select), so nothing here is copied per slice.
    result.depth_slice_count = admission.depth_slice_fanout;
    result.depth_first_slice = admission.depth_first_slice;
    return result;
}

NggLiveDrawCacheStats ngg_live_draw_cache_stats() {
    Cache& c = cache();
    const std::lock_guard lock(c.mutex);
    return c.stats;
}

void reset_ngg_live_draw_cache_for_test() {
    Cache& c = cache();
    const std::lock_guard lock(c.mutex);
    c.stages.clear();
    c.modules.clear();
    c.stats = {};
}

}   // namespace prosper::gpu
