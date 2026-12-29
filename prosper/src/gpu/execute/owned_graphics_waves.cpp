#include "gpu/execute/owned_graphics_waves.hpp"

#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/recompiler/raster_quad_collector.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace prosper::gpu {

static GraphicsRawSourceAuthorityFn g_graphics_raw_source_authority;
void set_graphics_raw_source_authority(GraphicsRawSourceAuthorityFn fn) {
    g_graphics_raw_source_authority = std::move(fn);
}
bool graphics_raw_source_is_guest_current(const GuestMappingLease& lease, uint64_t address,
                                          uint32_t bytes) {
    return g_graphics_raw_source_authority &&
           g_graphics_raw_source_authority(lease, address, bytes);
}
static GraphicsProducerStatusFn g_graphics_producer_status;
void set_graphics_producer_status_query(GraphicsProducerStatusFn fn) {
    g_graphics_producer_status = std::move(fn);
}
GraphicsProducerStatus graphics_producer_status() {
    return g_graphics_producer_status ? g_graphics_producer_status() : GraphicsProducerStatus{};
}

bool observe_graphics_raw_wave_windows(
    const std::vector<uint32_t>& original,
    const std::vector<std::pair<uint32_t, uint32_t>>& entry_scalars,
    const GraphicsRawSnapshotContext* context, std::vector<PacketRawWaveWindow>& windows,
    std::string& refusal) {
    windows.clear();
    refusal.clear();
    const auto reject = [&](const char* why) {
        windows.clear();
        refusal = why;
        return false;
    };
    if (!context || !context->producers_complete) return reject("wave-window-producer-incomplete");
    std::vector<Rdna2Inst> decoded;
    if (original.empty() ||
        rdna2_walk(original.data(), original.size(), decoded) != original.size())
        return reject("wave-window-original-code-incomplete");
    const auto certificates = rdna2_raw_wave_wide_certificates(decoded);
    if (certificates.empty()) return reject("wave-window-selector-unproved");
    std::map<uint32_t, uint32_t> scalars;
    for (const auto& [reg, value] : entry_scalars)
        if (reg > 105u || !scalars.emplace(reg, value).second)
            return reject("wave-window-entry-scalars-invalid");
    GuestMappingLease lease;
    struct Pending {
        uint32_t pc;
        uint64_t base, address;
        uint32_t bytes;
    };
    std::vector<Pending> pending;
    uint64_t total = 0;
    for (const auto& proof : certificates) {
        if (!scalars.contains(proof.base_sgpr) || !scalars.contains(proof.base_sgpr + 1u))
            return reject("wave-window-entry-base-unavailable");
        const uint64_t base = uint64_t(scalars.at(proof.base_sgpr)) |
                              (uint64_t(scalars.at(proof.base_sgpr + 1u)) << 32u);
        const uint64_t begin = uint64_t(int64_t(proof.offset_min) + proof.immediate);
        const uint64_t bytes = uint64_t(proof.offset_max) - proof.offset_min + proof.bytes;
        if (base <= 0x10000u || (base & 3u) || base > UINT64_MAX - begin ||
            base + begin > UINT64_MAX - bytes || !bytes || bytes > UINT32_MAX ||
            certificates.size() > 8u || total + bytes > uint64_t{64} << 20u)
            return reject("wave-window-domain-unrepresentable");
        const uint64_t address = base + begin;
        const auto allocation = guest_memory_direct_readable_window(lease, address);
        if (!allocation || address < allocation.virtual_begin ||
            bytes > allocation.virtual_end - address)
            return reject("wave-window-readable-allocation-incomplete");
        if (!graphics_raw_source_is_guest_current(lease, address, uint32_t(bytes)))
            return reject("wave-window-current-source-unproved");
        for (const auto& [output, physical_bytes] : context->output_allocations)
            if (output && guest_memory_direct_allocation_relation(lease, address, bytes, output,
                                                                  physical_bytes) !=
                              GuestMemoryTopologyRelation::Disjoint)
                return reject("wave-window-output-allocation-not-disjoint");
        pending.push_back({proof.load_pc, base, address, uint32_t(bytes)});
        total += bytes;
    }
    // All domains and retained/current attachment exclusions are checked before the FIRST read.
    // The lease authenticates topology through the copies; submitted input stability is the same
    // explicit guest contract as other draw inputs, not an invented guest-CPU write exclusion.
    for (const auto& range : pending) {
        PacketRawWaveWindow window;
        window.load_pc = range.pc;
        window.guest_base = range.base;
        window.guest_begin = range.address;
        window.words.resize(range.bytes / sizeof(uint32_t));
        std::memcpy(window.words.data(), reinterpret_cast<const void*>(uintptr_t(range.address)),
                    range.bytes);
        windows.push_back(std::move(window));
    }
    return true;
}

bool validate_graphics_raw_wave_windows(
    const std::vector<uint32_t>& original,
    const std::vector<std::pair<uint32_t, uint32_t>>& entry_scalars,
    const std::vector<PacketRawWaveWindow>& windows, std::string& refusal) {
    refusal.clear();
    const auto reject = [&](const char* reason) {
        refusal = reason;
        return false;
    };
    std::vector<Rdna2Inst> decoded;
    if (original.empty() || original.size() > 4096u ||
        rdna2_walk(original.data(), original.size(), decoded) != original.size() ||
        decoded.empty() || !decoded.back().is_end)
        return reject("wave-window-original-code-unavailable");
    const auto proofs = rdna2_raw_wave_wide_certificates(decoded);
    if (proofs.empty() || proofs.size() != windows.size() || windows.size() > 8u)
        return reject("wave-window-exact-obligations-incomplete");
    std::map<uint32_t, uint32_t> scalars;
    for (const auto& [reg, value] : entry_scalars)
        if (reg >= 106u || !scalars.emplace(reg, value).second)
            return reject("wave-window-entry-scalar-unavailable");
    std::set<uint32_t> pcs;
    uint64_t total_words = 0;
    for (const auto& window : windows) {
        const auto proof = std::find_if(proofs.begin(), proofs.end(),
                                        [&](const auto& p) { return p.load_pc == window.load_pc; });
        if (proof == proofs.end() || !pcs.insert(window.load_pc).second ||
            !scalars.contains(proof->base_sgpr) || !scalars.contains(proof->base_sgpr + 1u))
            return reject("wave-window-exact-code-or-base-unavailable");
        const uint64_t base =
            scalars.at(proof->base_sgpr) | (uint64_t(scalars.at(proof->base_sgpr + 1u)) << 32u);
        const int64_t signed_offset = int64_t(proof->offset_min) + proof->immediate;
        const uint64_t bytes = uint64_t(proof->offset_max) - proof->offset_min + proof->bytes;
        if (!base || (base & 3u) || signed_offset < 0 ||
            base > UINT64_MAX - uint64_t(signed_offset) ||
            base + uint64_t(signed_offset) > UINT64_MAX - bytes || window.guest_base != base ||
            window.guest_begin != base + uint64_t(signed_offset) || (bytes & 3u) ||
            window.words.size() != bytes / 4u)
            return reject("wave-window-complete-owner-shape-invalid");
        total_words += window.words.size();
        if (total_words > size_t{16} << 20u) return reject("wave-window-owner-budget");
    }
    return true;
}

bool prepare_owned_vertex_waves(const std::vector<uint32_t>& original,
                                const std::vector<std::pair<uint32_t, uint32_t>>& entry_scalars,
                                const std::vector<uint32_t>& owned_indices,
                                uint32_t nonindexed_count, int32_t vertex_offset,
                                uint32_t instance_count, FloatTransportConfig profile,
                                const GraphicsRawSnapshotContext* context,
                                GraphicsWaveStagePlan& plan, std::string& refusal) {
    plan = {};
    refusal.clear();
    const auto reject = [&](const char* reason) {
        plan = {};
        refusal = reason;
        return false;
    };
    const uint64_t vertices = owned_indices.empty() ? nonindexed_count : owned_indices.size();
    if (!profile.canonical() || !vertices || !instance_count || vertices > 4096u ||
        instance_count > 64u || vertices * instance_count > 4096u ||
        (vertices * instance_count) % kFragmentPacketLanes)
        return reject("vertex-wave-complete-domain-unavailable");
    // Numeric sources are observed once for the whole draw, after completion/isolation admission.
    // Different waves select independently from this same immutable current-byte observation.
    std::vector<PacketRawWaveWindow> windows;
    if (!observe_graphics_raw_wave_windows(original, entry_scalars, context, windows, refusal))
        return false;
    uint64_t window_bytes = 0;
    for (const auto& window : windows) window_bytes += window.words.size() * uint64_t(4);
    if (window_bytes * (vertices * instance_count / kFragmentPacketLanes) > uint64_t{64} << 20u)
        return reject("vertex-wave-owned-input-budget");
    GraphicsWaveStagePlan pending;
    pending.assembly = GraphicsWaveAssembly::VertexDrawOrder;
    for (uint64_t ordinal = 0; ordinal < vertices * instance_count;
         ordinal += kFragmentPacketLanes) {
        FragmentInvocationPacket packet;
        packet.stage = GraphicsPacketStage::Vertex;
        packet.guest_code = original;
        packet.sgprs = entry_scalars;
        packet.raw_windows = windows;
        packet.float_transport = profile;
        packet.slots_available.fill(true);
        packet.mask_state_available = true;
        packet.exec_mask = UINT64_MAX;
        packet.export_enabled.fill(1);
        FragmentPacketVgpr vertex, instance;
        vertex.reg = 0;
        instance.reg = 3;
        std::array<GraphicsWaveInvocation, kFragmentPacketLanes> identities;
        for (uint32_t lane = 0; lane < kFragmentPacketLanes; ++lane) {
            const uint64_t occurrence = (ordinal + lane) % vertices;
            const int64_t index =
                int64_t(owned_indices.empty() ? occurrence : owned_indices[occurrence]) +
                vertex_offset;
            if (index < 0 || index > UINT32_MAX) return reject("vertex-wave-index-unrepresentable");
            identities[lane].vertex_index = vertex.words[lane] = uint32_t(index);
            identities[lane].instance_index = instance.words[lane] =
                uint32_t((ordinal + lane) / vertices);
        }
        packet.vgprs = {vertex, instance};
        if (!complete_graphics_packet_locals(packet, refusal, false)) return false;
        const auto program =
            recompile_fragment_packet(packet, {RecompileDiagnosticStage::Vertex, 0});
        if (program.spirv.empty()) {
            refusal = program.rejection;
            return false;
        }
        pending.packets.push_back(std::move(packet));
        pending.invocations.push_back(identities);
    }
    plan = std::move(pending);
    return true;
}

bool prepare_owned_fragment_waves(const RasterQuadInputs& inputs, const RasterQuadResult& raster,
                                  const std::vector<std::pair<uint32_t, uint32_t>>& entry_scalars,
                                  const std::vector<PacketRawWaveWindow>& observed_windows,
                                  FragmentFloatMode float_mode, FragmentFloatFlags float_flags,
                                  GraphicsWaveStagePlan& plan, std::string& refusal) {
    plan = {};
    refusal.clear();
    const auto reject = [&](const char* reason) {
        plan = {};
        refusal = reason;
        return false;
    };
    if (!raster.complete || !raster.rejection.empty() || !raster.host_raster_domain_available ||
        raster.host_sample_count != 1u || raster.host_sample_index || raster.host_layer ||
        raster.host_view_index || raster.host_instance_count != 1u || raster.host_first_instance ||
        !inputs.raw_code || inputs.raw_code->empty() || !inputs.raw_matches_producing_source ||
        !inputs.source_vs || !raster.vertex_source || *inputs.source_vs != *raster.vertex_source ||
        !inputs.float_transport.canonical() || !float_mode.canonical() || !float_flags.canonical())
        return reject("fragment-wave-completed-input-domain-unavailable");
    if (!inputs.entry.observed || !inputs.entry.canonical() || !inputs.entry.rsrc2_available)
        return reject("fragment-wave-user-prefix-unavailable");
    namespace P = prosper::agc::Pm4;
    const uint32_t loaded =
        ((inputs.entry.rsrc2 >> P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_SHIFT) &
         P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MASK) |
        (((inputs.entry.rsrc2 >> P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MSB_SHIFT) &
          P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MSB_MASK)
         << 5u);
    if (loaded > inputs.entry.user_data.size())
        return reject("fragment-wave-user-prefix-count-out-of-range");
    // Same producing PS prefix as fragment_packet_preparation. Missing physical words stay
    // absent; the per-slot MUST proof decides whether this original actually reads them. Physical
    // USER_DATA[loaded] cannot supply the first system SGPR or parameter/M0 authority.
    std::vector<std::pair<uint32_t, uint32_t>> observed_scalars;
    for (uint32_t reg = 0; reg < loaded; ++reg)
        if (inputs.entry.user_data_available & (uint32_t(1) << reg))
            observed_scalars.emplace_back(reg, inputs.entry.user_data[reg]);
    if (observed_scalars != entry_scalars)
        return reject("fragment-wave-user-prefix-observation-disagrees");
    if (!inputs.has_system_inputs || !inputs.launch.input_ena_available ||
        !inputs.launch.input_addr_available || !raster.launch.input_ena_available ||
        !raster.launch.input_addr_available ||
        inputs.system_inputs.ena != inputs.launch.input_ena ||
        inputs.system_inputs.addr != inputs.launch.input_addr ||
        raster.launch.input_ena != inputs.launch.input_ena ||
        raster.launch.input_addr != inputs.launch.input_addr)
        return reject("fragment-wave-system-input-routing-unavailable");
    // This bridge consumes fixed-function raw position/layer input words. It does not upgrade an
    // arbitrary collected interpolant's necessary writer evidence into an all-path definition.
    // VINTRP is still refused by the packet's actual instruction inventory.
    if (raster.quads.empty() || raster.quads.size() > 4096u || raster.quads.size() % 16u ||
        raster.lane_words < kRasterQuadLaneFixedWords)
        return reject("fragment-wave-complete-quad-domain-unavailable");
    uint64_t window_bytes = 0;
    for (const auto& window : observed_windows) {
        if (window.words.size() > size_t{16} << 20u)
            return reject("fragment-wave-owned-input-budget");
        window_bytes += window.words.size() * uint64_t(4);
    }
    if (observed_windows.size() > 8u || window_bytes * (raster.quads.size() / 16u) > uint64_t{64}
                                                                                         << 20u)
        return reject("fragment-wave-owned-input-budget");
    std::vector<std::vector<uint32_t>> quads = raster.quads;
    for (const auto& quad : quads)
        if (quad.size() != uint64_t(raster.lane_words) * 4u)
            return reject("fragment-wave-quad-record-shape-invalid");
    // Decoder-authenticated quads are sorted by explicit primitive and spatial origin. Raw words
    // break otherwise identical disjoint scopes deterministically; atomic append order is unused.
    // This is our logical assembly policy, not a claim about physical console scheduling.
    std::sort(quads.begin(), quads.end(), [](const auto& a, const auto& b) {
        const auto key = [](const auto& q) { return std::array<uint32_t, 3>{q[4], q[6], q[5]}; };
        return key(a) != key(b) ? key(a) < key(b) : a < b;
    });
    GraphicsWaveStagePlan pending;
    pending.assembly = GraphicsWaveAssembly::FragmentPrimitiveQuadOrder;
    static constexpr uint8_t widths[16] = {2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    for (size_t first = 0; first < quads.size(); first += 16u) {
        FragmentInvocationPacket packet;
        packet.guest_code = *inputs.raw_code;
        packet.sgprs = entry_scalars;
        packet.raw_windows = observed_windows;
        packet.float_mode = float_mode;
        packet.float_flags = float_flags;
        packet.float_transport = inputs.float_transport;
        packet.quad_topology = FragmentPacketQuadTopology::ConsecutiveLogicalQuads;
        packet.slots_available.fill(true);
        packet.mask_state_available = true;
        std::array<GraphicsWaveInvocation, kFragmentPacketLanes> identities;
        std::map<uint32_t, FragmentPacketVgpr> columns;
        uint32_t vgpr = 0;
        for (uint32_t field = 0; field < 16u; ++field) {
            if (!(inputs.system_inputs.addr & (1u << field))) continue;
            if (inputs.system_inputs.ena & (1u << field)) {
                if ((field >= 8u && field <= 11u) || field == 13u) {
                    auto& column = columns[vgpr];
                    column.reg = vgpr;
                    for (uint32_t lane = 0; lane < kFragmentPacketLanes; ++lane) {
                        const auto& quad = quads[first + lane / 4u];
                        const uint32_t base = (lane & 3u) * raster.lane_words;
                        // Layer is proved zero by the actual single-layer collection pipeline.
                        column.words[lane] = field == 13u ? 0u : quad[base + 5u + field - 8u];
                    }
                }
                // Unsupported enabled fields still reserve their documented slots. The MUST input
                // proof below refuses an actual read rather than inventing their guest value.
            }
            vgpr += widths[field];
        }
        for (uint32_t lane = 0; lane < kFragmentPacketLanes; ++lane) {
            const auto& quad = quads[first + lane / 4u];
            const uint32_t base = (lane & 3u) * raster.lane_words;
            if (quad[base] > 1u || quad[base + 1u] != (quad[base] ? 0u : 1u) ||
                (!quad[base] && !(quad[base + 2u] & 1u)))
                return reject("fragment-wave-coverage-domain-unavailable");
            auto& identity = identities[lane];
            identity.helper = quad[base] != 0;
            identity.primitive_index = quad[base + 4u];
            std::copy_n(quad.begin() + base + 5u, 4u, identity.fragcoord.begin());
            packet.export_enabled[lane] = !identity.helper;
            if (!identity.helper) packet.exec_mask |= uint64_t(1) << lane;
        }
        for (auto& [reg, column] : columns) {
            (void)reg;
            packet.vgprs.push_back(column);
        }
        if (!complete_graphics_packet_locals(packet, refusal, false)) return false;
        const auto program = recompile_fragment_packet(packet);
        if (program.spirv.empty()) {
            refusal = program.rejection;
            return false;
        }
        pending.packets.push_back(std::move(packet));
        pending.invocations.push_back(identities);
    }
    plan = std::move(pending);
    return true;
}

bool validate_graphics_wave_outputs(const GraphicsWaveStagePlan& plan,
                                    const std::vector<std::vector<uint32_t>>& completed_records,
                                    GraphicsWaveOutputTransaction& transaction,
                                    std::string& refusal) {
    transaction = {};
    refusal.clear();
    const auto reject = [&](const char* reason) {
        refusal = reason;
        return false;
    };
    if ((plan.assembly != GraphicsWaveAssembly::VertexDrawOrder &&
         plan.assembly != GraphicsWaveAssembly::FragmentPrimitiveQuadOrder) ||
        plan.packets.empty() || plan.packets.size() > 256u ||
        plan.packets.size() != plan.invocations.size() ||
        completed_records.size() != plan.packets.size())
        return reject("graphics-wave-output-domain-incomplete");
    for (size_t wave = 0; wave < plan.packets.size(); ++wave) {
        const auto& packet = plan.packets[wave];
        if ((plan.assembly == GraphicsWaveAssembly::VertexDrawOrder &&
             packet.stage != GraphicsPacketStage::Vertex) ||
            (plan.assembly == GraphicsWaveAssembly::FragmentPrimitiveQuadOrder &&
             packet.stage != GraphicsPacketStage::Fragment))
            return reject("graphics-wave-output-stage-mismatch");
        const auto program = recompile_fragment_packet(packet);
        if (program.spirv.empty() || completed_records[wave].size() != program.output_words.size())
            return reject("graphics-wave-output-record-extent-invalid");
        if (program.vgpr_status_offset != UINT32_MAX) {
            const auto decoded = decode_fragment_packet(program, completed_records[wave], true);
            if (!decoded.rejection.empty()) {
                refusal = decoded.rejection;
                return false;
            }
        }
        std::vector<Rdna2Inst> ins;
        if (rdna2_walk(packet.guest_code.data(), packet.guest_code.size(), ins) !=
            packet.guest_code.size())
            return reject("graphics-wave-output-original-unavailable");
        std::vector<const Rdna2Inst*> exports;
        for (const auto& in : ins)
            if (in.fmt == Rdna2Format::EXP) exports.push_back(&in);
        if (exports.size() != program.exports_per_lane)
            return reject("graphics-wave-output-export-count-invalid");
        if (packet.stage == GraphicsPacketStage::Vertex) {
            const auto entry = [&](uint32_t reg) {
                return std::find_if(packet.vgprs.begin(), packet.vgprs.end(),
                                    [reg](const auto& column) { return column.reg == reg; });
            };
            const auto vertices = entry(0u), instances = entry(3u);
            if (vertices == packet.vgprs.end() || instances == packet.vgprs.end())
                return reject("vertex-wave-output-invocation-input-unavailable");
            for (uint32_t lane = 0; lane < kFragmentPacketLanes; ++lane)
                if (vertices->words[lane] != plan.invocations[wave][lane].vertex_index ||
                    instances->words[lane] != plan.invocations[wave][lane].instance_index)
                    return reject("vertex-wave-output-invocation-input-mismatch");
        }
        for (uint32_t lane = 0; lane < kFragmentPacketLanes; ++lane) {
            uint32_t vertex_positions = 0;
            for (uint32_t ordinal = 0; ordinal < exports.size(); ++ordinal) {
                const uint32_t* record =
                    completed_records[wave].data() +
                    (uint64_t(lane) * exports.size() + ordinal) * kFragmentPacketExportWords;
                if (!record[0]) {
                    if (std::any_of(record, record + kFragmentPacketExportWords,
                                    [](uint32_t word) { return word != 0; }))
                        return reject("graphics-wave-output-unreached-record-invalid");
                    continue;
                }
                const auto& in = *exports[ordinal];
                if (record[0] != 1u || record[1] > 1u || record[2] != packet.export_enabled[lane] ||
                    record[3] != in.exp_target || record[4] != in.exp_en ||
                    record[5] != in.exp_compr || record[6] != ((in.words[0] >> 11u) & 1u) ||
                    record[7] != ((in.words[0] >> 12u) & 1u))
                    return reject("graphics-wave-output-export-metadata-invalid");
                if (packet.stage == GraphicsPacketStage::Vertex && in.exp_target == 12u) {
                    if (!record[1] || !record[2] || record[4] != 15u)
                        return reject("vertex-wave-position-inactive-or-incomplete");
                    ++vertex_positions;
                }
            }
            if (packet.stage == GraphicsPacketStage::Vertex && vertex_positions != 1u)
                return reject("vertex-wave-position-transaction-incomplete");
        }
    }
    // No transfer of the first wave's data until the last wave, metadata, and mandatory position
    // have passed. These are immutable scratch outputs, not a completed guest render publication.
    transaction.records = completed_records;
    return true;
}

bool prepare_owned_vertex_export_commit(const GraphicsWaveStagePlan& plan,
                                        const GraphicsWaveOutputTransaction& transaction,
                                        const PixelInputMapping* pixel_inputs,
                                        GraphicsVertexExportCommit& commit, std::string& refusal) {
    commit = {};
    refusal.clear();
    const auto reject = [&](const char* reason) {
        refusal = reason;
        return false;
    };
    if (plan.assembly != GraphicsWaveAssembly::VertexDrawOrder)
        return reject("vertex-wave-commit-stage-invalid");
    GraphicsWaveOutputTransaction checked;
    if (!validate_graphics_wave_outputs(plan, transaction.records, checked, refusal)) return false;
    std::vector<uint32_t> parameters;
    std::vector<Rdna2Inst> original;
    rdna2_walk(plan.packets.front().guest_code.data(), plan.packets.front().guest_code.size(),
               original);
    std::vector<uint32_t> targets;
    for (const auto& in : original)
        if (in.fmt == Rdna2Format::EXP) {
            targets.push_back(in.exp_target);
            if (in.exp_target >= 32u) parameters.push_back(in.exp_target - 32u);
        }
    std::sort(parameters.begin(), parameters.end());
    parameters.erase(std::unique(parameters.begin(), parameters.end()), parameters.end());
    if (parameters.size() > 31u) return reject("vertex-wave-commit-output-budget");
    GraphicsVertexExportCommit pending;
    pending.record_words = uint32_t(parameters.size() + 1u) * 4u;
    uint32_t expected_instance = 0, occurrence = 0;
    for (size_t wave = 0; wave < plan.packets.size(); ++wave) {
        if (plan.packets[wave].guest_code != plan.packets.front().guest_code ||
            plan.packets[wave].float_transport != plan.packets.front().float_transport)
            return reject("vertex-wave-commit-producing-version-mismatch");
        for (uint32_t lane = 0; lane < kFragmentPacketLanes; ++lane) {
            const uint32_t instance = plan.invocations[wave][lane].instance_index;
            if (instance != expected_instance) {
                if (instance != expected_instance + 1u || !occurrence ||
                    (pending.vertices_per_instance && pending.vertices_per_instance != occurrence))
                    return reject("vertex-wave-commit-invocation-order-invalid");
                pending.vertices_per_instance = occurrence;
                occurrence = 0;
                expected_instance = instance;
            }
            std::vector<uint32_t> output(pending.record_words);
            std::vector<bool> available(parameters.size() + 1u, false);
            for (uint32_t ordinal = 0; ordinal < targets.size(); ++ordinal) {
                const uint32_t* record =
                    checked.records[wave].data() +
                    (uint64_t(lane) * targets.size() + ordinal) * kFragmentPacketExportWords;
                if (!record[0] || !record[1] || !record[2]) continue;
                const uint32_t field =
                    targets[ordinal] == 12u
                        ? 0u
                        : uint32_t(std::lower_bound(parameters.begin(), parameters.end(),
                                                    targets[ordinal] - 32u) -
                                   parameters.begin()) +
                              1u;
                if (record[4] != 15u || field >= available.size())
                    return reject("vertex-wave-commit-component-unavailable");
                available[field] = true;
                std::copy_n(record + 8u, 4u, output.begin() + size_t{field} * 4u);
            }
            if (!std::all_of(available.begin(), available.end(), [](bool ready) { return ready; }))
                return reject("vertex-wave-commit-output-uninitialized");
            pending.words.insert(pending.words.end(), output.begin(), output.end());
            ++occurrence;
        }
    }
    if (!pending.vertices_per_instance) pending.vertices_per_instance = occurrence;
    if (occurrence != pending.vertices_per_instance || expected_instance >= 64u)
        return reject("vertex-wave-commit-instance-domain-invalid");
    pending.instances = expected_instance + 1u;
    pending.shader =
        build_owned_vertex_export_commit(parameters, pending.vertices_per_instance, pixel_inputs,
                                         plan.packets.front().float_transport);
    if (pending.shader.empty()) return reject("vertex-wave-commit-module-refused");
    commit = std::move(pending);
    return true;
}

bool prepare_owned_fragment_export_commit(const GraphicsWaveStagePlan& plan,
                                          const GraphicsWaveOutputTransaction& transaction,
                                          GraphicsFragmentExportCommit& commit,
                                          std::string& refusal) {
    commit = {};
    refusal.clear();
    const auto reject = [&](const char* reason) {
        refusal = reason;
        return false;
    };
    if (plan.assembly != GraphicsWaveAssembly::FragmentPrimitiveQuadOrder)
        return reject("fragment-wave-commit-stage-invalid");
    GraphicsWaveOutputTransaction checked;
    if (!validate_graphics_wave_outputs(plan, transaction.records, checked, refusal)) return false;
    GraphicsFragmentExportCommit pending;
    std::set<std::array<uint32_t, 3>> keys;
    for (size_t wave = 0; wave < plan.packets.size(); ++wave) {
        const auto& packet = plan.packets[wave];
        if (packet.guest_code != plan.packets.front().guest_code ||
            packet.float_transport != plan.packets.front().float_transport)
            return reject("fragment-wave-commit-producing-version-mismatch");
        std::vector<Rdna2Inst> original;
        rdna2_walk(packet.guest_code.data(), packet.guest_code.size(), original);
        std::vector<const Rdna2Inst*> exports;
        for (const auto& in : original)
            if (in.fmt == Rdna2Format::EXP) exports.push_back(&in);
        // One complete colour output in this initial commit slice. Partial/channel-dependent,
        // repeated, depth/sample-mask and MRT exports need their own ordered commit contract.
        if (exports.size() != 1u || exports[0]->exp_target != 0u || exports[0]->exp_en != 15u ||
            exports[0]->exp_compr)
            return reject("fragment-wave-commit-export-shape-unimplemented");
        for (uint32_t lane = 0; lane < kFragmentPacketLanes; ++lane) {
            const auto& identity = plan.invocations[wave][lane];
            if (identity.helper) continue;
            const std::array<uint32_t, 3> key{identity.primitive_index, identity.fragcoord[0],
                                              identity.fragcoord[1]};
            if (!keys.insert(key).second)
                return reject("fragment-wave-commit-invocation-duplicate");
            const auto* record =
                checked.records[wave].data() + size_t{lane} * kFragmentPacketExportWords;
            const uint32_t enabled = record[0] && record[1] && record[2];
            pending.words.insert(pending.words.end(),
                                 {key[0], key[1], key[2], enabled, enabled ? record[8] : 0u,
                                  enabled ? record[9] : 0u, enabled ? record[10] : 0u,
                                  enabled ? record[11] : 0u});
        }
    }
    pending.records = uint32_t(pending.words.size() / 8u);
    if (!pending.records) return reject("fragment-wave-commit-invocation-domain-empty");
    pending.shader =
        build_owned_fragment_export_commit(pending.records, plan.packets.front().float_transport);
    if (pending.shader.empty()) return reject("fragment-wave-commit-module-refused");
    commit = std::move(pending);
    return true;
}

}   // namespace prosper::gpu
