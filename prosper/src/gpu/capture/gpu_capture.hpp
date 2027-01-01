// gpu_capture.hpp - versioned, local-only capture of realized GPU draws.
#pragma once

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/capture/rtt_dcc_metadata.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace prosper::gpu {

struct GpuCaptureMetadata {
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t submit_index = 0;
    std::string revision;
    std::string title_id;
    std::string input_route;
    std::string savedata_dir;
    std::vector<std::pair<std::string, std::string>> renderer_env;
};

inline constexpr const char* kGpuReplayScanoutAddressEnv =
    "PROSPER_GPU_REPLAY_SCANOUT_ADDR";
inline constexpr const char* kGpuReplayNoScanoutDrawEnv =
    "PROSPER_GPU_REPLAY_NO_SCANOUT_DRAW";
inline constexpr const char* kGpuCaptureSave0Env = "PROSPER_SAVE0";
inline constexpr const char* kGpuCaptureResourceProvenanceEnv =
    "PROSPER_GPU_CAPTURE_RESOURCE_PROVENANCE";

// Preserve the exact registered front-buffer identity as replay metadata. The replay process has no
// live VideoOut registry, so extent alone cannot distinguish scanout from same-sized intermediates.
void annotate_gpu_capture_scanout(GpuCaptureMetadata& metadata);

// Capture the effective host root behind guest /savedata0. This is distinct from savedata_dir,
// which describes the SaveDataMemory API, and is cached independently by the HLE runtime.
//
// It records the ROOT, not the per-title directory the guest actually wrote into
// (<root>/<TITLE_ID>/... since #2734). The entry is stored in renderer_env under the literal name
// PROSPER_SAVE0 and gpu_replay reports it as that variable, so the value must be one the variable
// could have held; a per-title directory recorded under that key would name a path that, fed back
// in, would namespace a second time. It keeps the entry symmetric with metadata.savedata_dir, which
// is also a root. The directory the guest used is the root plus the running title's id. Note that
// metadata.title_id does NOT reliably supply that: it is PROSPER_CAPTURE_TITLE, which only a handful
// of documented recipes set, so a default boot_trace run or an F9 grab records a root and no title.
// That is master's long-standing behaviour and not a regression -- before #2734 the recorded save
// root was equally title-less -- but do not read the pair as a complete identification of the save
// state. Sourcing metadata.title_id from save_title_namespace() when the env var is unset would fix
// it, and is deliberately left out of the #2734 change as a behaviour change to capture metadata.
//
// The root is re-derived through hle/fs/save_paths.hpp rather than restated here: a second copy of
// the default in this header could disagree with the one the guest actually wrote to.
void annotate_gpu_capture_save_roots(GpuCaptureMetadata& metadata);

// Parse the replay-only front-buffer identity. Bundle replay updates this value at each captured
// submit, so consumers must not cache the result across renderer callbacks.
uint64_t parse_gpu_replay_scanout_address(const char* value);

struct GpuCaptureBlob {
    uint64_t guest_addr = 0;
    uint64_t bytes_read = 0;
    uint64_t content_hash = 0;
    std::vector<uint8_t> bytes;
};

// An opt-in temporal audit for one realized graphics resource. The decoded identity is fixed when
// the draw is realized; the two blob references retain bytes sampled at that point and by ordinary
// deferred capture materialization after the submit. Keeping both reads makes a zero-filled short
// read distinguishable from guest-visible zero data and exposes resource reuse after realization.
struct GpuCaptureResourceSelector {
    uint64_t draw_index = 0;
    ShaderProgramStage stage = ShaderProgramStage::Vertex;
    uint32_t binding = 0;
};

// Capture-v46 input-side witness for the one resource selected by
// PROSPER_GPU_CAPTURE_RESOURCE_PROVENANCE.  The normalized ShaderResource is the front-half output;
// these fields retain the direct V# dwords and their PM4 write provenance so replay can decode the
// input independently.  Unsupported/ambiguous paths stay explicit instead of copying the output back
// into a structure that merely looks independent.
enum class GpuCaptureResourceInputMode : uint8_t {
    Unavailable = 0,
    DirectVSharp = 1,
};

enum class GpuCaptureResourceInputUnavailableReason : uint8_t {
    None = 0,
    CapturePredatesWitness = 1,
    NoSemanticState = 2,
    NonDirectResource = 3,
    InvalidSgprRange = 4,
    NoRawOrigin = 5,
    AmbiguousRawOrigin = 6,
    MissingWriteProvenance = 7,
    RawFormatUnavailable = 8,
    RawSizeUnavailable = 9,
    RawFormatAndSizeUnavailable = 10,
};

enum class GpuCaptureResourceInputVerdict : uint8_t {
    Unavailable = 0,
    FullMatch = 1,
    Mismatch = 2,
};

struct GpuCaptureResourceProvenance {
    uint64_t draw_index = 0;
    ShaderProgramStage stage = ShaderProgramStage::Vertex;
    uint32_t binding = 0;
    ResourceClass resource_class = ResourceClass::ConstantBuffer;
    uint64_t guest_addr = 0;
    uint64_t requested_bytes = 0;
    uint32_t srt_offset = 0xFFFFFFFFu;
    uint32_t sgpr_base = 0xFFFFFFFFu;
    uint32_t realization_blob_index = 0xFFFFFFFFu;
    uint32_t post_blob_index = 0xFFFFFFFFu;
    uint64_t post_blob_offset = 0;
    uint64_t realization_content_hash = 0;
    uint64_t post_content_hash = 0;
    GpuCaptureResourceInputMode input_mode = GpuCaptureResourceInputMode::Unavailable;
    GpuCaptureResourceInputUnavailableReason input_unavailable_reason =
        GpuCaptureResourceInputUnavailableReason::CapturePredatesWitness;
    uint8_t input_write_provenance_mask = 0;
    uint32_t input_sh_register_base = 0xFFFFFFFFu;
    std::array<uint32_t, 4> input_dwords{};
    // Same encoding as GpuState::sh_prov: bit 63 is the indirect path, remaining bits are the
    // command order. input_write_sources uses GpuState::pack_prov_src (queue/fold/Jump depth).
    std::array<uint64_t, 4> input_last_writes{};
    std::array<uint64_t, 4> input_write_sources{};
};

struct GpuCaptureShaderVersion {
    uint64_t content_hash = 0;
    std::vector<uint32_t> words;
};

// Raw RDNA2 retained for realized graphics stages and failed operations. Each version is capped at
// 64 KiB and ends at the first decoded s_endpgm/unknown instruction or that cap. Equal byte streams
// share one version.
struct GpuCaptureRawShaderVersion {
    uint64_t content_hash = 0;
    bool has_endpgm = false;
    std::vector<uint32_t> words;
};

struct GpuCapturedResource {
    ShaderResource resource;
    // Exact base-resource byte span planned by the capture that produced this record. v1-v27 leave
    // this zero and materialize with their historical footprint rules.
    uint64_t captured_size = 0;
    uint32_t blob_index = 0xFFFFFFFFu;
    uint64_t blob_offset = 0;
    uint64_t metadata_size = 0;
    uint32_t metadata_blob_index = 0xFFFFFFFFu;
    uint64_t metadata_blob_offset = 0;
    // GPU-internal resources have no guest address. Capture their initial contents explicitly;
    // ordered replay materializes one shared instance so mutations remain visible to later work.
    std::vector<uint8_t> internal_bytes;

    struct BufferTableEntryBlob {
        uint32_t blob_index = 0xFFFFFFFFu;
        uint64_t blob_offset = 0;
    };
    // Capture-blob references parallel to ShaderResource::table_entries. The descriptor words and
    // normalized identity remain in ShaderResource; these records bind each entry to its own exact
    // pre-submit backing without putting capture-only indices into the live resource contract.
    std::vector<BufferTableEntryBlob> table_entry_blobs;
    // v74 (#3807): the live renderer's buffer-source gate found nothing mapped at this draw buffer's
    // address, so it bound its all-zero fallback and read no guest bytes. The record carries no blob
    // BY DESIGN -- there were no bytes -- and replay binds the same fallback (capture_source_gate.hpp).
    // False on every older capture and on every resource whose bytes were captured.
    bool source_unavailable = false;
};

struct GpuCapturedTable {
    bool present = false;
    std::vector<GpuCapturedResource> resources;
};

// v69 field-wise wire record size, excluding its draw-count prefix. Not sizeof a C++ struct.
inline constexpr size_t kGpuCaptureFragmentEntryRecordBytes = 159;
struct GpuCapturedDraw {
    std::vector<uint32_t> vs;
    std::vector<uint32_t> gs;
    std::vector<uint32_t> fs;
    ResolvedPipelineState ps;
    GpuCapturedTable vrt;
    GpuCapturedTable prt;
    uint32_t vertex_count = 3;
    uint32_t instance_count = 1;
    // #1256 (v23): the RAW draw-packet count (DrawIndexAuto/DrawIndex index_count) and indexed flag as
    // decoded from the guest, BEFORE realization. For a non-indexed draw the realized vertex_count must
    // equal raw_draw_count; a divergence is a decode/realization bug (--inspect-only flags it). 0 = unknown.
    uint32_t raw_draw_count = 0;
    bool raw_indexed = false;
    uint64_t raw_draw_modifier = 0;
    int32_t vertex_offset = 0;
    std::vector<uint32_t> indices;
    uint64_t color0_base = 0;
    uint32_t color0_width = 0, color0_height = 0;
    uint64_t color1_base = 0;
    uint32_t color1_width = 0, color1_height = 0;
    // v34: complete RDNA2 color-target identity. Slots 0/1 mirror the named legacy fields.
    std::array<DrawItem::ColorTargetBinding, kColorTargetCount> color_targets{};
    uint64_t draw_index = 0;
    uint64_t command_order = 0;
    uint32_t vs_raw_shader_index = 0xFFFFFFFFu;
    uint32_t fs_raw_shader_index = 0xFFFFFFFFu;
    // v31: optional separately-installed vertex main stage and its exact graphics-LDS allocation.
    uint32_t vs_chain_raw_shader_index = 0xFFFFFFFFu;
    uint32_t vertex_lds_dwords = 0;
    // v36: exact fixed-function pixel-stage ABI required to recompile the retained raw graphics
    // programs. Older captures deliberately leave both unavailable.
    PixelInputMapping pixel_inputs{};
    PixelSystemInputMapping system_inputs{};
    bool has_pixel_inputs = false;
    bool has_system_inputs = false;
    // v63: actual guest fragment launch width supplied at realization's compiler boundary.
    // Distinct from stored/effective SPIR-V subgroup width and a replay diagnostic override.
    // Pre-v63 and externally supplied draws remain explicitly unavailable.
    bool fragment_wave_config_available = false;
    bool ps_wave32 = false;
    // v64: actual producing RSRC1_PS.FLOAT_MODE; missing legacy metadata is unknown, not mode0.
    FragmentFloatMode ps_float_mode{};
    GraphicsFloatMode vertex_float_mode{};   // v77: producing physical VS or merged GS launch
    FloatTransportConfig float_transport{};
    FragmentFloatFlags ps_float_flags{}; // v67: independent producing launch flags
    FragmentLaunchRsrc1 ps_launch_rsrc1{}; // v67: exact observed word, not inferred policy
    FragmentEntryFacts ps_entry{}; // v69: observed window, not launched/required SGPRs
    RasterLaunchFacts ps_raster_launch{};
    bool ps_entry_source_available = false; // immutable producing raw/SOURCE pair retained
    // v70: exact chosen logical-wave inputs and immutable complete raw windows. No serialized
    // proof grants admission: materialization/compiler independently rederive original-PC bounds
    // and initialization; stored and raw rendering use the same owned execution transaction.
    std::shared_ptr<const GraphicsOwnedWaveDraw> owned_waves;
    // v72 (#3135 P5): the merged-NGG description the live renderer ran this draw through.
    std::shared_ptr<const NggSubgroupDraw> ngg_subgroup;
};

struct GpuCapturedCompute {
    std::vector<uint32_t> spirv;
    GpuCapturedTable resources;
    ComputeLaunchDimensions launch;
    uint64_t code_addr = 0;
    uint64_t dispatch_index = 0;
    uint64_t submit_no = 0;
    uint64_t command_order = 0;
    // v37: exact VkPipeline required-subgroup/full-subgroups contract used by the stored module.
    // Zero retains the historical portable shader path.
    uint32_t required_subgroup_size = 0;
    // v39: source and semantic launch ABI for deterministic current-translator replay. The optional
    // device capability fields describe the capture host; rendering intersects/replaces them with
    // the replay device's actual capabilities before recompiling.
    uint32_t raw_shader_index = 0xFFFFFFFFu;
    ComputeShaderConfig recompile_config{};
    bool recompile_config_available = false;
};

struct GpuCapturedOperation {
    SubmitOperationKind kind = SubmitOperationKind::Draw;
    uint64_t source_index = 0;
    uint64_t command_order = 0;
    bool realized = false;
};

// Ordered address-backed DMA_DATA. Guest addresses preserve the semantic identity; blob references
// bind the source and destination to their exact pre-submit backing versions for standalone replay.
// For a selector-1 GDS destination, destination_blob_index instead names the complete shared 64 KiB
// pre-submit GDS snapshot and destination_blob_offset is the GDS byte offset. Metadata-only captures
// leave both endpoint indices unavailable, as they do for every other resource payload.
struct GpuCapturedDmaCopy {
    uint64_t dst = 0, src = 0;
    uint32_t bytes = 0, sels = 0;
    uint64_t command_order = 0;
    uint64_t packet_addr = 0;
    uint32_t destination_blob_index = 0xFFFFFFFFu;
    uint64_t destination_blob_offset = 0;
    uint32_t source_blob_index = 0xFFFFFFFFu;
    uint64_t source_blob_offset = 0;
};

struct GpuCapturedStageDiagnostic {
    ShaderProgramStage stage = ShaderProgramStage::Vertex;
    uint64_t program_addr = 0;
    uint32_t raw_shader_index = 0xFFFFFFFFu;
    bool recompiled = false;
    bool resource_table_present = false;
    uint32_t resource_count = 0;
    RecompileCoverage coverage;
    uint32_t descriptor_issue_count = 0;
    uint32_t first_descriptor_issue = 0xFFFFFFFFu;
    // v35: the exact descriptor metadata supplied to the failed recompiler invocation. Earlier
    // captures retained only presence/count, which was enough to describe the failure but not to
    // retry it offline: table-dependent SMEM/MUBUF/MIMG lowering rejected before reaching the real
    // unsupported instruction. Resource bytes are normally absent from this diagnostic table;
    // the v60 opt-in failed-input snapshot can retain bounded capture-time buffer bytes. That
    // snapshot does not make the failed operation renderable or establish post-draw contents.
    GpuCapturedTable resource_table;
    // v42: exact semantic launch/user-SGPR inputs supplied to a failed compute recompile. Resource
    // state alone cannot reproduce compute translation; graphics stages and older captures leave
    // this explicitly unavailable.
    ComputeShaderConfig recompile_config{};
    bool recompile_config_available = false;
};

struct GpuCapturedOperationFailure {
    SubmitOperationKind kind = SubmitOperationKind::Draw;
    uint64_t source_index = 0;
    uint64_t command_order = 0;
    RealizationFailureReason reason = RealizationFailureReason::None;
    bool pipeline_present = false;
    ResolvedPipelineState pipeline;
    uint64_t color0_base = 0;
    uint32_t color0_width = 0;
    uint32_t color0_height = 0;
    uint64_t color1_base = 0;
    uint32_t color1_width = 0;
    uint32_t color1_height = 0;
    // v34: complete failed-draw target identity. Slots 0/1 mirror the named legacy fields.
    std::array<DrawItem::ColorTargetBinding, kColorTargetCount> color_targets{};
    uint32_t vertex_count = 0;
    uint32_t instance_count = 0; // v58; zero means unknown (or a known zero count)
    // v60: exact graphics retry inputs. Absent on earlier files and early failures.
    bool vertex_retry_config_available = false;
    uint32_t vertex_lds_dwords = 0;
    PixelInputMapping pixel_inputs{};
    bool has_pixel_inputs = false;
    bool capture_vertex_position = false;
    // v61: exact fragment system-input mapping and wave width for failed-stage retries.
    bool fragment_retry_config_available = false;
    PixelSystemInputMapping system_inputs{};
    bool has_system_inputs = false;
    bool ps_wave32 = false;
    FragmentFloatMode ps_float_mode{};
    GraphicsFloatMode vertex_float_mode{};   // v77: producing physical VS or merged GS launch
    FloatTransportConfig float_transport{};
    FragmentFloatFlags ps_float_flags{};
    FragmentLaunchRsrc1 ps_launch_rsrc1{};
    ComputeLaunchDimensions compute_launch;
    std::vector<GpuCapturedStageDiagnostic> stages;
};

// Host-rendered pixels retained across submits. The HLE renderer does not write these pixels back to
// guest memory, so a standalone replay must seed its RTT cache explicitly to reproduce consumers whose
// producer was in an earlier submit.
enum class GpuCaptureColorFormat : uint32_t {
    Rgba8Unorm = 1,
    Rgba16Float = 2,
    R11G11B10Float = 3,
    R8Unorm = 4,
    R32Uint = 5,
    R32Float = 6,
    Rg8Unorm = 7,
    Rgba32Float = 8,
    Rg16Float = 9,
    R16Float = 10,
    R8Uint = 11,
    Rg8Uint = 12,
    Rgba8Uint = 13,
    R16Uint = 14,
    Rg16Uint = 15,
    Rgba16Uint = 16,
    Rg32Uint = 17,
    Rgba32Uint = 18,
    R8Sint = 19,
    Rg8Sint = 20,
    Rgba8Sint = 21,
    R16Sint = 22,
    Rg16Sint = 23,
    Rgba16Sint = 24,
    R32Sint = 25,
    Rg32Sint = 26,
    Rgba32Sint = 27,
    Rgb10a2Uint = 28,
    R16Unorm = 29,
    Rg16Unorm = 30,
    Rgba16Unorm = 31,
    Rg32Float = 32,
    Rgb10a2Unorm = 33,
};
inline constexpr size_t kGpuCaptureColorFormatCount =
    static_cast<size_t>(GpuCaptureColorFormat::Rgb10a2Unorm);

struct GpuCaptureRttSeed {
    uint64_t guest_addr = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    GpuCaptureColorFormat format = GpuCaptureColorFormat::Rgba8Unorm;
    std::vector<uint8_t> rgba;
    GpuCaptureRttDccMetadata dcc_metadata;
};

enum class GpuCaptureDsFormat : uint32_t {
    D32Float = 1,
    D32FloatS8 = 2,
};

// Exact host depth/stencil attachment contents retained across submits. These planes are detached
// from guest tiled memory, just like RTT pixels, so a final-submit capsule needs an explicit copy of
// every valid plane selected by the persistent renderer cache.
struct GpuCaptureDsSeed {
    uint64_t depth_read_base = 0;
    uint64_t depth_write_base = 0;
    uint64_t stencil_read_base = 0;
    uint64_t stencil_write_base = 0;
    uint64_t htile_data_base = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    GpuCaptureDsFormat format = GpuCaptureDsFormat::D32Float;
    // Which array slice of the allocation this surface is. A cube shadow map is ONE six-layer guest
    // allocation whose faces share every base above and differ only here, so without it two faces
    // are the same identity: the writer rejects the second as a duplicate and a restore cannot
    // replay them distinctly. Serialized in a v55 tail; captures below v55 read back as slice 0,
    // which is exactly what every non-layered surface is.
    uint32_t slice = 0;
    bool depth_valid = false;
    bool stencil_valid = false;
    std::vector<uint8_t> depth;
    std::vector<uint8_t> stencil;
};

struct GpuCaptureFile {
    // In-memory provenance for version-dependent materialization. This is populated by capture/read;
    // the on-disk header remains the single serialized version field.
    uint32_t format_version = 0;
    GpuCaptureMetadata metadata;
    std::vector<GpuCaptureBlob> blobs;
    std::vector<GpuCaptureShaderVersion> shader_versions;
    std::vector<GpuCaptureRawShaderVersion> raw_shader_versions;
    std::vector<GpuCaptureRttSeed> rtt_seeds;
    std::vector<GpuCaptureDsSeed> ds_seeds;
    std::vector<GpuCapturedDraw> draws;
    std::vector<GpuCapturedCompute> computes;
    std::vector<GpuCapturedDmaCopy> dma_copies;
    std::vector<GpuCapturedOperation> operations;
    std::vector<GpuCapturedOperationFailure> failure_diagnostics;
    std::vector<GpuCaptureResourceProvenance> resource_provenance;
    bool failure_diagnostics_available = false;
    bool expected_output_valid = false;
    uint64_t expected_output_hash = 0;
    uint64_t expected_output_bytes = 0;
};

// Reader returns the number of bytes copied. The capture zero-fills the unread suffix, matching the
// live renderer's guarded-copy behavior for partially committed guest resources.
using CaptureMemoryReader = std::function<size_t(uint64_t guest_addr, uint8_t* dst, size_t bytes)>;
using CaptureRttSeedReader = std::function<bool(uint64_t guest_addr, GpuCaptureRttSeed& seed)>;
using CaptureRttSeedSnapshotReader =
    std::function<bool(std::vector<GpuCaptureRttSeed>& seeds, std::string& error)>;
using CaptureDsSeedSnapshotReader =
    std::function<bool(std::vector<GpuCaptureDsSeed>& seeds, std::string& error)>;

bool capture_draw_items(const std::vector<DrawItem>& items, const GpuCaptureMetadata& metadata,
                        const CaptureMemoryReader& reader, GpuCaptureFile& out, std::string& error,
                        const CaptureRttSeedReader& rtt_reader = {});
// Use the same interval planner as capture_submit_items, without reading guest bytes. The returned
// amount includes merged resource allocation ranges, admitted mip-chain prefixes, and each
// independently owned scalar-word observation.
// A positive preflight authorizes only this one draw's guest-resource copy; it does not establish
// producer/dependency closure or bound RTT/DS seed snapshots.
bool preflight_gpu_capture_draw_resources(const DrawItem& draw, uint64_t resource_limit_bytes,
                                          uint64_t& planned_bytes, std::string& error);
// Pre-submit snapshot of exactly one already-realized draw. The caller must independently prove
// that omitting other operations from the same submit does not change this draw's inputs/output.
bool capture_gpustate_selected_draw(const GpuState& state, const DrawItem& draw,
                                    const GpuCaptureMetadata& metadata,
                                    uint64_t resource_limit_bytes,
                                    GpuCaptureFile& out, std::string& error);
bool capture_submit_items(const std::vector<DrawItem>& draws,
                          const std::vector<ComputeItem>& computes,
                          const std::vector<SubmitOperation>& operations,
                          const GpuCaptureMetadata& metadata,
                          const CaptureMemoryReader& reader, GpuCaptureFile& out,
                          std::string& error, const CaptureRttSeedReader& rtt_reader = {},
                          const std::vector<OperationRealizationFailure>& failures = {},
                          const std::vector<GpuState::DmaCopy>& dma_copies = {},
                          uint64_t resource_limit_bytes = 0,
                          const uint8_t* pre_submit_compute_gds = nullptr,
                          size_t pre_submit_compute_gds_bytes = 0);
bool capture_gpustate_submit(const GpuState& state, uint64_t submit_no,
                             uint32_t width, uint32_t height,
                             const GpuCaptureMetadata& metadata,
                             GpuCaptureFile& out, std::string& error,
                             uint64_t resource_limit_bytes = 0);
bool capture_gpustate_target_submit(const GpuState& state, uint64_t submit_no,
                                    uint32_t width, uint32_t height,
                                    uint32_t target_width, uint32_t target_height,
                                    const GpuCaptureMetadata& metadata,
                                    GpuCaptureFile& out, std::string& error);
// Is there a compute dispatch with a tiled image that atomic operations would reach through a buffer?
// Its module in a capture below v84 expects that buffer in linear order: only a recompile replays it.
bool capture_has_guest_order_atomics(const GpuCaptureFile& capture);
bool serialize_gpu_capture(const GpuCaptureFile& capture, std::vector<uint8_t>& bytes,
                           std::string& error);
bool deserialize_gpu_capture(const std::vector<uint8_t>& bytes, GpuCaptureFile& capture,
                             std::string& error);
bool write_gpu_capture(const std::string& path, const GpuCaptureFile& capture, std::string& error);
bool read_gpu_capture(const std::string& path, GpuCaptureFile& capture, std::string& error);

struct GpuReplayFrame {
    struct ResourceInstance {
        uint64_t guest_addr = 0;
        uint32_t blob_index = 0xFFFFFFFFu;
        std::vector<uint8_t> bytes;
    };
    GpuCaptureMetadata metadata;
    std::vector<GpuCaptureBlob> blobs;
    std::vector<ResourceInstance> resource_instances;
    std::vector<GpuCaptureRttSeed> rtt_seeds;
    std::vector<GpuCaptureDsSeed> ds_seeds;
    std::vector<DrawItem> items;
    std::vector<ComputeItem> computes;
    std::vector<ReplayDmaCopy> dma_copies;
    std::vector<GpuCapturedOperation> operations;
    std::vector<GpuCaptureRawShaderVersion> raw_shader_versions;
    std::vector<GpuCapturedOperationFailure> failure_diagnostics;
    std::vector<GpuCaptureResourceProvenance> resource_provenance;
    bool failure_diagnostics_available = false;
    bool expected_output_valid = false;
    uint64_t expected_output_hash = 0;
    uint64_t expected_output_bytes = 0;
};

bool materialize_gpu_replay(const GpuCaptureFile& capture, GpuReplayFrame& replay, std::string& error);

struct GpuDependencyGraph;
class GpuCaptureObservationReports;

// A normalized capture for read-only reports. Its backing allocations and runtime-shaped
// metadata stay private: successful inspection cannot be promoted to executable replay.
class GpuCaptureObservation final {
public:
    GpuCaptureObservation() = default;
    GpuCaptureObservation(const GpuCaptureObservation&) = delete;
    GpuCaptureObservation& operator=(const GpuCaptureObservation&) = delete;
    GpuCaptureObservation(GpuCaptureObservation&&) noexcept;
    GpuCaptureObservation& operator=(GpuCaptureObservation&&) noexcept;

private:
    struct PendingStages {
        bool vertex = false;
        bool fragment = false;
    };
    GpuReplayFrame normalized_;
    std::vector<PendingStages> pending_stages_;
    uint32_t format_version_ = 0;
    bool available_ = false;

    friend bool materialize_gpu_capture_observation(const GpuCaptureFile&, GpuCaptureObservation&,
                                                    std::string&);
    friend bool build_gpu_capture_observation_graph(const GpuCaptureObservation&,
                                                    GpuDependencyGraph&, std::string&);
    friend class GpuCaptureObservationReports;
};

bool materialize_gpu_capture_observation(const GpuCaptureFile& capture,
                                         GpuCaptureObservation& observation, std::string& error);

// Byte range the capture planner reserves for one descriptor. This includes decoded/tiled image
// storage when it is larger than the descriptor's declared byte count.
uint64_t gpu_capture_resource_footprint(const ShaderResource& resource);

// Exact supported GFX10 DCC control-surface span for one descriptor, or zero when the descriptor is
// uncompressed or outside the currently validated SW_64KB_R_X single-sample/base-level contract.
uint64_t gpu_capture_dcc_metadata_footprint(const ShaderResource& resource);
// Metadata whose layout nobody knows (single-sample HTILE): such an image is decoded as plain texels,
// so its base bytes decide every pixel.
inline bool metadata_is_not_read(const ShaderResource& resource) {
    return resource.compression_enabled && !gpu_capture_dcc_metadata_footprint(resource);
}

// The Vulkan frontend owns the RTT and persistent DS caches and registers these hooks when its renderer
// is installed. Normal capture queries only RTT addresses referenced by the selected submit; final bundle
// export snapshots both complete caches. Replay restores serialized surfaces before draw zero.
using ReplayRttSeedWriter = std::function<bool(const GpuCaptureRttSeed& seed, std::string& error)>;
using ReplayDsSeedWriter = std::function<bool(const GpuCaptureDsSeed& seed, std::string& error)>;
void set_gpu_capture_rtt_seed_reader(CaptureRttSeedReader reader);
// The live renderer's draw-buffer source gate (#3807, capture_source_gate.hpp): true when the
// renderer binds its all-zero fallback for a draw buffer at `guest_addr` because nothing is mapped
// there. The frontend registers it with the renderer; with no probe registered (tests, tools) no
// resource is ever recorded as a placeholder and capture keeps its historical fail-closed shape.
using CaptureBufferSourceProbe = std::function<bool(uint64_t guest_addr)>;
void set_gpu_capture_buffer_source_probe(CaptureBufferSourceProbe probe);
bool read_gpu_capture_rtt_seed(uint64_t guest_addr, GpuCaptureRttSeed& seed, std::string& error);
// Add one exact live renderer target to a capture unless it is already dependency-seeded. Used by
// frame-boundary capture for a held VideoOut scanout that may predate every submit in the window.
bool capture_gpu_rtt_seed(GpuCaptureFile& capture, uint64_t guest_addr, std::string& error);
void set_gpu_capture_rtt_seed_snapshot_reader(CaptureRttSeedSnapshotReader reader);
bool read_all_gpu_capture_rtt_seeds(std::vector<GpuCaptureRttSeed>& seeds, std::string& error);
void set_gpu_replay_rtt_seed_writer(ReplayRttSeedWriter writer);
bool restore_gpu_replay_rtt_seeds(const std::vector<GpuCaptureRttSeed>& seeds, std::string& error);
void set_gpu_capture_ds_seed_snapshot_reader(CaptureDsSeedSnapshotReader reader);
bool read_all_gpu_capture_ds_seeds(std::vector<GpuCaptureDsSeed>& seeds, std::string& error);
bool gpu_capture_ds_seed_snapshot_available();
// Add only live depth/stencil checkpoints referenced by this capsule's realized draws. Standalone
// pre-render captures otherwise replay a read-only depth pass against a newly-cleared attachment.
bool capture_referenced_gpu_ds_seeds(
    GpuCaptureFile& capture, std::string& error,
    const std::vector<GpuCaptureDsSeed>* pre_submit_seeds = nullptr);
void set_gpu_replay_ds_seed_writer(ReplayDsSeedWriter writer);
bool restore_gpu_replay_ds_seeds(const std::vector<GpuCaptureDsSeed>& seeds, std::string& error);
uint64_t gpu_capture_hash(const uint8_t* data, size_t size);
inline uint64_t gpu_capture_hash(const std::vector<uint8_t>& data) {
    return gpu_capture_hash(data.data(), data.size());
}
bool gpu_capture_output_nonzero_matches(const std::vector<uint8_t>& output, size_t min_nonzero,
                                        size_t max_nonzero, size_t* observed = nullptr);
const char* shader_program_stage_name(ShaderProgramStage stage);
const char* realization_failure_reason_name(RealizationFailureReason reason);

// While a runtime one-shot capture is pending (from begin_requested_gpu_capture until its
// PendingGpuCapture is destroyed by finish_requested_gpu_capture), the submit being captured needs
// its presented frame as CPU pixels: the capsule's output oracle, and the accept/reject input of an
// output-triggered candidate. The live renderer keeps its targets GPU-resident regardless and only
// routes that submit's present through the CPU path (#3895). Movable, not copyable; inert unless
// activated, so hand-built pending captures in tests and tools do not engage it.
class GpuCaptureCpuOutputHold {
public:
    GpuCaptureCpuOutputHold() = default;
    ~GpuCaptureCpuOutputHold();
    GpuCaptureCpuOutputHold(const GpuCaptureCpuOutputHold&) = delete;
    GpuCaptureCpuOutputHold& operator=(const GpuCaptureCpuOutputHold&) = delete;
    GpuCaptureCpuOutputHold(GpuCaptureCpuOutputHold&& other) noexcept : active_(other.active_) {
        other.active_ = false;
    }
    GpuCaptureCpuOutputHold& operator=(GpuCaptureCpuOutputHold&& other) noexcept;
    void activate();
    bool active() const { return active_; }
private:
    bool active_ = false;
};
bool gpu_capture_requires_cpu_output();
uint32_t gpu_capture_cpu_output_hold_count_for_test();
// True while the PROSPER_GPU_CAPTURE window is open (see env_capture_requires_portable_compute):
// capture-bound compute then compiles device-independent storage paths. False on a normal run.
bool env_gpu_capture_requires_portable_compute();

// Runtime hook used by execute_and_present. PROSPER_GPU_CAPTURE=<path> captures exactly one realized
// submit. MIN_DRAWS/MAX_DRAWS, COMPUTE_ADDR, SHADER_ADDR, and TARGET_DIM select a candidate class;
// PROSPER_GPU_CAPTURE_AT=N then selects the zero-based matching invocation (default first match).
struct PendingGpuCapture {
    struct MemorySnapshot {
        uint64_t guest_addr = 0;
        size_t bytes_read = 0;
        std::vector<uint8_t> bytes;
    };
    std::string path;
    GpuCaptureFile capture;
    // Hand-built pending captures used by tests/tools already carry a complete capture. Runtime
    // begin_requested_gpu_capture explicitly clears this while it owns metadata only.
    bool materialized = true;
    bool output_triggered = false;
    size_t output_min_nonzero = 0;
    size_t output_max_nonzero = 0;
    // Deferred captures finish after ordered producers have mutated memory. Preserve the known
    // pre-submit DMA endpoints and backend-owned GDS here, then combine them with the exact
    // post-producer operation realization during finish.
    std::vector<MemorySnapshot> pre_submit_memory;
    std::vector<uint8_t> pre_submit_compute_gds;
    // #3908: the pre-submit contents of every colour target this submit's draws write, read
    // BEFORE the submit ran. A deferred capture materializes after execution, when the live cache
    // already holds the submit's own output for exactly those targets; their seeds must come from
    // here. `pre_submit_rtt_absent` lists targets that did not exist yet (no seed). Every other
    // address is unchanged by the submit's draws and is still read live.
    std::vector<GpuCaptureRttSeed> pre_submit_rtt_seeds;
    std::vector<uint64_t> pre_submit_rtt_absent;
    bool pre_submit_rtt_seeds_taken = false;
    // A deferred capture materializes after the submit. Depth/stencil checkpoints must come from
    // before it, even when the submit writes the same persistent attachment it reads.
    std::vector<GpuCaptureDsSeed> pre_submit_ds_seeds;
    bool pre_submit_ds_seeds_taken = false;
    std::string pre_submit_ds_error;
    bool resource_provenance_armed = false;
    GpuCaptureResourceSelector resource_provenance_selector;
    uint32_t resource_provenance_matches = 0;
    std::string resource_provenance_error;
    GpuCaptureResourceProvenance resource_provenance;
    GpuCaptureBlob resource_provenance_realization_blob;
    GpuCaptureCpuOutputHold cpu_output_hold;
    // Created by the PROSPER_GPU_CAPTURE environment path (not an interactive grab or a hand-built
    // pending capture); its completion closes the environment capture window.
    bool env_capture = false;
};
bool parse_gpu_capture_resource_selector(std::string_view text,
                                         GpuCaptureResourceSelector& selector);
GpuCaptureResourceInputVerdict gpu_capture_resource_input_verdict(
    const GpuCaptureResourceProvenance& provenance,
    const ShaderResource& normalized_resource);
const char* gpu_capture_resource_input_unavailable_reason_name(
    GpuCaptureResourceInputUnavailableReason reason);
void snapshot_pending_gpu_capture_draw_resource(
    PendingGpuCapture* pending, const DrawItem& draw,
    const CaptureMemoryReader& reader = {}, const GpuState* semantic_state = nullptr);
void snapshot_pending_gpu_capture_compute_gds(PendingGpuCapture* pending,
                                              const uint8_t* data, size_t bytes);
std::unique_ptr<PendingGpuCapture> begin_requested_gpu_capture(
    const std::vector<DrawItem>& draws, const std::vector<ComputeItem>& computes,
    const std::vector<SubmitOperation>& operations, uint32_t width, uint32_t height,
    const GpuState* semantic_state = nullptr, uint64_t submit_no = 0,
    uint64_t semantic_draw_count = UINT64_MAX,
    const std::vector<OperationRealizationFailure>* exact_failures = nullptr,
    bool defer_materialization = false);
bool finish_requested_gpu_capture(std::unique_ptr<PendingGpuCapture> pending,
                                  const std::vector<uint8_t>& output, std::string& error,
                                  const std::vector<DrawItem>* draws = nullptr,
                                  const std::vector<ComputeItem>* computes = nullptr,
                                  const std::vector<SubmitOperation>* operations = nullptr,
                                  const GpuState* semantic_state = nullptr,
                                  const std::vector<OperationRealizationFailure>* exact_failures = nullptr);

// Interactive one-shot capture (frame_grab tool): arm a capture from a hotkey WITHOUT predicting a
// submit index ahead of time. The next drawing invocation reaching begin_requested_gpu_capture() writes
// a .prgcap to `path` and disarms, bypassing the env AT/AFTER/MIN selectors. Thread-safe: arm on the
// app's main thread, consumed on the render thread. Off unless armed; the env PROSPER_GPU_CAPTURE path
// is unaffected. interactive_gpu_capture_armed() lets the caller (e.g. the app) know a grab is pending
// so it can also snapshot the presented pixels for that frame.
void request_interactive_gpu_capture(const std::string& path);
bool interactive_gpu_capture_armed();

// The per-resource blob ceiling's parse/clamp rules (#2440), exported for test. Returns the byte
// ceiling for a PROSPER_CAPTURE_BLOB_MAX_MB value; `note` receives a reason when the input was
// rejected or clamped, and is left untouched when the value was taken as given.
uint64_t capture_blob_max_bytes_from_env_for_test(const char* env, std::string* note);

} // namespace prosper::gpu
