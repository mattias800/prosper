// live_renderer.hpp — register prosper's live Vulkan submit renderer.
//
// Extracted from boot_trace so boot_trace and prosper-app share ONE renderer instead of duplicating
// the ~200-line DrawItem→Vulkan compositor. On every guest GPU submit with draws, it composites the
// draws (recompiled VS/PS + detiled textures + resources) into an RGBA frame and hands it to the
// present layer (present_write_frame → present_readback). All the boot-time diagnostics
// (PROSPER_RENDER_*, PROSPER_DUMP_*, PROSPER_TESTTEX, …) are preserved and remain env-gated.
#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

#include "shared/diagnostics/frame_dump_policy.hpp"
#include "shared/texture/texture_decode_cache_policy.hpp"
#include "shared/texture/texture_decode_diagnostic.hpp"
#include "gpu/execute/gpu_execute.hpp"          // GuestGpuWriteQuery — the in-submit mutation proof
#include "gpu/recompiler/spirv_fragment_vote_lowering.hpp"

namespace prosper::frontend {

// Snapshot the initialized graphics driver cache before an _Exit frontend terminates.
// Waits up to one second to acquire the compilation lock; cache extraction and disk I/O
// are not time-bounded. Never initializes a renderer or destroys resources.
bool flush_live_graphics_pipeline_cache();

// Metadata-only production queries: no device initialization and no completion wait.
prosper::gpu::GraphicsProducerStatus live_graphics_producer_status();
bool live_graphics_raw_source_current(const prosper::GuestMappingLease&, uint64_t address,
                                      uint32_t bytes);
bool live_graphics_raw_allocation_current(const prosper::GuestMappingLease&,
                                          const prosper::GuestDirectAllocation&);

// Opt-in cumulative work on the calling renderer thread. Disabled is unobserved, not zero work.
// Footprints count actual CPU RTT extent calculations, excluding extra watched-address diagnostics.
struct GuestWriteDrainWork {
    bool observed = false;
    uint64_t calls = 0;
    uint64_t rtt_footprints = 0;
    uint64_t prepared_drains = 0;
    uint64_t rtt_erases = 0;
    uint64_t rtt_dcc = 0;
};
GuestWriteDrainWork guest_write_drain_work_for_thread();

// The decoded-texture identity map lives for one SUBMIT (#1691). A submit is cut into a new graphics
// span at every interleaved compute/DMA operation, and that split is exactly what could rewrite guest
// texture bytes mid-submit, so an entry crossing a span boundary must carry proof that nothing wrote
// the range it decoded.
//
// Reuse inside the span that produced the entry keeps the historical span-local guarantee and needs
// no proof. Crossing a span boundary needs all three of:
//
//   * `current_source_size` != 0 — a known validated source range. It is the persistent decode
//     cache's own range for this identity, and is deliberately zero for resources that cache does
//     not validate (captured replay backing, storage images, unsupported DCC states). Those keep the
//     pre-#1691 span lifetime rather than being retained against a range nobody established.
//   * the entry's range still being THIS binding's range. The resolved range is not a pure function
//     of `TextureDecodeKey`: it switches to the DCC metadata plane when live metadata content reads
//     as a fast clear, and it can follow the HLE allocation registry's pitch — neither is in the key.
//     An entry retained over the base texels must therefore not be served to a binding that now
//     resolves to the metadata plane, or a metadata-only rewrite between spans would read as
//     journal-clean over a range that is no longer the authority. The persistent cache makes exactly
//     this comparison before its own reuse; a fast path that short-circuits it must not assert less.
//   * `journal_query` == Unchanged — the ordered in-submit journal proves no retained GPU operation
//     wrote that range since the entry was established. Overlap means the guest GPU did write it
//     (the #780 stale-copy shape); Unknown (journal inactive, overflowed, or from a different submit)
//     is not evidence of anything. Both force a fresh resolve through the persistent cache's exact
//     validation, which is the pre-#1691 behavior.
//
// `journal_query` is ignored when the spans match, so a same-span caller may pass any value rather
// than paying for a query whose verdict cannot matter — this runs once per texture reference.
bool submit_local_texture_decode_reusable(uint64_t entry_span, uint64_t current_span,
                                          uint64_t entry_source_addr, uint64_t entry_source_size,
                                          uint64_t current_source_addr, uint64_t current_source_size,
                                          prosper::gpu::GuestGpuWriteQuery journal_query);

// Identity-scope accounting for the decoded-texture map, maintained unconditionally so a routed run
// and a regression test can both assert on it. `decodes` counts full CPU resolves (the work #1691
// removes), `same_span_reuses` is what the old span-scoped map already served, `cross_span_reuses` is
// what submit scope adds, and `invalidations` counts entries dropped because the journal could not
// prove their backing unchanged. Per-thread, like the renderer's other submit-scoped state.
struct TextureDecodeScopeStats {
    uint64_t decodes = 0;
    uint64_t same_span_reuses = 0;
    uint64_t cross_span_reuses = 0;
    uint64_t invalidations = 0;
    // Retained entries whose pixels the persistent cache did NOT take, so the scratch slot is their
    // only storage and had to be pinned against a later span's decode. Exported because it is the
    // only observable that distinguishes "the pin path ran" from "the pin path was never reached":
    // a test can otherwise pass while covering nothing, since an entry backed by persistent storage
    // survives a span boundary whether or not pinning works.
    uint64_t scratch_pins = 0;
    // Encoded source bytes handed to admitted persistent entries; excludes guest reads.
    uint64_t source_snapshot_copied_bytes = 0;
    uint64_t source_snapshot_transferred_bytes = 0;
    // Requested exact linear decoder footprints, reused readable prefixes, and remaining
    // post-decode snapshot reads. Logical bytes, not physical memory-bandwidth measurements.
    uint64_t decoder_snapshot_candidate_bytes = 0;
    uint64_t decoder_snapshot_reused_bytes = 0;
    uint64_t late_snapshot_read_bytes = 0;
    uint64_t cube_snapshot_guest_bytes = 0;
    uint64_t cube_snapshot_renderer_bytes = 0;
    uint64_t cube_snapshot_refusals = 0;
    // Actual preparation work, including work whose result is later discarded. These counters
    // constrain admission ordering without relying on elapsed time or unchanged output pixels.
    uint64_t dcc_metadata_read_attempts = 0;
    uint64_t dcc_metadata_read_bytes = 0;
    uint64_t compute_import_span_queries = 0;
    uint64_t generic_source_copied_bytes = 0;
    uint64_t generic_source_copy_deferrals = 0;
};
TextureDecodeScopeStats texture_decode_scope_stats();
void reset_texture_decode_scope_stats();

// Bytes actually uploaded for one non-texture (vertex/index/storage/constant) buffer binding whose
// descriptor declares `declared_bytes`. A vertex fetch may index anywhere inside the declared range,
// so anything clamped away reads as zeros in the shader and collapses geometry to a point — the
// #1427 failure, where a 1 MiB clamp erased 44 of 248 Blue Prince hall draws with no diagnostic.
// The result is dword-aligned and bounded by a ceiling far above real content, which
// PROSPER_MAX_BUFFER_UPLOAD_MB (1..64) may lower for a same-build A/B of the #1427 collapse. Any
// short upload — from that ceiling or the override — is reported by the caller rather than
// silently dropped; only the sub-dword alignment remainder is dropped without a report.
uint32_t buffer_upload_bytes(uint32_t declared_bytes);

// Resolve the bounded decoded-texture cache budget. An explicit MiB string preserves the
// PROSPER_TEXTURE_DECODE_CACHE_MB contract; without one, the budget follows one eighth of host
// physical memory, clamped to [1 GiB, 2 GiB]. Keeping this policy pure makes the memory tradeoff
// directly testable without constructing a renderer or depending on the test host's RAM size.
size_t texture_decode_cache_limit_bytes(const char* override_mib,
                                        uint64_t physical_memory_bytes);

// Exact frontend shape for guest 2D_MSAA IMAGE_LOAD represented as four R32F array layers.
// Exposed so a regression can prove nearby counts/formats/layouts remain fail-visible before upload.
bool sampled_msaa_fetch_shape_supported(const prosper::gpu::ShaderResource& resource,
                                        bool is_storage_image,
                                        bool reflected_msaa_fetch);

// Preserve an ordinary guest R11G11B10F sampled texture in its native packed-HDR representation.
// Expanding this format to RGBA8 is not merely a precision loss: every channel above 1.0 is clamped,
// which removes the light energy from environment maps before the shader can consume it. Keep the
// first exact path deliberately narrow; compressed, sRGB, array/cube/volume, and storage images retain
// their existing materialization until those shapes have their own upload contracts.
bool native_r11_sampled_upload_supported(const prosper::gpu::ShaderResource& resource);
// The same for a 10:10:10:2 UNORM texture in guest memory: uploaded as it is, not cut to eight bits.
bool native_rgb10a2_sampled_upload_supported(const prosper::gpu::ShaderResource& resource);

// Native BCn sampled upload (#3873): the Vulkan format (as its numeric VkFormat value) a guest BCn
// texture of this SHAPE uploads as when the device can sample it, or 0 when it keeps the CPU
// decoder. Only plain single-surface 2D textures qualify: cube, volume, array, compressed (DCC) and
// non-Texture resources keep decoding. A texture declaring a mip chain qualifies only with
// `allow_declared_mips`: the backend cannot blit-generate levels for a block format, so the renderer
// passes it only when the guest's OWN chain can be placed and uploaded
// (shader_resource_block_mip_chain_plan); any other chain keeps the decoder's generated levels. Views stay UNORM even for sRGB T#s (NOTE(#263) in
// render_runner.h). BC6H UF16 returns 0 by default and so keeps the decoder, which clamps to
// UNORM8: its HDR range over-brightens in a gamma-space pipeline (#4496). With
// PROSPER_NATIVE_BC6H_HDR it maps to BC6H_UFLOAT. Signed variants never reach the renderer
// (gen5_image_format skips them).
uint32_t native_bc_sampled_format(const prosper::gpu::ShaderResource& resource,
                                  bool allow_declared_mips);
// Whether BC6H takes the native HDR upload (PROSPER_NATIVE_BC6H_HDR). Off by default; see the
// definition for why.
bool native_bc6h_hdr_enabled();

// Reconstruct the independently addressable CB_COLOR identities belonging to a sampled thin-2D
// mip chain. Tiled allocations are tail-first/reverse: level zero is generally not the allocation
// base, while every packed-tail level shares that base. The result describes address layout only;
// the caller must still prove which identities currently exist in the renderer-owned target cache.
struct RendererMipChainLayout {
    std::array<uint64_t, 16> level_ids{};
    uint32_t level_count = 0;
};
RendererMipChainLayout renderer_mip_chain_layout(uint64_t level_zero_address,
                                                 uint32_t width, uint32_t height,
                                                 uint32_t bytes_per_texel,
                                                 uint32_t tile_mode,
                                                 uint32_t declared_mip_levels);

// Apply the remaining runtime gates to a texture_decode_cache_candidate(). Keeping the candidate
// explicit is important: DCC metadata can provide a nonzero source span even when renderer-owned
// color is authoritative, but that metadata must never make guest decode-cache state eligible.
bool persistent_texture_decode_cache_eligible(bool guest_decode_candidate,
                                              bool compute_image_hit,
                                              bool is_storage_image,
                                              bool cache_disabled,
                                              bool compression_supported,
                                              size_t cache_limit,
                                              size_t source_size);

// Graphics currently lowers sampled 2D arrays to a 2D base-slice image. Array descriptors retain
// the allocation base plus the selected mip's per-layer offset, so CPU decode must begin at that
// offset (except for packed mip tails, whose coordinates are relative to the shared block base).
uint64_t texture_decode_source_address(uint64_t gpu_address,
                                       uint32_t image_dimension,
                                       bool in_mip_tail,
                                       uint32_t layer_mip_offset_bytes);

// Once an exact source has been validated while a working write watch is armed, the retained encoded
// copy is redundant: Unchanged permits reuse, while Dirty/Unknown conservatively forces a re-decode.
// Sources that double as decoded pixels and audit modes still need their byte-exact baseline.
bool texture_source_snapshot_can_follow_watch(bool source_matches_pixels,
                                              bool validation_audit_enabled,
                                              bool watch_active,
                                              size_t retained_source_bytes,
                                              size_t expected_source_bytes);

// Register the live renderer. `frame_dir` only selects where explicitly requested periodic BMPs are
// written; it does not enable them. PROSPER_NO_FRAME_DUMPS remains a final kill switch even when a
// caller explicitly requests dumps.
void register_live_renderer(const std::string& frame_dir = ".",
                            bool dump_bmps = kFrameDumpsByDefault,
                            prosper::gpu::FragmentWavePolicy wave_policy = prosper::gpu::FragmentWavePolicy::Strict);

// #2215: which OS thread is currently inside a live submit-render callback, or 0.
//
// The thread sampler in hle_kernel.cpp suspends OTHER threads to read their context, so a
// thread_local cannot answer this — the question is asked from a different thread than the one it
// is about. A single process-wide slot can be, and one slot is enough because the renderer already
// documents a single-present-thread contract.
//
// This exists to split the collapsed frame exactly. Measured on Blue Prince: 530 ms/flip inside
// these callbacks against 938 ms/flip wall, so ~43% of the frame is time the renderer is not
// running at all — and attributing that half by inspecting a six-frame host-stack walk misfiles
// any sample taken deep inside ucrtbase, because the renderer frame falls off the end.
std::atomic<unsigned long>& renderer_callback_tid();

// True when `native_tid` is the thread currently inside a submit-render callback. A mismatch reads
// as "outside": if a second thread ever entered concurrently it would overwrite the slot, and a
// diagnostic that reports the wrong bucket is better than one that asserts.
bool tid_is_in_renderer_callback(unsigned long native_tid);

// RAII publisher. Restores the PREVIOUS value rather than clearing to 0, so a nested or re-entrant
// callback cannot leave the slot empty while an outer one is still running.
struct ScopedRendererCallbackTid {
    unsigned long previous;
    ScopedRendererCallbackTid();
    ~ScopedRendererCallbackTid();
};

} // namespace prosper::frontend
