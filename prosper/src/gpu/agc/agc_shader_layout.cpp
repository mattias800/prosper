// agc_shader_layout.cpp — see agc_shader_layout.hpp. V# decode + the front-half resource-table build.
#include "gpu/agc/agc_shader_layout.hpp"
#include "diagnostics/diag_clock.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/producer_taint.hpp"
#include "gpu/texture/tile.hpp"
#include "host/memory/deferred_guest_result.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "diagnostics/env_cache.hpp"   // cached PROSPER_* gates on per-draw/per-resource paths
#include "diagnostics/env_submit.hpp"   // PROSPER_ENV_ON_PER_SUBMIT: re-sampled each submit
#include <atomic>
#include <algorithm>
#include <bit>
#include <climits>
#include <cstdio>
#include <string_view>
#include <cstdlib>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_set>
#include <set>
#include <vector>

namespace prosper::gpu {

// Guest-memory readability probe (defined in gpu_executor.cpp, same lib) — used by the gated
// PROSPER_DUMP_TILERAW diagnostic to avoid a SIGSEGV on a mis-decoded texture base.
bool guest_readable(uint64_t addr, uint32_t bytes);

// PROSPER_SHARPLOG residue classification (#1590).
//
// A descriptor that decodes as nonsense has two very different causes that produce identical
// register dumps: guest data prosper mis-parsed, or memory nobody ever initialised. The evidence
// that separates them is already sitting in the rejected dwords — whether they hold a MAPPED
// ADDRESS, and which mapping. A guest-module address is real guest data. An address a few hundred
// bytes below the top of a large anonymous read/write mapping is a THREAD STACK, so the descriptor
// is an uninitialised local and the question becomes "which call was supposed to fill it".
//
// This exists because that step was skipped once already and cost a lane its conclusion: #1590's
// `0x00007f88c71ffeb0` was read as "host stack residue" and therefore blamed on an HLE that
// returned success without writing an out-parameter. prosper runs GUEST threads on host pthread
// stacks, so a `0x7f…` value says nothing about whose stack it is until the mapping is named — and
// naming it showed the residue was the guest's own uninitialised local, with no HLE involved.
//
// Linux-only (reads /proc/self/maps); elsewhere it reports nothing rather than guessing. Bounded:
// the map is re-read only for a value never classified before, at most kMapsReadBudget times per
// run, so an every-draw reject path cannot turn a diagnostic into a syscall storm. A value that
// resolves to no mapping still consumes its slot — "not mapped" is an answer, and re-asking it
// every draw is exactly the storm this budget exists to prevent.
static std::string describe_mapped_address(uint64_t value) {
#ifdef __linux__
    if (value < 0x10000ull || value >= (1ull << 48)) return {};   // too small / above the 48-bit VA space
    static constexpr int kMapsReadBudget = 32;
    static std::mutex mx;
    static std::set<uint64_t> classified;
    static int reads_left = kMapsReadBudget;
    std::lock_guard<std::mutex> lk(mx);
    if (!classified.insert(value).second || reads_left <= 0) return {};
    --reads_left;
    FILE* f = fopen("/proc/self/maps", "re");
    if (!f) return {};
    char line[512];
    std::string out;
    while (fgets(line, sizeof line, f)) {
        unsigned long long lo = 0, hi = 0;
        char perms[8] = {};
        char path[256] = {};
        // "<lo>-<hi> <perms> <off> <dev> <inode> [path]". The path is optional; the leading space in
        // the conversion skips the column padding, so an anonymous mapping yields n == 3 rather than
        // a path made of spaces.
        const int n = sscanf(line, "%llx-%llx %7s %*s %*s %*s %255[^\n]", &lo, &hi, perms, path);
        if (n < 3 || value < lo || value >= hi) continue;
        char buf[384];
        snprintf(buf, sizeof buf,
                 "0x%llx-0x%llx %s %.2f MiB, +0x%llx from base, -0x%llx from top%s%s",
                 lo, hi, perms, (double)(hi - lo) / (1024.0 * 1024.0),
                 (unsigned long long)(value - lo), (unsigned long long)(hi - value),
                 (n >= 4 && path[0]) ? " " : "", (n >= 4 && path[0]) ? path : "");
        out = buf;
        break;
    }
    fclose(f);
    return out;
#else
    (void)value;
    return {};
#endif
}

AgcPixelInputControls derive_agc_pixel_input_controls(const AgcShaderHeader* producer,
                                                      const AgcShaderHeader* pixel) {
    AgcPixelInputControls out;
    const uint32_t producer_count = producer && producer->output_semantics &&
                                    producer->num_output_semantics <= 64
        ? producer->num_output_semantics : 0u;

    // The no-PS form used by sceAgcCreateInterpolantMapping maps the producer's declared outputs
    // directly. Normal rendering always supplies a PS and takes the semantic-matching path below.
    if (!pixel) {
        const uint32_t n = std::min<uint32_t>(producer_count, 32u);
        for (uint32_t i = 0; i < n; ++i) {
            const AgcShaderSemantic& semantic = producer->output_semantics[i];
            const uint32_t slot = semantic.hardware_mapping() < 32u
                ? semantic.hardware_mapping() : i;
            const bool passthrough = semantic.is_custom();
            out.controls[i] = slot | (passthrough ? 0x420u : 0u) |
                              (semantic.is_flat_shaded() ? 0x400u : 0u);
            out.valid_mask |= 1u << i;
            if (passthrough) out.passthrough_mask |= 1u << i;
        }
        return out;
    }

    if (!pixel->input_semantics || pixel->num_input_semantics > 32u) return out;
    for (uint32_t i = 0; i < pixel->num_input_semantics; ++i) {
        const AgcShaderSemantic& input = pixel->input_semantics[i];
        uint32_t control = 0x20u | (input.default_value() << 8); // constant if no output matches
        for (uint32_t j = 0; j < producer_count; ++j) {
            const AgcShaderSemantic& output = producer->output_semantics[j];
            if (output.semantic() == input.semantic() && output.hardware_mapping() < 32u) {
                control = output.hardware_mapping();
                if (input.is_custom()) {
                    // GFX10 explicit interpolation selects the producer PARAM through OFFSET while
                    // parameter-cache pass-through (OFFSET bit 5) and FLAT_SHADE expose each
                    // triangle vertex to v_interp_mov instead of fixed-function coefficients.
                    control |= 0x420u;
                    out.passthrough_mask |= 1u << i;
                }
                break;
            }
        }
        if (input.is_flat_shaded()) control |= 0x400u;
        out.controls[i] = control;
        out.valid_mask |= 1u << i;
    }
    return out;
}

// RDNA2 (GFX10/PS5) V# dword3 carries a COMBINED 7-bit FORMAT at bits[18:12] — NOT the separate GCN/PS4
// NFMT[14:12]/DFMT[18:15] split (reading that on a PS5 V# yields garbage fields, so every descriptor came
// out DataFormat::Unknown and fell back to Float32 downstream — e.g. a UNORM8 vertex color 0xffffffff
// became a float32 NaN → the title composite multiplied to black). Cross-checked against Kyty
// (Shader.h:585 `Format()=(fields[3]>>12)&0x7F` on the Gen5 path). The value list follows the RDNA2 ISA
// buffer-format table; the four game-observed anchors 56/64/74/77 are Kyty-confirmed.
// CONFIDENCE: HIGH on the anchors, MED on the rest of the table.
void rdna2_buffer_format(uint32_t fmt, DataFormat* out_fmt, uint32_t* out_components) {
    DataFormat f = DataFormat::Unknown; uint32_t n = 0;
    switch (fmt) {
        case  1: f = DataFormat::Unorm8;  n = 1; break;
        case  2: f = DataFormat::Snorm8;  n = 1; break;
        case  5: f = DataFormat::Uint8;   n = 1; break;
        case  6: f = DataFormat::Sint8;   n = 1; break;
        case  7: f = DataFormat::Unorm16; n = 1; break;
        case  8: f = DataFormat::Snorm16; n = 1; break;
        case 11: f = DataFormat::Uint16;  n = 1; break;
        case 12: f = DataFormat::Sint16;  n = 1; break;
        case 13: f = DataFormat::Float16; n = 1; break;
        case 14: f = DataFormat::Unorm8;  n = 2; break;
        case 15: f = DataFormat::Snorm8;  n = 2; break;
        case 18: f = DataFormat::Uint8;   n = 2; break;
        case 19: f = DataFormat::Sint8;   n = 2; break;
        case 20: f = DataFormat::Uint32;  n = 1; break;
        case 21: f = DataFormat::Sint32;  n = 1; break;
        case 22: f = DataFormat::Float32; n = 1; break;
        case 23: f = DataFormat::Unorm16; n = 2; break;
        case 24: f = DataFormat::Snorm16; n = 2; break;
        case 27: f = DataFormat::Uint16;  n = 2; break;
        case 28: f = DataFormat::Sint16;  n = 2; break;
        case 29: f = DataFormat::Float16; n = 2; break;
        case 36: f = DataFormat::Float10_11_11;       n = 3; break;
        case 50: f = DataFormat::Unorm2_10_10_10;     n = 4; break;
        case 51: f = DataFormat::Snorm2_10_10_10;     n = 4; break;
        case 54: f = DataFormat::Uint2_10_10_10;      n = 4; break;
        case 55: f = DataFormat::Sint2_10_10_10;      n = 4; break;
        case 56: f = DataFormat::Unorm8;  n = 4; break;   // 8_8_8_8_UNORM (vertex colors) — Kyty-confirmed
        case 57: f = DataFormat::Snorm8;  n = 4; break;
        case 60: f = DataFormat::Uint8;   n = 4; break;
        case 61: f = DataFormat::Sint8;   n = 4; break;
        case 62: f = DataFormat::Uint32;  n = 2; break;
        case 63: f = DataFormat::Sint32;  n = 2; break;
        case 64: f = DataFormat::Float32; n = 2; break;   // 32_32_FLOAT (UVs) — Kyty-confirmed
        case 65: f = DataFormat::Unorm16; n = 4; break;
        case 66: f = DataFormat::Snorm16; n = 4; break;
        case 69: f = DataFormat::Uint16;  n = 4; break;
        case 70: f = DataFormat::Sint16;  n = 4; break;
        case 71: f = DataFormat::Float16; n = 4; break;
        case 72: f = DataFormat::Uint32;  n = 3; break;
        case 73: f = DataFormat::Sint32;  n = 3; break;
        case 74: f = DataFormat::Float32; n = 3; break;   // 32_32_32_FLOAT (positions) — Kyty-confirmed
        case 75: f = DataFormat::Uint32;  n = 4; break;
        case 76: f = DataFormat::Sint32;  n = 4; break;
        case 77: f = DataFormat::Float32; n = 4; break;   // 32_32_32_32_FLOAT — Kyty-confirmed
        default: break;                                    // Unknown -> caller/recompiler fallback
    }
    if (out_fmt) *out_fmt = f;
    if (out_components) *out_components = n;
}

DecodedBufferDescriptor decode_buffer_descriptor(const uint32_t v[4]) {
    DecodedBufferDescriptor d;
    d.base        = ((uint64_t)v[0] | ((uint64_t)v[1] << 32)) & 0xFFFFFFFFFFFFull;  // Base48
    d.stride      = (v[1] >> 16) & 0x3FFFu;                                          // 14-bit stride
    d.num_records = v[2];
    const uint32_t raw_format = (v[3] >> 12) & 0x7Fu;
    rdna2_buffer_format(raw_format, &d.format, &d.num_components);
    // DST_SEL_X/Y/Z/W (#2869). Decoded only when the descriptor actually DECLARES a format: a V#
    // with FORMAT == 0 names no typed data, and prosper reaches such words through paths that
    // FABRICATE a descriptor rather than recover one — the raw-pointer scalar consumer whose words
    // 2/3 are zero because there is no descriptor (#2412), and the legacy Unknown -> Float32 vertex
    // fallback. Reading DST_SEL out of those zero words would say "every channel is constant 0" on
    // a descriptor the guest never wrote, turning a fallback that renders today into a silent black
    // fetch. That is a deliberate conservatism about PROSPER's fallbacks, not a claim that hardware
    // ignores DST_SEL when FORMAT is 0 — a format fetch through an unbound V# is undefined anyway,
    // and prosper already leaves it unresolved.
    if (raw_format != 0u) {
        d.dst_sel[0] = (uint8_t)((v[3] >> 0) & 0x7u);   // DST_SEL_X (WORD3 [2:0])
        d.dst_sel[1] = (uint8_t)((v[3] >> 3) & 0x7u);   // DST_SEL_Y ([5:3])
        d.dst_sel[2] = (uint8_t)((v[3] >> 6) & 0x7u);   // DST_SEL_Z ([8:6])
        d.dst_sel[3] = (uint8_t)((v[3] >> 9) & 0x7u);   // DST_SEL_W ([11:9])
    }
    const bool packed_word =
        d.format == DataFormat::Float10_11_11 || d.format == DataFormat::Unorm2_10_10_10 ||
        d.format == DataFormat::Snorm2_10_10_10 || d.format == DataFormat::Uint2_10_10_10 ||
        d.format == DataFormat::Sint2_10_10_10;
    // Packed loads accept only the exact selector shape the recompiler was built around: 2_10_10_10
    // uses X/Y/Z/W (0xFAC), while three-component 10_11_11_FLOAT uses X/Y/Z/1 (0x3AC), matching its
    // W=1 default. Other permutations/constants remain fail-closed (#370 review).
    // This used to say "until ShaderResource carries arbitrary DST_SEL through to SPIR-V", and since
    // #2869 it does — the MUBUF format lowering now routes each returned channel through the
    // descriptor's selector, packed fields included. The gate is nonetheless KEPT, because widening
    // it would change what live titles render and no title in the corpus has been observed supplying
    // a routed packed descriptor to justify the risk; relaxing it is follow-up work with its own
    // evidence, not a free consequence of this one. Note MTBUF is unaffected either way: its
    // consumers skip `forbid_unknown_fallback` (see `append_fetch`), and per RDNA2 ISA Table 31 a
    // tbuffer op uses identity routing regardless of the descriptor.
    const uint32_t packed_selector = v[3] & 0xFFFu;
    const bool supported_packed_selector =
        d.format == DataFormat::Float10_11_11 ? packed_selector == 0x3ACu
                                               : packed_selector == 0xFACu;
    const bool unsupported_scaled_2_10_10_10 = raw_format == 52u || raw_format == 53u;
    if ((packed_word && !supported_packed_selector) || unsupported_scaled_2_10_10_10) {
        d.format = DataFormat::Unknown;
        d.num_components = 0;
        d.forbid_unknown_fallback = true;
    }
    // num_records is in units of `stride` when strided, else raw bytes. Compute in 64-bit and clamp so a
    // 32-bit wrap (num_records is a full 32-bit field) can't produce a small value that slips a bogus
    // buffer under the caller's `size_bytes > 0x10000000` plausibility guard.
    uint64_t sz = d.stride ? (uint64_t)d.num_records * d.stride : (uint64_t)d.num_records;
    d.size_bytes = sz > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)sz;
    return d;
}

uint32_t buffer_element_bytes(DataFormat format, uint32_t components) {
    const bool packed_word =
        format == DataFormat::Float10_11_11 || format == DataFormat::Unorm2_10_10_10 ||
        format == DataFormat::Snorm2_10_10_10 || format == DataFormat::Uint2_10_10_10 ||
        format == DataFormat::Sint2_10_10_10;
    return packed_word ? 4u : data_format_bytes(format) * components;
}

uint32_t buffer_bytes_with_whole_elements(const DecodedBufferDescriptor& d, uint32_t word3,
                                          uint32_t element_bytes) {
    const uint32_t out_of_bounds_select = (word3 >> 28) & 3u;
    const bool by_index_only = out_of_bounds_select == 1u || out_of_bounds_select == 2u;
    if (!d.num_records || !by_index_only) return d.size_bytes;
    const uint64_t last = static_cast<uint64_t>(d.num_records - 1u) * d.stride + element_bytes;
    return static_cast<uint32_t>(
        std::min<uint64_t>(std::max<uint64_t>(last, d.size_bytes), UINT32_MAX));
}

DecodedBvhDescriptor decode_bvh_descriptor(const uint32_t v[4]) {
    DecodedBvhDescriptor d;
    const uint64_t base_256 = static_cast<uint64_t>(v[0]) |
                              (static_cast<uint64_t>(v[1] & 0xFFu) << 32);
    const uint64_t size_64_minus_one = static_cast<uint64_t>(v[2]) |
                                       (static_cast<uint64_t>(v[3] & 0x3FFu) << 32);
    d.base = base_256 << 8;
    d.size_bytes = (size_64_minus_one + 1u) << 6;
    d.type = static_cast<uint8_t>(v[3] >> 28);
    d.box_grow = static_cast<uint8_t>((v[1] >> 23) & 0xFFu);
    d.triangle_return_mode = (v[3] & (1u << 24)) != 0;
    d.box_node_64b = (v[3] & (1u << 20)) != 0;
    d.sort_enabled = (v[1] & (1u << 31)) != 0;
    return d;
}

// The Gen5 T# carries a 9-bit COMBINED IMG_FMT at dword1 bits[28:20] (the GFX10 image-format enum,
// not the GCN dfmt/nfmt split). Values 1..77 share the buffer-format numbering decoded by
// rdna2_buffer_format above; image-only values sit at 128+ — SRGB at 128..130, BC1..BC7 at 169..182 —
// per AMD's published GFX10 register database (mesa src/amd/registers/gfx10-rsrc.json, enum
// GFX10_FORMAT). Anchors: fmt=56 (8_8_8_8_UNORM) is Kyty-confirmed (Texture.cpp get_texture_format,
// gen5 path) AND is the title's live 1920x1080 composite T#; fmt=1 (8_UNORM) is the title's live
// 2048x1024 single-channel atlas. USCALED/SSCALED, 10/11-bit packed, depth, FMASK and video formats
// are deliberately left unmapped until a target needs them (callers log + skip, never assume RGBA8).
// CONFIDENCE: HIGH on 1..77 and the two live anchors, MED on the image-only rows (register-DB-derived,
// no game-observed instance yet).
bool gen5_image_format(uint32_t fmt, Gen5ImageFormatInfo* out) {
    Gen5ImageFormatInfo fi;
    auto plain = [&](DataFormat f, uint32_t n, bool srgb = false) {
        fi.format = f; fi.num_components = n; fi.bytes_per_block = data_format_bytes(f) * n; fi.srgb = srgb;
    };
    auto bcn = [&](DataFormat f, uint32_t n, uint32_t bpb, bool srgb = false, bool snorm = false) {
        fi.format = f; fi.num_components = n; fi.bytes_per_block = bpb;
        fi.block_width = fi.block_height = 4; fi.srgb = srgb; fi.snorm = snorm;
    };
    if (fmt == 54) {
        // GFX10_FORMAT_2_10_10_10_UINT: the packed word of format 50 read as four raw integers. The
        // Pathless copies a 400x400 image of this format into a 2D array in compute. The signed
        // packed formats (51 SNORM, 55 SINT) stay refused below, with every other packed word that
        // has no case of its own. CONFIDENCE: HIGH (Mesa's gfx10 register database and a live T#).
        fi.format = DataFormat::Uint2_10_10_10;
        fi.num_components = 4;
        fi.bytes_per_block = 4;
        if (out) *out = fi;
        return true;
    }
    if (fmt == 34) {
        // GFX10_FORMAT_10_11_11_UINT: the word of format 36 as three raw integers. The Pathless
        // samples a 256x256 image of this format in compute. CONFIDENCE: HIGH (the same database,
        // and a live T# whose DST_SEL is X/Y/Z/1).
        fi.format = DataFormat::Uint10_11_11;
        fi.num_components = 3;
        fi.bytes_per_block = 4;
        if (out) *out = fi;
        return true;
    }
    if (fmt == 36) {
        // GFX10_FORMAT_10_11_11_FLOAT — packed 32-bit R11G11B10F (R=bits[10:0], G=[21:11],
        // B=[31:22], unsigned small floats, no alpha). UE4's scene-color render-target format;
        // DOLL's final composite samples it at 3840x2160/1920x1080 (#294). The explicit image case
        // supplies its packed-texel byte size; rdna2_buffer_format also exposes the same value to the
        // vertex-fetch recompiler, which widens the packed unsigned mini-floats exactly (#370).
        // CONFIDENCE: HIGH (value from AMD's GFX10 register DB; live DOLL T#s confirmed fmt=36 at
        // scene-color dimensions).
        fi.format = DataFormat::Float10_11_11; fi.num_components = 3; fi.bytes_per_block = 4;
    } else if (fmt == 50) {
        // GFX10_FORMAT_2_10_10_10_UNORM — Mesa maps a logical R10G10B10A2 format to this enum.
        // DOLL's final composite PS samples a live 32x32 T# in this format; leaving it unmapped drops
        // the binding and rejects the entire scene-color writer. It is one packed 4-byte texel and the
        // live renderer expands it to RGBA8 before upload. CONFIDENCE: HIGH (Mesa DB + live T#).
        fi.format = DataFormat::Unorm2_10_10_10; fi.num_components = 4; fi.bytes_per_block = 4;
    } else if (fmt >= 1 && fmt <= 77) {          // shared with the V# buffer-format numbering
        DataFormat f = DataFormat::Unknown; uint32_t n = 0;
        rdna2_buffer_format(fmt, &f, &n);
        // Packed-word formats need an explicit image upload conversion and byte size. Float10_11_11
        // and Unorm2_10_10_10 have those dedicated cases above; the newly supported V#-only signed
        // and integer variants must remain fail-closed here instead of returning a zero-byte image.
        if (f != DataFormat::Unknown && data_format_bytes(f) != 0) plain(f, n);
    } else switch (fmt) {
        case 128: plain(DataFormat::Unorm8, 1, true); break;   // 8_SRGB
        case 129: plain(DataFormat::Unorm8, 2, true); break;   // 8_8_SRGB
        case 130: plain(DataFormat::Unorm8, 4, true); break;   // 8_8_8_8_SRGB
        case 133:
            // GFX10_FORMAT_5_6_5_UNORM. RE Engine keeps a full-screen 1920x1080 image of it, with a
            // DST_SEL of Z/Y/X/1. CONFIDENCE: HIGH (the same register database, and live T#s).
            fi.format = DataFormat::Unorm5_6_5;
            fi.num_components = 3;
            fi.bytes_per_block = 2;
            break;
        case 169: bcn(DataFormat::Bc1, 4,  8);        break;   // BC1_UNORM
        case 170: bcn(DataFormat::Bc1, 4,  8, true);  break;   // BC1_SRGB
        case 171: bcn(DataFormat::Bc2, 4, 16);        break;   // BC2_UNORM
        case 172: bcn(DataFormat::Bc2, 4, 16, true);  break;   // BC2_SRGB
        case 173: bcn(DataFormat::Bc3, 4, 16);        break;   // BC3_UNORM
        case 174: bcn(DataFormat::Bc3, 4, 16, true);  break;   // BC3_SRGB
        case 175: bcn(DataFormat::Bc4, 1,  8);                    break; // BC4_UNORM
        case 176: bcn(DataFormat::Bc4Snorm, 1, 8, false, true); break;   // BC4_SNORM
        case 177: bcn(DataFormat::Bc5, 2, 16);                    break; // BC5_UNORM
        case 178: bcn(DataFormat::Bc5Snorm, 2, 16, false, true); break;   // BC5_SNORM
        case 179: bcn(DataFormat::Bc6, 3, 16);              break; // BC6H_UFLOAT (decoded, #273)
        case 180: bcn(DataFormat::Bc6Signed, 3, 16, false, true); break;   // BC6H_SFLOAT
        case 181: bcn(DataFormat::Bc7, 4, 16);        break;   // BC7_UNORM
        case 182: bcn(DataFormat::Bc7, 4, 16, true);  break;   // BC7_SRGB
        default: break;                                         // unmapped -> false
    }
    if (out) *out = fi;
    return fi.format != DataFormat::Unknown;
}

// #320: gated raw-T# dump. Prints the exact 8 descriptor dwords alongside the decoded fields, so a
// size MIS-decode (raw bits disagree with the decode) is distinguishable from a wrong/unresolved
// descriptor at the source (raw bits genuinely encode the small size). PROSPER_TDUMP=1 dumps every
// decode; PROSPER_TDUMP=WxH restricts to descriptors whose DECODED size is exactly WxH. Distinct
// descriptors only (content-hashed), capped, async-log-safe (fprintf like the neighboring paths).
namespace {
struct TdumpFilter { bool on = false; uint32_t w = 0, h = 0; };
const TdumpFilter& tdump_filter() {
    static const TdumpFilter f = [] {
        TdumpFilter v;
        const char* e = getenv("PROSPER_TDUMP");
        if (!e || !*e) return v;
        v.on = true;
        unsigned w = 0, h = 0;
        if (sscanf(e, "%ux%u", &w, &h) == 2) { v.w = w; v.h = h; }
        return v;
    }();
    return f;
}
void tdump_report(const uint32_t t[8], const DecodedImageDescriptor& d) {
    const TdumpFilter& f = tdump_filter();
    if (!f.on) return;
    if (f.w && (d.width != f.w || d.height != f.h)) return;
    uint64_t hash = 1469598103934665603ull;
    for (int i = 0; i < 8; i++) { hash ^= t[i]; hash *= 1099511628211ull; }
    static std::mutex mx;
    static std::vector<uint64_t> seen;
    static int emitted = 0;
    std::lock_guard<std::mutex> lk(mx);
    if (emitted >= 512) return;
    for (uint64_t s : seen) if (s == hash) return;
    if (seen.size() < 4096) seen.push_back(hash);
    emitted++;
    fprintf(stderr,
            "[tdump] t=%08x %08x %08x %08x %08x %08x %08x %08x | base=0x%llx %ux%u fmt=%u type=%u "
            "tile=%u mips=%u..%u max_mip=%u depth=%u base_array=%u\n",
            t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7],
            (unsigned long long)d.base, d.width, d.height, d.format, d.type, d.tile_mode,
            d.base_level, d.last_level, d.max_mip, d.depth, d.base_array);
}
} // namespace

bool select_image_level(std::array<uint32_t, 8>& t8, uint32_t mip) {
    const DecodedImageDescriptor d = decode_image_descriptor(t8.data());
    const uint32_t level = d.base_level + mip;
    // A multisampled image keeps its sample count where others keep LAST_LEVEL.
    if (d.type == 14 || d.type == 15 || level > d.last_level) return false;
    t8[3] = (t8[3] & ~0x000FF000u) | (level << 12u) | (level << 16u);
    return true;
}

DecodedImageDescriptor decode_image_descriptor(const uint32_t t[8]) {
    DecodedImageDescriptor d;
    d.base      = (((uint64_t)t[0] | ((uint64_t)t[1] << 32)) & 0xFFFFFFFFFFull) << 8;             // Base40
    d.width     = (uint32_t)(((t[1] >> 30) & 0x3u) | (((t[2] >> 0) & 0xFFFu) << 2)) + 1;          // Width5
    d.height    = (uint32_t)((t[2] >> 14) & 0x3FFFu) + 1;                                          // Height5
    d.format    = (t[1] >> 20) & 0x1FFu;                                                           // Format
    d.tile_mode = (t[3] >> 20) & 0x1Fu;                                                            // TileMode (SW_MODE)
    d.base_level = (t[3] >> 12) & 0xFu;
    d.last_level = (t[3] >> 16) & 0xFu;
    d.max_mip    = (t[5] >> 4) & 0xFu;
    d.type      = (uint8_t)((t[3] >> 28) & 0xFu);                                                  // Type
    d.sample_count = (d.type == 14 || d.type == 15) ? (1u << d.last_level) : 1u;
    // WORD4.DEPTH is depth-1 for 3D, but the LAST_ARRAY slice for array resources.  BASE_ARRAY is
    // the first selected slice, so an array view contains last-first+1 layers (not last+1).
    const uint32_t depth_or_last = t[4] & 0x1FFFu;
    const bool is_array = d.type == 11 || d.type == 12 || d.type == 13 || d.type == 15;
    if (d.type == 10) {
        // ARRAY_PITCH bit 0 distinguishes a 3D SRV (depth relative to mip 0) from a UAV view,
        // where BASE_ARRAY/DEPTH are the first/last selected layers.
        const bool is_uav_view = (t[5] & 1u) != 0;
        if (is_uav_view) {
            d.base_array = (t[4] >> 16) & 0x1FFFu;
            d.depth = depth_or_last >= d.base_array
                ? depth_or_last - d.base_array + 1u : 0u;
        } else {
            d.depth = depth_or_last + 1u;
        }
    } else if (is_array) {
        d.base_array = (t[4] >> 16) & 0x1FFFu;
        d.depth = depth_or_last >= d.base_array
            ? depth_or_last - d.base_array + 1u : 0u;
    }
    d.dst_sel[0] = (uint8_t)((t[3] >> 0) & 0x7u);   // DST_SEL_X (WORD3 [2:0])
    d.dst_sel[1] = (uint8_t)((t[3] >> 3) & 0x7u);   // DST_SEL_Y ([5:3])
    d.dst_sel[2] = (uint8_t)((t[3] >> 6) & 0x7u);   // DST_SEL_Z ([8:6])
    d.dst_sel[3] = (uint8_t)((t[3] >> 9) & 0x7u);   // DST_SEL_W ([11:9])
    d.max_uncompressed_block_size = (t[6] >> 15) & 0x3u;
    d.max_compressed_block_size   = (t[6] >> 17) & 0x3u;
    d.meta_pipe_aligned           = ((t[6] >> 19) & 0x1u) != 0;
    d.write_compress_enabled      = ((t[6] >> 20) & 0x1u) != 0;
    d.compression_enabled         = ((t[6] >> 21) & 0x1u) != 0;
    d.alpha_is_on_msb             = ((t[6] >> 22) & 0x1u) != 0;
    d.color_transform             = ((t[6] >> 23) & 0x1u) != 0;
    const uint64_t metadata_field = (static_cast<uint64_t>(t[7]) << 8) | (t[6] >> 24);
    d.metadata_addr               = metadata_field << 8;
    tdump_report(t, d);
    return d;
}

// Plausibility gate for a candidate T#, shared by every materialization path. Descriptor tables are
// eight-dword aligned like V# tables, so a const-fold that recovers "eight dwords used as SRSRC" can
// hand over bytes that are not an image descriptor at all; these predicates are what separate those
// from a real one.
//
// BASE_ARRAY deliberately gates on the TYPE. A nonzero first slice used to be refused outright,
// because at the time (d43d82a6) nothing modelled the per-tile-mode slice stride and binding slice
// zero under a nonzero BASE_ARRAY would have sampled the wrong texels. #5237659e then implemented
// that stride for cube faces and 2D-array slices in image_base_level_view() — but the three
// call-site guards were left in place, so a layered T# still never reached the code that could
// resolve it. Refuse a nonzero BASE_ARRAY only where the byte origin is genuinely unmodelled (3D,
// MSAA, 1D-array), and let image_base_level_view() decide the rest; it still fails closed when the
// chain stride cannot be computed. CONFIDENCE: HIGH (the stride path has its own coverage, and the
// descriptor decode of BASE_ARRAY/LAST_ARRAY is pinned by test_build_shader_resources).
bool image_reject_reason_is_not_a_descriptor(const char* reason) {
    if (!reason) return false;
    static constexpr std::string_view kNotADescriptor[] = {
        "base-zero",        "base-below-low-pointer-guard",
        "zero-extent",      "inverted-array-range",
        "bad-image-type",   "extent-too-large",
        "dst-sel-reserved",
    };
    const std::string_view r(reason);
    for (const std::string_view k : kNotADescriptor)
        if (r == k) return true;
    return false;
}

const char* image_descriptor_reject_reason(const DecodedImageDescriptor& d) {
    if (d.base == 0) return "base-zero";
    // A base BELOW the PS5 guest-VA floor is as unusable as zero, and used to pass this screen (#2446).
    // Observed on PPSA04263 (GTA V) at gameplay with the compute materialization verdict logged:
    //
    //   pc=18 key=0xffffffff base=0x100        512x512 type=13 fmt=11 tile=24 -> materialize
    //   pc=18 key=0xffffffff base=0x20972c0000 512x512 type=13 fmt=11 tile=24 -> materialize
    //
    // `0x100` is 256 bytes. It is the signature of a fold that resolved `base + imm` with the base
    // unknown-or-zero — the same mechanism behind the bare-offset addresses recorded on #2412 (0x38,
    // 0xb0, 0x128, 0x1a0, 0x218). Those reach `readable()` and fail loudly; this one never got that far,
    // because only exact zero was screened, so it became a table entry.
    //
    // A materialized bogus resource is worse than a rejected one: lookups are first-match, so it can
    // occupy the provenance a real descriptor needed, and unlike a rejection it produces no diagnostic.
    //
    // The threshold ALIGNS WITH the raw-pointer guard in `resolve_dynamic_fetch` (`gpu_executor.cpp`,
    // the #2412 raw-pointer block: `if (ptr > 0x10000)`), whose comment says it "matches the consumer's
    // own null/low-pointer guard", so one address is not plausible to a pointer screen and implausible
    // to a descriptor screen.
    //
    // "Aligns with" rather than "matches", because the boundary value itself differs: the five existing
    // sites accept `> 0x10000` and this one accepts `>= 0x10000`, so exactly 0x10000 is rejected there
    // and accepted here. Deliberate under the discovery/validation split below — a screen that only
    // validates should not reject the one address its sibling happens to exclude — but the off-by-one is
    // real and stating it is cheaper than the next reader re-deriving whether it was intentional.
    //
    // NOT the `0x1000000000` PS5 guest-VA floor used by the two direct V# paths below, and the
    // difference is the two predicates' jobs rather than an inconsistency. Those paths are SPECULATIVE
    // DISCOVERY — they scan writable slots deciding whether arbitrary dwords even are a descriptor, so a
    // high floor buys them precision against false positives, alongside a stride requirement and a
    // 256 MiB extent ceiling. This predicate VALIDATES a descriptor already believed to be a T# by the
    // instruction that consumed it, so it must reject only what is genuinely unusable. Applying the
    // discovery floor here rejected 19 existing assertions whose synthetic bases (0x12000000,
    // 0x123456780, …) are incidental scaffolding for mip/DCC/format behaviour — an over-strict
    // validation screen throwing away descriptors that decode perfectly well.
    if (d.base < 0x10000ull) return "base-below-low-pointer-guard";
    if (d.width == 0 || d.height == 0) return "zero-extent";
    // depth = LAST_ARRAY - BASE_ARRAY + 1, and the decoder emits 0 for LAST_ARRAY < BASE_ARRAY —
    // a malformed inverted range, not a single layer. It must keep failing visibly (#2005).
    if (d.depth == 0) return "inverted-array-range";
    if (!valid_image_type(d.type)) return "bad-image-type";
    if (d.base_array != 0 && !image_type_has_modeled_layer_stride(d.type))
        return "base-array-on-unmodelled-type";
    if (d.width > 16384 || d.height > 16384) return "extent-too-large";
    // SQ_SEL 2 and 3 are RESERVED encodings. prosper already asserts this twice in its own source --
    // the `DecodedBufferDescriptor::dst_sel` comment in this file's header ("4/5/6/7 = the stored
    // R/G/B/A component (2 and 3 reserved)") and the buffer lowering in `rdna2_emit_alu.cpp`, which
    // refuses such a selector with `reject-dst-sel-reserved` rather than guessing a meaning for it.
    // The image path did not, and the asymmetry was not benign: all four T# selectors flow verbatim
    // into `ShaderResource::swizzle`, and the backend's `vkswz` maps anything outside {0,1,4,5,6,7}
    // to VK_COMPONENT_SWIZZLE_IDENTITY through a `default:` case. So a reserved selector became the
    // IDENTITY selector for its own position -- a wrong channel routing with no reject and no
    // diagnostic, which is exactly the failure the buffer comment warns about ("a plausible wrong
    // picture"). Reporting it here routes it through the existing drop-reason machinery instead
    // (PROSPER_SHARPLOG / PROSPER_DYNTRACE_FAIL), so the descriptor is visibly refused (#3587).
    //
    // This screens the ENCODING, not the routing. A T# is free to name any permutation of the six
    // defined selectors, constants included, and a one-component surface declaring identity
    // (R,G,B,A) is an ordinary descriptor -- `docs/gpu/RESOURCE_BINDING.md` § Ruled out records the
    // falsification of the opposite claim (#2731). Nothing here constrains which defined selector a
    // channel may carry.
    //
    // Placed LAST on purpose. `base-zero` must keep winning for a zero-base descriptor: the
    // explicit-null-image path in gpu_executor.cpp keys on that exact verdict string (plus an
    // all-zero eight-dword check) to publish a null binding, and an all-zero T# decodes all four
    // selectors as 0 (SQ_SEL_0, a DEFINED constant) rather than as reserved, so the two never
    // collide today -- but only this ordering keeps that true if either predicate moves.
    //
    // What a tightening can cost is a draw that renders TODAY, so the local capture corpus was swept
    // before landing it (`gpu_replay --inspect-only` over every `.prgcap` under ~/, 56 of which carry
    // resource records; 21 run directories spanning GTA V, Stray, Evergate, Asterix, DQ, Cobra and
    // others). 137,588 materialized resources, of which **15,370 are image-class** -- 15,041 TEX and
    // 329 STORAGE, the exact population this screen judges. Every one decodes to a selector word
    // built only from defined SQ_SELs: TEX shows seven distinct words (4567, 4561, 4001, 4444, 6547,
    // 4501, 0004), so the field is demonstrably live and routed rather than a constant default --
    // 1,203 TEX descriptors declare outright BGRA. Zero reserved selectors, in any position, in any
    // title. Those records all passed the OLD predicate, so they ARE the set this screen could newly
    // drop. (`.prgbundle` files are not in that count: gpu_replay rejects `--bundle` together with
    // `--inspect-only`, so the census route does not reach them.) The scan was validated on
    // hand-built reserved instances constructed outside the corpus, because a clean zero from an
    // instrument nobody has seen fire is not evidence (#3587).
    //
    // CONFIDENCE: HIGH on the encoding being reserved (published SQ_SEL enum, RDNA2 ISA document
    // 70648, and prosper's own two prior assertions). CONFIDENCE: HIGH that this drops nothing that
    // renders today, on that census. What the census cannot say is that no title ANYWHERE emits one
    // -- it covers the titles that already boot far enough to capture -- so the residual risk is a
    // T# prosper today mis-binds as identity becoming a visible, named drop instead, which is the
    // direction this project prefers.
    // WHY THIS IS UNCONDITIONAL WHERE THE BUFFER SCREEN NARROWS (#3610). The buffer precedent in
    // `rdna2_emit_alu.cpp:6439-6453` gates the identical reserved-selector check on
    // `dst_sel_routed && k < n`. The difference is the SITE, not the descriptor.
    //
    // That buffer check runs inside INSTRUCTION LOWERING, where a MUBUF instruction is in scope, and
    // its `n` is that opcode's component count -- how many components the instruction actually moves.
    // Narrowing to `k < n` there means "only the selectors this access uses". This screen runs in
    // DESCRIPTOR VALIDATION, with no instruction in scope and therefore no `n` to narrow by: it is
    // asked whether the descriptor itself is well-formed, before anything decides which components a
    // given access will read.
    //
    // So the check here is about the ENCODING, not about consumption. SQ_SEL 2 and 3 name nothing at
    // all; a descriptor carrying one is undecodable whoever later reads it, and the screen's job is
    // to say so rather than to predict which selectors some future instruction will touch.
    //
    // Two things an earlier version claimed that are FALSE, recorded precisely so they are not
    // re-derived -- and note what was wrong in each, because in the first it is the REASON and not
    // the conclusion:
    //
    //  - It said the buffer narrows because a buffer's component count varies PER FORMAT. It does
    //    not: `n` there is the MUBUF opcode's component count (rdna2_emit_alu.cpp:5743-5769), and a
    //    V# carries the identical four 3-bit DST_SEL selectors in the same WORD3[11:0]
    //    (agc_shader_layout.hpp:115-123). "There is no `n` HERE" was correct and this comment still
    //    depends on it; the per-format explanation for WHY was not.
    //  - It said all four image selectors always reach a view. `render_runner.h:8918` applies the
    //    swizzle only when `!r.is_storage_image`, so for a storage image none of them do -- and this
    //    screen judges 329 storage T#s in its own census above.
    //
    // Still open, and NOT settled by the census above: whether a DEFINED selector naming a channel
    // the format does not carry (SQ_SEL_W on a one-channel R32) is architecturally meaningful. The
    // census counted reserved selectors and does not pair selector words with formats, so it cannot
    // speak to that question either way.
    for (uint32_t k = 0; k < 4u; ++k)
        if (d.dst_sel[k] == 2u || d.dst_sel[k] == 3u) return "dst-sel-reserved";
    return nullptr;
}

// One line per shape: this view reads or writes level zero where a volume without mips keeps it.
static void warn_plain_level_zero_of_volume_chain(const DecodedImageDescriptor& d) {
    static std::mutex mutex;
    static std::set<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>> warned;
    const std::scoped_lock lock(mutex);
    if (warned.size() >= 16u ||
        !warned.emplace(d.width, d.height, d.depth, d.format, d.tile_mode).second)
        return;
    fprintf(stderr,
            "[t#] level 0 alone of a %u-level 3D texture is accessed with the single-level layout "
            "(#4842); its texels may be wrong: base=0x%llx %ux%ux%u fmt=%u tile_mode=%u\n",
            d.max_mip + 1u, static_cast<unsigned long long>(d.base), d.width, d.height, d.depth,
            d.format, d.tile_mode);
}

// A view of one level carries no compression metadata. Its texels are raw memory, which is wrong for a
// level that the guest cleared by its metadata alone.
static void warn_metadata_of_volume_level_unused(const DecodedImageDescriptor& d) {
    static std::mutex mutex;
    static std::set<uint64_t> warned;
    const std::scoped_lock lock(mutex);
    if (warned.size() >= 16u || !warned.insert(d.base).second) return;
    fprintf(stderr,
            "[t#] level %u of a compressed 3D texture is accessed without its metadata; a fast "
            "clear is not seen: base=0x%llx %ux%ux%u fmt=%u tile_mode=%u\n",
            d.base_level, static_cast<unsigned long long>(d.base), d.width, d.height, d.depth,
            d.format, d.tile_mode);
}

DecodedImageView image_base_level_view(const DecodedImageDescriptor& d,
                                       const Gen5ImageFormatInfo& fi) {
    DecodedImageView view;
    view.base = d.base;
    view.width = d.width;
    view.height = d.height;
    view.depth = d.depth;
    if (d.depth == 0) {
        view.supported = false;
        return view;
    }
    // Every early return below leaves `view.base` at the ALLOCATION base — no mip offset and, more
    // importantly, no slice offset. Reporting such a view supported under a non-zero BASE_ARRAY would
    // silently bind slice ZERO's texels for a descriptor that selects slice N: no error, no
    // validation failure, just the wrong image. The slice offset is applied in exactly one place (the
    // `thin_2d_layered` block at the bottom), so every path that does not reach it must fail closed on
    // BASE_ARRAY. This is not hypothetical — `tiled_mip_level_layout` legitimately reports
    // unsupported for any tile mode outside {LINEAR, 256B_S, 4KB_S, 64KB_S, 64KB_Z_X, 64KB_R_X}, and
    // that return is reached with `base_level == 0` for a perfectly ordinary layered descriptor.
    // CONFIDENCE: HIGH.
    const auto unshifted_view_supported = [&] { return d.base_level == 0 && d.base_array == 0; };
    // Plain 2D, 2D-array slices, and cube faces share the thin-2D mip placement. Every array slice or
    // cube face owns a complete independently aligned mip chain; the returned stride/offset lets a
    // backend gather the selected level without pretending those levels are tightly packed. 3D and
    // MSAA resources have different slice semantics and remain fail-closed for nonzero views.
    const bool thin_2d = d.type == 9 || d.type == 8;   // 1D: one row
    const bool thin_2d_layered = image_type_has_modeled_layer_stride(d.type);
    // Thick-3D (type 10) single-level views pack every level into the allocation's first
    // 64 KiB block (tiled_volume_tail_layout, proven against live Black Flag bytes), or lie
    // interleaved with the others (tiled_volume_mip_layout). Shapes that neither places stay refused
    // above level zero for the same silent-wrong-texels reason as every path below. Level zero alone
    // is then admitted with the plain single-level layout, which is not where a mipmapped volume
    // stores it (#4842).
    const bool volume_tail_3d = d.type == 10 && d.base_array == 0 && d.base_level == d.last_level;
    if (volume_tail_3d) {
        // Block-compressed volumes: the tail rule is in elements and the upload has no BCn
        // volume-tail reader, so they keep the base-level-only rule.
        if (!fi.bytes_per_block || fi.block_width > 1) {
            view.supported = unshifted_view_supported();
            if (view.supported && d.max_mip) warn_plain_level_zero_of_volume_chain(d);
            return view;
        }
        const TiledVolumeTailLayout tlayout = tiled_volume_tail_layout(
            d.width, d.height, d.depth, fi.bytes_per_block, d.tile_mode, d.max_mip, d.base_level);
        if (!tlayout.supported) {
            const auto level_layout = [&](uint32_t level) {
                return tiled_volume_mip_layout(d.width, d.height, d.depth, fi.bytes_per_block,
                                               d.tile_mode, d.max_mip, level);
            };
            // Level zero in the tail of a deep SW_64KB_S volume has no evidence yet.
            const bool sliced = d.tile_mode == static_cast<uint32_t>(TileMode::Sw64KbRX);
            if (!d.max_mip || !level_layout(d.base_level).supported ||
                (level_layout(0).in_tail && !sliced)) {
                view.supported = unshifted_view_supported();
                if (view.supported && d.max_mip) warn_plain_level_zero_of_volume_chain(d);
                return view;
            }
            view.volume_chain = true;   // `base` stays, as for a whole chain
            if (d.compression_enabled) warn_metadata_of_volume_level_unused(d);
            view.width = std::max(d.width >> d.base_level, 1u);
            view.height = std::max(d.height >> d.base_level, 1u);
            view.depth = std::max(d.depth >> d.base_level, 1u);
        } else {
            view.mip_offset = tlayout.byte_offset;
            view.in_mip_tail = true;
            view.mip_tail_bytes = tlayout.tail_block_bytes;
            view.mip_tail_x = tlayout.tail_x;
            view.mip_tail_y = tlayout.tail_y;
            view.width = std::max(d.width >> d.base_level, 1u);
            view.height = std::max(d.height >> d.base_level, 1u);
            view.depth = std::max(d.depth >> d.base_level, 1u);
        }
        view.chain_element_width = d.width;
        view.chain_element_height = d.height;
        view.chain_bytes_per_block = fi.bytes_per_block;
        view.chain_max_mip = d.max_mip;
        view.chain_base_level = d.base_level;
        // Tail levels share block zero: shifting base would lose the siblings (the same
        // rule as the thin-2D tail path at the bottom of this function).
        return view;
    }
    // 3D chain views (BASE_LEVEL != LAST_LEVEL) that no chain materializes stay refused:
    // the backend below builds one level per unplannable 3D binding, while the recompiler
    // lowers explicit-LOD 3D samples with the guest LOD (rdna2_emit_alu dim3d). An explicit
    // LOD past the image's available levels clamps to what the view holds, so admitting
    // such a view unshifted would bind level zero while declaring N levels, and a guest
    // LOD above zero would sample the clamped level zero instead of the requested chain
    // level -- the wrong texels, not undefined behavior (integer fetch/load out-of-range
    // semantics stay distinct). Mid-chain windows (BASE != 0) already refuse via the slice
    // guard below; the placeable BASE = 0 arm admits next.
    // Base-zero 3D chains over a proven all-in-tail pyramid materialize every declared
    // level (volume chain plan + backend), so they admit with the level-zero placement:
    // base unshifted (tail levels share block zero), extents unshifted, the tail
    // coordinates of level zero, and the allocation-wide provenance the plan reads.
    // A larger volume is placed by tiled_volume_mip_layout instead: every slab holds a whole
    // chain, so no level is one contiguous range and base stays at the allocation (#5561).
    // Mid-chain windows, contradictory ranges and anything neither derivation can place keep
    // the explicit refusal below.
    if (d.type == 10 && d.base_array == 0 && d.base_level == 0 && d.base_level != d.last_level) {
        // Placement is in elements: the 4x4 blocks of a compressed volume. Only powers of two are
        // known to shrink alike in blocks and in texels.
        const bool blocks = fi.block_width > 1;
        const uint32_t elements_x =
            blocks ? (d.width + fi.block_width - 1) / fi.block_width : d.width;
        const uint32_t elements_y =
            blocks ? (d.height + fi.block_height - 1) / fi.block_height : d.height;
        const bool chain_shape =
            fi.bytes_per_block && d.last_level <= d.max_mip &&
            (blocks ? std::has_single_bit(d.width) && std::has_single_bit(d.height)
                    : sampled_mip_chain_format_supported(fi.format, fi.num_components, true));
        bool placeable = chain_shape;
        TiledVolumeTailLayout first{};
        for (uint32_t level = 0; placeable && level <= d.last_level; ++level) {
            const TiledVolumeTailLayout tlayout = tiled_volume_tail_layout(
                elements_x, elements_y, d.depth, fi.bytes_per_block, d.tile_mode, d.max_mip, level);
            if (!tlayout.supported) {
                placeable = false;
                break;
            }
            if (level == 0) first = tlayout;
        }
        if (!placeable) {
            const TiledVolumeMipLayout chain =
                chain_shape ? tiled_volume_mip_layout(elements_x, elements_y, d.depth,
                                                      fi.bytes_per_block, d.tile_mode, d.max_mip, 0)
                            : TiledVolumeMipLayout{};
            // An SW_64KB_S allocation whose level zero is in the tail is the case above or a deeper
            // volume, which has no evidence yet.
            if (!chain.supported ||
                (chain.in_tail && d.tile_mode != static_cast<uint32_t>(TileMode::Sw64KbRX))) {
                view.supported = false;
                return view;
            }
            view.volume_chain = true;
            view.chain_element_width = elements_x;
            view.chain_element_height = elements_y;
            view.chain_bytes_per_block = fi.bytes_per_block;
            view.chain_max_mip = d.max_mip;
            return view;
        }
        view.chain_element_width = elements_x;
        view.chain_element_height = elements_y;
        view.chain_bytes_per_block = fi.bytes_per_block;
        view.chain_max_mip = d.max_mip;
        view.chain_base_level = 0;
        view.mip_offset = first.byte_offset;
        view.in_mip_tail = true;
        view.mip_tail_bytes = first.tail_block_bytes;
        view.mip_tail_x = first.tail_x;
        view.mip_tail_y = first.tail_y;
        view.width = d.width;
        view.height = d.height;
        view.depth = d.depth;
        return view;
    }
    if (d.type == 10 && d.base_level != d.last_level) {
        view.supported = false;
        return view;
    }
    if ((!thin_2d && !thin_2d_layered) || (d.base_array != 0 && !thin_2d_layered)) {
        view.supported = unshifted_view_supported();
        return view;
    }
    if (!fi.bytes_per_block || !fi.block_width || !fi.block_height) {
        view.supported = unshifted_view_supported();
        return view;
    }
    const uint32_t element_width = (d.width + fi.block_width - 1) / fi.block_width;
    const uint32_t element_height = (d.height + fi.block_height - 1) / fi.block_height;
    // The public RDNA2 definition says MAX_MIP is the allocation's final mip, but live PS5 AGC
    // emits a narrowly different storage-view encoding for the final pyramid level: BASE=LAST and
    // MAX_MIP=BASE-1 (Astro: 1920x1080, BASE/LAST=6, MAX_MIP=5). Hardware accepts that descriptor.
    // Extend only this exact one-level PS5 form; broader contradictory ranges remain rejected.
    uint32_t effective_max_mip = d.max_mip;
    if (d.max_mip != 0 && d.base_level == d.last_level &&
        d.base_level == static_cast<uint32_t>(d.max_mip) + 1u)
        effective_max_mip = d.base_level;
    const TiledMipLevelLayout layout = tiled_mip_level_layout(
        element_width, element_height, fi.bytes_per_block, d.tile_mode,
        effective_max_mip, d.base_level);
    // Invalid descriptors have no proven placement. A level whose byte origin is zero can still be
    // valid (including the final packed-tail mip), hence the explicit status rather than an offset
    // truthiness test.
    if (!layout.supported) {
        view.supported = unshifted_view_supported();
        return view;
    }
    view.chain_element_width = element_width;
    view.chain_element_height = element_height;
    view.chain_bytes_per_block = fi.bytes_per_block;
    view.chain_max_mip = effective_max_mip;
    view.chain_base_level = d.base_level;
    view.mip_offset = layout.byte_offset;
    view.in_mip_tail = layout.in_tail;
    view.mip_tail_bytes = layout.tail_block_bytes;
    view.mip_tail_x = layout.tail_x;
    view.mip_tail_y = layout.tail_y;
    if (d.base_level && !effective_max_mip) {
        view.supported = false;
        return view;
    }
    view.width = std::max(d.width >> d.base_level, 1u);
    view.height = std::max(d.height >> d.base_level, 1u);
    if (thin_2d_layered) {
        const size_t stride = tiled_mip_chain_bytes(
            element_width, element_height, fi.bytes_per_block, d.tile_mode, effective_max_mip);
        if (!stride || stride > UINT32_MAX || d.base_array > (UINT64_MAX - view.base) / stride) {
            view.supported = false;
            return view;
        }
        view.base += static_cast<uint64_t>(d.base_array) * stride;
        if (d.depth > 1) {
            view.layer_stride = stride;
            view.layer_mip_offset = view.in_mip_tail ? 0 : view.mip_offset;
            return view;
        }
    }
    // Non-tail mips own a disjoint byte range. Tail levels share the allocation's first block, so
    // shifting the guest pointer would lose sibling-preserving writeback and overstate readability.
    if (!view.in_mip_tail) view.base += view.mip_offset;
    return view;
}

void apply_image_view(ShaderResource& r, const DecodedImageDescriptor& d,
                      const Gen5ImageFormatInfo& format, const DecodedImageView& view) {
    r.format = format.format;
    r.num_components = format.num_components;
    r.srgb = format.srgb;
    r.gpu_addr = view.base;
    r.width = view.width;
    r.height = view.height;
    r.depth = view.depth;
    r.sample_count = d.sample_count;
    r.declared_mip_levels = d.sample_count > 1u || d.last_level < d.base_level
                                ? 1u
                                : static_cast<uint32_t>(d.last_level - d.base_level) + 1u;
    shader_resource_apply_mip_chain_provenance(r, view);
    r.tile_mode = d.tile_mode;
    r.in_mip_tail = view.in_mip_tail;
    r.mip_tail_offset = view.in_mip_tail ? static_cast<uint32_t>(view.mip_offset) : 0;
    r.mip_tail_bytes = view.mip_tail_bytes;
    r.mip_tail_x = view.mip_tail_x;
    r.mip_tail_y = view.mip_tail_y;
    r.layer_stride_bytes = static_cast<uint32_t>(view.layer_stride);
    r.layer_mip_offset_bytes = static_cast<uint32_t>(view.layer_mip_offset);
    r.max_uncompressed_block_size = d.max_uncompressed_block_size;
    r.max_compressed_block_size = d.max_compressed_block_size;
    const bool shifted_view = view.mip_offset != 0 || view.in_mip_tail || view.volume_chain;
    r.meta_pipe_aligned = !shifted_view && d.meta_pipe_aligned;
    r.write_compress_enabled = !shifted_view && d.write_compress_enabled;
    r.compression_enabled = !shifted_view && d.compression_enabled;
    r.alpha_is_on_msb = d.alpha_is_on_msb;
    r.color_transform = d.color_transform;
    r.metadata_addr = shifted_view ? 0 : d.metadata_addr;
    // T# TYPE -> MIMG dim (GFX10: 9=2D, 10=3D, 11=CUBE, 13=2D_ARRAY).
    r.img_dim = image_descriptor_dim(d);
    std::copy(std::begin(d.dst_sel), std::end(d.dst_sel), std::begin(r.swizzle));
}

void warn_unsupported_image_view(const DecodedImageDescriptor& d) {
    const uint32_t signature = static_cast<uint32_t>(d.type) |
                               (d.tile_mode << 8) |
                               (static_cast<uint32_t>(d.base_level) << 16) |
                               (static_cast<uint32_t>(d.last_level) << 20) |
                               (static_cast<uint32_t>(d.max_mip) << 24);
    static std::mutex warning_mutex;
    static std::set<uint32_t> warned;
    static bool suppression_reported = false;
    std::lock_guard lock(warning_mutex);
    if (warned.find(signature) != warned.end()) return;
    constexpr size_t kMaxUnsupportedViewWarnings = 16;
    if (warned.size() >= kMaxUnsupportedViewWarnings) {
        if (!suppression_reported) {
            suppression_reported = true;
            fprintf(stderr, "[t#] additional unsupported image-view layouts suppressed\n");
        }
        return;
    }
    warned.insert(signature);
    fprintf(stderr,
            "[t#] unsupported BASE_LEVEL %u (last=%u max_mip=%u) for type=%u tile_mode=%u "
            "fmt=%u (%ux%u T#); "
            "skipping image binding\n",
            d.base_level, d.last_level, d.max_mip, d.type, d.tile_mode, d.format,
            d.width, d.height);
}

uint32_t image_type_to_dim(uint8_t type) {
    return type >= 8 && type <= 15 ? static_cast<uint32_t>(type - 8) : 1u;
}

uint32_t image_descriptor_dim(const DecodedImageDescriptor& descriptor) {
    if (descriptor.sample_count == 1u && descriptor.type == 14u) return 1u;
    if (descriptor.sample_count == 1u && descriptor.type == 15u) return 5u;
    // One row of texels lies in memory as a 2D image of height one does, so 1D images take the 2D path
    // (ir/lower/image_one_row.hpp). CONFIDENCE: HIGH for the linear and the 64 KiB modes, the ones a
    // 1D image can have.
    if (descriptor.height == 1u && descriptor.type == 8u) return 1u;
    if (descriptor.height == 1u && descriptor.type == 12u) return 5u;
    return image_type_to_dim(descriptor.type);
}

ShaderResourceTable build_shader_resources(const AgcShaderHeader& shdr,
                                           const uint32_t* user_sgprs, uint32_t num_user_sgprs,
                                           uint32_t user_sgpr_base) {
    ShaderResourceTable table;
    const AgcShaderUserData* ud = shdr.user_data;
    if (!ud || !user_sgprs) return table;
    // The user_data pointer can be non-null yet point at UNMAPPED guest memory — e.g. an offline
    // capsule capture (#713) realizing a reconstructed per-draw state whose PS user_data block the
    // guest has since freed/reused. Dereferencing ud->... then SIGSEGVs and kills the capture of any
    // scene that contains such a draw. Verify the struct is actually mapped before reading it; if not,
    // skip this stage's resources (empty table) rather than fault. Live rendering (memory still mapped)
    // is byte-identical. CONFIDENCE: HIGH (pinpointed: build_shader_resources faults on the first
    // ud field read for PPSA02664 title draw 2's PS at capture time).
    if (!guest_readable((uint64_t)(uintptr_t)ud, sizeof(AgcShaderUserData))) return table;
    // The sharp/direct resource-offset arrays are further guest pointers in the same spill area and can
    // likewise be non-null-but-unmapped for a reconstructed capture state (#713). Verify each is mapped
    // for its declared entry count before iterating, else skip that category (don't fault).
    auto arr_ok = [](const void* p, size_t count, size_t elem) {
        if (!p || !count) return false;
        const size_t bytes = count * elem;
        if (bytes > (1u << 20)) return false;   // insane count -> treat as absent
        return guest_readable((uint64_t)(uintptr_t)p, (uint32_t)bytes);
    };

    uint32_t binding = 0;

    // PROSPER_SHARPLOG=1: report the stage's DECLARED resource-usage table before any of it is
    // decoded, deduped per user-data block. Every existing diagnostic here describes what came OUT
    // of this function (`[t#]`, `[mimg-unresolved]`'s table dump), so a slot that is declared by the
    // shader and then dropped by one of the ~10 `continue`s below is invisible: the reader cannot
    // tell "the front half never saw a second texture" from "it saw one and rejected it", and those
    // point at completely different code. Printing the raw declaration separates them in one line
    // (#1590: Earthion's rejected 320x224 composite samples two T#s and the table holds one).
    static const bool sharplog_on = getenv("PROSPER_SHARPLOG") != nullptr;
    if (sharplog_on) {
        static std::mutex mx;
        static std::unordered_set<const void*> seen;
        // Hold the lock across the WHOLE dump, not just the dedupe test. Stage builds run
        // concurrently, and only the header line carries `ud=`, so interleaved line groups would
        // let a reader attribute a slot to the wrong stage — the exact ambiguity this instrument
        // exists to remove. Serializing a once-per-stage diagnostic costs nothing.
        // NOTE: `ud` is a guest pointer, so a freed-and-reused user-data block is deduped as the
        // same stage. The ABSENCE of a `[sharp]` line therefore does not prove a stage was never
        // built.
        std::lock_guard<std::mutex> lk(mx);
        if (seen.insert((const void*)ud).second) {
            fprintf(stderr, "[sharp] ud=%p nsgpr=%u base=%u eud_size_dw=%u srt_size_dw=%u "
                            "counts: ro=%u rw=%u samp=%u cbuf=%u direct=%u\n",
                    (const void*)ud, num_user_sgprs, user_sgpr_base, ud->eud_size_dw, ud->srt_size_dw,
                    ud->sharp_resource_count[0], ud->sharp_resource_count[1],
                    ud->sharp_resource_count[2], ud->sharp_resource_count[3],
                    ud->direct_resource_count);
            static const char* kCat[4] = { "ro", "rw", "samp", "cbuf" };
            // load_sharp's EUD test is `off + n > num_user_sgprs`, and n is the descriptor width:
            // a sharp[0] slot may be an 8-dword T# or a 4-dword V#, so its residency is reported
            // as a range rather than claimed. Using `off >= num_user_sgprs` here would mislabel
            // every descriptor that straddles the boundary — the exact case a reader of this log
            // would be trying to resolve.
            for (int cat = 0; cat < 4; cat++) {
                const AgcShaderSharp* arr = ud->sharp_resource_offset[cat];
                if (!arr_ok(arr, ud->sharp_resource_count[cat], sizeof(AgcShaderSharp))) {
                    if (ud->sharp_resource_count[cat])
                        fprintf(stderr, "[sharp]   %s[]: %u declared but the array is unreadable\n",
                                kCat[cat], ud->sharp_resource_count[cat]);
                    continue;
                }
                for (uint16_t slot = 0; slot < ud->sharp_resource_count[cat]; slot++) {
                    const AgcShaderSharp& s = arr[slot];
                    const uint32_t off = s.offset_dw();
                    const char* eud = "";
                    if (!s.empty()) {
                        const bool eud_at_4 = (uint64_t)off + 4 > num_user_sgprs;   // V#/S#/cbuf
                        const bool eud_at_8 = (uint64_t)off + 8 > num_user_sgprs;   // T#
                        eud = eud_at_4 ? " (EUD)" : (eud_at_8 ? " (EUD if 8dw)" : "");
                    }
                    fprintf(stderr, "[sharp]   %s[%u]: bits=0x%04x offset_dw=%u size=%u%s%s\n",
                            kCat[cat], slot, s.bits, off, s.size(),
                            s.empty() ? " EMPTY" : "", eud);
                }
            }
            if (const uint16_t* dro = ud->direct_resource_offset)
                if (arr_ok(dro, ud->direct_resource_count, sizeof(uint16_t)))
                    for (uint16_t i = 0; i < ud->direct_resource_count; i++)
                        if (dro[i] != 0xffff)
                            fprintf(stderr, "[sharp]   direct[%u]: sgpr=%u\n", i, dro[i]);
        }
    }

    // Extended User Data (EUD): descriptors whose offset_dw is beyond the user-SGPR block live in a guest
    // memory spill area. Its base pointer sits in the user SGPR named by direct_resource_offset[5] (usage
    // type 5) — confirmed against the shader's own `s_load_dwordx4 sX, s[EUD:EUD+1], <off>`. A sharp at
    // offset_dw >= num_user_sgprs is at EUD_base + (offset_dw - num_user_sgprs)*4, and the shader loads it
    // with exactly that immediate — so its recompiler provenance key (srt_offset) is (off-nsgpr)*4, which
    // the s_load-tracked s_buffer_load resolves via by_srt_offset. This is why the game's TEXT was invisible:
    // its pixel shader's colour constant buffers are EUD-resident (offset_dw 40/44) and were being skipped,
    // so the text colour read as (0,0,0,0) = transparent black. #257.
    uint64_t eud_base = 0;
    if (const uint16_t* dro = ud->direct_resource_offset)
        if (arr_ok(dro, ud->direct_resource_count, sizeof(uint16_t)) &&
            ud->direct_resource_count > 5 && dro[5] != 0xffff && (uint64_t)dro[5] + 2 <= num_user_sgprs) {
            uint64_t p = (uint64_t)user_sgprs[dro[5]] | ((uint64_t)user_sgprs[dro[5] + 1] << 32);
            if (p > 0x10000 && p < 0x0000800000000000ull) eud_base = p;   // plausible guest pointer
        }
    // Fetch a sharp's N descriptor dwords from either the SGPR block or the EUD; returns the srt_offset
    // provenance key (or UINT32_MAX if unreadable). Keeps the in-SGPR path byte-identical.
    auto load_sharp = [&](uint32_t off, uint32_t n, uint32_t* buf) -> uint32_t {
        if ((uint64_t)off + n <= num_user_sgprs) {
            for (uint32_t i = 0; i < n; i++) buf[i] = user_sgprs[off + i];
            return off * 4;                                   // byte offset within user_data
        }
        if (!eud_base) return 0xFFFFFFFFu;
        // Bounds-check the EUD read (#375): offset_dw is a 15-bit field (up to ~128 KB past eud_base),
        // so an out-of-range cbuf slot would dereference unmapped guest memory and SIGSEGV the front-half
        // build on EVERY draw that binds this shader. Reject unless the read fits the guest-declared EUD
        // size AND is actually mapped — mirroring the guarded in-SGPR path above and the T# path below
        // (which already calls guest_readable). eud_size_dw was decoded but never used to bound a read.
        const uint64_t eoff = (uint64_t)(off - num_user_sgprs);
        if (ud->eud_size_dw && eoff + n > ud->eud_size_dw) return 0xFFFFFFFFu;   // beyond declared EUD
        GuestReadLog::note(eud_base + eoff * 4, n * 4);
        if (!guest_readable(eud_base + eoff * 4, n * 4))    return 0xFFFFFFFFu;   // unmapped guest memory
        const uint32_t* src = (const uint32_t*)(uintptr_t)(eud_base + eoff * 4);
        for (uint32_t i = 0; i < n; i++) buf[i] = src[i];
        return (uint32_t)(eoff * 4);                          // matches the shader's s_load immediate
    };

    // Constant buffers: sharp_resource_offset[3] (storage-as-constant). Each slot's offset_dw points at
    // a 4-dword V# in the user-data SGPR block OR the EUD (see above).
    const AgcShaderSharp* cbufs = ud->sharp_resource_offset[3];
    if (arr_ok(cbufs, ud->sharp_resource_count[3], sizeof(AgcShaderSharp))) {
        for (uint16_t slot = 0; slot < ud->sharp_resource_count[3]; slot++) {
            const AgcShaderSharp& s = cbufs[slot];
            if (s.empty()) continue;
            uint32_t off = s.offset_dw();
            uint32_t vv[4]; uint32_t srt = load_sharp(off, 4, vv);
            if (srt == 0xFFFFFFFFu) continue;                 // unreadable (EUD absent / out of block)
            DecodedBufferDescriptor d = decode_buffer_descriptor(vv);
            ShaderResource r;
            r.cls            = ResourceClass::ConstantBuffer;
            r.format         = d.format;
            r.num_components  = d.num_components;
            apply_buffer_descriptor_swizzle(r, d);   // V# DST_SEL routing (#2869)
            r.binding        = binding++;
            r.gpu_addr       = d.base;
            r.size           = d.size_bytes;
            r.stride         = d.stride;
            // Provenance, mirroring the #382 texture fix (#453). An IN-SGPR cbuf resolves DIRECTLY —
            // the recompiler matches its s_buffer_load SBASE to sgpr_base (by_sgpr_base_cls); its V# is
            // never s_loaded, so SBASE carries no sreg_srt tag and by_srt_offset is never consulted for
            // it. Setting BOTH keys made the in-SGPR key (off*4) collide with an EUD cbuf at the same
            // spill offset (eoff*4) under by_srt_offset (first-match-wins) -> wrong uniform block bound.
            // So set ONLY the applicable key: EUD -> srt_offset (INDIRECT, == the s_load immediate),
            // in-SGPR -> sgpr_base (DIRECT); null the other so a stray lookup can't false-match.
            const bool cbuf_in_eud = (uint64_t)off + 4 > num_user_sgprs;
            r.srt_offset = cbuf_in_eud ? srt : 0xFFFFFFFFu;
            r.sgpr_base  = cbuf_in_eud ? 0xFFFFFFFFu : (user_sgpr_base + off);
            table.resources.push_back(r);
        }
    }

    // Writable resources: sharp_resource_offset[1] is mixed, like sharp[0]. DOLL's source-258 UE4
    // volume-lighting dispatch declares a size=1 EUD-resident 4-dword V# here (offset_dw=0x4c with 32
    // user SGPRs), then loads it with `s_load_dwordx4 ..., 0xb0` and consumes it in
    // buffer_store_format_xyzw. Other live kernels put size=0 8-dword image descriptors in the same
    // category; interpreting their first four dwords as V#s fabricated gigabyte-class capture ranges.
    // Emit only size-flagged, buffer-shaped entries here; the size=0 (8-dword T#/U#) shape is handled
    // by the writable-IMAGE loop directly below (#3128) — this used to claim those "remain handled by
    // the dynamic descriptor fold" (`resolve_dynamic_fetch`'s SrtUse mechanism), which is true only
    // when the shader s_loads the T# through a table pointer the fold can trace; a T# placed DIRECTLY
    // in the entry user-data SGPRs has no such load and fell through every path. ConstantBuffer is the
    // existing read/write Vulkan storage-buffer class (the live compute backend copies every reflected
    // storage buffer back to guest memory). Keep sharp[3] first so shaders using the two conventional
    // cbuf bindings retain their ordering.
    const AgcShaderSharp* writable_buffers = ud->sharp_resource_offset[1];
    if (arr_ok(writable_buffers, ud->sharp_resource_count[1], sizeof(AgcShaderSharp))) {
        for (uint16_t slot = 0; slot < ud->sharp_resource_count[1]; slot++) {
            const AgcShaderSharp& s = writable_buffers[slot];
            if (s.empty() || !s.size()) continue;
            const uint32_t off = s.offset_dw();
            uint32_t vv[4];
            const uint32_t srt = load_sharp(off, 4, vv);
            if (srt == 0xFFFFFFFFu) continue;
            const DecodedBufferDescriptor d = decode_buffer_descriptor(vv);
            if (d.base < 0x1000000000ull || !d.stride || !d.size_bytes ||
                d.size_bytes > 0x10000000u)
                continue;
            ShaderResource r;
            r.cls            = ResourceClass::ConstantBuffer;
            r.format         = d.format;
            r.num_components = d.num_components;
            apply_buffer_descriptor_swizzle(r, d);   // V# DST_SEL routing (#2869)
            r.binding        = binding++;
            r.gpu_addr       = d.base;
            r.size           = d.size_bytes;
            r.stride         = d.stride;
            const bool in_eud = (uint64_t)off + 4 > num_user_sgprs;
            r.srt_offset = in_eud ? srt : 0xFFFFFFFFu;
            r.sgpr_base  = in_eud ? 0xFFFFFFFFu : (user_sgpr_base + off);
            table.resources.push_back(r);
        }
    }

    // Writable IMAGES: the size=0 (8-dword T#/U#) entries the loop above deliberately skips (#3128).
    // The comment there used to say these "remain handled by the dynamic descriptor fold" — true only
    // for a T# the shader s_loads through a table pointer, where the fold's own const-fold walk
    // rediscovers the descriptor independent of this array. A T# placed DIRECTLY in the entry user-data
    // SGPRs (the common case: the driver writes the descriptor straight into consecutive user SGPRs, no
    // s_load involved) has no in-shader load for the fold to trace, and the read-only texture loop below
    // only ever walks category [0] — so a DIRECT writable T# fell through both loops and never entered
    // `table.resources` at all (measured: 58 of 86 writable slots on one title, PROSPER_SHARPLOG). A
    // shader op reading it then resolves nothing and the recompiler rejects the whole stage
    // (`[mimg-unresolved]`), discarding every draw that uses it — a correctness gap, not a missing
    // opcode.
    //
    // Decode exactly like the read-only texture loop (same load_sharp -> decode_image_descriptor ->
    // gen5_image_format -> reject-reason pipeline) and classify ResourceClass::StorageImage: per
    // shader_resources.hpp, that is precisely "read/written by image_load/image_store WITHOUT a
    // sampler", which is what a writable T#/U# is. No paired-sampler lookup: writable resources are not
    // sampled. This loop only ever admits the size=0 shape the buffer loop above explicitly excludes
    // (`!s.size()`), so it cannot re-admit anything the buffer loop already claimed.
    if (arr_ok(writable_buffers, ud->sharp_resource_count[1], sizeof(AgcShaderSharp))) {
        for (uint16_t slot = 0; slot < ud->sharp_resource_count[1]; slot++) {
            const AgcShaderSharp& s = writable_buffers[slot];
            if (s.empty() || s.size()) continue;              // size=1 (V#) handled by the loop above
            const uint32_t off = s.offset_dw();
            auto wr_drop = [&](const char* why) {
                if (!sharplog_on) return;
                static std::mutex mx;
                static std::set<std::tuple<const void*, uint32_t, std::string>> seen;
                std::lock_guard<std::mutex> lk(mx);
                if (!seen.insert({(const void*)ud, slot, std::string(why)}).second) return;
                fprintf(stderr, "[sharp]   ud=%p rw[%u] offset_dw=%u size=0 DROPPED as writable image: %s\n",
                        (const void*)ud, slot, off, why);
            };
            uint32_t tv[8];
            const uint32_t tsrt = load_sharp(off, 8, tv);
            if (tsrt == 0xFFFFFFFFu) {
                wr_drop("load_sharp failed (out of block / EUD absent / unreadable)");
                continue;
            }
            const bool in_eud = (uint64_t)off + 8 > num_user_sgprs;
            const DecodedImageDescriptor d = decode_image_descriptor(tv);
            if (const char* reject = image_descriptor_reject_reason(d)) {
                wr_drop(reject);
                continue;
            }
            Gen5ImageFormatInfo fi;
            if (!gen5_image_format(d.format, &fi)) {
                wr_drop("unmapped Gen5 IMG_FMT");
                continue;
            }
            const bool is_bcn = fi.block_width > 1;
            if (is_bcn && fi.snorm) {
                wr_drop("signed block-compressed storage image");
                continue;
            }
            const DecodedImageView view = image_base_level_view(d, fi);
            if (!view.supported) {
                warn_unsupported_image_view(d);
                wr_drop("unsupported image view (mip/array layout)");
                continue;
            }
            // A 3D tail view shares its macroblock with sibling levels: the storage seed
            // reads whole-block bytes and the writeback writes them, neither through the
            // tail origin, so either direction addresses the wrong texels. Sampled views
            // detile through the proven coordinates; storage waits for a proven writeback.
            // One level of an interleaved chain is written where it is read; several are not.
            if (d.type == 10 &&
                (view.in_mip_tail || (view.volume_chain && d.base_level != d.last_level))) {
                wr_drop("3D mip-chain storage view (writeback unproven)");
                continue;
            }
            const uint64_t backing_bytes_per_sample =
                is_bcn ? static_cast<uint64_t>((view.width + 3) / 4) * ((view.height + 3) / 4) *
                             view.depth * fi.bytes_per_block
                       : static_cast<uint64_t>(view.width) * view.height * view.depth *
                             fi.bytes_per_block;
            if (!d.sample_count || backing_bytes_per_sample > UINT32_MAX / d.sample_count) {
                wr_drop("implausible multisample backing byte size");
                continue;
            }
            const uint64_t backing_bytes = backing_bytes_per_sample * d.sample_count;
            if (!backing_bytes || backing_bytes > UINT32_MAX) {
                wr_drop("implausible backing byte size");
                continue;
            }
            ShaderResource r;
            r.cls           = ResourceClass::StorageImage;
            r.format        = fi.format;
            r.num_components = fi.num_components;
            r.binding       = binding++;
            r.gpu_addr      = view.base;
            r.width         = view.width;
            r.height        = view.height;
            r.depth = view.depth;
            r.sample_count  = d.sample_count;
            r.declared_mip_levels = d.sample_count > 1u ? 1u :
                (d.last_level >= d.base_level ? (uint32_t)(d.last_level - d.base_level) + 1u : 1u);
            r.tile_mode     = d.tile_mode;
            r.in_mip_tail   = view.in_mip_tail;
            r.mip_tail_offset = view.in_mip_tail ? static_cast<uint32_t>(view.mip_offset) : 0;
            r.mip_tail_bytes = view.mip_tail_bytes;
            r.mip_tail_x = view.mip_tail_x;
            r.mip_tail_y = view.mip_tail_y;
            r.layer_stride_bytes = static_cast<uint32_t>(view.layer_stride);
            r.layer_mip_offset_bytes = static_cast<uint32_t>(view.layer_mip_offset);
            r.max_uncompressed_block_size = d.max_uncompressed_block_size;
            r.max_compressed_block_size = d.max_compressed_block_size;
            const bool shifted_view = view.mip_offset != 0 || view.in_mip_tail || view.volume_chain;
            r.meta_pipe_aligned = shifted_view ? false : d.meta_pipe_aligned;
            r.write_compress_enabled = shifted_view ? false : d.write_compress_enabled;
            r.compression_enabled = shifted_view ? false : d.compression_enabled;
            r.alpha_is_on_msb = d.alpha_is_on_msb;
            r.color_transform = d.color_transform;
            r.metadata_addr = shifted_view ? 0 : d.metadata_addr;
            r.swizzle[0] = d.dst_sel[0]; r.swizzle[1] = d.dst_sel[1];
            r.swizzle[2] = d.dst_sel[2]; r.swizzle[3] = d.dst_sel[3];
            r.img_dim = image_descriptor_dim(d);
            r.srgb          = fi.srgb;
            r.size          = static_cast<uint32_t>(backing_bytes);
            r.sgpr_base     = in_eud ? 0xFFFFFFFFu : (user_sgpr_base + off);
            r.srt_offset    = in_eud ? tsrt : 0xFFFFFFFFu;
            table.resources.push_back(r);
        }
    }

    // Read-only buffer entries share sharp[0] with textures. A 4-dword V# usually carries the sharp
    // size bit, but it is only a hint in both directions: live UE4 T# entries can carry it, while Astro
    // Bot publishes valid V# entries without it. Classify every entry by the conservative V# shape
    // below. A T# reinterpreted as V# normally loses its <<8 address scale and fails the guest-VA floor;
    // the size/stride bounds reject the remaining false positives. EUD entries use the same SRT
    // provenance as the writable/category-1 and constant/category-3 buffers.
    const AgcShaderSharp* readonly_resources = ud->sharp_resource_offset[0];
    std::vector<bool> readonly_buffer_slots(ud->sharp_resource_count[0], false);
    if (arr_ok(readonly_resources, ud->sharp_resource_count[0], sizeof(AgcShaderSharp))) {
        for (uint16_t slot = 0; slot < ud->sharp_resource_count[0]; slot++) {
            const AgcShaderSharp& s = readonly_resources[slot];
            if (s.empty()) continue;
            const uint32_t off = s.offset_dw();
            uint32_t vv[4];
            const uint32_t srt = load_sharp(off, 4, vv);
            if (srt == 0xFFFFFFFFu) continue;
            const DecodedBufferDescriptor d = decode_buffer_descriptor(vv);
            // A size-flagged T# reinterpreted as V# loses the descriptor's <<8 address scale and often
            // produces a gigabyte-class `records*stride` extent (observed: 1,247,051,952 bytes). Use the
            // same 256 MiB sanity ceiling as direct compute V# discovery, and require the PS5 guest-VA
            // floor plus a real stride. If this shape check fails, leave the slot for the T# path below.
            if (d.base < 0x1000000000ull || !d.stride || !d.size_bytes ||
                d.size_bytes > 0x10000000u)
                continue;
            ShaderResource r;
            r.cls            = ResourceClass::ConstantBuffer;
            r.format         = d.format;
            r.num_components = d.num_components;
            apply_buffer_descriptor_swizzle(r, d);   // V# DST_SEL routing (#2869)
            r.binding        = binding++;
            r.gpu_addr       = d.base;
            r.size           = d.size_bytes;
            r.stride         = d.stride;
            const bool in_eud = (uint64_t)off + 4 > num_user_sgprs;
            r.srt_offset = in_eud ? srt : 0xFFFFFFFFu;
            r.sgpr_base  = in_eud ? 0xFFFFFFFFu : (user_sgpr_base + off);
            table.resources.push_back(r);
            readonly_buffer_slots[slot] = true;
        }
    }

    // Textures: sharp[0] entries that did not decode as plausible V#s above. Each slot's offset_dw points
    // at an 8-dword T# in the user-data SGPR block. The PS reads it directly in SGPRs, so DIRECT
    // provenance: sgpr_base = offset_dw. The paired sampler (sharp[2]) is folded into the combined
    // image-sampler at the same binding by the backend, so we don't emit a separate Sampler resource.
    const AgcShaderSharp* texs = ud->sharp_resource_offset[0];
    if (arr_ok(texs, ud->sharp_resource_count[0], sizeof(AgcShaderSharp))) {
        // PROSPER_SHARPLOG: name the exact reason a DECLARED texture slot is dropped. Ten different
        // `continue`s below can silently remove one, and from the outside every one of them looks
        // identical to "the shader never declared it" — which is a completely different bug in a
        // completely different file (#1590). Deduped per (user-data block, slot) so it costs one
        // line per stage, not one per draw.
        auto tex_drop = [&](uint16_t slot, uint32_t off, uint32_t decl_size, const char* why) {
            if (!sharplog_on) return;
            static std::mutex mx;
            static std::set<std::tuple<const void*, uint32_t, std::string>> seen;
            std::lock_guard<std::mutex> lk(mx);
            // Key on the REASON as well as the slot. The T# dwords come from per-draw SGPR
            // contents, so one slot can decode cleanly on one draw and as residue on the next —
            // which is exactly the #1590 case. Deduping on (block, slot) alone would print the
            // first reason only and read as "always dropped for this reason" when the truth is
            // "dropped for this reason on the first draw that reached here".
            if (!seen.insert({(const void*)ud, slot, std::string(why)}).second) return;
            // `ud=` on every line: the header is emitted once and concurrent stages interleave,
            // so a drop line reached on a later draw can appear with no header in front of it.
            // `size` is the guest's own declared descriptor width for the slot: 1 = four dwords
            // (V#), 0 = eight dwords (T#). It is printed because the V#-claiming loop above never
            // reads it, so a slot the guest declared as an 8-dword texture can still be claimed as a
            // buffer on a four-dword shape heuristic. Whether that is what happens is the open
            // question behind #2422's 93 "claimed by the V# path" drops; this field answers it.
            fprintf(stderr, "[sharp]   ud=%p ro[%u] offset_dw=%u size=%u DROPPED as texture: %s\n",
                    (const void*)ud, slot, off, decl_size, why);
        };
        for (uint16_t slot = 0; slot < ud->sharp_resource_count[0]; slot++) {
            const AgcShaderSharp& s = texs[slot];
            if (s.empty()) continue;
            if (readonly_buffer_slots[slot]) { tex_drop(slot, s.offset_dw(), s.size(), "claimed by the V# path"); continue; }
            uint32_t off = s.offset_dw();
            // A T# may live in the user-SGPR block OR spill into the EUD, exactly like the cbuf path
            // (#257/#382) — the old hard `continue` for off+8 > num_user_sgprs silently DROPPED any
            // EUD-resident texture, so its sampling draw rendered untextured. Fetch the 8 dwords via
            // load_sharp (bounds-checked; copies verbatim from the SGPR block for the in-block case, so
            // that path stays byte-identical) and decode from that buffer.
            uint32_t tv[8]; uint32_t tsrt = load_sharp(off, 8, tv);
            if (tsrt == 0xFFFFFFFFu) {                          // out of block / EUD absent / unreadable
                tex_drop(slot, off, s.size(), "load_sharp failed (out of block / EUD absent / unreadable)"); continue; }
            const bool tex_in_eud = (uint64_t)off + 8 > num_user_sgprs;
            DecodedImageDescriptor d = decode_image_descriptor(tv);
            if (const char* reject = image_descriptor_reject_reason(d)) {   // garbage/degenerate T#
                if (sharplog_on) {
                    char buf[320];
                    snprintf(buf, sizeof buf,
                             "degenerate T# (%s) base=0x%llx %ux%ux%u type=%u base_array=%u fmt=%u "
                             "raw %08x %08x %08x %08x %08x %08x %08x %08x", reject,
                             (unsigned long long)d.base,
                             d.width, d.height, d.depth, d.type, d.base_array, d.format,
                             tv[0], tv[1], tv[2], tv[3], tv[4], tv[5], tv[6], tv[7]);
                    std::string why = buf;
                    // Name every dword pair that is a live mapping. See describe_mapped_address:
                    // this is what tells "guest data we mis-parsed" from "memory nobody filled".
                    for (uint32_t w = 0; w + 1 < 8; ++w) {
                        const uint64_t candidate =
                            (uint64_t)tv[w] | ((uint64_t)tv[w + 1] << 32);
                        const std::string where = describe_mapped_address(candidate);
                        if (where.empty()) continue;
                        char note[512];
                        snprintf(note, sizeof note,
                                 "\n[sharp]     residue dw%u|dw%u = 0x%llx is MAPPED: %s",
                                 w, w + 1, (unsigned long long)candidate, where.c_str());
                        why += note;
                    }
                    tex_drop(slot, off, s.size(), why.c_str());
                }
                continue;
            }
            // PROSPER_DUMP_TILERAW (issue #282 derivation): dump the raw guest texel bytes of a tiled
            // texture once per address, so its GPU tile swizzle can be reversed offline (coherence
            // scoring). Fires at T#-decode time (every draw's stage build), so it captures textures even
            // on runs whose intermittent content never reaches the render backend. Guest memory is
            // 1:1-mapped; the size is the tiled element footprint (BCn: (w/4)*(h/4)*block_bytes).
            if (PROSPER_ENV_ON("PROSPER_DUMP_TILERAW") && d.base > 0x10000 && d.tile_mode != 0) {
                static bool tseen[1u << 12] = {};                  // dedupe by low base bits
                uint32_t key = (uint32_t)((d.base >> 12) & 0xfffu);
                if (!tseen[key]) {
                    Gen5ImageFormatInfo tf;
                    bool done = true;                              // default: mark seen (don't retry)
                    if (gen5_image_format(d.format, &tf)) {
                        uint32_t bpb = tf.bytes_per_block, bw = tf.block_width, bh = tf.block_height;
                        size_t nb = (size_t)((d.width + bw - 1) / bw) * ((d.height + bh - 1) / bh) * bpb;
                        if (nb && nb <= (32u << 20) && guest_readable(d.base, (uint32_t)nb)) {
                            // Only mark seen once the surface has CONTENT: a render target sampled
                            // before anything drew into it dumps all-zero and (deduped) would never
                            // be re-captured — keep retrying until nonzero bytes appear (#288).
                            const uint8_t* pb8 = (const uint8_t*)(uintptr_t)d.base;
                            size_t probe = nb < 65536 ? nb : 65536;
                            bool has_content = false;
                            for (size_t i = 0; i < probe; i += 64) if (pb8[i]) { has_content = true; break; }
                            done = has_content;
                            if (has_content) {
                                const char* dd = getenv("PROSPER_FRAME_DIR"); char fn[512];
                                snprintf(fn, sizeof fn, "%s/tileraw_%ux%u_bpb%u_tm%u_fmt%u_%llx.bin",
                                         dd ? dd : ".", d.width, d.height, bpb, d.tile_mode, d.format,
                                         (unsigned long long)d.base);
                                if (FILE* bf = fopen(fn, "wb")) {
                                    const host::GuestBufferInKernel in_kernel(
                                        (const void*)(uintptr_t)d.base, nb);
                                    fwrite((const void*)(uintptr_t)d.base, 1, nb, bf); fclose(bf);
                                    fprintf(stderr, "[tileraw] %s (%zu)\n", fn, nb);
                                }
                            }
                        }
                    }
                    tseen[key] = done;
                }
            }
            // PROSPER_TEXCONTENT=1 -- for every large sampled texture, report BOTH sources a
            // sample can come from: whether its guest memory holds anything, and whether the
            // renderer's own cache calls it authoritative. Reporting only one is how #3126 produced
            // a false alarm -- an address the renderer authored is legitimately zero in guest
            // memory, because its pixels live in the cache.
            //
            // Deduped on (base, VERDICT), never on base alone. An address-keyed probe reports
            // whatever the FIRST decode saw, which on a long run is the boot-time state, so a
            // surface filled moments later still reads as empty. That mistake cost three published
            // corrections on #3140 before it was caught; with the verdict in the key a state change
            // prints and "it was empty" cannot masquerade as "it is empty".
            if (PROSPER_ENV_ON("PROSPER_TEXCONTENT") && d.width >= 1920u && d.height >= 1080u &&
                d.base > 0x1000000000ull) {
                // BYTES, not texels. Offsets computed in texels and applied as byte addresses sample
                // only the first bytes-per-texel'th of an RGBA8 surface -- reporting a false
                // ALL-ZERO for anything below that -- and run PAST the end of a BCn one, reporting a
                // false has-content from unrelated memory. The block arithmetic is the same one
                // PROSPER_DUMP_TILERAW uses above.
                Gen5ImageFormatInfo cfi;
                const bool cfmt = gen5_image_format(d.format, &cfi) && cfi.bytes_per_block &&
                                  cfi.block_width && cfi.block_height;
                const uint64_t span =
                    cfmt ? (uint64_t)((d.width + cfi.block_width - 1) / cfi.block_width) *
                               ((d.height + cfi.block_height - 1) / cfi.block_height) *
                               cfi.bytes_per_block
                         : 0ull;
                if (cfmt && span >= 256) {
                    uint32_t nonzero = 0, sampled_dwords = 0;
                    for (uint32_t s = 0; s < 8; ++s) {
                        // Every 256-byte window stays inside the footprint: the last one starts at
                        // span-256 rather than at 7/8 of span plus a read that would overrun.
                        const uint64_t off = ((span - 256ull) / 7ull) * s;
                        const uint64_t addr = d.base + (off & ~(uint64_t)3);
                        if (!guest_readable(addr, 256)) continue;
                        const uint32_t* words = (const uint32_t*)(uintptr_t)addr;
                        for (uint32_t k = 0; k < 64; ++k) {
                            ++sampled_dwords;
                            if (words[k]) ++nonzero;
                        }
                    }
                    // is_live_render_target() is safe to call here only because PROSPER_TEXCONTENT
                    // is in parallel_draw_diagnostic_active()'s list, so draw realization is serial
                    // while this diagnostic is armed. That callback drains and mutates the renderer's
                    // write queue, and calling it from parallel workers is UB.
                    // Serialising fixes the UB and nothing else: the callback still runs once per
                    // large texture slot per draw, so this diagnostic still shifts the timing of the
                    // very write queue it reports on. Arming it changes when guest writes land, which
                    // is why a content verdict from a PROSPER_TEXCONTENT run is evidence about that
                    // run and not about a default one.
                    const bool cached = prosper::gpu::is_live_render_target(d.base);
                    const int verdict = ((sampled_dwords == 0) ? 0 : (nonzero == 0 ? 1 : 2)) |
                                        (cached ? 4 : 0);
                    // Deduped on (SHADER, base, VERDICT), never on base alone, and every part of
                    // that key earns its place:
                    //   - verdict, because an address-keyed probe reports whatever the FIRST
                    //     observation saw, which on a long run is the boot-time state -- a surface
                    //     filled moments later still reads as empty. That mistake cost three
                    //     published corrections before it was caught.
                    //   - shader, because the same surface is sampled by several stages, and "which
                    //     shader reads a surface that is empty" is the question this answers. A key
                    //     without it reports one sampler and hides the rest.
                    static std::mutex cmx;
                    static std::set<std::tuple<const void*, uint64_t, int>> cseen;
                    std::lock_guard<std::mutex> lk(cmx);
                    if (cseen.insert({shdr.code, d.base, verdict}).second)
                        fprintf(stderr,
                                "[texcontent] t=%llu shader=%p base=0x%llx %ux%u fmt=%u bytes=%llu "
                                "nonzero=%u/%u %s rtt=%s\n",
                                (unsigned long long)prosper::diagnostics::diag_now_us(),
                                shdr.code,
                                (unsigned long long)d.base, d.width, d.height, d.format,
                                (unsigned long long)span, nonzero, sampled_dwords,
                                sampled_dwords == 0 ? "UNREADABLE"
                                                    : (nonzero == 0 ? "ALL-ZERO" : "has-content"),
                                cached ? "authoritative" : "MISS");
                }
            }
            // NOLINTNEXTLINE(concurrency-mt-unsafe): per-submit sample (env_submit.hpp)
            if (PROSPER_ENV_ON("PROSPER_TEXLOG") || PROSPER_ENV_ON_PER_SUBMIT("PROSPER_GFXLOG")) {
                const uint32_t* t = tv;   // the fetched T# (SGPR block or EUD spill)
                fprintf(stderr, "[t#] %ux%u base=0x%llx tile_mode=%u type=%u fmt=%u mips=%u:%u/%u swz=%u,%u,%u,%u "
                                "dcc=%u meta=0x%llx blocks=%u/%u flags=%u%u%u%u | raw: %08x %08x %08x %08x %08x %08x %08x %08x\n",
                        d.width, d.height, (unsigned long long)d.base, d.tile_mode, d.type, d.format,
                        d.base_level, d.last_level, d.max_mip,
                        d.dst_sel[0], d.dst_sel[1], d.dst_sel[2], d.dst_sel[3],
                        d.compression_enabled, (unsigned long long)d.metadata_addr,
                        d.max_uncompressed_block_size, d.max_compressed_block_size,
                        d.meta_pipe_aligned, d.write_compress_enabled,
                        d.alpha_is_on_msb, d.color_transform,
                        t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
            }
            // Decode the T#'s real Gen5 IMG_FMT (#65 — was hardcoded Unorm8 x4 / size w*h*4, which
            // mis-samples any non-RGBA8 texture and over-reads a BCn allocation up to 8x). Policy:
            //   * mapped uncompressed  -> emit truthfully (format/components/real byte size);
            //   * mapped BCn           -> recognized but no backend samples blocks yet: log once + SKIP
            //     (a wrong RGBA8 binding samples garbage AND reads w*h*4 past the real allocation);
            //   * unmapped value       -> log once, loudly, + SKIP (never silently assume RGBA8).
            // Skipping mirrors the degenerate-T# guard above: the sampling shader fails to recompile
            // and its draw is dropped, which is diagnosable — garbage pixels are not.
            Gen5ImageFormatInfo fi;
            static std::atomic<bool> warned[512] = {};   // once per 9-bit format value
            if (!gen5_image_format(d.format, &fi)) {
                // The normal per-target renderer can supply an unmapped image through RTT injection,
                // so bind it as RGBA8. The legacy single-target diagnostic keeps the old skip policy;
                // a raw RGBA8 read of an unknown guest format would sample garbage (#65/#294).
                static const bool rtt_bind = getenv("PROSPER_RTT") != nullptr ||
                                             getenv("PROSPER_RTT_PERTARGET") != nullptr;
                if (!rtt_bind) {
                    if (!warned[d.format & 511u].exchange(true)) {
                        fprintf(
                            stderr,
                            "[t#] UNMAPPED Gen5 IMG_FMT %u (%ux%u T#) -> skipping texture binding "
                            "(extend gen5_image_format)\n",
                            d.format, d.width, d.height);
                    }
                    tex_drop(slot, off, s.size(), "unmapped Gen5 IMG_FMT");
                    continue;
                }
                fi.format = DataFormat::Unorm8; fi.num_components = 4; fi.bytes_per_block = 4;
                fi.block_width = fi.block_height = 1;
            }
            const bool is_bcn = fi.block_width > 1;
            ShaderResource r;
            const DecodedImageView view = image_base_level_view(d, fi);
            if (!view.supported) {
                warn_unsupported_image_view(d);
                tex_drop(slot, off, s.size(), "unsupported image view (mip/array layout)");
                continue;
            }
            r.cls           = ResourceClass::Texture;
            r.format        = fi.format;
            r.num_components = fi.num_components;
            r.binding       = binding++;
            r.gpu_addr      = view.base;
            r.width         = view.width;
            r.height        = view.height;
            r.depth = view.depth;
            r.sample_count  = d.sample_count;
            r.declared_mip_levels = d.sample_count > 1u ? 1u :
                (d.last_level >= d.base_level ? (uint32_t)(d.last_level - d.base_level) + 1u : 1u);
            shader_resource_apply_mip_chain_provenance(r, view);
            r.tile_mode     = d.tile_mode;          // so the renderer can auto-detile a GPU-tiled surface
            r.in_mip_tail   = view.in_mip_tail;
            r.mip_tail_offset = view.in_mip_tail
                ? static_cast<uint32_t>(view.mip_offset) : 0;
            r.mip_tail_bytes = view.mip_tail_bytes;
            r.mip_tail_x = view.mip_tail_x;
            r.mip_tail_y = view.mip_tail_y;
            r.layer_stride_bytes = static_cast<uint32_t>(view.layer_stride);
            r.layer_mip_offset_bytes = static_cast<uint32_t>(view.layer_mip_offset);
            r.max_uncompressed_block_size = d.max_uncompressed_block_size;
            r.max_compressed_block_size = d.max_compressed_block_size;
            // DCC metadata has its own per-mip layout. Until that offset is proven, a shifted texel
            // view must not be paired with the allocation-level metadata base for another mip.
            const bool shifted_view = view.mip_offset != 0 || view.in_mip_tail || view.volume_chain;
            r.meta_pipe_aligned = shifted_view ? false : d.meta_pipe_aligned;
            r.write_compress_enabled = shifted_view ? false : d.write_compress_enabled;
            r.compression_enabled = shifted_view ? false : d.compression_enabled;
            r.alpha_is_on_msb = d.alpha_is_on_msb;
            r.color_transform = d.color_transform;
            r.metadata_addr = shifted_view ? 0 : d.metadata_addr;
            r.swizzle[0] = d.dst_sel[0]; r.swizzle[1] = d.dst_sel[1];
            r.swizzle[2] = d.dst_sel[2]; r.swizzle[3] = d.dst_sel[3];   // T# DST_SEL channel remap (#261)
            // T# TYPE -> the MIMG dim convention (GFX10 SQ_RSRC_IMG: 8=1D, 9=2D, 10=3D, 11=CUBE,
            // 12=1D_ARRAY, 13=2D_ARRAY). A CUBE resource (img_dim 3) uploads as six faces stacked
            // vertically in one 2D image (#273); everything else keeps the 2D default.
            r.img_dim = image_descriptor_dim(d);
            r.srgb          = fi.srgb;              // gamma-encoded surface: sample with sRGB->linear (#263)
            // NOLINTNEXTLINE(concurrency-mt-unsafe): per-submit sample (env_submit.hpp)
            if (fi.srgb && PROSPER_ENV_ON_PER_SUBMIT("PROSPER_GFXLOG"))
                fprintf(stderr, "[t#] SRGB texture fmt=%u %ux%u (binding %u)\n", d.format, d.width, d.height, r.binding);
            // Backing byte size: block-compressed surfaces store one bytes_per_block unit per 4x4 block
            // (ceil dims); uncompressed store bytes_per_block per texel (fmt=56 -> *4).
            const uint64_t backing_bytes_per_sample =
                is_bcn ? static_cast<uint64_t>((view.width + 3) / 4) * ((view.height + 3) / 4) *
                             view.depth * fi.bytes_per_block
                       : static_cast<uint64_t>(view.width) * view.height * view.depth *
                             fi.bytes_per_block;
            if (!d.sample_count || backing_bytes_per_sample > UINT32_MAX / d.sample_count) {
                tex_drop(slot, off, s.size(), "implausible multisample backing byte size"); continue; }
            const uint64_t backing_bytes = backing_bytes_per_sample * d.sample_count;
            if (!backing_bytes || backing_bytes > UINT32_MAX) {
                tex_drop(slot, off, s.size(), "implausible backing byte size"); continue; }
            r.size = static_cast<uint32_t>(backing_bytes);
            // SGPR-resident T#: DIRECT provenance (image_sample SRSRC SGPR). EUD-resident T#: INDIRECT
            // (the s_load immediate = tsrt), and sgpr_base must be invalid so a stray by_sgpr_base for an
            // unrelated op reading that (bogus, out-of-file) SGPR number can't spuriously match it (#382).
            r.sgpr_base     = tex_in_eud ? 0xFFFFFFFFu : (user_sgpr_base + off);
            r.srt_offset    = tex_in_eud ? tsrt : 0xFFFFFFFFu;
            // Paired sampler S# (sharp[2], same slot): decode its filter + wrap modes so the backend
            // samples the way the game asked (point vs bilinear, wrap vs clamp), instead of a hardcoded
            // LINEAR/clamp. 4-dword SQ_IMG_SAMP: WORD0 has CLAMP_X/Y/Z (bits [2:0]/[5:3]/[8:6]); WORD2
            // has XY_MAG_FILTER [21:20], XY_MIN_FILTER [23:22], MIP_FILTER [27:26] (0 = point/nearest).
            // Absent/garbage sampler -> keep the linear/clamp defaults. CONFIDENCE: HIGH (layout matches
            // GCN/RDNA2 SQ_IMG_SAMP; verified against decoded raw dwords under PROSPER_GFXLOG).
            const AgcShaderSharp* samps = ud->sharp_resource_offset[2];
            if (arr_ok(samps, ud->sharp_resource_count[2], sizeof(AgcShaderSharp))) {
                if (slot < ud->sharp_resource_count[2] && !samps[slot].empty()) {
                    uint32_t soff = samps[slot].offset_dw();
                    // The paired S# may live in the user-SGPR block OR spill to the EUD alongside its T#
                    // (#451) — fetch it via the same bounds-checked load_sharp used for the T# above,
                    // instead of indexing user_sgprs directly (which dropped EUD-resident samplers, so the
                    // texture silently reverted to the default LINEAR/clamp sampler for exactly the
                    // EUD-resident textures #257 added — a point/wrap sampler read as bilinear/clamped).
                    // load_sharp copies verbatim from the SGPR block for the in-block case, byte-identical.
                    uint32_t sm_buf[4];
                    if (load_sharp(soff, 4, sm_buf) != 0xFFFFFFFFu) {
                        const uint32_t* sm = sm_buf;
                        apply_sampler_descriptor(r, sm);
                        // NOLINTNEXTLINE(concurrency-mt-unsafe): per-submit sample (env_submit.hpp)
                        if (PROSPER_ENV_ON_PER_SUBMIT("PROSPER_GFXLOG"))
                            fprintf(stderr, "[s#] slot%u mag=%u min=%u mip=%u addr=%u,%u,%u | aniso=%u cmp=%u unnorm=%u "
                                    "lod=[%.3f,%.3f] bias=%.3f border=%u | raw %08x %08x %08x %08x\n",
                                    slot, r.mag_filter, r.min_filter, r.mip_filter,
                                    r.addr_uvw[0], r.addr_uvw[1], r.addr_uvw[2],
                                    r.max_aniso_ratio, r.depth_compare_func, r.unnormalized,
                                    r.min_lod, r.max_lod, r.lod_bias, r.border_color_type,
                                    sm[0], sm[1], sm[2], sm[3]);
                    }
                }
            }
            table.resources.push_back(r);
        }
    }

    // Vertex buffers (stage 2): Sony "direct" resources — the driver places the V# straight in the
    // user-data SGPRs (contract's DIRECT provenance). Kyty ShaderParseUsage2 usage types: 8 = vertex
    // buffer, 10 = vertex attrib; direct_resource_offset is indexed by usage type and the value is the
    // SGPR index where that V# sits (0xffff = absent). We emit a VertexBuffer keyed by sgpr_base so
    // the recompiler resolves each buffer_load_format_*'s SRSRC directly (no in-shader s_load).
    // Dead Cells compute shaders use direct type 1 for an inline V# at COMPUTE_USER_DATA_0
    // (live descriptor: 16-byte stride, 0x1fe000 records, plausible Base48). Model it as a
    // ConstantBuffer-class resource: both that class and VertexBuffer lower to a Vulkan storage
    // buffer, while ConstantBuffer also lets scalar buffer loads resolve by their direct SBASE.
    // Restrict this Gen5 observation to compute shaders; other stages have no exercised contract.
    const uint16_t* dro = ud->direct_resource_offset;
    if (arr_ok(dro, ud->direct_resource_count, sizeof(uint16_t))) {
        for (uint16_t type = 0; type < ud->direct_resource_count; type++) {
            const bool compute_buffer = shdr.type == 0 && type == 1;
            if (!compute_buffer && type != 8 && type != 10) continue;
            uint32_t reg = dro[type];
            if (reg == 0xffff) continue;
            if ((uint64_t)reg + 4 > num_user_sgprs) continue;   // V# (4 dwords) must fit in the block
            DecodedBufferDescriptor d = decode_buffer_descriptor(&user_sgprs[reg]);
            // Plausibility guard: a real vertex-buffer V# has a non-zero base and a sane size. This
            // game's vertex fetch is bindless-dynamic (the V# is s_loaded from a table at a computed
            // offset, not placed directly at this SGPR), so direct_resource_offset here often points at
            // non-descriptor SGPRs -> a garbage decode (e.g. size ~1.4 GB). Skip those rather than emit
            // a bogus binding. (When the dynamic-fetch path is implemented, this direct case still holds
            // for shaders that DO place the V# inline.)
            // The metadata slot can name ordinary user data when the real V# is bindless. A mapped
            // buffer FORMAT is part of the direct-sharp contract and provides a stronger discriminator
            // than the size ceiling alone: DOLL has a live false positive just below 256 MiB whose four
            // pointer/data dwords decode with FORMAT=0. Dynamic descriptors whose format is patched by
            // shader ALU are recovered by resolve_dynamic_fetch instead of this metadata-only path.
            if (d.base == 0 || d.size_bytes == 0 || d.size_bytes > 0x10000000u ||
                d.format == DataFormat::Unknown || !d.num_components) {
                // #2412: name WHICH clause rejected, and show the raw dwords. A direct slot that is
                // really a 64-bit POINTER to an in-memory descriptor table decodes as a nonsense V#
                // here, and the guard correctly drops it — but the log then looks identical to a
                // genuinely absent resource. Printing the words separates "not a descriptor" from
                // "a descriptor we mis-decoded", which need opposite fixes.
                if (PROSPER_ENV_ON("PROSPER_SHARPLOG")) {
                    // Which of the two candidate BASE readings is actually mapped guest memory. A V#
                    // stores base at bit 0 (Base48); the Gen5 256-byte-unit form used by
                    // decode_bvh_descriptor just below stores it shifted, `base_256 << 8`. If the
                    // shifted reading is mapped and the direct one is not, this slot is not a V# and
                    // no adjustment to the plausibility guard can make it one.
                    const uint64_t shifted =
                        (((uint64_t)user_sgprs[reg] |
                          ((uint64_t)(user_sgprs[reg + 1] & 0xFFu) << 32)) << 8);
                    // THE decisive test for "this slot is a POINTER, not an inline descriptor".
                    // If d.base is mapped and the 16 bytes AT d.base decode as a sane V#, then the
                    // four SGPR dwords are a pointer pair and reading them as a descriptor is the
                    // defect. Printing the dereferenced decode makes that a measurement rather than
                    // an inference (#2412).
                    if (d.base && guest_readable(d.base, 16)) {
                        const uint32_t* at = reinterpret_cast<const uint32_t*>(
                            static_cast<uintptr_t>(d.base));
                        const DecodedBufferDescriptor deref = decode_buffer_descriptor(at);
                        fprintf(stderr,
                                "[direct-deref] type=%u sgpr=%u at=0x%llx words=%08x:%08x:%08x:%08x "
                                "-> base=0x%llx rd=%d size=%llu stride=%u fmt=%u comps=%u\n",
                                type, reg, (unsigned long long)d.base, at[0], at[1], at[2], at[3],
                                (unsigned long long)deref.base,
                                deref.base ? (int)guest_readable(deref.base, 16) : -1,
                                (unsigned long long)deref.size_bytes, deref.stride,
                                static_cast<unsigned>(deref.format), deref.num_components);
                    }
                    fprintf(stderr,
                            "[direct-reject] type=%u sgpr=%u words=%08x:%08x:%08x:%08x "
                            "base=0x%llx rd=%d | shifted=0x%llx rd=%d | "
                            "size=%llu stride=%u fmt=%u comps=%u why=%s%s%s%s%s\n",
                            type, reg, user_sgprs[reg], user_sgprs[reg + 1], user_sgprs[reg + 2],
                            user_sgprs[reg + 3], (unsigned long long)d.base,
                            d.base ? (int)guest_readable(d.base, 16) : -1,
                            (unsigned long long)shifted,
                            shifted ? (int)guest_readable(shifted, 16) : -1,
                            (unsigned long long)d.size_bytes, d.stride,
                            static_cast<unsigned>(d.format), d.num_components,
                            d.base == 0 ? "base0 " : "",
                            d.size_bytes == 0 ? "size0 " : "",
                            d.size_bytes > 0x10000000u ? "size>256M " : "",
                            d.format == DataFormat::Unknown ? "fmt-unknown " : "",
                            !d.num_components ? "comps0" : "");
                }
                continue;
            }
            // #2412: the INLINE direct reading succeeding. Counting these across titles answers
            // whether the inline interpretation is load-bearing anywhere, which is the gate on any
            // change to this path: if type 8/10 never resolve inline on any title, the inline reading
            // for those types is dead and can be replaced; if they do, it cannot.
            if (PROSPER_ENV_ON("PROSPER_SHARPLOG"))
                fprintf(stderr,
                        "[direct-accept] type=%u sgpr=%u base=0x%llx size=%llu stride=%u fmt=%u\n",
                        type, reg, (unsigned long long)d.base, (unsigned long long)d.size_bytes,
                        d.stride, static_cast<unsigned>(d.format));
            ShaderResource r;
            r.cls            = compute_buffer ? ResourceClass::ConstantBuffer : ResourceClass::VertexBuffer;
            r.format         = d.format;
            r.num_components  = d.num_components;
            apply_buffer_descriptor_swizzle(r, d);   // V# DST_SEL routing (#2869)
            r.binding        = binding++;
            r.gpu_addr       = d.base;
            r.size           = d.size_bytes;
            r.stride         = d.stride;
            // DIRECT provenance key in SHADER-SGPR space: user_sgpr_base + block index, exactly
            // like the cbuf/texture classes above. `reg` alone is the user-data BLOCK index; the
            // recompiler looks resources up by shader SGPR (by_sgpr_base_cls on the fetch's SRSRC),
            // and vertex buffers only matter in the VS where user_sgpr_base is 8 — the un-based key
            // could never match (or collided with an unrelated SGPR).
            r.sgpr_base      = user_sgpr_base + reg;
            r.srt_offset     = 0xFFFFFFFFu;       // not s_loaded
            table.resources.push_back(r);
        }
    }

    // Do not guess additional compute buffers by scanning arbitrary user-SGPR quartets. Scalar
    // arguments can decode as plausible V#s and would then leak into capture/dependency tooling even
    // when no instruction consumes them. Undeclared direct compute V#s are recovered at their actual
    // MUBUF uses by resolve_dynamic_fetch, with exact instruction provenance and reload invalidation.
    return table;
}

} // namespace prosper::gpu
