// hle_font.cpp - libSceFont / libSceFontFt: lifecycle, metrics and REAL glyph rasterization.
//
// Two very different kinds of face reach this file, and the difference is the whole design:
//
//  * A MEMORY face (`sceFontOpenFontMemory`) is a font FILE the title hands us out of its own
//    dump. There is nothing to guess: the outlines, the advance widths and the vertical metrics
//    are all in those bytes. Such a face is rasterized for real, through the vendored
//    stb_truetype (third_party/stb -- read its README, this is the header that IS on the guest
//    path), and every metric reported for it is read out of the title's own font.
//  * A SYSTEM face (`sceFontOpenFontSet`) names a Sony system font that a dump does not contain
//    and prosper does not ship. There is no honest way to rasterize one, so those faces keep the
//    deterministic placeholder metrics this file has always produced. They are marked as such.
//
// Why the memory path had to become real (#2951): answering a value-returning contract with 0 and
// leaving the OUT-parameter untouched is not a harmless stub. *Metaphor: ReFantazio* asks
// `sceFontRenderCharGlyphImage` how big the glyph it just drew was; prosper wrote nothing, so the
// title read uninitialised stack (285,196,807), took it as the glyph cell width, asked its own
// renderer for a 285196807x70 texture, got one whose Gen5 T# was never built, looked up
// bytes-per-pixel from that all-zero T#'s FORMAT field, got 0, and divided by it. SIGFPE, five
// seconds into the boot, three subsystems away from the actual defect.
//
// The ABI facts below were derived from that title's own disassembly plus live register probes,
// not assumed; each one carries the evidence that fixed it.
#include "hle/dispatch/dispatch.hpp"

#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_STATIC
// stb_truetype pulls in malloc/free/assert/math through these; keep them explicit so the header
// never reaches for a global allocator we have not chosen.
#define STBTT_malloc(x, u)  ((void)(u), std::malloc(x))
#define STBTT_free(x, u)    ((void)(u), std::free(x))
#define STBTT_assert(x)     ((void)0)
#include "stb_truetype.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

namespace prosper {
namespace {

constexpr uint64_t kLibraryMagic = 0x5052464f4e544c49ull; // "PRFONTLI"
constexpr uint64_t kFontMagic    = 0x5052464f4e54464eull; // "PRFONTFN"
constexpr uint64_t kRendererMagic= 0x5052464f4e545244ull; // "PRFONTRD"
constexpr uint64_t kStringMagic  = 0x5052464f4e545354ull; // "PRFONTST"
constexpr uint64_t kGlyphMagic = 0x5052464f4e54474cull; // "PRFONTGL"

struct FontMemory {
    uint16_t kind;
    uint16_t attrs;
    uint32_t region_size;
    void* region;
    void* mspace;
    const void* callbacks;
    void* destroy;
    void* destroy_ctx;
    void* context1;
    void* context2;
};
static_assert(sizeof(FontMemory) == 64);

// A font library. Besides its magic it carries the one piece of library state a guest can observe
// back: the device-cache attachment (native library+0xb0), which sceFontAttachDeviceCacheBuffer
// records, sceFontClearDeviceCache resets and sceFontDettachDeviceCacheBuffer / DestroyLibrary
// release. prosper hands out a single library (g_library), so every library a title creates shares
// this one attachment -- CONFIDENCE: MED that no title attaches through two libraries at once.
struct FontLibrary {
    uint64_t magic = kLibraryMagic;
    uint8_t* device_cache = nullptr;   // the cache header, or null when none is attached
    bool device_cache_owned = false;   // allocated by the library rather than passed by the guest
};
// A renderer. Its only guest-observable state is the outline workspace policy (native renderer+0x90..
// +0xa4, seeded at creation 0xa55b..0xa57a): a policy word (bit 0: 0 fixed, 1 growable; bits 8..23:
// a granularity), the workspace size sceFontRendererGetOutlineBufferSize reports, and the basal size
// and limit the policy recorded. A new renderer has a fixed 0x4000-byte workspace and no limit.
// prosper hands out a single renderer (g_renderer), so this state is shared by every renderer a
// title creates; DestroyRenderer resets it. CONFIDENCE: MED that no title keeps two renderers with
// different policies alive at once.
constexpr uint32_t kOutlineWorkspaceDefault = 0x4000;
struct FontRenderer {
    uint64_t magic = kRendererMagic;
    uint32_t outline_policy = 0;
    uint32_t outline_size = kOutlineWorkspaceDefault;
    uint32_t outline_basal = kOutlineWorkspaceDefault;
    uint32_t outline_limit = 0;
};

// A parsed memory font. Shared, because `sceFontOpenFontInstance` clones a face and both clones
// must keep the same parsed outlines alive.
//
// The bytes are COPIED out of guest memory rather than referenced. stb_truetype keeps a pointer
// into whatever buffer it was initialised over, and the guest owns its buffer: it may unmap,
// reuse or overwrite that range at any point after the open call, and a rasterizer holding a
// dangling pointer would fault far away from the cause. A font file is ~200 KiB (Metaphor's is
// 180,424 bytes) and a title opens a handful, so the copy is not worth avoiding.
struct FontData {
    std::vector<uint8_t> bytes;
    stbtt_fontinfo info{};
    int ascent = 0, descent = 0, line_gap = 0;   // font units, from the font's own hhea/OS2
};

struct FontFace {
    uint64_t magic = kFontMagic;
    float width = 16.0f;
    float height = 16.0f;
    // The unit width/height were given in (native face state +0x8): 0 pixels (SetScalePixel), 1 points
    // (SetScalePoint). They are stored as given and converted on every read -- see face_pixel_w.
    uint32_t scale_unit = 0;
    float slant = 0.0f;
    float weight_x = 1.0f;
    float weight_y = 1.0f;
    // Resolution in dots per inch (native face state +0x40/+0x44). A new face starts at 72 x 72,
    // the resolution at which a point and a pixel coincide.
    uint32_t dpi_h = 72;
    uint32_t dpi_v = 72;
    void* renderer = nullptr;
    // The library the face was opened from (native face+0x28), as the guest passed it. Read back by
    // sceFontGetLibrary, which validates it before answering, and tested for NULL by the kerning core.
    void* library = nullptr;
    // Non-null only for a face opened from the title's own font FILE. A system-font-set face
    // leaves this null and keeps the placeholder metrics -- see the file header.
    std::shared_ptr<FontData> data;
};

// The largest pixel scale and glyph bitmap prosper will act on.
//
// Not a style preference -- a bound. Every quantity that reaches the rasterizer comes from the
// guest: the pixel scale through `sceFontSetScalePixel`, the code point through the render call.
// Nothing about the scale is checked before it reaches here, so a clamp turns a hostile or garbled
// value into a missing glyph instead of a multi-gigabyte allocation. (Until #2955 the Windows import
// trampoline could not deliver a float argument at all, which made an unreviewed scale routine
// rather than exceptional there; that is fixed, and the bound stands on its own regardless.)
constexpr float kMaxPixelScale = 4096.0f;
constexpr int   kMaxGlyphDim   = 4096;

// The largest font FILE prosper will copy out of guest memory.
//
// The length is a guest-supplied uint32 and prosper cannot see how big the guest's buffer really
// is, so an oversized one is not a big allocation -- it is a read of that many bytes FROM guest
// memory, i.e. a host SIGSEGV, which no `catch (...)` can turn back into an error return. 64 MiB
// is far above any real font (Metaphor's is 180,424 bytes; a full CJK face is a few megabytes)
// and far below anything that can walk off a mapping.
constexpr uint32_t kMaxFontBytes = 64u * 1024u * 1024u;

FontLibrary g_library;
FontRenderer g_renderer;
uint8_t g_ft_selection[64]{};
// `sceFontSelectRendererFt` is the renderer-side twin of `sceFontSelectLibraryFt`: Metaphor calls
// it with 0 and hands the result straight to `sceFontCreateRendererWithEdition`
// (eboot+0x1000d2f..0x1000d4d), exactly as it hands SelectLibraryFt's result to
// CreateLibraryWithEdition. Same shape, so the same kind of opaque edition token -- a distinct
// blob, because the two are distinct editions and a title is entitled to tell them apart.
uint8_t g_ft_renderer_selection[64]{};
struct FontString { uint64_t magic = kStringMagic; uint32_t terminate_code = 0; };
// A generated glyph. The two forms are what sceFontGenerateCharGlyph recorded from its parameter
// block (glyph form at +6, metrics form at +7; native 0xddba/0xddbe, stored at glyph+4/+5), and what
// sceFontGlyphGetGlyphForm / GetMetricsForm read back. A NULL parameter block records 0 for both.
struct FontGlyph {
    uint64_t magic = kGlyphMagic;
    uint8_t glyph_form = 0;
    uint8_t metrics_form = 0;
};

struct GlyphMetrics {
    float width, height;
    float h_bearing_x, h_bearing_y, h_advance;
    float v_bearing_x, v_bearing_y, v_advance;
};
static_assert(sizeof(GlyphMetrics) == 32);
struct HorizontalLayout { float baseline, advance, decoration; };
struct VerticalLayout { float baseline, advance, decoration; };
struct WritingMetrics { float advance_x, advance_y, top, bottom, left, right; };

// The guest's own 0x60-byte text source, laid out as libSceFont.native.sprx's TextSourceInit
// (+0xf640) writes it: a 0x0f04 magic, the writing form (Init seeds 0x10), the live cursor state, and
// at +0x38 a snapshot of start/end/parser/object/default-font that sceFontTextSourceRewind (+0xf7f0)
// restores. sceFontTextSourceSetDefaultFont (+0xf700) writes the font into both the live slot and the
// snapshot, which is why a rewound source keeps its default font.
struct TextSource {
    uint16_t magic;
    uint16_t reserved0;
    uint32_t writing_form;
    const void* start;
    const void* end;
    const void* current;
    void* parser;
    void* object;
    void* default_font;
    const void* snap_start;
    const void* snap_end;
    void* snap_parser;
    void* snap_object;
    void* snap_default_font;
};
static_assert(sizeof(TextSource) == 0x60);
static_assert(offsetof(TextSource, writing_form) == 0x04);
static_assert(offsetof(TextSource, current) == 0x18);
static_assert(offsetof(TextSource, default_font) == 0x30);
static_assert(offsetof(TextSource, snap_start) == 0x38);
static_assert(offsetof(TextSource, snap_default_font) == 0x58);
constexpr uint16_t kTextSourceMagic = 0x0F04;

struct TextCharacter {
    TextCharacter* prev;
    TextCharacter* next;
    void* order;
    void* font;
    void* shape;
    uint32_t code;
    uint8_t reserved_0x2c[5];
    // Two flag bytes the native text walkers test: sceFontCharacterRefersTextNext (+0x124e0) and
    // RefersTextBack (+0x12510) step over any character whose byte at +0x31 or +0x33 is non-zero, and
    // StringRefersTextCharacters (+0x11c90) applies the same skip to the head. What sets them is not
    // derived; prosper builds no character chains yet, so nothing does today.
    uint8_t skip_0x31;
    uint8_t reserved_0x32;
    uint8_t skip_0x33;
};
static_assert(offsetof(TextCharacter, code) == 0x28);
static_assert(offsetof(TextCharacter, skip_0x31) == 0x31);
static_assert(offsetof(TextCharacter, skip_0x33) == 0x33);

struct FontStyleFrame {
    uint16_t magic = 0;
    uint8_t flags1 = 0;
    uint8_t flags2 = 0;
    uint32_t h_dpi = 0;
    uint32_t v_dpi = 0;
    uint32_t scale_unit = 0;
    float base_scale = 0.0f;
    float scale_pixel_w = 0.0f;
    float scale_pixel_h = 0.0f;
    float effect_weight_x = 0.0f;
    float effect_weight_y = 0.0f;
    float slant_ratio = 0.0f;
    uint32_t reserved_0x28 = 0;
    uint32_t layout_cache_state = 0;
    uint32_t cache_flags_and_direction = 0;
    uint8_t tail[0x60 - 0x34]{};
};
static_assert(sizeof(FontStyleFrame) == 0x60);
constexpr uint16_t kStyleFrameMagic = 0x0F09;
constexpr uint8_t kStyleFrameFlagScale = 0x01;
constexpr uint8_t kStyleFrameFlagSlant = 0x02;
constexpr uint8_t kStyleFrameFlagWeight = 0x04;
// The effect weight is stored as an offset from the neutral 1.0 and clamped to a small band
// (libSceFont.native.sprx +0xc3a0: constants -1.0 at +0x1aa4c, -0.04/+0.04 at +0x1aa58/+0x1aa5c);
// the getter (+0xc600) adds the 1.0 back. CONFIDENCE: HIGH (read from the firmware).
constexpr float kStyleFrameWeightLimit = 0.04f;

struct RenderSurface {
    void* buffer;
    int32_t width_bytes;
    int8_t pixel_size;
    uint8_t pad0;
    uint8_t style;
    uint8_t pad1;
    int32_t width;
    int32_t height;
    uint32_t scissor[4];
    // sceFontRenderSurfaceSetStyleFrame writes both of these (libSceFont.native.sprx +0xabb0): the
    // frame pointer, null or not, and a zeroed dword the firmware keeps beside it.
    void* style_frame;
    uint32_t style_state;
    uint32_t pad2;
    uint64_t reserved[9];
};
static_assert(sizeof(RenderSurface) == 128);
static_assert(offsetof(RenderSurface, style) == 0xe);
static_assert(offsetof(RenderSurface, style_frame) == 0x28);
static_assert(offsetof(RenderSurface, style_state) == 0x30);

FontFace* face(void* handle) {
    auto* f = static_cast<FontFace*>(handle);
    return f && f->magic == kFontMagic ? f : nullptr;
}

// The out-struct `sceFontRenderCharGlyphImage` fills in. 0x40 bytes.
//
// Derived from Metaphor, not assumed. Its caller at eboot+0x10013d0 builds both out-parameters as
// stack locals: `lea rcx,[rbp-0x80]` and `lea r8,[rbp-0x60]`, with the frame's stack cookie at
// [rbp-0x20]. That pins the two sizes exactly -- the metrics block is [rbp-0x80,rbp-0x60) = 0x20
// bytes (which is sizeof(GlyphMetrics), independently confirming that layout), and this block is
// [rbp-0x60,rbp-0x20) = 0x40 bytes.
//
// 0x40 is EXACT, not merely an upper bound from the cookie: the caller's first read back is
// `mov rax,QWORD PTR [rbp-0x28]` (eboot+0x1001412), eight bytes ending at the cookie, so it
// consumes this block right up to its last byte. Nothing live sits inside the range this file
// memsets.
//
// SIX fields are read back, across FOUR read instructions, at eboot+0x1001412..0x100143f:
//   1001412  mov    rax,[rbp-0x28]   -> +0x38 and +0x3c
//   100141a  mov    eax,[rbp-0x50]   -> +0x10
//   1001420  vmovsd xmm0,[rbp-0x38]  -> +0x28 and +0x2c
//   1001432  vmovss xmm1,[rbp-0x30]  -> +0x30
// The instruction listing is here because the count kept coming out wrong: this comment first said
// "four", review corrected it to "five" by incrementing that number, and re-review found that
// neither counts anything in the range. Two reads are qwords covering two fields each. The number
// mattered because the wrong one told the next reader there was nothing to look at at +0x30.
//   +0x10 -> the glyph cache entry's row STRIDE. It has to be the surface's pitch: the engine
//            later blits with `src + col + stride*row` straight out of the surface buffer
//            (eboot+0x1001a5b..0x1001a63), so any other value walks the wrong rows.
//   +0x28/+0x2c -> the drawn image's horizontal BEARINGS, as floats: how far right of the pen its
//            left edge is, and how far above the baseline its top edge. The caller stores
//            `[font+0x40] - y` as the glyph's offset from the top of the line (eboot+0x100144d;
//            [font+0x40] is the layout's baseline), and a line's extent ends at
//            `max(x, 0) + width - advance` (eboot+0x100060e). prosper used to report the place in
//            the surface, which this caller makes (0,0) for every glyph, so all glyphs of a line
//            hung from their top edges. CONFIDENCE: HIGH.
//   +0x30 -> the glyph's horizontal ADVANCE, a float, truncated to int exactly as the placement
//            pair above is and stored into the engine's own glyph record at [glyph+0x34]
//            (eboot+0x1001432..0x100143f). #2956 recorded this field as consumed-but-underived and
//            wrote 0; that was the next defect (#3791). The record field's consumer is the line
//            layout: the loops at eboot+0x100057b and eboot+0x10005f7 run
//            `vaddss xmm3, xmm2, [glyph+0x34]` -- per-glyph value plus the letter-spacing term in
//            xmm2 -- then scale it and accumulate it into the line's pen position, once per glyph.
//            That is an advance by construction. With 0 there, every glyph of a string was laid
//            out at the same x: the SYSTEM page's text drew as one smudge per line.
//            CONFIDENCE: HIGH that it is an advance (its only arithmetic consumer sums it per glyph
//            into a pen position); MED that it is exactly the metrics' h_advance rather than a
//            rounded variant -- the caller truncates it to an integer anyway.
//   +0x38/+0x3c -> the drawn size in pixels, as signed ints. These are the two the title maxes
//            against its configured cell size to size its glyph atlas texture -- the pair that
//            were uninitialised stack in #2951.
// The genuinely unread remainder is zeroed: prosper does not know what it means, and zero is the
// only answer that does not invent one.
struct RenderResult {
    uint32_t reserved0[4];   // +0x00
    int32_t  pitch;          // +0x10
    uint32_t reserved1[5];   // +0x14
    float bearing_x;   // +0x28
    float bearing_y;   // +0x2c
    float    h_advance;      // +0x30  horizontal advance; the caller's pen step. See above.
    uint32_t reserved3;      // +0x34
    int32_t  width;          // +0x38
    int32_t  height;         // +0x3c
};
static_assert(sizeof(RenderResult) == 0x40);
static_assert(offsetof(RenderResult, pitch)  == 0x10);
static_assert(offsetof(RenderResult, bearing_x) == 0x28);
static_assert(offsetof(RenderResult, h_advance) == 0x30);
static_assert(offsetof(RenderResult, width)  == 0x38);
static_assert(offsetof(RenderResult, height) == 0x3c);

bool finite_positive(float v) { return std::isfinite(v) && v > 0.0f; }

// A face's scale in pixels and in points. The getters convert at READ time through the face's dpi
// (native +0xbff0 pixels, +0xc060 points): a pixel-sized face reports points as v * (72 / dpi), a
// point-sized one reports pixels as v * (dpi / 72), and a dpi of 0 converts nothing. So a later
// sceFontSetResolutionDpi changes the pixel size of a face scaled in points and leaves one scaled in
// pixels alone. The firmware forms the ratio first and multiplies second; the rounding is kept.
// Everything that rasterizes or lays out goes through the pixel form. CONFIDENCE: HIGH.
float to_pixels(float v, uint32_t dpi, uint32_t unit) {
    return unit != 0 && dpi != 0 ? v * ((float)dpi / 72.0f) : v;
}
float to_points(float v, uint32_t dpi, uint32_t unit) {
    return unit == 0 && dpi != 0 ? v * (72.0f / (float)dpi) : v;
}
float face_pixel_w(const FontFace* f) {
    return to_pixels(f->width, f->dpi_h, f->scale_unit);
}
float face_pixel_h(const FontFace* f) {
    return to_pixels(f->height, f->dpi_v, f->scale_unit);
}

// Pixel scale for a face, in stb_truetype's units.
//
// CONFIDENCE: MED on the exact meaning of "scale pixel". Sony's name says pixels and gives two
// axes; stb offers both `ScaleForPixelHeight` (ascent-descent spans h) and
// `ScaleForMappingEmToPixels` (the em square spans h). We take the first, because that is the
// ordinary reading of "the glyph is h pixels tall" and it is the conservative one -- it makes
// glyphs no larger than the requested box, so a title that sizes an atlas cell from the requested
// height never needs to grow it. Nothing in the guest evidence distinguishes them: Metaphor sizes
// its cell as max(configured, measured) and so is correct under either.
bool face_scale(const FontFace* f, float* sx, float* sy) {
    if (!f || !f->data) return false;
    const float h = face_pixel_h(f);
    const float w = face_pixel_w(f);
    if (!finite_positive(h) || h > kMaxPixelScale) return false;
    const float y = stbtt_ScaleForPixelHeight(&f->data->info, h);
    if (!finite_positive(y)) return false;
    float x = y;
    if (finite_positive(w) && w <= kMaxPixelScale) x = y * (w / h);
    if (!finite_positive(x)) return false;
    *sx = x; *sy = y;
    return true;
}

// Distance from the top of a line box to the baseline, in pixels. This is the SAME number
// `sceFontGetHorizontalLayout` reports, and it must stay that way: a caller positions a glyph by
// subtracting the two, so a disagreement between the layout call and the renderer shows up as
// text sliding off its own line.
float face_baseline(const FontFace* f, float sy) {
    return f->data ? (float)f->data->ascent * sy : face_pixel_h(f) * 0.8f;
}

// Real metrics for one code point, out of the face's own font file. Returns false for a face that
// has no font behind it (a system-font-set face).
bool real_metrics(const FontFace* f, uint32_t code, GlyphMetrics* out) {
    float sx = 0.0f, sy = 0.0f;
    if (!face_scale(f, &sx, &sy)) return false;
    const stbtt_fontinfo* info = &f->data->info;
    int advance = 0, lsb = 0;
    stbtt_GetCodepointHMetrics(info, (int)code, &advance, &lsb);
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    stbtt_GetCodepointBitmapBox(info, (int)code, sx, sy, &x0, &y0, &x1, &y1);
    const float w = (float)(x1 - x0), h = (float)(y1 - y0);
    // stb reports the box with y growing DOWN from the baseline, so y0 is negative for anything
    // that rises above it; the bearing Sony asks for is the height above the baseline, hence -y0.
    const float line = (float)(f->data->ascent - f->data->descent + f->data->line_gap) * sy;
    out->width = w;
    out->height = h;
    out->h_bearing_x = (float)x0;
    out->h_bearing_y = (float)(-y0);
    out->h_advance = (float)advance * sx;
    // Vertical writing. The font carries no vhea/vmtx here and stb exposes none, so these are
    // derived from the horizontal box the way a layout engine derives them when a font has no
    // vertical table: the glyph is centred on the vertical baseline and advances by one line.
    // CONFIDENCE: MED -- derived from this font's own numbers, but the convention is a
    // convention. No title in the corpus reads them yet.
    out->v_bearing_x = -w * 0.5f;
    out->v_bearing_y = (float)(-y0);
    out->v_advance = line;
    return true;
}

// Blit one rasterized glyph into a render surface, clipped to both the surface and its scissor.
// Returns the number of pixels actually covered in `dw`/`dh` (0 if entirely clipped away).
void blit_glyph(const RenderSurface* surf, const uint8_t* glyph, int gw, int gh,
                int dest_x, int dest_y, int* dw, int* dh) {
    *dw = 0; *dh = 0;
    auto* dst = static_cast<uint8_t*>(surf->buffer);
    const int pitch = surf->width_bytes;
    if (!dst || pitch <= 0 || surf->width <= 0 || surf->height <= 0) return;
    // One coverage byte per pixel is the only surface format this writes. Metaphor declares
    // exactly that (`sceFontRenderSurfaceInit(..., pixel_size=1, ...)` at eboot+0x100152a, and the
    // live probe agrees), and nothing else in the corpus reaches here -- but a wider surface would
    // otherwise get 8-bit coverage smeared across it with no diagnostic, which is a silent skip
    // where the charter asks for a loud one.
    //
    // Refusing is fail-visible IN THE GAME as well as on stderr, which is the real justification
    // and is better than "it stays in bounds": reporting a zero drawn size makes this title
    // substitute U+005F. Its wrapper re-reads `result+0x38`/`+0x3c` at eboot+0x100168f/0x100169c
    // and, if either is zero, re-renders `_` (eboot+0x10016a9, `mov esi,0x5f`) -- exempting only
    // U+0020 and U+3000, which is also why the whitespace `return 0` below is correct rather than
    // lossy. So an unsupported surface format shows up as a line of underscores, not as nothing.
    if (surf->pixel_size != 1) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr,
                         "[font] RenderSurface pixel_size=%d is unsupported; only 1 (8-bit "
                         "coverage) is implemented. Glyphs will not be drawn. CONFIDENCE: LOW -- "
                         "no title in the corpus exercises this, so the layout is underived.\n",
                         (int)surf->pixel_size);
        }
        return;
    }

    // Clip box: the surface, intersected with its scissor. `font_surface_init` seeds the scissor to
    // the whole surface, so an untouched one clips nothing extra, and an EMPTY one clips
    // everything -- it is honoured unconditionally rather than being read as "no scissor".
    //
    // That matters because the two failure directions are not symmetric: treating an empty scissor
    // as absent draws MORE of the guest's buffer than it asked for, over glyph cells it may be
    // holding. Treating an absent one as empty only loses a glyph. And the choice needs no
    // interpretation of the field, because {0,0,0,0} is empty under BOTH readings of the trailing
    // pair -- extents or a second corner.
    //
    // CONFIDENCE: MED on that pair being {w, h} rather than {x1, y1}. It matches the seeding
    // `font_surface_init` has always done, so prosper is at least self-consistent, and the only
    // guest call in the corpus cannot tell them apart: Metaphor asks for (0, 0, 0x400, 0x400) on a
    // 0x400x0x400 surface (eboot+0x100156c), which is the whole surface either way.
    int64_t cx0 = 0, cy0 = 0, cx1 = surf->width, cy1 = surf->height;
    const int64_t sx0 = (int64_t)surf->scissor[0], sy0 = (int64_t)surf->scissor[1];
    const int64_t sw = (int64_t)surf->scissor[2], sh = (int64_t)surf->scissor[3];
    cx0 = std::max(cx0, sx0); cy0 = std::max(cy0, sy0);
    cx1 = std::min(cx1, sx0 + sw); cy1 = std::min(cy1, sy0 + sh);
    // A row must also fit the declared pitch -- a title is free to give a pitch narrower than the
    // width it also declared, and the pitch is what indexes memory.
    cx1 = std::min<int64_t>(cx1, pitch);
    if (cx1 <= cx0 || cy1 <= cy0) return;

    int min_x = INT32_MAX, min_y = INT32_MAX, max_x = INT32_MIN, max_y = INT32_MIN;
    for (int gy = 0; gy < gh; ++gy) {
        const int64_t dy = (int64_t)dest_y + gy;
        if (dy < cy0 || dy >= cy1) continue;
        const uint8_t* src_row = glyph + (size_t)gy * (size_t)gw;
        uint8_t* dst_row = dst + (size_t)dy * (size_t)pitch;
        for (int gx = 0; gx < gw; ++gx) {
            const int64_t dx = (int64_t)dest_x + gx;
            if (dx < cx0 || dx >= cx1) continue;
            const uint8_t cov = src_row[gx];
            if (!cov) continue;
            // Coverage combines by max, so two glyphs sharing a pixel do not darken past opaque
            // and a caller may compose a run into one surface.
            uint8_t& d = dst_row[dx];
            if (cov > d) d = cov;
            min_x = std::min<int>(min_x, (int)dx); max_x = std::max<int>(max_x, (int)dx);
            min_y = std::min<int>(min_y, (int)dy); max_y = std::max<int>(max_y, (int)dy);
        }
    }
    if (max_x >= min_x) { *dw = max_x - min_x + 1; *dh = max_y - min_y + 1; }
}

int32_t font_memory_init(FontMemory* mem, void* region, uint32_t region_size,
                         const void* callbacks, void* mspace, void* destroy,
                         void* destroy_ctx) {
    if (!mem) return static_cast<int32_t>(0x80540002u);
    std::memset(mem, 0, sizeof(*mem));
    mem->kind = region ? 1 : 0;
    mem->region_size = region_size;
    mem->region = region;
    mem->mspace = mspace;
    mem->callbacks = callbacks;
    mem->destroy = destroy;
    mem->destroy_ctx = destroy_ctx;
    return 0;
}

const void* font_select_library_ft(int) { return g_ft_selection; }
// sceFontSelectRendererFt -- the renderer-side twin, see g_ft_renderer_selection.
const void* font_select_renderer_ft(int) { return g_ft_renderer_selection; }

int32_t font_create_library(const FontMemory*, const void*, uint64_t, void** out) {
    if (!out) return static_cast<int32_t>(0x80540002u);
    *out = &g_library;
    return 0;
}
int32_t font_create_renderer(const FontMemory*, const void*, uint64_t, void** out) {
    if (!out) return static_cast<int32_t>(0x80540002u);
    *out = &g_renderer;
    return 0;
}
int32_t font_destroy_handle(void** handle) {
    if (handle) *handle = nullptr;
    return 0;
}
FontLibrary* font_library(void* handle) {
    auto* l = static_cast<FontLibrary*>(handle);
    return l && l->magic == kLibraryMagic ? l : nullptr;
}
// Release whatever device cache the library holds: a library-owned header is freed, a guest buffer is
// simply forgotten (the guest owns it).
void release_device_cache(FontLibrary* l) {
    if (l->device_cache_owned) std::free(l->device_cache);
    l->device_cache = nullptr;
    l->device_cache_owned = false;
}
// sceFontDestroyLibrary: the native export (0x2800) also takes down the device-cache attachment at
// library+0xb0 (0x28e8), so a library created afterwards starts with none.
int32_t font_destroy_library(void** handle) {
    if (handle) {
        if (auto* l = font_library(*handle)) release_device_cache(l);
    }
    return font_destroy_handle(handle);
}
// sceFontMemoryTerm(FontMemory*). `font_memory_init` allocates nothing -- it only fills in the
// caller's own descriptor -- so releasing it IS clearing that descriptor, and there is no hidden
// state left behind. Named rather than pointed at the generic ok-stub so the fact that this is
// the complete behaviour, and not an unimplemented one, survives in the registry dump.
int32_t font_memory_term(FontMemory* mem) {
    if (!mem) return static_cast<int32_t>(0x80540002u);
    std::memset(mem, 0, sizeof(*mem));
    return 0;
}

int32_t font_open(void* library, uint64_t, uint64_t, const void*, void** out) {
    if (!out) return static_cast<int32_t>(0x80540002u);
    auto* f = new (std::nothrow) FontFace;
    if (!f) return static_cast<int32_t>(0x80540001u);
    f->library = library;
    *out = f;
    return 0;
}
// sceFontOpenFontMemory(library, bytes, size, params, out)
//
// The title's own font FILE. Parse it: from here on this face reports real outlines and real
// metrics. Argument order confirmed live on Metaphor -- rdi=library, rsi=bytes, edx=size, ecx=0,
// r8=out, with the bytes reading `00 01 00 00` (sfnt 1.0) and 17 tables at 180,424 bytes.
//
// A blob we cannot parse is REFUSED, not accepted quietly. Reporting success over a font we did
// not read is how a caller ends up positioning text with numbers nobody produced -- which is the
// defect class this whole path was rewritten for (#2951).
int32_t font_open_memory(void* library, const void* bytes, uint32_t size,
                         const void* params, void** out) {
    if (!out) return static_cast<int32_t>(0x80540002u);
    *out = nullptr;
    if (!bytes || size < 12 || size > kMaxFontBytes)
        return static_cast<int32_t>(0x80540002u);

    auto data = std::make_shared<FontData>();
    try {
        data->bytes.assign(static_cast<const uint8_t*>(bytes),
                           static_cast<const uint8_t*>(bytes) + size);
    } catch (...) {
        return static_cast<int32_t>(0x80540001u);
    }
    const int offset = stbtt_GetFontOffsetForIndex(data->bytes.data(), 0);
    if (offset < 0 || !stbtt_InitFont(&data->info, data->bytes.data(), offset))
        return static_cast<int32_t>(0x80540002u);
    stbtt_GetFontVMetrics(&data->info, &data->ascent, &data->descent, &data->line_gap);
    if (data->ascent <= data->descent) return static_cast<int32_t>(0x80540002u);

    int32_t rc = font_open(library, 0, 0, params, out);
    if (rc != 0) return rc;
    if (auto* f = face(*out)) f->data = std::move(data);
    return 0;
}
int32_t font_open_instance(void*, void* source, void** out) {
    int32_t rc = font_open(nullptr, 0, 0, nullptr, out);
    if (!rc && face(source)) **reinterpret_cast<FontFace**>(out) = *face(source);
    return rc;
}
int32_t font_close(void* handle) {
    // The magic check is not cosmetic any more. FontFace gained a shared_ptr, so it is no longer
    // trivially destructible, and `delete` on a bogus handle would run a refcount decrement
    // through whatever the pointer happens to address -- an arbitrary write, where before this
    // change the same mistake was only a bad free. Validate first.
    if (!handle) return 0;
    auto* f = face(handle);
    if (!f) return static_cast<int32_t>(0x80540002u);
    // Scrub the magic before freeing so a double close is caught by the check above deterministically
    // rather than by luck. It usually would be anyway -- glibc's tcache overwrites the first 16 bytes
    // of a freed chunk -- but "usually, on this allocator" is not a property to rely on.
    f->magic = 0;
    delete f;
    return 0;
}

int32_t font_bind_renderer(void* handle, void* renderer) {
    if (auto* f = face(handle)) f->renderer = renderer;
    return 0;
}
int32_t font_unbind_renderer(void* handle) {
    if (auto* f = face(handle)) f->renderer = nullptr;
    return 0;
}
// sceFontSetScalePixel / SetScalePoint (native +0xbf70 / +0xbfb0) store the two values as given and
// the unit they were given in. Clamped at both ends. The floor was always here; the ceiling and the
// NaN rejection are new, because these two floats now size a real rasterization. See kMaxPixelScale
// for why a guest value reaching here cannot simply be trusted; face_scale() re-checks the CONVERTED
// pixel size, so a point size at a high dpi cannot slip past the bound either.
int32_t set_scale_in(void* handle, float width, float height, uint32_t unit) {
    auto sane = [](float v, float fallback) {
        if (!std::isfinite(v) || v < 1.0f) return fallback;
        return std::min(v, kMaxPixelScale);
    };
    if (auto* f = face(handle)) {
        f->width = sane(width, f->width);
        f->height = sane(height, f->height);
        f->scale_unit = unit;
    }
    return 0;
}
int32_t font_set_scale(void* handle, float width, float height) {
    return set_scale_in(handle, width, height, /*unit=*/0);
}
int32_t font_set_scale_point(void* handle, float width, float height) {
    return set_scale_in(handle, width, height, /*unit=*/1);
}
int32_t font_set_slant(void* handle, float slant) {
    if (auto* f = face(handle)) f->slant = slant;
    return 0;
}
int32_t font_set_weight(void* handle, float x, float y, uint32_t) {
    if (auto* f = face(handle)) { f->weight_x = x; f->weight_y = y; }
    return 0;
}

// Placeholder metrics for a face with no font behind it (a system font set prosper does not
// have). Deliberately unchanged from what this file has always produced: a title that only wants
// somewhere to put a cursor keeps working, and nothing here claims to describe a Sony font.
void fill_metrics(void* handle, GlyphMetrics* out) {
    if (!out) return;
    const auto* f = face(handle);
    const float h = f ? face_pixel_h(f) : 16.0f;
    const float w = f ? face_pixel_w(f) * 0.6f : 9.6f;
    *out = {w, h, 0.0f, h * 0.8f, w, w * 0.5f, h * 0.5f, h};
}

// sceFontGetCharGlyphMetrics / sceFontGetRenderCharGlyphMetrics.
//
// One implementation for both, and the reason is a property of prosper rather than of Sony: the
// "Render" variant differs by the render effects in force, and prosper applies none -- no slant,
// no emboldening -- so the two necessarily agree here. If effects ever become real, they split.
int32_t font_get_metrics(void* handle, uint32_t code, GlyphMetrics* out) {
    if (!out) return static_cast<int32_t>(0x80540002u);
    const auto* f = face(handle);
    if (f && f->data && real_metrics(f, code, out)) return 0;
    fill_metrics(handle, out);
    return 0;
}
int32_t font_get_horizontal(void* handle, HorizontalLayout* out) {
    if (!out) return static_cast<int32_t>(0x80540002u);
    const auto* f = face(handle);
    float sx = 0.0f, sy = 0.0f;
    if (f && f->data && face_scale(f, &sx, &sy)) {
        const auto& d = *f->data;
        // baseline and line advance out of the font's own hhea. The third field is the decoration
        // (underline) position, which neither this font's exposed tables nor any guest evidence
        // pins down, so it keeps the placeholder relationship rather than acquiring an invented
        // one. CONFIDENCE: HIGH on the derivation of baseline/advance from the font's tables --
        // but it INHERITS the MED above on what "scale pixel" means, and a label cannot exceed its
        // weakest input, so read the absolute values as MED. LOW on decoration.
        *out = {(float)d.ascent * sy, (float)(d.ascent - d.descent + d.line_gap) * sy,
                face_pixel_h(f)};
        return 0;
    }
    const float h = f ? face_pixel_h(f) : 16.0f;
    *out = {h * 0.8f, h * 1.2f, h};
    return 0;
}
int32_t font_get_vertical(void* handle, VerticalLayout* out) {
    if (!out) return static_cast<int32_t>(0x80540002u);
    const auto* f = face(handle);
    float sx = 0.0f, sy = 0.0f;
    if (f && f->data && face_scale(f, &sx, &sy)) {
        const auto& d = *f->data;
        const float line = (float)(d.ascent - d.descent + d.line_gap) * sy;
        // The line advance is the font's own. The other two are NOT: this font carries no
        // vhea/vmtx and stb exposes none, so the vertical baseline is placed at the centre of the
        // line box and the decoration falls back to the requested cell width.
        // **CONFIDENCE: LOW** on both -- they are conventions, not measurements, and *Astro Bot*
        // imports `sceFontGetVerticalLayout`, so unlike most of this file they do reach a title.
        // Nothing observed so far depends on them; if vertical text ever looks wrong, start here.
        *out = {line * 0.5f, line, face_pixel_w(f)};
        return 0;
    }
    const float w = f ? face_pixel_w(f) : 16.0f;
    *out = {w * 0.5f, w * 1.2f, w};
    return 0;
}

// The parameter block's glyph form must be 0, 1 or 2; any other value is refused with 0x80460002
// and a cleared out (native 0xde16..0xde35, then 0xd883). The metrics form is recorded as given.
// CONFIDENCE: HIGH on the two offsets and the form check; MED that a NULL block means form 0 on every
// path (0xde81 does; a font-set face reaches a second store at 0xe389 whose source is not traced).
int32_t font_generate_glyph(void*, uint32_t, const void* params, void** out) {
    if (!out) return static_cast<int32_t>(0x80540002u);
    uint8_t glyph_form = 0, metrics_form = 0;
    if (params) {
        glyph_form = static_cast<const uint8_t*>(params)[6];
        metrics_form = static_cast<const uint8_t*>(params)[7];
        if (glyph_form > 2) {
            *out = nullptr;
            return static_cast<int32_t>(0x80460002u);
        }
    }
    auto* g = new (std::nothrow) FontGlyph;
    *out = g;
    if (!g) return static_cast<int32_t>(0x80540001u);
    g->glyph_form = glyph_form;
    g->metrics_form = metrics_form;
    return 0;
}
int32_t font_delete_glyph(const FontMemory*, void** glyph) {
    if (glyph) { delete static_cast<FontGlyph*>(*glyph); *glyph = nullptr; }
    return 0;
}

void font_surface_init(RenderSurface* out, void* buffer, int width_bytes, int pixel_size,
                       int width, int height) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->buffer = buffer; out->width_bytes = width_bytes; out->pixel_size = (int8_t)pixel_size;
    out->width = width; out->height = height;
    out->scissor[2] = width > 0 ? (uint32_t)width : 0;
    out->scissor[3] = height > 0 ? (uint32_t)height : 0;
}

// sceFontRenderSurfaceSetScissor(surface, x, y, w, h)
//
// Argument order from Metaphor's call at eboot+0x100156c: rdi=surface, esi=0, edx=0, ecx=width,
// r8d=height -- i.e. the same {x, y, w, h} quadruple `font_surface_init` already seeds into
// `scissor[]`, which is what makes the two agree without a conversion.
int32_t font_surface_set_scissor(RenderSurface* surface, int32_t x, int32_t y,
                                 int32_t w, int32_t h) {
    if (!surface) return static_cast<int32_t>(0x80540002u);
    // Clamping a negative origin to 0 has to take the same amount off the extent, or the rectangle
    // slides instead of being cropped: (-10, 0, 20, 20) is x in [-10,10), and clamping the origin
    // alone would turn it into [0,20) -- twice the requested area, half of it never asked for.
    // Same fail-open asymmetry as the empty-scissor case in blit_glyph -- and it inherits that
    // function's `CONFIDENCE: MED` on the trailing pair being {w, h}: under {x1, y1} this
    // over-clips, which is the safe direction and consistent with `font_surface_init`'s seeding.
    auto crop = [](int origin, int extent, uint32_t* out_origin, uint32_t* out_extent) {
        int64_t o = origin, e = std::max(extent, 0);
        if (o < 0) { e = std::max<int64_t>(0, e + o); o = 0; }
        *out_origin = (uint32_t)o;
        *out_extent = (uint32_t)e;
    };
    crop(x, w, &surface->scissor[0], &surface->scissor[2]);
    crop(y, h, &surface->scissor[1], &surface->scissor[3]);
    return 0;
}

FontStyleFrame* style_frame(void* handle) {
    auto* s = static_cast<FontStyleFrame*>(handle);
    return s && s->magic == kStyleFrameMagic ? s : nullptr;
}

int32_t font_style_frame_init(FontStyleFrame* out) {
    if (!out) return static_cast<int32_t>(0x80460002u);
    std::memset(out, 0, sizeof(*out));
    out->magic = kStyleFrameMagic;
    out->h_dpi = 0x48;
    out->v_dpi = 0x48;
    return 0;
}

int32_t font_style_frame_set_scale_pixel(FontStyleFrame* frame, float w, float h) {
    if (!style_frame(frame)) return static_cast<int32_t>(0x80460002u);
    frame->scale_unit = 0;
    frame->scale_pixel_w = w;
    frame->scale_pixel_h = h;
    frame->flags1 |= kStyleFrameFlagScale;
    return 0;
}

int32_t font_style_frame_set_scale_point(FontStyleFrame* frame, float w, float h) {
    if (!style_frame(frame)) return static_cast<int32_t>(0x80460002u);
    frame->scale_unit = 1;
    frame->scale_pixel_w = w;
    frame->scale_pixel_h = h;
    frame->flags1 |= kStyleFrameFlagScale;
    return 0;
}

int32_t font_style_frame_set_resolution_dpi(FontStyleFrame* frame, uint32_t h_dpi, uint32_t v_dpi) {
    if (!style_frame(frame)) return static_cast<int32_t>(0x80460002u);
    frame->h_dpi = h_dpi == 0 ? 0x48 : h_dpi;
    frame->v_dpi = v_dpi == 0 ? 0x48 : v_dpi;
    return 0;
}

int32_t font_style_frame_set_effect_slant(FontStyleFrame* frame, float slant) {
    if (!style_frame(frame)) return static_cast<int32_t>(0x80460002u);
    frame->slant_ratio = std::clamp(slant, -1.0f, 1.0f);
    frame->flags1 |= kStyleFrameFlagSlant;
    return 0;
}

int32_t font_style_frame_set_effect_weight(FontStyleFrame* frame, float w_x, float w_y,
                                           uint32_t mode) {
    if (!style_frame(frame) || mode != 0) return static_cast<int32_t>(0x80460002u);
    frame->effect_weight_x =
        std::clamp(w_x - 1.0f, -kStyleFrameWeightLimit, kStyleFrameWeightLimit);
    frame->effect_weight_y =
        std::clamp(w_y - 1.0f, -kStyleFrameWeightLimit, kStyleFrameWeightLimit);
    frame->flags1 |= kStyleFrameFlagWeight;
    return 0;
}

int32_t font_style_frame_unset_scale(FontStyleFrame* frame) {
    if (!style_frame(frame)) return static_cast<int32_t>(0x80460002u);
    frame->flags1 &= (uint8_t)~kStyleFrameFlagScale;
    return 0;
}

int32_t font_style_frame_unset_effect_slant(FontStyleFrame* frame) {
    if (!style_frame(frame)) return static_cast<int32_t>(0x80460002u);
    frame->flags1 &= (uint8_t)~kStyleFrameFlagSlant;
    return 0;
}

int32_t font_style_frame_unset_effect_weight(FontStyleFrame* frame) {
    if (!style_frame(frame)) return static_cast<int32_t>(0x80460002u);
    frame->flags1 &= (uint8_t)~kStyleFrameFlagWeight;
    return 0;
}

int32_t font_style_frame_get_scale_pixel(const FontStyleFrame* frame, float* out_w, float* out_h) {
    if (!style_frame((void*)frame)) return static_cast<int32_t>(0x80460002u);
    if ((frame->flags1 & kStyleFrameFlagScale) == 0) return static_cast<int32_t>(0x80460058u);
    if (!out_w && !out_h) return static_cast<int32_t>(0x80460002u);
    float w = frame->scale_pixel_w;
    float h = frame->scale_pixel_h;
    if (frame->scale_unit != 0) {
        // The firmware divides first and multiplies second (+0xc568); keep its rounding.
        if (frame->h_dpi != 0) w = w * ((float)frame->h_dpi / 72.0f);
        if (frame->v_dpi != 0) h = h * ((float)frame->v_dpi / 72.0f);
    }
    if (out_w) *out_w = w;
    if (out_h) *out_h = h;
    return 0;
}

int32_t font_style_frame_get_scale_point(const FontStyleFrame* frame, float* out_w, float* out_h) {
    if (!style_frame((void*)frame)) return static_cast<int32_t>(0x80460002u);
    if ((frame->flags1 & kStyleFrameFlagScale) == 0) return static_cast<int32_t>(0x80460058u);
    if (!out_w && !out_h) return static_cast<int32_t>(0x80460002u);
    float w = frame->scale_pixel_w;
    float h = frame->scale_pixel_h;
    if (frame->scale_unit == 0) {
        // As above, ratio first (+0xc4cc).
        if (frame->h_dpi != 0) w = w * (72.0f / (float)frame->h_dpi);
        if (frame->v_dpi != 0) h = h * (72.0f / (float)frame->v_dpi);
    }
    if (out_w) *out_w = w;
    if (out_h) *out_h = h;
    return 0;
}

int32_t font_style_frame_get_resolution_dpi(const FontStyleFrame* frame, uint32_t* h_dpi,
                                            uint32_t* v_dpi) {
    if (!style_frame((void*)frame) || (!h_dpi && !v_dpi)) return static_cast<int32_t>(0x80460002u);
    if (h_dpi) *h_dpi = frame->h_dpi;
    if (v_dpi) *v_dpi = frame->v_dpi;
    return 0;
}

int32_t font_style_frame_get_effect_slant(const FontStyleFrame* frame, float* out) {
    if (!style_frame((void*)frame)) return static_cast<int32_t>(0x80460002u);
    if ((frame->flags1 & kStyleFrameFlagSlant) == 0) return static_cast<int32_t>(0x80460058u);
    if (!out) return static_cast<int32_t>(0x80460002u);
    *out = frame->slant_ratio;
    return 0;
}

int32_t font_style_frame_get_effect_weight(const FontStyleFrame* frame, float* out_x, float* out_y,
                                           uint32_t* out_mode) {
    if (!style_frame((void*)frame)) return static_cast<int32_t>(0x80460002u);
    if ((frame->flags1 & kStyleFrameFlagWeight) == 0) return static_cast<int32_t>(0x80460058u);
    if (!out_x && !out_y && !out_mode) return static_cast<int32_t>(0x80460002u);
    if (out_x) *out_x = frame->effect_weight_x + 1.0f;
    if (out_y) *out_y = frame->effect_weight_y + 1.0f;
    if (out_mode) *out_mode = 0;
    return 0;
}

// libSceFont.native.sprx +0xabb0: a null surface, or a non-null frame without the magic, is
// rejected with nothing written. Otherwise bit 0 of surface+0xe says whether a frame is attached,
// the frame pointer (null included) goes to surface+0x28, and the dword at surface+0x30 is zeroed.
//
// CONFIDENCE: LOW that this is the whole effect. The frame is recorded exactly as the firmware
// records it, but render_glyph never reads it: glyphs are drawn at the face's scale, with no slant
// or weight, whatever the frame says. Tracked in #4591.
int32_t font_surface_set_style_frame(RenderSurface* surface, FontStyleFrame* frame) {
    if (!surface) return static_cast<int32_t>(0x80460002u);
    if (frame && !style_frame(frame)) return static_cast<int32_t>(0x80460002u);
    if (frame)
        surface->style |= 0x1u;
    else
        surface->style &= (uint8_t)~0x1u;
    surface->style_frame = frame;
    surface->style_state = 0;
    return 0;
}

// The real work behind sceFontRenderCharGlyphImage: rasterize `code` into `surface` with the pen
// box at (pen_x, pen_y), and report what was drawn through both out-parameters.
//
// Placement. The pen argument is the top-left of the LINE BOX, not the baseline origin -- derived
// from Metaphor rather than assumed. At eboot+0x10015de..0x10015f8 it computes
// `x = -metrics.h_bearing_x` and `y = metrics.h_bearing_y - layout.baseline`, then blits the
// result out of the surface starting at (0,0) (eboot+0x1001a38..0x1001a63). Those two facts only
// reconcile under one convention:
//     glyph_left = pen_x + h_bearing_x
//     glyph_top  = pen_y + layout.baseline - h_bearing_y
// which puts Metaphor's glyph at exactly (0,0), where its blit expects it. Note this stays
// self-consistent whatever Sony's absolute convention is, because prosper supplies BOTH sides of
// it -- the metrics and the baseline the caller subtracts are ours.
int32_t render_glyph(void* handle, uint32_t code, RenderSurface* surface,
                     float pen_x, float pen_y, bool have_pen,
                     GlyphMetrics* metrics, RenderResult* result) {
    // Both out-parameters are cleared FIRST, before any early return can take us out of here.
    // This is the actual regression surface of #2951: every path out of this function must leave
    // the caller's buffers describing something, because the caller reads them unconditionally
    // and cannot tell an untouched buffer from a reported zero.
    if (result) std::memset(result, 0, sizeof(*result));
    if (metrics) std::memset(metrics, 0, sizeof(*metrics));

    auto* f = face(handle);
    if (!f || !surface) return static_cast<int32_t>(0x80540002u);
    if (result) result->pitch = surface->width_bytes;

    // The advance at +0x30 is reported for EVERY glyph the face can describe, before any of the
    // early returns below -- whitespace draws nothing and still has to move the pen (#3791).
    GlyphMetrics advance_source{};
    if (!(f->data && real_metrics(f, code, &advance_source))) fill_metrics(handle, &advance_source);
    if (metrics) *metrics = advance_source;
    if (result) {
        result->h_advance = advance_source.h_advance;
        result->bearing_x = advance_source.h_bearing_x;
        result->bearing_y = advance_source.h_bearing_y;
    }
    // No font behind this face: there is nothing to rasterize and nothing to pretend. The report
    // says zero pixels were drawn, which is true, and the caller's own fallback handles it.
    if (!f->data) return 0;

    GlyphMetrics m{};
    float sx = 0.0f, sy = 0.0f;
    if (!real_metrics(f, code, &m) || !face_scale(f, &sx, &sy)) return 0;

    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    stbtt_GetCodepointBitmapBox(&f->data->info, (int)code, sx, sy, &x0, &y0, &x1, &y1);
    const int gw = x1 - x0, gh = y1 - y0;
    if (gw <= 0 || gh <= 0) return 0;                       // whitespace: legitimately empty
    if (gw > kMaxGlyphDim || gh > kMaxGlyphDim) return 0;   // see kMaxGlyphDim

    std::vector<uint8_t> bitmap;
    try { bitmap.assign((size_t)gw * (size_t)gh, 0); }
    catch (...) { return static_cast<int32_t>(0x80540001u); }
    stbtt_MakeCodepointBitmap(&f->data->info, bitmap.data(), gw, gh, gw, sx, sy, (int)code);

    const float baseline = face_baseline(f, sy);
    // Windows cannot deliver the pen (see the registration below); there it is the line-box
    // origin, which is what a single-glyph-per-surface caller like Metaphor asks for anyway.
    const float ox = have_pen ? pen_x : -m.h_bearing_x;
    const float oy = have_pen ? pen_y : (m.h_bearing_y - baseline);
    if (!std::isfinite(ox) || !std::isfinite(oy)) return static_cast<int32_t>(0x80540002u);
    const double left = (double)ox + (double)m.h_bearing_x;
    const double top  = (double)oy + (double)baseline - (double)m.h_bearing_y;
    if (std::fabs(left) > 1e7 || std::fabs(top) > 1e7) return 0;   // pen nowhere near the surface

    int dw = 0, dh = 0;
    blit_glyph(surface, bitmap.data(), gw, gh, (int)std::lround(left), (int)std::lround(top),
               &dw, &dh);
    if (result) {
        result->width = dw;
        result->height = dh;
    }
    return 0;
}

// The pen position arrives in xmm0/xmm1 and the two out-pointers in rcx/r8, which on Windows means
// the import stub has to know this declaration to place any of them -- see the register_typed calls
// at the bottom of this file, and #2955 for what a signature-blind trampoline did to it.
int32_t font_render_char_glyph_image(void* handle, uint32_t code, RenderSurface* surface,
                                     float x, float y, GlyphMetrics* metrics,
                                     RenderResult* result) {
    return render_glyph(handle, code, surface, x, y, /*have_pen=*/true, metrics, result);
}

// sceFontRenderCharGlyphImageHorizontal (kAenWy1Zw5o). Astro Bot is the corpus's only importer,
// and its call sites (eboot+0xed9b46, +0xed9ba5, +0xedcb3a, +0xedcb70 of the flattened eboot,
// read the way Metaphor's were for #2951) pin the SAME signature as the non-Horizontal variant:
// rdi=font handle, esi=char code, rdx=surface, xmm0/xmm1=pen x/y, rcx=out metrics (0x20 bytes,
// bounded by the caller's own -0x30 local), r8=out result (0x40, bounded by the metrics buffer).
// One site loads xmm2 before the call; it is dead pen bookkeeping, not a third float parameter --
// the integer out-pointers sit in rcx/r8 across all four call sites in both functions. With no
// extra argument and both out-structures matching what render_glyph already fills, the honest
// implementation is the same honest renderer. CONFIDENCE: HIGH on the signature (four call sites
// in two independent functions); MED that Astro never exercises more than it (one glyph per
// surface, like Metaphor; vertical-writing layouts are unobserved here).
int32_t font_render_char_glyph_image_horizontal(void* handle, uint32_t code, RenderSurface* surface,
                                                float x, float y, GlyphMetrics* metrics,
                                                RenderResult* result) {
    return render_glyph(handle, code, surface, x, y, /*have_pen=*/true, metrics, result);
}

// --- Font render-state remainder: vertical render, plain create/rebind, state getters ---------
// Every contract in this block is read from libSceFont.native.sprx -- the module PS5 titles link;
// the plain libSceFont.sprx is built from the `libSceFont.ps4` tree (its embedded module path says
// so). Module vaddrs below.
// sceFontRenderCharGlyphImageVertical (i6UNdSig1uE, 0xbe60) is instruction-for-instruction the
// Horizontal export (0xbd50) except for the orientation word it stores (2, not 1) before the shared
// core, which then places the glyph with the VERTICAL bearings (metrics +0x14/+0x18); prosper's
// renderer has no vertical placement, so this draws with horizontal placement. Its argument checks
// are therefore the Horizontal twin's, and both still answer this file's 0x8054xxxx codes (#4498).
// No local title imports it. CONFIDENCE: HIGH on the signature, LOW on placement.
// sceFontCreateLibrary (0xd70) / sceFontCreateRenderer (0xa430) move the out-pointer from rdx to
// rcx, zero the edition and tail-jump to the WithEdition export, so these wrappers only shift the
// out-pointer from a2 to a3 — aliasing the WithEdition handler directly would read a garbage fourth
// register as the out-pointer.
// sceFontRebindRenderer(handle) (Z2cdsqJH+5k, 0xad20): a NULL or invalid face answers 0x80460005;
// a face with no bound renderer 0x80460061; a bound renderer that is not a renderer 0x80460001;
// otherwise it copies the face's scale/effect state into the face's render-state block. prosper
// keeps one state for both, so the copy has nothing to do.
// The scale/effect getters (ScalePixel 0x6960, ScalePoint 0x6a10, EffectSlant 0x6e40, EffectWeight
// 0x6ce0): a NULL or invalid handle answers 0x80460005 and zeroes every non-NULL output (weight:
// 1.0, 1.0, mode 0); otherwise each non-NULL output is written and 0x80460002 is answered only when
// ALL outputs are NULL. The weight mode always reads back 0 (the setter rejects a non-zero mode and
// never stores it). These use the module's 0x8046xxxx codes; the rest of this file still answers
// 0x8054xxxx (#4498).
// The Render-prefixed twins (RenderScalePixel 0x95d0, RenderScalePoint 0x96a0, RenderEffectSlant
// 0x9b70, RenderEffectWeight 0x99e0) differ in one check: with no renderer bound to the face they
// answer 0x80460061 and zero their outputs like a failed handle. With a renderer bound they read the
// face's render-state block (handle+0x68), which prosper simplifies to the face state.
// The *ScalePoint exports are not aliases of the *ScalePixel ones: each converts through the face's
// dpi (face_pixel_w / to_points), which sceFontSetResolutionDpi can move away from 72.
int32_t font_render_char_glyph_image_vertical(void* handle, uint32_t code, RenderSurface* surface,
                                              float x, float y, GlyphMetrics* metrics,
                                              RenderResult* result) {
    return render_glyph(handle, code, surface, x, y, /*have_pen=*/true, metrics, result);
}
int32_t font_create_library_plain(const FontMemory* memory, const void* params, void** out) {
    return font_create_library(memory, params, 0, out);
}
int32_t font_create_renderer_plain(const FontMemory* memory, const void* params, void** out) {
    return font_create_renderer(memory, params, 0, out);
}
constexpr int32_t kFontErrInvalidRenderer = static_cast<int32_t>(0x80460001u);
constexpr int32_t kFontErrInvalidParam = static_cast<int32_t>(0x80460002u);
constexpr int32_t kFontErrInvalidLibrary = static_cast<int32_t>(0x80460004u);
constexpr int32_t kFontErrInvalidHandle = static_cast<int32_t>(0x80460005u);
constexpr int32_t kFontErrInvalidRendererHandle = static_cast<int32_t>(0x80460007u);
constexpr int32_t kFontErrInvalidWriting = static_cast<int32_t>(0x8046000Au);
constexpr int32_t kFontErrNoMemory = static_cast<int32_t>(0x80460010u);
constexpr int32_t kFontErrCacheAttached = static_cast<int32_t>(0x80460022u);
constexpr int32_t kFontErrNoCache = static_cast<int32_t>(0x80460025u);
constexpr int32_t kFontErrInvalidTextSource = static_cast<int32_t>(0x80460008u);
constexpr int32_t kFontErrNoGlyph = static_cast<int32_t>(0x80460041u);
constexpr int32_t kFontErrNoRenderer = static_cast<int32_t>(0x80460061u);
int32_t font_rebind_renderer(void* handle) {
    const auto* f = face(handle);
    if (!f) return kFontErrInvalidHandle;
    if (!f->renderer) return kFontErrNoRenderer;
    // The module checks the bound renderer's magic; every renderer prosper hands out is g_renderer.
    if (f->renderer != &g_renderer) return kFontErrInvalidRenderer;
    return 0;
}
int32_t font_get_scale(void* handle, float* out_w, float* out_h) {
    const auto* f = face(handle);
    if (out_w) *out_w = f ? face_pixel_w(f) : 0.0f;
    if (out_h) *out_h = f ? face_pixel_h(f) : 0.0f;
    if (!f) return kFontErrInvalidHandle;
    return (!out_w && !out_h) ? kFontErrInvalidParam : 0;
}
int32_t font_get_scale_point(void* handle, float* out_w, float* out_h) {
    const auto* f = face(handle);
    if (out_w) *out_w = f ? to_points(f->width, f->dpi_h, f->scale_unit) : 0.0f;
    if (out_h) *out_h = f ? to_points(f->height, f->dpi_v, f->scale_unit) : 0.0f;
    if (!f) return kFontErrInvalidHandle;
    return (!out_w && !out_h) ? kFontErrInvalidParam : 0;
}
int32_t font_get_slant(void* handle, float* out) {
    const auto* f = face(handle);
    if (out) *out = f ? f->slant : 0.0f;
    if (!f) return kFontErrInvalidHandle;
    return out ? 0 : kFontErrInvalidParam;
}
int32_t font_get_weight(void* handle, float* out_x, float* out_y, uint32_t* out_mode) {
    const auto* f = face(handle);
    if (out_x) *out_x = f ? f->weight_x : 1.0f;
    if (out_y) *out_y = f ? f->weight_y : 1.0f;
    if (out_mode) *out_mode = 0;
    if (!f) return kFontErrInvalidHandle;
    return (!out_x && !out_y && !out_mode) ? kFontErrInvalidParam : 0;
}
// The Render twins: the face getter, behind the "is a renderer bound" check.
int32_t font_get_render_scale(void* handle, float* out_w, float* out_h) {
    const auto* f = face(handle);
    if (f && !f->renderer) {
        if (out_w) *out_w = 0.0f;
        if (out_h) *out_h = 0.0f;
        return kFontErrNoRenderer;
    }
    return font_get_scale(handle, out_w, out_h);
}
int32_t font_get_render_scale_point(void* handle, float* out_w, float* out_h) {
    const auto* f = face(handle);
    if (f && !f->renderer) {
        if (out_w) *out_w = 0.0f;
        if (out_h) *out_h = 0.0f;
        return kFontErrNoRenderer;
    }
    return font_get_scale_point(handle, out_w, out_h);
}
int32_t font_get_render_slant(void* handle, float* out) {
    const auto* f = face(handle);
    if (f && !f->renderer) {
        if (out) *out = 0.0f;
        return kFontErrNoRenderer;
    }
    return font_get_slant(handle, out);
}
int32_t font_get_render_weight(void* handle, float* out_x, float* out_y, uint32_t* out_mode) {
    const auto* f = face(handle);
    if (f && !f->renderer) {
        if (out_x) *out_x = 1.0f;
        if (out_y) *out_y = 1.0f;
        if (out_mode) *out_mode = 0;
        return kFontErrNoRenderer;
    }
    return font_get_weight(handle, out_x, out_y, out_mode);
}

// sceFontSetResolutionDpi (I1acwR7Qp8E, 0x6ac0 -> core 0xc0e0): a NULL or invalid face answers
// 0x80460005. Otherwise the core compares ONLY the new horizontal value, as passed, with the stored
// one; if they are equal it changes nothing -- the vertical value included -- and if they differ it
// stores both, a 0 standing for 72. That is a firmware quirk and it is guest-visible through
// sceFontGetResolutionDpi and every point/pixel conversion, so it is kept. (On a change the export
// also invalidates a cached value at face+0x94 that prosper does not keep.) CONFIDENCE: HIGH.
int32_t font_set_resolution_dpi(void* handle, uint32_t h_dpi, uint32_t v_dpi) {
    auto* f = face(handle);
    if (!f) return kFontErrInvalidHandle;
    if (f->dpi_h == h_dpi) return 0;
    f->dpi_h = h_dpi == 0 ? 72 : h_dpi;
    f->dpi_v = v_dpi == 0 ? 72 : v_dpi;
    return 0;
}

// The renderer's outline workspace (native 0xa630 SetOutlineBufferPolicy, 0xa860 GetOutlineBufferSize,
// 0xa910 ResetOutlineBuffer). A NULL renderer or one without the renderer magic is 0x80460007 in all
// three -- 0x80460001 is a different case, a valid renderer with no backing memory, which a prosper
// renderer never is. 0x80460063 (the workspace allocation failed) cannot arise either: prosper's
// rasterizer needs no workspace, so the size is bookkeeping the guest can read back, not memory.
// CONFIDENCE: HIGH on the codes, their order and the size arithmetic.
FontRenderer* font_renderer(void* handle) {
    auto* r = static_cast<FontRenderer*>(handle);
    return r && r->magic == kRendererMagic ? r : nullptr;
}
// SetOutlineBufferPolicy(renderer, policy, basal, limit). The policy word is validated BEFORE the
// renderer magic: 0x1000000 (fixed) or 0x2000000 | n with n <= 0xffff (growable, granularity n);
// anything else is 0x80460002, as is a non-zero limit below the basal size. The workspace is then
// resized to `basal` when the policy demands it -- fixed: whenever its size differs from basal;
// growable: when it is over a non-zero limit, under basal, differs from basal while the previous
// policy was not growable, or its excess over basal is not a multiple of n + 1 -- and the policy
// word, basal and limit are recorded.
int32_t font_renderer_set_outline_buffer_policy(void* handle, uint64_t policy, uint32_t basal,
                                                uint32_t limit) {
    if (!handle) return kFontErrInvalidRendererHandle;
    bool fixed = false;
    uint32_t units = 0;
    if (policy == 0x1000000u) {
        fixed = true;
    } else if ((policy & ~0xffffffull) == 0x2000000u && (policy & 0xffffffu) <= 0xffffu) {
        units = (uint32_t)(policy & 0xffffu);
    } else {
        return kFontErrInvalidParam;
    }
    if (limit != 0 && basal > limit) return kFontErrInvalidParam;
    auto* r = font_renderer(handle);
    if (!r) return kFontErrInvalidRendererHandle;
    const uint32_t cur = r->outline_size;
    bool resize;
    if (fixed) {
        resize = cur != basal;
    } else {
        resize = (limit != 0 && cur > limit) || cur < basal ||
                 (cur != basal && (r->outline_policy & 0xffu) != 1u) ||
                 (units != 0 && (cur - basal) % (units + 1) != 0);
    }
    if (resize) r->outline_size = basal;
    r->outline_policy = (fixed ? 0u : 1u) | (units << 8);
    r->outline_basal = basal;
    r->outline_limit = limit;
    return 0;
}
// GetOutlineBufferSize(renderer, out): a NULL out is 0x80460007 when the renderer is NULL too and
// 0x80460002 otherwise (the renderer's magic is not read on that path); a non-NULL out is zeroed
// before the renderer is checked.
int32_t font_renderer_get_outline_buffer_size(void* handle, uint32_t* out) {
    if (!out) return handle ? kFontErrInvalidParam : kFontErrInvalidRendererHandle;
    *out = 0;
    const auto* r = font_renderer(handle);
    if (!r) return kFontErrInvalidRendererHandle;
    *out = r->outline_size;
    return 0;
}
// ResetOutlineBuffer(renderer): shrink (or grow) the workspace back to the recorded basal size.
int32_t font_renderer_reset_outline_buffer(void* handle) {
    auto* r = font_renderer(handle);
    if (!r) return kFontErrInvalidRendererHandle;
    r->outline_size = r->outline_basal;
    return 0;
}
// sceFontDestroyRenderer: the renderer's workspace goes with it, so the next renderer starts from the
// creation defaults.
int32_t font_destroy_renderer(void** handle) {
    if (handle) {
        if (auto* r = font_renderer(*handle)) *r = FontRenderer{};
    }
    return font_destroy_handle(handle);
}

// sceFontWritingSetMaskInvisible (BbCZjJizU4A, 0x13240): a NULL writing is 0x80460002, one without the
// 0x0f06 writing magic 0x8046000a, a mask other than 0 or 1 0x80460002. The polarity is inverted: mask
// 0 SETS bit 0 of writing+0x18 and mask 1 CLEARS it. prosper's writing engine does not read the bit
// yet, but it is the guest's own structure, so the bit is written. CONFIDENCE: HIGH.
constexpr uint16_t kWritingMagic = 0x0F06;
int32_t font_writing_set_mask_invisible(void* writing, uint32_t mask) {
    if (!writing) return kFontErrInvalidParam;
    uint16_t magic = 0;
    std::memcpy(&magic, writing, sizeof(magic));
    if (magic != kWritingMagic) return kFontErrInvalidWriting;
    auto* flags = static_cast<uint8_t*>(writing) + 0x18;
    if (mask == 1) {
        *flags &= (uint8_t)~0x1u;
    } else if (mask == 0) {
        *flags |= 0x1u;
    } else {
        return kFontErrInvalidParam;
    }
    return 0;
}

// sceFontGetResolutionDpi (8REoLjNGCpM, 0x6b70) reads the face's dpi pair (core 0xc100). A NULL or
// invalid face answers 0x80460005 and writes 72 -- not 0 -- to every non-NULL output (0x6bec..
// 0x6bfe); a valid face with both outputs NULL answers 0x80460002. Otherwise each non-NULL output
// gets the face's value, 72 x 72 until sceFontSetResolutionDpi changes it. CONFIDENCE: HIGH.
int32_t font_get_resolution_dpi(void* handle, uint32_t* h_dpi, uint32_t* v_dpi) {
    const auto* f = face(handle);
    if (!f || (!h_dpi && !v_dpi)) {
        if (h_dpi) *h_dpi = 72;
        if (v_dpi) *v_dpi = 72;
        return f ? kFontErrInvalidParam : kFontErrInvalidHandle;
    }
    if (h_dpi) *h_dpi = f->dpi_h;
    if (v_dpi) *v_dpi = f->dpi_v;
    return 0;
}

// sceFontGlyphGetGlyphForm (PXlA0M8ax40, 0xe660) / GetMetricsForm (XUfSWpLhrUw, 0xe6b0) return a
// small form number, not a status: 0 for a NULL glyph or one without the glyph magic, otherwise the
// recorded byte, with a negative (top-bit-set) value reported as 0. CONFIDENCE: HIGH.
const FontGlyph* glyph(const void* handle) {
    const auto* g = static_cast<const FontGlyph*>(handle);
    return g && g->magic == kGlyphMagic ? g : nullptr;
}
uint32_t form_byte(uint8_t form) {
    return (form & 0x80u) ? 0u : form;
}
uint32_t font_glyph_get_glyph_form(const void* handle) {
    const auto* g = glyph(handle);
    return g ? form_byte(g->glyph_form) : 0u;
}
uint32_t font_glyph_get_metrics_form(const void* handle) {
    const auto* g = glyph(handle);
    return g ? form_byte(g->metrics_form) : 0u;
}

// sceFontGetPixelResolution (BozJej5T6fs, 0x2750): a NULL library or one without its magic answers
// 0x80460004 (the LIBRARY code; 0x80460005 is the face's); so does a library whose edition driver
// (library+0x80) or its +0x10 callback is missing. A NULL out is 0x80460002, and every failure path
// zeroes a non-NULL out. Otherwise the answer is the driver's +0x10 callback. prosper implements one
// edition, FreeType: sceFontSelectLibraryFt (libSceFontFt 0x6cf0) returns its table at 0x1c000, whose
// +0x10 entry relocates to 0xe1d0, `mov eax,0x40; ret` -- 64 sub-pixel units per pixel, i.e. the 26.6
// fixed point FreeType works in. CONFIDENCE: HIGH.
constexpr uint32_t kFtPixelResolution = 64;
int32_t font_get_pixel_resolution(void* handle, uint32_t* out) {
    if (!font_library(handle)) {
        if (out) *out = 0;
        return kFontErrInvalidLibrary;
    }
    if (!out) return kFontErrInvalidParam;
    *out = kFtPixelResolution;
    return 0;
}

// The device cache, native 0x13f0 (Attach) / 0x1560 (Clear) / 0x17f0 (Dettach -- Sony's spelling).
// Attach(library, buffer, size): a bad library 0x80460004; a cache already attached 0x80460022; a size
// under 0x1020 0x80460002. A NULL buffer is allocated by the library (0x80460010 when that fails).
// The cache starts with a 0x18-byte header: {u32 size, u32 pages, u32 used, u32 free_pages,
// u64 0xff800001000}, pages = (size - 0x1000) >> 12; a size that yields no page (under 0x2000) is
// refused with 0x80460002 AFTER the header has been written, which is why that write comes first.
// Clear(library): 0x80460004 for a bad library, 0x80460025 with nothing attached, otherwise
// free_pages = pages and used = 0. Dettach(library, buffer*, size*): 0x80460004 / 0x80460025 as above
// (both outs zeroed), otherwise the header after the size is zeroed and the guest's own buffer and
// size are handed back; a library-owned cache is freed and both outs are zeroed instead.
// prosper rasterizes without a glyph cache, so the pages are never used -- but the attachment, its
// header and the error codes are what a title can observe, and they are modelled exactly. A
// library-owned cache needs only its header on the host, since no guest pointer to it ever escapes.
// CONFIDENCE: HIGH on the codes and the header; MED on the single shared library (see FontLibrary).
constexpr size_t kDeviceCacheHeader = 0x18;
int32_t font_attach_device_cache(void* handle, void* buffer, uint32_t size) {
    auto* l = font_library(handle);
    if (!l) return kFontErrInvalidLibrary;
    if (l->device_cache) return kFontErrCacheAttached;
    if (size < 0x1020) return kFontErrInvalidParam;
    auto* cache = static_cast<uint8_t*>(buffer);
    const bool owned = cache == nullptr;
    if (owned) {
        cache = static_cast<uint8_t*>(std::calloc(1, kDeviceCacheHeader));
        if (!cache) return kFontErrNoMemory;
    }
    const uint32_t pages = (size - 0x1000u) >> 12;
    const uint32_t header[4] = {size, pages, 0, pages};
    const uint64_t tail = 0xff800001000ull;
    std::memcpy(cache, header, sizeof(header));
    std::memcpy(cache + sizeof(header), &tail, sizeof(tail));
    if (pages == 0) {
        if (owned) std::free(cache);
        return kFontErrInvalidParam;
    }
    l->device_cache = cache;
    l->device_cache_owned = owned;
    return 0;
}
int32_t font_clear_device_cache(void* handle) {
    auto* l = font_library(handle);
    if (!l) return kFontErrInvalidLibrary;
    if (!l->device_cache) return kFontErrNoCache;
    uint32_t pages = 0;
    std::memcpy(&pages, l->device_cache + 4, sizeof(pages));
    const uint32_t used = 0;
    std::memcpy(l->device_cache + 8, &used, sizeof(used));
    std::memcpy(l->device_cache + 12, &pages, sizeof(pages));
    return 0;
}
int32_t font_detach_device_cache(void* handle, void** out_buffer, uint32_t* out_size) {
    auto clear_outs = [&] {
        if (out_buffer) *out_buffer = nullptr;
        if (out_size) *out_size = 0;
    };
    auto* l = font_library(handle);
    if (!l) {
        clear_outs();
        return kFontErrInvalidLibrary;
    }
    uint8_t* cache = l->device_cache;
    if (!cache) {
        clear_outs();
        return kFontErrNoCache;
    }
    uint32_t size = 0;
    std::memcpy(&size, cache, sizeof(size));
    std::memset(cache + 4, 0, kDeviceCacheHeader - 4);
    const bool owned = l->device_cache_owned;
    release_device_cache(l);
    if (owned) {
        clear_outs();
        return 0;
    }
    if (out_buffer) *out_buffer = cache;
    if (out_size) *out_size = size;
    return 0;
}

// sceFontGetKerning (sDuhHGNhHvE, 0x9450) and sceFontGetRenderScaledKerning (ryPlnDDI3rU, 0x9460)
// are one native body (0x8d20) entered with r8 = 0 or 1. Its checks, in order:
//   * a NULL face or one without the face magic   -> 0x80460005
//   * code == 0                                   -> 0x80460041 (0x8d62)
//   * a NULL out                                  -> 0x80460002, nothing written (0x8d6a)
//   * a face with no library (face+0x28 == 0)     -> 0x80460005
//   * Render variant only: no renderer bound      -> 0x80460061, even when preCode is 0
//   * preCode == 0                                -> 0, out zeroed
// Every error path zeroes the first TWELVE bytes of out (a qword and a dword at 0x9400); only the
// success path writes all sixteen, because the value comes from the font driver's kerning slot, which
// stores four floats. The FreeType driver (libSceFontFt selection table +0xc8 -> 0xb5e0) PREFERS the
// classic `kern` table: with FT_FACE_FLAG_KERNING set and horizontal writing it answers from
// FT_Get_Kerning(FT_KERNING_UNFITTED) as {x/64, y/64, 0, 0} and never looks further; only a face
// without that table falls back to an OpenType GPOS `kern` feature lookup ('vkrn' vertically).
// stb_truetype's public stbtt_GetGlyphKernAdvance has the opposite precedence (GPOS first), so the two
// table readers are called directly here in the driver's order.
// CONFIDENCE: HIGH on the checks, their order and the precedence. MED on the magnitude: the value
// inherits face_scale()'s ascent-to-descent pixel scale, where FreeType scales by the em square. LOW on
// a code point the font has no glyph for, which the native core may refuse; prosper answers 0 there.
// prosper keeps one scale state for the face and its render state, so the two variants differ only in
// the renderer check.
int32_t kerning_core(void* handle, uint32_t pre, uint32_t code, float* out, bool render) {
    auto fail = [out](int32_t rc) {
        if (out) std::memset(out, 0, 12);
        return rc;
    };
    const auto* f = face(handle);
    if (!f) return fail(kFontErrInvalidHandle);
    if (code == 0) return fail(kFontErrNoGlyph);
    if (!out) return kFontErrInvalidParam;
    if (!f->library) return fail(kFontErrInvalidHandle);
    if (render && !f->renderer) return fail(kFontErrNoRenderer);
    if (pre == 0) return fail(0);
    std::memset(out, 0, 16);
    float sx = 0.0f, sy = 0.0f;
    // A system-font-set face has no font behind it, so there is no table to read: zero, honestly.
    if (!f->data || !face_scale(f, &sx, &sy)) return 0;
    const stbtt_fontinfo* info = &f->data->info;
    const int g1 = stbtt_FindGlyphIndex(info, (int)pre);
    const int g2 = stbtt_FindGlyphIndex(info, (int)code);
    const int units = info->kern   ? stbtt__GetGlyphKernInfoAdvance(info, g1, g2)
                      : info->gpos ? (int)stbtt__GetGlyphGPOSInfoAdvance(info, g1, g2)
                                   : 0;
    out[0] = (float)units * sx;
    return 0;
}
int32_t font_get_kerning(void* handle, uint32_t pre, uint32_t code, float* out) {
    return kerning_core(handle, pre, code, out, /*render=*/false);
}
int32_t font_get_render_scaled_kerning(void* handle, uint32_t pre, uint32_t code, float* out) {
    return kerning_core(handle, pre, code, out, /*render=*/true);
}

// sceFontGetLibrary (LzmHDnlcwfQ, 0x54e0): a bad face, then a NULL library, a library without its
// magic or one with no driver, all answer 0x80460005 and clear a non-NULL out; only then is a NULL out
// 0x80460002. The library pointer was stored unvalidated at open, so checking its magic here is also
// what makes reading it safe. Every library prosper hands out has a driver. CONFIDENCE: HIGH.
int32_t font_get_library(void* handle, void** out) {
    const auto* f = face(handle);
    const auto* lib = f ? static_cast<const FontLibrary*>(f->library) : nullptr;
    if (!lib || lib->magic != kLibraryMagic) {
        if (out) *out = nullptr;
        return kFontErrInvalidHandle;
    }
    if (!out) return kFontErrInvalidParam;
    *out = f->library;
    return 0;
}

// TextSourceInit stamps the magic and the default writing form and takes the rewind snapshot. Its
// argument checks are unchanged from before: the native module also refuses a NULL parser
// (0x80460002, zeroing the source), which prosper does not model -- CONFIDENCE: MED that no title
// depends on that.
int32_t font_text_source_init(TextSource* out, const void* text, uint32_t size,
                              void* parser, void* object) {
    if (!out) return static_cast<int32_t>(0x80540002u);
    std::memset(out, 0, sizeof(*out));
    out->magic = kTextSourceMagic;
    out->writing_form = 0x10;
    out->start = text; out->current = text;
    out->end = text ? static_cast<const uint8_t*>(text) + size : nullptr;
    out->parser = parser; out->object = object;
    out->snap_start = out->start;
    out->snap_end = out->end;
    out->snap_parser = parser;
    out->snap_object = object;
    return 0;
}
TextSource* text_source(TextSource* source) {
    return source && source->magic == kTextSourceMagic ? source : nullptr;
}
// SetDefaultFont (+0xf700): NULL 0x80460002, no magic 0x80460008, else the font goes to both the live
// slot and the snapshot.
int32_t font_text_default(TextSource* source, void* handle) {
    if (!source) return kFontErrInvalidParam;
    if (!text_source(source)) return kFontErrInvalidTextSource;
    source->default_font = handle;
    source->snap_default_font = handle;
    return 0;
}
// SetWritingForm (+0xf6d0): NULL 0x80460002, no magic 0x80460008, a form outside 0x10..0x12
// 0x80460002; otherwise the u32 at +4 -- not the whole first qword, which would overwrite the magic.
int32_t font_text_writing_form(TextSource* source, uint32_t form) {
    if (!source) return kFontErrInvalidParam;
    if (!text_source(source)) return kFontErrInvalidTextSource;
    if (form - 0x10u > 2u) return kFontErrInvalidParam;
    source->writing_form = form;
    return 0;
}
// sceFontTextSourceRewind (VRFd3diReec, +0xf7f0): NULL 0x80460002, no magic 0x80460008, else every
// live field is restored from the snapshot Init took, with the cursor back at the start.
// CONFIDENCE: HIGH (read from the firmware).
int32_t font_text_source_rewind(TextSource* source) {
    if (!source) return kFontErrInvalidParam;
    if (!text_source(source)) return kFontErrInvalidTextSource;
    source->start = source->snap_start;
    source->end = source->snap_end;
    source->current = source->snap_start;
    source->parser = source->snap_parser;
    source->object = source->snap_object;
    source->default_font = source->snap_default_font;
    return 0;
}

int32_t font_create_string(const FontMemory*, TextSource*, const void*, void** out) {
    if (!out) return static_cast<int32_t>(0x80540002u);
    *out = new (std::nothrow) FontString;
    return *out ? 0 : static_cast<int32_t>(0x80540001u);
}
int32_t font_destroy_string(void** string) {
    if (string) {
        delete static_cast<FontString*>(*string);
        *string = nullptr;
    }
    return 0;
}
uint32_t font_string_terminate(void* string) {
    auto* s = static_cast<FontString*>(string);
    return s && s->magic == kStringMagic ? s->terminate_code : 0;
}
TextCharacter* font_string_characters(void*, uint32_t* count) {
    if (count) *count = 0;
    return nullptr;
}
const TextCharacter* font_string_render_characters(void*, TextCharacter*, TextCharacter*,
                                                    uint32_t* count) {
    if (count) *count = 0;
    return nullptr;
}
int32_t font_string_writing_form(void*) { return 0; }

// The native WritingInit (0x13150) stamps the 0x0f06 writing magic at +0 after clearing the
// structure; sceFontWritingSetMaskInvisible checks it. The rest of the native initialisation (the
// writing form at +4, the string and its range at +8/+0x10) is not modelled.
int32_t font_writing_init(void* writing, void*, const TextCharacter*) {
    if (writing) {
        std::memset(writing, 0, 0x100);
        const uint16_t magic = 0x0F06;
        std::memcpy(writing, &magic, sizeof(magic));
    }
    return 0;
}
int32_t font_writing_metrics(void*, WritingMetrics* out) {
    if (out) std::memset(out, 0, sizeof(*out));
    return 0;
}
const void* font_writing_step(void*) { return nullptr; }
TextCharacter* font_writing_character(void*, void* letter_step) {
    if (letter_step) std::memset(letter_step, 0, 0x40);
    return nullptr;
}

int32_t font_character_bidi(TextCharacter*, int* out) { if (out) *out = 0; return 0; }
int32_t font_character_code(TextCharacter* ch, void** handle, uint32_t* code) {
    if (handle) *handle = ch ? ch->font : nullptr;
    if (code) *code = ch ? ch->code : 0;
    return 0;
}
int32_t font_character_order(TextCharacter* ch, void** order) {
    if (order) *order = ch ? ch->order : nullptr;
    return 0;
}
uint32_t font_character_whitespace(TextCharacter* ch) {
    if (!ch) return 0;
    return ch->code == ' ' || ch->code == '\t' || ch->code == '\n' || ch->code == '\r';
}
// RefersTextNext / RefersTextBack follow the link and step over every character flagged at +0x31 or
// +0x33 (see TextCharacter).
bool character_skipped(const TextCharacter* ch) {
    return ch->skip_0x33 || ch->skip_0x31;
}
TextCharacter* font_character_next(TextCharacter* ch) {
    if (!ch) return nullptr;
    TextCharacter* c = ch->next;
    while (c && character_skipped(c)) c = c->next;
    return c;
}
TextCharacter* font_character_back(TextCharacter* ch) {
    if (!ch) return nullptr;
    TextCharacter* c = ch->prev;
    while (c && character_skipped(c)) c = c->prev;
    return c;
}

uint64_t font_ok(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) { return 0; }

} // namespace

void register_font_hle() {
    auto R = [](const char* nid, HleFn fn, const char* name) { Hle::register_fn(nid, fn, name); };
    // Every handler below that takes a float registers through Hle::register_typed instead of R,
    // which preserves the C++ declaration so the Windows import stub can place the arguments
    // (#2955). The `(HleFn)` cast R performs erases exactly that, and a float in the middle of a
    // signature displaces every argument after it as well -- so a cast-registered float handler does
    // not merely get a wrong scale, it reads its out-pointers from the wrong registers. Spelled out
    // at each site rather than hidden behind a local wrapper: tools/re/hle_handler_map.py has to be
    // able to see which NID each handler serves, and a templated lambda is a shape it cannot read.
    R("whrS4oksXc4", (HleFn)font_memory_init, "sceFontMemoryInit");
    R("oM+XCzVG3oM", (HleFn)font_select_library_ft, "sceFontSelectLibraryFt");
    R("Xx974EW-QFY", (HleFn)font_select_renderer_ft, "sceFontSelectRendererFt");
    R("n590hj5Oe-k", (HleFn)font_create_library, "sceFontCreateLibraryWithEdition");
    R("WaSFJoRWXaI", (HleFn)font_create_renderer, "sceFontCreateRendererWithEdition");
    R("exAxkyVLt0s", (HleFn)font_destroy_renderer, "sceFontDestroyRenderer");
    R("FXP359ygujs", (HleFn)font_destroy_library, "sceFontDestroyLibrary");
    R("h6hIgxXEiEc", (HleFn)font_memory_term, "sceFontMemoryTerm");
    R("SSCaczu2aMQ", (HleFn)font_destroy_string, "sceFontDestroyString");
    R("PEjv7CVDRYs", (HleFn)font_ok, "sceFontDestroyWritingLine");
    R("cKYtVmeSTcw", (HleFn)font_open, "sceFontOpenFontSet");
    R("KXUpebrFk1U", (HleFn)font_open_memory, "sceFontOpenFontMemory");
    R("JzCH3SCFnAU", (HleFn)font_open_instance, "sceFontOpenFontInstance");
    R("vzHs3C8lWJk", (HleFn)font_close, "sceFontCloseFont");
    R("3OdRkSjOcog", (HleFn)font_bind_renderer, "sceFontBindRenderer");
    R("1QjhKxrsOB8", (HleFn)font_unbind_renderer, "sceFontUnbindRenderer");
    R("Z2cdsqJH+5k", (HleFn)font_rebind_renderer, "sceFontRebindRenderer");
    R("nWrfPI4Okmg", (HleFn)font_create_library_plain, "sceFontCreateLibrary");
    R("u5fZd3KZcs0", (HleFn)font_create_renderer_plain, "sceFontCreateRenderer");
    R("CkVmLoCNN-8", (HleFn)font_get_scale, "sceFontGetScalePixel");
    R("GoF2bhB7LYk", (HleFn)font_get_scale_point, "sceFontGetScalePoint");
    R("EY38A01lq2k", (HleFn)font_get_render_scale, "sceFontGetRenderScalePixel");
    R("FEafYUcxEGo", (HleFn)font_get_render_scale_point, "sceFontGetRenderScalePoint");
    R("ynSqYL8VpoA", (HleFn)font_get_slant, "sceFontGetEffectSlant");
    R("Gqa5Pp7y4MU", (HleFn)font_get_render_slant, "sceFontGetRenderEffectSlant");
    R("d7dDgRY+Bzw", (HleFn)font_get_weight, "sceFontGetEffectWeight");
    R("woOjHrkjIYg", (HleFn)font_get_render_weight, "sceFontGetRenderEffectWeight");
    R("I1acwR7Qp8E", (HleFn)font_set_resolution_dpi, "sceFontSetResolutionDpi");
    R("ydF+WuH0fAk", (HleFn)font_renderer_set_outline_buffer_policy,
      "sceFontRendererSetOutlineBufferPolicy");
    R("amcmrY62BD4", (HleFn)font_renderer_get_outline_buffer_size,
      "sceFontRendererGetOutlineBufferSize");
    R("ai6AfGrBs4o", (HleFn)font_renderer_reset_outline_buffer,
      "sceFontRendererResetOutlineBuffer");
    R("BbCZjJizU4A", (HleFn)font_writing_set_mask_invisible, "sceFontWritingSetMaskInvisible");
    R("8REoLjNGCpM", (HleFn)font_get_resolution_dpi, "sceFontGetResolutionDpi");
    R("PXlA0M8ax40", (HleFn)font_glyph_get_glyph_form, "sceFontGlyphGetGlyphForm");
    R("XUfSWpLhrUw", (HleFn)font_glyph_get_metrics_form, "sceFontGlyphGetMetricsForm");
    R("sDuhHGNhHvE", (HleFn)font_get_kerning, "sceFontGetKerning");
    R("ryPlnDDI3rU", (HleFn)font_get_render_scaled_kerning, "sceFontGetRenderScaledKerning");
    R("LzmHDnlcwfQ", (HleFn)font_get_library, "sceFontGetLibrary");
    R("VRFd3diReec", (HleFn)font_text_source_rewind, "sceFontTextSourceRewind");
    R("6Gqlv5KdTbU", (HleFn)font_character_back, "sceFontCharacterRefersTextBack");
    Hle::register_typed("N1EBMeGhf7E", font_set_scale, "sceFontSetScalePixel");
    Hle::register_typed("6vGCkkQJOcI", font_set_scale, "sceFontSetupRenderScalePixel");
    Hle::register_typed("TMtqoFQjjbA", font_set_slant, "sceFontSetEffectSlant");
    Hle::register_typed("lz9y9UFO2UU", font_set_slant, "sceFontSetupRenderEffectSlant");
    Hle::register_typed("v0phZwa4R5o", font_set_weight, "sceFontSetEffectWeight");
    Hle::register_typed("XIGorvLusDQ", font_set_weight, "sceFontSetupRenderEffectWeight");
    R("IQtleGLL5pQ", (HleFn)font_get_metrics, "sceFontGetRenderCharGlyphMetrics");
    R("imxVx8lm+KM", (HleFn)font_get_horizontal, "sceFontGetHorizontalLayout");
    R("3BrWWFU+4ts", (HleFn)font_get_vertical, "sceFontGetVerticalLayout");
    R("C-4Qw5Srlyw", (HleFn)font_generate_glyph, "sceFontGenerateCharGlyph");
    R("LHDoRWVFGqk", (HleFn)font_delete_glyph, "sceFontDeleteGlyph");
    R("gdUCnU0gHdI", (HleFn)font_surface_init, "sceFontRenderSurfaceInit");
    R("vRxf4d0ulPs", (HleFn)font_surface_set_scissor, "sceFontRenderSurfaceSetScissor");
    R("L97d+3OgMlE", (HleFn)font_get_metrics, "sceFontGetCharGlyphMetrics");
    Hle::register_typed("3G4zhgKuxE8", font_render_char_glyph_image, "sceFontRenderCharGlyphImage");
    Hle::register_typed("kAenWy1Zw5o", font_render_char_glyph_image_horizontal,
                        "sceFontRenderCharGlyphImageHorizontal");
    Hle::register_typed("i6UNdSig1uE", font_render_char_glyph_image_vertical,
                        "sceFontRenderCharGlyphImageVertical");
    Hle::register_typed("sw65+7wXCKE", font_set_scale_point, "sceFontSetScalePoint");
    // The library's device-cache attachment and its pixel resolution (see font_attach_device_cache).
    R("CUKn5pX-NVY", (HleFn)font_attach_device_cache, "sceFontAttachDeviceCacheBuffer");
    R("UuY-OJF+f0k", (HleFn)font_detach_device_cache, "sceFontDettachDeviceCacheBuffer");
    R("I9R5VC6eZWo", (HleFn)font_clear_device_cache, "sceFontClearDeviceCache");
    R("BozJej5T6fs", (HleFn)font_get_pixel_resolution, "sceFontGetPixelResolution");
    // Intentional no-op lifecycle/capability surface used during Astro's initialization.
    R("SsRbbCiWoGw", (HleFn)font_ok, "sceFontSupportSystemFonts");
    R("mz2iTY0MK4A", (HleFn)font_ok, "sceFontSupportExternalFonts");
    R("7rogx92EEyc", (HleFn)font_ok, "sceFontCreateWritingLine");
    R("1+DgKL0haWQ", (HleFn)font_ok, "sceFontWritingLineClear");
    R("JQKWIsS9joE", (HleFn)font_ok, "sceFontWritingLineGetOrderingSpace");
    R("oaJ1BpN2FQk", (HleFn)font_text_source_init, "sceFontTextSourceInit");
    R("eCRMCSk96NU", (HleFn)font_text_default, "sceFontTextSourceSetDefaultFont");
    R("OqQKX0h5COw", (HleFn)font_text_writing_form, "sceFontTextSourceSetWritingForm");
    R("MO24vDhmS4E", (HleFn)font_create_string, "sceFontCreateString");
    R("ObkDGDBsVtw", (HleFn)font_string_terminate, "sceFontStringGetTerminateCode");
    R("Avv7OApgCJk", (HleFn)font_string_characters, "sceFontStringRefersTextCharacters");
    R("hq5LffQjz-s", (HleFn)font_string_render_characters, "sceFontStringRefersRenderCharacters");
    R("o1vIEHeb6tw", (HleFn)font_string_writing_form, "sceFontStringGetWritingForm");
    R("fD5rqhEXKYQ", (HleFn)font_writing_init, "sceFontWritingInit");
    R("fljdejMcG1c", (HleFn)font_writing_metrics, "sceFontWritingGetRenderMetrics");
    R("W-2WOXEHGck", (HleFn)font_writing_step, "sceFontWritingRefersRenderStep");
    R("f4Onl7efPEY", (HleFn)font_writing_character, "sceFontWritingRefersRenderStepCharacter");
    R("6DFUkCwQLa8", (HleFn)font_character_bidi, "sceFontCharacterGetBidiLevel");
    R("zN3+nuA0SFQ", (HleFn)font_character_code, "sceFontCharacterGetTextFontCode");
    R("mxgmMj-Mq-o", (HleFn)font_character_order, "sceFontCharacterGetTextOrder");
    R("SaRlqtqaCew", (HleFn)font_character_whitespace, "sceFontCharacterLooksWhiteSpace");
    R("BkjBP+YC19w", (HleFn)font_character_next, "sceFontCharacterRefersTextNext");
    R("nlU2VnfpqTM", (HleFn)font_ok, "sceFontWritingLineGetRenderMetrics");
    R("+FYcYefsVX0", (HleFn)font_ok, "sceFontWritingLineRefersRenderStep");
    R("wyKFUOWdu3Q", (HleFn)font_ok, "sceFontWritingLineWritesOrder");
    R("8-zmgsxkBek", (HleFn)font_ok, "sceFontGlyphDefineAttribute");
    R("la2AOWnHEAc", (HleFn)font_style_frame_init, "sceFontStyleFrameInit");
    Hle::register_typed("da4rQ4-+p-4", font_style_frame_set_scale_pixel,
                        "sceFontStyleFrameSetScalePixel");
    Hle::register_typed("O997laxY-Ys", font_style_frame_set_scale_point,
                        "sceFontStyleFrameSetScalePoint");
    R("dB4-3Wdwls8", (HleFn)font_style_frame_set_resolution_dpi,
      "sceFontStyleFrameSetResolutionDpi");
    Hle::register_typed("394sckksiCU", font_style_frame_set_effect_slant,
                        "sceFontStyleFrameSetEffectSlant");
    Hle::register_typed("faw77-pEBmU", font_style_frame_set_effect_weight,
                        "sceFontStyleFrameSetEffectWeight");
    R("bePC0L0vQWY", (HleFn)font_style_frame_unset_scale, "sceFontStyleFrameUnsetScale");
    R("dUmABkAnVgk", (HleFn)font_style_frame_unset_effect_slant,
      "sceFontStyleFrameUnsetEffectSlant");
    R("hwsuXgmKdaw", (HleFn)font_style_frame_unset_effect_weight,
      "sceFontStyleFrameUnsetEffectWeight");
    R("2QfqfeLblbg", (HleFn)font_style_frame_get_scale_pixel, "sceFontStyleFrameGetScalePixel");
    R("7x2xKiiB7MA", (HleFn)font_style_frame_get_scale_point, "sceFontStyleFrameGetScalePoint");
    R("VSw18Aqzl0U", (HleFn)font_style_frame_get_resolution_dpi,
      "sceFontStyleFrameGetResolutionDpi");
    R("lOfduYnjgbo", (HleFn)font_style_frame_get_effect_slant, "sceFontStyleFrameGetEffectSlant");
    R("HIUdjR-+Wl8", (HleFn)font_style_frame_get_effect_weight, "sceFontStyleFrameGetEffectWeight");
    // Recorded on the surface but not yet applied by the renderer -- CONFIDENCE: LOW, see #4591.
    R("0hr-w30SjiI", (HleFn)font_surface_set_style_frame, "sceFontRenderSurfaceSetStyleFrame");
}

} // namespace prosper
