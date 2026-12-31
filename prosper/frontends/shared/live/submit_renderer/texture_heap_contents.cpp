#include "shared/live/submit_renderer/texture_heap_contents.hpp"

#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/bc_decode.hpp"
#include "gpu/texture/srgb_views_vk.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "shared/live/content_fingerprint.hpp"
#include "shared/live/submit_renderer/guest_layers.hpp"
#include "shared/live/submit_renderer/guest_reads.hpp"
#include "shared/live/submit_renderer/native_texel_format.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <map>
#include <ranges>
#include <unordered_map>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace prosper::frontend::submit_renderer {
namespace {

using prosper::gpu::DataFormat;
using prosper::gpu::ShaderResource;
using prosper::gpu::TextureHeap;
using prosper::gpu::TextureHeapShape;
using prosper::host::GuestWriteWatch;
using prosper::host::GuestWriteWatchQuery;

using Descriptor = std::array<uint32_t, 8>;
constexpr uint32_t kMostLayers = 2048;
constexpr uint64_t kMostTextureBytes = uint64_t{512} << 20;

VkComponentSwizzle component(uint32_t select) {
    switch (select) {
        case 1: return VK_COMPONENT_SWIZZLE_ONE;
        case 4: return VK_COMPONENT_SWIZZLE_R;
        case 5: return VK_COMPONENT_SWIZZLE_G;
        case 6: return VK_COMPONENT_SWIZZLE_B;
        case 7: return VK_COMPONENT_SWIZZLE_A;
        default: return VK_COMPONENT_SWIZZLE_ZERO;
    }
}

struct Decoded {
    ShaderResource resource;
    uint32_t layers = 1;
    const char* unusable = nullptr;   // why the element reads as zero
};

// CONFIDENCE: HIGH -- a 2D instruction reads the first layer of an array, and an array instruction the
// only layer of a 2D texture.
std::optional<uint32_t> layers_of(const prosper::gpu::DecodedImageDescriptor& d,
                                  const ShaderResource& resource, TextureHeapShape shape) {
    const bool plane = d.type == 9u, planes = d.type == 13u, cube = d.type == 11u;
    switch (shape) {
        case TextureHeapShape::Plane: return plane || planes ? std::optional(1u) : std::nullopt;
        case TextureHeapShape::Planes:
            return plane    ? std::optional(1u)
                   : planes ? std::optional(std::clamp(resource.depth, 1u, kMostLayers))
                            : std::nullopt;
        case TextureHeapShape::Cube: return cube ? std::optional(6u) : std::nullopt;
    }
    return std::nullopt;
}

bool has_our_texels(const ShaderResource& resource) {
    if (prosper::gpu::bc_block_bytes(resource.format)) return true;
    ShaderResource plain = resource;
    plain.srgb = false;
    plain.img_dim = 1u;
    return native_texel_format(plain) != VK_FORMAT_UNDEFINED ||
           (plain.format == DataFormat::Unorm8 && plain.num_components == 4u);
}

Decoded decode(const Descriptor& words, TextureHeapShape shape) {
    Decoded out;
    const auto d = prosper::gpu::decode_image_descriptor(words.data());
    if (prosper::gpu::image_descriptor_reject_reason(d)) {
        out.unusable = "not a texture";
        return out;
    }
    prosper::gpu::Gen5ImageFormatInfo format;
    if (!prosper::gpu::gen5_image_format(d.format, &format)) {
        out.unusable = "format";
        return out;
    }
    const auto view = prosper::gpu::image_base_level_view(d, format);
    if (!view.supported) {
        out.unusable = "layout";
        return out;
    }
    out.resource.cls = prosper::gpu::ResourceClass::Texture;
    prosper::gpu::apply_image_view(out.resource, d, format, view);
    const auto layers = layers_of(d, out.resource, shape);
    if (!layers)
        out.unusable = "shape";
    else if (shape == TextureHeapShape::Cube && out.resource.width != out.resource.height)
        out.unusable = "shape";
    else if (!has_our_texels(out.resource))
        out.unusable = "format";
    else
        out.layers = *layers;
    return out;
}

struct Texture {
    uint32_t slot = 0;
    std::optional<LayeredSource> source;   // none: reads as zero
    // Of a texture that is followed, which always has one.
    [[nodiscard]] const LayeredSource& shown() const {
        return *source;   // NOLINT(bugprone-unchecked-optional-access): see above
    }
    ShaderResource resource;
    GuestWriteWatch watch;
    // Of the bytes that the slot shows. Taken at the first change: most textures never have one.
    std::optional<ContentFingerprint> content;
    uint64_t span = 0;
    std::vector<uint32_t> entries;   // of the slot buffer that name it
    uint64_t checks = 0, changes = 0;   // after a write to its memory
    uint64_t checks_when_read = 0;   // `checks` when a program was last seen to read it
    bool ever_read = false;
    bool read_found = false;   // by TextureHeapContents::reads, which `may_rest` has yet to hear of
    bool resting = false;   // its changes are not followed until a program reads it
};
using TextureKey = std::pair<TextureHeapShape, Descriptor>;
using Textures = std::map<TextureKey, Texture>;
// A table often lists the targets of a frame, which change all the time, beside the materials that its
// programs read. After this many changes that nobody looked at, a texture rests. The GPU says what it
// read a few frames late, in which a target may change some ten times.
constexpr uint64_t kUnreadChecks = 32;

struct Heap {
    TextureHeap heap;
    GuestWriteWatch watch;
    uint64_t span = 0;
    bool read = false;
    bool drawn = false;   // programs of draws read it, which do not say what they read
    std::vector<uint8_t> bytes;
    std::vector<Textures::iterator> shown;   // per element, or the end of the map
};

bool unchanged(const GuestWriteWatch& watch) {
    return watch && watch.query() == GuestWriteWatchQuery::Unchanged;
}

// Armed before the read that follows, so that a write during it is seen.
void watch_again(GuestWriteWatch& watch, uint64_t address, uint64_t bytes) {
    if (!watch) watch = GuestWriteWatch::create(address, bytes);
    if (watch && !watch.rearm()) watch = {};
}

ContentFingerprint fingerprint(const LayeredSource& source) {
    constexpr size_t kPart = size_t{64} << 10;
    static std::vector<uint8_t> part(kPart);   // on the renderer's thread
    ContentFingerprinter all;
    for (uint64_t at = 0, left = source.bytes(); left;) {
        const size_t want = std::min<uint64_t>(left, kPart);
        const size_t got = safe_copy(part.data(), source.base + at, want);
        std::fill(part.begin() + static_cast<ptrdiff_t>(got),
                  part.begin() + static_cast<ptrdiff_t>(want), uint8_t{0});
        all.add(part.data(), want);
        at += want;
        left -= want;
    }
    return all.result();
}
}   // namespace

struct TextureHeapContents::State {
    prosper::gpu::TextureHeapStore& store;
    bool (*can_sample_blocks)(VkFormat);
    std::map<uint32_t, Heap> heaps;   // by region
    Textures textures;
    std::vector<Textures::iterator> followed;   // the textures with texels
    std::unordered_multimap<uint64_t, Texture*> starts;   // those by their first address
    TextureHeapStats stats;
    uint64_t span = 0;
    std::map<std::string_view, uint64_t> unusable;   // elements that read as zero, by reason
    uint64_t reported = 0;

    uint32_t upload(TextureHeapShape shape, Texture& texture);
    Textures::iterator texture_of(TextureHeapShape shape, const Descriptor& words);
    void show(Heap& heap, uint32_t region, uint32_t element, Textures::iterator next);
    void read_table(Heap& heap, uint32_t region);
    void follow_textures();
    bool was_read(Texture& texture);
    bool may_rest(TextureHeapShape shape, Texture& texture);
    void report() const;
};

// The slot of the texture as guest memory holds it now.
uint32_t TextureHeapContents::State::upload(TextureHeapShape shape, Texture& texture) {
    if (!texture.source) return 0;   // the element that reads as no texture
    const LayeredSource& source = *texture.source;
    watch_again(texture.watch, source.base, source.bytes());
    const auto pixels = read_layers(texture.resource, source,
                                    std::vector<std::optional<ClearColour>>(source.layers));
    prosper::gpu::TextureHeapImage image;
    image.format = source.format.format;
    if (const VkFormat srgb = prosper::gpu::srgb_view_format(image.format);
        texture.resource.srgb && srgb != VK_FORMAT_UNDEFINED)
        image.format = srgb;
    image.width = source.layer.width;
    image.height = source.layer.height;
    image.layers = source.layers;
    image.levels = source.plan.level_count;
    const auto& select = texture.resource.swizzle;
    image.components = {component(select[0]), component(select[1]), component(select[2]),
                        component(select[3])};
    image.texels = pixels->data();
    image.bytes = pixels->size();
    image.block = source.format.block;
    image.element_bytes = source.format.image_element_bytes;
    ++stats.uploads;
    return store.add(shape, image);
}

Textures::iterator TextureHeapContents::State::texture_of(TextureHeapShape shape,
                                                          const Descriptor& words) {
    const auto [found, is_new] = textures.try_emplace({shape, words});
    if (!is_new) return found;
    Texture& texture = found->second;
    texture.span = span;
    Decoded decoded = decode(words, shape);
    if (!decoded.unusable) {
        texture.resource = decoded.resource;
        texture.source = layered_source(decoded.resource, decoded.layers, can_sample_blocks);
        const uint64_t bytes = texture.source->bytes();
        if (bytes > kMostTextureBytes || safe_span(texture.source->base, bytes) != bytes)
            decoded.unusable = "no memory";
    }
    if (decoded.unusable) {
        texture.source.reset();
        ++unusable[decoded.unusable];
        return found;
    }
    starts.emplace(texture.shown().layer.gpu_addr, &texture);
    followed.push_back(found);
    texture.slot = upload(shape, texture);
    return found;
}

// Lets the element read `next`, which may be the end of the map: no texture.
void TextureHeapContents::State::show(Heap& heap, uint32_t region, uint32_t element,
                                      Textures::iterator next) {
    const Textures::iterator before = heap.shown[element];
    if (before == next) return;
    const uint32_t entry = region + element;
    heap.shown[element] = next;
    store.forget_read(entry);
    store.point(entry, next == textures.end() ? 0u : next->second.slot);
    if (next != textures.end()) next->second.entries.push_back(entry);
    if (before == textures.end()) return;
    auto& entries = before->second.entries;
    if (const auto at = std::ranges::find(entries, entry); at != entries.end()) {
        *at = entries.back();
        entries.pop_back();
    }
    if (!entries.empty()) return;
    store.remove(before->first.first, before->second.slot);
    if (before->second.source) {
        const auto [first, last] = starts.equal_range(before->second.source->layer.gpu_addr);
        starts.erase(std::find_if(first, last,
                                  [&](const auto& at) { return at.second == &before->second; }));
        *std::ranges::find(followed, before) = followed.back();
        followed.pop_back();
    }
    textures.erase(before);
}

void TextureHeapContents::State::read_table(Heap& heap, uint32_t region) {
    if (heap.read && unchanged(heap.watch)) return;
    const TextureHeap& table = heap.heap;
    const size_t bytes = size_t{table.stride} * (table.records - 1u) + sizeof(Descriptor);
    watch_again(heap.watch, table.first, bytes);
    std::vector<uint8_t> now(bytes);
    const size_t got = safe_copy(now.data(), table.first, bytes);
    std::fill(now.begin() + static_cast<ptrdiff_t>(got), now.end(), uint8_t{0});
    ++stats.tables_read;
    if (!heap.read) heap.shown.assign(table.records, textures.end());
    for (uint32_t element = 0; element < table.records; ++element) {
        const size_t at = size_t{table.stride} * element;
        if (heap.read && !std::memcmp(now.data() + at, heap.bytes.data() + at, sizeof(Descriptor)))
            continue;
        Descriptor words;
        std::memcpy(words.data(), now.data() + at, sizeof(words));
        const bool empty = std::ranges::all_of(words, [](uint32_t word) { return word == 0u; });
        show(heap, region, element, empty ? textures.end() : texture_of(table.shape, words));
    }
    heap.bytes = std::move(now);
    heap.read = true;
}

// Whether a program may have read the texture since the last call.
bool TextureHeapContents::State::was_read(Texture& texture) {
    bool read = false;
    for (const uint32_t entry : texture.entries) {
        const auto heap = std::prev(heaps.upper_bound(entry));
        if (!heap->second.drawn && !store.was_read(entry)) continue;
        store.forget_read(entry);
        read = true;
    }
    texture.ever_read |= read;
    return read;
}

// Whether the change of this texture can wait, because nobody looks at it.
bool TextureHeapContents::State::may_rest(TextureHeapShape shape, Texture& texture) {
    const bool found = std::exchange(texture.read_found, false);
    if (was_read(texture) || found) {
        texture.checks_when_read = texture.checks;
        if (std::exchange(texture.resting, false) && ++stats.woken <= 20)
            std::fprintf(
                stderr,
                "[texture-heap] a program read 0x%llx %ux%u (shape %u) after a rest: it saw "
                "an old picture for a few frames\n",
                static_cast<unsigned long long>(texture.shown().layer.gpu_addr),
                texture.shown().layer.width, texture.shown().layer.height,
                static_cast<unsigned>(shape));
        return false;
    }
    texture.resting |= texture.checks - texture.checks_when_read >= kUnreadChecks;
    return texture.resting;
}

// Uploads again what guest memory holds differently since it was read.
void TextureHeapContents::State::follow_textures() {
    for (const Textures::iterator followed_texture : followed) {
        auto& [key, texture] = *followed_texture;
        if (texture.span == span) continue;
        texture.span = span;
        if (unchanged(texture.watch) || may_rest(key.first, texture)) continue;
        watch_again(texture.watch, texture.shown().base, texture.shown().bytes());
        const ContentFingerprint now = fingerprint(texture.shown());
        ++texture.checks;
        if (texture.content == now) {
            ++stats.same;
            continue;
        }
        ++texture.changes;
        const uint32_t before = std::exchange(texture.slot, upload(key.first, texture));
        // The upload read the memory again. If it changed in between, the slot shows other bytes.
        texture.content = fingerprint(texture.shown()) == now ? std::optional(now) : std::nullopt;
        store.remove(key.first, before);
        for (const uint32_t entry : texture.entries) store.point(entry, texture.slot);
    }
}

void TextureHeapContents::State::report() const {
    std::fprintf(stderr,
                 "[texture-heap] %zu textures, %llu MiB, after %llu uploads (%llu MiB), %llu more "
                 "had the same bytes",
                 textures.size(), static_cast<unsigned long long>(store.image_bytes() >> 20),
                 static_cast<unsigned long long>(stats.uploads),
                 static_cast<unsigned long long>(store.uploaded_bytes() >> 20),
                 static_cast<unsigned long long>(stats.same));
    std::fprintf(stderr, "; %lld that change rest unread",
                 static_cast<long long>(std::ranges::count_if(
                     followed, [](const auto& at) { return at->second.resting; })));
    for (const auto& [why, count] : unusable)
        std::fprintf(stderr, "; %llu read as zero: %.*s", static_cast<unsigned long long>(count),
                     static_cast<int>(why.size()), why.data());
    std::fputc('\n', stderr);
    // The textures that cost the most: what was read again of them.
    std::vector<const Texture*> costly;
    for (const Textures::iterator at : followed)
        if (at->second.checks) costly.push_back(&at->second);
    const auto cost = [](const Texture* texture) {
        return (texture->checks + texture->changes) * texture->shown().bytes();
    };
    const size_t most = std::min<size_t>(costly.size(), 8);
    std::ranges::partial_sort(costly, costly.begin() + static_cast<ptrdiff_t>(most),
                              std::ranges::greater{}, cost);
    for (const Texture* texture : costly | std::views::take(most))
        std::fprintf(
            stderr,
            "[texture-heap] followed 0x%llx %ux%u %u layers %u levels, %llu KiB, format %u: "
            "read again %llu times, changed %llu times%s\n",
            static_cast<unsigned long long>(texture->shown().layer.gpu_addr),
            texture->shown().layer.width, texture->shown().layer.height, texture->shown().layers,
            texture->shown().plan.level_count,
            static_cast<unsigned long long>(texture->shown().bytes() >> 10),
            static_cast<unsigned>(texture->shown().format.format),
            static_cast<unsigned long long>(texture->checks),
            static_cast<unsigned long long>(texture->changes), texture->resting ? ", rests" : "");
}

TextureHeapContents::TextureHeapContents(prosper::gpu::TextureHeapStore& store,
                                         bool (*can_sample_blocks)(VkFormat))
    : state_(std::make_unique<State>(store, can_sample_blocks)) {}
TextureHeapContents::~TextureHeapContents() = default;

void TextureHeapContents::refresh(uint32_t region, uint64_t span, bool drawn) {
    State& state = *state_;
    const auto table = prosper::gpu::texture_heap_at(region);
    if (!table) return;
    Heap& heap = state.heaps[region];
    heap.drawn |= drawn;
    if (state.span != span) {
        state.span = span;
        state.follow_textures();
    }
    if (heap.read && heap.span == span) return;
    heap.span = span;
    heap.heap = *table;
    state.read_table(heap, region);
    if (!state.store.flush()) {
        static bool logged = false;
        if (!std::exchange(logged, true))
            std::fprintf(stderr, "[texture-heap] the queue refused new textures\n");
    }
    // At each doubling of the uploads, so that a run logs a dozen lines at most.
    if (state.stats.uploads && state.stats.uploads >= 2u * state.reported) {
        state.reported = std::max<uint64_t>(state.stats.uploads, 1u);
        state.report();
    }
}

bool TextureHeapContents::reads(uint64_t address) const {
    const auto [first, last] = state_->starts.equal_range(address);
    return std::any_of(first, last, [&](const auto& at) {
        Texture& texture = *at.second;
        texture.read_found |= state_->was_read(texture);   // which forgets it
        return texture.ever_read;
    });
}

TextureHeapStats TextureHeapContents::stats() const {
    TextureHeapStats out = state_->stats;
    out.textures = state_->textures.size();
    return out;
}

}   // namespace prosper::frontend::submit_renderer
