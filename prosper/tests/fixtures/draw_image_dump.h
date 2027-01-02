// draw_image_dump.h -- PROSPER_DUMP_DRAW_IMAGES=<w>x<h>x<d>:<milliseconds>: what the GPU really hands a
// draw. From that time on, the first draw that samples an image of that extent has every image it samples
// copied in its own command buffer (level 0, layer 0), right before its pass, and written to PROSPER_FRAME_DIR as raw texels,
// with the draw's buffers and with its target after the pass; three draws, at least five seconds apart.
// The next four passes into the same target are written too, with all their draws: a good picture that is
// black on the screen was painted over by one of them.
//
// A frame bundle holds guest memory and a persistent dump holds the renderer's targets. Neither shows the
// image that a descriptor names, which may be a kept compute image, an upload, or a borrowed target. When a
// replay of the bundle is right and the live picture is not, this is the missing piece.
// Included by render_runner.h inside prosper::test.
#pragma once

struct DrawImageDumpSelector {
    uint32_t width = 0, height = 0, depth = 0;
    uint64_t from_ms = 0;
};

// Nullopt unless the text is exactly the form above with a positive extent.
inline std::optional<DrawImageDumpSelector> parse_draw_image_dump(const char* text) {
    if (!text) return std::nullopt;
    DrawImageDumpSelector out;
    unsigned long long from = 0;
    char rest = 0;
    // NOLINTNEXTLINE(bugprone-unchecked-string-to-number-conversion): the count is checked
    if (std::sscanf(text, "%ux%ux%u:%llu%c", &out.width, &out.height, &out.depth, &from, &rest) !=
            4 ||
        !out.width || !out.height || !out.depth)
        return std::nullopt;
    out.from_ms = from;
    return out;
}

class DrawImageDump {
public:
    struct Image {
        size_t draw = 0;
        uint32_t set = 0, binding = 0;
        VkImage image = VK_NULL_HANDLE;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkExtent3D extent{};
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        const char* source = "";   // who owns the image: an upload, a target, a compute result
        uint64_t address = 0;   // the renderer's identity where it has one
    };

    DrawImageDump()
        // NOLINTNEXTLINE(concurrency-mt-unsafe): process-lifetime read of a diagnostic switch
        : selector_(parse_draw_image_dump(PROSPER_ENV_VALUE("PROSPER_DUMP_DRAW_IMAGES"))),
          start_(std::chrono::steady_clock::now()) {}

    // Whether the switch is set: images made before the chosen draw are copied from as well.
    bool wanted() const { return selector_.has_value(); }

    // A pass into the target that the last chosen draw wrote.
    bool follows(const BackendColorTarget* target) const {
        return follow_left_ && target && target->persistent_id &&
               target->persistent_id == follow_target_;
    }

    bool armed(const BackendColorTarget* target) const {
        return selector_ &&
               (follows(target) ||
                (matches_ < kDraws && elapsed_ms() >= selector_->from_ms + matches_ * kApartMs));
    }

    // The images to write for this pass: of the first draw that samples the chosen extent, or of every
    // draw when the pass comes after such a draw.
    std::vector<Image> choose(std::span<const Image> sampled,
                              const BackendColorTarget* target) const {
        if (follows(target))
            return {sampled.begin(), sampled.begin() + static_cast<std::ptrdiff_t>(
                                                           std::min(sampled.size(), kMostImages))};
        const auto hit = std::ranges::find_if(sampled, [&](const Image& image) {
            return image.extent.width == selector_->width &&
                   image.extent.height == selector_->height &&
                   image.extent.depth == selector_->depth;
        });
        std::vector<Image> out;
        if (hit == sampled.end()) return out;
        std::ranges::copy_if(sampled, std::back_inserter(out),
                             [&](const Image& image) { return image.draw == hit->draw; });
        return out;
    }

    // Before the pass that samples them, in the layout the descriptors declare.
    void record(const RenderVkCtx& ctx, VkCommandBuffer command, const std::vector<Image>& images) {
        for (const Image& image : images) {
            Copy copy{image};
            copy.bytes = static_cast<VkDeviceSize>(image.extent.width) * image.extent.height *
                         image.extent.depth * backend_color_bytes_per_pixel(image.format);
            std::string error;
            if (!copy.bytes ||
                !persistent_ds_transfer_buffer(ctx, copy.bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                               copy.buffer, copy.memory, error)) {
                std::fprintf(stderr,
                             "[draw-images] set=%u binding=%u %ux%ux%u format %d: no copy %s\n",
                             image.set, image.binding, image.extent.width, image.extent.height,
                             image.extent.depth, static_cast<int>(image.format), error.c_str());
                continue;
            }
            barrier(command, image, image.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = image.extent;
            vkCmdCopyImageToBuffer(command, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   copy.buffer, 1, &region);
            barrier(command, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image.layout);
            copies_.push_back(copy);
        }
    }

    bool pending() const { return pending_; }

    // What the draw reads from buffers, and the target it draws into (kept by the renderer as `target`).
    void note_pass(std::span<const BackendDraw> draws, std::span<const Image> images,
                   const BackendColorTarget* target, VkExtent2D extent, VkFormat format) {
        following_ = follows(target);
        for (size_t i = 0; i < draws.size(); ++i) {
            if (!following_ && (images.empty() || images.front().draw != i)) continue;
            const BackendDraw& draw = draws[i];
            const auto note = [&](const FrameBufferResource& resource) {
                if (!resource.buffer_words_data() || !resource.buffer_word_count()) return;
                char name[64];
                std::snprintf(name, sizeof name, "d%zu_s%u_b%u_buffer", i, resource.set,
                              resource.binding);
                save(name, resource.buffer_words_data(),
                     resource.buffer_word_count() * sizeof(uint32_t));
            };
            for (const FrameBufferResource& resource : draw.B) note(resource);
            for (const FrameResource& resource : draw.R) note(resource);
            const auto* const state = draw.ps;
            std::fprintf(stderr,
                         "[draw-images] draw%u: item %zu order %llu program 0x%llx vertices %u "
                         "indices %zu blend %d "
                         "(%d %d %d) write mask %x; CB_COLOR_CONTROL %08x DB_RENDER_CONTROL %08x "
                         "topology %u\n",
                         taken_, i, static_cast<unsigned long long>(draw.command_order),
                         static_cast<unsigned long long>(draw.fs_guest_addr), draw.vcount,
                         draw.index_count(), state ? static_cast<int>(state->blend_enable) : -1,
                         state ? static_cast<int>(state->src_color_blend_factor) : -1,
                         state ? static_cast<int>(state->color_blend_op) : -1,
                         state ? static_cast<int>(state->dst_color_blend_factor) : -1,
                         state ? state->color_write_mask : 0u, state ? state->cb_color_control : 0u,
                         state ? state->db_render_control : 0u, state ? state->topology : 0u);
        }
        pending_ = true;
        if (target) target_ = *target;
        target_.format = format;
        extent_ = extent;
    }

    // After the command buffer has run (`completed`), or to drop the copies when it did not.
    void write(const RenderVkCtx& ctx, bool completed) {
        for (const Copy& copy : copies_) {
            void* mapped = nullptr;
            if (completed &&
                vkMapMemory(ctx.dev, copy.memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS) {
                const VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr,
                                                copy.memory, 0, VK_WHOLE_SIZE};
                vkInvalidateMappedMemoryRanges(ctx.dev, 1, &range);
                const auto* const bytes = static_cast<const uint8_t*>(mapped);
                const auto zeros = std::count(bytes, bytes + copy.bytes, uint8_t{0});
                const Image& image = copy.image;
                char name[64];
                std::snprintf(name, sizeof name, "d%zu_s%u_b%u_%ux%ux%u_f%d", image.draw, image.set,
                              image.binding, image.extent.width, image.extent.height,
                              image.extent.depth, static_cast<int>(image.format));
                std::fprintf(
                    stderr,
                    "[draw-images] +%.1fs draw=%zu set=%u binding=%u %ux%ux%u format %d from %s "
                    "0x%llx: %lld of %llu bytes are zero\n",
                    static_cast<double>(elapsed_ms()) / 1000.0, image.draw, image.set,
                    image.binding, image.extent.width, image.extent.height, image.extent.depth,
                    static_cast<int>(image.format), image.source,
                    static_cast<unsigned long long>(image.address), static_cast<long long>(zeros),
                    static_cast<unsigned long long>(copy.bytes));
                save(name, bytes, copy.bytes);
                vkUnmapMemory(ctx.dev, copy.memory);
            }
            vkDestroyBuffer(ctx.dev, copy.buffer, nullptr);
            prosper::gpu::free_device_memory(ctx.dev, copy.memory);
        }
        copies_.clear();
        std::vector<uint8_t> texels;
        std::string error;
        if (completed && target_.persistent_id &&
            readback_persistent_color_target(target_.persistent_id, extent_.width, extent_.height,
                                             target_.format, texels, error)) {
            char name[64];
            std::snprintf(name, sizeof name, "target_%ux%u_f%d", extent_.width, extent_.height,
                          static_cast<int>(target_.format));
            save(name, texels.data(), texels.size());
        }
        std::fprintf(
            stderr,
            "[draw-images] draw%u: target 0x%llx %ux%u: %lld of %zu bytes are zero after the "
            "pass %s\n",
            taken_, static_cast<unsigned long long>(target_.persistent_id), extent_.width,
            extent_.height,
            static_cast<long long>(std::count(texels.begin(), texels.end(), uint8_t{0})),
            texels.size(), error.c_str());
        if (!following_) {
            ++matches_;
            follow_target_ = target_.persistent_id;
            follow_left_ = kFollowed;
        } else {
            --follow_left_;
        }
        target_ = {};
        pending_ = false;
        ++taken_;
    }

private:
    static constexpr unsigned kDraws = 3;
    static constexpr uint64_t kApartMs = 5000;
    static constexpr unsigned kFollowed = 4;
    static constexpr size_t kMostImages = 32;

    struct Copy {
        Image image;
        VkDeviceSize bytes = 0;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };

    void save(const char* name, const void* bytes, size_t size) const {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): a diagnostic, read once per written file
        const char* const dir = std::getenv("PROSPER_FRAME_DIR");
        const std::string path =
            std::string(dir ? dir : ".") + "/draw" + std::to_string(taken_) + "_" + name + ".raw";
        if (FILE* const file = std::fopen(path.c_str(), "wb")) {
            std::fwrite(bytes, 1, size, file);
            std::fclose(file);
        }
    }

    uint64_t elapsed_ms() const {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                         std::chrono::steady_clock::now() - start_)
                                         .count());
    }

    static void barrier(VkCommandBuffer command, const Image& image, VkImageLayout from,
                        VkImageLayout to) {
        const bool before = to == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        const VkPipelineStageFlags shaders = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        VkImageMemoryBarrier change{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        change.oldLayout = from;
        change.newLayout = to;
        change.srcQueueFamilyIndex = change.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        change.image = image.image;
        change.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        change.srcAccessMask = before ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_TRANSFER_READ_BIT;
        change.dstAccessMask = before ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(command, before ? shaders : VK_PIPELINE_STAGE_TRANSFER_BIT,
                             before ? VK_PIPELINE_STAGE_TRANSFER_BIT : shaders, 0, 0, nullptr, 0,
                             nullptr, 1, &change);
    }

    std::optional<DrawImageDumpSelector> selector_;
    std::chrono::steady_clock::time_point start_;
    std::vector<Copy> copies_;
    BackendColorTarget target_;
    VkExtent2D extent_{};
    uint64_t follow_target_ = 0;
    unsigned taken_ = 0, matches_ = 0, follow_left_ = 0;
    bool following_ = false, pending_ = false;
};

inline DrawImageDump& draw_image_dump() {
    static auto* const dump = new DrawImageDump;   // the render thread owns it; lives until exit
    return *dump;
}
