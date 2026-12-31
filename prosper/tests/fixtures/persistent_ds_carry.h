// One guest depth surface, opened at two sizes.
//
// A pass opens its depth surface at an extent of its own: a colour pass at its colour target's, a
// depth-only pass at the size the guest programs, or at its viewport's when that is 0. Under dynamic resolution those differ -- Super Meat Boy 3D lays down depth
// through a 2304x1296 viewport and then shades into 3840x2160 targets with the same depth surface --
// and the extent is part of the identity a retained image is kept under. The shading pass therefore
// tested against an image nothing had been drawn into, and whatever came last covered the level.
//
// The planes, HTILE, format, slice and programmed size name the surface; the pass's extent does not.
// So a pass that opens it at one extent takes over what was last drawn into it at another. Pixel (x, y) means the
// same texel in both: the surface has one pitch, whichever part of it a pass covers.
//
// Included by render_runner.h after the cache it reads; not a header to include on its own.
#pragma once

inline bool same_ds_surface(const PersistentDsKey& a, const PersistentDsKey& b) {
    return a.dr == b.dr && a.dw == b.dw && a.sr == b.sr && a.sw == b.sw && a.htile == b.htile &&
           a.fmt == b.fmt && a.slice == b.slice;
}

// What a pass attaching `key` takes over from the surface's image of another extent.
struct PersistentDsCarry {
    const PersistentDsImage* from = nullptr;
    uint32_t width = 0, height = 0;   // the part both images have
    bool depth = false, stencil = false;
    explicit operator bool() const { return depth || stencil; }
};

// The newest image of this surface decides, plane by plane; an older one has nothing to add.
// `size_xy` is DB_DEPTH_SIZE_XY of the pass. Two different sizes at one address are two surfaces;
// 0 says nothing.
inline PersistentDsCarry find_persistent_ds_carry(const PersistentDsKey& key, uint32_t size_xy) {
    PersistentDsCarry carry;
    const auto& cache = persistent_ds_cache();
    const auto own = cache.find(key);
    const uint64_t own_depth = own == cache.end() ? 0 : own->second.last_depth_write;
    const uint64_t own_stencil = own == cache.end() ? 0 : own->second.last_stencil_write;
    uint64_t newest = 0;
    for (const auto& [other, image] : cache) {
        if (other == key || !same_ds_surface(other, key)) continue;
        if (!image.image || !image.layout_initialized) continue;
        if (size_xy && image.programmed_size_xy && size_xy != image.programmed_size_xy) continue;
        const bool depth = image.depth_valid && image.last_depth_write > own_depth;
        const bool stencil = image.stencil_valid && image.last_stencil_write > own_stencil;
        const uint64_t age =
            std::max(depth ? image.last_depth_write : 0, stencil ? image.last_stencil_write : 0);
        if (age <= newest) continue;
        newest = age;
        carry = {.from = &image,
                 .width = std::min(other.w, key.w),
                 .height = std::min(other.h, key.h),
                 .depth = depth,
                 .stencil = stencil};
    }
    return carry;
}

// Both images rest in DEPTH_STENCIL_ATTACHMENT_OPTIMAL between passes, and are left there. What the
// other image does not cover gets the value a new attachment would have been cleared to.
inline void record_persistent_ds_carry(VkCommandBuffer cmd, const PersistentDsCarry& carry,
                                       VkImage to, bool to_initialized, bool to_depth_valid,
                                       bool to_stencil_valid, VkImageAspectFlags aspects,
                                       VkClearDepthStencilValue clear) {
    constexpr VkAccessFlags kAttachment =
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkPipelineStageFlags kTests =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    const auto barrier = [&](VkImage image, VkImageLayout before, VkImageLayout after,
                             VkAccessFlags source, VkAccessFlags destination) {
        VkImageMemoryBarrier change{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        change.oldLayout = before;
        change.newLayout = after;
        change.srcAccessMask = source;
        change.dstAccessMask = destination;
        change.srcQueueFamilyIndex = change.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        change.image = image;
        change.subresourceRange = {aspects, 0, 1, 0, 1};
        return change;
    };
    constexpr VkImageLayout kRest = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    constexpr VkImageLayout kSource = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    constexpr VkImageLayout kDestination = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    const std::array before{
        barrier(carry.from->image, kRest, kSource, kAttachment, VK_ACCESS_TRANSFER_READ_BIT),
        barrier(to, to_initialized ? kRest : VK_IMAGE_LAYOUT_UNDEFINED, kDestination, kAttachment,
                VK_ACCESS_TRANSFER_WRITE_BIT)};
    vkCmdPipelineBarrier(cmd, kTests, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                         static_cast<uint32_t>(before.size()), before.data());

    const VkImageAspectFlags carried = (carry.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0u) |
                                       (carry.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u);
    const VkImageAspectFlags unset = (to_depth_valid ? 0u : VK_IMAGE_ASPECT_DEPTH_BIT) |
                                     (to_stencil_valid ? 0u : VK_IMAGE_ASPECT_STENCIL_BIT);
    if (const VkImageAspectFlags first = carried & unset & aspects) {
        const VkImageSubresourceRange range{first, 0, 1, 0, 1};
        vkCmdClearDepthStencilImage(cmd, to, kDestination, &clear, 1, &range);
        VkMemoryBarrier cleared{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        cleared.srcAccessMask = cleared.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             1, &cleared, 0, nullptr, 0, nullptr);
    }
    VkImageCopy region{};
    region.srcSubresource = region.dstSubresource = {carried & aspects, 0, 0, 1};
    region.extent = {carry.width, carry.height, 1};
    vkCmdCopyImage(cmd, carry.from->image, kSource, to, kDestination, 1, &region);

    const std::array after{
        barrier(carry.from->image, kSource, kRest, VK_ACCESS_TRANSFER_READ_BIT, kAttachment),
        barrier(to, kDestination, kRest, VK_ACCESS_TRANSFER_WRITE_BIT, kAttachment)};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kTests, 0, 0, nullptr, 0, nullptr,
                         static_cast<uint32_t>(after.size()), after.data());
}

struct PersistentDsExtent {
    uint32_t width = 0, height = 0;
    explicit operator bool() const { return width && height; }
};

// The extent of the surface a depth-only pass draws into, as far as anything has shown it. The pass
// has only its viewport to go by (`viewport.w` x `viewport.h`), and may draw into part of a surface:
// one cascade of a shadow atlas, or a frame under dynamic resolution.
//
// A descriptor that reads the surface states its extent, so the smallest one the viewport fits in
// decides. Failing that it is an extent the surface is already kept at that contains `guess`, the
// extent the pass would take on its own. Super Meat Boy 3D's 4096x2048 shadow atlas had been kept at
// 4096x2160, half of it the size of an unrelated colour target, and its readers found nothing.
inline PersistentDsExtent known_persistent_ds_extent(const PersistentDsKey& viewport,
                                                     PersistentDsExtent guess) {
    PersistentDsExtent read, kept;
    uint64_t newest = 0;
    for (const auto& [key, image] : persistent_ds_cache()) {
        // The host format follows from what the passes use; the caller has not decided it yet.
        PersistentDsKey asked = viewport;
        asked.fmt = key.fmt;
        if (!same_ds_surface(key, asked) || !image.image) continue;
        for (const auto& [width, height] : image.read_extents) {
            if (width < viewport.w || height < viewport.h) continue;
            if (!read || uint64_t{width} * height < uint64_t{read.width} * read.height)
                read = {width, height};
        }
        if (key.w < guess.width || key.h < guess.height) continue;
        const uint64_t age = std::max(image.last_depth_write, image.last_stencil_write);
        if (kept && age <= newest) continue;
        newest = age;
        kept = {key.w, key.h};
    }
    return read ? read : kept;
}
