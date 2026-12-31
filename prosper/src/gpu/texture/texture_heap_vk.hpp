// The Vulkan side of texture heaps (gpu/resources/texture_heap.hpp): every image a heap element names,
// one descriptor set that holds them all for the whole run, and the buffer of slot numbers.
//
// A slot keeps its image until no work can read it. An element that changes gets a new slot, and the
// slot number changes on the queue, in order with the draws; so a draw submitted earlier still reads the
// old image, and the set never has to be written while in use. Used from one thread at a time.
#pragma once
#include "gpu/diagnostics/gpu_memory_budget_vk.hpp"
#include "gpu/memory/memory_type_select.hpp"
#include "gpu/resources/texture_heap.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace prosper::gpu {

// One texture as it goes to the card: per level the layers, tightly packed.
struct TextureHeapImage {
    ::VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    uint32_t width = 1, height = 1, layers = 1, levels = 1;
    VkComponentMapping components{};
    const uint8_t* texels = nullptr;
    size_t bytes = 0;
    uint32_t block = 1;   // 4 for a block-compressed format
    uint32_t element_bytes = 4;   // of a texel or a block
};

class TextureHeapStore {
public:
    using Submit = VkResult (*)(VkQueue, const VkSubmitInfo&, VkFence);

    static bool supported(const VkPhysicalDeviceDescriptorIndexingFeatures& has) {
        return has.runtimeDescriptorArray && has.shaderSampledImageArrayNonUniformIndexing &&
               has.descriptorBindingPartiallyBound &&
               has.descriptorBindingSampledImageUpdateAfterBind &&
               has.descriptorBindingUpdateUnusedWhilePending;
    }
    static void request(VkPhysicalDeviceDescriptorIndexingFeatures& want) {
        want.runtimeDescriptorArray = VK_TRUE;
        want.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        want.descriptorBindingPartiallyBound = VK_TRUE;
        want.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
        want.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
    }

    TextureHeapStore() = default;
    TextureHeapStore(const TextureHeapStore&) = delete;
    TextureHeapStore& operator=(const TextureHeapStore&) = delete;

    bool init(VkPhysicalDevice physical, VkDevice device, VkQueue queue, uint32_t family,
              Submit submit) {
        physical_ = physical;
        vkGetPhysicalDeviceMemoryProperties(physical, &memory_types_);
        device_ = device;
        queue_ = queue;
        submit_ = submit;
        ready_ = has_room_for_the_set() && make_set() && make_commands(family) && make_nothing();
        return ready_;
    }
    bool ready() const { return ready_; }

    VkDescriptorSetLayout layout() const { return layout_; }
    VkDescriptorSetLayout empty_layout() const { return empty_layout_; }
    VkDescriptorSet set() const { return set_; }
    // The image of zeros that slot 0 of the plain textures holds.
    VkImageView nothing() const { return slots_.front().images.front().view; }

    // The slot that now holds `image`, or 0 when there is no room: 0 reads as zero.
    uint32_t add(TextureHeapShape shape, const TextureHeapImage& image) {
        Slots& slots = slots_of(shape);
        if (slots.free.empty() && slots.next >= slots.count)
            return refuse(kNoSlots.at(static_cast<uint32_t>(shape)));
        Held held;
        if (!make_image(shape, image, held)) return 0;
        uint32_t slot = 0;
        if (slots.free.empty()) {
            slot = slots.next++;
            slots.images.resize(slots.next);
        } else {
            slot = slots.free.back();
            slots.free.pop_back();
        }
        slots.images[slot] = held;
        const VkDescriptorImageInfo info{VK_NULL_HANDLE, held.view,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = set_;
        write.dstBinding = texture_heap_images_binding(shape);
        write.dstArrayElement = slot;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        write.pImageInfo = &info;
        vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
        return slot;
    }
    // Nothing will read `slot` once the entries that name it have changed.
    void remove(TextureHeapShape shape, uint32_t slot) {
        if (slot) pending_.retired.emplace_back(shape, slot);
    }
    // Lets entry `entry` of the slot buffer name `slot`.
    void point(uint32_t entry, uint32_t slot) { entries_[entry] = slot; }

    // Whether a compute program has read entry `entry` since `forget_read`. Known once the GPU is done
    // with the dispatch and has passed the `bind_texture_heap` of a later one.
    bool was_read(uint32_t entry) const {
        return std::atomic_ref(reads_[entry]).load(std::memory_order_relaxed) != 0;
    }
    void forget_read(uint32_t entry) {
        std::atomic_ref(reads_[entry]).store(0, std::memory_order_relaxed);
    }

    // Puts everything since the last call on the queue, before the draws that follow.
    bool flush() {
        collect();
        if (uploads_.empty() && entries_.empty() && pending_.retired.empty()) return true;
        if (!begin_batch()) return false;
        record_images();
        record_entries();
        if (vkEndCommandBuffer(pending_.commands) != VK_SUCCESS) return false;
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount = 1;
        info.pCommandBuffers = &pending_.commands;
        if (submit_(queue_, info, pending_.fence) != VK_SUCCESS) return false;
        running_.push_back(std::move(pending_));
        pending_ = {};
        return true;
    }

    uint64_t image_bytes() const { return image_bytes_; }
    uint64_t uploaded_bytes() const { return uploaded_bytes_; }
    uint64_t refused() const { return refused_; }

private:
    static constexpr VkDeviceSize kBlock = VkDeviceSize{64} << 20;
    static constexpr VkDeviceSize kStaging = VkDeviceSize{16} << 20;
    static constexpr uint64_t kMostImageBytes = uint64_t{3} << 30;
    static constexpr size_t kIdleStaging = 4;

    struct Place {
        size_t block = 0;
        VkDeviceSize at = 0, bytes = 0;
    };
    struct Held {
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        Place place;
    };
    struct Slots {
        uint32_t count = 0, next = 0;
        std::vector<uint32_t> free;
        std::vector<Held> images;
    };
    struct MemoryBlock {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint32_t type = 0;
        std::map<VkDeviceSize, VkDeviceSize> free;   // begin -> end
    };
    struct Staging {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* mapped = nullptr;
        VkDeviceSize size = 0, used = 0;
    };
    struct Batch {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        std::vector<Staging> staging;
        std::vector<std::pair<TextureHeapShape, uint32_t>> retired;
    };
    struct Upload {
        VkImage image = VK_NULL_HANDLE;
        VkBuffer source = VK_NULL_HANDLE;
        uint32_t layers = 1;
        std::vector<VkBufferImageCopy> levels;
    };

    Slots& slots_of(TextureHeapShape shape) { return slots_.at(static_cast<uint32_t>(shape)); }

    uint32_t refuse(const char* what) {
        if (!refused_++)
            std::fprintf(stderr,
                         "[texture-heap] no %s for another texture (%llu MiB held); it reads as "
                         "zero, and so do later ones\n",
                         what, static_cast<unsigned long long>(image_bytes_ >> 20));
        return 0;
    }

    static constexpr std::array<const char*, kTextureHeapShapes> kNoSlots{
        "plane slots", "array slots", "cube slots"};
    // A slot costs one descriptor. Onimusha's materials need more than 1024 arrays.
    static constexpr std::array<uint32_t, kTextureHeapShapes> kSlotCounts{32768, 16384, 4096};

    bool has_room_for_the_set() const {
        VkPhysicalDeviceDescriptorIndexingProperties limits{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        properties.pNext = &limits;
        vkGetPhysicalDeviceProperties2(physical_, &properties);
        uint32_t images = 256;   // room for the draw's own
        for (const uint32_t count : kSlotCounts) images += count;
        return limits.maxPerStageDescriptorUpdateAfterBindSampledImages >= images &&
               limits.maxDescriptorSetUpdateAfterBindSampledImages >= images &&
               limits.maxPerStageUpdateAfterBindResources >= images &&
               properties.properties.limits.maxBoundDescriptorSets > kTextureHeapDescriptorSet;
    }

    bool make_set() {
        static_assert(kTextureHeapReadsBinding == 1 + kTextureHeapShapes);
        std::array<VkDescriptorSetLayoutBinding, 2 + kTextureHeapShapes> bindings{};
        std::array<VkDescriptorBindingFlags, 2 + kTextureHeapShapes> flags{};
        for (const uint32_t words : {kTextureHeapSlotsBinding, kTextureHeapReadsBinding}) {
            bindings[words].binding = words;
            bindings[words].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[words].descriptorCount = 1;
        }
        uint32_t images = 0;
        for (uint32_t shape = 0; shape < kTextureHeapShapes; ++shape) {
            slots_[shape].count = kSlotCounts[shape];
            VkDescriptorSetLayoutBinding& binding = bindings[1 + shape];
            binding.binding = texture_heap_images_binding(static_cast<TextureHeapShape>(shape));
            binding.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            binding.descriptorCount = kSlotCounts[shape];
            flags[1 + shape] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                               VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                               VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
            images += kSlotCounts[shape];
        }
        for (VkDescriptorSetLayoutBinding& binding : bindings)
            binding.stageFlags = VK_SHADER_STAGE_ALL;
        VkDescriptorSetLayoutBindingFlagsCreateInfo binding_flags{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        binding_flags.bindingCount = static_cast<uint32_t>(flags.size());
        binding_flags.pBindingFlags = flags.data();
        VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        const VkDescriptorSetLayoutCreateInfo empty = layout;
        layout.pNext = &binding_flags;
        layout.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
        layout.bindingCount = static_cast<uint32_t>(bindings.size());
        layout.pBindings = bindings.data();
        const std::array<VkDescriptorPoolSize, 2> sizes{
            VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
            VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, images}};
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        pool.maxSets = 1;
        pool.poolSizeCount = static_cast<uint32_t>(sizes.size());
        pool.pPoolSizes = sizes.data();
        if (vkCreateDescriptorSetLayout(device_, &layout, nullptr, &layout_) != VK_SUCCESS ||
            vkCreateDescriptorSetLayout(device_, &empty, nullptr, &empty_layout_) != VK_SUCCESS ||
            vkCreateDescriptorPool(device_, &pool, nullptr, &pool_) != VK_SUCCESS)
            return false;
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = pool_;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &layout_;
        return vkAllocateDescriptorSets(device_, &allocate, &set_) == VK_SUCCESS;
    }

    bool make_commands(uint32_t family) {
        VkCommandPoolCreateInfo info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        info.queueFamilyIndex = family;
        return vkCreateCommandPool(device_, &info, nullptr, &commands_) == VK_SUCCESS;
    }

    // Slot 0 of every shape, and the slot buffer, all of whose entries name slot 0.
    bool make_nothing() {
        constexpr VkDeviceSize bytes = VkDeviceSize{kTextureHeapSlotEntries} * sizeof(uint32_t);
        if (!make_buffer(bytes,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, slot_buffer_, slot_memory_))
            return false;
        void* mapped = nullptr;
        if (!make_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT, reads_buffer_, reads_memory_) ||
            vkMapMemory(device_, reads_memory_, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
            return false;
        reads_ = static_cast<uint32_t*>(mapped);
        std::memset(reads_, 0, bytes);
        for (const auto& [binding, buffer] : {std::pair{kTextureHeapSlotsBinding, slot_buffer_},
                                              std::pair{kTextureHeapReadsBinding, reads_buffer_}}) {
            const VkDescriptorBufferInfo info{buffer, 0, bytes};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = set_;
            write.dstBinding = binding;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &info;
            vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
        }
        static constexpr std::array<uint8_t, 24> zeros{};
        for (uint32_t shape = 0; shape < kTextureHeapShapes; ++shape) {
            const uint32_t layers = shape == static_cast<uint32_t>(TextureHeapShape::Cube) ? 6 : 1;
            slots_[shape].next = 0;
            (void)add(static_cast<TextureHeapShape>(shape),
                      {.layers = layers, .texels = zeros.data(), .bytes = size_t{4} * layers});
            if (slots_[shape].images.empty()) return false;
        }
        clear_entries_ = true;
        return true;
    }

    bool make_buffer(VkDeviceSize bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags required,
                     VkMemoryPropertyFlags preferred, VkBuffer& buffer, VkDeviceMemory& memory) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = bytes;
        info.usage = usage;
        if (vkCreateBuffer(device_, &info, nullptr, &buffer) != VK_SUCCESS) return false;
        VkMemoryRequirements needs{};
        vkGetBufferMemoryRequirements(device_, buffer, &needs);
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocate.allocationSize = needs.size;
        allocate.memoryTypeIndex =
            select_memory_type(memory_types_, needs.memoryTypeBits, required, preferred);
        if (allocate.memoryTypeIndex != UINT32_MAX &&
            allocate_device_memory(device_, &allocate, &memory) == VK_SUCCESS &&
            vkBindBufferMemory(device_, buffer, memory, 0) == VK_SUCCESS)
            return true;
        if (memory) free_device_memory(device_, memory);
        vkDestroyBuffer(device_, buffer, nullptr);
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        return false;
    }

    std::optional<Place> take(const VkMemoryRequirements& needs) {
        const uint32_t type = select_memory_type(memory_types_, needs.memoryTypeBits, 0,
                                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (type == UINT32_MAX) return std::nullopt;
        for (size_t b = 0; b < blocks_.size(); ++b) {
            if (blocks_[b].type != type) continue;
            if (const auto place = take_from(b, needs)) return place;
        }
        MemoryBlock block;
        block.type = type;
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocate.allocationSize = std::max(kBlock, needs.size);
        allocate.memoryTypeIndex = type;
        if (allocate_device_memory(device_, &allocate, &block.memory) != VK_SUCCESS)
            return std::nullopt;
        block.free.emplace(0, allocate.allocationSize);
        blocks_.push_back(std::move(block));
        return take_from(blocks_.size() - 1, needs);
    }

    std::optional<Place> take_from(size_t index, const VkMemoryRequirements& needs) {
        auto& free = blocks_[index].free;
        for (auto range = free.begin(); range != free.end(); ++range) {
            const auto [begin, end] = *range;
            const VkDeviceSize at =
                (begin + needs.alignment - 1) / needs.alignment * needs.alignment;
            if (at + needs.size > end) continue;
            free.erase(range);
            if (at > begin) free.emplace(begin, at);
            if (at + needs.size < end) free.emplace(at + needs.size, end);
            return Place{index, at, needs.size};
        }
        return std::nullopt;
    }

    void give_back(const Place& place) {
        auto& free = blocks_[place.block].free;
        VkDeviceSize begin = place.at, end = place.at + place.bytes;
        auto next = free.lower_bound(begin);
        if (next != free.begin())
            if (const auto before = std::prev(next); before->second == begin) {
                begin = before->first;
                free.erase(before);
            }
        if (next != free.end() && next->first == end) {
            end = next->second;
            free.erase(next);
        }
        free.emplace(begin, end);
    }

    bool make_image(TextureHeapShape shape, const TextureHeapImage& in, Held& out) {
        const uint32_t levels = std::min(
            in.levels, static_cast<uint32_t>(std::bit_width(std::max(in.width, in.height))));
        VkImageCreateInfo info{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                               .samples = VK_SAMPLE_COUNT_1_BIT};
        if (shape == TextureHeapShape::Cube) info.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = in.format;
        info.extent = {in.width, in.height, 1};
        info.mipLevels = levels;
        info.arrayLayers = in.layers;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        Upload upload;
        upload.layers = in.layers;
        VkDeviceSize at = 0;
        for (uint32_t level = 0; level < levels; ++level) {
            const uint32_t width = std::max(in.width >> level, 1u);
            const uint32_t height = std::max(in.height >> level, 1u);
            VkBufferImageCopy copy{};
            copy.bufferOffset = at;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, in.layers};
            copy.imageExtent = {width, height, 1};
            upload.levels.push_back(copy);
            at += VkDeviceSize{(width + in.block - 1) / in.block} *
                  ((height + in.block - 1) / in.block) * in.element_bytes * in.layers;
        }
        if (at > in.bytes) return false;   // the texels are not what the description says
        if (vkCreateImage(device_, &info, nullptr, &out.image) != VK_SUCCESS) return false;
        VkMemoryRequirements needs{};
        vkGetImageMemoryRequirements(device_, out.image, &needs);
        const bool room = image_bytes_ + needs.size <= kMostImageBytes;
        const auto place = room ? take(needs) : std::nullopt;
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = out.image;
        view.viewType = shape == TextureHeapShape::Cube     ? VK_IMAGE_VIEW_TYPE_CUBE
                        : shape == TextureHeapShape::Planes ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                            : VK_IMAGE_VIEW_TYPE_2D;
        view.format = in.format;
        view.components = in.components;
        view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, in.layers};
        if (!place ||
            vkBindImageMemory(device_, out.image, blocks_[place->block].memory, place->at) !=
                VK_SUCCESS ||
            vkCreateImageView(device_, &view, nullptr, &out.view) != VK_SUCCESS ||
            !stage(in.texels, at, upload)) {
            if (out.view) vkDestroyImageView(device_, out.view, nullptr);
            vkDestroyImage(device_, out.image, nullptr);
            if (place) give_back(*place);
            out = {};
            (void)refuse("memory");
            return false;
        }
        out.place = *place;
        image_bytes_ += needs.size;
        uploaded_bytes_ += at;
        upload.image = out.image;
        uploads_.push_back(std::move(upload));
        return true;
    }

    bool stage(const uint8_t* texels, VkDeviceSize bytes, Upload& upload) {
        constexpr VkDeviceSize kAlign = 16;   // the largest block
        const auto fits = [&](const Staging& s) { return s.used + bytes <= s.size; };
        if (pending_.staging.empty() || !fits(pending_.staging.back())) {
            const auto idle = std::ranges::find_if(idle_staging_, fits);
            Staging made;
            if (idle != idle_staging_.end()) {
                made = *idle;
                idle_staging_.erase(idle);
            } else {
                made.size = std::max(kStaging, bytes);
                if (!make_buffer(made.size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 0, made.buffer, made.memory))
                    return false;
                void* mapped = nullptr;
                if (vkMapMemory(device_, made.memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
                    destroy(made);
                    return false;
                }
                made.mapped = static_cast<uint8_t*>(mapped);
            }
            pending_.staging.push_back(made);
        }
        Staging& staging = pending_.staging.back();
        std::memcpy(staging.mapped + staging.used, texels, bytes);
        for (VkBufferImageCopy& copy : upload.levels) copy.bufferOffset += staging.used;
        staging.used =
            std::min(staging.size, (staging.used + bytes + kAlign - 1) / kAlign * kAlign);
        upload.source = staging.buffer;
        return true;
    }

    void destroy(const Staging& staging) {
        vkDestroyBuffer(device_, staging.buffer, nullptr);
        free_device_memory(device_, staging.memory);
    }

    // Takes back what finished batches used.
    void collect() {
        while (!running_.empty() &&
               vkGetFenceStatus(device_, running_.front().fence) == VK_SUCCESS) {
            Batch& done = running_.front();
            for (const auto& [shape, slot] : done.retired) {
                Slots& slots = slots_of(shape);
                Held& held = slots.images[slot];
                vkDestroyImageView(device_, held.view, nullptr);
                vkDestroyImage(device_, held.image, nullptr);
                give_back(held.place);
                image_bytes_ -= held.place.bytes;
                held = {};
                slots.free.push_back(slot);
            }
            for (Staging& staging : done.staging) {
                staging.used = 0;
                if (idle_staging_.size() < kIdleStaging && staging.size == kStaging)
                    idle_staging_.push_back(staging);
                else
                    destroy(staging);
            }
            idle_batches_.push_back({.commands = done.commands, .fence = done.fence});
            running_.pop_front();
        }
    }

    bool begin_batch() {
        if (!pending_.commands && !idle_batches_.empty()) {
            pending_.commands = idle_batches_.back().commands;
            pending_.fence = idle_batches_.back().fence;
            idle_batches_.pop_back();
            vkResetFences(device_, 1, &pending_.fence);
        }
        if (!pending_.commands) {
            VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            allocate.commandPool = commands_;
            allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocate.commandBufferCount = 1;
            const VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            if (vkAllocateCommandBuffers(device_, &allocate, &pending_.commands) != VK_SUCCESS ||
                vkCreateFence(device_, &fence, nullptr, &pending_.fence) != VK_SUCCESS)
                return false;
        }
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        return vkBeginCommandBuffer(pending_.commands, &begin) == VK_SUCCESS;
    }

    void record_images() {
        std::vector<VkImageMemoryBarrier> barriers;
        barriers.reserve(uploads_.size());
        for (const Upload& upload : uploads_) {
            VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = upload.image;
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                        static_cast<uint32_t>(upload.levels.size()), 0,
                                        upload.layers};
            barriers.push_back(barrier);
        }
        if (barriers.empty()) return;
        // An image may lie where a retired one was read, so the wait is for all earlier work.
        barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, barriers);
        for (const Upload& upload : uploads_)
            vkCmdCopyBufferToImage(pending_.commands, upload.source, upload.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   static_cast<uint32_t>(upload.levels.size()),
                                   upload.levels.data());
        for (VkImageMemoryBarrier& to_read : barriers) {
            to_read.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            to_read.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_read.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, barriers);
        uploads_.clear();
    }

    void barrier(VkPipelineStageFlags from, VkPipelineStageFlags to,
                 const std::vector<VkImageMemoryBarrier>& images) {
        vkCmdPipelineBarrier(pending_.commands, from, to, 0, 0, nullptr, 0, nullptr,
                             static_cast<uint32_t>(images.size()), images.data());
    }
    void entries_barrier(VkPipelineStageFlags from, VkAccessFlags written, VkPipelineStageFlags to,
                         VkAccessFlags read) {
        VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        barrier.srcAccessMask = written;
        barrier.dstAccessMask = read;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = slot_buffer_;
        barrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(pending_.commands, from, to, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    }

    void record_entries() {
        if (entries_.empty() && !clear_entries_) return;
        constexpr VkPipelineStageFlags kReaders = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        entries_barrier(kReaders, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        if (clear_entries_) {
            vkCmdFillBuffer(pending_.commands, slot_buffer_, 0, VK_WHOLE_SIZE, 0);
            entries_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            clear_entries_ = false;
        }
        constexpr size_t kMostWords = 65536 / sizeof(uint32_t);   // of one vkCmdUpdateBuffer
        std::vector<uint32_t> run;
        uint32_t first = 0;
        const auto write = [&] {
            if (!run.empty())
                vkCmdUpdateBuffer(pending_.commands, slot_buffer_,
                                  VkDeviceSize{first} * sizeof(uint32_t),
                                  run.size() * sizeof(uint32_t), run.data());
            run.clear();
        };
        for (const auto& [entry, slot] : entries_) {
            if (!run.empty() && (entry != first + run.size() || run.size() == kMostWords)) write();
            if (run.empty()) first = entry;
            run.push_back(slot);
        }
        write();
        entries_.clear();
        entries_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, kReaders,
                        VK_ACCESS_SHADER_READ_BIT);
    }

    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory_types_{};
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    Submit submit_ = nullptr;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE, empty_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    VkCommandPool commands_ = VK_NULL_HANDLE;
    VkBuffer slot_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory slot_memory_ = VK_NULL_HANDLE;
    VkBuffer reads_buffer_ = VK_NULL_HANDLE;   // kTextureHeapReadsBinding
    VkDeviceMemory reads_memory_ = VK_NULL_HANDLE;
    uint32_t* reads_ = nullptr;
    std::array<Slots, kTextureHeapShapes> slots_;
    std::vector<MemoryBlock> blocks_;
    std::vector<Upload> uploads_;
    std::map<uint32_t, uint32_t> entries_;
    Batch pending_;
    std::deque<Batch> running_;
    std::vector<Batch> idle_batches_;
    std::vector<Staging> idle_staging_;
    uint64_t image_bytes_ = 0, uploaded_bytes_ = 0, refused_ = 0;
    bool ready_ = false, clear_entries_ = false;
};

inline void bind_texture_heap(VkCommandBuffer commands, const TextureHeapStore& heap,
                              VkPipelineLayout layout,
                              VkPipelineBindPoint point = VK_PIPELINE_BIND_POINT_GRAPHICS) {
    const VkDescriptorSet set = heap.set();
    if (point == VK_PIPELINE_BIND_POINT_COMPUTE) {
        // Brings home which entries the dispatches before this one read.
        VkMemoryBarrier reads{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        reads.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        reads.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &reads, 0, nullptr, 0, nullptr);
    }
    vkCmdBindDescriptorSets(commands, point, layout, kTextureHeapDescriptorSet, 1, &set, 0,
                            nullptr);
}
}   // namespace prosper::gpu
