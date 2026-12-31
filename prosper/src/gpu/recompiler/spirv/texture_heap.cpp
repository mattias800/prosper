// The image a program picks from a texture heap (gpu/resources/texture_heap.hpp).
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/texture_table.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/resources/texture_heap.hpp"

namespace prosper::gpu {
namespace {
void bind(SpirvCompute& b, uint32_t variable, uint32_t binding) {
    b.put(b.deco, Op_Decorate, {variable, Dec_DescriptorSet, kTextureHeapDescriptorSet});
    b.put(b.deco, Op_Decorate, {variable, Dec_Binding, binding});
}
}   // namespace

// The buffer of slot numbers, one for all heaps.
void SpirvCompute::declare_texture_heap_slots() {
    if (texture_heap_slots) return;
    declare_nonuniform_indexing(Cap_SampledImageArrayNonUniformIndexing);
    const uint32_t words = id(), block = id(), pointer = id();
    put(types, Op_TypeRuntimeArray, {words, t_u32});
    put(deco, Op_Decorate, {words, Dec_ArrayStride, 4});
    put(types, Op_TypeStruct, {block, words});
    put(deco, Op_Decorate, {block, Dec_Block});
    put(deco, Op_MemberDecorate, {block, 0, Dec_Offset, 0});
    put(types, Op_TypePointer, {pointer, SC_StorageBuffer, block});
    texture_heap_slots = id();
    put(types, Op_Variable, {pointer, texture_heap_slots, SC_StorageBuffer});
    put(deco, Op_Decorate, {texture_heap_slots, Dec_NonWritable});
    bind(*this, texture_heap_slots, kTextureHeapSlotsBinding);
    if (is_compute && !is_fragment_packet() && !ngg_workgroup_shell && !ngg_one_lane) {
        texture_heap_reads = id();
        put(types, Op_Variable, {pointer, texture_heap_reads, SC_StorageBuffer});
        bind(*this, texture_heap_reads, kTextureHeapReadsBinding);
    }
    texture_heap_word_pointer = id();
    put(types, Op_TypePointer, {texture_heap_word_pointer, SC_StorageBuffer, t_u32});
}

// CONFIDENCE: HIGH -- the load that brought the T# in read it at first + element * stride. Beyond the
// guest's own bound that load returns zeros, which is no texture.
void SpirvCompute::choose_heap_texture(const ShaderResource& heap, const TextureTableShape& shape,
                                       uint32_t offset) {
    declare_texture_heap_slots();
    const uint32_t bytes = ibin(Op_ISub, offset, uconst(static_cast<uint32_t>(shape.first)));
    const uint32_t element = ibin(Op_UDiv, bytes, uconst(shape.stride));
    const uint32_t held = ucmp(Op_ULessThan, element, uconst(heap.heap_records));
    // Entry 0 belongs to no heap and always names the image of zeros.
    const uint32_t entry = sel(held, ibin(Op_IAdd, element, uconst(heap.heap_region)), uconst(0));
    const uint32_t pointer = id(), slot = id();
    put(code, Op_AccessChain,
        {texture_heap_word_pointer, pointer, texture_heap_slots, uconst(0), entry});
    put(code, Op_Load, {t_u32, slot, pointer});
    if (texture_heap_reads) {
        const uint32_t word = id();
        put(code, Op_AccessChain,
            {texture_heap_word_pointer, word, texture_heap_reads, uconst(0), entry});
        put(code, Op_Store, {word, uconst(1)});
    }
    put(deco, Op_Decorate, {slot, Dec_NonUniform});   // the waves of a draw differ
    texture_heap_choice[heap.binding] = slot;
    texture_heap_dims[heap.binding] = heap.img_dim;
}

bool SpirvCompute::declare_heap_texture(uint32_t binding, uint32_t dim, bool is_uint, bool arrayed,
                                        bool depth) {
    if (is_uint || depth || (arrayed && dim != Dim_2D)) return false;
    if (dim != Dim_2D && dim != Dim_Cube) return false;
    const TextureHeapShape shape = dim == Dim_Cube ? TextureHeapShape::Cube
                                   : arrayed       ? TextureHeapShape::Planes
                                                   : TextureHeapShape::Plane;
    // The slot counts in the images of the heap's own shape.
    if (texture_heap_shape(texture_heap_dims.at(binding)) != shape) return false;
    const uint32_t key = sampled_image_key(dim, is_uint, arrayed, depth);
    const uint32_t combined = sampled_image_type(dim, is_uint, arrayed, depth);
    if (tex_var.contains(binding)) return tex_binding_key[binding] == key;
    HeapImages& images = texture_heap_images[key];
    if (!images.array) {
        const uint32_t array_type = id(), pointer = id();
        put(types, Op_TypeRuntimeArray, {array_type, tex_img_type[key]});
        put(types, Op_TypePointer, {pointer, SC_UniformConstant, array_type});
        images.array = id();
        put(types, Op_Variable, {pointer, images.array, SC_UniformConstant});
        bind(*this, images.array, texture_heap_images_binding(shape));
        images.image_pointer = id();
        put(types, Op_TypePointer, {images.image_pointer, SC_UniformConstant, tex_img_type[key]});
    }
    if (!sampler_type) {
        sampler_type = id();
        put(types, Op_TypeSampler, {sampler_type});
    }
    const uint32_t pointer = id(), sampler = id();
    put(types, Op_TypePointer, {pointer, SC_UniformConstant, sampler_type});
    put(types, Op_Variable, {pointer, sampler, SC_UniformConstant});
    put(deco, Op_Decorate, {sampler, Dec_DescriptorSet, desc_set});
    put(deco, Op_Decorate, {sampler, Dec_Binding, binding});
    tex_var[binding] = sampler;
    tex_binding_simg[binding] = combined;
    tex_binding_img[binding] = tex_img_type[key];
    tex_binding_uint[binding] = is_uint;
    tex_binding_key[binding] = key;
    tex_binding_arrayed[binding] = arrayed;
    return true;
}

uint32_t SpirvCompute::load_sampled_image(uint32_t binding) {
    const uint32_t loaded = id();
    const auto choice = texture_heap_choice.find(binding);
    if (choice == texture_heap_choice.end()) {
        put(code, Op_Load, {tex_binding_simg[binding], loaded, tex_var[binding]});
        return loaded;
    }
    const HeapImages& images = texture_heap_images.at(tex_binding_key[binding]);
    const uint32_t pointer = id(), image = id(), sampler = id();
    put(code, Op_AccessChain, {images.image_pointer, pointer, images.array, choice->second});
    put(code, Op_Load, {tex_binding_img[binding], image, pointer});
    put(code, Op_Load, {sampler_type, sampler, tex_var[binding]});
    put(code, Op_SampledImage, {tex_binding_simg[binding], loaded, image, sampler});
    for (const uint32_t value : {pointer, image, loaded})
        put(deco, Op_Decorate, {value, Dec_NonUniform});
    nonuniform_images.insert(loaded);
    return loaded;
}

// CONFIDENCE: HIGH -- a null T# answers zero, where a comparison with a texel of zero may answer one.
uint32_t SpirvCompute::unless_no_heap_texture(uint32_t binding, uint32_t value) {
    const auto choice = texture_heap_choice.find(binding);
    if (choice == texture_heap_choice.end()) return value;
    return sel(ucmp(Op_INotEqual, choice->second, uconst(0)), value, uconst(0));
}

uint32_t SpirvCompute::image_of(uint32_t type, uint32_t sampled_image) {
    const uint32_t image = id();
    put(code, Op_Image, {type, image, sampled_image});
    if (nonuniform_images.contains(sampled_image)) put(deco, Op_Decorate, {image, Dec_NonUniform});
    return image;
}
}   // namespace prosper::gpu
