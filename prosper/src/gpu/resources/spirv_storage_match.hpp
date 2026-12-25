#pragma once
// #3204: does a compute binding's guest format match the SPIR-V storage-image format the recompiled
// module declares?
//
// Extracted from `execute_item`, where it was an unnamed `||` chain. The question it answers is
// narrow and load-bearing: when the module's declared storage format and the guest's declared data
// format agree NATIVELY, the backend can bind the guest image directly; when they do not, the
// binding falls to a repacking path. Getting it wrong in the permissive direction binds an image
// the shader will read with the wrong element type.
//
// The pairs are enumerated rather than derived because there is no general rule -- SPIR-V storage
// formats and Gen5 data formats are two independent vocabularies, and only these combinations have
// been confirmed to round-trip. A pair that is absent is not "unsupported"; it is "not yet
// established", and the difference matters when adding one.
#include "gpu/resources/shader_resources.hpp"

namespace prosper::gpu {

// The module-side half of the question, lifted out of the reflected descriptor so this stays a pure
// comparison of two vocabularies rather than a reach into frontend types.
struct SpirvStorageDeclaration {
    bool numeric_class_is_uint = false;   // the module declares a uint image
    bool numeric_class_is_float = false;  // ...or a float image
    bool atomic_access = false;           // atomics force the linear SSBO path, never a native bind
    uint32_t storage_image_format = 0;    // the SPIR-V Image Format operand
};

// A float storage image binds natively on the module's word alone: the float paths agree on element
// width by construction, so there is no format pair to enumerate.
inline bool spirv_native_float_storage(const SpirvStorageDeclaration& decl) {
    return decl.numeric_class_is_float;
}

// A uint storage image must additionally match the guest's format AND component count, because the
// uint vocabulary distinguishes widths the float one does not.
inline bool spirv_native_uint_storage(const SpirvStorageDeclaration& decl, DataFormat guest_format,
                                      uint32_t components) {
    // Atomics are served by a linear SSBO view, never a native storage image, so a native match
    // here would bind the wrong thing however well the formats agree.
    if (!decl.numeric_class_is_uint || decl.atomic_access) return false;
    const uint32_t format = native_uint_spirv_format(guest_format, components);
    return format && decl.storage_image_format == format;
}

}  // namespace prosper::gpu
