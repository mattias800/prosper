// test_shader_resources — fixes the resource-binding contract (shader_resources.hpp): format sizing
// and the recompiler/pipeline lookups both halves rely on. Pure (no Vulkan), runs in CI.
#include "gpu/resources/mip_chain_plan.hpp"
#include <gtest/gtest.h>
#include "gpu/texture/tile.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/bc_decode.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "shared/live/live_compute.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <tuple>
#include <vector>

using namespace prosper::gpu;

#define CHECK(c, m) EXPECT_TRUE(c) << (m)

static void emit(std::vector<uint32_t>& spv, uint16_t op, std::initializer_list<uint32_t> words) {
    spv.push_back((static_cast<uint32_t>(words.size() + 1) << 16) | op);
    spv.insert(spv.end(), words.begin(), words.end());
}

static void emit_string(std::vector<uint32_t>& spv, uint16_t op, const char* string) {
    std::vector<uint32_t> words;
    uint32_t packed = 0;
    uint32_t byte = 0;
    do {
        const uint8_t value = static_cast<uint8_t>(*string);
        packed |= static_cast<uint32_t>(value) << (byte * 8u);
        if (++byte == 4u) {
            words.push_back(packed);
            packed = 0;
            byte = 0;
        }
        if (!value) break;
        ++string;
    } while (true);
    if (byte) words.push_back(packed);
    spv.push_back((static_cast<uint32_t>(words.size() + 1u) << 16u) | op);
    spv.insert(spv.end(), words.begin(), words.end());
}

static std::vector<uint32_t> tail_marker_test_spirv(bool writable = false,
                                                    bool dynamic = false) {
    std::vector<uint32_t> s = {0x07230203u, 0x00010000u, 0, 32, 0};
    emit(s, 15, {5, 20, 0x6e69616d, 0});                    // OpEntryPoint Compute %20 "main"
    emit_string(s, 330, "Prosper.StorageBufferZeroPad=0,9,2,4,u16");
    emit(s, 21, {1, 32, 0});                               // %1 = u32
    emit(s, 29, {2, 1});                                   // %2 = runtime array u32
    emit(s, 30, {3, 2});                                   // %3 = struct {%2}
    emit(s, 32, {4, 12, 3});                               // %4 = StorageBuffer pointer to %3
    emit(s, 32, {5, 12, 1});                               // %5 = StorageBuffer pointer to u32
    emit(s, 43, {1, 6, 0});                                // %6 = 0
    emit(s, 59, {4, 8, 12});                               // %8 = buffer
    emit(s, 71, {2, 6, 4});                                // ArrayStride 4
    emit(s, 72, {3, 0, 35, 0});                            // member 0 Offset 0
    emit(s, 71, {8, 34, 0}); emit(s, 71, {8, 33, 9});     // set 0 binding 9
    emit(s, 65, {5, 9, 8, 6, dynamic ? 20u : 6u});        // %9 = &buffer[0][index]
    if (writable) emit(s, 62, {9, 6});                     // store %9
    else emit(s, 61, {1, 10, 9});                         // %10 = load %9
    return s;
}

static std::vector<uint32_t> descriptor_test_spirv() {
    // Minimal reflection fixture. Binding 9 is a used storage buffer whose u32 element 4 is loaded,
    // proving a 20-byte minimum. Binding 10 has a dead access chain but no load/store and must be ignored.
    std::vector<uint32_t> s = {0x07230203u, 0x00010000u, 0, 32, 0};
    emit(s, 15, {0, 20, 0x6e69616d, 0});                    // OpEntryPoint Vertex %20 "main"
    emit(s, 21, {1, 32, 0});                               // %1 = u32
    emit(s, 29, {2, 1});                                   // %2 = runtime array u32
    emit(s, 30, {3, 2});                                   // %3 = struct {%2}
    emit(s, 32, {4, 12, 3});                               // %4 = StorageBuffer pointer to %3
    emit(s, 32, {5, 12, 1});                               // %5 = StorageBuffer pointer to u32
    emit(s, 43, {1, 6, 0});                                // %6 = 0
    emit(s, 43, {1, 7, 4});                                // %7 = 4
    emit(s, 59, {4, 8, 12});                               // %8 = used buffer
    emit(s, 59, {4, 11, 12});                              // %11 = inactive declaration
    emit(s, 71, {2, 6, 4});                                // ArrayStride 4
    emit(s, 72, {3, 0, 35, 0});                            // member 0 Offset 0
    emit(s, 71, {8, 34, 0}); emit(s, 71, {8, 33, 9});     // set 0 binding 9
    emit(s, 71, {11, 34, 0}); emit(s, 71, {11, 33, 10});  // inactive set 0 binding 10
    emit(s, 65, {5, 9, 8, 6, 7});                         // %9 = &buffer[0][4]
    emit(s, 61, {1, 10, 9});                               // %10 = load %9
    emit(s, 65, {5, 12, 11, 6, 7});                        // %12 = dead &inactive[0][4]
    return s;
}

static void append_extended_import(std::vector<uint32_t>& s, uint32_t id, const char* name) {
    const size_t offset = s.size();
    emit_string(s, 11, name);
    s[offset] += 1u << 16;
    s.insert(s.begin() + offset + 1, id);
}

static void check_buffer_write_completeness() {
    // Like descriptor_test_spirv these are instruction-level reflection fixtures, not executable
    // modules. The direct read stays present in every arm: a missed indirect store otherwise makes
    // this SAME binding look read-only. No Vulkan/validator claim follows from parsing these words.
    const auto reflect = [](const std::vector<uint32_t>& s) {
        return validate_spirv_descriptor_interface(s, nullptr, 0, SpirvShaderStage::Vertex);
    };
    const auto base = descriptor_test_spirv();
    const auto plain = reflect(base);
    CHECK(plain.storage_buffer_writes_complete && plain.descriptors.size() == 1 &&
              plain.descriptors[0].readable && !plain.descriptors[0].writable,
          "direct buffer read has a complete negative-write proof");
    auto direct = base;
    emit(direct, 62, {9, 6});
    const auto direct_report = reflect(direct);
    CHECK(direct_report.storage_buffer_writes_complete &&
              direct_report.descriptors[0].readable && direct_report.descriptors[0].writable,
          "resolved buffer store retains completeness and marks the read binding writable");
    for (uint16_t alias_op : {uint16_t{83}, uint16_t{169}, uint16_t{245}, uint16_t{55}}) {
        auto indirect = base;
        if (alias_op == 83) emit(indirect, alias_op, {5, 30, 9});  // CopyObject
        if (alias_op == 169) {
            emit(indirect, 20, {28}); emit(indirect, 41, {28, 29});
            emit(indirect, alias_op, {5, 30, 29, 9, 9});         // Select
        }
        if (alias_op == 245) emit(indirect, alias_op, {5, 30, 9, 26, 9, 27}); // Phi
        if (alias_op == 55) emit(indirect, alias_op, {5, 30});  // FunctionParameter
        for (uint16_t write_op : {uint16_t{62}, uint16_t{63}, uint16_t{64},
                                  uint16_t{228}, uint16_t{234}, uint16_t{319}}) {
            auto modified = indirect;
            if (write_op == 62) emit(modified, write_op, {30, 6});
            if (write_op == 63) emit(modified, write_op, {30, 9});
            if (write_op == 64) emit(modified, write_op, {30, 9, 7});
            if (write_op == 228) emit(modified, write_op, {30, 6, 6, 6});
            if (write_op == 234) emit(modified, write_op, {1, 31, 30, 6, 6, 6});
            if (write_op == 319) emit(modified, write_op, {30, 6, 6});
            const auto result = reflect(modified);
            CHECK(result.descriptors.size() == 1 && result.descriptors[0].readable &&
                      !result.descriptors[0].writable && !result.storage_buffer_writes_complete,
                  "unresolved alias store/copy/atomic vetoes false read-only authority");
            CHECK(result.storage_image_writes_complete == plain.storage_image_writes_complete,
                  "buffer completeness refusal leaves existing image proof unchanged");
            CHECK(!reflect(modified).storage_buffer_writes_complete,
                  "cached exact-module reflection preserves incomplete buffer-write proof");
        }
    }
    for (uint16_t copy_op : {uint16_t{63}, uint16_t{64}}) {
        auto copied = base;
        if (copy_op == 63) emit(copied, copy_op, {9, 9});
        else emit(copied, copy_op, {9, 9, 7});
        const auto result = reflect(copied);
        CHECK(result.storage_buffer_writes_complete && result.descriptors[0].writable,
              "resolved memory-copy destination cannot remain read-only");
    }
    for (uint32_t storage : {3u, 4u, 6u, 7u}) {
        auto local = base;
        emit(local, 32, {28, storage, 1}); emit(local, 59, {28, 29, storage});
        emit(local, 62, {29, 6});
        const auto result = reflect(local);
        CHECK(result.storage_buffer_writes_complete && !result.descriptors[0].writable,
              "known output/workgroup/private/function store is not a descriptor write");
    }
    for (uint32_t operation : {38u, 35u, 51u, 82u}) {
        auto extended = base;
        append_extended_import(extended, 28, "GLSL.std.450");
        emit(extended, 12, {1, 29, 28, operation, 10, operation == 38u ? 6u : 9u});
        const auto result = reflect(extended);
        CHECK(result.storage_buffer_writes_complete == (operation != 82u) &&
                  result.descriptors[0].writable == (operation == 35u || operation == 51u),
              "known GLSL value op and Modf/Frexp output pointers have distinct write contracts");
        if (operation == 35u || operation == 51u) {
            extended = base;
            append_extended_import(extended, 28, "GLSL.std.450");
            emit(extended, 83, {5, 30, 9});
            emit(extended, 12, {1, 29, 28, operation, 10, 30});
            CHECK(!reflect(extended).storage_buffer_writes_complete,
                  "GLSL out parameter through unresolved pointer vetoes completeness");
        }
    }
    auto unknown = base;
    append_extended_import(unknown, 28, "Unknown.memory.effects");
    emit(unknown, 12, {1, 29, 28, 38, 10, 6});
    CHECK(!reflect(unknown).storage_buffer_writes_complete,
          "unknown extended import cannot supply a negative buffer-write proof");
    // prosper's own pixel programs vote over a quad, end a pixel and ask for helper lanes. None of
    // these reaches memory, so a large program that has one is still proved to write no buffer.
    for (const uint16_t harmless :
         {uint16_t{4416}, uint16_t{5110}, uint16_t{5111}, uint16_t{5380}, uint16_t{5381}}) {
        auto extended = base;
        if (harmless == 5110 || harmless == 5111)
            emit(extended, harmless, {28, 40, 41});
        else if (harmless == 5381)
            emit(extended, harmless, {28, 40});
        else
            emit(extended, harmless, {});
        CHECK(reflect(extended).storage_buffer_writes_complete,
              "an extension instruction without memory access keeps the negative-write proof");
        emit(extended, 62, {9, 6});
        CHECK(reflect(extended).descriptors[0].writable, "a real store beside it is still seen");
    }
    auto vendor = base;
    emit(vendor, 6035, {1, 29, 9, 6, 6, 6});
    CHECK(!reflect(vendor).storage_buffer_writes_complete,
          "unmodelled extended atomic operation vetoes completeness");
    auto truncated = base;
    emit(truncated, 62, {9});
    CHECK(!reflect(truncated).storage_buffer_writes_complete,
          "truncated write operands cannot establish completeness");
    CHECK(!reflect({}).storage_buffer_writes_complete,
          "invalid module starts with no negative-write authority");
}

// An ARRAY of eight storage-buffer descriptors at one binding (#2412 stage 4). Same shape as
// descriptor_test_spirv, with the variable's pointee wrapped in `OpTypeArray %Block %8` so the binding
// declares eight descriptors rather than one, and the access chain carrying the extra leading index that
// selects among them.
static std::vector<uint32_t> descriptor_array_test_spirv() {
    std::vector<uint32_t> s = {0x07230203u, 0x00010000u, 0, 32, 0};
    emit(s, 15, {0, 20, 0x6e69616d, 0});                    // OpEntryPoint Vertex %20 "main"
    emit(s, 21, {1, 32, 0});                                // %1 = u32
    emit(s, 29, {2, 1});                                    // %2 = runtime array u32 (the block's data)
    emit(s, 30, {3, 2});                                    // %3 = struct {%2}  -- the Block
    emit(s, 43, {1, 14, 8});                                // %14 = 8
    emit(s, 28, {15, 3, 14});                               // %15 = array of 8 x %3  <- descriptor array
    emit(s, 32, {4, 12, 15});                               // %4 = StorageBuffer pointer to the ARRAY
    emit(s, 32, {5, 12, 1});                                // %5 = StorageBuffer pointer to u32
    emit(s, 43, {1, 6, 0});                                 // %6 = 0
    emit(s, 43, {1, 7, 4});                                 // %7 = 4
    emit(s, 59, {4, 8, 12});                                // %8 = the array-of-descriptors variable
    emit(s, 71, {2, 6, 4});                                 // ArrayStride 4 on the block's data
    emit(s, 72, {3, 0, 35, 0});                             // member 0 Offset 0
    emit(s, 71, {8, 34, 0}); emit(s, 71, {8, 33, 9});       // set 0 binding 9
    emit(s, 65, {5, 9, 8, 6, 6, 7});                        // %9 = &buffer[0][0][4] -- extra leading index
    emit(s, 61, {1, 10, 9});                                // %10 = load %9
    return s;
}

// The same eight-descriptor array with its length as an `OpSpecConstant` instead of `OpConstant`, so the
// length id resolves to nothing in this pass and the arity is genuinely UNREADABLE (#2412). Valid SPIR-V;
// `OpSpecConstant` (50) is not among the opcodes reflection decodes into `constants`.
static std::vector<uint32_t> descriptor_array_specconst_test_spirv() {
    std::vector<uint32_t> s = {0x07230203u, 0x00010000u, 0, 32, 0};
    emit(s, 15, {0, 20, 0x6e69616d, 0});                    // OpEntryPoint Vertex %20 "main"
    emit(s, 21, {1, 32, 0});                                // %1 = u32
    emit(s, 29, {2, 1});                                    // %2 = runtime array u32 (the block's data)
    emit(s, 30, {3, 2});                                    // %3 = struct {%2}  -- the Block
    emit(s, 50, {1, 14, 8});                                // %14 = OpSpecConstant 8  <- NOT resolved
    emit(s, 28, {15, 3, 14});                               // %15 = array of %14 x %3
    emit(s, 32, {4, 12, 15});                               // %4 = StorageBuffer pointer to the ARRAY
    emit(s, 32, {5, 12, 1});                                // %5 = StorageBuffer pointer to u32
    emit(s, 43, {1, 6, 0});                                 // %6 = 0
    emit(s, 43, {1, 7, 4});                                 // %7 = 4
    emit(s, 59, {4, 8, 12});                                // %8 = the array-of-descriptors variable
    emit(s, 71, {2, 6, 4});                                 // ArrayStride 4 on the block's data
    emit(s, 72, {3, 0, 35, 0});                             // member 0 Offset 0
    emit(s, 71, {8, 34, 0}); emit(s, 71, {8, 33, 9});       // set 0 binding 9
    emit(s, 65, {5, 9, 8, 6, 6, 7});                        // %9 = &buffer[0][0][4]
    emit(s, 61, {1, 10, 9});                                // %10 = load %9
    return s;
}

static std::vector<uint32_t> atomic_descriptor_test_spirv() {
    std::vector<uint32_t> s = descriptor_test_spirv();
    // %12 points at binding 10. AtomicAnd is result-producing, so its pointer is operand 2 after
    // result type/result id. The descriptor is write-only and must still be reflected for binding.
    emit(s, 240, {1, 13, 12, 6, 6, 6});                    // %13 = atomicAnd %12
    return s;
}

static std::vector<uint32_t> image_test_spirv(bool sampled_float = true) {
    std::vector<uint32_t> s = {0x07230203u, 0x00010000u, 0, 16, 0};
    emit(s, 15, {4, 10, 0x6e69616d, 0});                    // OpEntryPoint Fragment %10 "main"
    if (sampled_float) emit(s, 22, {1, 32});                // %1 = f32
    else emit(s, 21, {1, 32, 0});                           // %1 = u32
    emit(s, 25, {2, 1, 1, 0, 0, 0, 1, 0});                // %2 = sampled 2D image
    emit(s, 27, {3, 2});                                   // %3 = sampled-image %2
    emit(s, 32, {4, 0, 3});                                // %4 = UniformConstant pointer
    emit(s, 59, {4, 5, 0});                                // %5 = image variable
    emit(s, 71, {5, 34, 1}); emit(s, 71, {5, 33, 4});      // set 1 binding 4
    emit(s, 61, {3, 6, 5});                                // %6 = load %5
    emit(s, 87, {1, 7, 6, 8});                             // %7 = OpImageSampleImplicitLod %6
    return s;
}

// A Dim- and stage-parameterised twin of image_test_spirv (#3588). Same binding and same shape; the
// two things it varies are exactly the two the validator's shape terms read -- OpTypeImage's Dim
// operand, and the entry point's execution model, since `SpirvDescriptorBinding::stage` is taken from
// OpEntryPoint rather than from the caller's expected-stage argument.
static std::vector<uint32_t> image_dim_test_spirv(uint32_t dim, bool compute,
                                                 uint32_t arrayed = 0u) {
    std::vector<uint32_t> s = {0x07230203u, 0x00010000u, 0, 16, 0};
    emit(s, 15, {compute ? 5u : 4u, 10, 0x6e69616d, 0});  // OpEntryPoint GLCompute/Fragment %10
    emit(s, 22, {1, 32});                                  // %1 = f32
    emit(s, 25, {2, 1, dim, 0, arrayed, 0, 1, 0});         // %2 = sampled image, given Dim/Arrayed
    emit(s, 27, {3, 2});                                   // %3 = sampled-image %2
    emit(s, 32, {4, 0, 3});                                // %4 = UniformConstant pointer
    emit(s, 59, {4, 5, 0});                                // %5 = image variable
    emit(s, 71, {5, 34, 1}); emit(s, 71, {5, 33, 4});      // set 1 binding 4
    emit(s, 61, {3, 6, 5});                                // %6 = load %5
    emit(s, 87, {1, 7, 6, 8});                             // %7 = OpImageSampleImplicitLod %6
    return s;
}

static std::vector<uint32_t> image_fetch_test_spirv(bool sampled_float = true) {
    std::vector<uint32_t> s = image_test_spirv(sampled_float);
    // Replace the terminal normalized sample with OpImageFetch. Reflection only needs the image
    // object's provenance and opcode class; the fixture is not submitted to a SPIR-V implementation.
    s[s.size() - 5] = (5u << 16) | 95u;
    return s;
}

static std::vector<uint32_t> image_sample_fetch_test_spirv() {
    std::vector<uint32_t> s = image_test_spirv();
    emit(s, 95, {1, 9, 6, 8});                             // %9 = OpImageFetch %6
    return s;
}

// Reflection-only fixture, like image_fetch_test_spirv above. The final arm reads
// a dynamic level and then level zero through the SAME descriptor: demand is a union.
static std::vector<uint32_t> image_fetch_lod_test_spirv(unsigned mode) {
    auto s = image_test_spirv();
    s.resize(s.size() - 5u);
    emit(s, 21, {11, 32, 0});              // uint
    emit(s, 43, {11, 12, 0});              // zero
    emit(s, 43, {11, 13, 1});              // one
    emit(s, 128, {11, 14, 12, 13});        // value not in the literal constant map
    emit(s, 100, {2, 9, 6});               // image extracted from sampled image
    emit(s, 95, {1, 7, 9, 8, 2, mode == 0u ? 12u : mode == 1u ? 13u : 14u});
    if (mode == 3u) emit(s, 95, {1, 10, 9, 8, 2, 12});
    return s;
}

// One OpImageSample*ExplicitLod with the given operand mask and level (12 is a literal zero, 14 no
// literal). %8 stands for the coordinate and the depth reference: reflection reads neither.
static std::vector<uint32_t> image_sample_lod_test_spirv(uint32_t opcode, uint32_t mask,
                                                         uint32_t lod) {
    auto s = image_test_spirv();
    s[3] = 32;
    s.resize(s.size() - 5u);
    emit(s, 21, {11, 32, 0});
    emit(s, 43, {11, 12, 0});
    emit(s, 43, {11, 13, 1});
    emit(s, 128, {11, 14, 12, 13});
    emit(s, 124, {11, 15, 12});   // the bits of zero
    emit(s, 124, {11, 16, 13});   // and of one
    if (opcode == 90u)
        emit(s, opcode, {1, 7, 6, 8, 8, mask, lod});
    else
        emit(s, opcode, {1, 7, 6, 8, mask, lod});
    return s;
}

// Two bindings separate exact origin tracking from its conservative fallback. The existing
// resolver follows OpImage, but not an image object's OpCopyObject/OpSelect aliases.
// lod_mode is 0=literal zero, 1=literal nonzero, 2=dynamic.
static std::vector<uint32_t> image_fetch_origin_test_spirv(unsigned mode, unsigned lod_mode) {
    auto s = image_test_spirv();
    s[3] = 32;
    emit(s, 59, {4, 16, 0});
    emit(s, 71, {16, 34, 1}); emit(s, 71, {16, 33, 5}); // second image: binding 5
    emit(s, 61, {3, 17, 16});
    emit(s, 87, {1, 18, 17, 8});                       // ordinary sample of binding 5
    emit(s, 21, {11, 32, 0}); emit(s, 43, {11, 12, 0}); emit(s, 43, {11, 13, 1});
    emit(s, 128, {11, 14, 12, 13});                      // nonliteral Lod
    emit(s, 100, {2, 19, 6});                          // exact image alias of binding 4
    uint32_t fetched = 19;
    if (mode == 1u) {
        emit(s, 83, {2, 20, 19});                      // unresolved OpCopyObject alias
        fetched = 20;
    } else if (mode == 2u) {
        emit(s, 100, {2, 21, 17});
        emit(s, 20, {22}); emit(s, 1, {22, 23});        // unknown bool (OpUndef)
        emit(s, 169, {2, 24, 23, 19, 21});              // unresolved mixed-origin OpSelect
        fetched = 24;
    }
    const uint32_t lod = lod_mode == 0u ? 12u : lod_mode == 1u ? 13u : 14u;
    emit(s, 95, {1, 25, fetched, 8, 2, lod});            // explicit Lod fetch
    emit(s, 87, {1, 26, 6, 8});                        // later sample cannot erase fetch
    return s;
}

static std::vector<uint32_t> image_sample_query_test_spirv() {
    std::vector<uint32_t> s = image_test_spirv();
    emit(s, 100, {2, 9, 6});                               // %9 = OpImage %6
    emit(s, 106, {1, 10, 9});                              // %10 = OpImageQueryLevels %9
    return s;
}

static std::vector<uint32_t> image_query_test_spirv() {
    std::vector<uint32_t> s = {0x07230203u, 0x00010000u, 0, 16, 0};
    emit(s, 15, {5, 12, 0x6e69616d, 0});                    // OpEntryPoint Compute %12 "main"
    emit(s, 21, {1, 32, 0});                               // %1 = u32
    emit(s, 25, {2, 1, 1, 0, 0, 0, 1, 0});                // %2 = sampled 2D image
    emit(s, 27, {3, 2});                                   // %3 = sampled-image %2
    emit(s, 32, {4, 0, 3});                                // %4 = UniformConstant pointer
    emit(s, 59, {4, 5, 0});                                // %5 = image variable
    emit(s, 71, {5, 34, 0}); emit(s, 71, {5, 33, 4});      // set 0 binding 4
    emit(s, 61, {3, 6, 5});                                // %6 = load sampled image
    emit(s, 100, {2, 7, 6});                               // %7 = OpImage %6
    emit(s, 106, {1, 8, 7});                               // %8 = OpImageQueryLevels %7
    emit(s, 103, {1, 9, 7, 10});                           // %9 = OpImageQuerySizeLod %7 %10
    return s;
}

static std::vector<uint32_t> storage_image_access_test_spirv(
    SpirvImageNumericClass numeric_class = SpirvImageNumericClass::Uint) {
    // Two storage-image descriptors: binding 5 is read, binding 6 is independently write-only.
    // This is the shape that permits the compute backend to skip seeding binding 6 even though the
    // shader has an OpImageRead for binding 5.
    std::vector<uint32_t> s = {0x07230203u, 0x00010000u, 0, 24, 0};
    emit(s, 15, {5, 20, 0x6e69616d, 0});                    // OpEntryPoint Compute %20 "main"
    if (numeric_class == SpirvImageNumericClass::Float)
        emit(s, 22, {1, 32});                              // %1 = f32
    else
        emit(s, 21, {1, 32,
                     numeric_class == SpirvImageNumericClass::Sint ? 1u : 0u}); // %1 = i32/u32
    emit(s, 25, {2, 1, 1, 0, 0, 0, 2, 0});                // %2 = storage 2D image
    emit(s, 32, {3, 0, 2});                                // %3 = UniformConstant pointer
    emit(s, 59, {3, 4, 0}); emit(s, 59, {3, 5, 0});        // %4 source, %5 destination
    emit(s, 71, {4, 34, 0}); emit(s, 71, {4, 33, 5});      // set 0 binding 5
    emit(s, 71, {5, 34, 0}); emit(s, 71, {5, 33, 6});      // set 0 binding 6
    emit(s, 61, {2, 6, 4}); emit(s, 61, {2, 7, 5});        // load image objects
    emit(s, 98, {8, 9, 6, 10});                            // %9 = OpImageRead %6
    emit(s, 99, {7, 10, 9});                               // OpImageWrite %7
    return s;
}

static std::vector<uint32_t> storage_image_atomic_test_spirv() {
    // R32_UINT storage image -> OpImageTexelPointer -> OpAtomicExchange. The image variable is an
    // operand of OpImageTexelPointer directly, so reflection must carry that provenance through the
    // returned Image-storage pointer to the atomic read/write.
    std::vector<uint32_t> s = {0x07230203u, 0x00010000u, 0, 24, 0};
    emit(s, 15, {4, 20, 0x6e69616d, 0});                    // OpEntryPoint Fragment %20 "main"
    emit(s, 21, {1, 32, 0});                               // %1 = u32
    emit(s, 23, {2, 1, 2});                                // %2 = uvec2
    emit(s, 25, {3, 1, 1, 0, 0, 0, 2, 33});               // %3 = storage 2D R32ui image
    emit(s, 32, {4, 0, 3});                                // %4 = UniformConstant pointer to image
    emit(s, 32, {5, 11, 1});                               // %5 = Image pointer to u32
    emit(s, 59, {4, 6, 0});                                // %6 = image variable
    emit(s, 71, {6, 34, 1}); emit(s, 71, {6, 33, 7});      // set 1 binding 7
    emit(s, 43, {1, 7, 0});                                // %7 = 0 (sample/value)
    emit(s, 60, {5, 8, 6, 9, 7});                          // %8 = OpImageTexelPointer %6
    emit(s, 229, {1, 10, 8, 7, 7, 7});                     // %10 = atomicExchange %8
    return s;
}

static bool has_issue(const DescriptorValidationReport& r, DescriptorIssueCode code) {
    for (const auto& issue : r.issues) if (issue.code == code) return true;
    return false;
}

static void set_descriptor_mode(const char* value) {
#ifdef _WIN32
    _putenv_s("PROSPER_DESCRIPTOR_VALIDATE", value);
#else
    setenv("PROSPER_DESCRIPTOR_VALIDATE", value, 1);
#endif
}

TEST(ShaderResources, Contract) {
    {
        // A metadata texture can be reused for an exact instruction-time T# match. Its paired
        // metadata sampler is not authoritative in that case: scalar code may have loaded or
        // patched a different S# before this exact MIMG use.
        ShaderResource texture{};
        texture.cls = ResourceClass::Texture;
        texture.fetch_pc = 0xFFFFFFFFu;
        const uint32_t sampler[4] = {
            (1u << 3) | (6u << 6) | (5u << 9) | (4u << 12) | (1u << 15),
            0x180u | (0xA40u << 12),
            0x3F00u | (1u << 20) | (2u << 22) | (3u << 26),
            2u << 30,
        };
        CHECK(attach_image_use(texture, 0x138u, sampler, false) && texture.fetch_pc == 0x138u &&
                  texture.addr_uvw[0] == 0u && texture.addr_uvw[1] == 1u &&
                  texture.addr_uvw[2] == 6u && texture.mag_filter == 1u &&
                  texture.min_filter == 1u && texture.mip_filter == 1u &&
                  texture.max_aniso_ratio == 5u && texture.depth_compare_func == 4u &&
                  texture.unnormalized == 1u && texture.min_lod == 1.5f &&
                  texture.max_lod == 10.25f && texture.lod_bias == -1.0f &&
                  texture.border_color_type == 2u,
              "an exact image use replaces a reused metadata texture's stale paired sampler");
        // MIP_FILTER 1 is POINT, not LINEAR, and 0 turns mipmapping off whatever the LOD clamp says.
        ShaderResource point{}, base_only{};
        uint32_t words[4] = {0, 0xFFF100u, 1u << 26, 0};
        apply_sampler_descriptor(point, words);
        words[2] = 0;
        apply_sampler_descriptor(base_only, words);
        CHECK(point.mip_filter == 0u && point.min_lod == 1.0f && point.max_lod == 4095.0f / 256.0f,
              "a POINT mip filter selects one level and keeps the LOD clamp");
        CHECK(base_only.mip_filter == 0u && base_only.min_lod == 0.0f && base_only.max_lod < 0.5f,
              "a disabled mip filter reads the base level only");
        const uint32_t retained_address_u = texture.addr_uvw[0];
        CHECK(!attach_image_use(texture, 0x139u, sampler, false) && texture.fetch_pc == 0x138u &&
                  texture.addr_uvw[0] == retained_address_u,
              "a resource already owned by another image PC is not mutated during merge");
    }

    printf("== test_shader_resources ==\n");

    CHECK(data_format_bytes(DataFormat::Float32) == 4 && data_format_bytes(DataFormat::Uint32) == 4,
          "32-bit formats are 4 bytes");
    CHECK(data_format_bytes(DataFormat::Float16) == 2 && data_format_bytes(DataFormat::Unorm16) == 2,
          "16-bit formats are 2 bytes");
    CHECK(data_format_bytes(DataFormat::Unorm8) == 1 && data_format_bytes(DataFormat::Sint8) == 1,
          "8-bit formats are 1 byte");
    CHECK(data_format_bytes(DataFormat::Unknown) == 0, "Unknown format is 0 bytes");

    SpirvDescriptorBinding tail_descriptor;
    tail_descriptor.kind = SpirvDescriptorKind::StorageBuffer;
    tail_descriptor.required_bytes = 4;
    tail_descriptor.readable = true;
    tail_descriptor.zero_pad_logical_bytes = 2;
    tail_descriptor.zero_pad_binding_bytes = 4;
    tail_descriptor.zero_pad_semantic = StorageBufferTailSemantic::Uint16;
    ShaderResource tail_resource;
    tail_resource.cls = ResourceClass::ConstantBuffer;
    tail_resource.format = DataFormat::Uint16;
    tail_resource.num_components = 1;
    tail_resource.size = 2;
    tail_resource.stride = 2;
    const StorageBufferMaterializationPlan tail_plan =
        plan_storage_buffer_materialization(tail_descriptor, tail_resource);
    const uint8_t tail_source[2] = {0x34, 0x12};
    uint8_t tail_destination[4] = {0xa5, 0xa5, 0xa5, 0xa5};
    CHECK(tail_plan.valid && tail_plan.zero_padded_tail &&
          tail_plan.logical_bytes == 2 && tail_plan.binding_bytes == 4 &&
          materialize_storage_buffer_bytes(
              tail_plan, tail_source, sizeof(tail_source),
              tail_destination, sizeof(tail_destination)) &&
          tail_destination[0] == 0x34 && tail_destination[1] == 0x12 &&
          tail_destination[2] == 0 && tail_destination[3] == 0,
          "one-record Uint16 materialization copies two bytes and deterministically clears the tail");

    // Dragon Quest VII's field phase binds this exact shape: a Float16 record ARRAY read at element
    // zero (#1486). `size` is the RESOURCE's byte count, so pinning it to one record excluded every
    // such buffer -- and the reject SKIPS the binding, so the shader ran with the descriptor absent.
    // 549,623 rejects in one routed run, all for one address, all failing on this single term.
    auto array_descriptor = tail_descriptor;
    array_descriptor.zero_pad_semantic = StorageBufferTailSemantic::Float16;
    ShaderResource array_resource;
    array_resource.cls = ResourceClass::VertexBuffer;   // the class DQ7's own resource carries
    array_resource.format = DataFormat::Float16;
    array_resource.num_components = 1;
    array_resource.size = 16;                            // eight records
    array_resource.stride = 2;
    const StorageBufferMaterializationPlan array_plan =
        plan_storage_buffer_materialization(array_descriptor, array_resource);
    const uint8_t array_source[16] = {0x78, 0x56, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66,
                                      0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee};
    uint8_t array_destination[4] = {0x5a, 0x5a, 0x5a, 0x5a};
    CHECK(array_plan.valid && array_plan.zero_padded_tail &&
          array_plan.logical_bytes == 2 && array_plan.binding_bytes == 4 &&
          materialize_storage_buffer_bytes(
              array_plan, array_source, sizeof(array_source),
              array_destination, sizeof(array_destination)) &&
          array_destination[0] == 0x78 && array_destination[1] == 0x56 &&
          array_destination[2] == 0 && array_destination[3] == 0,
          "a Float16 record ARRAY materializes element zero and clears the tail");

    // CONTROL: the resource must still hold at least one WHOLE record. A one-byte resource cannot,
    // and a three-byte one is not a whole number of 2-byte records -- both stay rejected, so the
    // relaxation is "more records", not "any size".
    ShaderResource half_record = array_resource; half_record.size = 1;
    ShaderResource odd_record  = array_resource; odd_record.size = 3;
    CHECK(!plan_storage_buffer_materialization(array_descriptor, half_record).valid,
          "control: a resource smaller than one record is still rejected");
    CHECK(!plan_storage_buffer_materialization(array_descriptor, odd_record).valid,
          "control: a resource that is not a whole number of records is still rejected");
    ShaderResource ordinary_four_byte_resource = tail_resource;
    ordinary_four_byte_resource.format = DataFormat::Uint32;
    ordinary_four_byte_resource.size = 4;
    ordinary_four_byte_resource.stride = 4;
    SpirvDescriptorBinding ordinary_descriptor;
    ordinary_descriptor.kind = SpirvDescriptorKind::StorageBuffer;
    ordinary_descriptor.required_bytes = 4;
    ordinary_descriptor.readable = true;
    const StorageBufferMaterializationPlan ordinary_four_byte_plan =
        plan_storage_buffer_materialization(
            ordinary_descriptor, ordinary_four_byte_resource);
    auto float_tail_descriptor = tail_descriptor;
    float_tail_descriptor.zero_pad_semantic = StorageBufferTailSemantic::Float16;
    ShaderResource float_tail_resource = tail_resource;
    float_tail_resource.format = DataFormat::Float16;
    const StorageBufferMaterializationPlan float_tail_plan =
        plan_storage_buffer_materialization(float_tail_descriptor, float_tail_resource);
    const auto tail_cache_discriminator =
        prosper::frontend::compute_buffer_materialization_discriminator(tail_plan);
    const auto ordinary_cache_discriminator =
        prosper::frontend::compute_buffer_materialization_discriminator(
            ordinary_four_byte_plan);
    const auto float_tail_cache_discriminator =
        prosper::frontend::compute_buffer_materialization_discriminator(float_tail_plan);
    CHECK(ordinary_four_byte_plan.valid && float_tail_plan.valid &&
          !(tail_cache_discriminator == ordinary_cache_discriminator) &&
          !(tail_cache_discriminator == float_tail_cache_discriminator),
          "persistent compute cache partitions logical2/u16/f16 from ordinary bound4 sources");
    auto writable_tail_descriptor = tail_descriptor;
    writable_tail_descriptor.writable = true;
    CHECK(!plan_storage_buffer_materialization(
               writable_tail_descriptor, tail_resource).valid,
          "zero-padded tail contract rejects writable storage buffers");
    SpirvDescriptorBinding partial_tail_descriptor;
    partial_tail_descriptor.zero_pad_semantic = StorageBufferTailSemantic::Uint16;
    CHECK(!plan_storage_buffer_materialization(
               partial_tail_descriptor, tail_resource).valid,
          "semantic-only partial zero-pad metadata fails closed");

    uint8_t marker_host[2] = {0x34, 0x12};
    tail_resource.binding = 9;
    tail_resource.host_data = marker_host;
    tail_resource.host_data_size = sizeof(marker_host);
    ShaderResourceTable tail_runtime;
    tail_runtime.resources.push_back(tail_resource);
    const DescriptorValidationReport valid_tail_marker =
        validate_spirv_descriptor_interface(
            tail_marker_test_spirv(), &tail_runtime, 0, SpirvShaderStage::Compute, false);
    const SpirvDescriptorBinding* valid_tail_binding =
        find_spirv_descriptor_binding(valid_tail_marker, 0, 9);
    CHECK(valid_tail_marker.ok() && valid_tail_binding &&
          valid_tail_binding->zero_pad_logical_bytes == 2 &&
          valid_tail_binding->zero_pad_binding_bytes == 4,
          "strict zero-pad marker reflects one exact read-only constant-index SSBO contract");
    ShaderResourceTable mismatched_tail_runtime = tail_runtime;
    mismatched_tail_runtime.resources[0].format = DataFormat::Float16;
    const DescriptorValidationReport mismatched_tail_marker =
        validate_spirv_descriptor_interface(
            tail_marker_test_spirv(), &mismatched_tail_runtime,
            0, SpirvShaderStage::Compute, false);
    CHECK(!mismatched_tail_marker.ok() &&
          has_issue(mismatched_tail_marker, DescriptorIssueCode::InvalidBufferMetadata),
          "u16 zero-pad marker rejects a runtime Float16 V# instead of inferring semantics");

    auto malformed_tail_marker = tail_marker_test_spirv();
    emit_string(malformed_tail_marker, 330,
                "Prosper.StorageBufferZeroPad=0,9,two,4,u16");
    auto duplicate_tail_marker = tail_marker_test_spirv();
    emit_string(duplicate_tail_marker, 330,
                "Prosper.StorageBufferZeroPad=0,9,2,4,u16");
    auto wrong_binding_tail_marker = tail_marker_test_spirv();
    emit_string(wrong_binding_tail_marker, 330,
                "Prosper.StorageBufferZeroPad=0,10,2,4,u16");
    auto non_ssbo_tail_marker = image_test_spirv();
    emit_string(non_ssbo_tail_marker, 330,
                "Prosper.StorageBufferZeroPad=1,4,2,4,u16");
    auto unknown_semantic_tail_marker = tail_marker_test_spirv();
    emit_string(unknown_semantic_tail_marker, 330,
                "Prosper.StorageBufferZeroPad=0,9,2,4,unknown");
    const auto strict_marker_rejects = [&](const std::vector<uint32_t>& spirv) {
        const DescriptorValidationReport report = validate_spirv_descriptor_interface(
            spirv, &tail_runtime, 0, SpirvShaderStage::Compute, false);
        return !report.ok() && has_issue(report, DescriptorIssueCode::MalformedSpirv);
    };
    CHECK(strict_marker_rejects(malformed_tail_marker),
          "malformed zero-pad marker rejects as malformed SPIR-V");
    CHECK(strict_marker_rejects(unknown_semantic_tail_marker),
          "unknown zero-pad semantic token rejects as malformed SPIR-V");
    CHECK(strict_marker_rejects(duplicate_tail_marker),
          "duplicate zero-pad marker for one binding rejects as malformed SPIR-V");
    CHECK(strict_marker_rejects(wrong_binding_tail_marker),
          "unconsumed zero-pad marker for the wrong binding rejects as malformed SPIR-V");
    CHECK(strict_marker_rejects(tail_marker_test_spirv(true, false)),
          "zero-pad marker inconsistent with a writable SSBO rejects as malformed SPIR-V");
    CHECK(strict_marker_rejects(tail_marker_test_spirv(false, true)),
          "zero-pad marker inconsistent with a dynamic SSBO access rejects as malformed SPIR-V");
    CHECK(strict_marker_rejects(non_ssbo_tail_marker),
          "zero-pad marker inconsistent with a non-SSBO descriptor rejects as malformed SPIR-V");

    CHECK(float_to_half(0.0f) == 0x0000u && float_to_half(-0.0f) == 0x8000u &&
          float_to_half(1.0f) == 0x3c00u && float_to_half(-2.0f) == 0xc000u &&
          float_to_half(65504.0f) == 0x7bffu,
          "float32 -> float16 conversion preserves zero/sign and exact finite values");
    CHECK(float_to_half(half_to_float(0x0001u)) == 0x0001u &&
          float_to_half(half_to_float(0x3555u)) == 0x3555u &&
          float_to_half(half_to_float(0x7bffu)) == 0x7bffu,
          "float16 -> float32 -> float16 round-trip is bit exact for finite values");

    CHECK(unorm16_to_unorm8(0x0000u) == 0u && unorm16_to_unorm8(0x00ffu) == 1u &&
          unorm16_to_unorm8(0x8000u) == 128u && unorm16_to_unorm8(0xffffu) == 255u,
          "UNORM16 -> UNORM8 uses the complete little-endian value and preserves endpoints");
    uint32_t unorm16_reversals = 0;
    uint8_t previous_unorm8 = unorm16_to_unorm8(0);
    for (uint32_t value = 1; value <= 0xffffu; ++value) {
        const uint8_t current = unorm16_to_unorm8(static_cast<uint16_t>(value));
        if (current < previous_unorm8) ++unorm16_reversals;
        previous_unorm8 = current;
    }
    CHECK(unorm16_reversals == 0,
          "UNORM16 -> UNORM8 remains monotonic instead of wrapping at byte boundaries");

    uint32_t half_quantization_mismatches = 0;
    for (uint32_t bits = 0; bits <= 0xffffu; ++bits) {
        const float value = half_to_float(static_cast<uint16_t>(bits));
        const uint8_t reference = !std::isfinite(value) || value <= 0.0f ? 0u
            : value >= 1.0f ? 255u : static_cast<uint8_t>(value * 255.0f + 0.5f);
        if (half_to_unorm8(static_cast<uint16_t>(bits)) != reference)
            ++half_quantization_mismatches;
    }
    CHECK(half_quantization_mismatches == 0,
          "binary16 -> UNORM8 matches the original float conversion for all 65536 encodings");

    // A table as the front-half would build it: a float32×4 constant buffer (descriptor at SRT 0x20)
    // and a unorm8×4 vertex buffer (descriptor at SRT 0x40).
    ShaderResourceTable t;
    t.resources.push_back({ResourceClass::ConstantBuffer, DataFormat::Float32, 4, /*binding*/2,
                           /*gpu_addr*/0xC0000000ull, /*size*/256, /*stride*/0, /*srt_offset*/0x20});
    t.resources.push_back({ResourceClass::VertexBuffer, DataFormat::Unorm8, 4, /*binding*/3,
                           /*gpu_addr*/0xD0000000ull, /*size*/4096, /*stride*/4, /*srt_offset*/0x40});

    // Recompiler's provenance lookup: descriptor at SRT 0x40 -> the vertex buffer at binding 3.
    const ShaderResource* v = t.by_srt_offset(0x40);
    CHECK(v && v->cls == ResourceClass::VertexBuffer && v->format == DataFormat::Unorm8 &&
          v->binding == 3 && v->stride == 4, "by_srt_offset resolves the descriptor to its resource");
    const ShaderResource* c = t.by_srt_offset(0x20);
    CHECK(c && c->cls == ResourceClass::ConstantBuffer && c->binding == 2 && c->gpu_addr == 0xC0000000ull,
          "by_srt_offset resolves the constant buffer");
    CHECK(t.by_srt_offset(0x99) == nullptr && t.by_srt_offset(0xFFFFFFFFu) == nullptr,
          "unknown / not-descriptor-keyed offset resolves to null");

    // Pipeline's lookup: bind by binding number.
    const ShaderResource* b3 = t.by_binding(3);
    CHECK(b3 && b3->gpu_addr == 0xD0000000ull && b3->size == 4096,
          "by_binding gives the pipeline the bytes to bind");

    // DIRECT provenance: a vertex-buffer V# placed straight in user-data SGPRs (s[8:11]) — keyed by
    // sgpr_base, not srt_offset (that's how vertex descriptors reach the shader; no in-shader s_load).
    ShaderResource vb{}; vb.cls = ResourceClass::VertexBuffer; vb.format = DataFormat::Float32;
    vb.num_components = 3; vb.binding = 4; vb.stride = 12; vb.sgpr_base = 8;   // srt_offset stays 0xFFFFFFFF
    t.resources.push_back(vb);
    const ShaderResource* v2 = t.by_sgpr_base(8);
    CHECK(v2 && v2->cls == ResourceClass::VertexBuffer && v2->binding == 4 && v2->num_components == 3,
          "by_sgpr_base resolves a direct (user-data) vertex descriptor");
    CHECK(t.by_sgpr_base(0x99) == nullptr && t.by_sgpr_base(0xFFFFFFFFu) == nullptr,
          "unknown / not-SGPR-keyed resolves to null");

    // half_to_float (#290 fp16 texture upload): exact IEEE binary16 decode incl. subnormals/inf/NaN.
    CHECK(half_to_float(0x3C00) == 1.0f && half_to_float(0xBC00) == -1.0f, "half 0x3C00/0xBC00 = +/-1.0");
    CHECK(half_to_float(0x3800) == 0.5f, "half 0x3800 = 0.5 (mid-gray magnitude, not saturated)");
    CHECK(half_to_float(0x0000) == 0.0f && half_to_float(0x8000) == 0.0f, "half +/-0 = 0.0");
    CHECK(half_to_float(0x4248) == 3.140625f, "half 0x4248 = 3.140625 (pi to half precision)");
    CHECK(half_to_float(0x7BFF) == 65504.0f, "half 0x7BFF = 65504 (max finite)");
    CHECK(half_to_float(0x0001) == 5.9604644775390625e-8f, "half 0x0001 = smallest subnormal");
    CHECK(half_to_float(0x03FF) == 6.0975551605224609375e-5f, "half 0x03FF = largest subnormal");
    { float inf = half_to_float(0x7C00); CHECK(inf > 3.4e38f && inf == inf * 2, "half 0x7C00 = +inf"); }
    { float nan = half_to_float(0x7E01); CHECK(nan != nan, "half 0x7E01 = NaN"); }

    // f11/f10 unsigned small floats (#294, packed R11G11B10F scene color): binary16 exponent
    // (bias 15), shortened mantissa (6/5 bits), no sign.
    CHECK(f11_to_float(0x3C0) == 1.0f && f10_to_float(0x1E0) == 1.0f, "f11 0x3C0 / f10 0x1E0 = 1.0");
    CHECK(f11_to_float(0x380) == 0.5f && f10_to_float(0x1C0) == 0.5f, "f11 0x380 / f10 0x1C0 = 0.5");
    CHECK(f11_to_float(0) == 0.0f && f10_to_float(0) == 0.0f, "f11/f10 0 = 0.0");
    CHECK(f11_to_float(0x3E0) == 1.5f, "f11 0x3E0 = 1.5 (mantissa MSB)");
    CHECK(f10_to_float(0x1F0) == 1.5f, "f10 0x1F0 = 1.5 (mantissa MSB)");
    CHECK(f11_to_float(0x001) == half_to_float(0x0010), "f11 smallest subnormal == half m<<4 subnormal");
    CHECK(f10_to_float(0x001) == half_to_float(0x0020), "f10 smallest subnormal == half m<<5 subnormal");
    CHECK(f11_to_float(0x7BF) == 65024.0f, "f11 0x7BF = max finite (65024)");
    { float inf = f11_to_float(0x7C0); CHECK(inf > 3.4e38f && inf == inf * 2, "f11 0x7C0 = +inf"); }
    { float nan = f10_to_float(0x3E1); CHECK(nan != nan, "f10 0x3E1 = NaN"); }
    CHECK(float_to_f11(1.0f) == 0x3C0 && float_to_f10(1.0f) == 0x1E0,
          "1.0 packs to the exact f11/f10 exponent fields");
    CHECK(float_to_f11(-1.0f) == 0 && float_to_f10(-0.5f) == 0,
          "negative unsigned-small-float values clamp to zero");
    CHECK(float_to_f11(1.0078125f) == 0x3C0 && float_to_f11(1.0234375f) == 0x3C2,
          "f11 halfway cases round to an even mantissa");
    CHECK(float_to_f11(65024.0f) == 0x7BF && float_to_f10(64512.0f) == 0x3DF,
          "maximum finite f11/f10 values pack without overflowing");
    uint32_t bad_small_float_roundtrip = 0;
    for (uint16_t v = 0; v <= 0x7BF; ++v)
        if (float_to_f11(f11_to_float(v)) != v) ++bad_small_float_roundtrip;
    for (uint16_t v = 0; v <= 0x3DF; ++v)
        if (float_to_f10(f10_to_float(v)) != v) ++bad_small_float_roundtrip;
    CHECK(bad_small_float_roundtrip == 0,
          "every finite f11/f10 code survives unpack then repack exactly");
    CHECK(data_format_bytes(DataFormat::Float10_11_11) == 0,
          "Float10_11_11 is packed: per-component bytes = 0 (texel size lives in bytes_per_block)");
    CHECK(data_format_bytes(DataFormat::Unorm2_10_10_10) == 0,
          "Unorm2_10_10_10 is packed: per-component bytes = 0");
    CHECK(data_format_bytes(DataFormat::Snorm2_10_10_10) == 0 &&
          data_format_bytes(DataFormat::Uint2_10_10_10) == 0 &&
          data_format_bytes(DataFormat::Sint2_10_10_10) == 0,
          "packed 2_10_10_10 vertex variants have no uniform per-component byte size");
    CHECK(packed_image_texel_bytes(DataFormat::Float10_11_11) == 4 &&
              packed_image_texel_bytes(DataFormat::Unorm2_10_10_10) == 4 &&
              packed_image_texel_bytes(DataFormat::Uint2_10_10_10) == 4 &&
              packed_image_texel_bytes(DataFormat::Sint2_10_10_10) == 0 &&
              packed_image_texel_bytes(DataFormat::Uint8) == 0,
          "every packed image format is one 4-byte texel; other formats have no packed size");

    CHECK(native_float_storage_image_supported(DataFormat::Unorm8, 1, false, true) &&
              native_float_storage_image_supported(DataFormat::Unorm8, 2, false, true) &&
              native_float_storage_image_supported(
                  DataFormat::Float10_11_11, 3, false, true) &&
              native_float_storage_image_supported(
                  DataFormat::Unorm2_10_10_10, 4, false, true),
          "native typed storage accepts supported R8, RG8, packed R11G11B10, and packed R10G10B10A2 formats");
    CHECK(!native_float_storage_image_supported(DataFormat::Unorm8, 1, false, false) &&
              !native_float_storage_image_supported(DataFormat::Unorm8, 2, false, false) &&
              !native_float_storage_image_supported(
                  DataFormat::Float10_11_11, 3, false, false) &&
              !native_float_storage_image_supported(
                  DataFormat::Unorm2_10_10_10, 4, false, false),
          "missing Vulkan storage-image support forces optional typed formats to the raw fallback");
    CHECK(!native_float_storage_image_supported(DataFormat::Unorm8, 4, true, true) &&
              !native_float_storage_image_supported(DataFormat::Float16, 3, false, true),
          "device support cannot override semantic native-storage exclusions");
    CHECK(native_uint_storage_image_supported(DataFormat::Uint32, 1, false, true) &&
              native_uint_storage_image_supported(DataFormat::Uint16, 1, false, true) &&
              native_uint_storage_image_supported(DataFormat::Uint8, 1, false, true) &&
              native_uint_storage_image_supported(DataFormat::Uint8, 4, false, true) &&
              native_uint_storage_image_supported(DataFormat::Uint2_10_10_10, 4, false, true) &&
              !native_uint_storage_image_supported(DataFormat::Uint2_10_10_10, 4, false, false) &&
              native_uint_storage_image_supported(DataFormat::Uint16, 4, false, true) &&
              native_uint_storage_image_supported(DataFormat::Uint8, 2, false, true) &&
              native_uint_storage_image_supported(DataFormat::Uint32, 4, false, true) &&
              !native_uint_storage_image_supported(DataFormat::Uint16, 3, false, true) &&
              !native_uint_storage_image_supported(DataFormat::Uint8, 1, true, true),
          "native unsigned storage accepts exact scalar, RGBA8 and packed RGB10A2 linear formats");
    const uint32_t r8_storage =
        native_storage_format_support_bit(DataFormat::Unorm8, 1);
    const uint32_t rg8_storage =
        native_storage_format_support_bit(DataFormat::Unorm8, 2);
    const uint32_t packed_storage =
        native_storage_format_support_bit(DataFormat::Float10_11_11, 3);
    const uint32_t fp16_3d_storage =
        native_storage_3d_format_support_bit(DataFormat::Float16, 4);
    const uint32_t r32ui_storage =
        native_storage_format_support_bit(DataFormat::Uint32, 1);
    const uint32_t r8ui_storage =
        native_storage_format_support_bit(DataFormat::Uint8, 1);
    const uint32_t r16ui_storage =
        native_storage_format_support_bit(DataFormat::Uint16, 1);
    const uint32_t rgba8ui_storage =
        native_storage_format_support_bit(DataFormat::Uint8, 4);
    const uint32_t unorm2_10_storage =
        native_storage_format_support_bit(DataFormat::Unorm2_10_10_10, 4);
    CHECK(
        r8_storage && rg8_storage && packed_storage && fp16_3d_storage && r32ui_storage &&
            r16ui_storage && r8ui_storage && rgba8ui_storage && unorm2_10_storage &&
            r8_storage != rg8_storage && rg8_storage != packed_storage &&
            r32ui_storage != r16ui_storage && r16ui_storage != r8ui_storage &&
            r8ui_storage != rgba8ui_storage && unorm2_10_storage != rgba8ui_storage &&
            !(fp16_3d_storage & ((1u << 10) - 1u)) &&
            !(fp16_3d_storage & ~kNativeStorageFormatSupportMask) &&
            !(r32ui_storage & ~kNativeStorageFormatSupportMask) &&
            !(r16ui_storage & ~kNativeStorageFormatSupportMask) &&
            !(rgba8ui_storage & ~kNativeStorageFormatSupportMask) &&
            !(unorm2_10_storage & ~kNativeStorageFormatSupportMask) &&
            native_storage_3d_format_support_bit(DataFormat::Uint32, 1) == (1u << 25) &&
            native_storage_format_support_bit(DataFormat::Float16, 3) == 0,
        "native storage capability bits distinguish exact typed VkFormat and dimension candidates");

    uint8_t rgba10[4] = {};
    unorm2_10_10_10_to_rgba8(0xFFFFFFFFu, rgba10);
    CHECK(rgba10[0] == 255 && rgba10[1] == 255 && rgba10[2] == 255 && rgba10[3] == 255,
          "packed R10G10B10A2 all-ones maps to opaque white");
    unorm2_10_10_10_to_rgba8((512u << 0) | (256u << 10) | (1u << 20) | (2u << 30), rgba10);
    CHECK(rgba10[0] == 128 && rgba10[1] == 64 && rgba10[2] == 0 && rgba10[3] == 170,
          "packed R10G10B10A2 fields normalize and round independently");

    const std::vector<uint32_t> spv = descriptor_test_spirv();
    check_buffer_write_completeness();
    ShaderResource good{}; good.cls = ResourceClass::VertexBuffer; good.binding = 9;
    good.size = 20; good.gpu_addr = 0x12340000; good.stride = 4;
    ShaderResourceTable valid; valid.resources.push_back(good);
    DescriptorValidationReport vr = validate_spirv_descriptor_interface(
        spv, &valid, 0, SpirvShaderStage::Vertex);
    CHECK(vr.ok() && vr.descriptors.size() == 1,
          "reflection validates one statically-used descriptor and ignores inactive declarations");
    CHECK(vr.descriptors.size() == 1 && vr.descriptors[0].binding == 9 &&
          vr.descriptors[0].kind == SpirvDescriptorKind::StorageBuffer &&
          vr.descriptors[0].required_bytes == 20 && !vr.descriptors[0].dynamic_access &&
          !vr.descriptors[0].writable,
          "constant access chain reflects storage-buffer binding 9 with a 20-byte minimum");

    ShaderResource atomic = good; atomic.binding = 10;
    ShaderResourceTable atomic_table; atomic_table.resources = {good, atomic};
    const DescriptorValidationReport atomic_report = validate_spirv_descriptor_interface(
        atomic_descriptor_test_spirv(), &atomic_table, 0, SpirvShaderStage::Vertex);
    CHECK(atomic_report.ok() && atomic_report.descriptors.size() == 2 &&
              atomic_report.descriptors[1].binding == 10 &&
              atomic_report.descriptors[1].writable,
          "write-only atomic access reflects its writable storage-buffer descriptor");
    ShaderResource graphics_atomic_image = atomic;
    graphics_atomic_image.cls = ResourceClass::StorageImage;
    graphics_atomic_image.format = DataFormat::Uint32;
    graphics_atomic_image.num_components = 1;
    graphics_atomic_image.img_dim = 1;
    graphics_atomic_image.width = graphics_atomic_image.height = 1;
    graphics_atomic_image.depth = 1;
    ShaderResourceTable graphics_atomic_mismatch;
    graphics_atomic_mismatch.resources = {good, graphics_atomic_image};
    const DescriptorValidationReport graphics_atomic_mismatch_report =
        validate_spirv_descriptor_interface(
            atomic_descriptor_test_spirv(), &graphics_atomic_mismatch, 0,
            SpirvShaderStage::Vertex);
    CHECK(!graphics_atomic_mismatch_report.ok() &&
              has_issue(graphics_atomic_mismatch_report, DescriptorIssueCode::WrongType),
          "graphics atomic buffers cannot use the compute-only storage-image exception");

    ShaderResourceTable missing;
    auto mr = validate_spirv_descriptor_interface(spv, &missing, 0, SpirvShaderStage::Vertex);
    CHECK(!mr.ok() && has_issue(mr, DescriptorIssueCode::MissingBinding),
          "missing vertex-color-style binding fails before backend submission");

    ShaderResource wrong = good; wrong.cls = ResourceClass::Texture; wrong.width = wrong.height = 1;
    ShaderResourceTable wrong_table; wrong_table.resources.push_back(wrong);
    auto wr = validate_spirv_descriptor_interface(spv, &wrong_table, 0, SpirvShaderStage::Vertex);
    CHECK(!wr.ok() && has_issue(wr, DescriptorIssueCode::WrongType),
          "combined image at a storage-buffer binding is rejected as wrong type");

    ShaderResourceTable duplicate; duplicate.resources = {good, good};
    auto dr = validate_spirv_descriptor_interface(spv, &duplicate, 0, SpirvShaderStage::Vertex);
    CHECK(!dr.ok() && has_issue(dr, DescriptorIssueCode::DuplicateBinding),
          "duplicate runtime binding is rejected as ambiguous");

    // Descriptor-array arity (#2412). A resource that declares a table of descriptors selected by a
    // runtime index, bound against SPIR-V that reflects ONE descriptor at that binding, must be
    // rejected. Before this code existed the pair validated SILENTLY: the array count was invisible to
    // validation, so a half-finished lift -- a count carried but no reflection or emission behind it --
    // would have bound as though it were an ordinary single descriptor and produced wrong pixels rather
    // than a diagnostic.
    //
    // Only this DIRECTION is constructible today, and that is the point rather than a shortcut: the
    // reverse (SPIR-V declaring an array against a scalar resource) needs reflection to report
    // `descriptor_count != 1`, which is exactly the defect the next stage fixes -- reflection folds an
    // array index into byte-offset arithmetic and reports one binding. So the arm for the reverse
    // direction cannot exist until that lands, and it must land WITH one; asserting it now would be a
    // test whose inputs cannot express the case it claims to cover.
    ShaderResource table_indexed = good;
    table_indexed.table_index_count = 8;
    table_indexed.table_entry_stride = 16;
    table_indexed.table_index_sgpr = 6;
    table_indexed.table_selector_mode = BufferTableSelectorMode::UserSgprIndex;
    for (uint32_t index = 0; index < table_indexed.table_index_count; ++index) {
        ShaderBufferTableEntry entry;
        entry.gpu_addr = good.gpu_addr + index * 0x100u;
        entry.size = good.size;
        entry.stride = good.stride;
        entry.vsharp = {
            static_cast<uint32_t>(entry.gpu_addr),
            static_cast<uint32_t>(entry.gpu_addr >> 32u) | (entry.stride << 16u),
            entry.size / entry.stride,
            (22u << 12u) | 0xfacu,
        };
        table_indexed.table_entries.push_back(entry);
    }
    ShaderResourceTable arity; arity.resources.push_back(table_indexed);
    auto arr = validate_spirv_descriptor_interface(spv, &arity, 0, SpirvShaderStage::Vertex);
    CHECK(!arr.ok() && has_issue(arr, DescriptorIssueCode::ArrayBindingArityMismatch),
          "a table-indexed resource at a binding the shader declares as a single descriptor is rejected");

    // A table of one record is an array of one: the shader's count reads 1 for it as for a scalar, and
    // both bind one descriptor. Little Nightmares 2 builds a ray-tracing tree of a single geometry.
    ShaderResource one_record = table_indexed;
    one_record.table_index_count = 1;
    one_record.table_entries.resize(1);
    ShaderResourceTable single;
    single.resources.push_back(one_record);
    CHECK(validate_spirv_descriptor_interface(spv, &single, 0, SpirvShaderStage::Vertex).ok(),
          "a table of one record agrees with a shader that declares one descriptor");
    single.resources.front().table_entries.front().size = 4;
    CHECK(!validate_spirv_descriptor_interface(spv, &single, 0, SpirvShaderStage::Vertex).ok(),
          "its one record is still checked");

    // Discriminator: the arity check must not reject the ordinary case. `good` is byte-for-byte the
    // resource above minus the count, so a failure here would mean the new code rejects every scalar
    // binding -- which the arm above could not distinguish from working correctly.
    ShaderResourceTable scalar_ok; scalar_ok.resources.push_back(good);
    auto sok = validate_spirv_descriptor_interface(spv, &scalar_ok, 0, SpirvShaderStage::Vertex);
    CHECK(!has_issue(sok, DescriptorIssueCode::ArrayBindingArityMismatch),
          "an ordinary scalar resource is not reported as an arity mismatch");

    // Stage 4: reflection reports the DECLARED arity. Before this, an array of eight descriptors
    // reflected as one binding and the count was invisible, which is what made the mismatch above
    // undetectable from the shader side.
    const std::vector<uint32_t> array_spv = descriptor_array_test_spirv();
    ShaderResourceTable array_runtime; array_runtime.resources.push_back(table_indexed);
    auto avr = validate_spirv_descriptor_interface(array_spv, &array_runtime, 0,
                                                   SpirvShaderStage::Vertex);
    const SpirvDescriptorBinding* abind = find_spirv_descriptor_binding(avr, 0, 9);
    CHECK(abind && abind->descriptor_count == 8,
          "reflection reports eight descriptors for an OpTypeArray of eight blocks at one binding");

    // The DIRECTION stage 3 could not construct, now constructible and asserted: SPIR-V declaring an
    // array against a runtime table supplying a single descriptor must be rejected. This is the arm
    // stage 3's PR promised would land with stage 4.
    ShaderResourceTable array_vs_scalar; array_vs_scalar.resources.push_back(good);
    auto asr = validate_spirv_descriptor_interface(array_spv, &array_vs_scalar, 0,
                                                   SpirvShaderStage::Vertex);
    CHECK(!asr.ok() && has_issue(asr, DescriptorIssueCode::ArrayBindingArityMismatch),
          "a shader-declared descriptor array bound against a single resource is rejected");

    // Discriminator for the arity REPORT, not merely for the issue: the ordinary fixture must still
    // report exactly one descriptor. Without this, `descriptor_count = 8` everywhere would satisfy the
    // two arms above.
    ShaderResourceTable one; one.resources.push_back(good);
    auto onr = validate_spirv_descriptor_interface(spv, &one, 0, SpirvShaderStage::Vertex);
    const SpirvDescriptorBinding* obind = find_spirv_descriptor_binding(onr, 0, 9);
    CHECK(obind && obind->descriptor_count == 1,
          "an ordinary non-array binding still reflects exactly one descriptor");

    // And the matched pair validates: eight declared against eight supplied raises no arity issue.
    ShaderResource eight = table_indexed;
    ShaderResourceTable matched; matched.resources.push_back(eight);
    auto mar = validate_spirv_descriptor_interface(array_spv, &matched, 0, SpirvShaderStage::Vertex);
    CHECK(mar.ok(),
          "eight declared descriptors against eight complete table entries validate");

    ShaderResource controlled_null = eight;
    controlled_null.table_entries[3].gpu_addr = 0u;
    controlled_null.table_entries[3].size = 0u;
    controlled_null.table_entries[3].stride = 4u;
    controlled_null.table_entries[3].vsharp = {
        0u, 4u << 16u, 0u, 20u << 12u,
    };
    ShaderResourceTable controlled_null_table;
    controlled_null_table.resources.push_back(controlled_null);
    const auto controlled_null_report = validate_spirv_descriptor_interface(
        array_spv, &controlled_null_table, 0, SpirvShaderStage::Vertex);
    CHECK(controlled_null_report.ok(),
          "a non-all-zero zero-record V# remains a valid null table entry");

    ShaderResource missing_payload = eight;
    missing_payload.table_entries.pop_back();
    ShaderResourceTable missing_payload_table;
    missing_payload_table.resources.push_back(missing_payload);
    const auto missing_payload_report = validate_spirv_descriptor_interface(
        array_spv, &missing_payload_table, 0, SpirvShaderStage::Vertex);
    CHECK(!missing_payload_report.ok() &&
              has_issue(missing_payload_report, DescriptorIssueCode::InvalidBufferMetadata),
          "a declared array whose concrete payload is short rejects at the runtime boundary");

    ShaderResource stale_raw = eight;
    stale_raw.table_entries[3].vsharp[2] += 1u;
    ShaderResourceTable stale_raw_table;
    stale_raw_table.resources.push_back(stale_raw);
    const auto stale_raw_report = validate_spirv_descriptor_interface(
        array_spv, &stale_raw_table, 0, SpirvShaderStage::Vertex);
    CHECK(!stale_raw_report.ok() &&
              has_issue(stale_raw_report, DescriptorIssueCode::InvalidBufferMetadata),
          "an entry whose normalized byte span disagrees with its raw V# rejects");

    ShaderResource stale_format = eight;
    stale_format.table_entries[3].vsharp[3] =
        (stale_format.table_entries[3].vsharp[3] & ~(0x7fu << 12u)) |
        (20u << 12u);
    ShaderResourceTable stale_format_table;
    stale_format_table.resources.push_back(stale_format);
    const auto stale_format_report = validate_spirv_descriptor_interface(
        array_spv, &stale_format_table, 0, SpirvShaderStage::Vertex);
    CHECK(!stale_format_report.ok() &&
              has_issue(stale_format_report, DescriptorIssueCode::InvalidBufferMetadata),
          "an entry whose raw V# format disagrees with the parent binding rejects");

    ShaderResource unsupported_control = eight;
    unsupported_control.table_entries[3].vsharp[3] |= 1u << 19u;
    ShaderResourceTable unsupported_control_table;
    unsupported_control_table.resources.push_back(unsupported_control);
    const auto unsupported_control_report = validate_spirv_descriptor_interface(
        array_spv, &unsupported_control_table, 0, SpirvShaderStage::Vertex);
    CHECK(!unsupported_control_report.ok() &&
              has_issue(unsupported_control_report,
                        DescriptorIssueCode::InvalidBufferMetadata),
          "an array V# using an unrepresented control bit rejects at the shared contract");

    ShaderResource unsupported_dst_sel = eight;
    unsupported_dst_sel.table_entries[3].vsharp[3] ^= 1u;
    ShaderResourceTable unsupported_dst_sel_table;
    unsupported_dst_sel_table.resources.push_back(unsupported_dst_sel);
    const auto unsupported_dst_sel_report = validate_spirv_descriptor_interface(
        array_spv, &unsupported_dst_sel_table, 0, SpirvShaderStage::Vertex);
    CHECK(!unsupported_dst_sel_report.ok() &&
              has_issue(unsupported_dst_sel_report,
                        DescriptorIssueCode::InvalidBufferMetadata),
          "same-entry mutation: an array V# using an unrepresented DST_SEL rejects");

    // An UNREADABLE array length is its own value, not folded onto 0 (which means OpTypeRuntimeArray and
    // is treated as compatible with any table size). Reported as a review finding on #2463: collapsing
    // the two made a decode failure the most permissive answer in the space.
    const std::vector<uint32_t> spec_spv = descriptor_array_specconst_test_spirv();
    ShaderResourceTable spec_eight; spec_eight.resources.push_back(eight);
    auto spr = validate_spirv_descriptor_interface(spec_spv, &spec_eight, 0, SpirvShaderStage::Vertex);
    const SpirvDescriptorBinding* sbind = find_spirv_descriptor_binding(spr, 0, 9);
    CHECK(sbind && sbind->descriptor_count == kDescriptorArityUnknown,
          "an OpSpecConstant array length reflects as unknown arity, not as zero or one");

    // The property that matters, and the one the previous revision got wrong: rejected REGARDLESS of what
    // the table supplies. Eight entries is the size that would have been ACCEPTED when unknown collapsed
    // onto 0, so this arm fails on the exact defect rather than merely near it.
    CHECK(!spr.ok() && has_issue(spr, DescriptorIssueCode::ArrayBindingArityMismatch),
          "an unreadable array length is rejected even against a table that supplies eight entries");

    ShaderResourceTable spec_scalar; spec_scalar.resources.push_back(good);
    auto ssr = validate_spirv_descriptor_interface(spec_spv, &spec_scalar, 0, SpirvShaderStage::Vertex);
    CHECK(!ssr.ok() && has_issue(ssr, DescriptorIssueCode::ArrayBindingArityMismatch),
          "an unreadable array length is rejected against a scalar resource too");

    // Discriminator: a genuine OpTypeRuntimeArray must still mean "any length", so the fix above must not
    // have made every unresolved-looking array reject. Zero and unknown are different answers.
    SpirvDescriptorBinding probe{};
    probe.descriptor_count = 0;
    CHECK(probe.descriptor_count != kDescriptorArityUnknown,
          "zero (OpTypeRuntimeArray) and unknown arity are distinct values");

    // --- validate_runtime_descriptor_contract: the mode-carrying overload (#2239 candidate 3) ---
    //
    // The per-draw form takes its mode from the caller so a hot loop can hoist the getenv to submit
    // scope. These four arms pin the property that makes that split safe, in both directions: the
    // overload must honour the mode it is GIVEN and ignore the environment, while the original
    // signature must keep reading the environment LIVE -- this file and test_gpu_capture_render.cpp
    // both arm the variable at runtime, and a cached read would make those arms vacuous rather than
    // failing (#2214, gated by cached_env_arming_logic).
    //
    // `missing` is an empty table against a module that statically uses binding 9, so strict
    // validation must REJECT it. That is what makes each arm falsifiable: without a table that
    // genuinely fails, an arm returning true because validation was switched off would be
    // indistinguishable from one returning true because validation ran and passed.
    set_descriptor_mode("");                         // environment says: validation off
    CHECK(!validate_runtime_descriptor_contract("test", spv, &missing, 0,
                                                SpirvShaderStage::Vertex, "strict"),
          "overload validates on the mode it is passed, with the environment cleared");
    set_descriptor_mode("strict");                   // environment says: validation on
    CHECK(validate_runtime_descriptor_contract("test", spv, &missing, 0,
                                               SpirvShaderStage::Vertex, nullptr),
          "overload ignores the environment: a null mode stays off even when the env says strict");
    // The two arms above would both still pass if the overload read the environment AND the
    // environment happened to agree with the argument. They cannot both pass in that case, which is
    // the point of running them with the env and the argument set to OPPOSITE values.
    CHECK(!validate_runtime_descriptor_contract("test", spv, &missing, 0,
                                                SpirvShaderStage::Vertex),
          "env-reading signature still rejects while the environment says strict");
    set_descriptor_mode("");
    CHECK(validate_runtime_descriptor_contract("test", spv, &missing, 0,
                                               SpirvShaderStage::Vertex),
          "env-reading signature still observes a runtime write that clears the mode");

    ShaderResource short_buffer = good; short_buffer.size = 16;
    ShaderResourceTable short_table; short_table.resources.push_back(short_buffer);
    auto sr = validate_spirv_descriptor_interface(spv, &short_table, 0, SpirvShaderStage::Vertex);
    CHECK(!sr.ok() && has_issue(sr, DescriptorIssueCode::UndersizedBuffer) &&
          sr.issues.back().required_bytes == 20 && sr.issues.back().available_bytes == 16,
          "statically known byte range rejects an undersized buffer with required/available sizes");

    ShaderResource null_buffer = good; null_buffer.gpu_addr = 0; null_buffer.size = 0;
    null_buffer.format = DataFormat::Unknown; null_buffer.num_components = 0;
    ShaderResourceTable null_table; null_table.resources.push_back(null_buffer);
    auto nr = validate_spirv_descriptor_interface(spv, &null_table, 0, SpirvShaderStage::Vertex);
    CHECK(nr.ok(), "an explicitly bound null buffer is valid zero-read semantics, not a missing binding");

    ShaderResource bad_address = good; bad_address.gpu_addr = 0;
    ShaderResourceTable bad_address_table; bad_address_table.resources.push_back(bad_address);
    auto ar = validate_spirv_descriptor_interface(spv, &bad_address_table, 0, SpirvShaderStage::Vertex);
    CHECK(!ar.ok() && has_issue(ar, DescriptorIssueCode::InvalidAddress),
          "a non-null resource range without guest or replay backing is rejected");

    ShaderResource weak_metadata = good; weak_metadata.stride = 0;
    weak_metadata.format = DataFormat::Unknown; weak_metadata.num_components = 0;
    ShaderResourceTable weak_metadata_table; weak_metadata_table.resources.push_back(weak_metadata);
    auto wmr = validate_spirv_descriptor_interface(spv, &weak_metadata_table, 0, SpirvShaderStage::Vertex);
    CHECK(wmr.ok() && has_issue(wmr, DescriptorIssueCode::InvalidBufferMetadata),
          "stride/format anomalies are deterministic warnings when SPIR-V uses raw storage-buffer access");

    const std::vector<uint32_t> image_spv = image_test_spirv();
    ShaderResource image{}; image.cls = ResourceClass::Texture; image.binding = 4;
    image.gpu_addr = 0x56780000; image.size = 4; image.width = image.height = 1;
    image.format = DataFormat::Unorm8; image.num_components = 4;
    ShaderResourceTable image_table; image_table.resources.push_back(image);
    auto ir = validate_spirv_descriptor_interface(
        image_spv, &image_table, 1, SpirvShaderStage::Fragment);
    CHECK(ir.ok() && ir.descriptors.size() == 1 &&
          ir.descriptors[0].kind == SpirvDescriptorKind::CombinedImageSampler &&
          ir.descriptors[0].normalized_sampling && !ir.descriptors[0].texel_access &&
          ir.descriptors[0].sampled_float &&
          ir.descriptors[0].image_dim == 1 && !ir.descriptors[0].image_arrayed &&
          !ir.descriptors[0].image_multisampled,
          "sampled-image reflection validates its concrete 2D non-array texture binding");
    CHECK(ir.descriptors.size() == 1 && !ir.descriptors[0].writable,
          "sampled descriptor is not mistaken for an image output");
    const auto fetch_report = validate_spirv_descriptor_interface(
        image_fetch_test_spirv(), &image_table, 1, SpirvShaderStage::Fragment);
    CHECK(fetch_report.ok() && fetch_report.descriptors.size() == 1 &&
              !fetch_report.descriptors[0].normalized_sampling &&
              fetch_report.descriptors[0].texel_access &&
              fetch_report.descriptors[0].sampled_float,
          "OpImageFetch reflection requires the descriptor's exact texel extent");
    CHECK(!ir.descriptors[0].mip_fetch && !fetch_report.descriptors[0].mip_fetch,
          "ordinary sampling and a fetch without Lod do not demand an explicit guest mip chain");
    CHECK(!ir.descriptors[0].texel_fetch && fetch_report.descriptors[0].texel_fetch,
          "only the integer fetch vetoes sampling-equivalent format substitution");
    const char* mip_messages[]{
        "literal zero Lod retains the base-only resource path",
        "literal nonzero Lod demands guest-authored mip content",
        "nonliteral Lod demands guest-authored mip content",
        "a later zero Lod does not erase earlier dynamic mip demand"};
    for (unsigned mode = 0; mode < 4; ++mode) {
        const auto mip_report = validate_spirv_descriptor_interface(
            image_fetch_lod_test_spirv(mode), &image_table, 1, SpirvShaderStage::Fragment);
        CHECK(mip_report.ok() && mip_report.descriptors.size() == 1 &&
                  mip_report.descriptors[0].mip_fetch == (mode != 0u), mip_messages[mode]);
        CHECK(mip_report.descriptors.size() == 1 && mip_report.descriptors[0].texel_fetch,
              "every fetch including literal zero Lod retains the original image format contract");
    }
    for (const uint32_t opcode : {88u, 90u})
        for (const auto& [mask, lod, other_level] :
             {std::tuple{2u, 12u, false}, std::tuple{2u, 14u, true}, std::tuple{4u, 12u, true},
              std::tuple{2u, 15u, false}, std::tuple{2u, 16u, true}}) {
            const auto level_report =
                validate_spirv_descriptor_interface(image_sample_lod_test_spirv(opcode, mask, lod),
                                                    &image_table, 1, SpirvShaderStage::Fragment);
            CHECK(
                level_report.ok() && level_report.descriptors.size() == 1 &&
                    level_report.descriptors[0].mip_sample == other_level &&
                    !level_report.descriptors[0].mip_fetch,
                "a sample at a level other than literal zero, or by gradient, may read any level");
        }
    CHECK(!ir.descriptors[0].mip_sample && !fetch_report.descriptors[0].mip_sample,
          "an implicit sample and a fetch name no sample level");
    auto two_image_table = image_table;
    auto second_image = image; second_image.binding = 5;
    two_image_table.resources.push_back(second_image);
    struct OriginFetchCase {
        unsigned origin_mode;
        unsigned lod_mode;
        bool fetched_binding_mip;
        bool all_bindings_mip;
        const char* message;
    };
    const OriginFetchCase origin_cases[]{
        {0u, 1u, true, false,
         "a known nonzero-Lod image alias marks only its fetched binding"},
        {1u, 0u, false, false,
         "an unresolved copied image with literal-zero Lod retains the base-only path"},
        {1u, 1u, true, true,
         "an unresolved copied image with nonzero Lod conservatively demands mips on all images"},
        {2u, 2u, true, true,
         "an unresolved selected image with dynamic Lod conservatively demands mips on all images"},
    };
    for (const auto& test_case : origin_cases) {
        const auto origin_report = validate_spirv_descriptor_interface(
            image_fetch_origin_test_spirv(test_case.origin_mode, test_case.lod_mode),
            &two_image_table, 1, SpirvShaderStage::Fragment);
        bool exact_flags = origin_report.ok() && origin_report.descriptors.size() == 2;
        for (const auto& descriptor : origin_report.descriptors)
            exact_flags &= descriptor.texel_fetch ==
                               (descriptor.binding == 4u || test_case.origin_mode != 0u) &&
                           descriptor.mip_fetch ==
                               (test_case.all_bindings_mip ||
                                (test_case.fetched_binding_mip && descriptor.binding == 4u));
        CHECK(exact_flags, test_case.message);
    }
    const auto uint_fetch_report = validate_spirv_descriptor_interface(
        image_fetch_test_spirv(false), &image_table, 1, SpirvShaderStage::Fragment);
    CHECK(uint_fetch_report.ok() && uint_fetch_report.descriptors.size() == 1 &&
              !uint_fetch_report.descriptors[0].sampled_float,
          "sampled-image reflection preserves an integer OpTypeImage component contract");
    const auto mixed_access_report = validate_spirv_descriptor_interface(
        image_sample_fetch_test_spirv(), &image_table, 1, SpirvShaderStage::Fragment);
    CHECK(mixed_access_report.ok() && mixed_access_report.descriptors.size() == 1 &&
              mixed_access_report.descriptors[0].normalized_sampling &&
              mixed_access_report.descriptors[0].texel_access &&
              mixed_access_report.descriptors[0].sampled_float,
          "a normalized sample does not hide an unnormalized texel read on the same image");

    // ---- #3588: the arrayed and 1D axes, which the validator never compared ----------------------
    // Both backends read the same declaration but answer the SHAPE from different places: graphics
    // builds the view from the RESOURCE, compute from this reflection. So only a graphics stage can
    // disagree with itself, and a stage-blind term would report every compute array.
    {
        auto reported_at_binding_4 = [](const DescriptorValidationReport& rep) {
            for (const auto& issue : rep.issues)
                if (issue.code == DescriptorIssueCode::InvalidImageMetadata && issue.binding == 4)
                    return true;
            return false;
        };

        // ARRAYEDNESS. Same Fragment module as above (Dim=2D, Arrayed=0), but a resource the graphics
        // upload path WOULD stage as an array. No new SPIR-V needed: only the table changes, so the
        // declaration is provably identical to the clean case asserted above.
        ShaderResource arrayed_res = image;
        arrayed_res.img_dim = 5; arrayed_res.depth = 6; arrayed_res.format = DataFormat::Bc1;
        ShaderResourceTable arrayed_table; arrayed_table.resources.push_back(arrayed_res);
        CHECK(guest_texture_is_uploaded_array(arrayed_res.img_dim, arrayed_res.depth,
                                              arrayed_res.format),
              "CONTROL: the fixture really does satisfy the graphics array predicate -- otherwise the "
              "arm below would be asserting about an ordinary 2D texture");
        CHECK(reported_at_binding_4(validate_spirv_descriptor_interface(
                  image_spv, &arrayed_table, 1, SpirvShaderStage::Fragment)),
              "#3588: a graphics binding whose resource stages as a 2D ARRAY under a non-arrayed "
              "declaration is reported (the backend builds a 2D_ARRAY view for a Dim=2D shader)");
        CHECK(!reported_at_binding_4(ir),
              "CONTROL: the same declaration against a non-array resource is still clean, so the arm "
              "above is caused by the resource shape and not by the module");

        arrayed_table.resources[0].format = DataFormat::Float32;
        CHECK(!reported_at_binding_4(validate_spirv_descriptor_interface(
                  image_spv, &arrayed_table, 1, SpirvShaderStage::Fragment)),
              "Float32 graphics base-slice view accepts an ordinary 2D declaration");
        CHECK(!reported_at_binding_4(validate_spirv_descriptor_interface(
                  image_dim_test_spirv(1u, true), &arrayed_table, 1, SpirvShaderStage::Fragment)),
              "Float32 array accepts a matching array declaration");

        // THE 1D AXIS. The graphics backend has no 1D view type at all, so every graphics Dim_1D is
        // unsatisfiable -- there is no view it could build.
        CHECK(reported_at_binding_4(validate_spirv_descriptor_interface(
                  image_dim_test_spirv(0u, false), &image_table, 1, SpirvShaderStage::Fragment)),
              "#3588: a graphics-stage Dim_1D declaration is reported -- the graphics backend builds "
              "only 3D / 2D_ARRAY / 2D views, so it would bind a 2D view to a Dim=1D shader");
        CHECK(!reported_at_binding_4(validate_spirv_descriptor_interface(
                  image_dim_test_spirv(1u, false), &image_table, 1, SpirvShaderStage::Fragment)),
              "CONTROL: the same fixture at Dim=2D is NOT reported, so the arm above keys on the "
              "dimension rather than on the fixture");

        // STAGE SCOPING is the load-bearing part of both terms: compute derives its view from this
        // same reflection and has VK_IMAGE_VIEW_TYPE_1D, so it cannot disagree and must not report.
        CHECK(!reported_at_binding_4(validate_spirv_descriptor_interface(
                  image_dim_test_spirv(0u, true), &image_table, 1, SpirvShaderStage::Compute)),
              "#3588: the SAME Dim_1D declaration under a COMPUTE entry point is NOT reported -- "
              "a stage-blind term would false-positive on every compute 1D image and array");
        CHECK(!reported_at_binding_4(validate_spirv_descriptor_interface(
                  image_dim_test_spirv(1u, true), &arrayed_table, 1, SpirvShaderStage::Compute)),
              "#3588: ...and a compute binding against the ARRAY resource is likewise not reported");

        // THE MSAA PLANE ARRAY. The backend's view type is `(guest_array || sample_count > 1)`, and
        // the second arm carries no `guest_array` flag -- render_runner.h documents it as deliberate.
        // A term built on the array predicate ALONE reports every graphics MSAA-array fetch, which is
        // a shape this repo asserts by pixels elsewhere. The declaration here is Arrayed=1, matching
        // what the backend actually builds, so the correct answer is silence.
        ShaderResource msaa_res = image;
        msaa_res.sample_count = 2;
        ShaderResourceTable msaa_table; msaa_table.resources.push_back(msaa_res);
        CHECK(!guest_texture_is_uploaded_array(msaa_res.img_dim, msaa_res.depth, msaa_res.format),
              "CONTROL: the MSAA fixture is NOT an array by the upload predicate -- which is exactly "
              "why a term keyed on that predicate alone would misjudge it");
        CHECK(!reported_at_binding_4(validate_spirv_descriptor_interface(
                  image_dim_test_spirv(1u, false, 1u), &msaa_table, 1, SpirvShaderStage::Fragment)),
              "#3588: a graphics MSAA resource under an ARRAYED declaration is NOT reported -- the "
              "backend builds a 2D_ARRAY view for sample_count > 1, so the two agree");
        // ...and the term is still live on that same resource: drop the declaration's Arrayed and the
        // two genuinely disagree again, so the arm above is silence-by-agreement, not silence-by-death.
        CHECK(reported_at_binding_4(validate_spirv_descriptor_interface(
                  image_dim_test_spirv(1u, false, 0u), &msaa_table, 1, SpirvShaderStage::Fragment)),
              "#3588: the SAME MSAA resource under a NON-arrayed declaration IS reported, so the arm "
              "above is not passing because the term stopped working");
    }
    const auto query_report = validate_spirv_descriptor_interface(
        image_query_test_spirv(), &image_table, 0, SpirvShaderStage::Compute);
    CHECK(query_report.ok() && query_report.descriptors.size() == 1 &&
              query_report.descriptors[0].readable &&
              !query_report.descriptors[0].normalized_sampling &&
              query_report.descriptors[0].texel_access &&
              !query_report.descriptors[0].sampled_float,
          "query-only sampled images stay reflected and require their exact guest extent");
    const auto sample_query_report = validate_spirv_descriptor_interface(
        image_sample_query_test_spirv(), &image_table, 1, SpirvShaderStage::Fragment);
    CHECK(sample_query_report.ok() && sample_query_report.descriptors.size() == 1 &&
              sample_query_report.descriptors[0].normalized_sampling &&
              sample_query_report.descriptors[0].texel_access &&
              sample_query_report.descriptors[0].sampled_float,
          "image queries preserve exact-extent requirements without blocking normalized values");

    ShaderResource storage_src{};
    storage_src.cls = ResourceClass::StorageImage; storage_src.binding = 5;
    storage_src.gpu_addr = 0x56790000; storage_src.size = 4;
    storage_src.width = storage_src.height = 1;
    storage_src.format = DataFormat::Unorm8; storage_src.num_components = 4;
    ShaderResource storage_dst = storage_src;
    storage_dst.binding = 6; storage_dst.gpu_addr += 0x10000;
    ShaderResourceTable storage_table; storage_table.resources = {storage_src, storage_dst};
    const auto storage_report = validate_spirv_descriptor_interface(
        storage_image_access_test_spirv(), &storage_table, 0, SpirvShaderStage::Compute);
    CHECK(storage_report.ok() && storage_report.descriptors.size() == 2,
          "storage-image read/write fixture reflects both bindings");
    CHECK(storage_report.descriptors.size() == 2 && storage_report.descriptors[0].readable &&
              !storage_report.descriptors[0].writable &&
              !storage_report.descriptors[1].readable && storage_report.descriptors[1].writable &&
              storage_report.descriptors[0].texel_access &&
              !storage_report.descriptors[0].normalized_sampling &&
              !storage_report.descriptors[0].sampled_float &&
              !storage_report.descriptors[0].storage_float &&
              storage_report.descriptors[0].image_numeric_class ==
                  SpirvImageNumericClass::Uint,
          "storage-image texel access is classified per binding");
    const auto float_storage_report = validate_spirv_descriptor_interface(
        storage_image_access_test_spirv(SpirvImageNumericClass::Float),
        &storage_table, 0, SpirvShaderStage::Compute);
    CHECK(float_storage_report.ok() && float_storage_report.descriptors.size() == 2 &&
              float_storage_report.descriptors[0].storage_float &&
              !float_storage_report.descriptors[0].sampled_float &&
              float_storage_report.descriptors[1].storage_float &&
              float_storage_report.descriptors[0].image_numeric_class ==
                  SpirvImageNumericClass::Float,
          "storage-image reflection preserves the SPIR-V float sampled-type contract");
    const auto sint_storage_report = validate_spirv_descriptor_interface(
        storage_image_access_test_spirv(SpirvImageNumericClass::Sint),
        &storage_table, 0, SpirvShaderStage::Compute);
    CHECK(sint_storage_report.ok() && sint_storage_report.descriptors.size() == 2 &&
              !sint_storage_report.descriptors[0].storage_float &&
              sint_storage_report.descriptors[0].image_numeric_class ==
                  SpirvImageNumericClass::Sint,
          "storage-image reflection keeps signed and unsigned integer sampled types distinct");
    ShaderResource atomic_image = storage_src;
    atomic_image.binding = 7;
    atomic_image.format = DataFormat::Uint32;
    atomic_image.num_components = 1;
    ShaderResourceTable atomic_image_table;
    atomic_image_table.resources = {atomic_image};
    const auto atomic_image_report = validate_spirv_descriptor_interface(
        storage_image_atomic_test_spirv(), &atomic_image_table, 1,
        SpirvShaderStage::Fragment);
    CHECK(atomic_image_report.ok() && atomic_image_report.descriptors.size() == 1 &&
              atomic_image_report.descriptors[0].kind == SpirvDescriptorKind::StorageImage &&
              atomic_image_report.descriptors[0].readable &&
              atomic_image_report.descriptors[0].writable &&
              atomic_image_report.descriptors[0].texel_access &&
              !atomic_image_report.descriptors[0].storage_float,
          "image-texel-pointer atomic reflects an exact readable+writable integer storage image");
    CHECK(!atomic_image_report.storage_image_writes_complete,
          "image texel pointers conservatively veto storage-image writeback omission");
    CHECK(atomic_image_report.descriptors.size() == 1 &&
              atomic_image_report.descriptors[0].storage_image_format == kSpirvImageFormatR32ui,
          "typed storage-image reflection preserves the exact SPIR-V image format");
    image_table.resources[0].size = 0;
    auto izr = validate_spirv_descriptor_interface(
        image_spv, &image_table, 1, SpirvShaderStage::Fragment);
    CHECK(!izr.ok() && has_issue(izr, DescriptorIssueCode::InvalidImageMetadata),
          "a non-null image with no declared backing range is rejected");
    image_table.resources[0].gpu_addr = 0;
    image_table.resources[0].width = image_table.resources[0].height = 0;
    image_table.resources[0].format = DataFormat::Unknown;
    image_table.resources[0].num_components = 0;
    auto inr = validate_spirv_descriptor_interface(
        image_spv, &image_table, 1, SpirvShaderStage::Fragment);
    CHECK(inr.ok(), "an explicitly bound null image is valid zero-sample semantics");

    ShaderResource unused = good; unused.binding = 12;
    ShaderResourceTable extra; extra.resources = {good, unused};
    auto ur = validate_spirv_descriptor_interface(spv, &extra, 0, SpirvShaderStage::Vertex);
    CHECK(ur.ok() && has_issue(ur, DescriptorIssueCode::UnusedRuntimeBinding),
          "unused runtime binding is reported as a non-fatal warning");
    CHECK(find_spirv_descriptor_binding(ur, 0, good.binding) != nullptr &&
              find_spirv_descriptor_binding(ur, 0, unused.binding) == nullptr,
          "reflected binding lookup distinguishes shader-used resources from runtime extras");

    auto setr = validate_spirv_descriptor_interface(spv, &valid, 1, SpirvShaderStage::Fragment);
    CHECK(!setr.ok() && has_issue(setr, DescriptorIssueCode::SetMismatch) &&
          has_issue(setr, DescriptorIssueCode::StageMismatch),
          "descriptor set and shader stage visibility are validated");

    std::vector<uint32_t> broken = spv; broken.push_back((2u << 16) | 61u);
    auto br = validate_spirv_descriptor_interface(broken, &valid, 0, SpirvShaderStage::Vertex);
    CHECK(!br.ok() && has_issue(br, DescriptorIssueCode::MalformedSpirv),
          "truncated/malformed SPIR-V fails deterministically");

    set_descriptor_mode("strict");
    CHECK(validate_runtime_descriptor_contract("test", spv, &valid, 0, SpirvShaderStage::Vertex),
          "strict runtime gate accepts a valid reflected contract");
    CHECK(!validate_runtime_descriptor_contract("test", spv, &missing, 0, SpirvShaderStage::Vertex),
          "strict runtime gate rejects a missing binding before backend submission");
    set_descriptor_mode("off");

    // ---- #3048: the declared mip chain a compute image must materialize -------------------
    // A T# declares how MANY levels exist; the allocation-wide placement says WHERE they are. The
    // backend that creates the image and the recompiler that emits IMAGE_LOAD_MIP's explicit LOD
    // both read shader_resource_compute_mip_chain_levels, so these arms fix that one contract.
    {
        // Level zero must not itself be packed in the shared mip tail, or `gpu_addr` and the plan
        // would name different bytes. Assert that precondition rather than assuming the geometry.
        constexpr uint32_t kWidth = 256, kHeight = 256, kBytesPerBlock = 4;
        constexpr uint32_t kTile = static_cast<uint32_t>(TileMode::Sw64KbRX);
        constexpr uint32_t kMaxMip = 8;   // 256 -> 1 is nine levels
        const TiledMipLevelLayout level0 = tiled_mip_level_layout(
            kWidth, kHeight, kBytesPerBlock, kTile, kMaxMip, 0);
        CHECK(level0.supported && !level0.in_tail,
              "the mip-chain fixture's level zero is a placed, non-tail level");

        ShaderResource chain{};
        chain.cls = ResourceClass::Texture;
        chain.format = DataFormat::Uint32;
        chain.num_components = 1;
        chain.img_dim = 1;
        chain.width = kWidth;
        chain.height = kHeight;
        chain.depth = 1;
        chain.tile_mode = kTile;
        chain.declared_mip_levels = kMaxMip + 1;
        chain.mip_chain_element_width = kWidth;
        chain.mip_chain_element_height = kHeight;
        chain.mip_chain_bytes_per_block = kBytesPerBlock;
        chain.mip_chain_max_level = kMaxMip;
        chain.mip_chain_base_level = 0;
        chain.gpu_addr = 0x2026900000ull + level0.byte_offset;

        const MipChainPlan plan = shader_resource_mip_chain_plan(chain);
        CHECK(plan.valid && plan.level_count == kMaxMip + 1 &&
              plan.levels.size() == kMaxMip + 1,
              "a fully declared tiled 2D chain places every level it declares");
        CHECK(shader_resource_compute_mip_chain_levels(chain) == kMaxMip + 1,
              "the compute backend materializes the declared chain for a native sampled format");

        bool extents_halve = plan.valid;
        bool inside_allocation = plan.valid;
        bool disjoint = plan.valid;
        for (size_t level = 0; plan.valid && level < plan.levels.size(); ++level) {
            const MipChainLevel& entry = plan.levels[level];
            const uint32_t expect_w = kWidth >> level ? kWidth >> level : 1u;
            const uint32_t expect_h = kHeight >> level ? kHeight >> level : 1u;
            extents_halve &= entry.width == expect_w && entry.height == expect_h;
            inside_allocation &= entry.byte_offset + entry.byte_size <= plan.allocation_bytes;
            // Non-tail levels own disjoint byte ranges; tail levels deliberately share the
            // allocation's first block and are addressed by element coordinate instead.
            for (size_t other = 0; other < level; ++other) {
                const MipChainLevel& earlier = plan.levels[other];
                if (entry.in_tail || earlier.in_tail) continue;
                disjoint &= entry.byte_offset + entry.byte_size <= earlier.byte_offset ||
                            earlier.byte_offset + earlier.byte_size <= entry.byte_offset;
            }
        }
        CHECK(extents_halve, "each planned level carries its own halved extent");
        CHECK(inside_allocation, "every planned level lies inside the allocation it names");
        CHECK(disjoint, "planned non-tail levels never overlap one another");
        CHECK(plan.valid && !plan.levels[0].in_tail &&
              plan.levels[0].byte_offset == level0.byte_offset,
              "level zero of the plan is the level the resource's own gpu_addr names");
        CHECK(plan.valid &&
              std::any_of(plan.levels.begin(), plan.levels.end(),
                          [](const MipChainLevel& entry) { return entry.in_tail; }),
              "the fixture exercises the packed mip tail as well as the placed levels");

        // Reject-by-default. Every one of these leaves the historical single-level image, because a
        // guessed offset is worse than the operation staying unimplemented.
        const auto levels_after = [&](void (*mutate)(ShaderResource&)) {
            ShaderResource copy = chain;
            mutate(copy);
            return shader_resource_compute_mip_chain_levels(copy);
        };
        CHECK(levels_after([](ShaderResource& r) { r.tile_mode = 0; }) == 1,
              "a LINEAR chain is declined: its per-level 256-byte pitch is not reproduced yet");
        // #3134: the tail is no longer refused outright -- but the two derivations of WHERE the
        // selected level sits must agree. This fixture's level zero is a placed, non-tail level, so
        // a descriptor claiming the tail contradicts the plan and still declines.
        CHECK(levels_after([](ShaderResource& r) { r.in_mip_tail = true; }) == 1,
              "a descriptor claiming the tail for a level the plan places outside it is declined");
        CHECK(levels_after([](ShaderResource& r) { r.depth = 3; }) == 1,
              "a multi-layer view is declined: each slice owns its own chain");
        CHECK(levels_after([](ShaderResource& r) { r.layer_stride_bytes = 4096; }) == 1,
              "a strided array slice is declined");
        CHECK(levels_after([](ShaderResource& r) { r.compression_enabled = true; }) == 1,
              "a DCC-compressed base is not ordinary tiled texels at any level");
        CHECK(levels_after([](ShaderResource& r) { r.mip_chain_base_level = 1; }) == 1,
              "a shifted BASE_LEVEL view is declined rather than rebased on a guess");
        CHECK(levels_after([](ShaderResource& r) { r.mip_chain_element_width = 0; }) == 1,
              "an unmodelled placement (zero element extent) is declined");
        CHECK(levels_after([](ShaderResource& r) { r.mip_chain_element_width = 128; }) == 1,
              "an element extent that disagrees with the texel extent is declined");
        CHECK(levels_after([](ShaderResource& r) { r.declared_mip_levels = 1; }) == 1,
              "a single-level T# keeps the historical single-level image");
        CHECK(levels_after([](ShaderResource& r) { r.format = DataFormat::Float16; }) == 1,
              "a format whose sampled upload converts rather than copies is declined");
        CHECK(levels_after([](ShaderResource& r) { r.mip_chain_bytes_per_block = 8; }) == 1,
              "a bytes-per-block that disagrees with format x components is declined");
        CHECK(levels_after([](ShaderResource& r) { r.cls = ResourceClass::StorageImage; }) == 1,
              "a storage image keeps one level: its writeback contract is per selected level");
        CHECK(levels_after([](ShaderResource& r) { r.sample_count = 4; }) == 1,
              "a multisample resource has no mip chain to place");
        uint8_t host_bytes[4]{};
        ShaderResource host_backed = chain;
        host_backed.host_data = host_bytes;
        host_backed.host_data_size = sizeof host_bytes;
        CHECK(shader_resource_compute_mip_chain_levels(host_backed) == 1,
              "a host_data-backed resource exposing only its selected level is declined");

        // #3202: ...and one whose host span owns the WHOLE allocation is not. Built by hand here,
        // outside the capture path that produces it in practice, so this arm cannot inherit that
        // path's assumptions. The allocation base is BELOW gpu_addr (level zero is stored last),
        // which is the whole reason a plain host_data pointer could not answer for the chain.
        const uint64_t chain_prefix = plan.valid ? plan.levels[0].byte_offset : 0u;
        const uint64_t chain_total = plan.allocation_bytes;
        CHECK(plan.valid && chain_prefix > 0u && chain_total > chain_prefix,
              "the hand-built host-backed fixture really has bytes below gpu_addr to own");
        std::vector<uint8_t> whole_allocation(static_cast<size_t>(chain_total), 0u);
        ShaderResource host_chain = chain;
        host_chain.host_data = whole_allocation.data() + chain_prefix;
        host_chain.host_data_size = chain_total - chain_prefix;
        host_chain.host_data_prefix_bytes = chain_prefix;
        CHECK(shader_resource_compute_mip_chain_levels(host_chain) == kMaxMip + 1,
              "#3202: a host-backed resource whose span covers the whole allocation materializes "
              "the declared chain");
        // Both boundaries, because each is a separate half of the coverage rule and a fix that got
        // only one of them right would still pass the arm above.
        ShaderResource host_chain_short_prefix = host_chain;
        host_chain_short_prefix.host_data_prefix_bytes = chain_prefix - 1u;
        CHECK(shader_resource_compute_mip_chain_levels(host_chain_short_prefix) == 1,
              "#3202: one byte short below gpu_addr declines");
        ShaderResource host_chain_short_span = host_chain;
        host_chain_short_span.host_data_size = chain_total - chain_prefix - 1u;
        CHECK(shader_resource_compute_mip_chain_levels(host_chain_short_span) == 1,
              "#3202: one byte short above gpu_addr declines");
        uint64_t reported_prefix = 0, reported_total = 0;
        CHECK(shader_resource_compute_mip_chain_allocation(chain, reported_prefix,
                                                           reported_total) &&
                  reported_prefix == chain_prefix && reported_total == chain_total,
              "#3202: the allocation span the capture writer owns is the plan's own span");
        uint64_t declined_prefix = 1, declined_total = 1;
        ShaderResource declined = chain;
        declined.tile_mode = 0;
        CHECK(!shader_resource_compute_mip_chain_allocation(declined, declined_prefix,
                                                            declined_total) &&
                  !declined_prefix && !declined_total,
              "#3202: a declined chain reports no allocation to own, and zeroes both outputs");
        // The chain is bounded by the extent as well as by the declaration: a T# may not name more
        // levels than 256x256 can have.
        ShaderResource over_declared = chain;
        over_declared.declared_mip_levels = 12;
        over_declared.mip_chain_max_level = 11;
        // Equality, not `<=`: a DECLINE (1) also satisfies "does not exceed the full chain", so the
        // inequality would have passed without the clamp ever running.
        CHECK(shader_resource_compute_mip_chain_levels(over_declared) ==
                  full_mip_chain_levels(kWidth, kHeight) &&
              full_mip_chain_levels(kWidth, kHeight) == 9u,
              "a T# declaring more levels than the extent can hold is CLAMPED to the full chain");
    }

    // ---- #3134: a chain whose levels ALL live inside the shared mip tail ------------------
    // Stray's (PPSA02101) title-screen fragment reads a 32x32 R16G16_UINT six-level pyramid at a
    // runtime LOD. At 4 bytes per texel that whole pyramid is smaller than one 64 KiB macroblock,
    // so AddrLib packs every level -- level zero included -- into the allocation's shared tail,
    // and `gpu_addr` is left at the allocation base rather than shifted onto a disjoint level.
    // Refusing the tail therefore refused the entire small-texture class, not an exotic corner.
    {
        constexpr uint32_t kWidth = 32, kHeight = 32, kBytesPerBlock = 4;
        constexpr uint32_t kTile = static_cast<uint32_t>(TileMode::Sw64KbRX);
        constexpr uint32_t kMaxMip = 5;   // 32 -> 1 is six levels
        const TiledMipLevelLayout tail_level0 = tiled_mip_level_layout(
            kWidth, kHeight, kBytesPerBlock, kTile, kMaxMip, 0);
        const TiledMipLevelLayout tail_level1 = tiled_mip_level_layout(
            kWidth, kHeight, kBytesPerBlock, kTile, kMaxMip, 1);
        // The premise this whole block rests on, asserted rather than assumed: if AddrLib ever
        // placed this extent outside the tail the arms below would be testing a different shape.
        CHECK(tail_level0.supported && tail_level0.in_tail && tail_level1.in_tail &&
                  tail_level0.tail_block_bytes == tail_level1.tail_block_bytes,
              "#3134: a 32x32 4-byte pyramid really is packed entirely inside one tail block");

        ShaderResource tail{};
        tail.cls = ResourceClass::Texture;
        tail.format = DataFormat::Uint16;     // Stray's own R16G16_UINT
        tail.num_components = 2;
        tail.img_dim = 1;
        tail.width = kWidth;
        tail.height = kHeight;
        tail.depth = 1;
        tail.tile_mode = kTile;
        tail.declared_mip_levels = kMaxMip + 1;
        tail.mip_chain_element_width = kWidth;
        tail.mip_chain_element_height = kHeight;
        tail.mip_chain_bytes_per_block = kBytesPerBlock;
        tail.mip_chain_max_level = kMaxMip;
        tail.mip_chain_base_level = 0;
        // What `agc_shader_layout` publishes for a tail-packed selected level: the descriptor
        // pointer stays at the allocation base and the in-block placement travels beside it.
        tail.in_mip_tail = true;
        tail.mip_tail_offset = static_cast<uint32_t>(tail_level0.byte_offset);
        tail.mip_tail_bytes = tail_level0.tail_block_bytes;
        tail.mip_tail_x = tail_level0.tail_x;
        tail.mip_tail_y = tail_level0.tail_y;
        tail.gpu_addr = 0x308e090000ull;      // the allocation base, unshifted

        const MipChainPlan tail_plan = shader_resource_mip_chain_plan(tail);
        CHECK(tail_plan.valid && tail_plan.level_count == kMaxMip + 1,
              "#3134: a tail-packed chain places every level the T# declares");
        CHECK(shader_resource_compute_mip_chain_levels(tail) == kMaxMip + 1,
              "#3134: the compute backend materializes a tail-packed chain");
        bool tail_levels_addressable = tail_plan.valid;
        for (size_t level = 0; tail_plan.valid && level < tail_plan.levels.size(); ++level) {
            const MipChainLevel& entry = tail_plan.levels[level];
            const uint32_t expect_w = kWidth >> level ? kWidth >> level : 1u;
            const uint32_t expect_h = kHeight >> level ? kHeight >> level : 1u;
            // Tail levels are addressed by element coordinate inside the allocation's first block,
            // so a zero byte_offset here is the contract, not a missing offset.
            tail_levels_addressable &= entry.in_tail && entry.byte_offset == 0u &&
                                       entry.tail_block_bytes == tail_level0.tail_block_bytes &&
                                       entry.width == expect_w && entry.height == expect_h;
        }
        CHECK(tail_levels_addressable,
              "#3134: every tail level carries its halved extent and its in-block coordinates");
        // The plan's level zero must name the same bytes the descriptor does. These three arms are
        // the cross-check, each mutating ONE published field of an accepted resource.
        const auto tail_levels_after = [&](void (*mutate)(ShaderResource&)) {
            ShaderResource copy = tail;
            mutate(copy);
            return shader_resource_compute_mip_chain_levels(copy);
        };
        CHECK(tail_levels_after([](ShaderResource& r) { r.in_mip_tail = false; }) == 1,
              "#3134: a descriptor denying the tail for a level the plan packs there is declined");
        CHECK(tail_levels_after([](ShaderResource& r) { r.mip_tail_x += 8u; }) == 1,
              "#3134: a tail X that disagrees with the plan's own placement is declined");
        CHECK(tail_levels_after([](ShaderResource& r) { r.mip_tail_bytes /= 2u; }) == 1,
              "#3134: a tail block size that disagrees with the plan is declined");
        // The allocation the capture writer must own starts AT gpu_addr for a tail chain, because
        // nothing of the allocation lies below the unshifted descriptor pointer.
        uint64_t tail_prefix = 1, tail_total = 0;
        CHECK(shader_resource_compute_mip_chain_allocation(tail, tail_prefix, tail_total) &&
                  tail_prefix == 0u && tail_total == tail_level0.tail_block_bytes,
              "#3134: a tail chain's owned allocation is the block itself, with no prefix");
    }

    // ---- #4842: a 3D chain whose levels ALL live inside one thick-3D tail block ------
    // Black Flag's 32^3 R8 six-level pyramid (SW_64KB_S) packs every level into the
    // allocation's first 64 KiB block at carve-proven coordinates (see VolumeTailLayout*:
    // those arms pin the RULE with hand tables; this section pins the PLAN plumbing --
    // level counts, per-level depths, the R8 carve-out and the refusal arms -- against the
    // same derivation, the way the #3134 section above leans on tiled_mip_level_layout).
    {
        constexpr uint32_t kWidth = 32, kHeight = 32, kDepth = 32, kBytesPerBlock = 1;
        constexpr uint32_t kTile = static_cast<uint32_t>(TileMode::Sw64KbS);
        constexpr uint32_t kMaxMip = 5;   // 32 -> 1 is six levels
        const TiledVolumeTailLayout vol_level0 =
            tiled_volume_tail_layout(kWidth, kHeight, kDepth, kBytesPerBlock, kTile, kMaxMip, 0);
        const TiledVolumeTailLayout vol_level1 =
            tiled_volume_tail_layout(kWidth, kHeight, kDepth, kBytesPerBlock, kTile, kMaxMip, 1);
        // The premise: level zero really is tail-packed, and the block is shared.
        CHECK(vol_level0.supported && vol_level1.supported &&
                  vol_level0.tail_block_bytes == 65536u && vol_level1.tail_block_bytes == 65536u,
              "#4842: the 32^3 R8 pyramid really packs into one shared 64 KiB tail block");
        CHECK(full_volume_mip_chain_levels(32, 32, 32) == 6u &&
                  full_volume_mip_chain_levels(16, 16, 16) == 5u &&
                  full_volume_mip_chain_levels(32, 32, 64) == 7u &&
                  full_volume_mip_chain_levels(0, 32, 32) == 0u,
              "#4842: the volume full-chain count folds the depth axis in");

        ShaderResource volume{};
        volume.cls = ResourceClass::Texture;
        volume.format = DataFormat::Unorm8;   // Black Flag's R8
        volume.num_components = 1;
        volume.img_dim = 2;
        volume.width = kWidth;
        volume.height = kHeight;
        volume.depth = kDepth;
        volume.tile_mode = kTile;
        volume.declared_mip_levels = kMaxMip + 1;
        volume.mip_chain_element_width = kWidth;
        volume.mip_chain_element_height = kHeight;
        volume.mip_chain_bytes_per_block = kBytesPerBlock;
        volume.mip_chain_max_level = kMaxMip;
        volume.mip_chain_base_level = 0;
        volume.in_mip_tail = true;
        volume.mip_tail_offset = static_cast<uint32_t>(vol_level0.byte_offset);
        volume.mip_tail_bytes = vol_level0.tail_block_bytes;
        volume.mip_tail_x = vol_level0.tail_x;
        volume.mip_tail_y = vol_level0.tail_y;
        volume.gpu_addr = 0x4066a90000ull;   // the carve base, unshifted
        volume.size = kWidth * kHeight * kDepth * kBytesPerBlock;

        const MipChainPlan volume_plan = shader_resource_mip_chain_plan(volume);
        CHECK(volume_plan.valid && volume_plan.level_count == kMaxMip + 1 &&
                  volume_plan.allocation_bytes == 65536u,
              "#4842: an all-in-tail volume chain plans every declared level in one block");
        CHECK(shader_resource_compute_mip_chain_levels(volume) == kMaxMip + 1,
              "#4842: the compute backend materializes the R8 volume chain (carve-out)");
        bool volume_levels_placed = volume_plan.valid;
        for (size_t level = 0; volume_plan.valid && level < volume_plan.levels.size(); ++level) {
            const MipChainLevel& entry = volume_plan.levels[level];
            const TiledVolumeTailLayout expect =
                tiled_volume_tail_layout(kWidth, kHeight, kDepth, kBytesPerBlock, kTile, kMaxMip,
                                         static_cast<uint32_t>(level));
            volume_levels_placed &= entry.in_tail && entry.byte_offset == 0u &&
                                    entry.byte_size == 65536u && entry.tail_block_bytes == 65536u &&
                                    entry.width == (kWidth >> level ? kWidth >> level : 1u) &&
                                    entry.height == (kHeight >> level ? kHeight >> level : 1u) &&
                                    entry.depth == (kDepth >> level ? kDepth >> level : 1u) &&
                                    entry.tail_x == expect.tail_x && entry.tail_y == expect.tail_y;
        }
        CHECK(volume_levels_placed,
              "#4842: every volume level carries its shifted extent and in-block origin");
        // Reject-by-default: the R8 carve-out is narrow and the geometry refuses the rest.
        const auto volume_levels_after = [&](void (*mutate)(ShaderResource&)) {
            ShaderResource copy = volume;
            mutate(copy);
            return shader_resource_compute_mip_chain_levels(copy);
        };
        CHECK(volume_levels_after([](ShaderResource& r) { r.tile_mode = 5; }) == 1,
              "#4842: a Sw4KbS volume chain is declined (different tail dims, unmeasured)");
        CHECK(volume_levels_after([](ShaderResource& r) { r.mip_chain_base_level = 1; }) == 1,
              "#4842: a shifted-BASE volume window is declined rather than rebased");
        CHECK(volume_levels_after([](ShaderResource& r) { r.img_dim = 1; }) == 1,
              "#4842: a 2D reading of volume bytes is declined (depth is not a layer)");
        CHECK(volume_levels_after([](ShaderResource& r) {
                  r.width = 512;
                  r.height = 512;
                  r.depth = 512;
                  r.mip_chain_element_width = 512;
                  r.mip_chain_element_height = 512;
              }) == 1,
              "#4842: a volume too large for the tail is declined when it claims to start there");
        CHECK(volume_levels_after([](ShaderResource& r) {
                  r.width = 512;
                  r.height = 512;
                  r.depth = 512;
                  r.mip_chain_element_width = 512;
                  r.mip_chain_element_height = 512;
                  r.in_mip_tail = false;
              }) == volume.declared_mip_levels,
              "#5790: a volume chain whose first levels have blocks of their own is planned");
        CHECK(volume_levels_after([](ShaderResource& r) { r.in_mip_tail = false; }) ==
                  volume.declared_mip_levels,
              "#5790: the layout itself says which levels of a volume chain share the tail");
        CHECK(volume_levels_after([](ShaderResource& r) { r.format = DataFormat::Float16; }) == 1,
              "#4842: a converting format keeps one level (carve-out is R8-only)");
        CHECK(volume_levels_after([](ShaderResource& r) { r.declared_mip_levels = 1; }) == 1,
              "#4842: a single-level volume T# keeps the historical single-level image");
        CHECK(volume_levels_after([](ShaderResource& r) { r.cls = ResourceClass::StorageImage; }) ==
                  1,
              "#4842: a volume storage image keeps one level (writeback is per level)");
        // The owned span is the block itself: prefix zero, total 64 KiB, same contract as
        // the #3134 tail arm above.
        uint64_t vol_prefix = 1, vol_total = 0;
        CHECK(shader_resource_compute_mip_chain_allocation(volume, vol_prefix, vol_total) &&
                  vol_prefix == 0u && vol_total == 65536u,
              "#4842: a volume tail chain's owned allocation is the block, no prefix");
        std::vector<uint8_t> vol_block(65536, 0u);
        ShaderResource vol_host = volume;
        vol_host.host_data = vol_block.data();
        vol_host.host_data_size = vol_block.size();
        vol_host.host_data_prefix_bytes = 0;
        CHECK(shader_resource_compute_mip_chain_levels(vol_host) == kMaxMip + 1,
              "#4842: a host-backed resource owning the whole block materializes the chain");
        ShaderResource vol_short = volume;
        vol_short.host_data = vol_block.data();
        vol_short.host_data_size = vol_block.size() - 1u;
        vol_short.host_data_prefix_bytes = 0;
        CHECK(shader_resource_compute_mip_chain_levels(vol_short) == 1,
              "#4842: one byte short of the block declines");
    }
}
