// test_agc_shader -- shader registration and real stage-table provenance guards. A loaded buffer
// descriptor must retain its consumer PC even when metadata already describes the same memory.
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include <gtest/gtest.h>
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "host/memory/guest_memory_topology.hpp"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iterator>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

using namespace prosper;

namespace {

constexpr uint64_t kAgcErrInvalidArg = 0x8a6c000aull;

struct ShaderRegister { uint32_t offset, value; };
struct ShaderUserData {
    uint16_t* direct_resource_offset;
    void* sharp_resource_offset[4];
    uint16_t eud_size_dw, srt_size_dw, direct_resource_count, sharp_resource_count[4];
};
struct Shader {
    uint32_t file_header;
    uint32_t version;
    ShaderUserData* user_data;
    const void* code;
    ShaderRegister* cx_registers;
    ShaderRegister* sh_registers;
    void* specials;
    void* input_semantics;
    void* output_semantics;
    uint32_t header_size;
    uint32_t shader_size;
    uint32_t embedded_constant_buffer_size_dqw;
    uint32_t target;
    uint32_t num_input_semantics;
    uint16_t scratch_size_dw_per_thread;
    uint16_t num_output_semantics;
    uint16_t special_sizes_bytes;
    uint8_t type;
    uint8_t num_cx_registers;
    uint8_t num_sh_registers;
};

struct ShaderSpecialRegs {
    ShaderRegister ge_cntl;
    ShaderRegister vgt_shader_stages_en;
    uint32_t dispatch_modifier;
    uint16_t user_data_range_start;
    uint16_t user_data_range_end;
    uint64_t draw_modifier;
    ShaderRegister vgt_gs_out_prim_type;
    ShaderRegister ge_user_vgpr_en;
};

struct SizeAlign { uint64_t size, align; };

static_assert(offsetof(Shader, user_data) == 0x08 && offsetof(Shader, code) == 0x10 &&
              offsetof(Shader, specials) == 0x28 && offsetof(Shader, type) == 0x5a &&
              offsetof(Shader, num_sh_registers) == 0x5c, "test Shader layout must mirror hle_agc");

static void make_test_tsharp(uint32_t t[8], uint64_t base, uint32_t width,
                             uint32_t height, uint32_t format) {
    std::memset(t, 0, 8u * sizeof(uint32_t));
    const uint64_t encoded_base = base >> 8;
    t[0] = static_cast<uint32_t>(encoded_base);
    t[1] = static_cast<uint32_t>((encoded_base >> 32) & 0xffu) |
           ((format & 0x1ffu) << 20) | (((width - 1u) & 0x3u) << 30);
    t[2] = (((width - 1u) >> 2) & 0xfffu) | (((height - 1u) & 0x3fffu) << 14);
    t[3] = (9u << 28) | 0xfacu;               // 2D, linear, identity component selection
}

int fails = 0;
#define CHECK(c, m) EXPECT_TRUE(c) << (m)

} // namespace

extern "C" size_t prosper_agc_shader_count();
extern "C" const void* prosper_agc_shader_at(size_t index);
extern "C" const void* prosper_agc_shader_header_for_code(uint64_t code_addr);
extern "C" const void* prosper_agc_shader_header_for_code_scan(uint64_t code_addr);
extern "C" void prosper_agc_shader_index_stats(uint64_t* lookups, uint64_t* walk_fallbacks);
extern "C" size_t prosper_agc_shader_headers_for_code(uint64_t code_addr, const void** out,
                                                      size_t max);
extern "C" const void* prosper_agc_fused_back_header_for_front(uint64_t front_code_addr);
extern "C" uint64_t prosper_agc_shader_continuation_for_code(uint64_t code_addr);

TEST(AgcShader, Contract) {
    printf("== test_agc_shader ==\n");
    register_builtin_hle();

    HleFn create_shader = Hle::lookup("f3dg2CSgRKY");
    HleFn fused_size = Hle::lookup("dolOmWH+huQ");
    HleFn fused_size_320 = Hle::lookup("nQT5kYLv0cg");
    HleFn fuse_halves = Hle::lookup("nApJjpKNBl4");
    HleFn fuse_halves_old = Hle::lookup("fd5Bp5tGTgo");
    HleFn create_interp = Hle::lookup("dbOlWdppb4o");
    HleFn create_interp_320 = Hle::lookup("pdEV7bI6COI");
    HleFn create_interp_old = Hle::lookup("HV4j+E0MBHE");
    CHECK(create_shader != nullptr, "sceAgcCreateShader registered");
    CHECK(fused_size != nullptr && fused_size_320 != nullptr &&
          fuse_halves != nullptr && fuse_halves_old != nullptr,
          "fused-shader size query and SDK aliases registered");
    CHECK(create_interp != nullptr && create_interp_320 != nullptr && create_interp_old != nullptr,
          "CreateInterpolantMapping SDK aliases registered");
    if (!create_shader) FAIL() << "legacy early exit";

    // Pathless builds GS/HS shaders from separately compiled front/back binaries. A success-only
    // stub left its stack-local fused Shader untouched, and the later register copier interpreted
    // unrelated stack bytes as a nonzero count paired with a null register pointer.
    if (fused_size && fused_size_320 && fuse_halves && fuse_halves_old) {
        using namespace prosper::agc::Pm4;
        ShaderRegister front_regs[] = {
            {SPI_SHADER_PGM_CHKSUM_GS, 0x11111111u},
            {SPI_SHADER_PGM_CHKSUM_GS, 0x22222222u},
        };
        ShaderRegister back_regs[] = {
            {SPI_SHADER_PGM_LO_ES, 0},
            {SPI_SHADER_PGM_LO_ES + 1u, 0xabcdef00u},
            {SPI_SHADER_PGM_CHKSUM_GS, 0xaaaaaaaau},
            {SPI_SHADER_PGM_CHKSUM_GS, 0xbbbbbbbbu},
            {0x234u, 0xccccccccu},
        };
        ShaderSpecialRegs front_specials{}, back_specials{};
        Shader front{};
        front.type = 4; // GS front
        front.code = reinterpret_cast<const void*>(0x123456789a00ull);
        front.sh_registers = front_regs;
        front.num_sh_registers = (uint8_t)(sizeof(front_regs) / sizeof(front_regs[0]));
        front.specials = &front_specials;
        Shader back{};
        back.type = 6; // GS back
        back.code = reinterpret_cast<const void*>(0x20c0000000ull);
        back.sh_registers = back_regs;
        back.num_sh_registers = (uint8_t)(sizeof(back_regs) / sizeof(back_regs[0]));
        back.user_data = reinterpret_cast<ShaderUserData*>(0x12345678ull);
        back.specials = &back_specials;

        SizeAlign requirements{0xdeadbeefull, 0xdeadbeefull};
        uint64_t fused_rc = fused_size_320((uint64_t)(uintptr_t)&requirements,
                                           (uint64_t)(uintptr_t)&front,
                                           (uint64_t)(uintptr_t)&back, 0, 0, 0);
        CHECK(fused_rc == 0 && requirements.size == sizeof(back_regs) && requirements.align == 4,
              "fused-shader size query reserves one copied SH-register array");

        ShaderRegister scratch[sizeof(back_regs) / sizeof(back_regs[0])]{};
        Shader fused{};
        fused_rc = fuse_halves((uint64_t)(uintptr_t)&fused, (uint64_t)(uintptr_t)&front,
                               (uint64_t)(uintptr_t)&back, (uint64_t)(uintptr_t)scratch, 0, 0);
        CHECK(fused_rc == 0 && fused.type == 2 && fused.sh_registers == scratch,
              "GS halves produce a fused GS backed by caller scratch");
        CHECK(fused.user_data == nullptr && fused.code == back.code && fused.specials == back.specials,
              "fused shader inherits the back half but clears user data");
        CHECK(scratch[0].value == 0x3456789au && scratch[1].value == 0xabcdef12u,
              "GS fusion patches the front program address into ES registers");
        CHECK(scratch[2].value == 0x11111111u && scratch[3].value == 0x22222222u &&
              scratch[4].value == 0xccccccccu,
              "GS fusion replaces both checksums without disturbing other back registers");
        CHECK(back_regs[0].value == 0 && back_regs[2].value == 0xaaaaaaaau,
              "GS fusion leaves the source back-half register array unchanged");
        CHECK(prosper_agc_fused_back_header_for_front(
                  reinterpret_cast<uint64_t>(front.code)) == &back,
              "GS fusion publishes the back-half body for the bound front address");
        CHECK(prosper_agc_shader_continuation_for_code(
                  reinterpret_cast<uint64_t>(front.code)) ==
                  reinterpret_cast<uint64_t>(back.code),
              "GS fusion retains the separately allocated back-program continuation");

        ShaderRegister hs_regs[] = {
            {SPI_SHADER_PGM_LO_LS, 0},
            {SPI_SHADER_PGM_LO_LS + 1u, 0x11223300u},
        };
        Shader hs_front{};
        hs_front.type = 5; // HS front
        hs_front.code = reinterpret_cast<const void*>(0x445566778800ull);
        Shader hs_back{};
        hs_back.type = 7; // HS back
        hs_back.sh_registers = hs_regs;
        hs_back.num_sh_registers = 2;
        Shader hs_fused{};
        fused_rc = fuse_halves_old((uint64_t)(uintptr_t)&hs_fused,
                                   (uint64_t)(uintptr_t)&hs_front,
                                   (uint64_t)(uintptr_t)&hs_back, 0, 0, 0);
        CHECK(fused_rc == 0 && hs_fused.type == 3 && hs_fused.sh_registers == hs_regs &&
              hs_regs[0].value == 0x55667788u && hs_regs[1].value == 0x11223344u,
              "older fusion alias supports HS halves and patches LS registers in place");

        Shader wrong{};
        wrong.type = 1;
        requirements = {0xdeadbeefull, 0xdeadbeefull};
        fused_rc = fused_size((uint64_t)(uintptr_t)&requirements,
                              (uint64_t)(uintptr_t)&front,
                              (uint64_t)(uintptr_t)&wrong, 0, 0, 0);
        CHECK(fused_rc == 0x8a6c0008ull && requirements.size == 0xdeadbeefull,
              "mismatched shader halves are rejected without writing requirements");
        fused_rc = fuse_halves(0, (uint64_t)(uintptr_t)&front,
                               (uint64_t)(uintptr_t)&back, 0, 0, 0);
        CHECK(fused_rc == kAgcErrInvalidArg, "null fused-shader output is rejected");
    }

    // Cobra's eboot wrapper allocates exactly 32 ShaderRegisters, calls dbOlWdppb4o with
    // (out, producer type 2, pixel type 1), then advertises all 32 to PatchAddRegisters. A success
    // stub left most of the stack array unwritten, so coincidental offsets became real Cx writes.
    if (create_interp && create_interp_320) {
        Shader producer{}; producer.type = 2;
        Shader pixel{}; pixel.type = 1;
        ShaderRegister regs[32];
        for (auto& reg : regs) reg = {0xDEADBEEFu, 0xA5A5A5A5u};
        uint64_t interp_rc = create_interp((uint64_t)(uintptr_t)regs,
                                           (uint64_t)(uintptr_t)&producer,
                                           (uint64_t)(uintptr_t)&pixel, 0, 0, 0);
        bool complete = interp_rc == 0;
        for (uint32_t i = 0; i < 32; ++i)
            complete = complete && regs[i].offset == prosper::agc::Pm4::SPI_PS_INPUT_CNTL_0 + i &&
                       regs[i].value == 0;
        CHECK(complete, "Cobra interpolant builder initializes all 32 advertised Cx records");
    }

    // The older HV4j ABI initializes the full array to the identity PARAM selection when no
    // pixel shader is supplied. It does this even if the producer declares output semantics;
    // the producer's declarations do not become an implicit consumer-input list.
    if (create_interp_old) {
        using namespace prosper::agc::Pm4;
        Shader producer{};
        producer.type = 2;
        producer.num_output_semantics = 5;
        ShaderRegister regs[32];
        for (auto& reg : regs) reg = {0xDEADBEEFu, 0xA5A5A5A5u};
        uint64_t interp_rc = create_interp_old((uint64_t)(uintptr_t)regs,
                                               (uint64_t)(uintptr_t)&producer,
                                               0, 0, 0, 0);
        bool identity = interp_rc == 0;
        for (uint32_t i = 0; i < 32; ++i)
            identity = identity && regs[i].offset == SPI_PS_INPUT_CNTL_0 + i &&
                       regs[i].value == i;
        CHECK(identity, "older interpolant ABI writes all 32 identity controls without a PS");

        for (auto& reg : regs) reg = {0xDEADBEEFu, 0xA5A5A5A5u};
        interp_rc = create_interp_old((uint64_t)(uintptr_t)regs, 0, 0, 0, 0, 0);
        identity = interp_rc == 0;
        for (uint32_t i = 0; i < 32; ++i)
            identity = identity && regs[i].offset == SPI_PS_INPUT_CNTL_0 + i &&
                       regs[i].value == i;
        CHECK(identity, "older no-PS ABI does not read a producer shader");

        Shader pixel{};
        pixel.type = 1;
        for (auto& reg : regs) reg = {0xDEADBEEFu, 0xA5A5A5A5u};
        interp_rc = create_interp_old((uint64_t)(uintptr_t)regs,
                                      (uint64_t)(uintptr_t)&producer,
                                      (uint64_t)(uintptr_t)&pixel, 0, 0, 0);
        identity = interp_rc == 0;
        for (uint32_t i = 0; i < 32; ++i)
            identity = identity && regs[i].offset == SPI_PS_INPUT_CNTL_0 + i &&
                       regs[i].value == i;
        CHECK(identity, "older interpolant ABI writes identity controls for a zero-input PS");

        // An explicit consumer input still uses the current semantic resolution. Only the
        // unconsumed tail comes from the older ABI's identity initialization.
        uint32_t input_semantic = 7;
        pixel.input_semantics = &input_semantic;
        pixel.num_input_semantics = 1;
        producer.num_output_semantics = 0;
        for (auto& reg : regs) reg = {0xDEADBEEFu, 0xA5A5A5A5u};
        interp_rc = create_interp_old((uint64_t)(uintptr_t)regs,
                                      (uint64_t)(uintptr_t)&producer,
                                      (uint64_t)(uintptr_t)&pixel, 0, 0, 0);
        bool tail_identity = interp_rc == 0 && regs[0].offset == SPI_PS_INPUT_CNTL_0 &&
                             regs[0].value == 0x20u;
        for (uint32_t i = 1; i < 32; ++i)
            tail_identity = tail_identity && regs[i].offset == SPI_PS_INPUT_CNTL_0 + i &&
                            regs[i].value == i;
        CHECK(tail_identity, "older interpolant ABI retains explicit input and initializes its tail");
    }

    size_t count0 = prosper_agc_shader_count();

    Shader bad{};
    bad.file_header = 0;
    bad.version = 0;
    bad.code = reinterpret_cast<const void*>(0x11111111ull);
    bad.cx_registers = reinterpret_cast<ShaderRegister*>(0x10ull);
    bad.sh_registers = reinterpret_cast<ShaderRegister*>(0x20ull);
    bad.specials = reinterpret_cast<void*>(0x30ull);
    bad.input_semantics = reinterpret_cast<void*>(0x40ull);
    bad.output_semantics = reinterpret_cast<void*>(0x50ull);

    Shader* dst = reinterpret_cast<Shader*>(0x12345678ull);
    uint64_t rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&bad),
                                0x1000, 0, 0, 0);
    CHECK(rc == kAgcErrInvalidArg, "invalid shader header is rejected");
    CHECK(dst == reinterpret_cast<Shader*>(0x12345678ull), "invalid shader does not write *dst");
    CHECK(bad.code == reinterpret_cast<const void*>(0x11111111ull), "invalid shader does not overwrite code");
    CHECK(bad.cx_registers == reinterpret_cast<ShaderRegister*>(0x10ull) &&
          bad.sh_registers == reinterpret_cast<ShaderRegister*>(0x20ull) &&
          bad.specials == reinterpret_cast<void*>(0x30ull) &&
          bad.input_semantics == reinterpret_cast<void*>(0x40ull) &&
          bad.output_semantics == reinterpret_cast<void*>(0x50ull),
          "invalid shader does not relocate pointer fields");
    CHECK(prosper_agc_shader_count() == count0, "invalid shader does not enter registry");

    Shader good{};
    good.file_header = 0x34333231u; // '1234'
    good.version = 0x18u;
    good.shader_size = 64;
    good.type = 1;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&good),
                       0x2000, 0, 0, 0);
    CHECK(rc == 0, "valid minimal shader header succeeds");
    CHECK(dst == &good, "valid shader writes *dst");
    CHECK(good.code == reinterpret_cast<const void*>(0x2000ull), "valid shader stores code pointer");
    CHECK(prosper_agc_shader_count() == count0 + 1, "valid shader enters registry");

    // Sonic Origins recycles shader-header allocations. A new blob at an address seen by an earlier
    // CreateShader call once kept its raw 0x70/0x78 self-relative register pointers because relocation
    // was guarded by header address alone, then crashed while patching the PGM pair. Drive two distinct
    // blob lifetimes through the same storage and require both to relocate and patch normally.
    alignas(Shader) unsigned char recycled_storage[256]{};
    auto* recycled = reinterpret_cast<Shader*>(recycled_storage);
    auto* recycled_regs = reinterpret_cast<ShaderRegister*>(recycled_storage + 0x80);
    const uintptr_t raw_sh_offset = reinterpret_cast<uintptr_t>(recycled_regs) -
                                    reinterpret_cast<uintptr_t>(&recycled->sh_registers);
    auto prepare_recycled = [&] {
        *recycled = {};
        recycled->file_header = 0x34333231u;
        recycled->version = 0x18u;
        recycled->header_size = sizeof(recycled_storage);
        recycled->shader_size = 64;
        recycled->type = 2;
        recycled->num_sh_registers = 2;
        recycled->sh_registers = reinterpret_cast<ShaderRegister*>(raw_sh_offset);
        recycled_regs[0] = {prosper::agc::Pm4::SPI_SHADER_PGM_LO_ES, 0};
        recycled_regs[1] = {prosper::agc::Pm4::SPI_SHADER_PGM_HI_ES, 0};
    };
    prepare_recycled();
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(recycled),
                       0x1234567800ull, 0, 0, 0);
    CHECK(rc == 0 && dst == recycled && recycled->sh_registers == recycled_regs,
          "first shader lifetime relocates its self-relative register pointer");
    CHECK(recycled_regs[0].value == 0x12345678u,
          "first shader lifetime patches the program base");
    prepare_recycled();
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(recycled),
                       0x2345678900ull, 0, 0, 0);
    CHECK(rc == 0 && dst == recycled && recycled->sh_registers == recycled_regs,
          "recycled shader allocation relocates the new header again");
    CHECK(recycled_regs[0].value == 0x23456789u,
          "recycled shader allocation patches the new program base");

    auto walks = [] {
        uint64_t lookups = 0, fallbacks = 0;
        prosper_agc_shader_index_stats(&lookups, &fallbacks);
        return fallbacks;
    };
    // Under PROSPER_NO_AGC_SHADER_INDEX=1 -- the A/B arm, which nothing in CI sets but somebody will
    // eventually run the suite under -- the resolution returns before any counter moves, so every
    // "without walking" arm below would fail for a reason that is the point of that switch rather
    // than a defect. Detect it by whether a lookup advances the lookup counter, and report those
    // arms as inapplicable instead of red.
    const bool indexed = [] {
        uint64_t before = 0, after = 0, ignored_fallbacks = 0;
        prosper_agc_shader_index_stats(&before, &ignored_fallbacks);
        (void)prosper_agc_shader_header_for_code(0x2000ull);
        prosper_agc_shader_index_stats(&after, &ignored_fallbacks);
        return after > before;
    }();
    if (!indexed)
        printf("  [note] PROSPER_NO_AGC_SHADER_INDEX is set: the walk-count arms do not apply\n");

    // #3407: the registry lookup is indexed by code address instead of walked. `build_stage_table`
    // calls it two to four times per DRAW, so the walk made every warm frame pay for every shader
    // the title had ever created; a GTA V profile put it at 2.27% of the render thread.
    //
    // The index is NOT exactly equivalent to the walk and does not claim to be -- `hle_agc.cpp`
    // states the residual it cannot see. What these assertions pin is everything else: that a
    // bucket is scanned in full against the live `code` field, that a bucket with no live match
    // falls through to the walk, and that the walk's answer is filed so the fallback does not
    // become permanent. Two of the three can only be observed through the fallback COUNTER, because
    // with the fallback in place neither defect changes an answer.
    {
        auto agrees = [](uint64_t address) {
            return prosper_agc_shader_header_for_code(address) ==
                   prosper_agc_shader_header_for_code_scan(address);
        };
        // The repoint machinery cannot change the ANSWER -- a slot filed under a stale address is
        // rescued by the walk fallback -- so the only observable it has is whether the fallback had
        // to run, and a guard that asserts on returned pointers alone passes against an index that
        // has silently degenerated into the walk it replaced.
        CHECK(prosper_agc_shader_header_for_code(0x2000ull) == &good,
              "indexed lookup resolves a plain registration by its code address");
        CHECK(prosper_agc_shader_header_for_code(0x2345678900ull) ==
                  reinterpret_cast<const void*>(recycled),
              "indexed lookup resolves the live code of a recycled header allocation");
        CHECK(prosper_agc_shader_header_for_code(0x1234567800ull) == nullptr,
              "the superseded code address of a recycled header resolves to nothing");
        CHECK(prosper_agc_shader_header_for_code(0x9999999900ull) == nullptr,
              "an address no shader was ever registered at resolves to nothing");
        CHECK(agrees(0x2000ull) && agrees(0x2345678900ull) && agrees(0x1234567800ull) &&
                  agrees(0x9999999900ull) && agrees(0x1000ull),
              "indexed lookup agrees with the registry walk");

        const uint64_t before = walks();
        CHECK(prosper_agc_shader_header_for_code(0x2345678900ull) ==
                      reinterpret_cast<const void*>(recycled) &&
                  prosper_agc_shader_header_for_code(0x2000ull) == &good,
              "a recycled and a plain registration resolve");
        CHECK(!indexed || walks() == before, "...from the index, without walking");

        // `_headers_for_code` is deliberately NOT indexed, so this is a contract check on the walk
        // rather than a guard on the index: both registrations of the recycled allocation read the
        // same live code, so both must be enumerated, in registration order.
        const void* headers[4] = {};
        const size_t total = prosper_agc_shader_headers_for_code(0x2345678900ull, headers, 4);
        CHECK(total == 2 && headers[0] == reinterpret_cast<const void*>(recycled) &&
                  headers[1] == reinterpret_cast<const void*>(recycled),
              "both registrations of one recycled allocation enumerate, in registration order");
        CHECK(prosper_agc_shader_headers_for_code(0x1234567800ull, headers, 4) == 0,
              "the superseded code address enumerates nothing");
    }

    // The defect the block above did NOT catch, built by hand because nothing in this file
    // produces it: a shader header is GUEST memory, and its `code` field can change after
    // CreateShader filed it. The registry walk reads that field live on every entry; an index can
    // only file a header under the value it carried at registration, so it must treat a bucket that
    // yields no live match as "no answer" and fall through to the walk.
    //
    // The first revision did not. It took the bucket's front unchecked, so a rewritten header
    // resolved to nullptr, `build_stage_table` returned no resource table, and the draws using that
    // program were dropped: *Blue Prince*'s Mount Holly entrance hall went black on 3 runs of 3
    // while the same binary under PROSPER_NO_AGC_SHADER_INDEX=1 rendered it. Both arms below fail
    // against that revision and neither fails against the walk.
    {
        // static storage: the registry is append-only and never cleared, and everything after this
        // point that walks it dereferences `h->code`. A block-scoped header would be a dangling
        // read the moment this scope ends, and the realistic symptom is reused stack bytes
        // producing a false match rather than a crash.
        static Shader rewritten{};
        rewritten.file_header = 0x34333231u;
        rewritten.version = 0x18u;
        rewritten.shader_size = 64;
        rewritten.type = 1;
        dst = nullptr;
        rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&rewritten),
                           0x5100ull, 0, 0, 0);
        CHECK(rc == 0 && rewritten.code == reinterpret_cast<const void*>(0x5100ull),
              "a shader registered at a fresh code address");
        CHECK(prosper_agc_shader_header_for_code(0x5100ull) == &rewritten,
              "...resolves there before its header is touched");

        // The guest rewrites the field prosper filed it under. No re-registration follows.
        rewritten.code = reinterpret_cast<const void*>(0x5200ull);
        uint64_t walks_before = 0, walks_after = 0, ignored = 0;
        prosper_agc_shader_index_stats(&ignored, &walks_before);
        CHECK(prosper_agc_shader_header_for_code(0x5200ull) == &rewritten,
              "a header whose code was rewritten after registration still resolves");
        prosper_agc_shader_index_stats(&ignored, &walks_after);
        // ...and the FIRST such resolution is the one that walks, because no bucket can hold it.
        CHECK(!indexed || walks_after == walks_before + 1,
              "...because the index could not answer it");
        // The walk's answer is filed, so the next reference is O(1) again. Without that heal the
        // fallback is not self-limiting and every later draw using this program walks the whole
        // registry -- correct, and exactly the cost this index exists to remove.
        prosper_agc_shader_index_stats(&ignored, &walks_before);
        CHECK(prosper_agc_shader_header_for_code(0x5200ull) == &rewritten,
              "...and resolves again on the next reference");
        prosper_agc_shader_index_stats(&ignored, &walks_after);
        CHECK(!indexed || walks_after == walks_before,
              "...from the index that time, not by walking again");
        CHECK(prosper_agc_shader_header_for_code(0x5200ull) ==
                  prosper_agc_shader_header_for_code_scan(0x5200ull),
              "...by the same answer the registry walk gives");
        CHECK(prosper_agc_shader_header_for_code(0x5100ull) == nullptr &&
                  prosper_agc_shader_header_for_code_scan(0x5100ull) == nullptr,
              "...and its registration address resolves to nothing, as the walk says");

        // The same hazard one slot along: two headers share a code address and the LATER one is
        // rewritten away. A bucket end taken unchecked now names a header that no longer matches,
        // where the walk simply continues to the next entry.
        static Shader shared_first{}, shared_second{};
        for (Shader* each : {&shared_first, &shared_second}) {
            *each = {};
            each->file_header = 0x34333231u;
            each->version = 0x18u;
            each->shader_size = 64;
            each->type = 1;
        }
        dst = nullptr;
        rc = create_shader(reinterpret_cast<uint64_t>(&dst),
                           reinterpret_cast<uint64_t>(&shared_first), 0x5300ull, 0, 0, 0);
        const bool first_ok = rc == 0;
        dst = nullptr;
        rc = create_shader(reinterpret_cast<uint64_t>(&dst),
                           reinterpret_cast<uint64_t>(&shared_second), 0x5300ull, 0, 0, 0);
        CHECK(first_ok && rc == 0 &&
                  prosper_agc_shader_header_for_code(0x5300ull) == &shared_second,
              "two headers at one code address resolve to the LAST registration: the first one's "
              "program is gone");
        shared_second.code = reinterpret_cast<const void*>(0x5400ull);
        CHECK(prosper_agc_shader_header_for_code(0x5300ull) == &shared_first,
              "rewriting the second away resolves to the first, not to nothing");
        // With the walk fallback in place this arrangement can no longer produce a WRONG answer,
        // so the end-unchecked defect survives here only as cost: the bucket's end is now
        // permanently stale, the heal has nothing new to file, and every reference to this address
        // walks the whole registry forever. The count is the only thing that can say so.
        prosper_agc_shader_index_stats(&ignored, &walks_before);
        CHECK(prosper_agc_shader_header_for_code(0x5300ull) == &shared_first,
              "...on every later reference too");
        prosper_agc_shader_index_stats(&ignored, &walks_after);
        CHECK(!indexed || walks_after == walks_before,
              "...from the index, because the whole bucket is scanned rather than just its end");
        CHECK(prosper_agc_shader_header_for_code(0x5300ull) ==
                      prosper_agc_shader_header_for_code_scan(0x5300ull) &&
                  prosper_agc_shader_header_for_code(0x5400ull) ==
                      prosper_agc_shader_header_for_code_scan(0x5400ull),
              "...and both addresses still agree with the registry walk");
    }

    // #719: UE4 pixel shaders use buffer_load_format_* for structured/material data too. The
    // dynamic V# fold is stage-agnostic; build_stage_table must retain its result for PS instead of
    // discarding it under the old "PS has no vertex fetch" assumption. Otherwise the recompiler
    // silently accesses its legacy binding 2, which the PS table does not provide.
    const uint32_t pixel_buffer_fetch[] = {
        0xBE8803FFu, 0x00020000u,   // s_mov_b32 s8, 0x20000 (V# base low)
        0xBE8903FFu, 0x00100000u,   // s_mov_b32 s9, 0x00100000 (stride 16)
        0xBE8A03C0u,                // s_mov_b32 s10, 64 records
        0xBE8B0380u,                // s_mov_b32 s11, 0 (format defaults conservatively)
        0xE0002000u, 0x80020100u,   // pc=6: buffer_load_format_x v1, v0, s[8:11], 0 idxen
        0xBF810000u,                // s_endpgm
    };
    Shader pixel{};
    pixel.file_header = 0x34333231u;
    pixel.version = 0x18u;
    pixel.shader_size = sizeof(pixel_buffer_fetch);
    pixel.type = 1;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&pixel),
                       reinterpret_cast<uint64_t>(pixel_buffer_fetch), 0, 0, 0);
    CHECK(rc == 0 && dst == &pixel, "pixel buffer-fetch shader enters the AGC registry");
    prosper::gpu::GpuState empty_state;
    auto pixel_table = prosper::gpu::build_stage_table(
        empty_state, reinterpret_cast<uint64_t>(pixel_buffer_fetch), true, 4);
    const prosper::gpu::ShaderResource* pixel_buffer = pixel_table
        ? pixel_table->by_fetch_pc(6) : nullptr;
    CHECK(pixel_buffer && pixel_buffer->cls == prosper::gpu::ResourceClass::ConstantBuffer &&
          pixel_buffer->gpu_addr == 0x20000u && pixel_buffer->stride == 16u &&
          pixel_buffer->direct_vsharp_sh_register_base ==
              prosper::gpu::ShaderResource::kDirectVSharpOriginAmbiguous,
          "shader-constructed pixel V# keeps its resource but no fabricated raw SH origin");

    // A scalar S_BUFFER addresses BYTES inside the V#'s own footprint, so its bound can never
    // exceed it (#2528). Exercise the graphics build_stage_table mirror with the shape that used to
    // be read the other way: four stride-1 records are four bytes total, so exactly ONE scalar dword
    // is addressable and the staged binding stays four bytes. Reading NUM_RECORDS as a dword count
    // would stage 16 bytes here and let the next three dword addresses read unrelated host memory.
    // Keeping this on the real stage-table path prevents compute-only metadata from passing tests
    // while graphics silently stages a different range.
    alignas(16) static uint32_t narrow_scalar_backing[4] = {
        0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u,
    };
    const uint64_t narrow_scalar_base =
        reinterpret_cast<uint64_t>(narrow_scalar_backing);
    uint32_t narrow_scalar_shader[] = {
        0xBE9803FFu, static_cast<uint32_t>(narrow_scalar_base),
        0xBE9903FFu,
        (static_cast<uint32_t>(narrow_scalar_base >> 32) & 0xffffu) | (1u << 16),
        0xBE9A0384u,                // s_mov_b32 s26, 4 records
        0xBE9B0380u,                // s_mov_b32 s27, 0
        0xF428000Cu, 0xFA000000u,   // pc6: s_buffer_load_dwordx4 s[0:3],s[24:27],0
        0xBF810000u,
    };
    Shader narrow_scalar{};
    narrow_scalar.file_header = 0x34333231u;
    narrow_scalar.version = 0x18u;
    narrow_scalar.shader_size = sizeof(narrow_scalar_shader);
    narrow_scalar.type = 2;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst),
                       reinterpret_cast<uint64_t>(&narrow_scalar),
                       reinterpret_cast<uint64_t>(narrow_scalar_shader), 0, 0, 0);
    CHECK(rc == 0 && dst == &narrow_scalar,
          "stride-1 scalar-buffer shader enters the AGC registry");
    auto narrow_scalar_table = prosper::gpu::build_stage_table(
        empty_state, reinterpret_cast<uint64_t>(narrow_scalar_shader), false, 1);
    const prosper::gpu::ShaderResource* narrow_scalar_resource = narrow_scalar_table
        ? narrow_scalar_table->by_fetch_pc(6u) : nullptr;
    CHECK(narrow_scalar_resource && narrow_scalar_resource->size == 4u &&
              narrow_scalar_resource->stride == 1u &&
              narrow_scalar_resource->scalar_buffer_dword_count == 1u &&
              prosper::gpu::shader_resource_buffer_binding_bytes(
                  *narrow_scalar_resource) == 4u,
          "graphics stage table bounds scalar dwords by the V# byte footprint");

    // #4585: a V# loaded by a RAW immediate-wide data load (its words are also read numerically)
    // carries no recompiler SRT tag, so its consumers can resolve only by pc. The fold keyed the
    // descriptor by the load immediate anyway and published a resource no consumer could reach;
    // every s_buffer_load reading it was then refused as unresolved-cbuf.
    alignas(16) static uint32_t untagged_payload[32]{};
    alignas(16) static uint32_t untagged_table[8]{};
    const uint64_t untagged_payload_addr = reinterpret_cast<uint64_t>(untagged_payload);
    untagged_table[4] = static_cast<uint32_t>(untagged_payload_addr);
    untagged_table[5] = static_cast<uint32_t>(untagged_payload_addr >> 32) & 0xffffu;
    untagged_table[6] = sizeof(untagged_payload);   // stride 0: NUM_RECORDS counts bytes
    untagged_table[7] = (22u << 12) | 0xfacu;
    const uint32_t untagged_shader[] = {
        0xF4080200u, 0xFA000010u,   // pc0: s_load_dwordx4 s[8:11], s[0:1], 0x10
        0x7E000208u,   // pc2: v_mov_b32 v0, s8 -- a numeric reader: raw-wide data
        0xF4200304u, 0xFA000000u,   // pc3: s_buffer_load_dword s12, s[8:11], 0x0
        0xF4200344u, 0xFA000040u,   // pc5: s_buffer_load_dword s13, s[8:11], 0x40
        0xBF810000u,
    };
    Shader untagged{};
    untagged.file_header = 0x34333231u;
    untagged.version = 0x18u;
    untagged.shader_size = sizeof(untagged_shader);
    untagged.type = 1;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&untagged),
                       reinterpret_cast<uint64_t>(untagged_shader), 0, 0, 0);
    CHECK(rc == 0 && dst == &untagged, "raw-wide V# pixel shader enters the AGC registry");
    prosper::gpu::GpuState untagged_state;
    const uint64_t untagged_table_addr = reinterpret_cast<uint64_t>(untagged_table);
    untagged_state.sh[prosper::agc::Pm4::SPI_SHADER_USER_DATA_PS_0] =
        static_cast<uint32_t>(untagged_table_addr);
    untagged_state.sh[prosper::agc::Pm4::SPI_SHADER_USER_DATA_PS_0 + 1] =
        static_cast<uint32_t>(untagged_table_addr >> 32);
    auto untagged_resources = prosper::gpu::build_stage_table(
        untagged_state, reinterpret_cast<uint64_t>(untagged_shader), true, 3);
    const auto untagged_cbuf = [&](uint32_t pc) -> const prosper::gpu::ShaderResource* {
        const auto* r = untagged_resources ? untagged_resources->by_fetch_pc(pc) : nullptr;
        return r && r->cls == prosper::gpu::ResourceClass::ConstantBuffer ? r : nullptr;
    };
    CHECK(untagged_cbuf(3u) && untagged_cbuf(3u)->gpu_addr == untagged_payload_addr,
          "the first consumer of an untagged raw-wide V# resolves by its pc");
    CHECK(untagged_cbuf(5u) && untagged_cbuf(5u)->gpu_addr == untagged_payload_addr,
          "...and so does the second");
    CHECK(!untagged_resources || !untagged_resources->by_srt_offset(0x10u) ||
              untagged_resources->by_srt_offset(0x10u)->gpu_addr != untagged_payload_addr,
          "no resource is keyed by an immediate the recompiler never tags");

    // #4584: a V# whose table key CLASHES is published key-less, so each scalar buffer load that
    // reads it resolves only through its own fetch_pc entry. Here a texture loaded from table A at
    // +0x20 holds key 0x20 first; the V# loaded from table B at the same +0x20 then clashes, and it is
    // read by two s_buffer_loads. Per-key dedupe published only the first consumer's entry and the
    // second was refused as unresolved-cbuf (Kena's title pixel shader has this shape).
    alignas(256) static uint8_t clash_texture_bytes[256]{};
    alignas(16) static uint32_t clash_payload[32]{};
    alignas(32) static uint32_t clash_table_a[24]{};   // T# at +0x20, S# at +0x40
    alignas(32) static uint32_t clash_table_b[16]{};   // V# at +0x20
    make_test_tsharp(clash_table_a + 8, reinterpret_cast<uint64_t>(clash_texture_bytes), 4, 4, 60);
    const uint64_t clash_payload_addr = reinterpret_cast<uint64_t>(clash_payload);
    clash_table_b[8] = static_cast<uint32_t>(clash_payload_addr);
    clash_table_b[9] = static_cast<uint32_t>(clash_payload_addr >> 32) & 0xffffu;
    clash_table_b[10] = sizeof(clash_payload);   // stride 0: NUM_RECORDS counts bytes
    clash_table_b[11] = (22u << 12) | 0xfacu;
    const uint32_t clash_shader[] = {
        0xF40C0304u, 0xFA000020u,   // pc0: s_load_dwordx8 s[12:19], s[8:9], 0x20   (T#, key 0x20)
        0xF4080504u, 0xFA000040u,   // pc2: s_load_dwordx4 s[20:23], s[8:9], 0x40   (S#)
        0xF0800F08u, 0x00A30000u,   // pc4: image_sample ..., s[12:19], s[20:23]
        0xF4080605u, 0xFA000020u,   // pc6: s_load_dwordx4 s[24:27], s[10:11], 0x20 (V#, key 0x20)
        0xF420070Cu, 0xFA000000u,   // pc8: s_buffer_load_dword s28, s[24:27], 0x0
        0xF420074Cu, 0xFA000040u,   // pc10: s_buffer_load_dword s29, s[24:27], 0x40
        0xBF810000u,
    };
    Shader clash{};
    clash.file_header = 0x34333231u;
    clash.version = 0x18u;
    clash.shader_size = sizeof(clash_shader);
    clash.type = 1;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&clash),
                       reinterpret_cast<uint64_t>(clash_shader), 0, 0, 0);
    CHECK(rc == 0 && dst == &clash, "clashed-key pixel shader enters the AGC registry");
    prosper::gpu::GpuState clash_state;
    constexpr uint32_t kClashPsUser = prosper::agc::Pm4::SPI_SHADER_USER_DATA_PS_0;
    const uint64_t clash_a = reinterpret_cast<uint64_t>(clash_table_a);
    const uint64_t clash_b = reinterpret_cast<uint64_t>(clash_table_b);
    clash_state.sh[kClashPsUser + 8] = static_cast<uint32_t>(clash_a);
    clash_state.sh[kClashPsUser + 9] = static_cast<uint32_t>(clash_a >> 32);
    clash_state.sh[kClashPsUser + 10] = static_cast<uint32_t>(clash_b);
    clash_state.sh[kClashPsUser + 11] = static_cast<uint32_t>(clash_b >> 32);
    auto clash_table = prosper::gpu::build_stage_table(
        clash_state, reinterpret_cast<uint64_t>(clash_shader), true, 3);
    const auto clash_cbuf = [&](uint32_t pc) -> const prosper::gpu::ShaderResource* {
        const auto* r = clash_table ? clash_table->by_fetch_pc(pc) : nullptr;
        return r && r->cls == prosper::gpu::ResourceClass::ConstantBuffer ? r : nullptr;
    };
    CHECK(clash_table && clash_table->by_srt_offset(0x20u) &&
              clash_table->by_srt_offset(0x20u)->cls == prosper::gpu::ResourceClass::Texture,
          "the texture holds key 0x20, so the V# loaded at the same immediate clashes");
    CHECK(clash_cbuf(8u) && clash_cbuf(8u)->gpu_addr == clash_payload_addr,
          "the clashed V#'s first consumer resolves by its pc");
    CHECK(clash_cbuf(10u) && clash_cbuf(10u)->gpu_addr == clash_payload_addr,
          "...and so does its second consumer");

    // #4167: a descriptor loaded through a scalar buffer has no SRT key. The RAW consumer must
    // resolve by its own PC after the load rewrites SRSRC. A matching metadata VertexBuffer with
    // no PC, or a dynamic format fetch with another PC, cannot replace that provenance.
    alignas(16) static uint32_t publication_payload[4] = {
        0x3f800000u, 0x40000000u, 0x40400000u, 0x40800000u,
    };
    alignas(16) static uint32_t distinct_publication_payload[4] = {
        0x40a00000u, 0x40c00000u, 0x40e00000u, 0x41000000u,
    };
    alignas(16) static uint32_t publication_descriptor[4];
    // #4179: CreateShader relocates small pointer fields as SDK self-relative offsets. Static
    // objects can also have absolute addresses below 4 GiB in a non-PIE executable, so provide a
    // real contiguous blob instead of relying on the host's placement of separate objects.
    struct PublicationShaderBlob {
        Shader shader;
        ShaderUserData user;
        uint16_t offsets[16];
    };
    static PublicationShaderBlob publication_blob{};
    auto& publication_shader = publication_blob.shader;
    auto& publication_user = publication_blob.user;
    auto& publication_offsets = publication_blob.offsets;
    for (auto& offset : publication_offsets) offset = 0xffffu;
    publication_offsets[8] = 4u; // metadata V# at user dword4 -> shader s[12:15]
    publication_user.direct_resource_offset = reinterpret_cast<uint16_t*>(
        reinterpret_cast<uintptr_t>(publication_offsets) -
        reinterpret_cast<uintptr_t>(&publication_user.direct_resource_offset));
    publication_user.direct_resource_count = 16u;
    static const uint32_t publication_code[] = {
        0xf4280604u, 0xfa000000u, // pc0: s_buffer_load_dwordx4 s[24:27],s[8:11],0
        0xe0300000u, 0x80060000u, // pc2: buffer_load_dword v0,off,s[24:27],0
        0xf80008cfu, 0x00000000u, // export the loaded word in the position components
        0xbf810000u,
    };
    static const uint32_t publication_format_code[] = {
        0xf4280604u, 0xfa000000u,
        0xe0000000u, 0x80060200u, // pc2: format fetch through the same loaded s[24:27]
        0xe0300000u, 0x80060000u, // pc4: independent raw consumer of that descriptor
        0xf80008cfu, 0x00000000u,
        0xbf810000u,
    };
    static Shader publication_format_shader{};
    publication_shader.file_header = publication_format_shader.file_header = 0x34333231u;
    publication_shader.version = publication_format_shader.version = 0x18u;
    publication_shader.type = publication_format_shader.type = 2u;
    publication_shader.user_data = reinterpret_cast<ShaderUserData*>(
        reinterpret_cast<uintptr_t>(&publication_user) -
        reinterpret_cast<uintptr_t>(&publication_shader.user_data));
    publication_shader.shader_size = sizeof(publication_code);
    publication_format_shader.shader_size = sizeof(publication_format_code);
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst),
                       reinterpret_cast<uint64_t>(&publication_shader),
                       reinterpret_cast<uint64_t>(publication_code), 0, 0, 0);
    CHECK(rc == 0 && dst == &publication_shader,
          "keyless buffer-publication shader enters the real AGC registry");
    CHECK(publication_shader.user_data == &publication_user,
          "publication shader relocates the exact fixture user-data pointer");
    CHECK(publication_user.direct_resource_offset == publication_offsets,
          "publication user data relocates the exact fixture offset-array pointer");
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst),
                       reinterpret_cast<uint64_t>(&publication_format_shader),
                       reinterpret_cast<uint64_t>(publication_format_code), 0, 0, 0);
    CHECK(rc == 0 && dst == &publication_format_shader,
          "two-consumer buffer-publication shader enters the real AGC registry");
    auto publication_vsharp = [](uint32_t* words, uint64_t base) {
        words[0] = static_cast<uint32_t>(base);
        words[1] = (static_cast<uint32_t>(base >> 32u) & 0xffffu) | (4u << 16u);
        words[2] = 4u;
        words[3] = (22u << 12u) | 0xfacu;
    };
    publication_vsharp(publication_descriptor, reinterpret_cast<uint64_t>(publication_payload));
    uint32_t metadata_descriptor[4];
    publication_vsharp(metadata_descriptor, reinterpret_cast<uint64_t>(publication_payload));
    prosper::gpu::GpuState publication_state;
    constexpr uint32_t kGsUser = prosper::agc::Pm4::SPI_SHADER_USER_DATA_GS_0;
    const uint64_t publication_table_addr = reinterpret_cast<uint64_t>(publication_descriptor);
    publication_state.sh[kGsUser] = static_cast<uint32_t>(publication_table_addr);
    publication_state.sh[kGsUser + 1u] = static_cast<uint32_t>(publication_table_addr >> 32u) & 0xffffu;
    publication_state.sh[kGsUser + 2u] = sizeof(publication_descriptor); // unstrided byte bound
    publication_state.sh[kGsUser + 3u] = (22u << 12u) | 0xfacu;
    for (uint32_t i = 0; i < 4u; ++i)
        publication_state.sh[kGsUser + 4u + i] = metadata_descriptor[i];
    auto publication_table = prosper::gpu::build_stage_table(
        publication_state, reinterpret_cast<uint64_t>(publication_code), false, 1);
    const auto* metadata_buffer = publication_table ? publication_table->by_sgpr_base(12u) : nullptr;
    const auto* published_buffer = publication_table ? publication_table->by_fetch_pc(2u) : nullptr;
    CHECK(metadata_buffer && metadata_buffer->cls == prosper::gpu::ResourceClass::VertexBuffer &&
              metadata_buffer->fetch_pc == UINT32_MAX &&
              metadata_buffer->gpu_addr == reinterpret_cast<uint64_t>(publication_payload),
          "metadata VertexBuffer keeps its original direct-SGPR provenance");
    CHECK(published_buffer && published_buffer != metadata_buffer &&
              published_buffer->gpu_addr == reinterpret_cast<uint64_t>(publication_payload) &&
              published_buffer->size == sizeof(publication_payload) && published_buffer->stride == 4u &&
              !prosper::gpu::recompile_vertex(publication_code, std::size(publication_code),
                                             publication_table.get()).empty(),
          "matching metadata VertexBuffer preserves the loaded raw consumer PC and compilation");
    publication_user.direct_resource_count = 0u;
    auto no_metadata_table = prosper::gpu::build_stage_table(
        publication_state, reinterpret_cast<uint64_t>(publication_code), false, 1);
    CHECK(no_metadata_table && no_metadata_table->by_fetch_pc(2u) &&
              !prosper::gpu::recompile_vertex(publication_code, std::size(publication_code),
                                             no_metadata_table.get()).empty(),
          "loaded raw consumer also compiles without an existing metadata buffer");
    publication_user.direct_resource_count = 16u;
    publication_vsharp(publication_descriptor,
                       reinterpret_cast<uint64_t>(distinct_publication_payload));
    auto distinct_table = prosper::gpu::build_stage_table(
        publication_state, reinterpret_cast<uint64_t>(publication_code), false, 1);
    CHECK(distinct_table && distinct_table->by_fetch_pc(2u) &&
              distinct_table->by_fetch_pc(2u)->gpu_addr ==
                  reinterpret_cast<uint64_t>(distinct_publication_payload) &&
              distinct_table->by_sgpr_base(12u) &&
              distinct_table->by_sgpr_base(12u)->gpu_addr ==
                  reinterpret_cast<uint64_t>(publication_payload) &&
              !prosper::gpu::recompile_vertex(publication_code, std::size(publication_code),
                                             distinct_table.get()).empty(),
          "different loaded memory never borrows the metadata buffer");
    publication_vsharp(publication_descriptor, reinterpret_cast<uint64_t>(publication_payload));
    auto two_consumer_table = prosper::gpu::build_stage_table(
        publication_state, reinterpret_cast<uint64_t>(publication_format_code), false, 1);
    CHECK(two_consumer_table && two_consumer_table->by_fetch_pc(2u) &&
              two_consumer_table->by_fetch_pc(2u)->cls == prosper::gpu::ResourceClass::VertexBuffer &&
              two_consumer_table->by_fetch_pc(4u) &&
              two_consumer_table->by_fetch_pc(4u)->gpu_addr ==
                  reinterpret_cast<uint64_t>(publication_payload) &&
              !prosper::gpu::recompile_vertex(publication_format_code,
                      std::size(publication_format_code), two_consumer_table.get()).empty(),
          "dynamic format fetch keeps its PC without discarding a second raw consumer");
    publication_state.sh[kGsUser] = publication_state.sh[kGsUser + 1u] = 0u;
    auto invalid_source_table = prosper::gpu::build_stage_table(
        publication_state, reinterpret_cast<uint64_t>(publication_code), false, 1);
    CHECK(invalid_source_table && !invalid_source_table->by_fetch_pc(2u) &&
              prosper::gpu::recompile_vertex(publication_code, std::size(publication_code),
                                             invalid_source_table.get()).empty(),
          "invalid scalar-buffer source refuses instead of substituting a metadata VertexBuffer");

    // An exactly-zero T# recovered from a descriptor table is an explicit null sampled image, not
    // a missing resource. Exercise build_stage_table itself: the production fix lives in its dynamic
    // image materialization loop, after resolve_dynamic_fetch has recovered the eight descriptor
    // words. The two mutations change the inputs at that same branch -- one T# word and the consuming
    // MIMG operation class -- so a helper-only or broad base-zero relaxation cannot satisfy the arm.
    alignas(256) static uint32_t null_image_table[20]{};
    const uint32_t null_image_sample_shader[] = {
        0xF40C0304u, 0xFA000020u,   // s_load_dwordx8 s[12:19], s[8:9], 0x20
        0xF4080504u, 0xFA000040u,   // s_load_dwordx4 s[20:23], s[8:9], 0x40
        0xF0800F08u, 0x00A30000u,   // pc=4: image_sample ..., s[12:19], s[20:23]
        0xBF810000u,
    };
    Shader null_image_sample{};
    null_image_sample.file_header = 0x34333231u;
    null_image_sample.version = 0x18u;
    null_image_sample.shader_size = sizeof(null_image_sample_shader);
    null_image_sample.type = 1;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst),
                       reinterpret_cast<uint64_t>(&null_image_sample),
                       reinterpret_cast<uint64_t>(null_image_sample_shader), 0, 0, 0);
    CHECK(rc == 0 && dst == &null_image_sample,
          "null-image sample shader enters the AGC registry");
    prosper::gpu::GpuState null_image_state;
    constexpr uint32_t kNullImagePsUser = prosper::agc::Pm4::SPI_SHADER_USER_DATA_PS_0;
    const uint64_t null_image_table_addr = reinterpret_cast<uint64_t>(null_image_table);
    null_image_state.sh[kNullImagePsUser + 8] =
        static_cast<uint32_t>(null_image_table_addr);
    null_image_state.sh[kNullImagePsUser + 9] =
        static_cast<uint32_t>(null_image_table_addr >> 32);
    auto null_image_resources = prosper::gpu::build_stage_table(
        null_image_state, reinterpret_cast<uint64_t>(null_image_sample_shader), true, 3);
    const prosper::gpu::ShaderResource* null_image =
        null_image_resources ? null_image_resources->by_fetch_pc(4) : nullptr;
    CHECK(null_image && null_image->cls == prosper::gpu::ResourceClass::Texture &&
              null_image->gpu_addr == 0 && null_image->size == 0 &&
              null_image->srt_offset == UINT32_MAX,
          "exact all-zero table T# materializes as an exact-PC null sampled image");

    // #4592: a base-zero T# whose four DST_SEL fields (dword 3, bits 11:0) are all SQ_SEL_0
    // returns the constant 0 in every channel, whatever its other words hold -- observably the
    // all-zero null. Kena binds one with format/extent bits set and a V#-shaped upper half.
    null_image_table[9] = 0x00fff000u;
    null_image_table[10] = 0x06f00000u;
    null_image_table[12] = 0x20e1e000u;
    null_image_table[13] = 0x00100044u;
    null_image_table[14] = 0x000000fcu;
    null_image_table[15] = 0x0004dfacu;
    auto constant_zero_resources = prosper::gpu::build_stage_table(
        null_image_state, reinterpret_cast<uint64_t>(null_image_sample_shader), true, 3);
    const prosper::gpu::ShaderResource* constant_zero =
        constant_zero_resources ? constant_zero_resources->by_fetch_pc(4) : nullptr;
    CHECK(constant_zero && constant_zero->cls == prosper::gpu::ResourceClass::Texture &&
              constant_zero->gpu_addr == 0 && constant_zero->size == 0,
          "a base-zero T# with constant-zero selectors is the same null sampled image");
    // A base-zero T# that selects a memory channel still names address zero: fail-visible.
    for (uint32_t selectors : {0xfacu, 0x004u, 0xe00u}) {
        null_image_table[11] = selectors;
        auto selecting_resources = prosper::gpu::build_stage_table(
            null_image_state, reinterpret_cast<uint64_t>(null_image_sample_shader), true, 3);
        CHECK(!selecting_resources || !selecting_resources->by_fetch_pc(4),
              "a base-zero T# that selects a memory channel keeps a malformed image fail-visible");
    }
    // DST_SEL_W = SQ_SEL_1 returns a constant ONE, which the zero-filled dummy cannot express.
    null_image_table[11] = 0x200u;
    auto constant_one_resources = prosper::gpu::build_stage_table(
        null_image_state, reinterpret_cast<uint64_t>(null_image_sample_shader), true, 3);
    CHECK(!constant_one_resources || !constant_one_resources->by_fetch_pc(4),
          "a base-zero T# with a constant-one selector stays fail-visible");
    null_image_table[11] = 0u;
    // image_get_resinfo returns the descriptor's dimensions, not texels: DST_SEL does not apply,
    // so Kena's words (1 x 7105) must not be answered by the 1x1 dummy. The exact all-zero T#,
    // which describes a 1x1 image itself, keeps its null.
    static const uint32_t null_image_resinfo_shader[] = {
        0xF40C0304u, 0xFA000020u,   // s_load_dwordx8 s[12:19], s[8:9], 0x20
        0xF4080504u, 0xFA000040u,   // s_load_dwordx4 s[20:23], s[8:9], 0x40
        0xF0380F08u, 0x00A30000u,   // pc=4: image_get_resinfo (opcode 0x0e), s[12:19]
        0xBF810000u,
    };
    static Shader null_image_resinfo{};
    null_image_resinfo.file_header = 0x34333231u;
    null_image_resinfo.version = 0x18u;
    null_image_resinfo.shader_size = sizeof(null_image_resinfo_shader);
    null_image_resinfo.type = 1;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst),
                       reinterpret_cast<uint64_t>(&null_image_resinfo),
                       reinterpret_cast<uint64_t>(null_image_resinfo_shader), 0, 0, 0);
    CHECK(rc == 0 && dst == &null_image_resinfo, "resinfo null-image shader enters the registry");
    auto resinfo_constant = prosper::gpu::build_stage_table(
        null_image_state, reinterpret_cast<uint64_t>(null_image_resinfo_shader), true, 3);
    CHECK(!resinfo_constant || !resinfo_constant->by_fetch_pc(4),
          "a resinfo query on a constant-zero-selector T# stays fail-visible");
    std::fill(std::begin(null_image_table) + 8, std::begin(null_image_table) + 16, 0u);
    auto resinfo_all_zero = prosper::gpu::build_stage_table(
        null_image_state, reinterpret_cast<uint64_t>(null_image_resinfo_shader), true, 3);
    CHECK(resinfo_all_zero && resinfo_all_zero->by_fetch_pc(4) &&
              resinfo_all_zero->by_fetch_pc(4)->gpu_addr == 0,
          "a resinfo query on the exact all-zero T# keeps its null");

    const uint32_t null_image_store_shader[] = {
        0xF40C0304u, 0xFA000020u,   // same exact all-zero T# load
        0xF4080504u, 0xFA000040u,
        0xF0200F08u, 0x00030004u,   // pc=4: image_store ..., s[12:19]
        0xBF810000u,
    };
    Shader null_image_store{};
    null_image_store.file_header = 0x34333231u;
    null_image_store.version = 0x18u;
    null_image_store.shader_size = sizeof(null_image_store_shader);
    null_image_store.type = 1;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst),
                       reinterpret_cast<uint64_t>(&null_image_store),
                       reinterpret_cast<uint64_t>(null_image_store_shader), 0, 0, 0);
    CHECK(rc == 0 && dst == &null_image_store,
          "null-image storage mutation enters the AGC registry");
    auto null_store_resources = prosper::gpu::build_stage_table(
        null_image_state, reinterpret_cast<uint64_t>(null_image_store_shader), true, 3);
    CHECK(!null_store_resources || !null_store_resources->by_fetch_pc(4),
          "same-site image_store mutation does not turn a null write into a sampled-image bind");

    // #4775: an UNUSABLE T# read only by an instruction the program can skip binds the same null
    // image instead of refusing the program. Kena's lighting pixel program samples one of four T#s
    // in a switch; the slots of the arms a draw never takes hold stale ring bytes, and whether those
    // passed the descriptor screen decided admission run to run. The words below are one such slot
    // from a live run (two V#s: TYPE 0, so `bad-image-type`). Each arm changes ONE input at the same
    // branch -- the program's control flow, the operation class, or the descriptor's usability -- so
    // neither "always null a bad T#" nor "never" can satisfy all of them.
    alignas(256) static uint32_t skippable_table[20]{};
    static const uint32_t kKenaStaleSlot[8] = {0x411f72c0u, 0x00100042u, 0x00000023u, 0x0004dfacu,
                                               0x0104f1e0u, 0x00100041u, 0x00000009u, 0x0004dfacu};
    std::copy(std::begin(kKenaStaleSlot), std::end(kKenaStaleSlot), skippable_table + 8);
    static const uint32_t skippable_sample_shader[] = {
        0xF40C0304u, 0xFA000020u,   // pc0: s_load_dwordx8 s[12:19], s[8:9], 0x20
        0xF4080504u, 0xFA000040u,   // pc2: s_load_dwordx4 s[20:23], s[8:9], 0x40
        0xBF068000u,   // pc4: s_cmp_eq_u32 s0, 0
        0xBF850002u,   // pc5: s_cbranch_scc1 -> pc8
        0xF0800F08u, 0x00A30000u,   // pc6: image_sample v[8:11], ..., s[12:19], s[20:23]
        0xF800180Fu, 0x0B0A0908u,   // pc8: exp mrt0 v8, v9, v10, v11 done vm
        0xBF810000u,   // pc10: s_endpgm
    };
    static const uint32_t skippable_store_shader[] = {
        0xF40C0304u, 0xFA000020u, 0xF4080504u, 0xFA000040u,
        0xBF068000u, 0xBF850002u, 0xF0200F08u, 0x00030004u,   // pc6: image_store ..., s[12:19]
        0xBF810000u,
    };
    // image_atomic_cmpswap (0x10) writes memory but is not in the storage-image classifier's list
    // (#4801 review N4), so only the decoder's writer test keeps it out of the null rule.
    static const uint32_t skippable_cmpswap_shader[] = {
        0xF40C0304u, 0xFA000020u, 0xF4080504u, 0xFA000040u, 0xBF068000u,
        0xBF850002u, 0xF0400F08u, 0x00030004u,   // pc6: image_atomic_cmpswap ..., s[12:19]
        0xBF810000u,
    };
    static Shader skippable_sample{}, skippable_store{}, skippable_cmpswap{};
    for (auto [shader, words, bytes] :
         {std::tuple{&skippable_sample, skippable_sample_shader, sizeof(skippable_sample_shader)},
          std::tuple{&skippable_store, skippable_store_shader, sizeof(skippable_store_shader)},
          std::tuple{&skippable_cmpswap, skippable_cmpswap_shader,
                     sizeof(skippable_cmpswap_shader)}}) {
        shader->file_header = 0x34333231u;
        shader->version = 0x18u;
        shader->shader_size = static_cast<uint32_t>(bytes);
        shader->type = 1;
        dst = nullptr;
        rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(shader),
                           reinterpret_cast<uint64_t>(words), 0, 0, 0);
        CHECK(rc == 0 && dst == shader, "skippable-arm shader enters the AGC registry");
    }
    prosper::gpu::GpuState skippable_state;
    const uint64_t skippable_table_addr = reinterpret_cast<uint64_t>(skippable_table);
    skippable_state.sh[kNullImagePsUser + 8] = static_cast<uint32_t>(skippable_table_addr);
    skippable_state.sh[kNullImagePsUser + 9] = static_cast<uint32_t>(skippable_table_addr >> 32);
    auto stage = [&](const uint32_t* words) {
        return prosper::gpu::build_stage_table(skippable_state, reinterpret_cast<uint64_t>(words),
                                               true, 3);
    };
    auto skippable_stale = stage(skippable_sample_shader);
    const prosper::gpu::ShaderResource* unbound =
        skippable_stale ? skippable_stale->by_fetch_pc(6) : nullptr;
    CHECK(unbound && unbound->cls == prosper::gpu::ResourceClass::Texture &&
              unbound->gpu_addr == 0 && unbound->size == 0 && unbound->srt_offset == UINT32_MAX,
          "#4775: a stale T# read only by a skippable sample binds an exact-PC null image");
    // This test hands the compiler no user data, so s0 has no value there: branch on EXEC instead.
    uint32_t compiled_sample_shader[std::size(skippable_sample_shader)];
    std::copy(std::begin(skippable_sample_shader), std::end(skippable_sample_shader),
              compiled_sample_shader);
    compiled_sample_shader[4] = 0xBF12807Eu;   // s_cmp_eq_u64 exec, 0
    CHECK(skippable_stale && !prosper::gpu::recompile_fragment(compiled_sample_shader,
                                                               std::size(compiled_sample_shader),
                                                               skippable_stale.get())
                                  .empty(),
          "#4775: ...and the program it would have refused now recompiles");
    // The same words read on EVERY path: an unusable descriptor the program always samples is not
    // an unbound slot, so it stays refused (null_image_sample_shader is the branch-free twin).
    auto unconditional_stale = stage(null_image_sample_shader);
    CHECK(!unconditional_stale || !unconditional_stale->by_fetch_pc(4),
          "#4775: the same stale T# on an instruction that always runs stays fail-visible");
    auto store_stale = stage(skippable_store_shader);
    CHECK(!store_stale || !store_stale->by_fetch_pc(6),
          "#4775: a skippable image_store through a stale T# stays fail-visible");
    auto cmpswap_stale = stage(skippable_cmpswap_shader);
    CHECK(!cmpswap_stale || !cmpswap_stale->by_fetch_pc(6) ||
              cmpswap_stale->by_fetch_pc(6)->gpu_addr != 0,
          "#4796: a skippable image atomic outside the storage classifier is never given a null");
    // A usable descriptor in the skippable arm is the texture it names, not a null.
    alignas(256) static uint8_t skippable_texels[256]{};
    make_test_tsharp(skippable_table + 8, reinterpret_cast<uint64_t>(skippable_texels), 4, 4, 60);
    auto skippable_valid = stage(skippable_sample_shader);
    const prosper::gpu::ShaderResource* bound =
        skippable_valid ? skippable_valid->by_fetch_pc(6) : nullptr;
    CHECK(bound && bound->gpu_addr == reinterpret_cast<uint64_t>(skippable_texels),
          "#4775: a usable T# in a skippable arm still materializes its texture");
    // #4801 review B2: a WELL-FORMED T# prosper does not model (a layered 3D UAV view: BASE_ARRAY on
    // a type whose slice origin is unmodelled) is a gap, not stale bytes. It stays refused in the
    // skippable arm too, so the gap stays visible.
    make_test_tsharp(skippable_table + 8, reinterpret_cast<uint64_t>(skippable_texels), 4, 4, 60);
    skippable_table[8 + 3] = (skippable_table[8 + 3] & 0x0fffffffu) | (10u << 28);   // 3D
    skippable_table[8 + 4] = (1u << 16) | 3u;   // BASE_ARRAY 1, last slice 3
    skippable_table[8 + 5] |= 1u;   // a UAV view: the range applies
    const prosper::gpu::DecodedImageDescriptor layered =
        prosper::gpu::decode_image_descriptor(skippable_table + 8);
    const char* layered_reason = prosper::gpu::image_descriptor_reject_reason(layered);
    CHECK(layered_reason && std::string_view(layered_reason) == "base-array-on-unmodelled-type",
          "PREMISE: the layered 3D T# is the unmodelled-gap reject");
    auto skippable_gap = stage(skippable_sample_shader);
    CHECK(!skippable_gap || !skippable_gap->by_fetch_pc(6),
          "#4796: an unmodelled but well-formed T# in a skippable arm stays fail-visible");
    // B1: a well-formed T# at GPU-only guest memory (mapped with GPU protection only, so the host
    // cannot read it) is still the texture it names. The host readability probe says "unmapped"
    // here; the guest's own mapping table says otherwise, and only the latter may decide.
    {
        const auto allocate = Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"));
        const auto map = Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"));
        const auto unmap = Hle::lookup(prosper::nid_hash("sceKernelMunmap"));
        const auto release = Hle::lookup(prosper::nid_hash("sceKernelReleaseDirectMemory"));
        uint64_t physical = 0, gpu_only = 0;
        constexpr uint64_t kBytes = 0x10000;
        const bool mapped = allocate && map && unmap && release &&
                            allocate(0, 0x200000000ull, kBytes, 0x10000, 0,
                                     reinterpret_cast<uint64_t>(&physical)) == 0 &&
                            map(reinterpret_cast<uint64_t>(&gpu_only), kBytes,
                                0x30 /* GPU read+write only */, 0, physical, 0x10000) == 0 &&
                            gpu_only;
        CHECK(mapped && !prosper::gpu::guest_readable(gpu_only, 1) &&
                  prosper::guest_virtual_address_tracked(gpu_only),
              "PREMISE: a GPU-only direct mapping is guest-tracked and host-unreadable");
        make_test_tsharp(skippable_table + 8, gpu_only, 4, 4, 60);
        auto skippable_gpu_only = stage(skippable_sample_shader);
        const prosper::gpu::ShaderResource* bound_gpu_only =
            skippable_gpu_only ? skippable_gpu_only->by_fetch_pc(6) : nullptr;
        CHECK(bound_gpu_only && bound_gpu_only->gpu_addr == gpu_only,
              "#4796: a T# at GPU-only guest memory still materializes in a skippable arm");
        if (gpu_only) unmap(gpu_only, kBytes, 0, 0, 0, 0);
        if (physical) release(physical, kBytes, 0, 0, 0, 0);
    }
    // A well-formed T# whose base lies in no guest mapping at all (here non-canonical) names no
    // texture: in a skippable arm it is stale bytes and binds the null.
    make_test_tsharp(skippable_table + 8, 0xF00000000000ull, 4, 4, 60);
    auto skippable_far = stage(skippable_sample_shader);
    const prosper::gpu::ShaderResource* far =
        skippable_far ? skippable_far->by_fetch_pc(6) : nullptr;
    CHECK(far && far->gpu_addr == 0 && far->size == 0,
          "#4796: a skippable T# naming no guest mapping binds the null image");

    // The same null-image semantics apply when MIMG consumes an unchanged direct user-SGPR T#.
    // Exercise the complete production path added for GTA V: fold admission and exact-PC
    // materialization, plus same-site descriptor-word and operation-class mutations.
    const uint32_t direct_null_sample_shader[] = {
        0xF0800F08u, 0x00400000u,   // pc=0: image_sample ..., s[0:7], s[8:11]
        0xBF810000u,
    };
    Shader direct_null_sample{};
    direct_null_sample.file_header = 0x34333231u;
    direct_null_sample.version = 0x18u;
    direct_null_sample.shader_size = sizeof(direct_null_sample_shader);
    direct_null_sample.type = 1;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst),
                       reinterpret_cast<uint64_t>(&direct_null_sample),
                       reinterpret_cast<uint64_t>(direct_null_sample_shader), 0, 0, 0);
    CHECK(rc == 0 && dst == &direct_null_sample,
          "direct null-image sample shader enters the AGC registry");
    prosper::gpu::GpuState direct_null_state;
    auto direct_null_resources = prosper::gpu::build_stage_table(
        direct_null_state, reinterpret_cast<uint64_t>(direct_null_sample_shader), true, 3);
    const prosper::gpu::ShaderResource* direct_null_image =
        direct_null_resources ? direct_null_resources->by_fetch_pc(0) : nullptr;
    CHECK(direct_null_image &&
              direct_null_image->cls == prosper::gpu::ResourceClass::Texture &&
              direct_null_image->gpu_addr == 0 && direct_null_image->size == 0,
          "exact all-zero direct T# materializes as an exact-PC null sampled image");

    // #4592: a direct base-zero T# with constant-zero selectors is the same null (Kena binds one
    // with extent/format bits set); one that selects a memory channel stays fail-visible.
    direct_null_state.sh[kNullImagePsUser + 1] = 0x00fff000u;
    direct_null_state.sh[kNullImagePsUser + 2] = 0x06f00000u;
    direct_null_state.sh[kNullImagePsUser + 7] = 0x0004dfacu;
    auto constant_direct_resources = prosper::gpu::build_stage_table(
        direct_null_state, reinterpret_cast<uint64_t>(direct_null_sample_shader), true, 3);
    const prosper::gpu::ShaderResource* constant_direct =
        constant_direct_resources ? constant_direct_resources->by_fetch_pc(0) : nullptr;
    CHECK(constant_direct && constant_direct->cls == prosper::gpu::ResourceClass::Texture &&
              constant_direct->gpu_addr == 0 && constant_direct->size == 0,
          "a direct base-zero T# with constant-zero selectors is the same null sampled image");
    // Identity selectors read memory, and TYPE 9 makes it an image.
    direct_null_state.sh[kNullImagePsUser + 3] = 0x90000facu;
    testing::internal::CaptureStderr();
    auto mutated_direct_null_resources = prosper::gpu::build_stage_table(
        direct_null_state, reinterpret_cast<uint64_t>(direct_null_sample_shader), true, 3);
    const std::string mutated_direct_null_log = testing::internal::GetCapturedStderr();
    CHECK(!mutated_direct_null_resources || !mutated_direct_null_resources->by_fetch_pc(0),
          "a direct base-zero T# that selects a memory channel stays fail-visible");
    // #4700 positive control for the call site: the fold declines this use, so [t8-dropped] must
    // name the gate and keep the words. Deleting the fold's note call, or inverting its admission,
    // leaves this line absent.
    char t8_dropped_expect[160];
    std::snprintf(
        t8_dropped_expect, sizeof t8_dropped_expect,
        "[t8-dropped] program=0x%llx pc=0 srsrc=s0 reason=direct-seed-implausible",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(direct_null_sample_shader)));
    CHECK(mutated_direct_null_log.find(t8_dropped_expect) != std::string::npos &&
              mutated_direct_null_log.find("raw 00000000 00fff000 06f00000 90000fac") !=
                  std::string::npos,
          "the declined direct T# is reported with its gate and its raw words");
    for (uint32_t k : {1u, 2u, 3u, 7u}) direct_null_state.sh.erase(kNullImagePsUser + k);

    // Earthion's afterglow pass binds leftover stack bytes: words of the command stream, whose TYPE
    // (0) is a buffer's. Every path samples them, and the read returns zeros.
    const auto earthion_direct = [&](uint32_t type, const uint32_t* program, uint32_t pc = 0,
                                     bool all_written = true) {
        const uint32_t words[8] = {0x4f525000u, 0x52455053u, 0xf4bffee0u, type << 28 | 0x7f31u,
                                   0x10012255u, 4u,          0x26e0u,     0u};
        for (uint32_t k = 0; k < 8; ++k) direct_null_state.sh[kNullImagePsUser + k] = words[k];
        if (!all_written) direct_null_state.sh.erase(kNullImagePsUser + 7);
        const auto resources = prosper::gpu::build_stage_table(
            direct_null_state, reinterpret_cast<uint64_t>(program), true, 3);
        const auto* image = resources ? resources->by_fetch_pc(pc) : nullptr;
        for (uint32_t k = 0; k < 8; ++k) direct_null_state.sh.erase(kNullImagePsUser + k);
        return image && image->cls == prosper::gpu::ResourceClass::Texture &&
               image->gpu_addr == 0 && image->size == 0;
    };
    CHECK(earthion_direct(0, direct_null_sample_shader),
          "user data that names no image is an unbound sampled image");
    CHECK(earthion_direct(7, direct_null_sample_shader), "TYPE 7 names no image either");
    CHECK(!earthion_direct(9, direct_null_sample_shader),
          "the same bytes with an image TYPE stay fail-visible");
    CHECK(!earthion_direct(0, direct_null_sample_shader, 0, false),
          "a word the guest never wrote is not its descriptor");
    // The guest's words name an image; the program itself then makes word 3 zero. That is no
    // descriptor of the guest's, so nothing says it means unbound.
    static const uint32_t patched_sample_shader[] = {
        0xBE830380u,   // pc0: s_mov_b32 s3, 0
        0xF0800F08u,
        0x00400000u,   // pc1: image_sample ..., s[0:7], s[8:11]
        0xBF810000u,
    };
    static Shader patched_sample{};
    patched_sample.file_header = 0x34333231u;
    patched_sample.version = 0x18u;
    patched_sample.shader_size = sizeof(patched_sample_shader);
    patched_sample.type = 1;
    dst = nullptr;
    rc =
        create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&patched_sample),
                      reinterpret_cast<uint64_t>(patched_sample_shader), 0, 0, 0);
    CHECK(rc == 0 && dst == &patched_sample, "the patching shader enters the AGC registry");
    CHECK(!earthion_direct(9, patched_sample_shader, 1),
          "a word the program computed is not the guest's descriptor");

    const uint32_t direct_null_store_shader[] = {
        0xF0200F08u,
        0x00000000u,   // pc=0: image_store ..., s[0:7]
        0xBF810000u,
    };
    Shader direct_null_store{};
    direct_null_store.file_header = 0x34333231u;
    direct_null_store.version = 0x18u;
    direct_null_store.shader_size = sizeof(direct_null_store_shader);
    direct_null_store.type = 1;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst),
                       reinterpret_cast<uint64_t>(&direct_null_store),
                       reinterpret_cast<uint64_t>(direct_null_store_shader), 0, 0, 0);
    CHECK(rc == 0 && dst == &direct_null_store,
          "direct null-image storage shader enters the AGC registry");
    CHECK(!earthion_direct(0, direct_null_store_shader),
          "a store through such words stays fail-visible");
    auto direct_null_store_resources = prosper::gpu::build_stage_table(
        direct_null_state, reinterpret_cast<uint64_t>(direct_null_store_shader), true, 3);
    CHECK(!direct_null_store_resources || !direct_null_store_resources->by_fetch_pc(0),
          "same-site direct image_store does not materialize a null sampled image");

    // The instruction proof is not complete until the real graphics resource builder has paired it
    // with this exact one-level uncompressed descriptor. Exercise build_stage_table itself so
    // deleting its marker assignment cannot be hidden by helper-only tests.
    alignas(256) static uint8_t zero_mip_texture_bytes[8192]{};
    alignas(256) static uint8_t zero_mip_metadata_bytes[256]{};
    const uint32_t zero_mip_texture_shader[] = {
        0x7e040207u,                         // v_mov_b32 v2, s7
        0xf0043f08u, 0x00050000u,            // IMAGE_LOAD_MIP v[0:3], [v0,v1,v2], s[20:27]
        0xbf810000u,
    };
    Shader zero_mip_pixel{};
    zero_mip_pixel.file_header = 0x34333231u;
    zero_mip_pixel.version = 0x18u;
    zero_mip_pixel.shader_size = sizeof(zero_mip_texture_shader);
    zero_mip_pixel.type = 1;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst),
                       reinterpret_cast<uint64_t>(&zero_mip_pixel),
                       reinterpret_cast<uint64_t>(zero_mip_texture_shader), 0, 0, 0);
    CHECK(rc == 0 && dst == &zero_mip_pixel,
          "zero-mip pixel shader enters the AGC registry");
    prosper::gpu::GpuState zero_mip_pixel_state;
    constexpr uint32_t kZeroMipPsUser = prosper::agc::Pm4::SPI_SHADER_USER_DATA_PS_0;
    uint32_t zero_mip_tsharp[8];
    make_test_tsharp(zero_mip_tsharp,
                     reinterpret_cast<uint64_t>(zero_mip_texture_bytes),
                     4, 4, 60);               // Uint8x4, one declared level
    zero_mip_pixel_state.sh[kZeroMipPsUser + 7] = 0;
    for (uint32_t i = 0; i < 8; ++i)
        zero_mip_pixel_state.sh[kZeroMipPsUser + 20 + i] = zero_mip_tsharp[i];
    auto realized_zero_mip_pixel = prosper::gpu::build_stage_table(
        zero_mip_pixel_state, reinterpret_cast<uint64_t>(zero_mip_texture_shader), true, 3);
    const prosper::gpu::ShaderResource* realized_zero_mip_texture =
        realized_zero_mip_pixel ? realized_zero_mip_pixel->by_fetch_pc(1) : nullptr;
    CHECK(realized_zero_mip_texture && realized_zero_mip_texture->proven_zero_mip &&
              realized_zero_mip_texture->declared_mip_levels == 1 &&
              !realized_zero_mip_texture->compression_enabled,
          "build_stage_table materializes the exact safe zero-mip proof on its texture");

    prosper::gpu::GpuState multilevel_zero_mip_pixel_state = zero_mip_pixel_state;
    multilevel_zero_mip_pixel_state.sh[kZeroMipPsUser + 23] |= 1u << 16;
    multilevel_zero_mip_pixel_state.sh[kZeroMipPsUser + 25] |= 1u << 4;
    auto realized_multilevel_zero_mip = prosper::gpu::build_stage_table(
        multilevel_zero_mip_pixel_state,
        reinterpret_cast<uint64_t>(zero_mip_texture_shader), true, 3);
    const prosper::gpu::ShaderResource* multilevel_zero_mip_texture =
        realized_multilevel_zero_mip
            ? realized_multilevel_zero_mip->by_fetch_pc(1) : nullptr;
    CHECK(multilevel_zero_mip_texture &&
              multilevel_zero_mip_texture->declared_mip_levels == 2 &&
              !multilevel_zero_mip_texture->proven_zero_mip,
          "build_stage_table leaves a multilevel IMAGE_LOAD_MIP resource unspecialized");

    prosper::gpu::GpuState dcc_zero_mip_pixel_state = zero_mip_pixel_state;
    const uint64_t metadata_field =
        reinterpret_cast<uint64_t>(zero_mip_metadata_bytes) >> 8;
    dcc_zero_mip_pixel_state.sh[kZeroMipPsUser + 26] =
        0x00280000u | (static_cast<uint32_t>(metadata_field) << 24);
    dcc_zero_mip_pixel_state.sh[kZeroMipPsUser + 27] =
        static_cast<uint32_t>(metadata_field >> 8);
    auto realized_dcc_zero_mip = prosper::gpu::build_stage_table(
        dcc_zero_mip_pixel_state,
        reinterpret_cast<uint64_t>(zero_mip_texture_shader), true, 3);
    const prosper::gpu::ShaderResource* dcc_zero_mip_texture =
        realized_dcc_zero_mip ? realized_dcc_zero_mip->by_fetch_pc(1) : nullptr;
    // The proof says which level is read; the recompiler refuses the compressed fragment use.
    CHECK(dcc_zero_mip_texture && dcc_zero_mip_texture->compression_enabled &&
              dcc_zero_mip_texture->proven_zero_mip,
          "build_stage_table keeps the level-zero proof of a DCC-backed IMAGE_LOAD_MIP");

    const uint32_t direct_seed_fetch[] = {
        0xE0002000u, 0x80020100u,   // pc=0: buffer_load_format_x v1, v0, s[8:11], 0 idxen
        0xBF810000u,
    };
    Shader direct_seed{};
    direct_seed.file_header = 0x34333231u;
    direct_seed.version = 0x18u;
    direct_seed.shader_size = sizeof(direct_seed_fetch);
    direct_seed.type = 1;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst),
                       reinterpret_cast<uint64_t>(&direct_seed),
                       reinterpret_cast<uint64_t>(direct_seed_fetch), 0, 0, 0);
    CHECK(rc == 0 && dst == &direct_seed,
          "direct-seed pixel shader enters the AGC registry");
    prosper::gpu::GpuState direct_seed_state;
    constexpr uint32_t kPsUser = prosper::agc::Pm4::SPI_SHADER_USER_DATA_PS_0;
    direct_seed_state.sh[kPsUser + 8] = 0x00020000u;
    direct_seed_state.sh[kPsUser + 9] = 0x00100000u;
    direct_seed_state.sh[kPsUser + 10] = 4u;
    direct_seed_state.sh[kPsUser + 11] = (22u << 12u) | 0xFACu;
    auto direct_seed_table = prosper::gpu::build_stage_table(
        direct_seed_state, reinterpret_cast<uint64_t>(direct_seed_fetch), true, 4);
    const prosper::gpu::ShaderResource* direct_seed_buffer = direct_seed_table
        ? direct_seed_table->by_fetch_pc(0) : nullptr;
    CHECK(direct_seed_buffer &&
          direct_seed_buffer->direct_vsharp_sh_register_base == kPsUser + 8,
          "front-half direct seed carries its exact absolute SH origin into the runtime table");

    // The declared user-data range is absolute: [4, 12) moves neither the registers nor the offsets.
    ShaderSpecialRegs window{};
    window.user_data_range_start = 4;
    window.user_data_range_end = 12;
    direct_seed.specials = &window;
    const auto window_table = prosper::gpu::build_stage_table(
        direct_seed_state, reinterpret_cast<uint64_t>(direct_seed_fetch), true, 4);
    direct_seed.specials = nullptr;
    const auto* window_buffer = window_table ? window_table->by_fetch_pc(0) : nullptr;
    ASSERT_TRUE(window_buffer);
    EXPECT_EQ(window_buffer->direct_vsharp_sh_register_base, kPsUser + 8);
    EXPECT_EQ(window_buffer->gpu_addr, 0x00020000u);

    // A nonzero MUBUF instruction offset is a legal address transform after the raw V# seed.  The
    // normalized resource base is shifted, so treating the unchanged seed as byte-identical raw
    // identity would make the resource-input verdict falsely say mismatch.  Keep the resource, but
    // make the absence of one exact raw descriptor explicit through the capture path.
    const uint32_t offset_seed_fetch[] = {
        0xE0002004u, 0x80020100u,   // pc=0: same direct V#, plus instruction OFFSET=4
        0xBF810000u,
    };
    Shader offset_seed{};
    offset_seed.file_header = 0x34333231u;
    offset_seed.version = 0x18u;
    offset_seed.shader_size = sizeof(offset_seed_fetch);
    offset_seed.type = 1;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst),
                       reinterpret_cast<uint64_t>(&offset_seed),
                       reinterpret_cast<uint64_t>(offset_seed_fetch), 0, 0, 0);
    auto offset_seed_table = prosper::gpu::build_stage_table(
        direct_seed_state, reinterpret_cast<uint64_t>(offset_seed_fetch), true, 4);
    const prosper::gpu::ShaderResource* offset_seed_buffer = offset_seed_table
        ? offset_seed_table->by_fetch_pc(0) : nullptr;
    prosper::gpu::DrawItem offset_seed_draw;
    offset_seed_draw.draw_index = 9;
    offset_seed_draw.prt = offset_seed_table;
    prosper::gpu::PendingGpuCapture offset_seed_pending;
    offset_seed_pending.resource_provenance_armed = true;
    offset_seed_pending.resource_provenance_selector = {
        9, prosper::gpu::ShaderProgramStage::Fragment,
        offset_seed_buffer ? offset_seed_buffer->binding : 0};
    prosper::gpu::snapshot_pending_gpu_capture_draw_resource(
        &offset_seed_pending, offset_seed_draw,
        [](uint64_t, uint8_t*, size_t) { return size_t{0}; });
    CHECK(rc == 0 && dst == &offset_seed && offset_seed_buffer &&
              offset_seed_buffer->gpu_addr == 0x00020004u &&
              offset_seed_buffer->direct_vsharp_sh_register_base ==
                  prosper::gpu::ShaderResource::kDirectVSharpOriginAmbiguous &&
              offset_seed_pending.resource_provenance.input_mode ==
                  prosper::gpu::GpuCaptureResourceInputMode::Unavailable &&
              offset_seed_pending.resource_provenance.input_unavailable_reason ==
                  prosper::gpu::GpuCaptureResourceInputUnavailableReason::AmbiguousRawOrigin &&
              prosper::gpu::gpu_capture_resource_input_verdict(
                  offset_seed_pending.resource_provenance, *offset_seed_buffer) ==
                  prosper::gpu::GpuCaptureResourceInputVerdict::Unavailable,
          "nonzero fetch offset stays explicitly unavailable instead of a false raw-input mismatch");

    // #158: the dynamic fold must use the registered header's byte size, not a fixed 64 KiB walk.
    // The valid-looking descriptor setup and fetch deliberately sit beyond the declared one-dword
    // shader. The old 0x4000-dword call found them; the bounded walk must not inspect them.
    const uint32_t trailing_fetch[] = {
        0xBF800000u,                // declared shader: s_nop 0
        0xBE8803FFu, 0x00020000u,   // outside blob: s_mov_b32 s8, V# base low
        0xBE8903FFu, 0x00100000u,   // s_mov_b32 s9, stride 16
        0xBE8A0380u,                // s_mov_b32 s10, 0 records
        0xBE8B0380u,                // s_mov_b32 s11, unknown format
        0xE0002000u, 0x80020100u,   // pc=7: buffer_load_format_x v1, v0, s[8:11], 0 idxen
        0xBF810000u,
    };
    Shader bounded{};
    bounded.file_header = 0x34333231u;
    bounded.version = 0x18u;
    bounded.shader_size = sizeof(uint32_t);
    bounded.type = 2;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&bounded),
                       reinterpret_cast<uint64_t>(trailing_fetch), 0, 0, 0);
    CHECK(rc == 0 && dst == &bounded, "short shader enters the AGC registry");
    auto bounded_table = prosper::gpu::build_stage_table(
        empty_state, reinterpret_cast<uint64_t>(trailing_fetch), false, 7);
    CHECK(!bounded_table || !bounded_table->by_fetch_pc(7),
          "dynamic fetch walk cannot discover instructions beyond header.shader_size");

    // The declared size is also untrusted work metadata. Assert the exact production span calculation
    // directly: the previous implementation would request the whole declared range, while the bounded
    // implementation truncates partial dwords and retains the old 0x4000-dword work ceiling.
    CHECK(prosper::gpu::dynamic_fold_shader_dwords(3u) == 0u &&
          prosper::gpu::dynamic_fold_shader_dwords(7u) == 1u,
          "dynamic-fold span never probes a partial trailing dword");
    CHECK(prosper::gpu::dynamic_fold_shader_dwords(0x20000u) == 0x8000u &&
              prosper::gpu::dynamic_fold_shader_dwords(0xFFFFFFFCu) == 0x10000u,
          "dynamic-fold probe and decode request is capped at 0x10000 dwords");

    // Keep an integration assertion as well: a valid fetch just beyond that cap must stay hidden.
    std::vector<uint32_t> oversized_fetch(prosper::gpu::kMaxShaderDwords + 10u, 0u);
    const size_t tail = prosper::gpu::kMaxShaderDwords;
    oversized_fetch[tail + 0] = 0xBE8803FFu;
    oversized_fetch[tail + 1] = 0x00020000u;
    oversized_fetch[tail + 2] = 0xBE8903FFu;
    oversized_fetch[tail + 3] = 0x00100000u;
    oversized_fetch[tail + 4] = 0xBE8A0380u;
    oversized_fetch[tail + 5] = 0xBE8B0380u;
    oversized_fetch[tail + 6] = 0xE0002000u;
    oversized_fetch[tail + 7] = 0x80020100u;
    oversized_fetch[tail + 8] = 0xBF810000u;
    Shader oversized{};
    oversized.file_header = 0x34333231u;
    oversized.version = 0x18u;
    oversized.shader_size = 0xFFFFFFFCu;
    oversized.type = 2;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&oversized),
                       reinterpret_cast<uint64_t>(oversized_fetch.data()), 0, 0, 0);
    CHECK(rc == 0 && dst == &oversized, "oversized shader metadata enters the AGC registry");
    auto oversized_table = prosper::gpu::build_stage_table(
        empty_state, reinterpret_cast<uint64_t>(oversized_fetch.data()), false, 7);
    CHECK(!oversized_table || !oversized_table->by_fetch_pc(static_cast<uint32_t>(tail + 6)),
          "oversized shader metadata cannot expand dynamic-fold work beyond 256 KiB");

    // A zero-record V# has no descriptor-provided byte bound. Size it from this draw instead of the
    // title-screen-specific stride*4 fallback. Unknown format remains a compatibility fallback, but
    // is surfaced and its unstrided record width is derived from the effective Float32x4 shape.
    const uint32_t zero_record_strided[] = {
        0xBE8803FFu, 0x00020000u,   // s_mov_b32 s8, V# base low
        0xBE8903FFu, 0x00140000u,   // s_mov_b32 s9, stride 20
        0xBE8A0380u,                // s_mov_b32 s10, 0 records
        0xBE8B0380u,                // s_mov_b32 s11, unknown format
        0xE0002000u, 0x80020100u,   // pc=6: buffer_load_format_x v1, v0, s[8:11], 0 idxen
        0xBF810000u,
    };
    Shader strided{};
    strided.file_header = 0x34333231u;
    strided.version = 0x18u;
    strided.shader_size = sizeof(zero_record_strided);
    strided.type = 2;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&strided),
                       reinterpret_cast<uint64_t>(zero_record_strided), 0, 0, 0);
    CHECK(rc == 0 && dst == &strided, "zero-record strided shader enters the AGC registry");
    auto strided_table = prosper::gpu::build_stage_table(
        empty_state, reinterpret_cast<uint64_t>(zero_record_strided), false, 7);
    const prosper::gpu::ShaderResource* strided_buffer = strided_table
        ? strided_table->by_fetch_pc(6) : nullptr;
    CHECK(strided_buffer && strided_buffer->format == prosper::gpu::DataFormat::Float32 &&
          strided_buffer->num_components == 4 && strided_buffer->size == 7u * 20u,
          "zero-record strided V# size follows draw vertex count, not four vertices");

    // The same descriptor in a pixel shader is a VADDR-indexed structured/material buffer, not a
    // gl_VertexIndex-backed vertex attribute. A three-vertex draw therefore cannot shrink its bound
    // to three records: index 3 still needs the fourth strided record that the old compatibility
    // allocation exposed.
    const uint32_t ps_zero_record[] = {
        0xBE8803FFu, 0x00028000u,   // s_mov_b32 s8, V# base low
        0xBE8903FFu, 0x00100000u,   // s_mov_b32 s9, stride 16
        0xBE8A0380u,                // s_mov_b32 s10, 0 records
        0xBE8B0380u,                // s_mov_b32 s11, unknown format
        0xE0002000u, 0x80020100u,   // pc=6: buffer_load_format_x v1, v0, s[8:11], 0 idxen
        0xBF810000u,
    };
    Shader ps_zero{};
    ps_zero.file_header = 0x34333231u;
    ps_zero.version = 0x18u;
    ps_zero.shader_size = sizeof(ps_zero_record);
    ps_zero.type = 1;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&ps_zero),
                       reinterpret_cast<uint64_t>(ps_zero_record), 0, 0, 0);
    CHECK(rc == 0 && dst == &ps_zero, "zero-record pixel shader enters the AGC registry");
    auto ps_zero_table = prosper::gpu::build_stage_table(
        empty_state, reinterpret_cast<uint64_t>(ps_zero_record), true, 3);
    const prosper::gpu::ShaderResource* ps_zero_buffer = ps_zero_table
        ? ps_zero_table->by_fetch_pc(6) : nullptr;
    CHECK(ps_zero_buffer &&
          ps_zero_buffer->cls == prosper::gpu::ResourceClass::ConstantBuffer &&
          ps_zero_buffer->stride == 16u && ps_zero_buffer->size == 4u * 16u &&
          3u * ps_zero_buffer->stride + sizeof(uint32_t) <= ps_zero_buffer->size,
          "pixel zero-record V# keeps VADDR index 3 in-bounds on a three-vertex draw");

    const uint32_t zero_record_unstrided[] = {
        0xBE8803FFu, 0x00030000u,   // s_mov_b32 s8, V# base low
        0xBE890380u,                // s_mov_b32 s9, stride 0
        0xBE8A0380u,                // s_mov_b32 s10, 0 records
        0xBE8B0380u,                // s_mov_b32 s11, unknown format
        0xE0002000u, 0x80020100u,   // pc=5: buffer_load_format_x v1, v0, s[8:11], 0 idxen
        0xBF810000u,
    };
    Shader unstrided{};
    unstrided.file_header = 0x34333231u;
    unstrided.version = 0x18u;
    unstrided.shader_size = sizeof(zero_record_unstrided);
    unstrided.type = 2;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&unstrided),
                       reinterpret_cast<uint64_t>(zero_record_unstrided), 0, 0, 0);
    CHECK(rc == 0 && dst == &unstrided, "zero-record unstrided shader enters the AGC registry");
    auto unstrided_table = prosper::gpu::build_stage_table(
        empty_state, reinterpret_cast<uint64_t>(zero_record_unstrided), false, 7);
    const prosper::gpu::ShaderResource* unstrided_buffer = unstrided_table
        ? unstrided_table->by_fetch_pc(5) : nullptr;
    CHECK(unstrided_buffer && unstrided_buffer->size == 7u * 4u * sizeof(float),
          "zero-record unstrided V# size uses draw count and effective format, not magic 128");

    // Packed V# formats report no per-component byte size because their fields share one dword.
    // The draw-derived fallback must retain that physical four-byte record instead of collapsing
    // the resource to zero bytes when both NUM_RECORDS and STRIDE are zero.
    const uint32_t zero_record_packed[] = {
        0xBE8803FFu, 0x00040000u,   // s_mov_b32 s8, V# base low
        0xBE890380u,                // s_mov_b32 s9, stride 0
        0xBE8A0380u,                // s_mov_b32 s10, 0 records
        0xBE8B03FFu, (50u << 12) | 0xFACu, // identity 2_10_10_10_UNORM
        0xE00C2000u, 0x80020100u,   // pc=6: buffer_load_format_xyzw v[1:4], v0, s[8:11]
        0xBF810000u,
    };
    Shader packed{};
    packed.file_header = 0x34333231u;
    packed.version = 0x18u;
    packed.shader_size = sizeof(zero_record_packed);
    packed.type = 2;
    dst = nullptr;
    rc = create_shader(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&packed),
                       reinterpret_cast<uint64_t>(zero_record_packed), 0, 0, 0);
    CHECK(rc == 0 && dst == &packed, "zero-record packed shader enters the AGC registry");
    auto packed_table = prosper::gpu::build_stage_table(
        empty_state, reinterpret_cast<uint64_t>(zero_record_packed), false, 7);
    const prosper::gpu::ShaderResource* packed_buffer = packed_table
        ? packed_table->by_fetch_pc(6) : nullptr;
    CHECK(packed_buffer && packed_buffer->format == prosper::gpu::DataFormat::Unorm2_10_10_10 &&
          packed_buffer->size == 7u * sizeof(uint32_t),
          "zero-record packed V# size uses one physical dword per drawn record");

    // Hundreds of draw snapshots dominate Evergate's opening transition. Prime the exact serial
    // result, then realize the same immutable snapshots through the live parallel/shared-word path.
    // The worker completion order is intentionally unconstrained; compaction must still return the
    // original PM4 order and every semantic field must match the serial oracle.
    alignas(256) static const uint32_t parallel_vs[] = {
        0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
        0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
        0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u,
    };
    alignas(256) static const uint32_t parallel_ps[] = {
        0x7E000280u, 0x7E0202F2u, 0x7E040280u, 0x7E0602F2u,
        0xF800180Fu, 0x03020100u, 0xBF810000u,
    };
    Shader parallel_vs_header{};
    parallel_vs_header.file_header = 0x34333231u;
    parallel_vs_header.version = 0x18u;
    parallel_vs_header.shader_size = sizeof(parallel_vs);
    parallel_vs_header.type = 2;
    dst = nullptr;
    const uint64_t parallel_vs_rc = create_shader(
        reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&parallel_vs_header),
        reinterpret_cast<uint64_t>(parallel_vs), 0, 0, 0);
    Shader parallel_ps_header{};
    parallel_ps_header.file_header = 0x34333231u;
    parallel_ps_header.version = 0x18u;
    parallel_ps_header.shader_size = sizeof(parallel_ps);
    parallel_ps_header.type = 1;
    dst = nullptr;
    const uint64_t parallel_ps_rc = create_shader(
        reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&parallel_ps_header),
        reinterpret_cast<uint64_t>(parallel_ps), 0, 0, 0);
    CHECK(parallel_vs_rc == 0 && parallel_ps_rc == 0,
          "parallel-realization shaders enter the AGC registry");

    namespace P = prosper::agc::Pm4;
    prosper::gpu::GpuState parallel_state;
    auto set_pgm = [&](uint32_t lo, uint32_t hi, const void* code) {
        const uint64_t address = reinterpret_cast<uint64_t>(code);
        parallel_state.sh[lo] = static_cast<uint32_t>(address >> 8);
        parallel_state.sh[hi] = static_cast<uint32_t>((address >> 40) & 0xffu);
    };
    set_pgm(P::SPI_SHADER_PGM_LO_ES, P::SPI_SHADER_PGM_HI_ES, parallel_vs);
    set_pgm(P::SPI_SHADER_PGM_LO_PS, P::SPI_SHADER_PGM_HI_PS, parallel_ps);
    parallel_state.uc[P::VGT_PRIMITIVE_TYPE] = 4;
    parallel_state.cx[P::CB_TARGET_MASK] = 0xf;
    parallel_state.draws.resize(128);
    for (size_t i = 0; i < parallel_state.draws.size(); ++i) {
        parallel_state.draws[i].index_count = 3;
        parallel_state.draws[i].command_order = 1000 + i * 3;
    }
    prosper::gpu::clear_shader_recompile_cache();
    prosper::gpu::clear_shader_decode_cache();
    prosper::gpu::clear_shader_analysis_cache();
    const auto serial_draws = prosper::gpu::realize_gpustate_draws(
        parallel_state, 0x10000, 1.0f, 1.0f, nullptr, false, false);
    const auto serial_decode = prosper::gpu::shader_decode_cache_stats();
    // The cold serial analysis is the byte oracle. An analysis retains more than its code (#4236
    // added the fragment packet VGPR requirements), so the code size is only a floor.
    const auto serial_analysis = prosper::gpu::shader_analysis_cache_stats();
    // Cold-start the address-local decode and analysis layers so parallel workers race their two
    // inserts while retaining warm compiled shaders. Entry bytes must remain exact under both races.
    prosper::gpu::clear_shader_decode_cache();
    prosper::gpu::clear_shader_analysis_cache();
    const auto parallel_before = prosper::gpu::parallel_draw_realization_stats();
    const auto parallel_draws = prosper::gpu::realize_gpustate_draws(
        parallel_state, 0x10000, 1.0f, 1.0f, nullptr, true, true);
    const auto parallel_after = prosper::gpu::parallel_draw_realization_stats();
    const auto parallel_decode = prosper::gpu::shader_decode_cache_stats();
    const auto parallel_analysis = prosper::gpu::shader_analysis_cache_stats();
    bool equivalent = serial_draws.size() == parallel_state.draws.size() &&
                      parallel_draws.size() == serial_draws.size();
    for (size_t i = 0; equivalent && i < serial_draws.size(); ++i) {
        const auto& serial = serial_draws[i];
        const auto& parallel = parallel_draws[i];
        equivalent = serial.draw_index == i && parallel.draw_index == i &&
            serial.command_order == parallel.command_order &&
            serial.vertex_count == parallel.vertex_count &&
            serial.instance_count == parallel.instance_count &&
            serial.indices == parallel.indices && serial.vs_words() == parallel.vs_words() &&
            serial.gs_words() == parallel.gs_words() && serial.fs_words() == parallel.fs_words() &&
            serial.vs_identity == parallel.vs_identity &&
            serial.fs_identity == parallel.fs_identity &&
            serial.ps.topology == parallel.ps.topology &&
            serial.ps.color_write_mask == parallel.ps.color_write_mask &&
            serial.ps.blend_enable == parallel.ps.blend_enable &&
            serial.color0_base == parallel.color0_base &&
            serial.color0_width == parallel.color0_width &&
            serial.color0_height == parallel.color0_height &&
            parallel.vs_shared && parallel.fs_shared &&
            !parallel.vs_shared->empty() && !parallel.fs_shared->empty() &&
            parallel.vs.empty() && parallel.fs.empty();
    }
    CHECK(equivalent,
          "parallel shared-word realization is field- and order-equivalent to serial realization");
    CHECK(parallel_after.batches == parallel_before.batches + 1 &&
              parallel_after.semantic_draws ==
                  parallel_before.semantic_draws + parallel_state.draws.size() &&
              parallel_after.worker_threads > parallel_before.worker_threads,
          "dense draw realization records one multi-threaded batch");
    CHECK(serial_analysis.entries == 2 &&
              serial_analysis.bytes >= sizeof(parallel_vs) + sizeof(parallel_ps),
          "serial cold analysis holds both programs and at least their code bytes");
    CHECK(parallel_analysis.entries == serial_analysis.entries &&
              parallel_analysis.bytes == serial_analysis.bytes,
          "parallel cold analysis keeps exact entry and byte accounting (no double insert)");
    CHECK(serial_decode.entries == 2 && parallel_decode.entries == serial_decode.entries &&
              parallel_decode.bytes == serial_decode.bytes,
          "parallel cold decode keeps exact entry and byte accounting");

    // Public realization calls can arrive from independent submit threads. The process-lifetime
    // pool must serialize whole batches instead of replacing the active generation mid-flight.
    std::atomic<size_t> concurrent_ready{0};
    std::atomic<bool> concurrent_start{false};
    std::vector<prosper::gpu::DrawItem> concurrent_a, concurrent_b;
    auto concurrent_realize = [&](std::vector<prosper::gpu::DrawItem>& output) {
        concurrent_ready.fetch_add(1, std::memory_order_release);
        while (!concurrent_start.load(std::memory_order_acquire)) std::this_thread::yield();
        output = prosper::gpu::realize_gpustate_draws(
            parallel_state, 0x10000, 1.0f, 1.0f, nullptr, true, true);
    };
    std::thread concurrent_thread_a(concurrent_realize, std::ref(concurrent_a));
    std::thread concurrent_thread_b(concurrent_realize, std::ref(concurrent_b));
    while (concurrent_ready.load(std::memory_order_acquire) != 2) std::this_thread::yield();
    concurrent_start.store(true, std::memory_order_release);
    concurrent_thread_a.join();
    concurrent_thread_b.join();
    bool concurrent_ok = concurrent_a.size() == parallel_state.draws.size() &&
                         concurrent_b.size() == parallel_state.draws.size();
    for (size_t i = 0; concurrent_ok && i < parallel_state.draws.size(); ++i)
        concurrent_ok = concurrent_a[i].draw_index == i && concurrent_b[i].draw_index == i &&
                        concurrent_a[i].command_order == parallel_state.draws[i].command_order &&
                        concurrent_b[i].command_order == parallel_state.draws[i].command_order;
    CHECK(concurrent_ok, "concurrent callers complete serialized realization batches in draw order");

    // Exercise persistent-worker generation changes repeatedly. This catches an early return or a
    // stale batch/context reference that a single batch cannot expose, while warm shader-cache reuse
    // keeps the stress loop small and deterministic.
    const auto repeated_before = prosper::gpu::parallel_draw_realization_stats();
    bool repeated_ok = true;
    constexpr size_t kRepeatedBatches = 64;
    for (size_t batch = 0; batch < kRepeatedBatches && repeated_ok; ++batch) {
        const auto repeated = prosper::gpu::realize_gpustate_draws(
            parallel_state, 0x10000, 1.0f, 1.0f, nullptr, true, true);
        repeated_ok = repeated.size() == parallel_state.draws.size();
        for (size_t i = 0; repeated_ok && i < repeated.size(); ++i)
            repeated_ok = repeated[i].draw_index == i &&
                          repeated[i].command_order == parallel_state.draws[i].command_order &&
                          repeated[i].vs_shared && repeated[i].fs_shared;
    }
    const auto repeated_after = prosper::gpu::parallel_draw_realization_stats();
    CHECK(repeated_ok &&
              repeated_after.batches == repeated_before.batches + kRepeatedBatches &&
              repeated_after.semantic_draws == repeated_before.semantic_draws +
                  kRepeatedBatches * parallel_state.draws.size(),
          "persistent realization workers survive repeated batch generations");

    // An attempted parallel batch can correctly produce no items. That must not be mistaken for
    // "parallel disabled" and replay all draws serially. Proven no-effect draws must also be rejected
    // before either already-warm shader cache is consulted.
    prosper::gpu::GpuState filtered_state = parallel_state;
    filtered_state.cx[P::CB_TARGET_MASK] = 0;
    const auto filtered_parallel_before = prosper::gpu::parallel_draw_realization_stats();
    const auto filtered_shader_before = prosper::gpu::shader_recompile_cache_stats();
    const auto filtered_draws = prosper::gpu::realize_gpustate_draws(
        filtered_state, 0x10000, 1.0f, 1.0f, nullptr, true, true);
    const auto filtered_shader_after = prosper::gpu::shader_recompile_cache_stats();
    const auto filtered_parallel_after = prosper::gpu::parallel_draw_realization_stats();
    CHECK(filtered_draws.empty() &&
              filtered_parallel_after.batches == filtered_parallel_before.batches + 1 &&
              filtered_shader_after.hits == filtered_shader_before.hits,
          "all-filtered parallel batch rejects no-effect draws before shader realization");

    EXPECT_EQ(fails, 0);
}
