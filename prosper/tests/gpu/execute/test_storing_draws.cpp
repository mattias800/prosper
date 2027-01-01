// A draw without a target whose vertex program stores runs as a dispatch (storing_draws.hpp): the
// draws that are taken, and on the GPU what each vertex of each instance gets to see.
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/diagnostics/lost_draw_programs.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/storing_draws.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace {
using namespace prosper::gpu;
namespace P = prosper::agc::Pm4;

// Record (instance << 8 | vertex) of s[8:11] gets {vertex | instance << 16, the wave's counts}.
alignas(256) constexpr uint32_t kStores[] = {
    0xbf900009u,   // s_sendmsg gs_alloc_req
    0xf8000941u, 0x00000000u,   // exp prim v0 done
    0x34021088u,   // v_lshlrev_b32 v1, 8, v8
    0x4a020305u,   // v_add_nc_u32 v1, v5, v1
    0x34041090u,   // v_lshlrev_b32 v2, 16, v8
    0x38040505u,   // v_or_b32 v2, v5, v2
    0x7e060203u,   // v_mov_b32 v3, s3
    0xe0742000u, 0x80020201u,   // buffer_store_dwordx2 v[2:3], v1, s[8:11], 0 idxen
    0xf80008cfu, 0x03020100u,   // exp pos0 v0, v1, v2, v3 done
    0xbf810000u,
};
alignas(256) constexpr uint32_t kShows[] = {
    0xf80008cfu,
    0x03020100u,   // exp pos0 v0, v1, v2, v3 done
    0xbf810000u,
};
// Record v5 of s[8:11] gets what the program finds in s0 and s1.
alignas(256) constexpr uint32_t kNamesItsData[] = {
    0x7e040200u,   // v_mov_b32 v2, s0
    0x7e060201u,   // v_mov_b32 v3, s1
    0xe0742000u, 0x80020205u,   // buffer_store_dwordx2 v[2:3], v5, s[8:11], 0 idxen
    0xbf810000u,
};
// Jumps to where s[10:11] point.
alignas(256) constexpr uint32_t kLeaves[] = {
    0xe0702000u,
    0x80020500u,   // buffer_store_dword v5, v0, s[8:11], 0 idxen
    0xbe80200au,   // s_setpc_b64 s[10:11]
    0xbf810000u,
};

// Record 1 of s[0:3] gets 7. The program exports no colour.
alignas(256) constexpr uint32_t kStoresInPixels[] = {
    0xf8001890u, 0x00000000u,   // exp null off, off, off, off done vm
    0x7e000281u,   // v_mov_b32 v0, 1
    0x7e020287u,   // v_mov_b32 v1, 7
    0xe0702000u, 0x80000100u,   // buffer_store_dword v1, v0, s[0:3], 0 idxen
    0xbf810000u,
};

struct Blob {
    AgcShaderHeader header{};
    ShaderReg registers[2]{};
};
void create(const uint32_t* code, size_t bytes, Blob& blob, bool pixels = false) {
    prosper::register_agc_hle();
    blob.header.file_header = 0x34333231u;
    blob.header.version = 0x18;
    blob.header.type = pixels ? 1 : 2;
    blob.header.num_sh_registers = 2;
    blob.header.shader_size = static_cast<uint32_t>(bytes);
    blob.registers[0] = {pixels ? P::SPI_SHADER_PGM_LO_PS : P::SPI_SHADER_PGM_LO_ES, 0};
    blob.registers[1] = {pixels ? P::SPI_SHADER_PGM_HI_PS : P::SPI_SHADER_PGM_HI_ES, 0};
    blob.header.sh_registers =
        reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(blob.registers) -
                                      reinterpret_cast<uintptr_t>(&blob.header.sh_registers));
    void* out = nullptr;
    const auto call = prosper::Hle::lookup("f3dg2CSgRKY");
    ASSERT_TRUE(call);
    ASSERT_EQ(call(reinterpret_cast<uint64_t>(&out), reinterpret_cast<uint64_t>(&blob.header),
                   reinterpret_cast<uint64_t>(code), 0, 0, 0),
              0u);
}

struct StoringDraws : testing::Test {
    static void SetUpTestSuite() {
        static Blob blobs[5];
        create(kStores, sizeof kStores, blobs[0]);
        create(kShows, sizeof kShows, blobs[1]);
        create(kLeaves, sizeof kLeaves, blobs[2]);
        static AgcShaderSpecials specials{};
        specials.user_data_range_end = 4;
        blobs[3].header.specials = &specials;
        create(kNamesItsData, sizeof kNamesItsData, blobs[3]);
        create(kStoresInPixels, sizeof kStoresInPixels, blobs[4], true);
    }
    static constexpr uint32_t kRunsForItsStores = 1u << 10u;   // EXEC_ON_NOOP
    static constexpr uint32_t kRecords = 512, kIndices = 70, kInstances = 2, kFirstVertex = 3;
    std::vector<std::array<uint32_t, 2>> records = std::vector<std::array<uint32_t, 2>>(kRecords);
    std::vector<uint16_t> indices;
    GpuState submit;

    GpuState state(const uint32_t* program) {
        GpuState st;
        const auto code = reinterpret_cast<uint64_t>(program);
        st.sh[P::SPI_SHADER_PGM_LO_ES] = static_cast<uint32_t>(code >> 8u);
        st.sh[P::SPI_SHADER_PGM_HI_ES] = static_cast<uint32_t>(code >> 40u);
        st.cx[P::VGT_SHADER_STAGES_EN] = 0x2000u;
        st.cx[P::CB_TARGET_MASK] = st.cx[P::CB_SHADER_MASK] = 0;   // one that is absent writes
        st.sh[P::SPI_SHADER_PGM_RSRC2_GS] = 4u << P::SPI_SHADER_PGM_RSRC2_GS_USER_SGPR_SHIFT;
        const auto to = reinterpret_cast<uint64_t>(records.data());
        const std::array<uint32_t, 4> descriptor{static_cast<uint32_t>(to),
                                                 static_cast<uint32_t>(to >> 32u) | 8u << 16u,
                                                 kRecords, 0x00014facu};
        for (uint32_t i = 0; i < 4; ++i) st.sh[P::SPI_SHADER_USER_DATA_GS_0 + i] = descriptor[i];
        st.uc[P::GE_INDX_OFFSET] = kFirstVertex;
        st.index_type = 0;
        st.index_type_announced = true;
        return st;
    }
    // `program` with a pixel program that stores, over a target that an earlier draw left behind.
    GpuState pixels_store(const uint32_t* program, uint32_t width, uint32_t height) {
        GpuState st = state(program);
        const auto code = reinterpret_cast<uint64_t>(kStoresInPixels);
        st.sh[P::SPI_SHADER_PGM_LO_PS] = static_cast<uint32_t>(code >> 8u);
        st.sh[P::SPI_SHADER_PGM_HI_PS] = static_cast<uint32_t>(code >> 40u);
        st.sh[P::SPI_SHADER_PGM_RSRC2_PS] = 4u << P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_SHIFT;
        for (uint32_t i = 0; i < 4; ++i)
            st.sh[P::SPI_SHADER_USER_DATA_PS_0 + i] =
                st.sh.find(P::SPI_SHADER_USER_DATA_GS_0 + i)->second;
        st.cx[P::DB_SHADER_CONTROL] = kRunsForItsStores;
        st.cx[P::CB_COLOR0_BASE] = 0x1000;
        st.cx[P::PA_SC_GENERIC_SCISSOR_TL] = 0x80000000u;
        st.cx[P::PA_SC_GENERIC_SCISSOR_BR] = height << 16u | width;
        return st;
    }
    void draw(const GpuState& st, bool indexed, uint32_t order) {
        for (uint32_t i = 0; indices.size() < kIndices; ++i)
            indices.push_back(static_cast<uint16_t>(2 * i));
        GpuState::Draw d;
        d.state = std::make_shared<GpuState>(st);
        d.index_count = kIndices;
        d.instance_count = kInstances;
        d.indexed = indexed;
        d.index_addr = indexed ? reinterpret_cast<uint64_t>(indices.data()) : 0;
        d.command_order = order;
        submit.draws.push_back(d);
    }
};

TEST_F(StoringDraws, EveryVertexOfEveryInstanceRuns) {
    for (const bool wave32 : {false, true})
        for (const bool indexed : {false, true}) {
            records.assign(kRecords, {});
            submit = {};
            GpuState st = state(kStores);
            if (wave32) st.cx[P::VGT_SHADER_STAGES_EN] |= 1u << 22u;
            draw(st, indexed, 5);
            run_storing_draws_as_dispatches(submit);
            ASSERT_TRUE(submit.draws.empty());
            ASSERT_EQ(submit.dispatches.size(), 1u);
            EXPECT_EQ(submit.dispatches[0].command_order, 5u);
            ASSERT_TRUE(prosper::frontend::execute_live_compute_items({}) || true);   // the device
            const auto items = realize_compute_dispatches(submit, 1);
            ASSERT_EQ(items.size(), 1u);
            ASSERT_FALSE(items[0].spirv.empty());
            ASSERT_TRUE(prosper::frontend::execute_live_compute_items(items));
            std::vector<std::array<uint32_t, 2>> expected(kRecords);
            const uint32_t lanes = wave32 ? 32 : 64;
            for (uint32_t instance = 0; instance < kInstances; ++instance)
                for (uint32_t i = 0; i < kIndices; ++i) {
                    const uint32_t vertex = (indexed ? 2 * i : i) + kFirstVertex;
                    const uint32_t count = std::min(lanes, kIndices - i / lanes * lanes);
                    expected[instance << 8u | vertex] = {vertex | instance << 16u,
                                                         1u << 28u | count << 8u | count};
                }
            EXPECT_EQ(records, expected) << "wave32=" << wave32 << " indexed=" << indexed;
        }
}

// Its RSRC2 counts no user registers, as AGC leaves it at times; its header has their range.
TEST_F(StoringDraws, TheAddressOfTheUserDataIsInTheFirstTwoRegisters) {
    for (const bool indexed : {false, true}) {
        records.assign(kRecords, {});
        submit = {};
        GpuState st = state(kNamesItsData);
        st.sh[P::SPI_SHADER_PGM_RSRC2_GS] = 0;
        draw(st, indexed, 1);
        run_storing_draws_as_dispatches(submit);
        EXPECT_EQ(submit.draws.size(), 1u) << "the address is not known";
        submit = {};
        st.sh[P::SPI_SHADER_USER_DATA_ADDR_LO_GS] = 0x12345678;
        st.sh[P::SPI_SHADER_USER_DATA_ADDR_HI_GS] = 0x9a;
        st.uc[P::VGT_PRIMITIVE_TYPE] = 4;   // triangles: 69 of the 70 vertices
        draw(st, indexed, 1);
        run_storing_draws_as_dispatches(submit);
        const auto items = realize_compute_dispatches(submit, 1);
        ASSERT_EQ(items.size(), 1u);
        ASSERT_TRUE(prosper::frontend::execute_live_compute_items(items));
        std::vector<std::array<uint32_t, 2>> expected(kRecords);
        for (uint32_t i = 0; i < 69; ++i)
            expected[(indexed ? 2 * i : i) + kFirstVertex] = {0x12345678, 0x9a};
        EXPECT_EQ(records, expected) << "indexed=" << indexed;
    }
}

TEST_F(StoringDraws, AnIndexThatCutsAStripIsNoVertex) {
    GpuState st = state(kStores);
    st.uc[P::GE_MULTI_PRIM_IB_RESET_EN] = 1;
    draw(st, true, 1);
    run_storing_draws_as_dispatches(submit);
    EXPECT_TRUE(submit.draws.empty()) << "no index has the value";
    indices[9] = 0xffff;
    draw(st, true, 2);
    run_storing_draws_as_dispatches(submit);
    EXPECT_EQ(submit.draws.size(), 1u);
}

// A game that copies a program to a new address gets the dispatch program it has.
TEST_F(StoringDraws, OneProgramForEachText) {
    alignas(256) static uint32_t copy[std::size(kStores)];
    std::ranges::copy(kStores, copy);
    static Blob blob;
    create(copy, sizeof copy, blob);
    draw(state(kStores), false, 1);
    draw(state(copy), false, 2);
    run_storing_draws_as_dispatches(submit);
    ASSERT_EQ(submit.dispatches.size(), 2u);
    for (const uint32_t half : {P::COMPUTE_PGM_LO, P::COMPUTE_PGM_HI})
        EXPECT_EQ(submit.dispatches[0].state->sh.find(half)->second,
                  submit.dispatches[1].state->sh.find(half)->second);
}

TEST_F(StoringDraws, OnlyDrawsThatShowNothingAreTaken) {
    GpuState shown = state(kStores);
    shown.cx[P::CB_TARGET_MASK] = shown.cx[P::CB_SHADER_MASK] = 0xf;
    shown.cx[P::CB_COLOR0_BASE] = 0x1000;
    draw(shown, false, 1);
    draw(state(kStores), false, 2);
    draw(state(kShows), false, 3);
    GpuState::Dispatch other;
    other.command_order = 4;
    submit.dispatches.push_back(other);
    draw(state(kStores), false, 5);
    run_storing_draws_as_dispatches(submit);
    ASSERT_EQ(submit.draws.size(), 2u);
    EXPECT_EQ(submit.draws[0].command_order, 1u);
    EXPECT_EQ(submit.draws[1].command_order, 3u);
    ASSERT_EQ(submit.dispatches.size(), 3u);
    for (size_t i = 0; i < 3; ++i) {
        constexpr uint32_t kOrders[] = {2, 4, 5};
        EXPECT_EQ(submit.dispatches[i].command_order, kOrders[i]);
    }
}

TEST_F(StoringDraws, WhatCannotBeConvertedIsCounted) {
    const uint64_t before = lost_draw_programs().total();
    draw(state(kLeaves), false, 1);
    draw(state(kStores), false, 2);
    submit.draws.back().indirect = true;
    GpuState geometry = state(kStores);
    geometry.cx[P::VGT_SHADER_STAGES_EN] |= 0x30u;
    draw(geometry, false, 3);
    run_storing_draws_as_dispatches(submit);
    EXPECT_EQ(submit.draws.size(), 3u);
    EXPECT_TRUE(submit.dispatches.empty());
    EXPECT_EQ(lost_draw_programs().total(), before + 3);
}

TEST_F(StoringDraws, StoresOfPixelsAreDrawnWithoutATarget) {
    const uint64_t before = lost_draw_programs().total();
    GpuState st = pixels_store(kShows, 96, 64);
    st.cx[P::CB_COLOR_CONTROL] = 3u << P::CB_COLOR_CONTROL_MODE_SHIFT;   // the resolve before it
    draw(st, false, 1);
    run_storing_draws_as_dispatches(submit);
    EXPECT_TRUE(submit.dispatches.empty());
    ASSERT_EQ(submit.draws.size(), 1u);
    EXPECT_TRUE(submit.draws[0].only_pixels_store);
    EXPECT_EQ(lost_draw_programs().total(), before);

    DrawItem item;
    ASSERT_TRUE(realize_draw_item(st, submit.draws.data(), kIndices, 64, false, item));
    EXPECT_EQ(item.color0_base, 0u) << "the base register belongs to an earlier draw";
    EXPECT_EQ(item.color0_width, 96u);
    EXPECT_EQ(item.color0_height, 64u);
    EXPECT_FALSE(item.ps.cb_resolve);

    submit.draws[0].only_pixels_store = false;
    DrawItem unmarked;
    EXPECT_FALSE(realize_draw_item(st, submit.draws.data(), kIndices, 64, false, unmarked))
        << "the control: a draw that shows nothing is left out";
}

TEST_F(StoringDraws, AnIndirectDrawIsMarkedAndALeftoverPixelProgramIsNot) {
    draw(pixels_store(kShows, 96, 64), false, 1);
    submit.draws.back().indirect = true;
    submit.draws.back().index_count = submit.draws.back().instance_count = 0;
    GpuState leftover = pixels_store(kShows, 96, 64);
    leftover.cx[P::DB_SHADER_CONTROL] = 1u << 12u;   // DEPTH_BEFORE_SHADER
    draw(leftover, false, 2);
    run_storing_draws_as_dispatches(submit);
    ASSERT_EQ(submit.draws.size(), 2u);
    EXPECT_TRUE(submit.draws[0].only_pixels_store);
    EXPECT_FALSE(submit.draws[1].only_pixels_store);
}

TEST_F(StoringDraws, StoresOfPixelsWithoutAnAreaOrBesideStoresOfVerticesAreCounted) {
    const uint64_t before = lost_draw_programs().total();
    draw(pixels_store(kShows, 0, 0), false, 1);
    draw(pixels_store(kShows, 5000, 64), false, 2);
    draw(pixels_store(kStores, 96, 64), false, 3);
    run_storing_draws_as_dispatches(submit);
    EXPECT_EQ(lost_draw_programs().total(), before + 3);
    ASSERT_EQ(submit.draws.size(), 2u);
    for (const auto& one : submit.draws) EXPECT_FALSE(one.only_pixels_store);
}
}   // namespace
