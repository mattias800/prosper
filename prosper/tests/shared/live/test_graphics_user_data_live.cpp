// test_graphics_user_data_live -- #5608 end to end: registered programs and draw registers are
// realized, rendered by the live renderer, captured and replayed. A pixel or vertex shader that
// read a user SGPR as a value used to get 0.
#include "fixtures/ps_pull_model_fixture.hpp"
#include "fixtures/render_runner.h"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/execute/graphics_user_data.hpp"
#include "shared/live/live_renderer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace g = prosper::gpu;
namespace P = prosper::agc::Pm4;
namespace ps_pull = prosper::test::ps_pull;

namespace {

using Words = std::vector<uint32_t>;
using Color = std::array<uint8_t, 4>;

constexpr uint32_t W = 16, H = 8;
constexpr uint32_t kIeeeMode = 0x00800000u;   // SPI_SHADER_PGM_RSRC1_PS.IEEE_MODE

constexpr uint32_t f(float value) {
    return std::bit_cast<uint32_t>(value);
}

// A triangle that covers the target, from the vertex index in v0.
Words fullscreen() {
    return {0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u, 0x7E0C02F2u,
            0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u, 0x7E060280u, 0x7E0802F2u};
}
Words export_position() {
    return {0xF80008CFu, 0x04030201u, 0xBF810000u};
}
Words export_pixel() {
    return {0xF800180Fu, 0x03020100u, 0xBF810000u};
}

Words join(std::initializer_list<Words> parts) {
    Words words;
    for (const Words& part : parts) words.insert(words.end(), part.begin(), part.end());
    return words;
}

Words plain_vertex() {
    return join({fullscreen(), export_position()});
}
// v0 += s16 - 4 before the triangle, and x += s17 after it.
Words moved_vertex() {
    return join({{0x4A000010u, 0x4A0000C4u}, fullscreen(), {0x06020211u}, export_position()});
}
Words green_pixel() {
    return join({{0x7E000280u, 0x7E0202F2u, 0x7E040280u, 0x7E0602F2u}, export_pixel()});
}
// v0..v3 = s0..s3
Words user_pixel() {
    return join({{0x7E000200u, 0x7E020201u, 0x7E040202u, 0x7E060203u}, export_pixel()});
}
// s4 decides where the loop is entered, and it has two exits: the CFG dispatcher runs it.
// s20 ends as 4 from the top and as 5 from the middle. red = s0, green = s20 / 8.
Words dispatched_pixel() {
    return join({{0xBE940380u,   // s_mov_b32 s20, 0
                  0xBF068004u,   // s_cmp_eq_u32 s4, 0
                  0xBF850001u,   // s_cbranch_scc1 +1
                  0x80148114u,   // s_add_u32 s20, s20, 1
                  0x80148114u,   // s_add_u32 s20, s20, 1
                  0xBF068914u,   // s_cmp_eq_u32 s20, 9
                  0xBF850002u,   // s_cbranch_scc1 +2
                  0xBF0A8414u,   // s_cmp_lt_u32 s20, 4
                  0xBF85FFFAu,   // s_cbranch_scc1 -6
                  0x7E000200u,   // v_mov_b32 v0, s0
                  0x7E020C14u,   // v_cvt_f32_u32 v1, s20
                  0x100202FFu, f(0.125f),   // v_mul_f32 v1, 0.125, v1
                  0x7E040202u, 0x7E060203u},   // v2 = s2; v3 = s3
                 export_pixel()});
}

struct Programs {
    ps_pull::Program vs, ps;
};

// Registers a pair for the life of the process, which is how long the registry keeps it.
Programs* register_programs(const Words& vs, const Words& ps) {
    prosper::register_builtin_hle();
    const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapNamedFlexibleMemory"));
    uint64_t address = 0;
    if (!map ||
        map(reinterpret_cast<uint64_t>(&address), 0x10000, 2, 0,
            reinterpret_cast<uint64_t>("graphics-user-data"), 0) != 0 ||
        address < 0x100000000ull)
        return nullptr;
    auto* programs = std::construct_at(reinterpret_cast<Programs*>(address));
    return ps_pull::register_program(programs->vs, true, vs) &&
                   ps_pull::register_program(programs->ps, false, ps)
               ? programs
               : nullptr;
}

struct UserWords {
    Words vs, ps;
};

g::GpuState state_of(const Programs& programs, const UserWords& user) {
    g::GpuState state;
    for (const auto* program : {&programs.vs, &programs.ps})
        for (const auto& reg : program->registers) state.sh[reg.offset] = reg.value;
    state.uc[P::VGT_PRIMITIVE_TYPE] = 4;
    state.cx[P::CB_TARGET_MASK] = state.cx[P::CB_SHADER_MASK] = 15;
    state.cx[P::SPI_PS_IN_CONTROL] = 0;
    state.cx[P::SPI_BARYC_CNTL] = 0;
    state.sh[P::SPI_SHADER_PGM_RSRC1_PS] = kIeeeMode;
    state.cx[P::SPI_PS_INPUT_ENA] = state.cx[P::SPI_PS_INPUT_ADDR] = 0;
    const auto load = [&](const Words& words, uint32_t rsrc2, uint32_t first) {
        state.sh[rsrc2] = static_cast<uint32_t>(words.size())
                          << P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_SHIFT;
        for (size_t i = 0; i < words.size(); ++i) state.sh[first + uint32_t(i)] = words[i];
    };
    load(user.vs, P::SPI_SHADER_PGM_RSRC2_GS, P::SPI_SHADER_USER_DATA_GS_0);
    load(user.ps, P::SPI_SHADER_PGM_RSRC2_PS, P::SPI_SHADER_USER_DATA_PS_0);
    g::GpuState::Draw draw;
    draw.index_count = 3;
    draw.instance_count = 1;
    draw.command_order = 1;
    state.draws.push_back(draw);
    return state;
}

uint64_t next_target() {
    static uint64_t address = 0x7D000000u;
    return address += 0x1000;
}

g::DrawItem realize(const Programs& programs, const UserWords& user, uint64_t target) {
    const g::GpuState state = state_of(programs, user);
    g::DrawItem draw;
    EXPECT_TRUE(g::realize_draw_item(state, &state.draws[0], 3, 64, false, draw));
    draw.color0_base = target;
    draw.color0_width = W;
    draw.color0_height = H;
    draw.color_targets[0].mirror_named_identity(target, W, H);
    return draw;
}

void expect_columns(const std::vector<uint8_t>& image, uint32_t first, uint32_t last,
                    const Color& color, const std::string& what) {
    ASSERT_EQ(image.size(), size_t(W) * H * 4) << what;
    unsigned wrong = 0;
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = first; x < last; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                wrong += std::abs(int(image[(size_t(y) * W + x) * 4 + c]) - int(color[c])) > 1;
    const size_t at = size_t(first) * 4;
    EXPECT_EQ(wrong, 0u) << what << ": first pixel " << int(image[at]) << "," << int(image[at + 1])
                         << "," << int(image[at + 2]) << "," << int(image[at + 3]);
}

class GraphicsUserDataLive : public ::testing::Test {
protected:
    static void SetUpTestSuite() { prosper::frontend::register_live_renderer(".", false); }
    void SetUp() override {
        if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    }
};

Words orange() {
    return {f(1.0f), f(0.5f), f(0.25f), f(1.0f)};
}
Words teal() {
    return {f(0.0f), f(0.75f), f(0.5f), f(1.0f)};
}
constexpr Color kOrangePixel = {255, 128, 64, 255}, kTealPixel = {0, 191, 128, 255};

TEST_F(GraphicsUserDataLive, APixelShaderExportsItsUserSgprs) {
    const Programs* programs = register_programs(plain_vertex(), user_pixel());
    ASSERT_TRUE(programs);
    const auto draw = realize(*programs, {{}, orange()}, next_target());
    EXPECT_EQ(g::graphics_user_words(draw.prt.get()), 4u);
    EXPECT_FALSE(draw.vrt) << "the vertex shader reads none";
    expect_columns(g::render_submit_items({draw}, W, H), 0, W, kOrangePixel, "orange");
}

TEST_F(GraphicsUserDataLive, ASecondDrawOfTheProgramHasItsOwnValues) {
    const Programs* programs = register_programs(moved_vertex(), user_pixel());
    ASSERT_TRUE(programs);
    const uint64_t target = next_target();
    const auto words = [](float x) { return Words{0, 0, 0, 0, 0, 0, 0, 0, 4, f(x)}; };
    const auto left = realize(*programs, {words(0.0f), orange()}, target);
    const auto right = realize(*programs, {words(1.0f), teal()}, target);
    EXPECT_EQ(left.fs_words(), right.fs_words());
    EXPECT_EQ(left.vs_words(), right.vs_words());
    const auto image = g::render_submit_items({left, right}, W, H);
    expect_columns(image, 0, W / 2, kOrangePixel, "the first draw");
    expect_columns(image, W / 2, W, kTealPixel, "the second draw, moved by half the target");
    // The same registers once more, in another submit and the other order of values.
    const auto again = realize(*programs, {words(0.0f), teal()}, next_target());
    expect_columns(g::render_submit_items({again}, W, H), 0, W, kTealPixel, "a later submit");
}

TEST_F(GraphicsUserDataLive, AVertexShaderAddsUserSgprsToItsIndexAndPosition) {
    const Programs* programs = register_programs(moved_vertex(), green_pixel());
    ASSERT_TRUE(programs);
    const auto draw = realize(*programs, {{0, 0, 0, 0, 0, 0, 0, 0, 4, f(1.0f)}, {}}, next_target());
    EXPECT_EQ(g::graphics_user_words(draw.vrt.get()), 10u);
    const auto image = g::render_submit_items({draw}, W, H);
    ASSERT_EQ(image.size(), size_t(W) * H * 4);
    expect_columns(image, W / 2, W, {0, 255, 0, 255}, "right half");
    EXPECT_NE(image[1], 255) << "the left half is not covered";
}

TEST_F(GraphicsUserDataLive, TheDispatcherKeepsUserSgprs) {
    const Programs* programs = register_programs(plain_vertex(), dispatched_pixel());
    ASSERT_TRUE(programs);
    for (const uint32_t entry : {0u, 1u}) {
        Words user = orange();
        user.push_back(entry);
        const auto draw = realize(*programs, {{}, user}, next_target());
        bool dispatched = false;   // OpSwitch
        const auto& module = draw.fs_words();
        for (size_t at = 5; at < module.size() && module[at] >> 16; at += module[at] >> 16)
            dispatched |= (module[at] & 0xFFFFu) == 251;
        EXPECT_TRUE(dispatched);
        const uint8_t green = entry ? 128 : 159;
        expect_columns(g::render_submit_items({draw}, W, H), 0, W, {255, green, 64, 255},
                       "entry " + std::to_string(entry));
    }
}

// A wave64 pixel shader that sets EXEC itself, with one colour target, takes the packet path. Its
// user data buffer is in set 1, and the vertex shader's is one of the geometry's resources.
TEST_F(GraphicsUserDataLive, APacketDrawIsPlannedWithUserSgprs) {
    const auto wave = [](const Words& color) {
        return join({{0xBEFE04C1u}, color, export_pixel()});   // s_mov_b64 exec, -1
    };
    const Words user = {0x7E000200u, 0x7E020201u, 0x7E040202u, 0x7E060203u};
    const Words constant = {0x7E000280u, 0x7E0202F2u, 0x7E040280u, 0x7E0602F2u};
    struct Case {
        const char* name;
        Words vs, ps;
        UserWords words;
        Color color;
    };
    const Words unmoved = {0, 0, 0, 0, 0, 0, 0, 0, 4, f(0.0f)};
    const std::array cases{
        Case{"no user word", plain_vertex(), wave(constant), {{}, {}}, {0, 255, 0, 255}},
        Case{"pixel", plain_vertex(), wave(user), {{}, orange()}, kOrangePixel},
        Case{"both stages", moved_vertex(), wave(user), {unmoved, teal()}, kTealPixel}};
    for (const Case& test : cases) {
        const Programs* programs = register_programs(test.vs, test.ps);
        ASSERT_TRUE(programs) << test.name;
        const auto draw = realize(*programs, test.words, next_target());
        const auto image = g::render_submit_items({draw}, W, H);
        const auto stats = prosper::test::fragment_draw_backend_stats();
        EXPECT_EQ(stats.planned, 1u) << test.name;
        EXPECT_EQ(stats.refused, 0u) << test.name;
        EXPECT_EQ(stats.recorded, 1u) << test.name;
        expect_columns(image, 0, W, test.color, test.name);
    }
}

// The draw's words come from registers, so no guest address holds them: the capture has to take
// the bytes from the table, and a replay has to give them back.
TEST_F(GraphicsUserDataLive, ACaptureKeepsTheWords) {
    const Programs* programs = register_programs(moved_vertex(), user_pixel());
    ASSERT_TRUE(programs);
    const uint64_t target = next_target();
    const auto draw = realize(*programs, {{0, 0, 0, 0, 0, 0, 0, 0, 4, f(1.0f)}, teal()}, target);
    bool read_low = false;
    const g::CaptureMemoryReader reader = [&](uint64_t address, uint8_t* out,
                                              size_t size) -> size_t {
        read_low |= address < 0x10000;
        for (const auto* program : {&programs->vs, &programs->ps}) {
            const auto first = reinterpret_cast<uint64_t>(program->code.data());
            const size_t bytes = program->header.shader_size;
            if (address < first || address - first >= bytes) continue;
            const size_t count = std::min(size, bytes - size_t(address - first));
            std::memcpy(out, reinterpret_cast<const uint8_t*>(first) + (address - first), count);
            return count;
        }
        return 0;
    };
    g::GpuCaptureMetadata metadata;
    metadata.width = W;
    metadata.height = H;
    g::GpuCaptureFile file, loaded;
    std::vector<uint8_t> bytes;
    std::string error;
    ASSERT_TRUE(g::capture_draw_items({draw}, metadata, reader, file, error)) << error;
    ASSERT_TRUE(g::serialize_gpu_capture(file, bytes, error)) << error;
    ASSERT_TRUE(g::deserialize_gpu_capture(bytes, loaded, error)) << error;
    EXPECT_FALSE(read_low) << "the resource has no guest address to read";
    g::GpuReplayFrame replay;
    ASSERT_TRUE(g::materialize_gpu_replay(loaded, replay, error)) << error;
    ASSERT_EQ(replay.items.size(), 1u);
    for (const auto& [was, now] :
         {std::pair{draw.vrt, replay.items[0].vrt}, std::pair{draw.prt, replay.items[0].prt}}) {
        const auto* before = g::graphics_user_data(was.get());
        const auto* after = g::graphics_user_data(now.get());
        ASSERT_TRUE(before && after && after->host_data);
        ASSERT_EQ(after->size, before->size);
        EXPECT_EQ(after->binding, before->binding);
        EXPECT_EQ(std::memcmp(after->host_data, before->host_data, before->size), 0);
    }
    const auto image = g::render_submit_items(replay.items, W, H);
    expect_columns(image, W / 2, W, kTealPixel, "the replay");
    // A replay that compiles the raw program again gets the module it stored.
    const auto& item = replay.items[0];
    EXPECT_EQ(g::recompile_graphics_shader_cached(
                  g::ShaderProgramStage::Fragment, programs->ps.code.data(),
                  programs->ps.header.shader_size / 4, item.prt.get(),
                  item.has_pixel_inputs ? &item.pixel_inputs : nullptr,
                  item.has_system_inputs ? &item.system_inputs : nullptr, nullptr, item.ps_wave32,
                  0, false, {}, item.ps_float_mode, item.float_transport, item.ps_float_flags,
                  item.ps_launch_rsrc1),
              item.fs_words());
}

}   // namespace
