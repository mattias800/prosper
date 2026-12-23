// Genuine registered original SMEM -> ordered checked seal -> normal frontend/shared bank GPU
// service -> WAT2 attachment replay. Every pixel and upload count below is an execution oracle,
// not a fabricated reflection or standalone bank. These finite input-free recipes are not Kena.
#include "fixtures/fragment_scalar_bank_fixture.hpp"
#include "fixtures/render_runner.h"
#include "gpu/recompiler/fragment_scalar_bank_wire.hpp"
#include "shared/live/live_renderer.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <cstring>

namespace {
namespace g = prosper::gpu;
namespace r = prosper::test;
namespace f = r::scalar_bank;
namespace p = prosper::agc::Pm4;
class FragmentScalarBankGpu : public testing::Test {
protected:
    f::Scene scene;
    uint64_t submit = 9301;
    void SetUp() override {
        const auto& context = r::render_vk_ctx();
        ASSERT_TRUE(context.ok) << "a missing device is not scalar-bank execution evidence";
        ASSERT_TRUE(context.shader_int64_enabled);
        ASSERT_TRUE(context.float_transport.explicit_nonfinite32());
        ASSERT_EQ(r::backend_pending_submission_batches().load(), 0);
        ASSERT_FALSE(r::backend_has_unproven_submission());
        ASSERT_TRUE(scene.create());
        prosper::frontend::register_live_renderer(".", false);
    }
    void TearDown() override {
        g::retire_deferred_graphics();
        g::set_submit_renderer({});
        g::set_submit_compute({});
        g::set_deferred_graphics_retirer(nullptr);
        g::set_graphics_raw_allocation_authority({});
        g::set_graphics_raw_source_authority({});
        g::set_graphics_producer_status_query({});
        EXPECT_EQ(r::backend_pending_submission_batches().load(), 0);
        EXPECT_TRUE(scene.data.close());
        EXPECT_TRUE(close_target(scene.color));
    }
    g::GpuState state() const {
        auto value = scene.state();
        // The submitted target is genuinely RGBA8_UNORM; input buffer components stay raw FP32.
        // This exercises build_backend_draws and the shipping selected-frame/present transport.
        value.cx[p::CB_COLOR0_INFO] = 0xau << p::CB_COLOR0_INFO_FORMAT_SHIFT;
        return value;
    }
    std::vector<uint8_t> render(const g::GpuState& value, uint64_t bank_draws = 1) {
        const auto before = g::fragment_draw_cache_stats();
        const auto generation = r::backend_failed_publication_generation().load();
        const bool published = g::execute_ordered_and_present(
            value, r::fragment_draw::width, r::fragment_draw::height, submit++, true);
        EXPECT_TRUE(published) << "the real frontend must publish this complete normal submit";
        g::PresentFrameLease frame;
        if (!published || !g::present_acquire_rendered_frame(frame) || !frame.rgba) {
            ADD_FAILURE() << "missing actual selected frame";
            return {};
        }
        EXPECT_EQ(frame.width, r::fragment_draw::width);
        EXPECT_EQ(frame.height, r::fragment_draw::height);
        const auto stats = r::fragment_draw_backend_stats();
        EXPECT_EQ(stats.planned, bank_draws);
        EXPECT_EQ(stats.recorded, bank_draws) << "not a native fallback or guest-memory republish";
        EXPECT_EQ(stats.refused, 0u);
        const auto after = g::fragment_draw_cache_stats();
        EXPECT_EQ(after.scalar_bank_uploads - before.scalar_bank_uploads, bank_draws);
        EXPECT_EQ(after.scalar_bank_visibility_barriers - before.scalar_bank_visibility_barriers,
                  bank_draws)
            << "actual HOST_WRITE -> COMPUTE SHADER_READ bank recording";
        EXPECT_EQ(after.scalar_bank_payload_bytes - before.scalar_bank_payload_bytes,
                  bank_draws * 16u)
            << "one small bank payload per draw, shared by every wave";
        EXPECT_EQ(r::backend_failed_publication_generation().load(), generation);
        return *frame.rgba;
    }
    // The next region may be mapped at the same address, and the renderer keeps a drawn target by
    // address. Say that these bytes changed, or the next test starts from this test's picture.
    static bool close_target(f::DirectRegion& region) {
        if (region.address) {
            std::memset(reinterpret_cast<void*>(region.address), 0, f::page);
            g::notify_guest_gpu_write(region.address, f::page);
        }
        return region.close();
    }
    static void pixels(const std::vector<uint8_t>& raw, const std::array<float, 4>& expected) {
        ASSERT_EQ(raw.size(), size_t(r::fragment_draw::width) * r::fragment_draw::height * 4);
        for (uint32_t y = 0; y < r::fragment_draw::height; ++y)
            for (uint32_t x = 0; x < r::fragment_draw::width; ++x)
                for (uint32_t c = 0; c < 4; ++c)
                    EXPECT_NEAR(raw[(size_t(y) * r::fragment_draw::width + x) * 4 + c],
                                std::lround(expected[c] * 255.f), 1)
                        << "pixel=" << x << ',' << y << " channel=" << c;
    }
    static void append(g::GpuState& sequence, const g::GpuState& actual, uint64_t order) {
        auto draw = sequence.draws[0];
        draw.command_order = order;
        draw.state = std::make_shared<g::GpuState>(actual);
        sequence.draws.push_back(std::move(draw));
    }
};

TEST_F(FragmentScalarBankGpu, ThreeLogicalWavesUseOneRealBufferUploadAndAllRawComponents) {
    static_assert(r::fragment_draw::width * r::fragment_draw::height == 3 * 64);
    ASSERT_NE(scene.descriptor[3], 0u)
        << "raw SMEM ignores format fields; identity still includes them";
    const auto copy = state();
    const auto copy_state = g::extract_render_state(copy);
    ASSERT_TRUE(copy_state.has_cb_color_control);
    ASSERT_EQ(copy_state.cb_color_control,
              (p::CB_COLOR_CONTROL_MODE_NORMAL << p::CB_COLOR_CONTROL_MODE_SHIFT) |
                  (0xccu << p::CB_COLOR_CONTROL_ROP3_SHIFT));
    const auto copy_pipeline = g::resolve_pipeline_state(copy_state);
    ASSERT_FALSE(copy_pipeline.logic_op_enable)
        << "genuine COPY preserves ordinary blend and original nonzero pixel oracles";
    ASSERT_EQ(copy_pipeline.color_write_mask, 15u);
    auto clear = copy;
    clear.cx[p::CB_COLOR_CONTROL] = p::CB_COLOR_CONTROL_MODE_NORMAL
                                    << p::CB_COLOR_CONTROL_MODE_SHIFT;
    const auto clear_state = g::extract_render_state(clear);
    ASSERT_TRUE(clear_state.has_cb_color_control);
    const auto clear_pipeline = g::resolve_pipeline_state(clear_state);
    ASSERT_TRUE(clear_pipeline.logic_op_enable)
        << "present ROP3=0 is genuine CLEAR, not an absent/default COPY control";
    ASSERT_EQ(clear_pipeline.logic_op, uint32_t(VK_LOGIC_OP_CLEAR));
    ASSERT_EQ(clear_pipeline.color_write_mask, copy_pipeline.color_write_mask);
    const auto observation = r::fragment_draw_observation_stats();
    const auto barriers = r::backend_host_read_barrier_count().load();
    const auto raw = render(copy);
    if (r::fragment_draw_observation_enabled()) {
        const auto after = r::fragment_draw_observation_stats();
        EXPECT_EQ(after.recorded - observation.recorded, 1u);
        EXPECT_EQ(after.reported - observation.reported, 1u)
            << "actual private planes read only after the normal successful fence";
        EXPECT_EQ(after.unavailable, observation.unavailable);
        EXPECT_GE(r::backend_host_read_barrier_count().load() - barriers, 2u)
            << "ordinary color readback plus actual private-plane HOST_READ availability";
    }
    pixels(raw, r::fragment_draw::color_a);
}
TEST_F(FragmentScalarBankGpu, ObservedZeroScalarMemoryIsDataRatherThanAbsentBacking) {
    const std::array<float, 4> zero{};
    scene.write(zero);
    pixels(render(state()), zero);
    scene.write(r::fragment_draw::color_b);
    pixels(render(state()), r::fragment_draw::color_b);
}
TEST_F(FragmentScalarBankGpu, ChangedBytesAddressAndDeclaredExtentReuseTheWarmCodeSchema) {
    auto value = state();
    pixels(render(value), r::fragment_draw::color_a);
    const auto warm = g::fragment_draw_cache_stats();
    scene.write(r::fragment_draw::color_b, 0x100);
    const uint64_t address = scene.data.address + 0x100;
    value.sh[p::SPI_SHADER_USER_DATA_PS_0] = uint32_t(address);
    value.sh[p::SPI_SHADER_USER_DATA_PS_0 + 1] = uint32_t(address >> 32u);
    value.sh[p::SPI_SHADER_USER_DATA_PS_0 + 2] = 16;
    value.sh[p::SPI_SHADER_USER_DATA_PS_0 + 3] = 0x31000000u;
    pixels(render(value), r::fragment_draw::color_b);
    const auto after = g::fragment_draw_cache_stats();
    EXPECT_EQ(after.program_compile_calls, warm.program_compile_calls);
    EXPECT_EQ(after.compute_cold_builds, warm.compute_cold_builds);
    EXPECT_EQ(after.collector_cold_builds, warm.collector_cold_builds);
    EXPECT_EQ(after.framebuffer_cold_builds, warm.framebuffer_cold_builds);
    EXPECT_EQ(after.vk_pipeline_create_calls, warm.vk_pipeline_create_calls);
    EXPECT_EQ(after.checked_shader_module_calls, warm.checked_shader_module_calls);
}
TEST_F(FragmentScalarBankGpu, GenuineLargeUnusedDeclaredTailDoesNotUploadUnusedGuestBytes) {
    auto value = state();
    value.sh[p::SPI_SHADER_USER_DATA_PS_0 + 1] |= 16u << 16u;
    value.sh[p::SPI_SHADER_USER_DATA_PS_0 + 2] = UINT32_MAX;
    pixels(render(value), r::fragment_draw::color_a);
}
TEST_F(FragmentScalarBankGpu, AdjacentMixedNativeAndBankDrawsCommitThroughOneNormalPass) {
    auto value = state();
    auto native = state();
    auto* source = f::register_original(false, r::fragment_draw::fragment_words());
    ASSERT_TRUE(source);
    for (const auto& reg : source->registers) native.sh[reg.offset] = reg.value;
    native.cx[p::SPI_PS_IN_CONTROL] = 1u << p::SPI_PS_IN_CONTROL_PS_W32_EN_SHIFT;
    for (uint32_t word = 0; word < 4; ++word)
        native.sh[p::SPI_SHADER_USER_DATA_PS_0 + word] =
            std::bit_cast<uint32_t>(r::fragment_draw::color_b[word]);
    append(value, native, 200);
    append(value, state(), 300);
    pixels(render(value, 2), r::fragment_draw::color_a);
}
TEST_F(FragmentScalarBankGpu, PrivatePostSealFourthWordCorruptionRejectsTheActualGpuBankService) {
    pixels(render(state()), r::fragment_draw::color_a);
    f::DirectRegion isolated_output;
    ASSERT_TRUE(isolated_output.create());
    auto fault = state();
    fault.cx[p::CB_COLOR0_BASE] = uint32_t(isolated_output.address >> 8u);
    fault.cx[p::CB_COLOR0_BASE_EXT] = uint32_t(isolated_output.address >> 40u);
    uint32_t corruptions = 0;
    {
        auto& callback = r::fragment_scalar_bank_wire_calibration_for_test();
        struct Restore {
            r::FragmentScalarBankWireCalibration& callback;
            r::FragmentScalarBankWireCalibration previous;
            ~Restore() { callback = std::move(previous); }
        } restore{callback, std::move(callback)};
        callback = [&](std::span<uint32_t> wire,
                       std::span<const g::FragmentPacketScalarReadSite> sites) {
            ASSERT_EQ(sites.size(), 1u);
            ASSERT_EQ(sites[0].pc, 1u);
            const uint32_t index = g::kFragmentScalarBankHeaderWords + g::ScalarBankDescriptor0 + 3;
            ASSERT_LT(index, wire.size());
            wire[index] ^= 1u;   // expected fourth word only; genuine entry V# is unchanged
            ++corruptions;
        };
        // A private host-wire fault, NOT a guest mutation/currentness claim. Original EXEC=0
        // still executes SMEM and detects it. The uniform descriptor mismatch affects every
        // wave; Gate0 leaves this fresh target opaque black, without original color_a.
        pixels(render(fault), {0.f, 0.f, 0.f, 1.f});
    }
    EXPECT_EQ(corruptions, 1u) << "one real pooled upload reached the private calibration";
    pixels(render(state()), r::fragment_draw::color_a);
    EXPECT_TRUE(close_target(isolated_output));
}
TEST_F(FragmentScalarBankGpu, GenuineAdjacentBankDrawsPreserveNoncommutativeFixedFunctionBlend) {
    scene.write(r::fragment_draw::color_b, 0x100);
    auto a = state(), b = state();
    const uint64_t second_address = scene.data.address + 0x100;
    b.sh[p::SPI_SHADER_USER_DATA_PS_0] = uint32_t(second_address);
    b.sh[p::SPI_SHADER_USER_DATA_PS_0 + 1] = uint32_t(second_address >> 32u);
    // Actual AMD blend fields already decoded by the normal renderer: color SrcAlpha /
    // OneMinusSrcAlpha/Add, separate alpha One / OneMinusSrcAlpha/Add.
    for (auto* draw : {&a, &b})
        draw->cx[p::CB_BLEND0_CONTROL] =
            (1u << 30) | (1u << 29) | 4u | (5u << 8) | (1u << 16) | (5u << 24);
    auto ab = a;
    append(ab, b, 200);
    const auto expected = [](const auto& first, const auto& second) {
        std::array<float, 4> rgba{};
        for (uint32_t channel = 0; channel < 3; ++channel)
            rgba[channel] = second[channel] * .5f + first[channel] * .25f;
        rgba[3] = 1;
        return rgba;
    };
    const auto color_ab = expected(r::fragment_draw::color_a, r::fragment_draw::color_b);
    const auto color_ba = expected(r::fragment_draw::color_b, r::fragment_draw::color_a);
    ASSERT_NE(color_ab, color_ba);
    pixels(render(ab, 2), color_ab);
    f::DirectRegion other_output;
    ASSERT_TRUE(other_output.create());
    for (auto* draw : {&a, &b}) {
        draw->cx[p::CB_COLOR0_BASE] = uint32_t(other_output.address >> 8u);
        draw->cx[p::CB_COLOR0_BASE_EXT] = uint32_t(other_output.address >> 40u);
    }
    auto ba = b;
    append(ba, a, 200);
    pixels(render(ba, 2), color_ba);
    EXPECT_TRUE(close_target(other_output));
}
TEST_F(FragmentScalarBankGpu, PrivateThirdWaveInputFaultRollsBackTheEntireDraw) {
    static_assert(r::fragment_draw::width * r::fragment_draw::height == 3 * 64);
    pixels(render(state()), r::fragment_draw::color_a);
    f::DirectRegion isolated_output;
    ASSERT_TRUE(isolated_output.create());
    auto fault = state();
    fault.cx[p::CB_COLOR0_BASE] = uint32_t(isolated_output.address >> 8u);
    fault.cx[p::CB_COLOR0_BASE_EXT] = uint32_t(isolated_output.address >> 40u);
    uint32_t corruptions = 0;
    {
        auto& callback = r::fragment_scalar_wave_wire_calibration_for_test();
        struct Restore {
            r::FragmentScalarWaveWireCallback& callback;
            r::FragmentScalarWaveWireCallback previous;
            ~Restore() { callback = std::move(previous); }
        } restore{callback, std::move(callback)};
        callback = [&](const r::FragmentScalarWaveWireCalibration& wire) {
            ASSERT_EQ(wire.wave_index(), 2u);
            ASSERT_EQ(wire.scalar_register(), 3u);
            // The actual transfer must target the scalar body AFTER WIN1 and wave ID. A wrong
            // nearby descriptor word can also keep the pixels black, masking bad calibration.
            ASSERT_EQ(wire.target_word(),
                      uint64_t(wire.wave_input_base()) + 2u + wire.scalar_relative_word());
            ASSERT_TRUE(wire.replace_word3(scene.descriptor[3] ^ 1u));
            ++corruptions;
        };
        // Only wave-index2 input differs; the shared bank and other assembled waves stay genuine.
        // This is private wire calibration, not guest mutation or temporal GPU wave order. The
        // black oracle proves no attachment commit; earlier execution is not inferred from it.
        pixels(render(fault), {0.f, 0.f, 0.f, 1.f});
    }
    EXPECT_EQ(corruptions, 1u);
    pixels(render(state()), r::fragment_draw::color_a);
    EXPECT_TRUE(close_target(isolated_output));
}
}   // namespace
