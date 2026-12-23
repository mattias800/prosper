// #5519: whether BaryCoordKHR stands behind a draw's I/J words is a compile input. It reaches the
// compiler from the producer, separates cache entries, and is kept by every recording.
#include "build_revision.hpp"
#include "fixtures/ps_pull_model_fixture.hpp"
#include "gpu/capture/fragment_compile_case.hpp"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/diagnostics/refused_graphics_inputs.hpp"
#include "gpu/diagnostics/refused_shader_inputs.hpp"
#include "gpu/recompiler/fragment_barycentrics.hpp"
#include "fixtures/pixel_barycentrics.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace prosper::gpu {
namespace {
namespace fixture = prosper::test::ps_pull;
using namespace prosper::test::pixel_barycentrics;
using Offered = PixelBarycentrics;

FragmentCompileCase compile_case(Offered offered) {
    FragmentCompileCase c;
    c.compiler = std::string(prosper::embedded_build_revision()) + ':' +
                 prosper::embedded_build_source_identity();
    c.program_address = 0x10005519;
    c.code = compared();
    c.has_system_inputs = true;
    c.system_inputs = mapping(kPerspCenter, offered);
    c.wave32 = true;
    c.interpolation = fragment_interpolation_layout(c.code.data(), c.code.size(), &c.system_inputs);
    std::vector<uint32_t> source;
    {
        const CompilerChoiceScope choices(c.choices);
        TerminalRejectCapture rejection;
        source = recompile_fragment(c.code.data(), c.code.size(), nullptr, &c.system_inputs,
                                    UINT32_MAX, &c.interpolation, c.wave32,
                                    {RecompileDiagnosticStage::Fragment, c.program_address});
        const auto rejects = rejection.take();
        if (!rejects.empty())
            c.expected_reject = rejects.back().first + " " + rejects.back().second;
    }
    finish_fragment_compile_case(c, std::move(source));
    return c;
}

GpuCaptureFile frame(Offered drawn, Offered failed_with) {
    GpuCaptureFile c;
    c.metadata.title_id = "PPSA00000";
    c.metadata.width = c.metadata.height = 8;
    GpuCapturedDraw draw;
    draw.vs = {0x07230203, 0x00010000, 0, 5,          0, 0x0003000e, 0,         1, 0x0005000f, 0,
               1,          0x6e69616d, 0, 0x00020013, 2, 0x00030021, 3,         2, 0x00050036, 2,
               1,          0,          3, 0x000200f8, 4, 0x000100fd, 0x00010038};
    draw.fs = draw.vs;
    draw.fs[9] = 4;
    draw.fs.insert(draw.fs.begin() + 13, {0x00030010, 1, 7});
    draw.command_order = 1;
    draw.vertex_count = draw.raw_draw_count = 3;
    draw.has_system_inputs = true;
    draw.system_inputs = mapping(kPerspCenter, drawn);
    c.draws.push_back(draw);
    c.operations.push_back({SubmitOperationKind::Draw, 0, 1, true});
    GpuCapturedOperationFailure failed;
    failed.source_index = 1;
    failed.command_order = 2;
    failed.reason = RealizationFailureReason::ShaderRecompile;
    failed.vertex_retry_config_available = failed.fragment_retry_config_available =
        failed.has_system_inputs = true;
    failed.system_inputs = mapping(kPerspCenter, failed_with);
    c.failure_diagnostics.push_back(failed);
    c.operations.push_back({SubmitOperationKind::Draw, 1, 2, false});
    return c;
}

// `vertex` null: the fixture's ordinary vertex program.
fixture::Owners* programs(const std::vector<uint32_t>* vertex = nullptr) {
    prosper::register_builtin_hle();
    const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapNamedFlexibleMemory"));
    uint64_t address = 0;
    if (!map || map(reinterpret_cast<uint64_t>(&address), 0x10000, 2, 0,
                    reinterpret_cast<uint64_t>("barycentric-programs"), 0) != 0)
        return nullptr;
    // The AGC registry keeps the owner, so the mapping stays for the life of the process.
    auto& owner = *std::construct_at(reinterpret_cast<fixture::Owners*>(address));
    if (!fixture::register_program(owner.vs, true,
                                   vertex ? *vertex : fixture::vertex_words(fixture::ClipW::One)) ||
        !fixture::register_program(owner.ps, false, compared()))
        return nullptr;
    return &owner;
}
bool realize(fixture::Owners& owner, uint32_t primitive_type, DrawItem& out,
             OperationRealizationFailure* failure, uint32_t shader_stages = 0,
             uint32_t raster_mode = 0) {
    GpuState state;
    for (const auto* program : {&owner.vs, &owner.ps})
        for (const auto& reg : program->registers) state.sh[reg.offset] = reg.value;
    using namespace prosper::agc;
    state.uc[Pm4::VGT_PRIMITIVE_TYPE] = primitive_type;
    state.cx[Pm4::CB_TARGET_MASK] = state.cx[Pm4::CB_SHADER_MASK] = 15;
    state.cx[Pm4::SPI_PS_IN_CONTROL] = 0;
    state.cx[Pm4::VGT_SHADER_STAGES_EN] = shader_stages;
    state.cx[Pm4::PA_SU_SC_MODE_CNTL] = raster_mode;
    state.cx[Pm4::SPI_PS_INPUT_ENA] = state.cx[Pm4::SPI_PS_INPUT_ADDR] = kPerspCenter;
    state.sh[Pm4::SPI_SHADER_PGM_RSRC2_PS] = 0;
    GpuState::Draw packet;
    packet.index_count = 3;
    packet.instance_count = 1;
    packet.command_order = 1;
    state.draws.push_back(packet);
    return realize_draw_item(state, &state.draws[0], 3, 64, false, out, failure, true);
}
}   // namespace

TEST(BarycentricCompileInputs, OnlyADrawThatLoadsAPairKeepsTheOffer) {
    EXPECT_EQ(mapping(kPerspCenter, Offered::PerPixel).barycentrics, Offered::PerPixel);
    PixelSystemInputMapping reserved{0x100u, 0x100u | kPerspCenter};   // ADDR alone loads nothing
    reserved.retain_barycentrics(Offered::PerPixel);
    EXPECT_EQ(reserved.barycentrics, Offered::Unavailable);
    reserved.barycentrics = Offered::PerPixel;
    EXPECT_FALSE(reserved.canonical());
    EXPECT_EQ(mapping(1u << 3, Offered::PerPixel).barycentrics, Offered::Unavailable);
}

TEST(BarycentricCompileInputs, ARecordedCaseReplaysItsOwnOffer) {
    const auto offered = compile_case(Offered::PerPixel);
    ASSERT_TRUE(offered.complete) << offered.reason;
    ASSERT_TRUE(offered.expected_produced) << offered.expected_reject;
    const auto bytes = encode_fragment_compile_case(offered);
    EXPECT_EQ(bytes.at(8), 12u);
    const auto loaded = decode_fragment_compile_case(bytes);
    EXPECT_EQ(loaded.system_inputs, offered.system_inputs);
    EXPECT_EQ(replay_fragment_compile_case(loaded, true), offered.source);

    const auto without = compile_case(Offered::Unavailable);
    ASSERT_TRUE(without.complete) << without.reason;
    EXPECT_FALSE(without.expected_produced);
    const auto older = encode_fragment_compile_case(without);
    EXPECT_LT(older.at(8), 12u);
    EXPECT_EQ(decode_fragment_compile_case(older).system_inputs.barycentrics, Offered::Unavailable);

    auto unowned = offered;
    unowned.has_system_inputs = false;
    EXPECT_THROW(encode_fragment_compile_case(unowned), std::runtime_error);
}

TEST(BarycentricCompileInputs, AFrameKeepsEachDrawsOffer) {
    for (const auto& c : {frame(Offered::PerPixel, Offered::Unavailable),
                          frame(Offered::Unavailable, Offered::PerPixelAndSample)}) {
        std::vector<uint8_t> bytes;
        std::string error;
        ASSERT_TRUE(serialize_gpu_capture(c, bytes, error)) << error;
        EXPECT_EQ(bytes.at(8), 82u);
        GpuCaptureFile loaded;
        ASSERT_TRUE(deserialize_gpu_capture(bytes, loaded, error)) << error;
        EXPECT_EQ(loaded.draws.at(0).system_inputs, c.draws[0].system_inputs);
        EXPECT_EQ(loaded.failure_diagnostics.at(0).system_inputs,
                  c.failure_diagnostics[0].system_inputs);
    }
    std::vector<uint8_t> bytes;
    std::string error;
    ASSERT_TRUE(
        serialize_gpu_capture(frame(Offered::Unavailable, Offered::Unavailable), bytes, error));
    EXPECT_LT(bytes.at(8), 82u);
    auto invalid = frame(Offered::PerPixel, Offered::Unavailable);
    invalid.draws[0].system_inputs.barycentrics = static_cast<Offered>(3);
    EXPECT_FALSE(serialize_gpu_capture(invalid, bytes, error));
}

TEST(BarycentricCompileInputs, ARefusedRecordCanBeReplayedAsIfTheDeviceHadIt) {
    RefusedShaderInputs inputs;
    EXPECT_FALSE(assume_pixel_barycentrics(inputs));
    auto graphics = std::make_shared<RefusedGraphicsInputs>();
    graphics->invocation = compile_case(Offered::Unavailable);
    inputs.graphics = graphics;
    ASSERT_TRUE(assume_pixel_barycentrics(inputs));
    EXPECT_EQ(inputs.graphics->invocation.system_inputs.barycentrics, Offered::PerPixelAndSample);
    EXPECT_FALSE(assume_pixel_barycentrics(inputs)) << "a record's own answer stays";
}

TEST(BarycentricCompileInputs, TheProducerAsksTheDevice) {
    auto* owner = programs();
    ASSERT_NE(owner, nullptr);
    reset_pixel_barycentrics_for_test();
    DrawItem before, triangles;
    OperationRealizationFailure failure;
    EXPECT_FALSE(realize(*owner, 4, before, &failure));
    EXPECT_EQ(failure.system_inputs.barycentrics, Offered::Unavailable);

    publish_pixel_barycentrics(Offered::PerPixel);
    // The refusal above is cached under its own key.
    ASSERT_TRUE(realize(*owner, 4, triangles, nullptr));
    EXPECT_EQ(triangles.system_inputs.barycentrics, Offered::PerPixel);
    EXPECT_TRUE(spirv_reads_barycentrics(triangles.fs_words()));
    reset_pixel_barycentrics_for_test();
}

// Only a list's and a strip's weights are the guest's I and J: a fan's are rotated, lines and points
// have others, and the triangles that stand for a rectangle or a patch are not the guest's.
TEST(BarycentricCompileInputs, OnlyListsAndStripsAreOffered) {
    auto* owner = programs();
    ASSERT_NE(owner, nullptr);
    reset_pixel_barycentrics_for_test();
    publish_pixel_barycentrics(Offered::PerPixel);
    for (uint32_t type = 0; type <= 20; ++type) {
        DrawItem item;
        OperationRealizationFailure failure;
        const bool drawn = realize(*owner, type, item, &failure);
        const bool offered = type == 4 || type == 6;
        EXPECT_EQ(drawn, offered) << "VGT_PRIMITIVE_TYPE " << type;
        EXPECT_EQ(drawn ? item.system_inputs.barycentrics : failure.system_inputs.barycentrics,
                  offered ? Offered::PerPixel : Offered::Unavailable)
            << "VGT_PRIMITIVE_TYPE " << type;
    }
    reset_pixel_barycentrics_for_test();
}

// A draw whose vertex program is refused can only take the NGG subgroup path, whose raster commit
// may order the corners differently. The pixel program is then compiled without the offer.
TEST(BarycentricCompileInputs, AnNggDrawThatReordersItsCornersIsNotOffered) {
    const std::vector<uint32_t> refused{0xbe802200u /* s_rfe_b64 s[0:1] */, 0xbf810000u};
    auto* owner = programs(&refused);
    ASSERT_NE(owner, nullptr);
    reset_pixel_barycentrics_for_test();
    publish_pixel_barycentrics(Offered::PerPixel);
    constexpr uint32_t kPrimgen = 1u << 13, kProvokingLast = 1u << 19;
    const auto offered = [&](uint32_t type, uint32_t stages, uint32_t raster_mode) {
        DrawItem item;
        OperationRealizationFailure failure;
        EXPECT_FALSE(realize(*owner, type, item, &failure, stages, raster_mode));
        return failure.system_inputs.barycentrics;
    };
    EXPECT_EQ(offered(4, kPrimgen, 0), Offered::PerPixel);
    EXPECT_EQ(offered(4, kPrimgen, kProvokingLast), Offered::Unavailable);
    EXPECT_EQ(offered(6, kPrimgen, 0), Offered::Unavailable);
    // The ordinary path keeps the guest's order whatever the provoking vertex is.
    EXPECT_EQ(offered(4, 0, kProvokingLast), Offered::PerPixel);
    reset_pixel_barycentrics_for_test();
}
}   // namespace prosper::gpu
