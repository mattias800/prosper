// PROSPER_RECORD_COMPILES keeps accepted programs too, and a replay of one gives the live module.
// The switch is read once per process, so ctest sets it for this binary.
#include "gpu/diagnostics/compile_recording.hpp"

#include "fixtures/test_scratch.h"
#include "gpu/diagnostics/refused_graphics_inputs.hpp"
#include "gpu/diagnostics/refused_shader_dump.hpp"
#include "gpu/diagnostics/refused_shader_inputs.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/shader_cache_internal.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace prosper::gpu;
namespace fs = std::filesystem;

namespace {
void fresh(const char* name) {
    ASSERT_TRUE(compile_recording_on()) << "ctest sets PROSPER_RECORD_COMPILES for this test";
    const fs::path root = prosper_test::test_scratch_dir() / name;
    std::error_code ignored;
    fs::remove_all(root, ignored);
    reset_compile_recording_for_test(root.string());
    reset_refused_shader_dump_for_test(root.string());
    clear_shader_recompile_cache();
    clear_shader_analysis_cache();
}

std::vector<fs::path> recorded_programs() {
    std::vector<fs::path> out;
    if (const auto directory = compile_recording_directory(); !directory.empty())
        for (const auto& entry : fs::directory_iterator(directory))
            if (entry.path().extension() == ".bin") out.push_back(entry.path());
    return out;
}

std::vector<uint32_t> words_of(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
    std::vector<uint32_t> words(bytes.size() / 4);
    std::memcpy(words.data(), bytes.data(), words.size() * 4);
    return words;
}

// v_mov_b32 v0, `inline_constant`; the pixel shader exports it to MRT0, `complete` or not at all.
std::vector<uint32_t> pixel(uint32_t inline_constant, bool complete) {
    std::vector<uint32_t> code{0x7e000200u | inline_constant};
    if (complete) code.insert(code.end(), {0xf800180fu, 0x00000000u});
    code.push_back(0xbf810000u);
    return code;
}

std::vector<uint32_t> compile_pixel(const std::vector<uint32_t>& code) {
    const auto module = recompile_graphics_shader_cached_shared(ShaderProgramStage::Fragment,
                                                                code.data(), code.size(), nullptr);
    return module ? *module : std::vector<uint32_t>{};
}
}   // namespace

TEST(CompileRecording, AnAcceptedPixelProgramReplaysToTheLiveModule) {
    fresh("recorded_pixel");
    const auto code = pixel(0xf2, true);
    const auto live = compile_pixel(code);
    ASSERT_FALSE(live.empty());
    const auto programs = recorded_programs();
    ASSERT_EQ(programs.size(), 1u);
    EXPECT_EQ(words_of(programs[0]), code);
    const auto inputs = read_refused_shader_inputs(refused_shader_inputs_path(programs[0]));
    EXPECT_EQ(inputs.stage, "ps");
    EXPECT_EQ(inputs.live_reject, kLiveCompiled);
    const auto replay = replay_refused_shader_inputs(words_of(programs[0]), inputs);
    EXPECT_TRUE(replay.incomplete.empty()) << replay.incomplete;
    EXPECT_EQ(replay.spirv, live);
    EXPECT_TRUE(refused_shader_dump_directory().empty()) << "nothing was refused";
}

TEST(CompileRecording, AnAcceptedComputeProgramReplaysToTheLiveModule) {
    fresh("recorded_compute");
    const std::vector<uint32_t> code{0x7e000280u, 0xbf810000u};
    ComputeShaderConfig config;
    config.user_sgprs = {1, 2, 3};
    const auto live = recompile_compute_shader_cached(code.data(), code.size(), nullptr, config);
    ASSERT_FALSE(live.empty());
    const auto programs = recorded_programs();
    ASSERT_EQ(programs.size(), 1u);
    const auto inputs = read_refused_shader_inputs(refused_shader_inputs_path(programs[0]));
    EXPECT_EQ(inputs.live_reject, kLiveCompiled);
    EXPECT_EQ(inputs.compute.user_sgprs, config.user_sgprs);
    const auto replay = replay_refused_shader_inputs(words_of(programs[0]), inputs);
    EXPECT_TRUE(replay.incomplete.empty()) << replay.incomplete;
    EXPECT_EQ(replay.spirv, live);
}

TEST(CompileRecording, ARefusedProgramIsRecordedWithItsReasonAndStillDumped) {
    fresh("recorded_refusal");
    ASSERT_TRUE(compile_pixel(pixel(0x80, false)).empty());
    const auto programs = recorded_programs();
    ASSERT_EQ(programs.size(), 1u);
    const auto inputs = read_refused_shader_inputs(refused_shader_inputs_path(programs[0]));
    EXPECT_FALSE(inputs.live_reject.empty());
    EXPECT_NE(inputs.live_reject, kLiveCompiled);
    EXPECT_FALSE(refused_shader_dump_directory().empty());
}

TEST(CompileRecording, EachDistinctProgramIsWrittenOnce) {
    fresh("recorded_once");
    compile_pixel(pixel(0x80, true));
    clear_shader_recompile_cache();
    compile_pixel(pixel(0x80, true));
    EXPECT_EQ(recorded_programs().size(), 1u);
    compile_pixel(pixel(0x81, true));
    EXPECT_EQ(recorded_programs().size(), 2u);
}
