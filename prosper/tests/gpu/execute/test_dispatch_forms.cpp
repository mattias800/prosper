// Runs programs through both forms of the CFG dispatcher, the loop around a switch and structured
// control flow, on the device. Random programs are also compared with a model of the guest wave
// (random_region.hpp); the service matrix, whose values other tests own, only form against form.
#include "fixtures/compute_runner.h"
#include "fixtures/dispatcher_route.hpp"
#include "gpu/recompiler/dispatcher/dispatcher_matrix.hpp"
#include "gpu/recompiler/dispatcher/random_region.hpp"
#include "gpu/recompiler/dispatcher/region_form.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {
namespace matrix = prosper::test::dispatcher;
using matrix::kLanes;
using matrix::Words;
using prosper::gpu::dispatcher::SwitchFormScope;
using prosper::gpu::ir::cfg::ServiceKind;

constexpr uint32_t kInputs = 8, kOutputs = 12;   // VGPRs per lane, as compile_compute declares

struct Forms {
    matrix::Compiled structured, switched;
};
Forms compile_forms(const Words& code, const matrix::Variant& variant) {
    Forms forms;
    forms.structured = matrix::compile_compute(code, variant);
    const SwitchFormScope scope;
    forms.switched = matrix::compile_compute(code, variant);
    return forms;
}

Words run(const Words& module, const Words& input, const matrix::Variant& variant) {
    std::vector<float> floats;
    floats.reserve(input.size());
    for (const uint32_t word : input) floats.push_back(std::bit_cast<float>(word));
    const auto lanes = static_cast<uint32_t>(input.size() / kInputs);
    const auto out =
        prosper::test::run_compute(module, floats, lanes, lanes * kOutputs, {}, {}, nullptr,
                                   variant.lanes, nullptr, nullptr, nullptr, variant.wave);
    Words words;
    words.reserve(out.size());
    for (const float value : out) words.push_back(std::bit_cast<uint32_t>(value));
    return words;
}

bool device_runs(uint32_t wave) {
    return prosper::test::default_compute_required_subgroup_supported(wave, kLanes);
}

// Small random words: v0 and v1 steer the branches, v4 and v5 are data.
Words random_input(uint32_t lanes, uint32_t seed) {
    std::mt19937 random(seed);
    Words input(size_t{lanes} * kInputs);
    for (size_t i = 0; i < input.size(); ++i) {
        const uint32_t reg = i % kInputs;
        const uint32_t range = reg == 0 ? 10 : reg == 1 ? 4 : reg == 5 ? 80 : 1000;
        input[i] = std::uniform_int_distribution<uint32_t>(0, range - 1)(random);
    }
    return input;
}

Words expected_v4(const matrix::Block& program, const Words& input, uint32_t launched) {
    Words expected;
    for (size_t first = 0; first < input.size(); first += size_t{kLanes} * kInputs) {
        matrix::RegionWave wave;
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
            const uint32_t* const regs = &input[first + size_t{lane} * kInputs];
            wave.v0[lane] = regs[0];
            wave.v1[lane] = regs[1];
            wave.v4[lane] = regs[4];
            wave.v5[lane] = regs[5];
            if (first / kInputs + lane >= launched) wave.exec &= ~(1ull << lane);
        }
        wave.run(program, 0);
        expected.insert(expected.end(), wave.v4.begin(), wave.v4.end());
    }
    return expected;
}

Words column(const Words& output, uint32_t reg) {
    Words out;
    for (size_t at = reg; at < output.size(); at += kOutputs) out.push_back(output[at]);
    return out;
}

// Compiles the programs of `seeds` seeds, runs both forms and compares them with the model.
void check_random_programs(const matrix::Variant& variant, uint32_t seeds) {
    // compile_compute's padded launch: only the first 100 invocations run.
    const uint32_t launched = variant.partial ? 100 : 2 * kLanes;
    size_t structured = 0, loops = 0, ifs = 0;
    for (uint32_t seed = 1; seed <= seeds; ++seed) {
        SCOPED_TRACE(seed);
        const auto program = matrix::RegionGenerator(seed).program();
        const auto code = matrix::RegionWriter::write(program);
        const prosper::gpu::dispatcher::RegionFormCapture regions;
        const auto forms = compile_forms(code, variant);
        ASSERT_EQ(forms.structured.rejection, forms.switched.rejection);
        ASSERT_FALSE(forms.structured.module.empty()) << forms.structured.rejection;
        ASSERT_EQ(regions.records().size(), 2u);
        structured += regions.records()[0].structured();
        loops += regions.records()[0].loops;
        ifs += regions.records()[0].ifs;
        ASSERT_EQ(prosper::test::dispatcher_regions(forms.switched.module).switched, 1u);

        const auto input = random_input(2 * kLanes, seed);
        const auto expected = expected_v4(program, input, launched);
        EXPECT_EQ(column(run(forms.structured.module, input, variant), 4), expected);
        EXPECT_EQ(column(run(forms.switched.module, input, variant), 4), expected);
    }
    std::printf("dispatch-forms %s structured=%zu loops=%zu ifs=%zu\n", variant.name().c_str(),
                structured, loops, ifs);
    EXPECT_GT(structured, seeds * 9 / 10);
    EXPECT_GT(loops, seeds);
    EXPECT_GT(ifs, 2 * seeds);
}

TEST(DispatchForms, RandomNestedProgramsComputeWhatTheWaveDoes) {
    if (!device_runs(64)) GTEST_SKIP() << "no Vulkan device with a required subgroup of 64";
    check_random_programs({.wave = 64, .native = 64, .lanes = kLanes}, 100);
}

// Lanes past the launch size run nothing, keep their registers, and no vote or swizzle sees them.
TEST(DispatchForms, LanesOutsideThePaddedLaunchStayOut) {
    if (!device_runs(64)) GTEST_SKIP() << "no Vulkan device with a required subgroup of 64";
    check_random_programs({.wave = 64, .native = 64, .lanes = kLanes, .partial = true}, 30);
}

// LDS and GDS bodies are left out: their memory starts undefined here, or is shared by the waves.
bool has_defined_memory(ServiceKind kind) {
    return kind != ServiceKind::Append && kind != ServiceKind::LdsStore &&
           kind != ServiceKind::LdsFminmax;
}

TEST(DispatchForms, EveryServiceKindComputesTheSameInBothForms) {
    size_t compared = 0;
    for (const uint32_t wave : {64u, 32u}) {
        if (!device_runs(wave)) continue;
        const matrix::Variant variant{.wave = wave, .native = wave, .lanes = wave};
        for (const auto& body : matrix::bodies()) {
            if (!has_defined_memory(body.target)) continue;
            for (const auto frame : {matrix::Frame::Straight, matrix::Frame::Loop,
                                     matrix::Frame::VccGuard, matrix::Frame::ExecGuard}) {
                SCOPED_TRACE(std::string(body.name) + '/' + matrix::frame_name(frame) + '/' +
                             variant.name());
                const auto forms = compile_forms(matrix::program(body, frame, wave), variant);
                if (forms.structured.module.empty()) continue;
                // A trap inside the loop does not nest, so there is only one form.
                if (forms.structured.module == forms.switched.module) {
                    EXPECT_STREQ(body.name, "Trap");
                    continue;
                }
                const auto input = random_input(2 * wave, 7);
                const auto output = run(forms.structured.module, input, variant);
                ASSERT_FALSE(output.empty());
                EXPECT_EQ(output, run(forms.switched.module, input, variant));
                ++compared;
            }
        }
    }
    if (!compared) GTEST_SKIP() << "no Vulkan device with a required subgroup of 32 or 64";
    std::printf("dispatch-forms compared=%zu\n", compared);
    EXPECT_GT(compared, 100u);
}

}   // namespace
