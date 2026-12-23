// v_readfirstlane_b32 in compute on a host subgroup of the guest wave's size, on the device.
//
// RDNA2 ISA 70648, VOP1 opcode 2: the result is the source of the lowest lane EXEC holds, and of
// lane 0 when EXEC is zero. Every lane has its own source value here, so a result that is each
// lane's own shows. Each program runs through the structured emitters and through both forms of the
// dispatcher. Words were assembled with llvm-mc -mcpu=gfx1030.
#include "fixtures/compute_runner.h"
#include "gpu/recompiler/dispatcher/dispatcher_matrix.hpp"
#include "gpu/recompiler/dispatcher/region_form.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace matrix = prosper::test::dispatcher;
using matrix::Words;

constexpr uint32_t kInputs = 8, kOutputs = 12;   // VGPRs per lane, as compile_compute declares
constexpr uint32_t kGroups = 2;   // workgroups of one wave

// What a lane is given: v0 its number, v1 a value of its own, v2 one of four, v3 the bound below
// which lanes stay active.
constexpr uint32_t own_value(uint32_t group, uint32_t lane) {
    return 0x5a000000u + group * 0x1000u + lane * 3u;
}
constexpr uint32_t shared_value(uint32_t group, uint32_t lane) {
    return 40u + (lane + group) % 4u;
}

using Predicate = std::function<bool(uint32_t lane)>;   // v0 is `lane` when it holds, else 1000
Words inputs(uint32_t wave, const Predicate& active) {
    Words words;
    for (uint32_t group = 0; group < kGroups; ++group)
        for (uint32_t lane = 0; lane < wave; ++lane)
            words.insert(words.end(), {active(lane) ? lane : 1000u, own_value(group, lane),
                                       shared_value(group, lane), 999u, 0u, 0u, 0u, 0u});
    return words;
}
uint32_t first_active(uint32_t wave, const Predicate& active) {
    for (uint32_t lane = 0; lane < wave; ++lane)
        if (active(lane)) return lane;
    return 0;   // the ISA's lane for an empty EXEC
}

struct ActiveSet {
    const char* name;
    Predicate active;
};
std::vector<ActiveSet> active_sets(uint32_t wave) {
    return {{"all", [](uint32_t) { return true; }},
            {"from-5", [](uint32_t lane) { return lane >= 5; }},
            {"every-third", [](uint32_t lane) { return lane % 3 == 2; }},
            {"upper-half", [=](uint32_t lane) { return lane >= wave / 2; }},
            {"last", [=](uint32_t lane) { return lane == wave - 1; }},
            {"none", [](uint32_t) { return false; }}};
}

Words run(const Words& module, const Words& input, uint32_t wave) {
    std::vector<float> floats;
    for (const uint32_t word : input) floats.push_back(std::bit_cast<float>(word));
    const uint32_t lanes = kGroups * wave;
    const auto out = prosper::test::run_compute(module, floats, lanes, lanes * kOutputs, {}, {},
                                                nullptr, wave, nullptr, nullptr, nullptr, wave);
    Words words;
    for (const float value : out) words.push_back(std::bit_cast<uint32_t>(value));
    return words;
}

using Expected = std::function<uint32_t(uint32_t group, uint32_t lane)>;
class NativeComputeReadfirstlane : public testing::TestWithParam<uint32_t> {
protected:
    void SetUp() override {
        if (!prosper::test::default_compute_required_subgroup_supported(wave(), wave()))
            GTEST_SKIP() << "no Vulkan device with a required subgroup of " << wave();
    }
    static uint32_t wave() { return GetParam(); }

    // The program as each route emits it.
    static std::vector<std::pair<std::string, Words>> modules(const Words& code, bool body) {
        std::vector<std::pair<std::string, Words>> out;
        matrix::Variant variant{.wave = wave(), .native = wave(), .lanes = wave()};
        const auto add = [&](const char* name) {
            auto compiled = matrix::compile_compute(code, variant);
            EXPECT_FALSE(compiled.module.empty()) << name << ": " << compiled.rejection;
            out.emplace_back(name, std::move(compiled.module));
        };
        add("dispatcher");
        {
            const prosper::gpu::dispatcher::SwitchFormScope scope;
            add("dispatcher-switch");
        }
        variant.body = true;
        if (body) add("body");
        return out;
    }
    // One output register of every lane, on every route.
    static void check(const Words& code, const Predicate& active, uint32_t reg,
                      const Expected& expected, bool body = true) {
        const auto input = inputs(wave(), active);
        for (const auto& [route, module] : modules(code, body)) {
            SCOPED_TRACE(route);
            const auto output = run(module, input, wave());
            ASSERT_EQ(output.size(), size_t{kGroups} * wave() * kOutputs);
            Words got, want;
            for (uint32_t group = 0; group < kGroups; ++group)
                for (uint32_t lane = 0; lane < wave(); ++lane) {
                    got.push_back(output[(size_t{group} * wave() + lane) * kOutputs + reg]);
                    want.push_back(expected(group, lane));
                }
            EXPECT_EQ(got, want);
        }
    }
};
INSTANTIATE_TEST_SUITE_P(Waves, NativeComputeReadfirstlane, testing::Values(64u, 32u),
                         [](const auto& info) { return "Wave" + std::to_string(info.param); });

TEST_P(NativeComputeReadfirstlane, TakesTheLowestActiveLane) {
    // s4 = 7; saveexec(v0 < v3); s4 = readfirstlane(v1); restore; v6 = s4
    const Words code = wave() == 64 ? Words{0xbe840387u, 0x7d820700u, 0xbe88246au, 0x7e080501u,
                                            0xbefe0408u, 0x7e0c0204u, 0xbf810000u}
                                    : Words{0xbe840387u, 0x7d820700u, 0xbe883c6au, 0x7e080501u,
                                            0xbefe0308u, 0x7e0c0204u, 0xbf810000u};
    for (const auto& [name, active] : active_sets(wave())) {
        SCOPED_TRACE(name);
        const uint32_t first = first_active(wave(), active);
        check(code, active, 6, [&](uint32_t group, uint32_t) { return own_value(group, first); });
    }
}

TEST_P(NativeComputeReadfirstlane, AReadThatIsSkippedLeavesTheOldValue) {
    // The same with an s_cbranch_execz over the read: lanes that are off get the wave's s4 as well.
    const Words code = wave() == 64 ? Words{0xbe840387u, 0x7d820700u, 0xbe88246au, 0xbf880001u,
                                            0x7e080501u, 0xbefe0408u, 0x7e0c0204u, 0xbf810000u}
                                    : Words{0xbe840387u, 0x7d820700u, 0xbe883c6au, 0xbf880001u,
                                            0x7e080501u, 0xbefe0308u, 0x7e0c0204u, 0xbf810000u};
    for (const auto& [name, active] : active_sets(wave())) {
        SCOPED_TRACE(name);
        const uint32_t first = first_active(wave(), active);
        check(code, active, 6, [&](uint32_t group, uint32_t) {
            return active(first) ? own_value(group, first) : 7u;
        });
    }
}

TEST_P(NativeComputeReadfirstlane, ElectsOneLane) {
    // The once-per-wave idiom: EXEC = the lanes whose v1 is the first lane's, v6 = 1 there.
    const Words code = wave() == 64 ? Words{0x7e080501u, 0x7d8a0204u, 0xbeea086au, 0xbe88246au,
                                            0x7e0c0281u, 0xbefe0408u, 0xbf810000u}
                                    : Words{0x7e080501u, 0x7d8a0204u, 0xbeea076au, 0xbe883c6au,
                                            0x7e0c0281u, 0xbefe0308u, 0xbf810000u};
    check(
        code, [](uint32_t) { return true; }, 6,
        [](uint32_t, uint32_t lane) { return lane == 0 ? 1u : 0u; });
}

// Index waterfalls: every lane must see its own index in the body, and a read behind the loop is
// the first lane's again.
TEST_P(NativeComputeReadfirstlane, AWaterfallVisitsEveryIndex) {
    // while: s4 = readfirstlane(v2); cmpx_eq(s4, v2); v6 = s4 + v1; remaining &= ~exec; scc1
    const Words scc =
        wave() == 64
            ? Words{0xbe88047eu, 0xbe8a047eu, 0x7e080502u, 0x7da40404u, 0x4a0c0204u, 0x8a887e08u,
                    0xbefe0408u, 0xbf85fffau, 0xbefe040au, 0x7e0a0501u, 0x7e0e0205u, 0xbf810000u}
            : Words{0xbe88037eu, 0xbe8a037eu, 0x7e080502u, 0x7da40404u, 0x4a0c0204u, 0x8a087e08u,
                    0xbefe0308u, 0xbf85fffau, 0xbefe030au, 0x7e0a0501u, 0x7e0e0205u, 0xbf810000u};
    // while: s4 = readfirstlane(v2); saveexec(s4 == v2); v6 = s4 + v1; exec ^= saved; execnz
    const Words execnz =
        wave() == 64
            ? Words{0xbe88047eu, 0x7e080502u, 0x7d840404u, 0xbe8a246au, 0x4a0c0204u, 0x89fe0a7eu,
                    0xbf89fffau, 0xbefe0408u, 0x7e0a0501u, 0x7e0e0205u, 0xbf810000u}
            : Words{0xbe88037eu, 0x7e080502u, 0x7d840404u, 0xbe8a3c6au, 0x4a0c0204u, 0x897e0a7eu,
                    0xbf89fffau, 0xbefe0308u, 0x7e0a0501u, 0x7e0e0205u, 0xbf810000u};
    const Predicate all = [](uint32_t) { return true; };
    // CONFIDENCE: HIGH -- the B32 form of the first loop is refused on every route.
    for (const auto& [name, code] : {std::pair{"scc", scc}, std::pair{"execnz", execnz}}) {
        SCOPED_TRACE(name);
        if (wave() == 32 && code == scc) {
            for (const bool body : {false, true})
                EXPECT_TRUE(matrix::compile_compute(
                                code, {.wave = 32, .native = 32, .lanes = 32, .body = body})
                                .module.empty());
            continue;
        }
        check(code, all, 6, [](uint32_t group, uint32_t lane) {
            return shared_value(group, lane) + own_value(group, lane);
        });
        check(code, all, 7, [](uint32_t group, uint32_t) { return own_value(group, 0); });
    }
}

// A second read in the waterfall takes the first of the lanes that hold the index. The branches
// behind the loop have no structured form, so emit_body hands the program to the dispatcher, which
// takes the waterfall's back edge.
TEST_P(NativeComputeReadfirstlane, AReadInAWaterfallTheDispatcherRunsIsTheVisitsFirstLane) {
    if (wave() != 64) GTEST_SKIP() << "the B32 form of this loop is refused";
    // while: s4 = readfirstlane(v2); cmpx_eq(s4, v2); s6 = readfirstlane(v1); v6 = s6;
    // remaining &= ~exec; scc1
    const Words code{0xbe88047eu, 0xbe8a047eu, 0x7e080502u, 0x7da40404u, 0x7e0c0501u, 0x7e0c0206u,
                     0x8a887e08u, 0xbefe0408u, 0xbf85fff9u, 0xbefe040au,
                     // two sides that meet in a third block
                     0x7e040280u, 0x7c020100u, 0xbf860001u, 0x7e040281u, 0x7d840100u, 0xbf870001u,
                     0xbf82fffdu, 0xbf810000u};
    check(
        code, [](uint32_t) { return true; }, 6,
        [](uint32_t group, uint32_t lane) {
            const uint32_t index = shared_value(group, lane);
            return own_value(group, first_active(wave(), [&](uint32_t other) {
                                 return shared_value(group, other) == index;
                             }));
        });
}

// Each lane runs v2 - 40 more trips and then waits for the rest with EXEC clear, so the lowest
// active lane changes from trip to trip. Behind the loop every lane reads the wave's s4 and s5: the
// structured emitters refuse that, so they get the program without those reads.
TEST_P(NativeComputeReadfirstlane, FollowsExecThroughALoopLanesLeave) {
    // v7 = v1; do { s4 = readfirstlane(v7); v6 += s4; v7 += 1; s5 += 1; exec &= 0 < v5; v5 -= 1 }
    // while (exec); v8 = s4; v9 = s5
    const Words code =
        wave() == 64
            ? Words{0xbe88047eu, 0x7e0c0280u, 0x7e0e0301u, 0x4e0a04a8u, 0xbe850380u, 0x7e080507u,
                    0x4a0c0c04u, 0x4a0e0e81u, 0x80058105u, 0x7d820a80u, 0x87fe6a7eu, 0xbf880002u,
                    0x4a0a0ac1u, 0xbf82fff7u, 0xbefe0408u, 0x7e100204u, 0x7e120205u, 0xbf810000u}
            : Words{0xbe88037eu, 0x7e0c0280u, 0x7e0e0301u, 0x4e0a04a8u, 0xbe850380u, 0x7e080507u,
                    0x4a0c0c04u, 0x4a0e0e81u, 0x80058105u, 0x7d820a80u, 0x877e6a7eu, 0xbf880002u,
                    0x4a0a0ac1u, 0xbf82fff7u, 0xbefe0308u, 0x7e100204u, 0x7e120205u, 0xbf810000u};
    Words inside = code;
    inside[inside.size() - 3] = inside[inside.size() - 2] = 0xbf800000u;   // s_nop
    const Predicate all = [](uint32_t) { return true; };
    const auto trips = [](uint32_t group, uint32_t lane) {
        return shared_value(group, lane) - 40u;
    };
    const auto published = [&](uint32_t group, uint32_t trip) {
        const uint32_t first =
            first_active(wave(), [&](uint32_t lane) { return trips(group, lane) >= trip; });
        return own_value(group, first) + trip;
    };
    check(inside, all, 6, [&](uint32_t group, uint32_t lane) {
        uint32_t sum = 0;
        for (uint32_t trip = 0; trip <= trips(group, lane); ++trip) sum += published(group, trip);
        return sum;
    });
    EXPECT_TRUE(matrix::compile_compute(
                    code, {.wave = wave(), .native = wave(), .lanes = wave(), .body = true})
                    .module.empty());
    check(code, all, 9, [](uint32_t, uint32_t) { return 4u; }, false);
    check(code, all, 8, [&](uint32_t group, uint32_t) { return published(group, 3); }, false);
}

}   // namespace
