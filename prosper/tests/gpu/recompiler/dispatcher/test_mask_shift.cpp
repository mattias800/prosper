// v_lshlrev_b64, v_lshrrev_b64 and v_ashrrev_i64 of a lane mask: "the lanes of the wave from this one
// on", which ray tracing programs use to ask about their own quad (Grand Theft Auto V 0x413dd7300).
// Each program is compared with the model of a 64-lane wave (tools/shader_fuzz).
#include "fixtures/arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_wave32_dispatch_words.hpp"
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>
#include <tuple>

namespace {
using namespace prosper::shader_fuzz;

// A loop with two ways out makes each of these a program for the dispatcher. s[14:15] is 1 for a lane
// whose number has bit 1 or is above 50.
constexpr const char* kStart = "s_mov_b32 s20, 0\n"
                               "top:\n"
                               "s_add_u32 s20, s20, 1\n"
                               "s_cmp_lt_u32 s20, 3\n"
                               "s_cbranch_scc0 out\n"
                               "s_cmp_eq_u32 s20, 2\n"
                               "s_cbranch_scc1 out\n"
                               "s_branch top\n"
                               "out:\n"
                               "v_and_b32_e32 v5, 2, v0\n"
                               "v_cmp_lt_u32_e32 vcc, 50, v0\n"
                               "v_cndmask_b32_e32 v5, v5, v0, vcc\n"
                               "v_and_b32_e32 v12, 60, v0\n"
                               "v_mov_b32_e32 v1, 77\n"
                               "v_mov_b32_e32 v2, 99\n";
constexpr const char* kEnd = "v_xor_b32_e32 v3, v1, v2\n";

struct Case {
    const char* name;
    const char* text;
};
constexpr Case kCases[] = {
    {"RightByOwnQuad", "v_cmp_ne_u32_e32 vcc, 0, v5\n"
                       "v_lshrrev_b64 v[1:2], v12, vcc\n"},
    {"LeftBySix", "v_cmp_ne_u32_e64 s[14:15], 0, v5\n"
                  "v_lshlrev_b64 v[1:2], 6, s[14:15]\n"},
    {"ArithmeticRight", "v_cmp_ne_u32_e64 s[14:15], 0, v5\n"
                        "v_ashrrev_i64 v[1:2], v0, s[14:15]\n"},
    // The lanes that a branch left out keep both registers.
    {"WrittenByEXEC", "v_cmp_ne_u32_e64 s[14:15], 0, v5\n"
                      "s_mov_b64 s[18:19], exec\n"
                      "v_cmpx_lt_u32_e32 20, v0\n"
                      "v_lshrrev_b64 v[1:2], v12, s[14:15]\n"
                      "s_mov_b64 exec, s[18:19]\n"},
    // Two compares meet; either one leaves a mask.
    {"AComparisonOnEachWay", "v_cmp_ne_u32_e64 s[14:15], 0, v5\n"
                             "s_cmp_eq_u32 s20, 2\n"
                             "s_cbranch_scc0 over\n"
                             "v_cmp_gt_u32_e64 s[14:15], 9, v0\n"
                             "over:\n"
                             "v_lshrrev_b64 v[1:2], v12, s[14:15]\n"},
};

class MaskShift : public testing::TestWithParam<std::tuple<Case, Target>> {};

TEST_P(MaskShift, ReadsTheBitsOfTheOtherLanes) {
    const auto& [program, target] = GetParam();
    std::string error;
    const auto body = parse(std::string(kStart) + program.text + kEnd, error);
    if (!body) FAIL() << error;
    const Outcome out = Harness{}.run(*body, target);
    EXPECT_EQ(name(out.verdict), name(Verdict::Pass)) << out.detail;
}

INSTANTIATE_TEST_SUITE_P(Programs, MaskShift,
                         testing::Combine(testing::ValuesIn(kCases),
                                          testing::Values(Target::Compute0, Target::Ballot64)),
                         [](const auto& test) {
                             return std::string(std::get<0>(test.param).name) +
                                    (std::get<1>(test.param) == Target::Compute0 ? "" : "Ballot");
                         });

// A Wave32 save of EXEC leaves a mask in its register even where the source is a plain number, and the
// register still holds it in the next block (Grand Theft Auto V 0x413dc9a00).
TEST(SavedExecWave32, IsAMaskWhateverTheSourceIs) {
    using namespace prosper::gpu;
    std::string error;
    const auto body = parse("s_and_saveexec_b32 s14, 5\nv_mov_b32_e32 v1, 3\n", error);
    const auto encoded = body ? encode(*body) : std::nullopt;
    if (!encoded) FAIL() << error;
    const auto& code = *encoded;
    const std::vector<Rdna2Inst> ins{rdna2_decode_one(code.data(), code.size())};
    SpirvCompute b;
    b.allow_b32_masks = true;
    b.wave_size = 32;
    Wave32DispatchWords words(2);
    std::set<int> keys;
    std::unordered_set<uint32_t> compares;
    ASSERT_TRUE(analyze_wave32_dispatch_words(
        b, ins, {}, {0, 1}, {{1}, {}}, {}, words, keys, compares,
        [](const Rdna2Inst&) { return std::array{-1, -1}; }, {}, nullptr));
    EXPECT_TRUE(words.masks[1].contains(14));
}

// A launch of 100 lanes leaves the second wave without its last ones. Their bits are clear in what a
// compare wrote and set in its inverse, which nothing here can know.
TEST(MaskShiftLaunch, TakesOnlyWhatAComparisonWroteWhenLanesAreMissing) {
    const auto compiles = [](const std::string& text) {
        std::string error;
        const auto body = parse(kStart + text + kEnd, error);
        EXPECT_TRUE(body) << error;
        auto code = encode(with_frame(*body, Target::Compute0)).value();
        // ds_bpermute_b32 v6, v5, v5 has the last group launched whole, its missing lanes asleep.
        code.insert(code.end(), {0xdacc0000u, 0x06000505u, 0xbf810000u /* s_endpgm */});
        auto config = prosper::test::arbitrary_placeholder::config();
        config.native_subgroup_size = 0;
        config.exact_thread_extent = true;
        config.threads_x = 100;
        config.threads_y = config.threads_z = 1;
        auto resources = prosper::test::arbitrary_placeholder::table();
        resources.resources.at(0).size = kSlots * 128 * 4;
        return !prosper::gpu::recompile_compute(code.data(), code.size(), &resources, config)
                    .empty();
    };
    const std::string compare = "v_cmp_ne_u32_e64 s[14:15], 0, v5\n";
    EXPECT_TRUE(compiles(compare + "v_lshrrev_b64 v[1:2], v12, s[14:15]\n"));
    EXPECT_FALSE(compiles(compare + "s_not_b64 s[14:15], s[14:15]\n"
                                    "v_lshrrev_b64 v[1:2], v12, s[14:15]\n"));
}
}   // namespace
