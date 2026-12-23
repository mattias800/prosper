// A structured loop whose body leaves EXEC, or a saved mask, narrower than it found it. The next
// turn starts with that mask, so everything the body does above the narrowing is for fewer lanes
// than on the first turn. The emitter took the preheader's word that every lane was on, and wrote
// the registers in all of them on every turn. Drawn on the GPU.
#include "fixtures/dispatcher_route.hpp"
#include "fixtures/render_runner.h"
#include "fixtures/spirv_triangle.h"
#include "gpu/recompiler/rdna2_reg_state.hpp"
#include "gpu/recompiler/rdna2_cfg_divergent_shapes.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/structured/loop_full_masks.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;
constexpr uint32_t kWidth = 64, kHeight = 64;

void append(Words& code, const Words& more) {
    code.insert(code.end(), more.begin(), more.end());
}

// v<reg> = v<reg> * 3 ^ v5
Words mix(uint32_t reg) {
    return {(0x0bu << 25u) | (reg << 17u) | (reg << 9u) | 0x83u,
            (0x1du << 25u) | (reg << 17u) | (reg << 9u) | 0x105u};
}

// for (s<counter> = 0; s<counter> < 2; ++s<counter>) body
Words twice(uint32_t counter, const Words& body) {
    Words code{0xbe800380u | (counter << 16u)};
    append(code, body);
    append(code, {0x80008100u | (counter << 16u) | counter, 0xbf0a8200u | counter,
                  0xbf850000u | ((0u - static_cast<uint32_t>(body.size()) - 3u) & 0xffffu)});
    return code;
}

// for (s23 = 0;; ++s23) { test; if (s23 >= 2) break; body }
Words top_tested(const Words& test, const Words& body) {
    Words code{0xbe970380u};
    append(code, test);
    append(code, {0xbf0a8217u, 0xbf840002u + static_cast<uint32_t>(body.size())});
    append(code, body);
    append(code, {0x80178117u, 0xbf820000u | ((0u - static_cast<uint32_t>(code.size()) - 1u) & 0xffffu)});
    return code;
}

// if (s23 == 0) body
Words first_turn(const Words& body) {
    Words code{0xbf068017u, 0xbf840000u | static_cast<uint32_t>(body.size())};
    append(code, body);
    return code;
}

// The parts of a loop body.
Words branch() {
    return {0xbf068080u, 0xbf840000u};
}   // s_cmp_eq_u32 0, 0; s_cbranch_scc0 +0
Words low() {
    return {0x7d880e8bu};
}   // v_cmp_gt_u32 vcc, 11, v7: lanes 0..10
Words narrow() {
    return {0x7d880e8bu, 0xbeaa246au};
}   // and s_and_saveexec_b64 s[42:43], vcc

struct Shape {
    const char* name;
    Words loop;
    unsigned low, high;   // how often lanes 0..10 and the others mix
};

std::vector<Shape> shapes() {
    const auto body = [](std::initializer_list<Words> parts) {
        Words code;
        for (const auto& part : parts) append(code, part);
        return code;
    };
    const Words restore{0xbefe042au};   // s_mov_b64 exec, s[42:43]
    const Words save{0xbeac047eu}, load{0xbefe042cu};   // s[44:45] = exec; exec = s[44:45]
    const Words clear{0x87ac6a2cu};   // s_and_b64 s[44:45], s[44:45], vcc
    return {
        {"Exec", twice(22, body({mix(1), branch(), narrow()})), 2, 1},
        {"SavedMask", body({save, twice(22, body({load, mix(1), branch(), low(), clear}))}), 2, 1},
        {"OuterLoop", twice(23, body({twice(22, body({mix(1), branch()})), narrow()})), 4, 2},
        // The loop leaves from its test, where only lanes 0..10 are on.
        {"ExitBlock",
         body({top_tested({0x7da80e8bu}, body({branch(), {0xbefe04c1u}})), mix(1)}), 1, 0},
        // The inner loop writes neither mask, so the masks are whole where the arms of the if meet.
        {"LoopInIf",
         body({save, twice(23, body({first_turn(twice(22, body({mix(1), branch()}))), mix(1)})),
               load, mix(1)}), 5, 5},
        // Both breaks end the loop for the whole wave; the second is known in the first one's arm.
        {"TwoWaveBreaks",
         body({narrow(), top_tested({}, body({mix(1), low(), {0xbf860000u + 6u}, mix(1),
                                              {0x7d880e80u, 0xbf860002u}}))}), 2, 0},
        // Both breaks end the loop for the whole wave; the second is known in the first one's arm.
        {"TwoWaveBreaks",
         body({narrow(), top_tested({}, body({mix(1), low(), {0xbf860000u + 6u}, mix(1),
                                              {0x7d880e80u, 0xbf860002u}}))}), 2, 0},
        // Lanes 0..10 stay on, so the wave stays, and the second turn saves their mask over s[42:43].
        {"ExecBreak",
         body({{0xbeaa047eu}, top_tested({}, body({branch(), narrow(), {0xbf880002u}})), restore,
               mix(1)}), 1, 0},
        // The turn that goes on has EXEC restored; only the break leaves with it empty.
        {"RestoredAfterBreak",
         body({top_tested({}, body({mix(1), branch(), narrow(), {0xbf880005u}, mix(1), restore})),
               mix(1)}), 5, 3},
        {"Restored", twice(22, body({mix(1), branch(), narrow(), mix(1), restore})), 4, 2},
    };
}

// Red: v1 is what `shape` leaves in this lane. Green: this lane is one of 0..10.
Words program(const Shape& shape) {
    Words code{0xd7650007u, 0x000100c1u, 0xd7660007u, 0x00020ec1u,   // v7 = lane number
               0x4a0a0e89u, 0x7e020307u};   // v5 = v7 + 9; v1 = v7
    append(code, shape.loop);
    append(code, {0xbefe04c1u, 0x7e040307u, 0x7e060307u});   // exec = -1; v2 = v3 = v7
    for (unsigned i = 0; i < shape.high; ++i) append(code, mix(2));
    for (unsigned i = 0; i < shape.low; ++i) append(code, mix(3));
    append(code, low());
    append(code, {0x02060702u,                 // v3 = vcc ? v3 : v2
                  0xd5010004u, 0x01a9e480u,   // v4 = vcc ? 1.0 : 0
                  0x7d840701u,                 // v_cmp_eq_u32 vcc, v1, v3
                  0xd5010000u, 0x01a9e480u,   // v0 = vcc ? 1.0 : 0
                  0x7e0c0280u, 0x7e1002f2u,   // v6 = 0; v8 = 1.0
                  0xf800180fu, 0x08060400u, 0xbf810000u});
    return code;
}

bool draws_fragment_wave64() {
    const auto& ctx = prosper::test::render_vk_ctx();
    return ctx.subgroup_size_control && ctx.min_subgroup_size <= 64 &&
           ctx.max_subgroup_size >= 64 &&
           (ctx.required_subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
           (ctx.subgroup_stages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
           (ctx.subgroup_operations & VK_SUBGROUP_FEATURE_VOTE_BIT);
}

class StructuredLoopMasksGpu : public testing::TestWithParam<Shape> {};
}   // namespace

TEST_P(StructuredLoopMasksGpu, ALaneThatLeftDoesNotRunTheNextTurn) {
    const auto code = program(GetParam());
    constexpr uint64_t address = 0x7d2e000000ull;
    const auto fragment =
        recompile_fragment(code.data(), code.size(), nullptr, nullptr, UINT32_MAX, nullptr, false,
                           {RecompileDiagnosticStage::Fragment, address});
    ASSERT_FALSE(fragment.empty()) << last_terminal_reject_reason(address);
    EXPECT_FALSE(prosper::test::uses_dispatcher(fragment)) << "not the route under test";
    if (!draws_fragment_wave64()) GTEST_SKIP() << "no fragment subgroup of 64 lanes";
    const Words vertex(std::begin(kTriVertSpv), std::end(kTriVertSpv));
    const auto pixels = prosper::test::render_triangle_rgba(vertex, fragment, kWidth, kHeight);
    ASSERT_EQ(pixels.size(), size_t{kWidth} * kHeight * 4);
    // The clear colour is blue, so the same triangle drawn in green says which pixels to look at.
    constexpr uint32_t green[] = {0x7e000280u, 0x7e0202f2u, 0xf800080fu, 0x01000100u, 0xbf810000u};
    const auto covered = prosper::test::render_triangle_rgba(
        vertex, recompile_fragment(green, std::size(green)), kWidth, kHeight);
    ASSERT_EQ(covered.size(), pixels.size());
    unsigned low = 0, high = 0, wrong = 0;
    for (size_t i = 0; i < pixels.size(); i += 4) {
        if (covered[i + 1] != 255) continue;
        ++(pixels[i + 1] == 255 ? low : high);
        if (pixels[i] != 255 || pixels[i + 2] != 0) ++wrong;
    }
    EXPECT_GT(low, 64u);
    EXPECT_GT(high, 64u);
    EXPECT_EQ(wrong, 0u);
}

INSTANTIATE_TEST_SUITE_P(Shapes, StructuredLoopMasksGpu, testing::ValuesIn(shapes()),
                         [](const auto& shape) { return std::string(shape.param.name); });

namespace {
structured::FullMasks at_header(const Words& code, int saved = 44) {
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code.data(), code.size(), ins);
    return structured::full_masks_at_header(ins, 0, ins.back().pc, {true, {saved}}, false);
}
}   // namespace

// A mask that every turn hands on whole keeps its flag, so the loop's code needs no predicate.
TEST(LoopFullMasks, OnlyWhatEveryTurnHandsOnWholeIsFull) {
    using Full = structured::FullMasks;
    const uint32_t back2 = 0xbf85fffdu, back3 = 0xbf85fffcu;   // s_cbranch_scc1 to the first word
    EXPECT_EQ(at_header({0x7e020280u, 0x7e020280u, back2}), (Full{true, {44}}));
    EXPECT_EQ(at_header({0xbeaa246au, 0xbefe042au, back2}), (Full{true, {44}}));   // restored
    EXPECT_EQ(at_header({0xbeaa246au, 0x7e020280u, back2}), (Full{false, {44}}));
    EXPECT_EQ(at_header({0x87ac6a2cu, 0x7e020280u, back2}), (Full{true, {}}));
    EXPECT_EQ(at_header({0xbeac0380u, 0x7e020280u, back2}), (Full{true, {}}));   // s44 = 0
    // s_cbranch_scc0 over the restore: one path hands on the narrowed EXEC.
    EXPECT_EQ(at_header({0xbeaa246au, 0xbf840001u, 0xbefe042au, back3}), (Full{false, {44}}));
    // v_cmpx_gt_u32 11, v7 writes EXEC and leaves VCC as it was; v_cmp_gt_u32 writes VCC.
    EXPECT_EQ(at_header({0x7da80e8bu, 0x7e020280u, back2}, 106), (Full{false, {106}}));
    EXPECT_EQ(at_header({0x7d880e8bu, 0x7e020280u, back2}, 106), (Full{true, {}}));
}

// The walk and the analysis are two readings of one body. Where they differ the loop is refused:
// the code above the narrowing is already emitted without its predicate.
TEST(LoopFullMasks, ABackEdgeNarrowerThanTheHeaderIsRefused) {
    const Words code{0x7e020280u, 0xbf85fffeu};
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code.data(), code.size(), ins);
    DivLoop loop;
    loop.backedge_pc = 1;
    loop.condition = DivLoop::Condition::Scc;
    SpirvCompute b;
    RegState rs;
    rs.exec_narrowed = false;
    rs.sreg_bool[44] = 1;
    rs.sreg_bool_narrowed[44] = false;
    const structured::LoopNarrowing narrowing(b, rs, ins, loop);
    EXPECT_FALSE(rs.exec_narrowed);
    EXPECT_TRUE(narrowing.holds(b, rs, {}));
    rs.exec_narrowed = true;
    EXPECT_FALSE(narrowing.holds(b, rs, {}));
    // The arm that went past a break says what comes round, not its join with the break.
    EXPECT_TRUE(narrowing.holds(b, rs, structured::BackedgeMasks{false, {}}));
    rs.exec_narrowed = false;
    rs.sreg_bool_narrowed[44] = true;
    EXPECT_FALSE(narrowing.holds(b, rs, {}));
}
