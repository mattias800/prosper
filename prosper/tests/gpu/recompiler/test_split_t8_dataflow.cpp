// test_split_t8_dataflow -- the split-T# proof follows the CFG, not index ranges.
//
// THE DEFECT. The proof used to scan lexical intervals: the instructions between a load and the
// consumer, and between a back edge's target and its branch. Each of the reviewed sequences below
// reaches the consumer along a path those intervals do not contain, with a descriptor word that no
// longer holds the bits the CPU fold published. The proof is now a must-dataflow over the CFG:
// every path into the consumer has to deliver the same load word to each descriptor register.
//
// Every refused arm is paired with a control that differs in one register and must be admitted, so
// a refusal cannot come from the fold failing to see the shape at all.
//
// WHAT EACH PAIR KILLS:
//   CopyReplayedAfterItsSourceChanged     a loop before the consumer re-runs a copy (#4203 review)
//   LoopPathOutsideTheLexicalBody         a loop exits its [target, branch] range (#4203 review)
//   ReplayedCopyThroughAForwardBranch     #4218's lexical loop range missed the copy (#4218 review)
//   VectorReadlaneWritesAnSgpr            v_readfirstlane/v_readlane SGPR writes (#4203 review)
//   MimgWritersAreFailClosed              an unlisted image writer keeps the proof (#4208 review)
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

using namespace prosper::gpu;

namespace {

alignas(16) uint32_t g_table[16];

std::vector<SrtUse> uses_for(const std::vector<uint32_t>& code) {
    for (uint32_t i = 0; i < 16; ++i) g_table[i] = 0xD1000000u + i;
    const uint64_t base = reinterpret_cast<uint64_t>(g_table);
    const uint32_t seed[2] = { static_cast<uint32_t>(base), static_cast<uint32_t>(base >> 32u) };
    std::vector<SrtUse> result;
    resolve_dynamic_fetch(code.data(), code.size(), seed, 2, 0, &result);
    return result;
}

bool has_use(const std::vector<uint32_t>& code, uint32_t pc) {
    const auto uses = uses_for(code);
    return std::any_of(uses.begin(), uses.end(),
                       [pc](const SrtUse& u) { return u.kind == 0 && u.use_pc == pc; });
}

// Encodings (llvm-mc -mcpu=gfx1030).
constexpr uint32_t kLoadX8 = 0xF40C0100u, kLoadX8Off = 0xFA000000u;   // s_load_dwordx8 s[4:11], s[0:1], 0
constexpr uint32_t kLoadX4 = 0xF4080600u, kLoadX4Off = 0xFA000020u;   // s_load_dwordx4 s[24:27], s[0:1], 0x20
constexpr uint32_t kImageLoad0 = 0xF0000308u, kImageLoad1 = 0x00050409u; // image_load ... s[20:27]
constexpr uint32_t kEnd = 0xBF810000u;
constexpr uint32_t mov(uint32_t dst, uint32_t src) { return 0xBE800300u | (dst << 16) | src; }
constexpr uint32_t mov_one(uint32_t dst) { return 0xBE800381u | (dst << 16); }  // s_mov_b32 sD, 1
constexpr uint32_t sopp(uint32_t op, int at, int target) {
    return 0xBF800000u | (op << 16) | (static_cast<uint32_t>(target - (at + 1)) & 0xFFFFu);
}
constexpr uint32_t kBranch = 0x02, kScc0 = 0x04, kScc1 = 0x05, kVccnz = 0x07;

// s_mov_b32 s20..s23, s8..s11: words 4-7 of the x8 load become the low half of the T# s[20:27].
void copies(std::vector<uint32_t>& c) {
    for (uint32_t k = 0; k < 4; ++k) c.push_back(mov(20 + k, 8 + k));
}

// pc 0-3 loads; pc 4 L: copies; pc 8 <clobber>; pc 9 s_cbranch_scc1 L; pc 10 the consumer.
std::vector<uint32_t> copy_replay(uint32_t clobber) {
    std::vector<uint32_t> c{kLoadX8, kLoadX8Off, kLoadX4, kLoadX4Off};
    copies(c);
    c.push_back(mov_one(clobber));
    c.push_back(sopp(kScc1, 9, 4));
    c.insert(c.end(), {kImageLoad0, kImageLoad1, kEnd});
    return c;
}

// pc 0-7 loads and copies; pc 8 the consumer; pc 10 s_cbranch_scc0 X; pc 11 B: s_cbranch_scc1 use;
// pc 12 s_branch END; pc 13 X: <clobber>; pc 14 s_branch B; pc 15 END. The path 10 -> 13 -> 14 ->
// 11 -> 8 leaves the lexical loop [8, 11] and re-enters the consumer.
std::vector<uint32_t> escaping_loop(uint32_t clobber) {
    std::vector<uint32_t> c{kLoadX8, kLoadX8Off, kLoadX4, kLoadX4Off};
    copies(c);
    c.insert(c.end(), {kImageLoad0, kImageLoad1});
    c.push_back(sopp(kScc0, 10, 13));
    c.push_back(sopp(kScc1, 11, 8));
    c.push_back(sopp(kBranch, 12, 15));
    c.push_back(mov_one(clobber));
    c.push_back(sopp(kBranch, 14, 11));
    c.push_back(kEnd);
    return c;
}

// The #4218 review sequence: pc 4 C: copies; pc 8 s_cbranch_scc1 U; pc 9 J: s_branch C; pc 10 U:
// the consumer; pc 12 <clobber>; pc 13 s_cbranch_vccnz J. The path 13 -> 9 -> 4 re-runs the copies.
std::vector<uint32_t> forward_branch_replay(uint32_t clobber) {
    std::vector<uint32_t> c{kLoadX8, kLoadX8Off, kLoadX4, kLoadX4Off};
    copies(c);
    c.push_back(sopp(kScc1, 8, 10));
    c.push_back(sopp(kBranch, 9, 4));
    c.insert(c.end(), {kImageLoad0, kImageLoad1});
    c.push_back(mov_one(clobber));
    c.push_back(sopp(kVccnz, 13, 9));
    c.push_back(kEnd);
    return c;
}

// pc 0-7 loads and copies; pc 8 the consumer; pc 10.. <body>; then a branch back to the consumer.
std::vector<uint32_t> loop_after_use(std::initializer_list<uint32_t> body) {
    std::vector<uint32_t> c{kLoadX8, kLoadX8Off, kLoadX4, kLoadX4Off};
    copies(c);
    c.insert(c.end(), {kImageLoad0, kImageLoad1});
    c.insert(c.end(), body.begin(), body.end());
    const int at = static_cast<int>(c.size());
    c.push_back(sopp(kScc1, at, 8));
    c.push_back(kEnd);
    return c;
}

// pc 0-7 loads and copies; pc 8-9 an image op on an unrelated descriptor s[40:47]; pc 10 consumer.
std::vector<uint32_t> image_op_before_use(uint32_t opcode) {
    // S_DCACHE_INV after the use: the program may see its own stores through scalar loads.
    std::vector<uint32_t> c{kLoadX8, kLoadX8Off, kLoadX4, kLoadX4Off};
    copies(c);
    c.push_back(0xF0000000u | ((opcode & 0x7Fu) << 18) | (0xFu << 8) | ((opcode >> 7) & 1u));
    c.push_back(0x000A0400u);
    c.insert(c.end(), {kImageLoad0, kImageLoad1, 0xF4800000u, 0xFA000000u, kEnd});
    return c;
}

}  // namespace

TEST(SplitT8Dataflow, CopyReplayedAfterItsSourceChanged) {
    EXPECT_FALSE(has_use(copy_replay(8), 10u))
        << "the second pass copies s8 = 1 into s20, so the published T# is stale";
    EXPECT_TRUE(has_use(copy_replay(30), 10u))
        << "control: re-running the copies over unchanged sources yields the same T#";
}

TEST(SplitT8Dataflow, LoopPathOutsideTheLexicalBody) {
    EXPECT_FALSE(has_use(escaping_loop(21), 8u))
        << "s21 is rewritten on a path that leaves [target, branch] and re-enters the consumer";
    EXPECT_TRUE(has_use(escaping_loop(30), 8u))
        << "control: the same CFG writing an unrelated register keeps the proof";
}

TEST(SplitT8Dataflow, ReplayedCopyThroughAForwardBranch) {
    EXPECT_FALSE(has_use(forward_branch_replay(8), 10u))
        << "13 -> 9 -> 4 copies s8 = 1 into s20 and reaches the consumer again";
    EXPECT_TRUE(has_use(forward_branch_replay(30), 10u))
        << "control: the replayed copies carry the original load words";
}

TEST(SplitT8Dataflow, VectorReadlaneWritesAnSgpr) {
    // v_readfirstlane_b32 sN, v0 is VOP1 0x02 with N in the VDST field.
    EXPECT_FALSE(has_use(loop_after_use({0x7E2A0500u}), 8u))
        << "v_readfirstlane_b32 s21, v0 rewrites a descriptor word inside the loop";
    EXPECT_TRUE(has_use(loop_after_use({0x7E3C0500u}), 8u))
        << "control: v_readfirstlane_b32 s30, v0 leaves the descriptor alone";
    // v_readlane_b32 sN, v0, 0 is VOP3 0x360.
    EXPECT_FALSE(has_use(loop_after_use({0xD7600015u, 0x00010100u}), 8u))
        << "v_readlane_b32 s21, v0, 0 rewrites a descriptor word inside the loop";
    EXPECT_TRUE(has_use(loop_after_use({0xD760001Eu, 0x00010100u}), 8u))
        << "control: v_readlane_b32 s30, v0, 0 leaves the descriptor alone";
}

TEST(SplitT8Dataflow, MimgWritersAreFailClosed) {
    // Every writer the old list missed: store_pck, store_mip_pck, cmpswap, inc, dec and the
    // float atomics, plus an unassigned slot inside the sample range.
    for (uint32_t op : {0x0Au, 0x0Bu, 0x10u, 0x1Bu, 0x1Cu, 0x1Du, 0x1Eu, 0x1Fu, 0x42u})
        EXPECT_FALSE(has_use(image_op_before_use(op), 10u)) << "image opcode 0x" << std::hex << op;
    for (uint32_t op : {0x00u, 0x0Eu, 0x20u, 0x47u, 0x60u, 0x6Fu})
        EXPECT_TRUE(has_use(image_op_before_use(op), 10u))
            << "control: image opcode 0x" << std::hex << op << " only reads";
}

// A T# spilled to the lanes of v9 word by word, with `middle` run on one of two ways to the reload
// (The Forgotten City's snow and rock: eight V_WRITELANE, eight V_READLANE, one image_sample).
// pc 0-1 the load; pc 2-17 the spill; pc 18 s4 = 1; pc 19 s_cbranch_scc0 past `middle`; the reload.
std::vector<uint32_t> spilled_t8(const std::vector<uint32_t>& middle, uint32_t swapped = 0) {
    std::vector<uint32_t> c{kLoadX8, kLoadX8Off};
    const auto lane = [](uint32_t k) { return (0x80u + k) << 9u; };
    for (uint32_t k = 0; k < 8; ++k) c.insert(c.end(), {0xD7610009u, lane(k) | (4 + k)});
    c.push_back(mov_one(4));
    c.push_back(sopp(kScc0, 19, 20 + static_cast<int>(middle.size())));
    c.insert(c.end(), middle.begin(), middle.end());
    for (uint32_t k = 0; k < 8; ++k)
        c.insert(c.end(), {0xD7600014u + k, lane(k ^ swapped) | 0x109u});
    c.insert(c.end(), {kImageLoad0, kImageLoad1, kEnd});
    return c;
}

TEST(SplitT8Dataflow, ASpilledDescriptorComesBackFromItsLanes) {
    const auto reaches = [](const std::vector<uint32_t>& code) {
        return has_use(code, static_cast<uint32_t>(code.size()) - 3u);
    };
    EXPECT_TRUE(reaches(spilled_t8({0xBF800000u})));
    EXPECT_FALSE(reaches(spilled_t8({0xBF800000u}, 1))) << "words 0 and 1 change places";
    // The instruction on one way only is one the CPU fold steps over in a straight line: a scalar
    // it can compute, put in lane 3 of the spill register or of another one.
    EXPECT_FALSE(reaches(spilled_t8({0xD7610009u, 0x00010600u}))) << "v_writelane_b32 v9, s0, 3";
    EXPECT_TRUE(reaches(spilled_t8({0xD7610008u, 0x00010600u}))) << "v_writelane_b32 v8, s0, 3";
    EXPECT_FALSE(reaches(spilled_t8({0x7E120280u}))) << "v_mov_b32 v9, 0";
    EXPECT_TRUE(reaches(spilled_t8({0x7E100280u}))) << "v_mov_b32 v8, 0";
    EXPECT_TRUE(reaches(spilled_t8({0x7E120500u}))) << "v_readfirstlane_b32 s9, v0";
    EXPECT_FALSE(reaches(spilled_t8({0x7E10CB09u}))) << "v_swap_b32 v8, v9";
    EXPECT_FALSE(reaches(spilled_t8({0x7E108500u}))) << "v_movreld_b32 v8, v0";
}

// Ninja Gaiden 4's materials load and spill a descriptor behind one test and reload it behind another.
// The way around the spill reaches the reload with lanes nothing ever filled.
TEST(SplitT8Dataflow, AWayAroundTheSpillLeavesNoOtherWord) {
    const auto around = [](std::vector<uint32_t> before) {
        std::vector<uint32_t> code = spilled_t8({0xBF800000u});
        before.push_back(sopp(kScc0, 0, 19));   // over the load and the sixteen words of the spill
        code.insert(code.begin(), before.begin(), before.end());
        return has_use(code, static_cast<uint32_t>(code.size()) - 3u);
    };
    EXPECT_TRUE(around({}));
    EXPECT_TRUE(around({0x7E100280u})) << "v_mov_b32 v8, 0";
    EXPECT_FALSE(around({0xD7610009u, (0x83u << 9u) | 0u})) << "v_writelane_b32 v9, s0, 3";
    EXPECT_FALSE(around({0x7E120280u})) << "v_mov_b32 v9, 0";
    EXPECT_TRUE(around({0xC8260C02u})) << "v_interp_mov_f32 v9, p0, attr3.x";
}

// The same without a spill: s_load_dwordx16 behind the test, the image op after the join.
TEST(SplitT8Dataflow, AWayAroundTheLoadLeavesNoOtherWord) {
    const auto around = [](uint32_t first) {
        const std::vector<uint32_t> code{
            sopp(kScc0, 0, 3), 0xF4100000u | (first << 6u),     kLoadX8Off,
            kImageLoad0,       ((first / 4u) << 16u) | 0x0409u, kEnd};
        return has_use(code, 3);
    };
    EXPECT_TRUE(around(60)) << "no launch fills s60";
    EXPECT_FALSE(around(20)) << "s20 may be a word of the launch";
}

// The CPU fold's straight line sees the right word again, the other way does not.
TEST(SplitT8Dataflow, ALaneLeftWrongOnOneWayIsNotTheDescriptor) {
    std::vector<uint32_t> code = spilled_t8({0xD7610009u, (0x83u << 9u) | 7u});
    const auto use = static_cast<uint32_t>(code.size()) - 3u;
    EXPECT_TRUE(has_use(code, use)) << "control: lane 3 gets the same word again";
    code[9] = (0x83u << 9u) | 0u;   // the first spill of lane 3 stores s0
    EXPECT_FALSE(has_use(code, use));

    // The same where a write of the whole register lost the first spill: only one way spills again.
    code = spilled_t8({});
    const std::vector<uint32_t> spill(code.begin() + 2, code.begin() + 18);
    code = spilled_t8(spill);
    for (const uint32_t written : {8u, 9u}) {
        code[18] = 0x7E000280u | (written << 17u);   // v_mov_b32 v8 or v9, 0
        EXPECT_EQ(has_use(code, static_cast<uint32_t>(code.size()) - 3u), written == 8u);
    }
}

namespace {

constexpr uint32_t mov64(uint32_t dst, uint32_t src) {
    return 0xBE800400u | (dst << 16) | src;
}

// Resident Evil Village's texture descriptor starts two words into the table: six words from
// s_load_dwordx8 s[4:11], copied in pairs, and two from s_load_dwordx2 s[26:27]. `before_copies` runs
// between the loads and the copies.
std::vector<uint32_t> pairs_program(std::initializer_list<uint32_t> before_copies = {}) {
    std::vector<uint32_t> c{kLoadX8, kLoadX8Off};
    c.insert(c.end(), before_copies);
    c.insert(c.end(), {mov64(20, 6), mov64(22, 8), mov64(24, 10), 0xF4040680u, 0xFA000020u,
                       kImageLoad0, kImageLoad1, kEnd});
    return c;
}

// Wolverine's: s_load_dwordx4 s[8:11], s[0:1], 0x20 loads a buffer descriptor,
// s_buffer_load_dwordx16 s[16:31] reads two texture descriptors through it, and image_load takes the
// second. `after` runs between the use and the end.
struct Buffer {
    uint32_t records = 64;   // bytes: the stride is 0
    std::vector<uint32_t> before_load = {};
};
std::optional<SrtUse> use_through_buffer(const Buffer& buffer, uint64_t* expected = nullptr) {
    alignas(16) static std::array<uint32_t, 16> table{}, descriptors{};
    for (uint32_t i = 0; i < 16; ++i) descriptors[i] = 0xD1000000u + i;
    const auto base = reinterpret_cast<uint64_t>(descriptors.data());
    table[8] = static_cast<uint32_t>(base);
    table[9] = static_cast<uint32_t>(base >> 32u);
    table[10] = buffer.records;
    table[11] = 0x00024facu;   // R32G32B32A32_FLOAT, xyzw
    std::vector<uint32_t> c{0xF4080200u, 0xFA000020u};
    c.insert(c.end(), buffer.before_load.begin(), buffer.before_load.end());
    c.insert(c.end(), {0xF4300404u, 0xFA000000u});
    const auto use_pc = static_cast<uint32_t>(c.size());
    // A branch anywhere asks for the proof of the program's paths.
    c.insert(c.end(), {kImageLoad0, 0x00060409u, sopp(kScc0, 0, 1), 0xBF800000u, kEnd});
    const auto address = reinterpret_cast<uint64_t>(table.data());
    const std::array<uint32_t, 2> seed{static_cast<uint32_t>(address),
                                       static_cast<uint32_t>(address >> 32u)};
    std::vector<SrtUse> uses;
    resolve_dynamic_fetch(c.data(), c.size(), seed.data(), 2, 0, &uses);
    if (expected) *expected = base + 32u;
    const auto found = std::ranges::find_if(
        uses, [&](const SrtUse& u) { return u.kind == 0 && u.use_pc == use_pc; });
    return found == uses.end() ? std::nullopt : std::optional(*found);
}

}   // namespace

TEST(SplitT8Dataflow, ADescriptorCopiedInPairsIsTheOneThatWasLoaded) {
    const auto code = pairs_program();
    const auto uses = uses_for(code);
    const auto use = std::ranges::find_if(
        uses, [&](const SrtUse& u) { return u.kind == 0 && u.use_pc == code.size() - 3u; });
    ASSERT_NE(use, uses.end());
    for (uint32_t k = 0; k < 8; ++k) EXPECT_EQ(use->t8[k], 0xD1000002u + k) << k;
    // One way into the copies replaces a word: s_cbranch_scc0 over s_mov_b32 s9, 1.
    const auto replaced = pairs_program({sopp(kScc0, 2, 4), mov_one(9)});
    EXPECT_FALSE(has_use(replaced, static_cast<uint32_t>(replaced.size()) - 3u));
}

TEST(SplitT8Dataflow, ADescriptorIsReadThroughABufferDescriptor) {
    uint64_t address = 0;
    const auto use = use_through_buffer({}, &address);
    ASSERT_TRUE(use.has_value());
    const auto words = use.value_or(decltype(use)::value_type{}).t8;
    for (uint32_t k = 0; k < 8; ++k) EXPECT_EQ(words[k], 0xD1000008u + k) << k;
    // The buffer ends inside the second descriptor.
    EXPECT_FALSE(use_through_buffer({.records = 48}).has_value());
    // One way to the load has another address, size or format word in the buffer descriptor.
    // The word is replaced, and loaded again on one way only: the walk in order sees it whole.
    for (uint32_t word = 8; word < 12; ++word)
        EXPECT_FALSE(use_through_buffer({.before_load = {mov_one(word), sopp(kScc0, 3, 6),
                                                         0xF4080200u, 0xFA000020u}})
                         .has_value())
            << "s" << word;
}
