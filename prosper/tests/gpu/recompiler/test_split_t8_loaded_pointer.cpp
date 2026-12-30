// test_split_t8_loaded_pointer -- an image descriptor behind a pointer that was itself loaded.
//
// Demon's Souls keeps its descriptor tables one step away: s_load_dwordx2 reads a table pointer from
// the launch pointer, s_load_dwordx16 reads two descriptors through it, and branches follow. The
// proof only knew pointers the program was launched with, so with a branch anywhere in the program
// the descriptor was dropped, and the program with it (cs 0x4048941300 and twenty others).
//
// WHAT EACH TEST KILLS:
//   LoadedPointerIsFollowed           the pointer chain is not followed
//   PointerInVccIsFollowed            VCC is left out of the tracked registers
//   PointerFromOnePathOnlyIsRefused   the pointer of the last load in program order is believed
//   PointerChangedByMoveIsRefused     a pointer half from elsewhere is accepted
//   CompareOverVccPointerIsRefused    the compare's unnamed VCC write is forgotten
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "gpu/execute/gpu_execute.hpp"
#include "split_t8_fold_harness.hpp"

using namespace prosper::gpu;

namespace {

uint32_t smem(uint32_t opcode, uint32_t dst, uint32_t base) {
    return 0xF4000000u | (opcode << 18u) | (dst << 6u) | (base >> 1u);
}
constexpr uint32_t kX2 = 1u, kX16 = 4u, kVcc = 106u;
constexpr uint32_t kNoOffset = 0xFA000000u;
constexpr uint32_t kBranchVccz = 0xBF860000u;
constexpr uint32_t kBranchScc0 = 0xBF840000u;
constexpr uint32_t kEnd = 0xBF810000u;

struct Tables {
    alignas(16) std::array<uint32_t, 16> descriptors{};
    alignas(16) std::array<uint32_t, 4> pointers{};
};

// s[2:3] points at two copies of the descriptor table's address.
std::vector<SrtUse> uses_for(const std::vector<uint32_t>& code) {
    static Tables tables;
    for (uint32_t i = 0; i < 16u; ++i) tables.descriptors[i] = 0xD1000000u + i;
    const auto table = reinterpret_cast<uint64_t>(tables.descriptors.data());
    for (size_t i = 0; i < 4u; i += 2u) {
        tables.pointers[i] = static_cast<uint32_t>(table);
        tables.pointers[i + 1u] = static_cast<uint32_t>(table >> 32u);
    }
    const auto root = reinterpret_cast<uint64_t>(tables.pointers.data());
    const std::array<uint32_t, 4> seed{0u, 0u, static_cast<uint32_t>(root),
                                       static_cast<uint32_t>(root >> 32u)};
    std::vector<SrtUse> result;
    resolve_dynamic_fetch(code.data(), code.size(), seed.data(), 4u, 0, &result);
    return result;
}

// Load the pointer into `pair`, run `between`, load s[8:23] through it, branch, store through s[8:15].
std::vector<uint32_t> program(uint32_t pair, const std::vector<uint32_t>& between) {
    std::vector<uint32_t> code{smem(kX2, pair, 2u), kNoOffset};
    code.insert(code.end(), between.begin(), between.end());
    code.insert(code.end(), {smem(kX16, 8u, pair), kNoOffset, kBranchScc0 | 2u, 0xF0200108u,
                             0x00020009u, kEnd});
    return code;
}

bool stores(const std::vector<uint32_t>& code) {
    return test::split_t8_has_image_use(uses_for(code), static_cast<uint32_t>(code.size()) - 3u);
}

}   // namespace

TEST(SplitT8LoadedPointer, LoadedPointerIsFollowed) {
    EXPECT_TRUE(stores(program(4u, {})));
}

TEST(SplitT8LoadedPointer, PointerInVccIsFollowed) {
    EXPECT_TRUE(stores(program(kVcc, {})));
}

TEST(SplitT8LoadedPointer, PointerFromOnePathOnlyIsRefused) {
    // A branch skips a second load of the pair: which one the descriptor load follows is unknown.
    EXPECT_FALSE(stores(program(4u, {kBranchVccz | 2u, smem(kX2, 4u, 2u), 0xFA000008u})));
}

TEST(SplitT8LoadedPointer, PointerChangedByMoveIsRefused) {
    // s_mov_b32 s5, s3: the launch pointer's high half, equal in value and not the loaded word.
    EXPECT_FALSE(stores(program(4u, {0xBE850303u})));
}

TEST(SplitT8LoadedPointer, CompareOverVccPointerIsRefused) {
    // v_cmp_eq_u32 vcc, v0, v0
    EXPECT_FALSE(stores(program(kVcc, {0x7D840100u})));
}

namespace {

// Onimusha's pixel programs load their T#s in the loop that samples them. `from` is where the loop
// starts and `last` what it does at its end; the store is at pc 5.
bool stores_in_loop(uint32_t from, const std::vector<uint32_t>& last,
                    uint32_t second = smem(kX16, 8u, 4u)) {
    std::vector<uint32_t> code{smem(kX2, 4u, 2u), kNoOffset,   second,     kNoOffset,
                               kBranchScc0 | 2u,  0xF0200108u, 0x00020009u};
    code.insert(code.end(), last.begin(), last.end());
    const auto branch = static_cast<uint32_t>(code.size());
    code.push_back(0xBF850000u | ((from - branch - 1u) & 0xffffu));   // s_cbranch_scc1 `from`
    code.push_back(kEnd);
    return test::split_t8_has_image_use(uses_for(code), 5u);
}

}   // namespace

TEST(SplitT8LoadedPointer, ALoadThatRunsAgainReadsTheSameWords) {
    EXPECT_TRUE(stores_in_loop(2u, {})) << "the descriptor load is in the loop";
    EXPECT_TRUE(stores_in_loop(0u, {})) << "the load of its pointer too";
}

TEST(SplitT8LoadedPointer, APointerTheLoopReplacesIsRefused) {
    EXPECT_FALSE(stores_in_loop(2u, {smem(kX2, 4u, 2u), 0xFA000008u}))
        << "the second iteration reads through the pointer the first one loaded last";
    EXPECT_TRUE(stores_in_loop(0u, {smem(kX2, 4u, 2u), 0xFA000008u}))
        << "the loop loads the first pointer again before it is used";
    // s_mov_b32 s3, s5 in the loop: the launch pointer is not the launch pointer any more.
    EXPECT_FALSE(stores_in_loop(0u, {0xBE830305u}));
}

TEST(SplitT8LoadedPointer, ALoadOverItsOwnPointerIsRefusedInALoop) {
    // s_load_dwordx16 s[4:19], s[4:5]: the second iteration would read through descriptor words.
    EXPECT_FALSE(stores_in_loop(2u, {}, smem(kX16, 4u, 4u)));
}
