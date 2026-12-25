// test_wave32_spill_words -- which VGPR spill slots of a Wave32 program hold data, and which reloads
// may have given a mask. A slot wrongly taken for data would be reloaded as the placeholder that
// stands in the data word of a mask.
#include "gpu/recompiler/rdna2_wave32_spill_words.hpp"

#include <gtest/gtest.h>

namespace prosper::gpu {
namespace {

using Slot = std::pair<int, int>;

Rdna2Inst decode(std::initializer_list<uint32_t> words) {
    const std::vector<uint32_t> code(words);
    std::vector<Rdna2Inst> out;
    rdna2_walk(code.data(), code.size(), out);
    EXPECT_FALSE(out.empty());
    return out.empty() ? Rdna2Inst{} : out.front();
}

struct Spills : ::testing::Test {
    SpillWords words;
    std::set<int> data{16, 17}, masks;

    bool step(const Rdna2Inst& in, const std::vector<std::pair<int, uint32_t>>& scalars = {},
              const std::vector<int>& vectors = {}) {
        return words.advance(
            in, [&](int reg) { return data.contains(reg); },
            [&](int reg) { return masks.contains(reg); }, scalars, vectors);
    }
    const Rdna2Inst store_s16 = decode({0xd7610016u, 0x00010010u});   // v_writelane v22, s16, 0
    const Rdna2Inst reload_slot0 = decode({0xd760000eu, 0x00010116u});   // v_readlane s14, v22, 0
    const Rdna2Inst reload_slot1 = decode({0xd760000fu, 0x00010316u});   // v_readlane s15, v22, 1
    const Rdna2Inst copy_s15 = decode({0xbe91030fu});   // s_mov_b32 s17, s15
    const Rdna2Inst store_s17 = decode({0xd7610016u, 0x00010411u});   // v_writelane v22, s17, 2
    const Rdna2Inst vector_write = decode({0x7e2c0280u});   // v_mov_b32 v22, 0
};

TEST_F(Spills, AStoreOfDataMakesADataSlotAndAMaskEndsIt) {
    EXPECT_TRUE(step(store_s16));
    EXPECT_EQ(words.data_slots, (std::set<Slot>{{22, 0}}));
    data.clear();   // s16 holds a mask now
    EXPECT_FALSE(step(store_s16));
    EXPECT_TRUE(words.data_slots.empty());
}

TEST_F(Spills, AVectorWriteEndsEverySlotOfItsRegister) {
    step(store_s16);
    masks = {17};
    data.erase(17);
    step(store_s17);
    step(vector_write, {}, {22});
    EXPECT_TRUE(words.data_slots.empty());
    EXPECT_TRUE(words.mask_slots.empty());
}

TEST_F(Spills, AReloadOfAMaskIsAMaskUntilTheSlotHasSomethingElse) {
    data.clear();
    EXPECT_FALSE(step(store_s16));   // neither data nor a mask on every path
    EXPECT_FALSE(words.reloads_mask(reload_slot0));
    masks = {16};
    step(store_s16);
    EXPECT_TRUE(words.reloads_mask(reload_slot0));
    EXPECT_FALSE(words.reloads_mask(reload_slot1));
    step(reload_slot0, {{14, 1}});
    EXPECT_TRUE(words.untyped_reloads.empty());
    SpillWords with_data = words;
    masks.clear();
    data = {16};
    step(store_s16);
    EXPECT_FALSE(words.reloads_mask(reload_slot0));
    with_data.meet(words);
    EXPECT_FALSE(with_data.reloads_mask(reload_slot0));
}

TEST_F(Spills, AReloadOfAnotherSlotIsUntypedAndSoIsItsCopy) {
    step(store_s16);
    step(reload_slot0, {{14, 1}});
    EXPECT_TRUE(words.untyped_reloads.empty());
    step(reload_slot1, {{15, 1}});
    step(copy_s15, {{17, 1}});
    EXPECT_EQ(words.untyped_reloads, (std::set<int>{15, 17}));
    EXPECT_FALSE(step(store_s17));   // though every write of s17 looks like data
    EXPECT_FALSE(words.data_slots.contains({22, 2}));
}

TEST_F(Spills, AJoinKeepsWhatEveryPathHasAndWhatAnyPathLost) {
    step(store_s16);
    SpillWords other;
    other.untyped_reloads = {15};
    words.meet(other);
    EXPECT_TRUE(words.data_slots.empty());
    EXPECT_EQ(words.untyped_reloads, (std::set<int>{15}));
}

}   // namespace
}   // namespace prosper::gpu
