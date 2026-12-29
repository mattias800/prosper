// test_ir_word_facts_spill -- spill slots as state words of ir/analysis (ADR 0038 Decision 3):
// what a slot keeps, and one refused twin for each hazard the old model learnt separately (slot
// reuse, a second spill under a narrower EXEC #5560, an M0 change, halves of two masks #4943).
// The random oracle is test_ir_word_facts_soundness. Encodings are llvm-mc gfx1030's.
#include "gpu/recompiler/ir/word_facts_fixture.hpp"

#include <gtest/gtest.h>

#include <vector>

using namespace prosper::test::word_facts;
using prosper::test::cfg_streams::kBranch;
using prosper::test::cfg_streams::kEndpgm;
using prosper::test::cfg_streams::kNop;
using prosper::test::cfg_streams::kScc0;
using prosper::test::cfg_streams::sopp;

namespace {

constexpr Validity D = Validity::Defined, A = Validity::Arbitrary, H = Validity::Hard;
using Words = std::vector<uint32_t>;

constexpr uint32_t kCountMask = 0xBE881000u;   // s_bcnt1_i32_b64 s8, s[0:1]
constexpr WordId s8 = 8, s9 = 9, v5 = vgpr_word(5);

Words writelane(uint32_t vgpr, uint32_t source, uint32_t lane) {
    return {0xD7610000u | vgpr, source | (128 + lane) << 9};
}
Words readlane(uint32_t sgpr, uint32_t vgpr, uint32_t lane) {
    return {0xD7600000u | sgpr, v(vgpr) | (128 + lane) << 9};
}
Words store_addtid(uint32_t offset, uint32_t vgpr) {
    return {0xDAC00000u | offset, vgpr << 8};
}
Words load_addtid(uint32_t vgpr, uint32_t offset) {
    return {0xDAC40000u | offset, vgpr << 24};
}
constexpr uint32_t s_movk_m0(uint32_t value) {
    return 0xB07C0000u | value;
}

Words operator+(Words a, const Words& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// v1, v2, s10..s19 and SCC are Defined, v6 is Arbitrary and every other word Hard.
Validity after(const Words& words, WordId word, bool lds_slots = false) {
    Entry entry = {{vgpr_word(1), D}, {vgpr_word(2), D}, {vgpr_word(6), A},
                   {kSccWord, D},     {kVcc, D},         {kVcc + 1, D}};
    for (WordId sgpr = 10; sgpr < 20; ++sgpr) entry[sgpr] = D;
    WordFactOptions options;
    options.addtid_is_spill_slot = lds_slots;
    const auto p = analyze(words + Words{kNop, kEndpgm}, entry, options);
    return p->at(static_cast<uint32_t>(p->ins.size()) - 2, word);
}

TEST(IrWordFactsSpill, ALaneSlotHoldsItsOwnScalar) {
    const Words spill = writelane(5, 10, 0) + writelane(5, 9, 1);   // v5[0] = s10, v5[1] = s9
    EXPECT_EQ(after(spill + readlane(8, 5, 0), s8), D);
    EXPECT_EQ(after(spill + readlane(8, 5, 1), s8), H);
    EXPECT_EQ(after(spill + readlane(8, 5, 2), s8), H) << "never spilled";
    EXPECT_EQ(after(spill, v5), H) << "the VGPR as a whole is not data";
    EXPECT_EQ(after(readlane(8, 1, 3), s8), D) << "a lane of an ordinary VGPR";
    EXPECT_EQ(after(readlane(8, 6, 3), s8), A);
    // The slot was reused for a word prosper does not hold.
    EXPECT_EQ(after(writelane(5, 10, 0) + writelane(5, 9, 0) + readlane(8, 5, 0), s8), H);
}

TEST(IrWordFactsSpill, ALaneChosenAtRunTimeMayBeAnySlot) {
    const Words spill = writelane(5, 10, 0);
    const Words dynamic_good = {0xD7610005u, 10u | 11u << 9};   // v_writelane v5, s10, s11
    const Words dynamic_bad = {0xD7610005u, 9u | 11u << 9};
    EXPECT_EQ(after(spill + dynamic_good + readlane(8, 5, 0), s8), D);
    EXPECT_EQ(after(spill + dynamic_bad + readlane(8, 5, 0), s8), H);
}

TEST(IrWordFactsSpill, AVectorWriteReachesTheSlotsOfItsVgpr) {
    const Words spill = writelane(5, 10, 0), narrow = {s_and_saveexec(0, kVcc)};
    EXPECT_EQ(after(spill + Words{v_mov(5, v(1))} + readlane(8, 5, 0), s8), D);
    EXPECT_EQ(after(spill + Words{v_mov(5, v(3))} + readlane(8, 5, 0), s8), H);
    // Under a narrower EXEC the lane may keep the spill or take the new word.
    EXPECT_EQ(after(spill + narrow + Words{v_mov(5, v(1))} + readlane(8, 5, 0), s8), D);
    EXPECT_EQ(after(narrow + Words{v_mov(5, v(1))} + readlane(8, 5, 0), s8), H);
    EXPECT_EQ(after(spill + narrow + Words{v_mov(5, v(3))} + readlane(8, 5, 0), s8), H);
    EXPECT_EQ(after(spill + Words{v_mov(4, v(3))} + readlane(8, 5, 0), s8), D) << "another VGPR";
}

TEST(IrWordFactsSpill, ALaneOfAVgprEveryArmWroteIsKnown) {
    // Which arm wrote lane 0 is not known, but one of them did.
    const Words arms = {s_and_saveexec(0, kVcc), v_mov(5, v(1)), s_andn2_64(kExec, 0, kExec),
                        v_mov(5, v(2))};
    EXPECT_EQ(after(arms + readlane(8, 5, 0), s8), D);
    EXPECT_EQ(after(Words{arms[0], arms[1]} + readlane(8, 5, 0), s8), H);
}

// Spills s[0:1], a mask saved from EXEC, and reloads it.
Words spill_pair() {
    return Words{s_mov64(0, kExec)} + writelane(5, 0, 0) + writelane(5, 1, 1);
}
Words reload_pair() {
    return readlane(0, 5, 0) + readlane(1, 5, 1);
}

TEST(IrWordFactsSpill, TwoHalvesOfOneMaskAreAMaskAgain) {
    const Words lose = {s_mov32(0, 9), s_mov32(1, 9)};
    EXPECT_EQ(after(spill_pair() + lose + reload_pair() + Words{kCountMask}, s8), D);
    EXPECT_EQ(after(spill_pair() + lose + Words{kCountMask}, s8), H);
    // EXEC spilled directly.
    EXPECT_EQ(after(writelane(5, kExec, 0) + writelane(5, kExec + 1, 1) + reload_pair() +
                        Words{kCountMask},
                    s8),
              D);
    // Neither half is a dword prosper has.
    EXPECT_EQ(after(spill_pair() + readlane(8, 5, 0) + Words{s_mov32(9, 8)}, s9), H);
    // The halves in each other's place.
    EXPECT_EQ(after(spill_pair() + readlane(1, 5, 0) + readlane(0, 5, 1) + Words{kCountMask}, s8),
              H);
}

TEST(IrWordFactsSpill, HalvesOfTwoMasksAreNot) {
    const Words low = Words{s_mov64(0, kExec)} + writelane(5, 0, 0);
    const Words high = Words{s_and_saveexec(0, kVcc), s_mov64(0, kExec)} + writelane(5, 1, 1);
    EXPECT_EQ(after(low + high + reload_pair() + Words{kCountMask}, s8), H);
    EXPECT_EQ(after(spill_pair() + high + reload_pair() + Words{kCountMask}, s8), H)
        << "slot reuse";
    // One half reloaded beside the live other one.
    EXPECT_EQ(after(spill_pair() + readlane(0, 5, 0) + Words{kCountMask}, s8), D);
    EXPECT_EQ(after(spill_pair() + high + readlane(0, 5, 0) + Words{kCountMask}, s8), H);
}

TEST(IrWordFactsSpill, TheHalvesMayComeFromEitherArm) {
    const auto arms = [](const Words& first, const Words& second) {
        return Words{sopp(kScc0, static_cast<uint32_t>(first.size()) + 1)} + first +
               Words{sopp(kBranch, static_cast<uint32_t>(second.size()))} + second + reload_pair() +
               Words{kCountMask};
    };
    const Words other =
        Words{s_mov64(0, kVcc), s_and_64(0, 0, kExec)} + writelane(5, 0, 0) + writelane(5, 1, 1);
    EXPECT_EQ(after(arms(spill_pair(), other), s8), D);
    // The second arm replaces one half only: the pair mixes two masks on that path.
    const Words half = Words{s_mov64(0, kExec)} + writelane(5, 1, 1);
    EXPECT_EQ(after(spill_pair() + arms(spill_pair(), half), s8), H);
    EXPECT_EQ(after(spill_pair() + arms(spill_pair(), {kNop}), s8), D);
}

// s[0:1] = EXEC at one pc, spilled there on every pass but whose halves are read a pass apart.
TEST(IrWordFactsSpill, AHalfFromAnEarlierPassIsAnotherMask) {
    const auto loop = [](const Words& body) {
        return spill_pair() + body +
               Words{sopp(kScc0, 0xFFFFu - static_cast<uint32_t>(body.size()))};
    };
    const Words fresh = Words{s_and_64(0, kExec, kVcc)} + writelane(5, 0, 0) + writelane(5, 1, 1);
    EXPECT_EQ(after(loop(fresh) + reload_pair() + Words{kCountMask}, s8), D);
    // The low half is spilled before this pass's mask replaces the last one's.
    const Words stale = writelane(5, 0, 0) + Words{s_and_64(0, kExec, kVcc)} + writelane(5, 1, 1);
    EXPECT_EQ(after(loop(stale) + reload_pair() + Words{kCountMask}, s8), H);
}

TEST(IrWordFactsSpill, AnAddtidSlotIsAnAddress) {
    const Words spill = Words{s_movk_m0(0)} + store_addtid(0x100, 1);
    EXPECT_EQ(after(spill + load_addtid(5, 0x100), v5, true), D);
    EXPECT_EQ(after(spill + load_addtid(5, 0x200), v5, true), H) << "never spilled";
    EXPECT_EQ(after(Words{s_movk_m0(0)} + store_addtid(0x100, 3) + load_addtid(5, 0x100), v5, true),
              H);
    EXPECT_EQ(after(Words{s_movk_m0(0)} + store_addtid(0x100, 6) + load_addtid(5, 0x100), v5, true),
              A);
    // Another M0 is another address; the same one written again is not.
    EXPECT_EQ(after(spill + Words{s_movk_m0(0x100)} + load_addtid(5, 0x100), v5, true), H);
    EXPECT_EQ(after(spill + Words{s_movk_m0(0x100)} + load_addtid(5, 0), v5, true), D);
    EXPECT_EQ(
        after(spill + Words{s_mov32(kM0, 10), s_movk_m0(0)} + load_addtid(5, 0x100), v5, true), D);
    EXPECT_EQ(after(spill + Words{s_mov32(kM0, 10)} + load_addtid(5, 0x100), v5, true), H);
}

TEST(IrWordFactsSpill, OtherStoresCanReachAnAddtidSlot) {
    const Words spill = Words{s_movk_m0(0)} + store_addtid(0x100, 1);
    const Words load = load_addtid(5, 0x100);
    EXPECT_EQ(after(spill + store_addtid(0x200, 3) + load, v5, true), D) << "64 lanes further on";
    EXPECT_EQ(after(spill + store_addtid(0x1FC, 1) + load, v5, true), H) << "overlaps in one lane";
    EXPECT_EQ(after(spill + Words{0xD8340000u, 0x00000202u} + load, v5, true), H);   // ds_write
    EXPECT_EQ(
        after(spill + Words{s_mov32(kM0, 10)} + store_addtid(0, 1) + Words{s_movk_m0(0)} + load, v5,
              true),
        H);
}

TEST(IrWordFactsSpill, AnAddtidSlotKeepsItsLanes) {
    const Words spill = Words{s_movk_m0(0)} + store_addtid(0x100, 1);
    const Words load = load_addtid(5, 0x100);
    const Words narrow = {s_and_saveexec(0, kVcc)}, widen = {s_mov64(kExec, 0)};
    EXPECT_EQ(after(spill + narrow + load, v5, true), D);
    EXPECT_EQ(after(narrow + spill + load, v5, true), D) << "read under the EXEC that spilled";
    EXPECT_EQ(after(narrow + spill + widen + load, v5, true), H);
    EXPECT_EQ(after(spill + narrow + store_addtid(0x100, 2) + widen + load, v5, true), D);
    EXPECT_EQ(after(spill + narrow + store_addtid(0x100, 3) + widen + load, v5, true), H);
}

// v_mov_b32_sdwa vD, vS dst_sel:WORD_h dst_unused:UNUSED_PRESERVE src0_sel:DWORD
Words write_half(uint32_t d, uint32_t s, uint32_t half) {
    return {v_mov(d, 249), s | (4 + half) << 8 | 2u << 11 | 6u << 16};
}
// v_mov_b32_sdwa vD, vS dst_sel:DWORD src0_sel:WORD_h
Words read_half_of(uint32_t d, uint32_t s, uint32_t half) {
    return {v_mov(d, 249), s | 6u << 8 | (4 + half) << 16};
}

// A Resident Evil Requiem pixel program keeps a shadow layer in the low half of a spilled word whose
// high half nothing wrote.
TEST(IrWordFactsSpill, AnAddtidSlotHasTheHalvesOfTheVgprSpilledToIt) {
    const Words spill = Words{s_movk_m0(0)} + write_half(6, 1, 0) + store_addtid(0x100, 6);
    const Words load = load_addtid(5, 0x100);
    const WordId v4 = vgpr_word(4);
    EXPECT_EQ(after(spill + load, v5, true), A);
    EXPECT_EQ(after(spill + load + read_half_of(4, 5, 0), v4, true), D);
    EXPECT_EQ(after(spill + load + read_half_of(4, 5, 1), v4, true), A);
    // Through a second slot, and with the other half written after the reload.
    EXPECT_EQ(after(spill + load + store_addtid(0x300, 5) + load_addtid(3, 0x300) +
                        read_half_of(4, 3, 0),
                    v4, true),
              D);
    EXPECT_EQ(after(spill + load + write_half(5, 1, 1), v5, true), D);
    // Every store to the slot counts, one of a VGPR that no half of is written included.
    EXPECT_EQ(after(spill + store_addtid(0x100, 2) + load + read_half_of(4, 5, 1), v4, true), D);
    EXPECT_EQ(after(spill + store_addtid(0x100, 3) + load + read_half_of(4, 5, 0), v4, true), H);
    EXPECT_EQ(after(spill + store_addtid(0x1FC, 1) + load + read_half_of(4, 5, 0), v4, true), H)
        << "overlaps in one lane";
    EXPECT_EQ(after(spill + Words{s_mov32(kM0, 10)} + store_addtid(0, 1) + Words{s_movk_m0(0)} +
                        load + read_half_of(4, 5, 0),
                    v4, true),
              H)
        << "a store at any address";
}

TEST(IrWordFactsSpill, AHalfOfASlotKeepsItsLanes) {
    const Words low = Words{s_movk_m0(0)} + write_half(6, 1, 0) + store_addtid(0x100, 6);
    const Words load = load_addtid(5, 0x100) + read_half_of(4, 5, 0);
    const Words narrow = {s_and_saveexec(0, kVcc)}, widen = {s_mov64(kExec, 0)};
    const WordId v4 = vgpr_word(4);
    EXPECT_EQ(after(narrow + low + load, v4, true), D) << "read under the EXEC that spilled";
    EXPECT_EQ(after(narrow + low + widen + load, v4, true), H);
    EXPECT_EQ(after(low + narrow + store_addtid(0x100, 3) + widen + load, v4, true), H);
    EXPECT_EQ(after(low + narrow + store_addtid(0x100, 2) + widen + load, v4, true), D);
}

TEST(IrWordFactsSpill, InComputeAddtidIsAnLdsAccess) {
    EXPECT_EQ(after(Words{s_movk_m0(0)} + load_addtid(5, 0x100), v5), D);
    EXPECT_EQ(after(load_addtid(5, 0x100), v5), H) << "M0 is not known";
}

// A region entered with two saved masks: a half of each is no mask, wherever they meet again.
TEST(IrWordFactsSpill, MasksARegionIsEnteredWithAreToldApart) {
    const auto spilled = [](uint32_t high) {
        return writelane(5, 0, 0) + writelane(5, high, 1) + readlane(16, 5, 0) +
               readlane(17, 5, 1) + Words{s_mov64(kExec, 16), v_mov(4, 128), kNop, kEndpgm};
    };
    const auto entry = [](WordId word) {
        if (word >= 4) return uniform_fact(Validity::Defined);
        return uniform_fact(Validity::Defined, word % 2 ? Domain::MaskHi : Domain::MaskLo);
    };
    for (uint32_t high : {1u, 3u}) {
        const auto p = analyze(spilled(high), {});
        const WordFacts facts(p->cfg, p->ins, p->values, entry, {});
        const uint32_t end = static_cast<uint32_t>(p->ins.size()) - 2;
        EXPECT_EQ(facts.validity(p->block_of(end), end, vgpr_word(4)), high == 1 ? D : H) << high;
    }
}

}   // namespace
