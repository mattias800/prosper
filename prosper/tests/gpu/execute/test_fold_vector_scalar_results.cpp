// The CPU-side descriptor walk drops what an SGPR held once a vector instruction has written it.
// Little Nightmares 2's 0x417e64800 loaded a V# at `s12 * 120` with s12 fresh from a lane read; the
// walk used s12's older number and published an empty buffer.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/texture_heap_use.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace {
using namespace prosper::gpu;

alignas(16) std::array<uint32_t, 64> table{};
constexpr uint32_t kSmovVccLo = 0xbeea0384u, kSmovVccHi = 0xbeeb0384u;   // = 4

struct Load {
    uint32_t word0 = 0xf4200180u, soffset = 0;
};   // s_buffer_load_dword s6, s[0:3], sN
constexpr Load kAtS4{0xf4200180u, 0x08000000u}, kAtS5{0xf4200180u, 0x0a000000u},
    kAtVccLo{0xf4200180u, 0xd4000000u}, kAtVccHi{0xf4200180u, 0xd6000000u};

// Did the walk know the load's offset (always 4) after `writer` ran?
bool offset_known(std::span<const uint32_t> writer, Load load, bool wave32) {
    const auto base = reinterpret_cast<uint64_t>(table.data());
    const std::array<uint32_t, 6> user{static_cast<uint32_t>(base),
                                       static_cast<uint32_t>(base >> 32),
                                       sizeof(table),
                                       0x20000fffu,
                                       4,
                                       4};
    std::vector<uint32_t> code{kSmovVccLo, kSmovVccHi};
    code.insert(code.end(), writer.begin(), writer.end());
    const auto pc = static_cast<uint32_t>(code.size());
    code.insert(code.end(), {load.word0, load.soffset, 0xbf810000u});
    std::vector<SrtUse> uses;
    resolve_dynamic_fetch(code.data(), code.size(), user.data(), user.size(), 0, &uses, UINT32_MAX,
                          nullptr, nullptr, 0, nullptr, nullptr, wave32);
    for (const auto& use : uses)
        if (use.use_pc == pc) return use.required_size == 8;
    ADD_FAILURE() << "the load was not recorded";
    return false;
}

constexpr std::array<uint32_t, 0> kNothing{};
constexpr std::array kReadFirstLaneS4{0x7e080500u}, kCompareVcc{0x7d820300u}, kMoveV4{0x7e080300u};
constexpr std::array kCompareS4{0xd4c10004u, 0x00020300u}, kCarryS4{0xd70f0402u, 0x00020300u};

TEST(FoldVectorScalarResults, AnUntouchedRegisterKeepsItsNumber) {
    for (const bool wave32 : {false, true})
        for (const Load load : {kAtS4, kAtS5, kAtVccLo, kAtVccHi}) {
            EXPECT_TRUE(offset_known(kNothing, load, wave32));
            EXPECT_TRUE(offset_known(kMoveV4, load, wave32));   // v4, not s4
        }
}

TEST(FoldVectorScalarResults, ALaneReadReplacesOneRegister) {
    for (const bool wave32 : {false, true}) {
        EXPECT_FALSE(offset_known(kReadFirstLaneS4, kAtS4, wave32));
        EXPECT_TRUE(offset_known(kReadFirstLaneS4, kAtS5, wave32));
    }
}

TEST(FoldVectorScalarResults, AMaskReplacesAsManyRegistersAsTheWaveHasWords) {
    for (const bool wave32 : {false, true}) {
        for (const auto& writer : {kCompareS4, kCarryS4}) {
            EXPECT_FALSE(offset_known(writer, kAtS4, wave32));
            EXPECT_EQ(offset_known(writer, kAtS5, wave32), wave32);
        }
        EXPECT_FALSE(offset_known(kCompareVcc, kAtVccLo, wave32));
        EXPECT_EQ(offset_known(kCompareVcc, kAtVccHi, wave32), wave32);
    }
}

TEST(FoldVectorScalarResults, OneBitOfAPairChangesInItsWord) {
    // s_bitset0_b64 and s_bitset1_b64 of s[4:5], which hold 4 and 4
    const auto with = [](uint32_t set, uint32_t bit) {
        return std::array{0xbe840000u | (set ? 0x1eu : 0x1cu) << 8 | (0x80u + bit)};
    };
    for (const uint32_t set : {0u, 1u}) {
        // Bit 34 is bit 2 of s5: already set, so only clearing it changes the offset.
        EXPECT_TRUE(offset_known(with(set, 34), kAtS4, false));
        EXPECT_EQ(offset_known(with(set, 34), kAtS5, false), set == 1);
        EXPECT_EQ(offset_known(with(set, 2), kAtS4, false), set == 1);
        EXPECT_TRUE(offset_known(with(set, 2), kAtS5, false));
        // By a number the walk does not know: v_readfirstlane_b32 s8, v0 first.
        const std::array unknown{0x7e100500u, 0xbe840008u | (set ? 0x1eu : 0x1cu) << 8};
        EXPECT_FALSE(offset_known(unknown, kAtS4, false));
        EXPECT_FALSE(offset_known(unknown, kAtS5, false));
    }
}

// Little Nightmares III's 0x418783900 keeps a table offset in VCC_LO past such a compare.
TEST(FoldVectorScalarResults, AWave32CompareMayNameVccHighAlone) {
    constexpr std::array kCompareVccHi{0x7d8448f9u, 0x0686eb85u};   // v_cmp_eq_u32_sdwa vcc_hi
    EXPECT_FALSE(offset_known(kCompareVccHi, kAtVccHi, true));
    EXPECT_TRUE(offset_known(kCompareVccHi, kAtVccLo, true));
}
// Onimusha's 0x2106b66900 reads record `s2 * 48` of a list in a loop. The number its loop starts
// with comes from memory, and the window for the records must not depend on it.
TEST(FoldVectorScalarResults, ALoopReadsThroughOneWindowWhateverItStartsWith) {
    static std::array<uint32_t, 4096> records{};
    const auto base = reinterpret_cast<uint64_t>(records.data());
    const auto window = [&](uint32_t load, uint32_t first) {
        const std::array<uint32_t, 4> user{static_cast<uint32_t>(base),
                                           static_cast<uint32_t>(base >> 32), first, 100};
        const std::array<uint32_t, 9> code{0x9304b002u,   // s_mul_i32 s4, s2, 48
                                           load,        0x08000000u,   // s_load_* s6, s[0:1], s4
                                           0x7e000206u,   // v_mov_b32 v0, s6
                                           0x81028102u,   // s_add_i32 s2, s2, 1
                                           0xbf0a0302u,   // s_cmp_lt_u32 s2, s3
                                           0xbf85fff9u,   // s_cbranch_scc1 0
                                           0xbf810000u, 0u};
        std::vector<SrtUse> uses;
        resolve_dynamic_fetch(code.data(), code.size(), user.data(), user.size(), 0, &uses);
        for (const auto& use : uses)
            if (use.use_pc == 1u) return use.required_size;
        return 0u;
    };
    for (const uint32_t load : {0xf4000180u, 0xf4040180u}) {   // one word, two words
        const uint32_t bytes = window(load, 0);
        EXPECT_GE(bytes, sizeof(records) / 2);
        EXPECT_LE(bytes, 1u << 20);
        EXPECT_EQ(window(load, 1'000'000), bytes);
    }
}

// Requiem's lights name their shadow maps by a place in the list of all textures, or by -1. The first
// light says nothing about the others, whichever it names.
TEST(FoldVectorScalarResults, ALoopReadsTheWholeListOfTexturesWhateverItStartsWith) {
    alignas(16) static std::array<uint32_t, 12 * 100> records{};   // of 48 bytes
    const auto base = reinterpret_cast<uint64_t>(records.data());
    const auto expect_the_list = [&](uint32_t first, bool loop) {
        const std::array<uint32_t, 8> user{0,
                                           0,
                                           first,
                                           100,
                                           static_cast<uint32_t>(base),
                                           static_cast<uint32_t>(base >> 32) | 48u << 16u,
                                           100,
                                           0x31004facu};
        const std::array<uint32_t, 10> code{
            0x936ab002u,   // s_mul_i32 vcc_lo, s2, 48
            0xf42c0202u,
            0xd4000000u,   // s_buffer_load_dwordx8 s[8:15], s[4:7], vcc_lo
            0xf0000108u,
            0x00020000u,   // image_load v0, v[0:1], s[8:15] dmask:0x1 dim:2D
            0x81028102u,   // s_add_i32 s2, s2, 1
            0xbf0a0302u,   // s_cmp_lt_u32 s2, s3
            loop ? 0xbf85fff8u : 0xbf800000u,   // s_cbranch_scc1 0, or nothing
            0xbf810000u,
            0u};
        std::vector<SrtUse> uses;
        resolve_dynamic_fetch(code.data(), code.size(), user.data(), user.size(), 0, &uses);
        const auto heap = std::ranges::find(uses, kTextureHeapUse, &SrtUse::kind);
        ASSERT_NE(heap, uses.end()) << first;
        EXPECT_EQ(heap->use_pc, 3u);
        EXPECT_EQ(heap->table_base, base);
        EXPECT_EQ(heap->table_record_count, 100u);
    };
    for (const uint32_t first : {0xffffffffu, 0u, 3u}) expect_the_list(first, true);
    // One light, without a shadow: the program skips the sample and still has to translate.
    expect_the_list(0xffffffffu, false);
}

}   // namespace
