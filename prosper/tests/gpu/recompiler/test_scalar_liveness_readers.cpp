// What keeps a scalar word alive in sgpr_dead_at_merge, for instructions that name a register field
// they do not read or that touch another register only. A false "live" refuses a shader whose saved
// mask nothing reads any more; a false "dead" would drop a mask that is still read. Encodings are
// llvm-mc -mcpu=gfx1030.
#include "fixtures/fragment_compare_kill.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace prosper::gpu {
namespace {
namespace fixture = prosper::test::fragment_compare_kill;
using Words = std::vector<uint32_t>;

bool dead(Words code, int reg, ScalarMergeProof proof = ScalarMergeProof::AnyRead) {
    code.push_back(fixture::end);
    std::vector<Rdna2Inst> ins;
    EXPECT_EQ(rdna2_walk(code.data(), code.size(), ins), code.size());
    return sgpr_dead_at_merge(ins, 0, reg, proof);
}

// s_addk, s_mulk, s_cmovk, s_cmpk_eq_i32, s_cmpk_le_u32, each on s20.
constexpr uint32_t kOneRegister[] = {0xb7940005u, 0xb8140005u, 0xb1140005u, 0xb1940005u,
                                     0xb7140005u};
// image_load, image_store, image_atomic_add, image_get_resinfo with T# s[8:15].
constexpr uint32_t kNoSampler[] = {0xf0000108u, 0xf0200108u, 0xf0440108u, 0xf0380108u};
constexpr uint32_t kImage = 0x00020000u, kMixLow = 0xcc210000u, kMixLowSources = 0x04082901u;

}   // namespace

TEST(ScalarLivenessReaders, AnImmediateOperationReadsItsOwnRegisterOnly) {
    for (const uint32_t word : kOneRegister) {
        for (const int other : {0, 19, 21, 40, 106, 107})
            EXPECT_TRUE(dead({word}, other)) << std::hex << word << " s" << std::dec << other;
        EXPECT_FALSE(dead({word}, 20)) << std::hex << word;
        EXPECT_FALSE(dead({word, fixture::mov(30, 40)}, 40)) << "read after " << std::hex << word;
    }
    EXPECT_FALSE(dead({0xb994f801u}, 40)) << "s_setreg_b32 stays unknown";
}

// s_sendmsg reads M0 alone. Requiem's merged vertex programs ask for their export space between the
// last use of a VCC half and the select that replaces it.
TEST(ScalarLivenessReaders, AMessageReadsNoScalarRegister) {
    for (const int reg : {0, 20, 106, 107}) EXPECT_TRUE(dead({0xbf900009u}, reg)) << reg;
    EXPECT_FALSE(dead({0xbf900009u, fixture::mov(30, 20)}, 20));
}

// ISA 70648 3.9: a wave of 32 lanes uses the lower half of VCC only, and VCCZ follows it.
TEST(ScalarLivenessReaders, AWaveOf32LanesReadsNothingFromVccHi) {
    const auto dead_in = [](const Words& instruction, int reg, bool pair) {
        Words code = instruction;
        code.push_back(fixture::end);
        std::vector<Rdna2Inst> ins;
        EXPECT_EQ(rdna2_walk(code.data(), code.size(), ins), code.size());
        return sgpr_dead_at_merge(ins, 0, reg, ScalarMergeProof::AnyRead, nullptr, pair,
                                  {pair, pair, pair});
    };
    // v_cndmask_b32_e32 v0, v0, v0; v_add_co_ci_u32_e32 v0, v0, v0; s_cbranch_vccz +0
    for (const uint32_t word : {0x02000100u, 0x50000100u, 0xbf860000u}) {
        EXPECT_FALSE(dead_in({word}, 106, true)) << std::hex << word;
        EXPECT_FALSE(dead_in({word}, 107, true)) << std::hex << word;
        EXPECT_FALSE(dead_in({word}, 106, false)) << std::hex << word;
        EXPECT_TRUE(dead_in({word}, 107, false)) << std::hex << word;
    }
    const Words select{0xd5010013u, 0x00164680u};   // v_cndmask_b32_e64 v19, 0, v35, s5 (or s[5:6])
    EXPECT_FALSE(dead_in(select, 5, true));
    EXPECT_FALSE(dead_in(select, 6, true));
    EXPECT_FALSE(dead_in(select, 5, false));
    EXPECT_TRUE(dead_in(select, 6, false));
}

TEST(ScalarLivenessReaders, AnImageAccessWithoutASamplerReadsNoSampler) {
    for (const uint32_t word : kNoSampler) {
        for (const int sampler : {0, 3, 7, 16})
            EXPECT_TRUE(dead({word, kImage}, sampler)) << std::hex << word << " s" << sampler;
        for (const int image : {8, 15})
            EXPECT_FALSE(dead({word, kImage}, image)) << std::hex << word << " s" << image;
    }
    for (const int sampler : {0, 3}) EXPECT_FALSE(dead({0xf0800108u, kImage}, sampler));
    EXPECT_TRUE(dead({0xf0800108u, kImage}, 4));
}

TEST(ScalarLivenessReaders, APackedOperationReadsItsScalarSourcesOneWordEach) {
    EXPECT_FALSE(dead({kMixLow, kMixLowSources}, 20));
    for (const int other : {8, 19, 21, 106}) EXPECT_TRUE(dead({kMixLow, kMixLowSources}, other));
    EXPECT_FALSE(dead({0xcc0a4000u, 0x18020214u}, 20)) << "v_pk_add_u16 v0, s20, v1";
}

}   // namespace prosper::gpu
