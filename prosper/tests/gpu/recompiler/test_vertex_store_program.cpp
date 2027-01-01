// A vertex program as a compute program (vertex_store_program.hpp): what it may hold, and its words.
#include "gpu/recompiler/vertex_store_program.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;
constexpr uint32_t kEnd = 0xbf810000u, kNop = 0xbf800000u;

bool stores(Words code) {
    code.push_back(kEnd);
    return program_stores_to_memory(code);
}
std::string refusal(Words code, VertexStoreLaunch launch = {}) {
    const auto made = vertex_program_as_dispatch(code, launch);
    EXPECT_EQ(made.words.empty(), made.refusal != nullptr);
    return made.refusal ? made.refusal : "";
}

TEST(VertexStoreProgram, KnowsWhichProgramsStore) {
    EXPECT_TRUE(stores({0xe0702000u, 0x80020500u}));   // buffer_store_dword
    EXPECT_TRUE(stores({0xe0c05034u, 0x80010100u}));   // buffer_atomic_swap
    EXPECT_TRUE(stores({0xdc708000u, 0x007d0402u}));   // global_store_dword
    EXPECT_FALSE(stores({0xe0002000u, 0x80000501u}));   // buffer_load_format_x
    EXPECT_FALSE(stores({0xe0382000u, 0x80000501u}));   // buffer_load_dwordx4
    EXPECT_FALSE(stores({0xdc308000u, 0x047d0002u}));   // global_load_dword
    EXPECT_FALSE(stores({0xf4000000u, 0xfa000000u}));   // s_load_dword
    EXPECT_FALSE(stores({0xf8000941u, 0x00000000u}));   // exp prim v0 done
    // Behind a branch over the first end.
    EXPECT_TRUE(stores({0xbf850001u, kEnd, 0xe0702000u, 0x80020500u}));
}

TEST(VertexStoreProgram, KnowsWhoReadsTheAddressOfTheUserData) {
    const auto reads = [](Words code) {
        code.push_back(kEnd);
        return program_reads_user_data_address(code).has_value();
    };
    EXPECT_TRUE(reads({0x7e040200u}));   // v_mov_b32 v2, s0
    EXPECT_TRUE(reads({0xf4000200u, 0xfa000000u}));   // s_load_dword s8, s[0:1], 0
    EXPECT_FALSE(reads({0xbe800308u, 0x7e040200u}));   // s_mov_b32 s0, s8 first
    EXPECT_FALSE(reads({0x7e040208u}));   // v_mov_b32 v2, s8
    // s_mov_b32 s0, s8 and then s_load_dword s8, s[0:1], 0, which still needs the first s1
    EXPECT_TRUE(reads({0xbe800308u, 0xf4000200u, 0xfa000000u}));
    // s_getpc_b64 s[0:1] writes both
    EXPECT_FALSE(reads({0xbe801f00u, 0x7e040200u, 0x7e060201u}));
}

TEST(VertexStoreProgram, KeepsTheProgramAndDropsItsExports) {
    const Words code{0xbf900009u,   // s_sendmsg gs_alloc_req
                     0xf8000941u, 0x00000000u,   // exp prim v0 done
                     0xe0702000u, 0x80020500u,   // buffer_store_dword v5, v0, s[8:11], 0 idxen
                     0xf80008cfu, 0x03020100u,   // exp pos0 v0, v1, v2, v3 done
                     kEnd};
    const Words kept{kNop, kNop, kNop, 0xe0702000u, 0x80020500u, kNop, kNop, kEnd};
    for (const bool indexed : {false, true})
        for (const bool wave32 : {false, true}) {
            const VertexStoreLaunch launch{
                .guest_user_registers = 16, .indexed = indexed, .wave32 = wave32};
            const auto made = vertex_program_as_dispatch(code, launch);
            ASSERT_FALSE(made.refusal) << made.refusal;
            ASSERT_GT(made.words.size(), kept.size());
            EXPECT_TRUE(std::equal(kept.rbegin(), kept.rend(), made.words.rbegin()));
            // The group numbers follow the user registers: s_lshl_b32 s5, s24, 6 or 5.
            EXPECT_EQ(made.words[0], wave32 ? 0x8f058518u : 0x8f058618u);
            const auto holds = [&](uint32_t word) {
                return std::ranges::find(made.words, word) != made.words.end();
            };
            EXPECT_TRUE(holds(0x7e100219u));   // v_mov_b32 v8, s25
            EXPECT_EQ(holds(0xe0002000u), indexed);
            EXPECT_EQ(holds(0x83850005u | (wave32 ? 0xa0u : 0xc0u) << 8u), true);
            EXPECT_EQ(holds(0x907e05c1u), wave32);   // s_lshr_b32 exec_lo, -1, s5
            EXPECT_EQ(holds(0x90fe05c1u), !wave32);   // s_lshr_b64 exec, -1, s5
        }
}

TEST(VertexStoreProgram, RefusesWhatADispatchCannotDo) {
    EXPECT_EQ(refusal({kEnd}), "");
    EXPECT_EQ(refusal({kNop}), "stores-without-target:no-end");
    EXPECT_EQ(refusal({0xbe801f00u, kEnd}),
              "stores-without-target:program-counter");   // s_getpc_b64
    EXPECT_EQ(refusal({0xbe80200au, kEnd}),
              "stores-without-target:program-counter");   // s_setpc_b64
    EXPECT_EQ(refusal({0xd8340000u, 0x00000100u, kEnd}), "stores-without-target:group-memory");
    EXPECT_EQ(refusal({0xbf900002u, kEnd}), "stores-without-target:message");
    EXPECT_EQ(refusal({kEnd}, {.guest_user_registers = 23}), "");
    EXPECT_EQ(refusal({kEnd}, {.guest_user_registers = 24}),
              "stores-without-target:user-registers");
}
}   // namespace
