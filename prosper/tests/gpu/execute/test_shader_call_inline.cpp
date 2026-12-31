// A compute program that calls functions through a table (gpu/recompiler/shader_call_inline.hpp), joined
// with them and run.
#include "fixtures/compute_runner.h"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/shader_call_inline.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;

// v1 = the lane, v2 = its record. As ray-tracing programs do it: all lanes with the record of the first
// one call together, until none is left. Then out[lane] = v1.
const std::vector<uint32_t>& caller_text() {
    static const std::vector<uint32_t> words = {
        0x7e020300u,   // v_mov_b32 v1, v0
        0x36040081u,   // v_and_b32 v2, 1, v0
        0xbe94047eu,   // s_mov_b64 s[20:21], exec
        0x7ed40502u,   // v_readfirstlane_b32 vcc_lo, v2
        0xbe98047eu,   // s_mov_b64 s[24:25], exec
        0x7da4046au,   // v_cmpx_eq_u32 vcc_lo, v2
        0x7e0402c1u,   // v_mov_b32 v2, -1
        0x8f6a846au,   // s_lshl_b32 vcc_lo, vcc_lo, 4
        0xf4280402u, 0xd4000000u,   // s_buffer_load_dwordx4 s[16:19], s[4:7], vcc_lo
        0xbf8cc07fu,   // s_waitcnt lgkmcnt(0)
        0xbe8e0310u,   // s_mov_b32 s14, s16
        0xbe8f0311u,   // s_mov_b32 s15, s17
        0xbe900312u,   // s_mov_b32 s16, s18
        0xbe910313u,   // s_mov_b32 s17, s19
        0xbe8e210eu,   // s_swappc_b64 s[14:15], s[14:15]
        0xbefe0418u,   // s_mov_b64 exec, s[24:25]
        0x7daa04c1u,   // v_cmpx_ne_u32 -1, v2
        0xbf89fff0u,   // s_cbranch_execnz to the v_readfirstlane
        0xbefe0414u,   // s_mov_b64 exec, s[20:21]
        0xe0702000u, 0x80000100u,   // buffer_store_dword v1, v0, s[0:3], 0 idxen
        0xbf810000u,
    };
    return words;
}
constexpr size_t kLoad = 8, kCall = 15;
constexpr uint32_t kReturn = 0xbe80200eu;   // s_setpc_b64 s[14:15]
const std::vector<uint32_t>& adds_hundred() {
    static const std::vector<uint32_t> words = {0x4a0202ffu, 100u, kReturn};
    return words;
}
// v1 += its first data word; then v1 += 5 where the second is 7, else v1 *= 2.
const std::vector<uint32_t>& uses_its_data() {
    static const std::vector<uint32_t> words = {
        0x4a020210u,   // v_add_nc_u32 v1, s16, v1
        0xbf068711u,   // s_cmp_eq_u32 s17, 7
        0xbf850002u,   // s_cbranch_scc1 +2
        0x34020281u,   // v_lshlrev_b32 v1, 1, v1
        kReturn,
        0x4a020285u,   // v_add_nc_u32 v1, 5, v1
        kReturn,
    };
    return words;
}

std::vector<Rdna2Inst> decode(const std::vector<uint32_t>& words) {
    std::vector<Rdna2Inst> ins;
    rdna2_walk(words.data(), words.size(), ins);
    return ins;
}
// The functions of every call; the first one's address is 1, the next one's 2.
std::vector<uint32_t> join(const std::vector<uint32_t>& caller,
                           const std::vector<std::vector<uint32_t>>& functions,
                           std::string& refusal) {
    std::vector<ShaderCallTarget> targets;
    for (const ShaderCall& call : find_shader_calls(decode(caller), refusal)) {
        targets.push_back({call, {}});
        for (const auto& words : functions)
            targets.back().functions.push_back(
                {static_cast<uint32_t>(targets.back().functions.size() + 1), {}, words});
    }
    return refusal.empty() ? inline_shader_calls(caller, targets, refusal)
                           : std::vector<uint32_t>{};
}

// Runs one group. A record is {address, 0, two words of data}.
std::vector<uint32_t> run(const std::vector<uint32_t>& joined,
                          const std::vector<uint32_t>& records) {
    ShaderResourceTable resources;
    ShaderResource table;
    table.cls = ResourceClass::ConstantBuffer;
    table.format = DataFormat::Uint32;
    table.num_components = 1;
    table.sgpr_base = 4;
    table.binding = 2;
    table.size = static_cast<uint32_t>(records.size() * 4);
    ShaderResource out = table;
    out.sgpr_base = 0;
    out.binding = 3;
    out.size = 256;
    out.stride = 4;
    resources.resources = {table, out};
    ComputeShaderConfig config;
    config.user_sgprs.assign(8, 0);
    const auto module = recompile_compute(joined.data(), joined.size(), &resources, config);
    EXPECT_FALSE(module.empty());
    std::vector<uint32_t> output;
    if (!module.empty())
        prosper::test::run_compute(module, {0.0f}, 64, 1, records,
                                   std::vector<uint32_t>(64, 0xdeadbeefu), &output, 64, nullptr,
                                   nullptr, nullptr, 0, nullptr, config.user_sgprs);
    return output;
}

TEST(ShaderCallInline, EveryLaneRunsTheFunctionOfItsRecord) {
    std::string refusal;
    const auto joined = join(caller_text(), {adds_hundred(), uses_its_data()}, refusal);
    ASSERT_EQ(refusal, "");
    EXPECT_TRUE(std::equal(caller_text().begin(), caller_text().begin() + kCall, joined.begin()))
        << "the program stays where it was";
    for (const uint32_t choice : {7u, 0u}) {
        SCOPED_TRACE(choice);
        const auto output = run(joined, {1, 0, 0, 0, 2, 0, 1000, choice});
        ASSERT_EQ(output.size(), 64u);
        for (uint32_t lane = 0; lane < 64; ++lane)
            EXPECT_EQ(output[lane], lane % 2 == 0  ? lane + 100
                                    : choice == 7u ? lane + 1005
                                                   : (lane + 1000) * 2)
                << "lane " << lane;
    }
}

TEST(ShaderCallInline, ACallIsFoundWithTheLoadOfItsRecord) {
    std::string refusal;
    const auto calls = find_shader_calls(decode(caller_text()), refusal);
    ASSERT_EQ(calls.size(), 1u) << refusal;
    EXPECT_EQ(calls[0].call_pc, kCall);
    EXPECT_EQ(calls[0].load_pc, kLoad);
    EXPECT_EQ(calls[0].data, 16) << "where the program moved it";
    EXPECT_TRUE(find_shader_calls(decode(adds_hundred()), refusal).empty());
    EXPECT_EQ(refusal, "") << "a program without calls is no refusal";
}

// A copy for one record runs for that record only, next to copies for a whole function. The last record
// has a function that is not among them: its lanes keep what they had.
TEST(ShaderCallInline, ACopyForOneRecordRunsForThatRecord) {
    auto caller = caller_text();
    caller[1] = 0x36040083u;   // v_and_b32 v2, 3, v0
    std::string refusal;
    const auto calls = find_shader_calls(decode(caller), refusal);
    ASSERT_EQ(calls.size(), 1u) << refusal;
    const ShaderCallTarget target{
        calls[0], {{1, 0u, uses_its_data()}, {1, 1u, uses_its_data()}, {2, {}, adds_hundred()}}};
    const auto joined = inline_shader_calls(caller, {&target, 1}, refusal);
    ASSERT_EQ(refusal, "");
    size_t loads = 0;
    for (const Rdna2Inst& in : decode(joined))
        loads += in.fmt == Rdna2Format::SMEM && in.opcode == 0x0a && in.words[1] >> 25 == 125;
    EXPECT_EQ(loads, 2u) << "each loads its record at a constant offset";
    const auto output = run(joined, {1, 0, 500, 7, 1, 0, 1000, 0, 2, 0, 0, 0, 9, 0, 0, 0});
    ASSERT_EQ(output.size(), 64u);
    for (uint32_t lane = 0; lane < 64; ++lane) {
        const std::array<uint32_t, 4> expected = {lane + 505, (lane + 1000) * 2, lane + 100, lane};
        EXPECT_EQ(output[lane], expected[lane % 4]) << "lane " << lane;
    }
}

// A load at a constant offset always takes one record: copies for the others are for other calls.
TEST(ShaderCallInline, ALoadOfOneRecordRunsItsCopyAlone) {
    auto caller = caller_text();
    caller[kLoad + 1] = 0xfa000010u;   // s_buffer_load_dwordx4 s[16:19], s[4:7], 16
    std::string refusal;
    const auto calls = find_shader_calls(decode(caller), refusal);
    ASSERT_EQ(calls.size(), 1u) << refusal;
    const ShaderCallTarget target{calls[0], {{1, 0u, adds_hundred()}, {2, 1u, uses_its_data()}}};
    const auto joined = inline_shader_calls(caller, {&target, 1}, refusal);
    ASSERT_EQ(refusal, "");
    const auto output = run(joined, {1, 0, 0, 0, 2, 0, 1000, 7});
    ASSERT_EQ(output.size(), 64u);
    for (uint32_t lane = 0; lane < 64; ++lane)
        EXPECT_EQ(output[lane], lane + 1005) << "lane " << lane;
}

// Loading a record again repeats the program's moves, which must then give the same once more.
TEST(ShaderCallInline, MovesThatCannotBeRepeatedAreRefusedForARecord) {
    auto caller = caller_text();
    caller.insert(caller.begin() + kLoad + 3, {0xbe9e031fu, 0xbe9f0312u});   // s30 = s31, s31 = s18
    std::string refusal;
    const auto calls = find_shader_calls(decode(caller), refusal);
    ASSERT_EQ(calls.size(), 1u) << refusal;
    const ShaderCallTarget whole{calls[0], {{1, {}, uses_its_data()}}};
    EXPECT_FALSE(inline_shader_calls(caller, {&whole, 1}, refusal).empty()) << refusal;
    const ShaderCallTarget record{calls[0], {{1, 0u, uses_its_data()}}};
    EXPECT_TRUE(inline_shader_calls(caller, {&record, 1}, refusal).empty());
    EXPECT_EQ(refusal, "a move before the call that cannot be repeated");
}

// The resource fold's instructions have gaps, so a branch may enter where none of them is.
TEST(ShaderCallInline, ABranchBetweenTheRecordAndTheCallIsSeenWithoutItsTarget) {
    auto caller = caller_text();
    caller.insert(caller.begin() + kLoad + 3, 0x7e080280u);   // v_mov_b32 v4, 0
    caller[1] = 0xbf860009u;   // s_cbranch_vccz to it
    auto instructions = decode(caller);
    std::erase_if(instructions, [](const Rdna2Inst& in) { return in.fmt == Rdna2Format::VOP1; });
    std::string refusal;
    EXPECT_TRUE(find_shader_calls(instructions, refusal).empty());
    EXPECT_NE(refusal.find("a branch enters"), std::string::npos) << refusal;
}

TEST(ShaderCallInline, WhatAFunctionLoadsThroughItsDataAddressIsFound) {
    const std::vector<uint32_t> load = {0xf4080608u, 0xfa000010u,
                                        kReturn};   // s_load s[24:27], s[16:17]
    const auto after = [&](std::vector<uint32_t> words) {
        words.insert(words.end(), load.begin(), load.end());
        return words;
    };
    EXPECT_TRUE(function_loads_through(load, 16));
    EXPECT_TRUE(function_loads_through(std::vector<uint32_t>{0x80148810u, kReturn}, 16))
        << "s_add_u32 s20, s16, 8";
    EXPECT_TRUE(function_loads_through(std::vector<uint32_t>{0xbe940410u, kReturn}, 16))
        << "s_mov_b64 s[20:21], s[16:17]";
    EXPECT_TRUE(function_loads_through(after({0xbf850001u, 0xbe900414u}), 16))
        << "one path keeps the address";
    EXPECT_FALSE(function_loads_through(after({0xbe900414u}), 16)) << "s[16:17] = s[20:21]";
    EXPECT_FALSE(function_loads_through(uses_its_data(), 16));
    EXPECT_FALSE(function_loads_through(load, 18));
}

// Further than a branch reaches: the calls, the returns and the end go there in several steps.
TEST(ShaderCallInline, FunctionsFarBehindTheProgramAreReached) {
    std::vector<std::vector<uint32_t>> functions;
    std::vector<uint32_t> records;
    for (uint32_t i = 0; i < 8; ++i) {
        std::vector<uint32_t> words(6000, 0xbf800000u);   // s_nop
        words.insert(words.end(), {0x4a0202ffu, 100 * (i + 1), kReturn});
        functions.push_back(std::move(words));
        records.insert(records.end(), {i + 1, 0, 0, 0});
    }
    auto caller = caller_text();
    caller[1] = 0x36040087u;   // v_and_b32 v2, 7, v0
    std::string refusal;
    const auto joined = join(caller, functions, refusal);
    ASSERT_EQ(refusal, "");
    ASSERT_GT(joined.size(), 48000u);
    const auto output = run(joined, records);
    ASSERT_EQ(output.size(), 64u);
    for (uint32_t lane = 0; lane < 64; ++lane)
        EXPECT_EQ(output[lane], lane + 100 * (lane % 8 + 1)) << "lane " << lane;
}

// One function needs no choice, and nothing is left of the call and the return.
TEST(ShaderCallInline, OneFunctionIsNotChosen) {
    std::string refusal;
    const auto joined = join(caller_text(), {adds_hundred()}, refusal);
    ASSERT_EQ(refusal, "");
    EXPECT_EQ(joined.size(), caller_text().size() + adds_hundred().size() + 1);
    for (const Rdna2Inst& in : decode(joined))
        EXPECT_FALSE(in.fmt == Rdna2Format::SOP1 && (in.opcode == 0x20 || in.opcode == 0x21));
    const auto output = run(joined, {1, 0, 0, 0, 1, 0, 0, 0});
    ASSERT_EQ(output.size(), 64u);
    EXPECT_EQ(output[5], 105u);
}

TEST(ShaderCallInline, WhatWouldChangeTheMeaningIsRefused) {
    const auto why = [](const std::vector<uint32_t>& caller,
                        const std::vector<uint32_t>& function) {
        std::string refusal;
        EXPECT_TRUE(join(caller, {function}, refusal).empty());
        return refusal;
    };
    const auto with = [](size_t at, uint32_t word) {
        auto words = caller_text();
        words[at] = word;
        return words;
    };
    EXPECT_EQ(why(caller_text(), {0xbf810000u}), "a function that ends the wave");
    EXPECT_EQ(why(caller_text(), {0xbe8e210eu, kReturn}), "a function that calls another");
    EXPECT_EQ(why(caller_text(), {0xbe802010u}), "a return through another register");
    EXPECT_EQ(why(caller_text(), {0x4a020280u}), "a function that leaves its own words");
    EXPECT_EQ(why(caller_text(), {0xbf850000u, kReturn}), "a function that takes SCC");
    EXPECT_EQ(why(with(16, 0x85188081u), adds_hundred()),
              "SCC is live over a call");   // s_cselect_b32
    EXPECT_NE(why(with(11, 0xbe8e0311u), adds_hundred()).find("not the start of a record"),
              std::string::npos);
    // s_getpc_b64 s[30:31]
    EXPECT_NE(why(caller_text(), {0xbe9e1f00u, kReturn}), "")
        << "a table behind the function stays behind";
    EXPECT_NE(why(with(2, 0xbe9e1f00u), adds_hundred()), "") << "and one behind the program";
}
}   // namespace
