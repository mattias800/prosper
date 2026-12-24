// must_fact_at against its definition, and the lookups it and the liveness walks use.
#include "gpu/recompiler/rdna2_cfg_must_dataflow.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_pc_index.hpp"

#include "gpu/recompiler/ir/cfg_streams.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace {

using prosper::gpu::must_fact_at;
using prosper::gpu::Rdna2Inst;
constexpr uint32_t kNop = 0xbf800000u, kEnd = 0xbf810000u;
constexpr uint32_t kGen = 0xbe800380u, kKill = 0xbe810380u;   // s_mov_b32 s0, 0 and s1, 0

bool gen(const Rdna2Inst& in) {
    return in.words[0] == kGen;
}
bool kill(const Rdna2Inst& in) {
    return in.words[0] == kKill;
}

// Every fact is what all its predecessors leave, applied until nothing changes.
std::vector<uint8_t> by_definition(const std::vector<Rdna2Inst>& ins, bool entry_holds) {
    std::vector<uint8_t> fact(ins.size(), 1);
    if (!entry_holds) fact[0] = 0;
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = 0; i < ins.size(); ++i) {
            if (ins[i].is_end || gen(ins[i]) || (fact[i] && !kill(ins[i]))) continue;
            const bool jump = ins[i].words[0] >> 16 == 0xbf82u;
            const bool branch = jump || ins[i].words[0] >> 16 == 0xbf85u;
            std::vector<size_t> next;
            if (branch)
                for (size_t to = 0; to < ins.size(); ++to)
                    if (ins[to].pc == ins[i].pc + 1 + ins[i].simm16) next.push_back(to);
            if (!jump && i + 1 < ins.size()) next.push_back(i + 1);
            for (const size_t to : next)
                if (fact[to]) fact[to] = 0, changed = true;
        }
    }
    return fact;
}

TEST(CfgMustDataflow, IsTheGreatestFixpoint) {
    std::mt19937 random(7);   // NOLINT(bugprone-random-generator-seed,cert-msc51-cpp): repeatable
    size_t held = 0, lost = 0;
    for (int program = 0; program < 400; ++program) {
        const uint32_t size = 3 + random() % 30;
        std::vector<uint32_t> code(size, kNop);
        for (uint32_t pc = 0; pc < size; ++pc) {
            const uint32_t target = random() % (size + 1);
            const uint32_t offset = (target - pc - 1) & 0xffffu;
            switch (random() % 8) {
                case 0: code[pc] = kGen; break;
                case 1: code[pc] = kKill; break;
                case 2: code[pc] = 0xbf850000u | offset; break;   // s_cbranch_scc1
                case 3: code[pc] = 0xbf820000u | offset; break;   // s_branch
                default: break;
            }
        }
        code.push_back(kEnd);
        const auto ins = prosper::test::cfg_streams::walk(code);
        for (const bool entry_holds : {false, true}) {
            const auto fact = must_fact_at(ins, gen, kill, entry_holds);
            ASSERT_EQ(fact, by_definition(ins, entry_holds)) << program;
            const auto ones = static_cast<size_t>(std::ranges::count(fact, 1));
            held += ones;
            lost += fact.size() - ones;
        }
    }
    EXPECT_GT(held, 1000u);
    EXPECT_GT(lost, 1000u);
}

TEST(CfgMustDataflow, AnEdgeIntoAnInstructionIsNotAnalysed) {
    // s_cbranch_scc1 to the literal of s_mov_b32 s2, 0x1234
    const auto ins = prosper::test::cfg_streams::walk({0xbf850001u, 0xbe8203ffu, 0x1234u, kEnd});
    EXPECT_TRUE(must_fact_at(ins, gen, kill, true).empty());
    EXPECT_EQ(prosper::gpu::rdna2_index_of_pc(ins, 1), 1u);
    EXPECT_EQ(prosper::gpu::rdna2_index_of_pc(ins, 2), ins.size());
    EXPECT_EQ(prosper::gpu::rdna2_index_of_pc(ins, 3), 2u);
}

TEST(CfgMustDataflow, AVisitIsAPlaceAndItsLiveWords) {
    prosper::gpu::VisitedLiveWords visited(3);
    EXPECT_TRUE(visited.insert(1, 0xf));
    EXPECT_FALSE(visited.insert(1, 0xf));
    EXPECT_TRUE(visited.insert(1, 0x3));
    EXPECT_FALSE(visited.insert(1, 0x3));
    EXPECT_TRUE(visited.insert(2, 0x3));
    EXPECT_EQ(visited.size(), 3u);
}

}   // namespace
