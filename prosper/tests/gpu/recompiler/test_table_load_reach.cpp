// test_table_load_reach -- a buffer read uses the record that one load chose only when no path gives it
// descriptor words from elsewhere. Otherwise the read would silently use another table's record.
#include "gpu/recompiler/rdna2_table_load_reach.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>
#include <map>
#include <span>
#include <vector>

namespace prosper::gpu {
namespace {
constexpr uint32_t kLoad[] = {0xf4280100u,
                              0xd4000008u};   // s[4:7] = s_buffer_load_dwordx4 s[0:3], vcc_lo + 8
constexpr uint32_t kRead[] = {0xe0302000u,
                              0x80010100u};   // v1 = buffer_load_dword v0, s[4:7] idxen
constexpr uint32_t kPatch[] = {0xbe860385u};   // s6 = 5
constexpr uint32_t kMask[] = {0xd4c20002u, 0x00020100u};   // s[2:3] = v0 == v0; in Wave32 only s2
constexpr uint32_t kEnd[] = {0xbf810000u};
constexpr uint32_t kSkip2 = 0xbf850002u, kSkip3 = 0xbf850003u;   // s_cbranch_scc1

struct Program {
    std::vector<uint32_t> words;
    uint32_t add(std::span<const uint32_t> more) {
        const auto pc = static_cast<uint32_t>(words.size());
        words.insert(words.end(), more.begin(), more.end());
        return pc;
    }
    uint32_t add(uint32_t word) { return add(std::span(&word, 1)); }
    bool reaches(uint32_t load, uint32_t read) const {
        std::vector<Rdna2Inst> program;
        rdna2_walk(words.data(), words.size(), program);
        return table_load_reaches_read(program, load, read, false);
    }
};

TEST(TableLoadReach, TheLoadMustBeTheLastWriterInFrontOfTheRead) {
    Program p;
    const uint32_t load = p.add(kLoad);
    p.add(kMask);   // another register
    const uint32_t read = p.add(kRead);
    p.add(kPatch);
    const uint32_t patched = p.add(kRead);
    p.add(kEnd);
    EXPECT_TRUE(p.reaches(load, read));
    EXPECT_FALSE(p.reaches(load, patched));
}

TEST(TableLoadReach, APathAroundTheLoadLeavesTheLaunchWords) {
    Program p;
    p.add(kSkip2);
    const uint32_t load = p.add(kLoad);
    const uint32_t read = p.add(kRead);
    p.add(kEnd);
    EXPECT_FALSE(p.reaches(load, read));
}

TEST(TableLoadReach, TwoArmsWithALoadEachChooseNoOneRecord) {
    Program p;
    p.add(kSkip3);
    const uint32_t first = p.add(kLoad);
    p.add(0xbf820002u);   // s_branch over the other arm
    const uint32_t second = p.add(kLoad);
    const uint32_t read = p.add(kRead);
    p.add(kEnd);
    EXPECT_FALSE(p.reaches(first, read));
    EXPECT_FALSE(p.reaches(second, read));
}

TEST(TableLoadReach, ALoopThatLoadsInEveryPassIsFine) {
    Program p;
    const uint32_t load = p.add(kLoad);
    const uint32_t read = p.add(kRead);
    p.add(0xbf84fffbu);   // s_cbranch_scc0 to the load
    const uint32_t behind = p.add(kRead);
    p.add(0xbf84fff8u);
    p.add(kEnd);
    EXPECT_TRUE(p.reaches(load, read));
    EXPECT_TRUE(p.reaches(load, behind));
}

TEST(TableLoadReach, ALaterPassMayBringOtherWords) {
    Program p;
    const uint32_t load = p.add(kLoad);
    const uint32_t read = p.add(kRead);
    p.add(kPatch);
    p.add(0xbf84fffcu);   // s_cbranch_scc0 to the read
    p.add(kEnd);
    EXPECT_FALSE(p.reaches(load, read));
}

TEST(TableLoadReach, AReadBehindTheEndUsesNoBuffer) {
    Program p;
    const uint32_t load = p.add(kEnd);
    EXPECT_TRUE(p.reaches(load, p.add(kRead)));
}

constexpr uint32_t kKeyed[] = {0xf4080101u, 0xfa000040u};   // s[4:7] = s_load_dwordx4 s[2:3] + 0x40

std::map<uint32_t, uint32_t> keys(const Program& p, uint32_t key = 0x40,
                                  uint32_t fetch_pc = UINT32_MAX) {
    std::vector<Rdna2Inst> program;
    rdna2_walk(p.words.data(), p.words.size(), program);
    ShaderResourceTable table;
    ShaderResource resource;
    resource.cls = ResourceClass::ConstantBuffer;
    resource.srt_offset = key;
    resource.fetch_pc = fetch_pc;
    table.resources.push_back(resource);
    return loaded_buffer_keys(program, table, false);
}

TEST(DescriptorSources, OneAnalysisAnswersForEveryRead) {
    Program p;
    const uint32_t load = p.add(kLoad);
    const uint32_t read = p.add(kRead);
    p.add(kPatch);
    const uint32_t patched = p.add(kRead);
    const uint32_t again = p.add(kLoad);
    const uint32_t second = p.add(kRead);
    p.add(kEnd);
    const uint32_t behind = p.add(kRead);
    std::vector<Rdna2Inst> program;
    rdna2_walk(p.words.data(), p.words.size(), program);
    const DescriptorSources sources(program, false);
    EXPECT_EQ(sources.load_of(read), load);
    EXPECT_EQ(sources.load_of(patched), std::nullopt);
    EXPECT_EQ(sources.load_of(second), again);
    EXPECT_EQ(sources.load_of(load), std::nullopt) << "no read";
    EXPECT_FALSE(sources.reached(behind));
}

TEST(LoadedBufferKeys, AReadInAnotherBlockKeepsTheKeyOfItsLoad) {
    Program p;
    p.add(kKeyed);
    p.add(kSkip2);
    const uint32_t read = p.add(kRead);
    const uint32_t behind = p.add(kRead);
    p.add(kEnd);
    EXPECT_EQ(keys(p), (std::map<uint32_t, uint32_t>{{read, 0x40}, {behind, 0x40}}));
    EXPECT_TRUE(keys(p, 0x50).empty()) << "no resource was published under this key";
    EXPECT_EQ(keys(p, 0x40, read), (std::map<uint32_t, uint32_t>{{behind, 0x40}}))
        << "a read with a resource of its own needs none";
}

TEST(LoadedBufferKeys, TheUpperHalfOfAWideLoadHasTheLoadsKey) {
    Program p;
    p.add(std::vector<uint32_t>{0xf40c0001u, 0xfa000040u});   // s[0:7] = s_load_dwordx8 s[2:3]
    p.add(kSkip2);
    const uint32_t read = p.add(kRead);   // reads s[4:7]
    p.add(kEnd);
    EXPECT_EQ(keys(p), (std::map<uint32_t, uint32_t>{{read, 0x40}}));
}

TEST(LoadedBufferKeys, OneOfTwoDescriptorsOfALoadHasTheKey) {
    Program p;
    p.add(std::vector<uint32_t>{0xf40c0001u, 0xfa000040u});   // s[0:7] = s_load_dwordx8 s[2:3]
    p.add(kSkip2);
    const uint32_t lower = p.add(std::vector<uint32_t>{0xe0302000u, 0x80000100u});   // s[0:3]
    const uint32_t upper = p.add(kRead);   // s[4:7]
    p.add(kEnd);
    EXPECT_EQ(keys(p), (std::map<uint32_t, uint32_t>{{lower, 0x40}}));
    EXPECT_EQ(keys(p, 0x40, lower), (std::map<uint32_t, uint32_t>{{upper, 0x40}}))
        << "the lower one has a resource of its own";
}

TEST(LoadedBufferKeys, AWordFromElsewhereLeavesNoKey) {
    Program p;
    p.add(kKeyed);
    p.add(0xbf850001u);   // s_cbranch_scc1 over the patch
    p.add(kPatch);
    p.add(kRead);
    p.add(kEnd);
    EXPECT_TRUE(keys(p).empty());

    Program launch;
    launch.add(kSkip2);
    launch.add(kKeyed);
    launch.add(kRead);
    launch.add(kEnd);
    EXPECT_TRUE(keys(launch).empty());

    Program selected;   // which record it is depends on vcc_lo
    selected.add(kLoad);
    selected.add(kRead);
    selected.add(kEnd);
    EXPECT_TRUE(keys(selected, 8).empty());
}
}   // namespace
}   // namespace prosper::gpu
