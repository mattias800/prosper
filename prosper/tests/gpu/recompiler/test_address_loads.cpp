// test_address_loads: which loads go by guest address. One too few is a refused program; one too many
// is a load of something that has no address, such as a table inside the program itself.
#include "gpu/recompiler/rdna2_address_loads.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <gtest/gtest.h>
#include <initializer_list>
#include <span>
#include <vector>

namespace prosper::gpu {
namespace {
constexpr uint32_t kPointer[] = {0xf4040080u, 0xfa000008u};   // s[2:3] = s_load_dwordx2 s[0:1], 8
constexpr uint32_t kMove[] = {0x80020402u};   // s2 += s4
constexpr uint32_t kProgramCounter[] = {0xbe821f00u};   // s[2:3] = s_getpc_b64
constexpr uint32_t kSpill[] = {0xd7610009u, 0x00010002u,   // v_writelane v9, s2, 0
                               0xd7610009u, 0x00010203u};   // v_writelane v9, s3, 1
constexpr uint32_t kClear[] = {0xbe820480u};   // s[2:3] = 0
constexpr uint32_t kCopy[] = {0x7e120202u};   // v9 = s2, in every lane
constexpr uint32_t kReloadCopy[] = {0x7e040509u,   // s2 = v_readfirstlane v9
                                    0xbe830380u};   // s3 = 0
constexpr uint32_t kReload[] = {0xd7600002u, 0x00010109u,   // s2 = v_readlane v9, 0
                                0xd7600003u, 0x00010309u};   // s3 = v_readlane v9, 1
constexpr uint32_t kLoad[] = {0xf4000181u, 0xfa000000u};   // s6 = s_load_dword s[2:3], 0
constexpr uint32_t kDescriptor[] = {0xf4080200u,
                                    0xfa000020u};   // s[8:11] = s_load_dwordx4 s[0:1], 32
constexpr uint32_t kRecords[] = {0xbe8a03c0u};   // s10 = 64
constexpr uint32_t kBufferLoad[] = {0xe0302000u, 0x80020100u};   // v1 = buffer_load_dword s[8:11]
constexpr uint32_t kUserLoad[] = {0xf4000180u, 0xfa000000u};   // s6 = s_load_dword s[0:1], 0

std::vector<AddressLoad> loads(std::initializer_list<std::span<const uint32_t>> parts) {
    std::vector<uint32_t> words;
    for (const auto part : parts) words.insert(words.end(), part.begin(), part.end());
    words.push_back(0xbf810000u);
    std::vector<Rdna2Inst> program;
    rdna2_walk(words.data(), words.size(), program);
    return address_loads(program);
}

TEST(AddressLoads, APointerThatTheProgramMoved) {
    const auto found = loads({kPointer, kMove, kLoad});
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found[0].pc, 3u);
    EXPECT_EQ(found[0].through, (std::set<uint32_t>{0}))
        << "the pointer has to be what memory holds, not a placeholder";
}

TEST(AddressLoads, APointerThatSpentTimeInALane) {
    const auto found = loads({kPointer, kMove, kSpill, kClear, kReload, kLoad});
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found[0].through, (std::set<uint32_t>{0}));
}

TEST(AddressLoads, APointerThatWasInAllLanes) {
    const auto found = loads({kPointer, kMove, kCopy, kClear, kReloadCopy, kLoad});
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found[0].through, (std::set<uint32_t>{0}));
}

TEST(AddressLoads, NotWhatTheFrontEndFindsByItself) {
    EXPECT_TRUE(loads({kUserLoad}).empty()) << "a pointer from the user registers";
}

TEST(AddressLoads, AStoreThroughADescriptorWithItsOwnRecordCount) {
    constexpr uint32_t kStore[] = {0xe0742000u, 0x80030200u};   // buffer_store_dwordx2 v2, s[12:15]
    constexpr uint32_t kMoved[] = {0xbe8c0408u, 0xbe8e030au, 0xbe8f030bu, 0xbe8e0380u};
    const auto found = loads({kDescriptor, kMoved, kStore});
    ASSERT_EQ(found.size(), 1u);
    EXPECT_FALSE(found[0].descriptor_key);
    EXPECT_EQ(found[0].through, (std::set<uint32_t>{0}));
}

TEST(AddressLoads, NotATableInsideTheProgram) {
    EXPECT_TRUE(loads({kProgramCounter, kMove, kLoad}).empty());
    EXPECT_TRUE(loads({kProgramCounter, kMove, kSpill, kClear, kReload, kLoad}).empty());
}

TEST(AddressLoads, ADescriptorIsKnownByItsLoadUntilAWordChanges) {
    const auto whole = loads({kDescriptor, kBufferLoad});
    ASSERT_EQ(whole.size(), 1u);
    EXPECT_EQ(whole[0].descriptor_key, 32u);
    // s[12:15] = s[8:11], one word and two words at a time, and back.
    constexpr uint32_t kThereAndBack[] = {0xbe8c0408u, 0xbe8e030au, 0xbe8f030bu, 0xbe88040cu,
                                          0xbe8a040eu};
    const auto copied = loads({kDescriptor, kThereAndBack, kBufferLoad});
    ASSERT_EQ(copied.size(), 1u);
    EXPECT_EQ(copied[0].descriptor_key, 32u);
    constexpr uint32_t kSwapped[] = {0xbe8c0308u, 0xbe880309u, 0xbe89030cu};   // words 0 and 1
    EXPECT_FALSE(loads({kDescriptor, kSwapped, kBufferLoad}).at(0).descriptor_key);
    const auto changed = loads({kDescriptor, kRecords, kBufferLoad});
    ASSERT_EQ(changed.size(), 1u);
    EXPECT_FALSE(changed[0].descriptor_key) << "no buffer of the table has this record count";
    EXPECT_EQ(changed[0].through, (std::set<uint32_t>{0}));
}
}   // namespace
}   // namespace prosper::gpu
