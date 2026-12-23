// test_ir_memory_writes -- which registers decide a memory write, and what the facts say of them.
// Encodings are llvm-mc gfx1030's.
#include "gpu/recompiler/ir/word_facts_fixture.hpp"

#include "gpu/recompiler/ir/analysis/memory_writes.hpp"

#include <gtest/gtest.h>

#include <utility>
#include <vector>

using namespace prosper::test::word_facts;
using prosper::test::cfg_streams::kEndpgm;

namespace {

constexpr Validity D = Validity::Defined, A = Validity::Arbitrary, H = Validity::Hard;
using Words = std::vector<uint32_t>;
using Regs = std::vector<WordId>;

struct Case {
    const char* name;
    Words words;
    Regs address, data;
};

Regs vgprs(int first, int count) {
    Regs out;
    for (int i = 0; i < count; ++i) out.push_back(vgpr_word(first + i));
    return out;
}

// The address starts at v1 and the data at v5.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization): runs before main, single-threaded
const std::vector<Case> kWrites = {
    {"buffer_store_dword offen", {0xE0701000u, 0x80000501u}, vgprs(1, 1), vgprs(5, 1)},
    {"buffer_store_dword idxen offen", {0xE0703000u, 0x80000501u}, vgprs(1, 2), vgprs(5, 1)},
    {"buffer_store_dword soffset s9", {0xE0700000u, 0x09000501u}, {scalar_word(9)}, vgprs(5, 1)},
    {"buffer_store_dwordx4", {0xE0781000u, 0x80000501u}, vgprs(1, 1), vgprs(5, 4)},
    {"buffer_atomic_add", {0xE0C81000u, 0x80000501u}, vgprs(1, 1), vgprs(5, 1)},
    {"image_store 2d", {0xF0200108u, 0x00000501u}, vgprs(1, 2), vgprs(5, 1)},
    {"image_store 2d xy", {0xF0200308u, 0x00000501u}, vgprs(1, 2), vgprs(5, 2)},
    {"image_store 2d xy d16", {0xF0200308u, 0x80000501u}, vgprs(1, 2), vgprs(5, 1)},
    {"image_store 2d a16", {0xF0200108u, 0x40000501u}, vgprs(1, 1), vgprs(5, 1)},
    {"image_store_mip 2d", {0xF0240108u, 0x00000501u}, vgprs(1, 3), vgprs(5, 1)},
    {"image_atomic_add 2d", {0xF0440108u, 0x00000501u}, vgprs(1, 2), vgprs(5, 1)},
    {"image_atomic_cmpswap 2d", {0xF0400308u, 0x00000501u}, vgprs(1, 2), vgprs(5, 2)},
    {"ds_write_b32", {0xD8340000u, 0x00000501u}, vgprs(1, 1), vgprs(5, 1)},
    {"ds_write2_b32", {0xD8380100u, 0x00060501u}, vgprs(1, 1), vgprs(5, 2)},
    {"ds_add_u32", {0xD8000000u, 0x00000501u}, vgprs(1, 1), vgprs(5, 1)},
    {"ds_append", {0xD8F80000u, 0x07000000u}, {kM0Word}, {}},
    {"global_store_dword v[1:2]", {0xDC708000u, 0x007D0501u}, vgprs(1, 2), vgprs(5, 1)},
    {"global_store_dword v1, s[4:5]",
     {0xDC708000u, 0x00040501u},
     {vgpr_word(1), scalar_word(4), scalar_word(5)},
     vgprs(5, 1)},
};

Regs of(const std::vector<MemoryWriteWord>& words, WriteInput role) {
    Regs out;
    for (const auto& w : words)
        if (w.role == role) out.push_back(w.word);
    return out;
}

TEST(IrMemoryWrites, EveryFormNamesItsAddressAndData) {
    for (const Case& c : kWrites) {
        SCOPED_TRACE(c.name);
        const auto p = analyze({c.words[0], c.words[1], kEndpgm}, {});
        const auto words = memory_write_words(p->ins[0]);
        EXPECT_EQ(of(words, WriteInput::Address), c.address);
        EXPECT_EQ(of(words, WriteInput::Data), c.data);
    }
}

TEST(IrMemoryWrites, AReadIsNotAWrite) {
    const std::pair<const char*, Words> reads[] = {
        {"buffer_load_dword", {0xE0301000u, 0x80000501u}},
        {"image_load", {0xF0000108u, 0x00000501u}},
        {"ds_read_b32", {0xD8D80000u, 0x05000001u}},
        {"v_mov_b32", {v_mov(5, v(1)), kEndpgm}},
    };
    for (const auto& [name, words] : reads) {
        SCOPED_TRACE(name);
        const auto p = analyze({words[0], words[1], kEndpgm}, {});
        EXPECT_TRUE(memory_write_words(p->ins[0]).empty());
        EXPECT_TRUE(memory_write_inputs(p->cfg, p->ins, *p->facts).empty());
    }
}

// The question a refusal has to ask: one word that is not Defined shows in its own row and in no
// other, whichever form writes it.
TEST(IrMemoryWrites, AHardWordBehindAWriteIsSeen) {
    for (const Case& c : kWrites) {
        SCOPED_TRACE(c.name);
        Entry good;
        for (const Regs& regs : {c.address, c.data})
            for (WordId word : regs) good[word] = D;
        Regs all = c.address;
        all.insert(all.end(), c.data.begin(), c.data.end());
        for (const Validity bad : {A, H})
            for (WordId word : all) {
                Entry entry = good;
                entry[word] = bad;
                const auto p = analyze({c.words[0], c.words[1], kEndpgm}, entry);
                const auto inputs = memory_write_inputs(p->cfg, p->ins, *p->facts);
                ASSERT_EQ(inputs.size(), all.size() + 1);
                for (const auto& in : inputs)
                    EXPECT_EQ(in.validity, in.word == word ? bad : D) << in.word;
            }
    }
}

TEST(IrMemoryWrites, TheLanesAreAnInputToo) {
    const Entry entry = {{0, A}, {1, A}, {vgpr_word(1), D}, {vgpr_word(5), D}};
    const auto p = analyze({s_and_saveexec(8, 0), 0xD8340000u, 0x00000501u, kEndpgm}, entry);
    const auto inputs = memory_write_inputs(p->cfg, p->ins, *p->facts);
    ASSERT_EQ(inputs.size(), 3u);
    EXPECT_EQ(inputs[0].role, WriteInput::Lanes);
    EXPECT_EQ(inputs[0].validity, A);
    EXPECT_EQ(inputs[1].validity, D);
    EXPECT_EQ(inputs[2].validity, D);
}

TEST(IrMemoryWrites, AWordIsJudgedInTheLanesThatWrite) {
    const Entry entry = {{0, D}, {1, D}, {vgpr_word(1), D}};
    const Words store = {0xD8340000u, 0x00000501u};
    const auto data = [&](const Words& words) {
        const auto p = analyze(words, entry);
        const auto inputs = memory_write_inputs(p->cfg, p->ins, *p->facts);
        return inputs.at(2).validity;
    };
    const uint32_t narrow = s_and_saveexec(8, 0), write = v_mov(5, v(1));
    EXPECT_EQ(data({narrow, write, store[0], store[1], kEndpgm}), D);
    EXPECT_EQ(data({narrow, write, s_mov64(kExec, 8), store[0], store[1], kEndpgm}), H);
}

}   // namespace
