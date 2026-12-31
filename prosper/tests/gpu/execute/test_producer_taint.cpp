// Which guest bytes a failed dispatch may have left stale (producer_taint.hpp).
#include "gpu/execute/producer_taint.hpp"

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kEnd = 0xbf810000u;
// buffer_store_dword v1, s[0:3], 0
const std::vector<uint32_t>& store_program() {
    static const std::vector<uint32_t> words{0xe0700000u, 0x80000100u, kEnd};
    return words;
}

std::vector<Rdna2Inst> decode(const std::vector<uint32_t>& words) {
    std::vector<Rdna2Inst> decoded;
    rdna2_walk(words.data(), words.size(), decoded);
    return decoded;
}

SrtUse buffer_use(uint32_t pc, uint32_t base, uint32_t bytes) {
    SrtUse use;
    use.kind = 1;
    use.use_pc = pc;
    use.v4 = {base, 0u, bytes, 0u};
    return use;
}

TEST(ProducerTaint, ARefusedProgramsStoresNameWhatItMayHaveWritten) {
    const auto decoded = decode(store_program());
    ASSERT_EQ(decoded.size(), 2u);
    const auto known = possible_dispatch_writes(decoded, {buffer_use(0, 0x10000u, 0x100u)});
    EXPECT_TRUE(known.complete);
    ProducerTaint taint;
    EXPECT_FALSE(taint.may_be_stale(0x10000u, 12u));
    taint.failed(known, {0x7700u});
    EXPECT_EQ(taint.stale_origin(0x10000u, 4u), TaintOrigin{0x7700u});
    EXPECT_TRUE(taint.may_be_stale(0x100f8u, 12u)) << "the last eight bytes are the buffer's";
    EXPECT_FALSE(taint.may_be_stale(0x10100u, 12u));
    EXPECT_FALSE(taint.may_be_stale(0xfff4u, 12u));
}

TEST(ProducerTaint, AStoreWithoutADescriptorMayHaveWrittenAnything) {
    const auto unknown =
        possible_dispatch_writes(decode(store_program()), {buffer_use(1, 0x10000u, 0x100u)});
    EXPECT_FALSE(unknown.complete);
    ProducerTaint taint;
    taint.failed(unknown, {});
    EXPECT_TRUE(taint.may_be_stale(0x7000000u, 12u));
}

TEST(ProducerTaint, AStorePastTheDecodedEndIsNotOverlooked) {
    // s_cbranch_scc0 to an instruction behind the program's first end
    EXPECT_FALSE(
        possible_dispatch_writes(decode({0xbf840001u, kEnd, 0xe0700000u, 0x80000100u, kEnd}), {})
            .complete);
    EXPECT_TRUE(possible_dispatch_writes(decode({0xbf840000u, kEnd}), {}).complete);
}

ShaderResource buffer(uint64_t base, uint32_t bytes) {
    ShaderResource resource;
    resource.cls = ResourceClass::ConstantBuffer;
    resource.gpu_addr = base;
    resource.size = bytes;
    return resource;
}

TEST(ProducerTaint, StalenessFollowsTheReaders) {
    ProducerTaint taint;
    taint.failed_range(0x10000u, 0x100u);

    ShaderResourceTable unrelated;
    unrelated.resources = {buffer(0x20000u, 0x100u), buffer(0x30000u, 0x100u)};
    taint.executed(&unrelated, {});
    EXPECT_FALSE(taint.may_be_stale(0x30000u, 12u));

    ShaderResourceTable reader;
    reader.resources = {buffer(0x10080u, 0x10u), buffer(0x40000u, 0x100u)};
    taint.executed(&reader, {});
    EXPECT_TRUE(taint.may_be_stale(0x40000u, 12u));

    taint.copied(0x40000u, 0x50000u, 0x20u, false, false);
    EXPECT_TRUE(taint.may_be_stale(0x50010u, 12u));
    taint.copied(0x60000u, 0x70000u, 0x20u, false, false);
    EXPECT_FALSE(taint.may_be_stale(0x70000u, 12u));
}

TEST(ProducerTaint, ACopyOfGuestBytesIsStillARead) {
    std::array<uint8_t, 16> bytes{};
    ShaderResource snapshot = buffer(0x10080u, 0x10u);
    snapshot.host_data = bytes.data();
    snapshot.host_data_size = bytes.size();
    ShaderResourceTable reader;
    reader.resources = {snapshot, buffer(0x40000u, 0x100u)};
    ProducerTaint taint;
    taint.failed_range(0x10000u, 0x100u);
    taint.executed(&reader, {});
    EXPECT_TRUE(taint.may_be_stale(0x40000u, 12u));
}

TEST(ProducerTaint, WhatTheDescriptorFoldReadCountsToo) {
    ShaderResourceTable reader;
    reader.resources = {buffer(0x40000u, 0x100u)};
    GuestReadLog log;
    GuestReadLog::note(0x10010u, 16u);
    ProducerTaint taint;
    taint.failed_range(0x10000u, 0x100u);
    taint.executed(&reader, {});
    EXPECT_FALSE(taint.may_be_stale(0x40000u, 12u));
    taint.executed(&reader, log.ranges);
    EXPECT_TRUE(taint.may_be_stale(0x40000u, 12u));
}

TEST(ProducerTaint, ABufferOfPointersMayLeadToAnyStaleRange) {
    ShaderResource pointers = buffer(0x20000u, 0x100u);
    ShaderResourceTable reader;
    reader.resources = {pointers, buffer(0x40000u, 0x100u)};
    ProducerTaint taint;
    taint.failed_range(0x10000u, 0x100u);
    taint.executed(&reader, {});
    EXPECT_FALSE(taint.may_be_stale(0x40000u, 12u));
    reader.resources[0].indirect_pointer_relocation.proof_schema = 1u;
    taint.executed(&reader, {});
    EXPECT_TRUE(taint.may_be_stale(0x40000u, 12u));
}

// The guest memory table (ADR 0042) is every address, and none of it is an output.
TEST(ProducerTaint, AProgramThatLoadsByAddressMayMeetAnyStaleRange) {
    ShaderResource memory = buffer(0x10000u, 0x100u);
    memory.guest_table = 2u;
    ShaderResourceTable reader;
    reader.resources = {memory, buffer(0x40000u, 0x100u)};
    ProducerTaint taint;
    taint.executed(&reader, {});
    EXPECT_FALSE(taint.may_be_stale(0x40000u, 12u));
    taint.failed_range(0x70000u, 0x100u);
    taint.executed(&reader, {});
    EXPECT_TRUE(taint.may_be_stale(0x40000u, 12u));
    EXPECT_FALSE(taint.may_be_stale(0x10000u, 12u));
}

// What such a program did not store may be anywhere.
TEST(ProducerTaint, AFailedProgramThatStoresByAddressLeavesAllMemoryInDoubt) {
    ShaderResourceTable writer;
    writer.resources = {buffer(0x40000u, 0x100u)};
    EXPECT_TRUE(possible_dispatch_writes(writer).complete);
    writer.stores_by_address = true;
    ProducerTaint taint;
    taint.failed(possible_dispatch_writes(writer), {0x1234u});
    EXPECT_TRUE(taint.may_be_stale(0x900000u, 12u));
}

// The same direct memory mapped twice: a failed write through one mapping, a reader through the other.
TEST(ProducerTaint, StalenessFollowsAnotherMappingOfTheSameMemory) {
    const auto hle = [](const char* name) { return prosper::Hle::lookup(prosper::nid_hash(name)); };
    prosper::register_builtin_hle();
    const auto allocate = hle("sceKernelAllocateDirectMemory");
    const auto map = hle("sceKernelMapDirectMemory");
    const auto unmap = hle("sceKernelMunmap");
    const auto release = hle("sceKernelReleaseDirectMemory");
    ASSERT_TRUE(allocate && map && unmap && release);
    constexpr uint64_t kPage = 0x10000u;
    uint64_t physical = 0, first = 0, second = 0;
    ASSERT_EQ(allocate(0, 0x200000000ull, kPage, kPage, 0, reinterpret_cast<uint64_t>(&physical)),
              0u);
    ASSERT_EQ(map(reinterpret_cast<uint64_t>(&first), kPage, 3, 0, physical, kPage), 0u);
    ASSERT_EQ(map(reinterpret_cast<uint64_t>(&second), kPage, 3, 0, physical, kPage), 0u);
    ProducerTaint read, copied;
    for (ProducerTaint* taint : {&read, &copied}) taint->failed_range(first, 0x100u);
    ShaderResourceTable reader;
    reader.resources = {buffer(second + 0x80u, 0x10u), buffer(0x40000u, 0x100u)};
    read.executed(&reader, {});
    EXPECT_TRUE(read.may_be_stale(0x40000u, 12u));
    copied.copied(second, 0x50000u, 0x20u, false, false);
    EXPECT_TRUE(copied.may_be_stale(0x50000u, 12u));
    EXPECT_FALSE(copied.may_be_stale(second + 0x1000u, 12u));
    unmap(first, kPage, 0, 0, 0, 0);
    unmap(second, kPage, 0, 0, 0, 0);
    release(physical, kPage, 0, 0, 0, 0);
}

TEST(ProducerTaint, RangesThatMeetBecomeOne) {
    ProducerTaint taint;
    taint.failed_range(0x3000u, 0x1000u);
    taint.failed_range(0x1000u, 0x1000u);
    EXPECT_FALSE(taint.may_be_stale(0x2000u, 0x1000u));
    taint.failed_range(0x2000u, 0x1000u);
    EXPECT_TRUE(taint.may_be_stale(0x2000u, 4u));
    taint.failed_range(0x0800u, 0x4000u);
    EXPECT_TRUE(taint.may_be_stale(0x47fcu, 4u));
    EXPECT_FALSE(taint.may_be_stale(0x4800u, 4u));
}
}   // namespace
