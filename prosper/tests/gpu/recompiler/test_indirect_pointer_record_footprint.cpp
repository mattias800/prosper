// A pointer each record of a structured buffer holds, dereferenced by GLOBAL loads of one to four
// dwords (Little Nightmares 2, cs 0x417e81f00: the bounds of the instances of a ray-tracing
// scene). The proof must name every byte a lane can ask for, or refuse.
#include "fixtures/compute_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_pointer_analysis.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

using namespace prosper::gpu;

namespace {
constexpr uint32_t kStride = 24, kPointerOffset = 8, kRecords = 5, kPointeeWords = 8;
constexpr uint32_t kLanes = 64;
constexpr uint32_t kUntouched = 7;   // what the program leaves in a lane that loads nothing
constexpr uint32_t kLoadPc = 0, kStorePc = 14;

using Program = std::vector<uint32_t>;
Program program() {
    return {
        0xe0342008u, 0x80010200u,   //  0 buffer_load_dwordx2 v[2:3], v0, s[4:7], 0 idxen offset:8
        0xbf800000u,   //  2 s_nop: room for one instruction before the guard
        0x7e080287u, 0x7e0a0287u, 0x7e0c0287u, 0x7e0e0287u,   //  3 v4..v7 = 7
        0x7dea0480u,   //  7 v_cmpx_ne_u64 0, v[2:3]
        0xbf800000u,   //  8 s_nop: and one after it
        0xdc3c8010u, 0x047d0002u,   //  9 global_load_dwordx3 v[4:6], v[2:3], off offset:16
        0xdc308004u, 0x077d0002u,   // 11 global_load_dword v7, v[2:3], off offset:4
        0xbefe04c1u,   // 13 exec = -1
        0xe0782000u, 0x80000400u,   // 14 buffer_store_dwordx4 v[4:7], v0, s[0:3], 0 idxen
        0xbf810000u,   // 16
    };
}

struct Scene {
    std::array<std::array<uint32_t, kPointeeWords>, 3> pointees{};
    uint32_t record_count;
    std::vector<uint32_t> heap;   // pointees of a scene with many records
    std::vector<uint32_t> records, output;
    ShaderResourceTable table;
    ComputeShaderConfig config;

    explicit Scene(uint32_t count = kRecords)
        : record_count(count), records(size_t{count} * kStride / 4),
          output(size_t{count} * 4, 0xdeadbeefu) {
        for (uint32_t p = 0; p < pointees.size(); ++p)
            for (uint32_t w = 0; w < kPointeeWords; ++w) pointees[p][w] = 100 * (p + 1) + w;
        // Two records share a pointee, one is null, and one points where nothing is mapped. The
        // records beyond the first five are null.
        point(0, reinterpret_cast<uint64_t>(pointees[1].data()));
        point(1, 0);
        point(2, reinterpret_cast<uint64_t>(pointees[0].data()));
        point(3, 0x0000123400000000ull);
        point(4, reinterpret_cast<uint64_t>(pointees[1].data()));
        add(kLoadPc, records, kStride);
        add(kStorePc, output, 16);
        config.user_sgprs.resize(8);
        config.local_x = 64;
        config.threads_x = std::min(count, kLanes);   // v0 numbers the lanes of one group
        config.threads_y = config.threads_z = 1;
        config.exact_thread_extent = true;
        config.wave_size = 64;
    }
    void point(uint32_t record, uint64_t address, uint32_t offset = kPointerOffset) {
        std::memcpy(reinterpret_cast<uint8_t*>(records.data()) + size_t{record} * kStride + offset,
                    &address, sizeof(address));
    }
    // Lanes for records that the buffer does not have.
    void run_all_lanes() {
        config.threads_x = kLanes;
        output.assign(size_t{kLanes} * 4, 0xdeadbeefu);
        table.resources.pop_back();
        add(kStorePc, output, 16);
    }
    // Give every record of the scene a pointee of its own, in no order, with a gap after each: one
    // carrier interval per record. Record r reads word w of its pointee as 16 * slot(r) + w.
    void scatter(uint32_t count) {
        heap.resize(size_t{16} * record_count);
        for (uint32_t w = 0; w < heap.size(); ++w) heap[w] = w;
        for (uint32_t r = 0; r < record_count; ++r)
            point(r, r < count ? reinterpret_cast<uint64_t>(&heap[size_t{16} * slot(r)]) : 0);
    }
    uint32_t slot(uint32_t record) const { return record * 7u % record_count; }
    bool discover(const Program& code) {
        const bool found =
            discover_rdna2_indirect_pointer_relocations(code.data(), code.size(), config, table);
        assign_convention_bindings(table, 2);
        return found;
    }
    uint32_t intervals() const {
        return table.resources[0].indirect_pointer_relocation.segment_count;
    }
    std::vector<uint32_t> execute(const std::vector<uint32_t>& module) {
        const ShaderResource& source = table.resources[0];
        std::vector<uint32_t> carrier(source.host_data_size / 4);
        std::memcpy(carrier.data(), source.host_data, carrier.size() * 4);
        std::vector<uint32_t> stored;
        const std::vector<float> unused(kLanes);
        EXPECT_FALSE(
            prosper::test::run_compute(module, unused, kLanes, 0, carrier, output, &stored).empty())
            << "no Vulkan device executed the program";
        stored.resize(size_t{config.threads_x} * 4);
        return stored;
    }
    void add(uint32_t pc, std::vector<uint32_t>& words, uint32_t stride) {
        ShaderResource r;
        r.cls = ResourceClass::ConstantBuffer;
        r.format = DataFormat::Uint32;
        r.num_components = 1;
        r.gpu_addr = reinterpret_cast<uint64_t>(words.data());
        r.size = static_cast<uint32_t>(words.size() * 4);
        r.stride = stride;
        r.fetch_pc = pc;
        r.host_data = reinterpret_cast<uint8_t*>(words.data());
        r.host_data_size = r.size;
        table.resources.push_back(r);
    }
    bool analyze(const Program& code, IndirectPointerRelocationProof& proof) const {
        return analyze_rdna2_record_pointer_footprint(code.data(), code.size(), config, table,
                                                      proof);
    }
    bool admits(const Program& code) const {
        IndirectPointerRelocationProof proof;
        return analyze(code, proof);
    }
};

// `words` in place of the instructions at `pc`.
Program with(uint32_t pc, const std::vector<uint32_t>& words) {
    Program code = program();
    std::copy(words.begin(), words.end(), code.begin() + pc);
    return code;
}
}   // namespace

TEST(RecordPointerFootprint, NamesEveryByteALaneCanAskFor) {
    const Scene scene;
    IndirectPointerRelocationProof proof;
    ASSERT_TRUE(scene.analyze(program(), proof));
    EXPECT_EQ(proof.source_fetch_pc, kLoadPc);
    EXPECT_EQ(proof.pointer_byte_offset, kPointerOffset);
    EXPECT_EQ(proof.max_footprint_bytes, 16u + 12u);
    ASSERT_EQ(proof.accesses.size(), 2u);
    EXPECT_EQ(proof.accesses[0].components, 3u);
    EXPECT_EQ(proof.accesses[1].components, 1u);
    ASSERT_EQ(proof.records.size(), kRecords);
    std::vector<uint32_t> bytes;
    bytes.reserve(proof.records.size());
    for (const auto& record : proof.records) bytes.push_back(record.byte_count);
    EXPECT_EQ(bytes, (std::vector<uint32_t>{28, 0, 28, 0, 28}));
}

TEST(RecordPointerFootprint, EachLaneLoadsWhatItsRecordPointsAt) {
    Scene scene;
    const Program code = program();
    ASSERT_TRUE(scene.discover(code));
    const auto module = recompile_compute(code.data(), code.size(), &scene.table, scene.config);
    ASSERT_FALSE(module.empty());
    const std::vector<uint32_t> output = scene.execute(module);
    constexpr uint32_t u = kUntouched;
    EXPECT_EQ(output,
              (std::vector<uint32_t>{204, 205, 206, 201, u,   u,   u,   u,  104, 105, 106, 101,   //
                                     0,   0,   0,   0,   204, 205, 206, 201}));
}

TEST(RecordPointerFootprint, EachOfManyRecordsFindsItsOwnInterval) {
    // 99 is not a power of two; the smaller numbers leave the other records null.
    for (const uint32_t active : {99u, 37u, 1u}) {
        SCOPED_TRACE(active);
        Scene scene(99);
        scene.scatter(active);
        const Program code = program();
        ASSERT_TRUE(scene.discover(code));
        ASSERT_EQ(scene.intervals(), active);
        const auto module = recompile_compute(code.data(), code.size(), &scene.table, scene.config);
        ASSERT_FALSE(module.empty());
        std::vector<uint32_t> expected;
        for (uint32_t r = 0; r < kLanes; ++r)
            for (const uint32_t word : {4u, 5u, 6u, 1u})
                expected.push_back(r < active ? 16 * scene.slot(r) + word : kUntouched);
        EXPECT_EQ(scene.execute(module), expected);
    }
}

// Behind the records in the same binding lie the carrier's directories, which hold guest pointers.
// On the console a load past the last record returns 0, so none of them may reach the program.
TEST(RecordPointerFootprint, ALoadPastTheLastRecordReadsZero) {
    for (const uint32_t offset : {0u, 8u, 16u}) {
        SCOPED_TRACE(offset);
        Scene scene;
        std::ranges::fill(scene.records, 0u);
        for (uint32_t r = 0; r < kRecords; ++r)
            scene.point(r, reinterpret_cast<uint64_t>(scene.pointees[r % 3].data()), offset);
        scene.run_all_lanes();
        Program code = program();
        code[0] = 0xe0342000u | offset;
        ASSERT_TRUE(scene.discover(code));
        const auto module = recompile_compute(code.data(), code.size(), &scene.table, scene.config);
        ASSERT_FALSE(module.empty());
        std::vector<uint32_t> expected;
        for (uint32_t lane = 0; lane < kLanes; ++lane)
            for (const uint32_t word : {4u, 5u, 6u, 1u})
                expected.push_back(lane < kRecords ? 100 * (lane % 3 + 1) + word : kUntouched);
        EXPECT_EQ(scene.execute(module), expected);
    }
}

// The guest moves its pointers every frame. A module that depended on how many intervals they form
// would be compiled again each time, and one block per interval made it grow with the scene.
TEST(RecordPointerFootprint, TheModuleDoesNotDependOnTheNumberOfIntervals) {
    const Program code = program();
    const auto compile = [&](uint32_t records, uint32_t active) {
        Scene scene(records);
        scene.scatter(active);
        EXPECT_TRUE(scene.discover(code));
        EXPECT_EQ(scene.intervals(), active);
        return recompile_compute_shader_cached(code.data(), code.size(), &scene.table,
                                               scene.config);
    };
    clear_shader_recompile_cache();
    const auto module = compile(1024, 1000);
    ASSERT_FALSE(module.empty());
    EXPECT_EQ(compile(1024, 3), module);
    EXPECT_EQ(shader_recompile_cache_stats().misses, 1u) << "the second table was a cache hit";
    const size_t small = compile(64, 64).size();
    EXPECT_GT(small, 0u);
    EXPECT_LT(compile(16384, 16384).size(), 2 * small) << "256 times the records";
}

#ifndef _WIN32
TEST(RecordPointerFootprint, APartlyMappedRecordReadsZeroAndIsReported) {
    // One mapped page, one that is not, and one that is. The intervals at the end of the first and
    // at the start of the last lie next to each other in the carrier.
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    auto* pages = static_cast<uint8_t*>(
        mmap(nullptr, 3 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(static_cast<void*>(pages), MAP_FAILED);
    std::memset(pages, 0xff, 3 * page);
    ASSERT_EQ(mprotect(pages + page, page, PROT_NONE), 0);
    const auto end = reinterpret_cast<uint64_t>(pages + page);
    Scene scene;
    scene.point(0, end - 32);
    scene.point(1, end - 8);
    scene.point(2, end + page);
    scene.point(3, end);
    const Program code = program();
    testing::internal::CaptureStderr();
    ASSERT_TRUE(scene.discover(code));
    const std::string log = testing::internal::GetCapturedStderr();
    EXPECT_NE(log.find("record load at pc=0 has 1 record(s) whose 28 bytes"), std::string::npos)
        << "record 3 is wholly unmapped, where the console has no bytes either: " << log;
    const auto module = recompile_compute(code.data(), code.size(), &scene.table, scene.config);
    ASSERT_FALSE(module.empty());
    const auto stored = scene.execute(module);
    munmap(pages, 3 * page);
    const std::vector<uint32_t> read(4, 0xffffffffu), nothing(4, 0u);
    const auto of = [&](uint32_t r) {
        const auto first = stored.begin() + ptrdiff_t{r} * 4;
        return std::vector<uint32_t>(first, first + 4);
    };
    EXPECT_EQ(of(0), read);
    EXPECT_EQ(of(1), nothing) << "not the bytes of the next interval";
    EXPECT_EQ(of(2), read);
    EXPECT_EQ(of(3), nothing);
}
#endif

TEST(RecordPointerFootprint, RefusesAnAddressThatIsNotTheRecordPointer) {
    const Scene scene;
    ASSERT_TRUE(scene.admits(program()));
    EXPECT_FALSE(scene.admits(with(8, {0x7e060287u}))) << "v3 = 7 before the loads";
    EXPECT_FALSE(scene.admits(with(8, {0x7e028500u}))) << "v_movreld_b32 may write v3";
    EXPECT_FALSE(scene.admits(with(11, {0xdc308004u, 0x077d0004u}))) << "a load through v[4:5]";
    EXPECT_FALSE(scene.admits(with(11, {0xdc308004u, 0x07020002u}))) << "s[2:3] + v2";
    EXPECT_FALSE(scene.admits(with(11, {0xdc308ffcu, 0x077d0002u}))) << "a negative offset";
}

// The real program loads other fields of the record into the same registers after its last use.
TEST(RecordPointerFootprint, ALaterLoadMayReuseThePointerRegisters) {
    Program code = program();
    code.insert(code.end() - 1, {0xe0342010u, 0x80010200u});   // v[2:3] = the field at offset 16
    Scene scene;
    scene.table.resources.push_back(scene.table.resources[0]);
    scene.table.resources.back().fetch_pc = kStorePc + 2;
    IndirectPointerRelocationProof proof;
    ASSERT_TRUE(scene.analyze(code, proof));
    EXPECT_EQ(proof.source_fetch_pc, kLoadPc);
    // Before the loads, it would be the pointer.
    code = program();
    code.insert(code.begin() + 9, {0xe0342010u, 0x80010200u});
    scene.table.resources[1].fetch_pc = kStorePc + 2;
    scene.table.resources[2].fetch_pc = 9;
    ASSERT_TRUE(scene.analyze(code, proof));
    EXPECT_EQ(proof.source_fetch_pc, 9u);
    EXPECT_EQ(proof.pointer_byte_offset, 16u);
}

TEST(RecordPointerFootprint, RefusesALaneTheRecordLoadDidNotServe) {
    const Scene scene;
    // v_cmpx_gt_u32 2, v0 ahead of the record load, which moves one dword down.
    Program narrowed = program();
    std::rotate(narrowed.begin(), narrowed.begin() + 2, narrowed.begin() + 3);
    narrowed[0] = 0x7da80082u;
    Scene moved;
    moved.table.resources[0].fetch_pc = 1;
    EXPECT_TRUE(moved.admits(narrowed)) << "every later lane is one of the two";
    narrowed[8] = 0xbefe04c1u;   // exec = -1: lanes 2.. load through a v[2:3] nothing wrote
    EXPECT_FALSE(moved.admits(narrowed));
    EXPECT_TRUE(scene.admits(program()));
}

TEST(RecordPointerFootprint, RefusesARecordLoadWithAnotherAddress) {
    const Scene scene;
    EXPECT_FALSE(scene.admits(with(0, {0xe0346008u, 0x80010200u}))) << "glc";
    EXPECT_FALSE(scene.admits(with(0, {0xe0342008u, 0x09010200u}))) << "soffset s9";
    EXPECT_FALSE(scene.admits(with(0, {0xe0343008u, 0x80010200u}))) << "offen";
}

TEST(RecordPointerFootprint, RefusesWhatTheDispatchItselfWrites) {
    const Scene scene;
    EXPECT_FALSE(scene.admits(with(11, {0xdc708004u, 0x007d0702u}))) << "a GLOBAL store";
    Scene unknown;
    unknown.table.resources.pop_back();
    EXPECT_FALSE(unknown.admits(program())) << "a store to a buffer nobody described";
    Scene sizeless;
    sizeless.table.resources[1].size = 0;
    EXPECT_FALSE(sizeless.admits(program())) << "a store to a target of unknown size";
    for (const bool pointee : {false, true}) {
        SCOPED_TRACE(pointee);
        Scene aliased;
        const auto* words = pointee ? aliased.pointees[0].data() + 6 : aliased.records.data();
        aliased.table.resources[1].gpu_addr = reinterpret_cast<uint64_t>(words);
        aliased.table.resources[1].size = 16;
        EXPECT_FALSE(aliased.admits(program()));
    }
}
