// A buffer that grows in a reserved address range (shared/compute/mapped_buffer_run.hpp): the dispatch
// runs on the pages that are mapped, reads zero past them, and drops what it stores there.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <span>
#include <utility>

using namespace prosper::gpu;
using prosper::Hle;
using prosper::HleFn;
using prosper::nid_hash;
namespace live = prosper::frontend;

namespace {
constexpr uint64_t kReserved = 0x2000000, kPages = 0x10000;
constexpr uint32_t kStride = 16;
using Words = std::array<uint32_t, 4>;

// v4 = s4; v5 = s5; element v4 of the buffer in s[0:3] goes to element v5 of the one in s[8:11].
constexpr uint32_t kCopyElement[] = {0x7e080204u, 0x7e0a0205u, 0xe00c2000u, 0x80000004u,
                                     0xbf8c3f70u, 0xe01c2000u, 0x80020005u, 0xbf810000u};
// The same with scalar loads: s4 is the byte offset, and s[12:15] go to element s5.
constexpr uint32_t kCopyScalars[] = {0xf4280300u, 0x08000000u, 0xbf8c0000u, 0x7e00020cu, 0x7e02020du,
                                     0x7e04020eu, 0x7e06020fu, 0x7e0a0205u, 0xe01c2000u, 0x80020005u,
                                     0xbf810000u};

ShaderResource buffer(uint32_t binding, uint32_t sgpr, uint64_t guest) {
    ShaderResource r{};
    r.cls = ResourceClass::ConstantBuffer;
    r.format = DataFormat::Uint32;
    r.num_components = 4;
    r.binding = binding;
    r.sgpr_base = sgpr;
    r.stride = kStride;
    r.gpu_addr = guest;
    r.size = static_cast<uint32_t>(kReserved);
    return r;
}

class GrowableBuffers : public testing::Test {
protected:
    void SetUp() override {
        prosper::register_builtin_hle();
        ASSERT_TRUE(reserve(from) && reserve(to));
        ASSERT_TRUE(map(from) && map(to));
        live::execute_live_compute_items({});
        ASSERT_TRUE(live::live_compute_storage_image_device().initialized);
    }
    void TearDown() override {
        const HleFn unmap = Hle::lookup(nid_hash("sceKernelMunmap"));
        if (from) unmap(from, kReserved, 0, 0, 0, 0);
        if (to) unmap(to, kReserved, 0, 0, 0, 0);
    }
    static bool reserve(uint64_t& base) {
        const HleFn call = Hle::lookup(nid_hash("sceKernelReserveVirtualRange"));
        return call && call(reinterpret_cast<uintptr_t>(&base), kReserved, 0, 0x200000, 0, 0) == 0;
    }
    static bool map(uint64_t at) {
        const HleFn call = Hle::lookup(nid_hash("sceKernelMapNamedFlexibleMemory"));
        constexpr uint64_t kFixed = 0x10, kReadWrite = 3;
        uint64_t got = at;
        return call &&
               call(reinterpret_cast<uintptr_t>(&got), kPages, kReadWrite, kFixed,
                    reinterpret_cast<uintptr_t>("grown"), 0) == 0 &&
               got == at;
    }
    static void put(uint64_t base, uint32_t element, const Words& words) {
        std::memcpy(reinterpret_cast<void*>(base + uint64_t{element} * kStride), words.data(),
                    sizeof words);
    }
    static Words get(uint64_t base, uint32_t element) {
        Words words{};
        std::memcpy(words.data(), reinterpret_cast<const void*>(base + uint64_t{element} * kStride),
                    sizeof words);
        return words;
    }
    bool copy_scalars(uint32_t source, uint32_t target) const {
        ShaderResource scalars = buffer(0, 0, from);
        scalars.scalar_buffer_dword_count = scalars.size / sizeof(uint32_t);
        return run(kCopyScalars, scalars, source * kStride, target);
    }
    bool copy(uint32_t source, uint32_t target) const {
        return run(kCopyElement, buffer(0, 0, from), source, target);
    }
    bool run(std::span<const uint32_t> program, const ShaderResource& read, uint32_t source,
             uint32_t target) const {
        ShaderResourceTable table;
        table.resources = {read, buffer(1, 8, to)};
        ComputeShaderConfig config;
        config.local_x = 1;
        config.user_sgprs.resize(16);
        config.user_sgprs[4] = source;
        config.user_sgprs[5] = target;
        ComputeItem item;
        item.spirv = recompile_compute(program.data(), program.size(), &table, config);
        item.user_sgprs = config.user_sgprs;
        item.code_addr = 0x6404;
        item.resources = std::make_shared<ShaderResourceTable>(table);
        item.launch.threads_x = item.launch.threads_y = item.launch.threads_z = 1;
        item.launch.local_x = item.launch.local_y = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        return !item.spirv.empty() && live::execute_live_compute_items({item});
    }
    uint64_t from = 0, to = 0;
};

constexpr uint32_t kLast = kPages / kStride - 1;
constexpr Words kHere{11, 22, 33, 44}, kOld{5, 6, 7, 8}, kZero{};
}   // namespace

TEST_F(GrowableBuffers, TheMappedPagesAreTheBuffer) {
    put(from, kLast, kHere);
    put(to, kLast, kOld);
    ASSERT_TRUE(copy(kLast, kLast));
    EXPECT_EQ(get(to, kLast), kHere);

    ASSERT_TRUE(copy(kLast + 1, kLast));   // nothing is mapped there
    EXPECT_EQ(get(to, kLast), kZero);

    put(to, kLast, kOld);
    ASSERT_TRUE(copy(kLast, kLast + 1));
    EXPECT_EQ(get(to, kLast), kOld);
}

TEST_F(GrowableBuffers, ANewPageBelongsToItAtOnce) {
    put(from, 0, kHere);
    ASSERT_TRUE(copy(0, 0));
    ASSERT_TRUE(map(to + kPages));
    ASSERT_TRUE(copy(0, kLast + 1));
    EXPECT_EQ(get(to, kLast + 1), kHere);
}

// Onimusha describes its light probes before it maps any. The buffer is one of no records then.
TEST_F(GrowableBuffers, OneWithoutAnyPageIsEmpty) {
    const uint64_t source = from;
    from = 0;
    ASSERT_TRUE(reserve(from));
    put(to, 0, kOld);
    ASSERT_TRUE(copy(0, 0));
    EXPECT_EQ(get(to, 0), kZero);

    const uint64_t target = to;
    to = from;
    from = source;
    put(from, 0, kHere);
    EXPECT_TRUE(copy(0, 0)) << "the store goes nowhere";
    ASSERT_TRUE(map(to));
    EXPECT_EQ(get(to, 0), kZero);

    ASSERT_TRUE(copy(0, 0)) << "once a page is there, the store reaches it";
    EXPECT_EQ(get(to, 0), kHere);
    const HleFn unmap = Hle::lookup(nid_hash("sceKernelMunmap"));
    unmap(target, kReserved, 0, 0, 0, 0);
}

// Requiem's culling reads its lists this way. The program did not run where a list was longer than its
// memory, and the draws it counts were dropped with it.
TEST_F(GrowableBuffers, ScalarLoadsReadTheMappedPagesToo) {
    put(from, kLast, kHere);
    put(to, 0, kOld);
    ASSERT_TRUE(copy_scalars(kLast, 0));
    EXPECT_EQ(get(to, 0), kHere);
    ASSERT_TRUE(copy_scalars(kLast + 1, 0));   // nothing is mapped there
    EXPECT_EQ(get(to, 0), kZero);

    const HleFn unmap = Hle::lookup(nid_hash("sceKernelMunmap"));
    unmap(from, kPages, 0, 0, 0, 0);
    put(to, 0, kOld);
    ASSERT_TRUE(copy_scalars(0, 0));
    EXPECT_EQ(get(to, 0), kZero);
}

// Requiem describes 16 MiB at an address it never reserved.
TEST_F(GrowableBuffers, OneAtAnAddressOfNoReservationIsEmpty) {
    const HleFn unmap = Hle::lookup(nid_hash("sceKernelMunmap"));
    const uint64_t gone = from;
    ASSERT_EQ(unmap(gone, kReserved, 0, 0, 0, 0), 0u);
    put(to, 0, kOld);
    EXPECT_TRUE(copy(0, 0));
    EXPECT_EQ(get(to, 0), kZero);
    // No mapping can be there, so the descriptor is no buffer's.
    put(to, 0, kOld);
    from = uint64_t{0x2f} << 40;
    copy(0, 0);
    EXPECT_EQ(get(to, 0), kOld);
    from = 0;
}

// Memory after a hole could be what the shader reads, so zero would be a guess.
TEST_F(GrowableBuffers, AHoleWithMemoryBehindItIsStillRefused) {
    ASSERT_TRUE(map(from + 2 * kPages));
    put(to, 0, kOld);
    copy(0, 0);
    EXPECT_EQ(get(to, 0), kOld);
}
