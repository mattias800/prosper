// A texture that the program picks from a table with an index only the GPU knows: Demon's Souls'
// reflection probes. The front half reads the table, the module switches on the offset of the load.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/texture_heap_use.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/texture_table.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iterator>
#include <memory>
#include <vector>

using namespace prosper::gpu;
namespace live = prosper::frontend;

namespace {
constexpr uint32_t kLoadPc = 1, kImagePc = 6, kWidth = 64, kGroups = 4;
using Descriptor = std::array<uint32_t, 8>;

// s14 = workgroup * 32; s16:23 = table[s14 + 32]; v3 = texel (lane & 3, 0) of that T#;
// out[workgroup * 64 + lane] = v3.
const std::vector<uint32_t>& program() {
    static const auto* words =
        new std::vector<uint32_t>{0x8f0e850cu, 0xf40c0400u, 0x1c000020u, 0xbf8c0000u, 0x36020083u,
                                  0x7e040280u, 0xf0001108u, 0x00040301u, 0xbf8c0000u, 0x7e08020cu,
                                  0x34080886u, 0x4a080104u, 0xe0702000u, 0x80010304u, 0xbf810000u};
    return *words;
}

// NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast): guest addresses of host arrays.
template <class T>
uint64_t address(const T& value) {
    return reinterpret_cast<uint64_t>(&value);
}
// NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast)

struct alignas(256) Texels {
    std::array<float, kWidth> x{};
};

// A linear one-row R32F texture.
Descriptor texture(const Texels& texels) {
    const uint64_t base = address(texels) >> 8u;
    return {static_cast<uint32_t>(base),
            static_cast<uint32_t>(base >> 32u) | 22u << 20u | ((kWidth - 1u) & 3u) << 30u,
            (kWidth - 1u) >> 2u,
            4u | 0u << 3u | 0u << 6u | 1u << 9u | 9u << 28u,
            0u,
            0u,
            0u,
            0u};
}

class TextureTable : public testing::Test {
protected:
    TextureTable() {
        for (uint32_t x = 0; x < kWidth; ++x) {
            first.x[x] = 10.0f + static_cast<float>(x);
            second.x[x] = 20.0f + static_cast<float>(x);
        }
        // Behind the load's immediate; the last slot is something else, which ends the table.
        table[1] = texture(first);
        table[3] = texture(second);
        table[4].fill(0x12345678u);
        const uint64_t root = address(table), store = address(out);
        config.user_sgprs = {static_cast<uint32_t>(root),
                             static_cast<uint32_t>(root >> 32u),
                             0,
                             0,
                             static_cast<uint32_t>(store),
                             static_cast<uint32_t>(store >> 32u) | 4u << 16u,
                             static_cast<uint32_t>(out.size()),
                             0x00004facu,
                             0,
                             0,
                             0,
                             0};
        config.local_x = 64;
        config.tgid_x_en = true;
        (void)resolve_dynamic_fetch(program().data(), program().size(), config.user_sgprs.data(),
                                    static_cast<uint32_t>(config.user_sgprs.size()), 0, &uses);
    }

    // What the builders make of the texture uses, and the output buffer.
    ShaderResourceTable resources() const {
        ShaderResourceTable result;
        for (const SrtUse& use : uses) {
            if (use.kind != 0) continue;
            ShaderResource image{};
            image.cls = ResourceClass::Texture;
            image.format = DataFormat::Float32;
            image.num_components = 1;
            image.gpu_addr = (use.t8[0] | uint64_t{use.t8[1] & 0xffu} << 32u) << 8u;
            image.width = kWidth;
            image.height = image.depth = 1;
            image.img_dim = 1;
            image.size = sizeof(Texels);
            image.linear_row_pitch_bytes = sizeof(Texels);
            image.swizzle[0] = image.swizzle[1] = image.swizzle[2] = 4;
            image.swizzle[3] = 1;
            image.fetch_pc = use.use_pc;
            result.resources.push_back(image);
        }
        ShaderResource store{};
        store.cls = ResourceClass::ConstantBuffer;
        store.gpu_addr = address(out);
        store.size = sizeof out;
        store.stride = 4;
        store.sgpr_base = 4;
        store.format = DataFormat::Float32;
        store.num_components = 1;
        result.resources.push_back(store);
        assign_convention_bindings(result, 2);
        return result;
    }

    Texels first, second;
    alignas(32) std::array<Descriptor, 5> table{};
    alignas(256) std::array<float, size_t{kGroups} * 64> out{};
    ComputeShaderConfig config;
    std::vector<SrtUse> uses;
};
}   // namespace

TEST_F(TextureTable, EveryTextureOfTheTableIsPublished) {
    std::vector<uint32_t> pcs;
    for (const SrtUse& use : uses)
        if (use.kind == 0) pcs.push_back(use.use_pc);
    EXPECT_EQ(pcs, (std::vector<uint32_t>{texture_table_element_pc(kImagePc, 0),
                                          texture_table_element_pc(kImagePc, 2)}));
}

// Uncharted's lights choose from such a table, and in its menu no light has a texture.
TEST_F(TextureTable, ATableWithoutTexturesIsAHeapOfZeros) {
    const auto heaps = [&] {
        uses.clear();
        (void)resolve_dynamic_fetch(program().data(), program().size(), config.user_sgprs.data(),
                                    static_cast<uint32_t>(config.user_sgprs.size()), 0, &uses);
        std::vector<SrtUse> found;
        std::ranges::copy_if(uses, std::back_inserter(found),
                             [](const SrtUse& use) { return use.kind == kTextureHeapUse; });
        return found;
    };
    EXPECT_TRUE(heaps().empty()) << "short tables with textures are bound one by one";
    table[1] = table[3] = {};
    const auto found = heaps();
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found[0].use_pc, kImagePc);
    EXPECT_EQ(found[0].table_record_count, 0u) << "it needs no region of its own";
}

TEST_F(TextureTable, EachWorkgroupReadsTheTextureItPicks) {
    live::execute_live_compute_items({});
    ASSERT_TRUE(live::live_compute_storage_image_device().initialized);
    out.fill(-1.0f);
    const ShaderResourceTable table_resources = resources();
    ComputeItem item;
    item.code_addr = 0x7ab1e000u;
    item.spirv = recompile_compute(program().data(), program().size(), &table_resources, config,
                                   {RecompileDiagnosticStage::Compute, item.code_addr});
    ASSERT_FALSE(item.spirv.empty()) << last_terminal_reject_reason(item.code_addr);
    item.resources = std::make_shared<ShaderResourceTable>(table_resources);
    item.user_sgprs = config.user_sgprs;
    item.launch.local_x = 64;
    item.launch.threads_x = 64 * kGroups;
    item.launch.local_y = item.launch.local_z = item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.groups_x = kGroups;
    item.launch.groups_y = item.launch.groups_z = 1;
    ASSERT_TRUE(live::execute_live_compute_items({item}))
        << last_terminal_reject_reason(item.code_addr);
    // The second slot is empty and the fourth holds no texture: both read zero.
    const std::array<const Texels*, kGroups> chosen{&first, nullptr, &second, nullptr};
    for (uint32_t group = 0; group < kGroups; ++group)
        for (uint32_t lane = 0; lane < 64; ++lane)
            ASSERT_EQ(out[size_t{group} * 64 + lane],
                      chosen[group] ? chosen[group]->x[lane & 3u] : 0.0f)
                << "group " << group << " lane " << lane;
}

// A table holds the textures of many instructions. A volume in it is never this one's choice, so it does
// not keep the program from running.
TEST_F(TextureTable, ATextureOfAnotherShapeIsNoReasonToRefuse) {
    ShaderResourceTable table_resources = resources();
    auto code = program();
    code[kImagePc] = 0xf0001100u;   // the load as a 1D one, which reads a texture of one row
    const auto compiles = [&] {
        return !recompile_compute(code.data(), code.size(), &table_resources, config).empty();
    };
    ASSERT_TRUE(compiles());
    for (ShaderResource& image : table_resources.resources)
        if (image.fetch_pc == texture_table_element_pc(kImagePc, 2)) {
            image.img_dim = 3;
            image.depth = 6;
            image.height = kWidth;
        }
    EXPECT_TRUE(compiles());
}

// Another write of the descriptor registers between the load and the image: no table, no guess.
TEST_F(TextureTable, ADescriptorChangedAfterTheLoadIsRefused) {
    auto code = program();
    code[3] = 0xbe900380u;   // s_mov_b32 s16, 0
    const ShaderResourceTable table_resources = resources();
    EXPECT_TRUE(recompile_compute(code.data(), code.size(), &table_resources, config).empty());
}

TEST(TextureTableShape, NeedsWholeTexturesBetweenTheElements) {
    auto code = program();
    const auto shape = [&] {
        std::vector<Rdna2Inst> ins;
        rdna2_walk(code.data(), code.size(), ins);
        for (size_t at = 0; at < ins.size(); ++at)
            if (ins[at].pc == kLoadPc) return texture_table_shape(ins, at, /*wave32*/ false);
        return std::optional<TextureTableShape>{};
    };
    EXPECT_EQ(shape(), (TextureTableShape{.stride = 32, .first = 0}));
    code[0] = 0x8f0e840cu;   // s_lshl_b32 s14, s12, 4
    EXPECT_EQ(shape(), std::nullopt);
}
