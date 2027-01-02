// A texture that the program picks from a table with an index only the GPU knows: Demon's Souls'
// reflection probes. The front half reads the table, the module switches on the offset of the load.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/null_texture.hpp"
#include "gpu/execute/texture_heap_use.hpp"
#include "gpu/execute/skippable_instruction.hpp"
#include "gpu/recompiler/ngg_subgroup_shell.hpp"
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
#include <string>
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

// 007 First Light keeps "no texture" as index 0 of its heap, where something else lies. The draw does
// not sample it, but its program must know what the instruction would read.
TEST_F(TextureTable, AKnownSlotWithoutATextureIsReadFromTheHeap) {
    // s14 = s12 * 32; s16:23 = buffer s[0:3][s14]; image_load v3, v[1:2], s[16:23]
    constexpr std::array<uint32_t, 6> kCode{0x8f0e850cu, 0xf42c0400u, 0x1c000000u,
                                            0xf0001108u, 0x00040301u, 0xbf810000u};
    std::vector<Descriptor> heap(3000);
    heap[0].fill(0x12345678u);
    heap[1] = texture(first);
    const auto uses_of = [&](uint32_t index, size_t records) {
        const uint64_t base = reinterpret_cast<uint64_t>(heap.data());   // NOLINT: guest address
        std::vector<uint32_t> user(13);
        user[0] = static_cast<uint32_t>(base);
        user[1] = static_cast<uint32_t>(base >> 32u) | 32u << 16u;
        user[2] = static_cast<uint32_t>(records);
        user[3] = 0x00004facu;
        user[12] = index;
        std::vector<SrtUse> found;
        (void)resolve_dynamic_fetch(kCode.data(), kCode.size(), user.data(), 13, 0, &found);
        std::erase_if(found, [](const SrtUse& use) { return use.use_pc != 3u; });
        return found;
    };
    const auto none = uses_of(0, heap.size());
    ASSERT_EQ(none.size(), 2u);
    EXPECT_EQ(none[0].kind, 0);
    EXPECT_EQ(none[1].kind, 7) << "kTextureHeapUse";
    EXPECT_EQ(none[1].table_record_count, heap.size());
    // The slot's own answer stands (a null texture, say) unless a heap is bound at this pc: a vertex
    // shader has none.
    ShaderResourceTable bound;
    EXPECT_FALSE(texture_heap_serves(bound, none[0]));
    bound.resources.emplace_back();
    bound.resources[0].heap_records = 3000;
    bound.resources[0].fetch_pc = 4;
    EXPECT_FALSE(texture_heap_serves(bound, none[0]));
    bound.resources[0].fetch_pc = 3;
    EXPECT_TRUE(texture_heap_serves(bound, none[0]));
    const auto held = uses_of(1, heap.size());
    ASSERT_EQ(held.size(), 1u);
    EXPECT_EQ(held[0].kind, 0) << "a texture is bound by itself";
    EXPECT_FALSE(texture_heap_serves(bound, held[0]));
    const auto few = uses_of(0, 8);
    ASSERT_EQ(few.size(), 1u);
    EXPECT_EQ(few[0].kind, 0) << "a short table is no heap";
}

TEST_F(TextureTable, EveryTextureOfTheTableIsPublished) {
    std::vector<uint32_t> pcs;
    for (const SrtUse& use : uses)
        if (use.kind == 0) pcs.push_back(use.use_pc);
    EXPECT_EQ(pcs, (std::vector<uint32_t>{texture_table_element_pc(kImagePc, 0),
                                          texture_table_element_pc(kImagePc, 2)}));
}

// Uncharted's lights choose from such a table, and in its menu no light has a texture.
TEST_F(TextureTable, ATableWithoutTexturesIsANullTexture) {
    uses.clear();
    table[1] = table[3] = {};
    (void)resolve_dynamic_fetch(program().data(), program().size(), config.user_sgprs.data(),
                                static_cast<uint32_t>(config.user_sgprs.size()), 0, &uses);
    const auto images = [&](const SrtUse& use) { return use.kind == 0; };
    ASSERT_EQ(std::ranges::count_if(uses, images), 1);
    const SrtUse& use = *std::ranges::find_if(uses, images);
    EXPECT_EQ(use.use_pc, kImagePc);
    EXPECT_EQ(use.t8, (Descriptor{}));
}

// A texture of a kind that we cannot read is no empty slot: the program stays refused.
TEST_F(TextureTable, ATableOfUnknownTexturesIsNoNullTexture) {
    uses.clear();
    table[1][3] = (table[1][3] & 0x0fffffffu) | 10u << 28u;   // 3D
    table[1][4] = 1u << 16u | 1u;   // its slice 1
    table[1][5] = 1u;   // as a view
    table[3] = {};
    (void)resolve_dynamic_fetch(program().data(), program().size(), config.user_sgprs.data(),
                                static_cast<uint32_t>(config.user_sgprs.size()), 0, &uses);
    EXPECT_EQ(std::ranges::count_if(uses, [](const SrtUse& use) { return use.kind == 0; }), 0);
}

// Uncharted's lights again, while it has none: the buffer of their records is empty.
TEST_F(TextureTable, ATextureFromAnEmptyBufferIsANullTexture) {
    auto code = program();
    code[1] = 0xf42c0400u;   // s_buffer_load_dwordx8 s[16:23], s[0:3], s14 offset:32
    config.user_sgprs[1] |= 0x18cu << 16u;
    config.user_sgprs[2] = 0;   // records
    config.user_sgprs[3] = 0x00004facu;
    uses.clear();
    (void)resolve_dynamic_fetch(code.data(), code.size(), config.user_sgprs.data(),
                                static_cast<uint32_t>(config.user_sgprs.size()), 0, &uses);
    const auto use = std::ranges::find_if(
        uses, [](const SrtUse& found) { return found.kind == 0 && found.use_pc == kImagePc; });
    ASSERT_NE(use, uses.end());
    EXPECT_EQ(use->t8, (Descriptor{}));
}

// What a dispatch whose T# is all zeros gets, and what it reads there: zeros, for each shape.
TEST_F(TextureTable, ANullTextureReadsAsZeros) {
    live::execute_live_compute_items({});
    ASSERT_TRUE(live::live_compute_storage_image_device().initialized);
    for (const uint32_t dimension : {1u, 2u, 5u}) {   // image_load of a plane, a volume, an array
        SCOPED_TRACE(dimension);
        auto code = program();
        code[1] = 0xbf800000u, code[2] = 0xbf800000u;   // no load: s16:23 are the launch's zeros
        code[kImagePc] = 0xf0001100u | dimension << 3u;
        SrtUse use;
        use.use_pc = kImagePc;
        use.mimg_dim = dimension;
        SkippableInstructionQuery skippable(nullptr, code, code.data(), code.size());
        ASSERT_EQ(
            judge_rejected_texture(use, "base-zero", code.data(), code.size(), skippable).slot,
            TextureSlot::Null);
        ShaderResourceTable bound = resources();
        std::erase_if(bound.resources,
                      [](const ShaderResource& r) { return r.cls == ResourceClass::Texture; });
        bound.resources.push_back(null_texture_resource(use));
        assign_convention_bindings(bound, 2);
        out.fill(-1.0f);
        ComputeItem item;
        item.code_addr = 0x7ab1f000u + dimension * 0x100u;
        item.spirv = recompile_compute(code.data(), code.size(), &bound, config,
                                       {RecompileDiagnosticStage::Compute, item.code_addr});
        ASSERT_FALSE(item.spirv.empty()) << last_terminal_reject_reason(item.code_addr);
        item.resources = std::make_shared<ShaderResourceTable>(bound);
        item.user_sgprs = config.user_sgprs;
        item.launch.local_x = item.launch.threads_x = 64;
        item.launch.local_y = item.launch.local_z = item.launch.threads_y = item.launch.threads_z =
            1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        ASSERT_TRUE(live::execute_live_compute_items({item}))
            << last_terminal_reject_reason(item.code_addr);
        EXPECT_TRUE(std::all_of(out.begin(), out.begin() + 64, [](float v) { return v == 0.0f; }));
        EXPECT_EQ(out[64], -1.0f);
    }
}

// Words that are no T# read as zeros only where a scalar branch can go around the read.
TEST(NullTexture, AnUnwrittenSlotNeedsAWayAroundIt) {
    // s_cmp_eq_u32 s0, 0; s_cbranch_scc1 +2; image_load; s_endpgm. The other has two s_nop instead.
    const std::vector<uint32_t> skipped{0xbf068000u, 0xbf850002u, 0xf0001108u, 0x00040301u,
                                        0xbf810000u};
    const std::vector<uint32_t> reached{0xbf800000u, 0xbf800000u, 0xf0001108u, 0x00040301u,
                                        0xbf810000u};
    SrtUse use;
    use.use_pc = 2;
    use.t8.fill(0x12345678u);
    const auto judge = [&](const std::vector<uint32_t>& code, const char* reject) {
        SkippableInstructionQuery skippable(nullptr, code, code.data(), code.size());
        return judge_rejected_texture(use, reject, code.data(), code.size(), skippable).slot;
    };
    EXPECT_EQ(judge(skipped, "bad-image-type"), TextureSlot::Unwritten);
    EXPECT_EQ(judge(reached, "bad-image-type"), TextureSlot::Refused);
    use.is_storage_image = true;
    EXPECT_EQ(judge(skipped, "bad-image-type"), TextureSlot::Refused);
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

// v12 = table[s20].texel(0, 0) in a program of the vertex stage. s20 = 2 & 3, which the search
// for a table does not work out.
void append_table_read(std::vector<uint32_t>& code) {
    // s20 = 1 ^ 3, which the analysis does not fold; s34 = s20 * 32; s[36:43] = table[s34 + 32];
    // the wait; v10 = v11 = 0; image_load.
    code.insert(code.end(), {0x89148381u, 0x8f228514u, 0xf40c0904u, 0x44000020u, 0xbf8c0000u,
                             0x7e140280u, 0x7e160280u, 0xf0001108u, 0x00090c0au});
}

// Onimusha's grass and debris take a texture of their material in the vertex stage.
TEST_F(TextureTable, TheVertexStagesPickTheirTexturesToo) {
    // Moves the published elements to the image instruction of `code`.
    const auto at = [&](uint32_t image_pc) {
        ShaderResourceTable moved = resources();
        for (ShaderResource& image : moved.resources)
            if (image.cls == ResourceClass::Texture)
                image.fetch_pc = (image.fetch_pc & ~0xfffffu) | image_pc;
        return moved;
    };
    std::vector<uint32_t> vertex;
    append_table_read(vertex);
    vertex.insert(vertex.end(), {0xf80008cfu, 0x0c0c0c0cu, 0xbf810000u});   // exp pos0 v12 done
    const ShaderResourceTable vertex_table = at(7), elsewhere = at(9);
    EXPECT_FALSE(recompile_vertex(vertex.data(), vertex.size(), &vertex_table).empty());
    EXPECT_TRUE(recompile_vertex(vertex.data(), vertex.size(), &elsewhere).empty());

    // The merged stage: exec, v9 = 0, the read, then s_mov m0, GS_ALLOC_REQ, exp prim, exp pos0.
    std::vector<uint32_t> merged{0xbefe04c1u, 0x7e120280u};
    append_table_read(merged);
    merged.insert(merged.end(), {0xb07c3005u, 0xbf900009u, 0xf8000941u, 0x00000009u, 0xf80000cfu,
                                 0x0c0c0c0cu, 0xbf810000u});
    const ShaderResourceTable merged_table = at(9);
    for (const uint32_t lanes : {32u, 64u}) {
        NggSubgroupShellConfig shell;
        shell.waves = 4;
        shell.wave_lanes = lanes;
        shell.user_sgprs = 2;
        std::string refusal;
        EXPECT_FALSE(
            recompile_ngg_subgroup(merged.data(), merged.size(), &merged_table, shell, nullptr,
                                   {RecompileDiagnosticStage::Vertex, 0x7ab20000u}, &refusal)
                .empty())
            << lanes << ": " << refusal << last_terminal_reject_reason(0x7ab20000u);
    }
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
            if (ins[at].pc == kLoadPc)
                return texture_table_shape(ins[at],
                                           ScalarLoadOffsets(ins).at(at, /*wave32*/ false));
        return std::optional<TextureTableShape>{};
    };
    EXPECT_EQ(shape(), (TextureTableShape{.stride = 32, .first = 0}));
    code[0] = 0x8f0e840cu;   // s_lshl_b32 s14, s12, 4
    EXPECT_EQ(shape(), std::nullopt);
}
