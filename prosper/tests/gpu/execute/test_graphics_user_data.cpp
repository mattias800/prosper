// test_graphics_user_data -- which draws get the resource with their user SGPR words, and what it
// looks like (gpu/execute/graphics_user_data.hpp, #5608).
#include "fixtures/fragment_dispatch_bool_copy.hpp"
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/graphics_user_data.hpp"
#include "gpu/execute/shader_cache_internal.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "hle/dispatch/dispatch.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <utility>
#include <vector>

using namespace prosper::gpu;
namespace P = prosper::agc::Pm4;

namespace {

using Words = std::vector<uint32_t>;
using Table = std::shared_ptr<ShaderResourceTable>;

constexpr uint32_t kEnd = 0xBF810000u;
constexpr uint32_t kMovV0S1 = 0x7E000201u, kMovV0S9 = 0x7E000209u, kMovV0S10 = 0x7E00020Au;

std::shared_ptr<const DecodedShader> decoded(Words code) {
    auto shader = std::make_shared<DecodedShader>();
    shader->code = std::move(code);
    return shader;
}

// USER_SGPR is five bits from bit 1 and USER_SGPR_MSB is bit 27.
GpuState draw(uint32_t count, bool pixel) {
    GpuState state;
    state.sh[pixel ? P::SPI_SHADER_PGM_RSRC2_PS : P::SPI_SHADER_PGM_RSRC2_GS] =
        (count & 31u) << 1 | (count >> 5) << 27;
    for (uint32_t i = 0; i < 32; ++i)
        state.sh[(pixel ? P::SPI_SHADER_USER_DATA_PS_0 : P::SPI_SHADER_USER_DATA_GS_0) + i] =
            100 + i;
    return state;
}

Table pixel_table(const GpuState& state, const Words& code, Table table = nullptr) {
    attach_graphics_user_data(table, state, {decoded(code), nullptr, 0},
                              GraphicsValueStage::PixelWave64);
    return table;
}

ShaderResource texture(uint32_t binding) {
    ShaderResource resource;
    resource.binding = binding;
    return resource;
}

TEST(GraphicsUserData, HoldsTheWordsTheLaunchLoads) {
    const Table table = pixel_table(draw(3, true), {kMovV0S1, kEnd});
    ASSERT_TRUE(table);
    const ShaderResource* resource = graphics_user_data(table.get());
    ASSERT_TRUE(resource);
    EXPECT_EQ(graphics_user_words(table.get()), 3u);
    EXPECT_EQ(resource->binding, kPsBindingBase);
    EXPECT_EQ(resource->gpu_addr, 0u);
    uint32_t words[3];
    std::memcpy(words, resource->host_data, sizeof words);
    EXPECT_EQ(words[0], 100u);
    EXPECT_EQ(words[2], 102u);
}

TEST(GraphicsUserData, OnlyAProgramThatReadsAWordAsAValueHasIt) {
    // image_sample v[0:3], v[0:1], s[8:15], s[0:3]; v_mov_b32 v0, 1.0
    EXPECT_FALSE(pixel_table(draw(16, true), {0xF0800F08u, 0x00020000u, kEnd}));
    EXPECT_FALSE(pixel_table(draw(16, true), {0x7E0002F2u, kEnd}));
}

// At 64 lanes the compare writes s0 and s1, so the move reads no launch word. At 32 it writes s0.
TEST(GraphicsUserData, TheWaveSizeIsTheDraws) {
    const Words code = {0xD4020000u, 0x00000080u,   // v_cmp_eq_f32_e64 s[0:1], 0, s0
                        0x7E000201u, kEnd};   // v_mov_b32 v0, s1
    EXPECT_EQ(graphics_value_words(code, GraphicsValueStage::PixelWave64), 1u);
    EXPECT_EQ(graphics_value_words(code, GraphicsValueStage::PixelWave32), 3u);
}

// A jump table is compiled away, one module per target, so its s_setpc is no jump to unknown code.
TEST(GraphicsUserData, AJumpTableReadsWhatItsTargetsRead) {
    Words code = prosper::test::fragment_dispatch_bool_copy::program();
    ASSERT_TRUE(rdna2_pcrel_dispatch_info(code.data(), code.size()).valid);
    EXPECT_EQ(graphics_value_words(code, GraphicsValueStage::PixelWave64), 0u);
    ASSERT_EQ(code[15], 0x7E000280u);   // v_mov_b32 v0, 0 at one of the targets
    code[15] = 0x7E000205u;   // v_mov_b32 v0, s5
    EXPECT_EQ(graphics_value_words(code, GraphicsValueStage::PixelWave64), 1u << 5);
}

TEST(GraphicsUserData, AWordPastTheLaunchIsNotSupplied) {
    EXPECT_FALSE(pixel_table(draw(1, true), {kMovV0S1, kEnd}));
    EXPECT_FALSE(pixel_table(draw(0, true), {kMovV0S1, kEnd}));
    EXPECT_TRUE(pixel_table(draw(32, true), {0x7E00021Fu, kEnd})) << "s31";
    EXPECT_FALSE(pixel_table(draw(33, true), {kMovV0S1, kEnd})) << "no launch loads 33 words";
    GpuState silent = draw(3, true);
    silent.sh.erase(P::SPI_SHADER_PGM_RSRC2_PS);
    EXPECT_FALSE(pixel_table(silent, {kMovV0S1, kEnd}));
}

TEST(GraphicsUserData, TheVertexStageStartsAtS8) {
    Table table;
    attach_graphics_user_data(table, draw(2, false), {decoded({kMovV0S9, kEnd}), nullptr, 0},
                              GraphicsValueStage::Vertex);
    ASSERT_TRUE(table);
    EXPECT_EQ(table->resources.at(0).binding, 4u) << "2 and 3 are the shell's own buffers";
    Table past;
    attach_graphics_user_data(past, draw(2, false), {decoded({kMovV0S10, kEnd}), nullptr, 0},
                              GraphicsValueStage::Vertex);
    attach_graphics_user_data(past, draw(2, false), {decoded({kMovV0S1, kEnd}), nullptr, 0},
                              GraphicsValueStage::Vertex);
    EXPECT_FALSE(past);
}

// AGC leaves USER_SGPR zero on some vertex programs that read s8 and up. A pixel program that has
// zero there starts with s_mov_b32 m0, s0: its s0 is PRIM_MASK, and it has no user data.
TEST(GraphicsUserData, AVertexCountOfZeroIsTheDeclaredRange) {
    const auto words = [](uint32_t count, uint16_t start, uint16_t end, bool pixel) {
        AgcShaderSpecials specials{};
        specials.user_data_range_start = start;
        specials.user_data_range_end = end;
        AgcShaderHeader header{};
        header.specials = &specials;
        Table table;
        attach_graphics_user_data(
            table, draw(count, pixel),
            {decoded({pixel ? kMovV0S1 : kMovV0S9, kEnd}), nullptr, 0, &header},
            pixel ? GraphicsValueStage::PixelWave64 : GraphicsValueStage::Vertex);
        return graphics_user_words(table.get());
    };
    EXPECT_EQ(words(0, 0, 6, false), 6u);
    EXPECT_EQ(words(4, 0, 6, false), 4u) << "the hardware's count comes first";
    EXPECT_EQ(words(0, 0, 0, false), 0u);
    EXPECT_EQ(words(0, 0, 1, false), 0u) << "s9 is past the range";
    EXPECT_EQ(words(0, 2, 6, false), 6u) << "the range is absolute, so its end is the count";
    EXPECT_EQ(words(0, 0, 33, false), 0u) << "no launch loads 33 words";
    EXPECT_EQ(words(0, 0, 6, true), 0u);
}

// A shader blob as the SDK lays it out: sceAgcCreateShader turns the header's self-relative offsets
// into pointers and registers the header for its code address.
struct ShaderBlob {
    AgcShaderHeader header{};
    AgcShaderSpecials specials{};
    struct {
        uint32_t offset, value;
    } registers[2]{};

    bool create(uint8_t type, const uint32_t* code, size_t bytes, uint32_t pgm_lo, uint32_t pgm_hi,
                uint16_t user_data_end) {
        const auto from = [](const void* field, const void* target) {
            return reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(target) -
                                                 reinterpret_cast<uintptr_t>(field));
        };
        header.file_header = 0x34333231u;
        header.version = 0x18;
        header.type = type;
        header.shader_size = static_cast<uint32_t>(bytes);
        registers[0].offset = pgm_lo;
        registers[1].offset = pgm_hi;
        header.num_sh_registers = 2;
        header.sh_registers = from(&header.sh_registers, registers);
        specials.user_data_range_end = user_data_end;
        header.specials = static_cast<const AgcShaderSpecials*>(from(&header.specials, &specials));
        const auto create_shader = prosper::Hle::lookup("f3dg2CSgRKY");
        const AgcShaderHeader* out = nullptr;
        return create_shader &&
               create_shader(reinterpret_cast<uint64_t>(&out), reinterpret_cast<uint64_t>(&header),
                             reinterpret_cast<uint64_t>(code), 0, 0, 0) == 0 &&
               out == &header && header.specials == &specials;
    }
};

// Two halves of a GS that sceAgcFuseShaderHalves joins, and a pixel program.
struct FusedHalves {
    // s_endpgm: this front half cannot be linked, so the draw runs the back half alone.
    alignas(256) uint32_t front_code[2] = {kEnd, kEnd};
    // v_mov_b32 v0, s9; exp pos0 v0, v0, v0, v0 done; s_endpgm
    alignas(256) uint32_t back_code[4] = {kMovV0S9, 0xF80008CFu, 0x00000000u, kEnd};
    // v_mov_b32 v0, 1.0; exp mrt0 v0, v0, v0, v0 done vm; s_endpgm
    alignas(256) uint32_t pixel_code[4] = {0x7E0002F2u, 0xF800180Fu, 0x00000000u, kEnd};
    ShaderBlob front, back;
    AgcShaderHeader fused{};
};

// The user words of a draw whose RSRC2_GS count is zero, for the two halves' declared ranges.
uint32_t fused_draw_words(uint16_t front_end, uint16_t back_end) {
    static std::vector<std::unique_ptr<FusedHalves>> live;   // AGC keeps their addresses
    FusedHalves& halves = *live.emplace_back(std::make_unique<FusedHalves>());
    prosper::register_agc_hle();
    const auto address = [](const void* at) { return reinterpret_cast<uint64_t>(at); };
    if (!halves.front.create(4, halves.front_code, sizeof halves.front_code,
                             P::SPI_SHADER_PGM_LO_ES, P::SPI_SHADER_PGM_HI_ES, front_end) ||
        !halves.back.create(6, halves.back_code, sizeof halves.back_code, P::SPI_SHADER_PGM_LO_ES,
                            P::SPI_SHADER_PGM_HI_ES, back_end)) {
        ADD_FAILURE() << "the halves do not register";
        return 0;
    }
    const auto fuse = prosper::Hle::lookup("nApJjpKNBl4");
    if (!fuse || fuse(address(&halves.fused), address(&halves.front.header),
                      address(&halves.back.header), 0, 0, 0) != 0) {
        ADD_FAILURE() << "the halves do not fuse";
        return 0;
    }
    GpuState state = draw(0, false);
    const auto program = [&](uint32_t lo, uint32_t hi, const void* code) {
        state.sh[lo] = static_cast<uint32_t>(address(code) >> 8);
        state.sh[hi] = static_cast<uint32_t>(address(code) >> 40) & 0xFFu;
    };
    program(P::SPI_SHADER_PGM_LO_ES, P::SPI_SHADER_PGM_HI_ES, halves.front_code);
    program(P::SPI_SHADER_PGM_LO_PS, P::SPI_SHADER_PGM_HI_PS, halves.pixel_code);
    state.uc[P::VGT_PRIMITIVE_TYPE] = 4;
    state.cx[P::CB_TARGET_MASK] = 0xF;
    GpuState::Draw command;
    command.index_count = 3;
    command.instance_count = 1;
    state.draws.push_back(command);
    DrawItem item;
    EXPECT_TRUE(realize_draw_item(state, &state.draws[0], 3, 0x10000u, false, item));
    return graphics_user_words(item.vrt.get());
}

// A fused draw runs the back half, so a count of zero means the back half's declared range.
TEST(GraphicsUserData, AFusedDrawHasTheRangeOfItsBackHalf) {
    EXPECT_EQ(fused_draw_words(1, 4), 4u) << "s9 is past the front half's range, not the back's";
    EXPECT_EQ(fused_draw_words(4, 1), 0u) << "s9 is past the back half's range";
}

TEST(GraphicsUserData, KeepsTheOtherBindings) {
    auto table = std::make_shared<ShaderResourceTable>();
    table->resources = {texture(34), texture(126), texture(kComputeInternalGdsBinding)};
    pixel_table(draw(3, true), {kMovV0S1, kEnd}, table);
    ASSERT_EQ(table->resources.size(), 4u);
    EXPECT_EQ(table->resources[0].binding, 34u);
    EXPECT_EQ(table->resources[1].binding, 126u);
    EXPECT_EQ(table->resources[3].binding, kComputeInternalGdsBinding + 1);
}

// An empty table is how a stage whose resources did not resolve is refused.
TEST(GraphicsUserData, AnEmptyTableStaysEmpty) {
    const auto table = std::make_shared<ShaderResourceTable>();
    pixel_table(draw(3, true), {kMovV0S1, kEnd}, table);
    EXPECT_TRUE(table->resources.empty());
}

TEST(GraphicsUserData, AVertexChainIsOneProgram) {
    const Words main = {kMovV0S9, kEnd};
    const auto words = [&](const Words& prolog) {
        return graphics_value_words({decoded(prolog), decoded(main), 1},
                                    GraphicsValueStage::Vertex);
    };
    EXPECT_EQ(words({0xBF800000u, 0xBE802000u}), 2u);   // s_nop 0; s_setpc_b64 s[0:1]
    // s_mov_b32 s9, 0: the prolog writes the word before the main shader reads it.
    EXPECT_EQ(words({0xBE890380u, 0xBE802000u}), 0u);
    // One prolog with two main shaders has two answers.
    const auto prolog = decoded({0xBF800000u, 0xBE802000u});
    const auto first = decoded(main), second = decoded({kMovV0S10, kEnd});
    for (int round = 0; round < 2; ++round) {
        EXPECT_EQ(graphics_value_words({prolog, first, 1}, GraphicsValueStage::Vertex), 2u);
        EXPECT_EQ(graphics_value_words({prolog, second, 1}, GraphicsValueStage::Vertex), 4u);
    }
}

// A freed program can leave its address to another one, which has its own answer.
TEST(GraphicsUserData, AChainAnswerBelongsToTheProgramAndNotToItsAddress) {
    alignas(DecodedShader) std::byte storage[sizeof(DecodedShader)];
    const auto prolog = decoded({0xBF800000u, 0xBE802000u});   // s_nop 0; s_setpc_b64 s[0:1]
    const auto words = [&](Words code) {
        const std::shared_ptr<DecodedShader> main(new (storage) DecodedShader(),
                                                  [](DecodedShader* at) { std::destroy_at(at); });
        main->code = std::move(code);
        return graphics_value_words({prolog, main, 1}, GraphicsValueStage::Vertex);
    };
    EXPECT_EQ(words({kMovV0S9, kEnd}), 2u);
    EXPECT_EQ(words({kMovV0S10, kEnd}), 4u);
}

// The module loads the words the draw supplies, so a draw that supplies fewer needs another one.
TEST(GraphicsUserData, TheCompileKeyHasTheWordCount) {
    const auto key = [](uint32_t count) {
        const Words code = {kMovV0S1, kEnd};
        std::vector<ShaderResourceCompileKey> keys;
        append_shader_resource_compile_keys(ShaderProgramStage::Fragment,
                                            *pixel_table(draw(count, true), code),
                                            std::make_shared<const Words>(code), keys);
        return keys;
    };
    EXPECT_EQ(key(3), key(3));
    EXPECT_NE(key(3), key(4));
}

}   // namespace
