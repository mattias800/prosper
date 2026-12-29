// 1D images and 1D arrays are bound as 2D images with one row (ir/lower/image_one_row.hpp). The
// guest's address has no y, so an operand read from the wrong slot, or a y taken from the register
// behind the address, shows up here as another texel.
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/ir/lower/image_one_row.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::test::ir;
namespace {

constexpr uint32_t kLanes = 64, kWidth = 64, kLayers = 4;
constexpr uint32_t kLinear = 0, kTiled = static_cast<uint32_t>(TileMode::Sw64KbRX);
constexpr uint32_t kType1d = 8, kType1dArray = 12;
constexpr uint32_t kFormatR32Uint = 20, kFormatR32Float = 22;

constexpr uint32_t mimg(uint32_t opcode, uint32_t dim, uint32_t nsa = 0) {
    return 0xf0000100u | opcode << 18 | dim << 3 | nsa << 1;   // DMASK = R
}
// v1 = op [v2...], T# s[16:23], S# s[24:27].
constexpr uint32_t kOperands = 0x00c40102u;

float texel(uint32_t x, uint32_t layer) {
    return static_cast<float>(1000 * layer + x + 1);
}

struct Guest {
    std::vector<uint32_t> buffer;
    std::vector<uint8_t> image;
    size_t layer_bytes = 0;
};

std::array<uint32_t, 8> descriptor(const void* image, uint32_t type, uint32_t tile,
                                   uint32_t format) {
    const auto base = reinterpret_cast<uint64_t>(image) >> 8;
    const uint32_t width = kWidth - 1;
    const uint32_t last_layer = type == kType1dArray ? kLayers - 1 : 0u;
    return {static_cast<uint32_t>(base),
            static_cast<uint32_t>(base >> 32) | format << 20 | (width & 3u) << 30,
            width >> 2,
            0xfacu | tile << 20 | type << 28,
            last_layer,
            0u,
            0u,
            0u};
}

ShaderResource resource(const std::array<uint32_t, 8>& words, ResourceClass cls) {
    const DecodedImageDescriptor d = decode_image_descriptor(words.data());
    Gen5ImageFormatInfo fi;
    EXPECT_TRUE(gen5_image_format(d.format, &fi));
    const DecodedImageView view = image_base_level_view(d, fi);
    EXPECT_TRUE(view.supported);
    ShaderResource r{};
    r.cls = cls;
    r.binding = 5;
    r.sgpr_base = 16;
    r.img_dim = image_descriptor_dim(d);
    r.format = fi.format;
    r.num_components = fi.num_components;
    r.width = view.width;
    r.height = view.height;
    r.depth = d.depth;
    r.tile_mode = d.tile_mode;
    shader_resource_apply_mip_chain_provenance(r, view);
    r.gpu_addr = view.base;
    r.layer_stride_bytes = static_cast<uint32_t>(view.layer_stride);
    r.layer_mip_offset_bytes = static_cast<uint32_t>(view.layer_mip_offset);
    r.in_mip_tail = view.in_mip_tail;
    r.mip_tail_offset = view.in_mip_tail ? static_cast<uint32_t>(view.mip_offset) : 0u;
    r.mip_tail_x = view.mip_tail_x;
    r.mip_tail_y = view.mip_tail_y;
    r.mip_tail_bytes = view.mip_tail_bytes;
    r.size = static_cast<uint32_t>(tiled_surface_bytes(view.width, view.height, d.tile_mode, 0, 4) *
                                   d.depth);
    for (uint32_t c = 0; c < 4; ++c) r.swizzle[c] = d.dst_sel[c];
    r.addr_uvw[0] = r.addr_uvw[1] = 2;   // clamp to the last texel
    return r;
}

size_t layer_bytes(uint32_t tile) {
    return tiled_mip_chain_bytes(kWidth, 1, 4, tile, 0);
}

// Every texel names its place. Slack in front aligns the image to 64 KiB.
std::unique_ptr<Guest> guest_image(uint32_t tile, bool filled, uint8_t*& image) {
    auto guest = std::make_unique<Guest>();
    guest->layer_bytes = layer_bytes(tile);
    guest->image.resize(guest->layer_bytes * kLayers + 65536, 0);
    const auto address = reinterpret_cast<uint64_t>(guest->image.data());
    image = guest->image.data() + (65536 - address % 65536) % 65536;
    if (!filled) return guest;
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
        std::array<float, kWidth> row{};
        for (uint32_t x = 0; x < kWidth; ++x) row[x] = texel(x, layer);
        tile_surface(image + layer * guest->layer_bytes,
                     reinterpret_cast<const uint8_t*>(row.data()), kWidth, 1, tile, 0, 4);
    }
    return guest;
}

LaneInputs inputs() {
    LaneInputs in = lane_inputs(0x1d1d0001u);
    in.s2.assign(kLanes, 0x7fc00000u);
    // Behind the address of a 1D access lies a register that says neither row 0 nor the middle.
    for (uint32_t lane = 0; lane < kLanes; ++lane) in.s1[lane] = 0x41200000u + lane;
    return in;
}

// Runs `op` over the lanes and returns v1 of each.
std::vector<uint32_t> run(const std::vector<uint32_t>& op, const LaneInputs& in,
                          const ShaderResource& image, uint32_t wave) {
    static std::vector<std::unique_ptr<std::vector<uint32_t>>> buffers;
    buffers.push_back(std::make_unique<std::vector<uint32_t>>(lane_buffer(in)));
    auto& buffer = *buffers.back();
    LaneProgram p = lane_program(op, kLanes, wave, true);
    p.table.resources[0].gpu_addr = reinterpret_cast<uint64_t>(buffer.data());
    p.table.resources.push_back(image);
    p.config.user_sgprs.resize(32);
    const uint64_t address = lane_harness_address();
    ComputeItem item;
    item.spirv = recompile_compute(p.code.data(), p.code.size(), &p.table, p.config,
                                   {RecompileDiagnosticStage::Compute, address});
    if (item.spirv.empty()) {
        ADD_FAILURE() << last_terminal_reject_reason(address);
        return std::vector<uint32_t>(kLanes);
    }
    item.user_sgprs = p.config.user_sgprs;
    item.resources = std::make_shared<ShaderResourceTable>(p.table);
    item.code_addr = address;
    item.dispatch_index = static_cast<uint32_t>(buffers.size());
    item.command_order = uint64_t{item.dispatch_index} * 10;
    item.launch.threads_x = item.launch.local_x = kLanes;
    item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    if (!prosper::frontend::execute_live_compute_items({item})) ADD_FAILURE() << "dispatch failed";
    return {buffer.begin(), buffer.begin() + kLanes};
}

void expect_texels(const std::vector<uint32_t>& out, const LaneInputs& in, auto&& expected) {
    for (uint32_t lane = 0; lane < kLanes; ++lane)
        EXPECT_EQ(in.active[lane] ? std::bit_cast<float>(out[lane]) : 0.0f,
                  in.active[lane] ? expected(lane) : 0.0f)
            << "lane " << lane;
}

struct Case {
    uint32_t tile, wave;
};
constexpr Case kCases[] = {{kLinear, 64}, {kTiled, 64}, {kTiled, 32}};

TEST(IrImageOneRow, TheDescriptorIsA2dImage) {
    alignas(256) static std::array<uint8_t, 256> memory{};
    auto words = descriptor(memory.data(), kType1d, kLinear, kFormatR32Float);
    EXPECT_EQ(image_descriptor_dim(decode_image_descriptor(words.data())), 1u);
    words = descriptor(memory.data(), kType1dArray, kLinear, kFormatR32Float);
    EXPECT_EQ(image_descriptor_dim(decode_image_descriptor(words.data())), 5u);
    words[2] |= 1u << 14;   // two rows: not an image this models
    EXPECT_EQ(image_descriptor_dim(decode_image_descriptor(words.data())), 4u);
}

TEST(IrImageOneRow, EveryAddressOperandKeepsItsPlace) {
    using prosper::gpu::ir::kOneRowGradient;
    using prosper::gpu::ir::kOneRowY;
    using prosper::gpu::ir::one_row_guest_slot;
    const auto slots = [](uint32_t opcode, uint32_t count) {
        std::vector<int> out(count);
        for (uint32_t slot = 0; slot < count; ++slot) out[slot] = one_row_guest_slot(opcode, slot);
        return out;
    };
    EXPECT_EQ(slots(0x00, 3), (std::vector<int>{0, kOneRowY, 1}));   // x, layer
    EXPECT_EQ(slots(0x24, 4), (std::vector<int>{0, kOneRowY, 1, 2}));   // x, layer, level
    EXPECT_EQ(slots(0x25, 4), (std::vector<int>{0, 1, kOneRowY, 2}));   // bias, x, layer
    EXPECT_EQ(slots(0x2f, 3), (std::vector<int>{0, 1, kOneRowY}));   // reference, x
    EXPECT_EQ(slots(0x22, 7), (std::vector<int>{0, kOneRowGradient, 1, kOneRowGradient, 2, kOneRowY,
                                                3}));   // dx/dh, dx/dv, x, layer
    EXPECT_EQ(slots(0xa0, 2), (std::vector<int>{0, kOneRowY}));
}

TEST(IrImageOneRow, LoadsAndSamplesReadTheRow) {
    for (const auto [tile, wave] : kCases) {
        SCOPED_TRACE(testing::Message() << "tile " << tile << " wave " << wave);
        uint8_t* image = nullptr;
        const auto guest = guest_image(tile, true, image);
        const ShaderResource row =
            resource(descriptor(image, kType1d, tile, kFormatR32Float), ResourceClass::Texture);
        LaneInputs in = inputs();
        const auto x_of = [](uint32_t lane) { return (lane * 7 + 3) % kWidth; };
        const auto here = [&](uint32_t lane) { return texel(x_of(lane), 0); };
        for (uint32_t lane = 0; lane < kLanes; ++lane) in.s0[lane] = x_of(lane);
        expect_texels(run({mimg(0x00, 0), kOperands}, in, row, wave), in, here);
        for (uint32_t lane = 0; lane < kLanes; ++lane)
            in.s0[lane] = std::bit_cast<uint32_t>((static_cast<float>(x_of(lane)) + 0.5f) / kWidth);
        expect_texels(run({mimg(0x27, 0), kOperands}, in, row, wave), in, here);
        // IMAGE_SAMPLE_D [v2, v3, v5]: two zero derivatives, then x.
        in.s2 = in.s0;
        in.s0.assign(kLanes, 0);
        in.s1.assign(kLanes, 0);
        expect_texels(run({mimg(0x22, 0, 1), kOperands, 0x00000503u}, in, row, wave), in, here);
    }
}

TEST(IrImageOneRow, AnArrayKeepsItsLayer) {
    for (const auto [tile, wave] : kCases) {
        SCOPED_TRACE(testing::Message() << "tile " << tile << " wave " << wave);
        uint8_t* image = nullptr;
        const auto guest = guest_image(tile, true, image);
        const ShaderResource rows = resource(descriptor(image, kType1dArray, tile, kFormatR32Float),
                                             ResourceClass::Texture);
        LaneInputs in = inputs();
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
            in.s0[lane] = lane;
            in.s1[lane] = lane % kLayers;
        }
        expect_texels(run({mimg(0x00, 4), kOperands}, in, rows, wave), in,
                      [](uint32_t lane) { return texel(lane, lane % kLayers); });
    }
}

TEST(IrImageOneRow, StoresReachTheRowAndTheLayer) {
    for (const auto [tile, wave] : kCases)
        for (const bool array : {false, true}) {
            SCOPED_TRACE(testing::Message()
                         << "tile " << tile << " wave " << wave << " array " << array);
            uint8_t* image = nullptr;
            const auto guest = guest_image(tile, false, image);
            const ShaderResource target =
                resource(descriptor(image, array ? kType1dArray : kType1d, tile, kFormatR32Uint),
                         ResourceClass::StorageImage);
            LaneInputs in = inputs();
            for (uint32_t lane = 0; lane < kLanes; ++lane) {
                in.active[lane] = true;
                in.s0[lane] = lane;
                if (array) in.s1[lane] = lane % kLayers;
                in.old_d[lane] = 0xabc00000u + lane;   // v1, the stored value
            }
            run({mimg(0x08, array ? 4 : 0), kOperands}, in, target, wave);
            for (uint32_t layer = 0; layer < (array ? kLayers : 1u); ++layer) {
                std::array<uint32_t, kWidth> row{};
                detile_surface(reinterpret_cast<uint8_t*>(row.data()),
                               image + layer * guest->layer_bytes, kWidth, 1, tile, 0, 4);
                for (uint32_t x = 0; x < kWidth; ++x)
                    EXPECT_EQ(row[x], !array || x % kLayers == layer ? 0xabc00000u + x : 0u)
                        << "layer " << layer << " x " << x;
            }
        }
}

TEST(IrImageOneRow, AQueryBesideALoadAgreesOnTheView) {
    uint8_t* image = nullptr;
    const auto guest = guest_image(kLinear, true, image);
    const ShaderResource row =
        resource(descriptor(image, kType1d, kLinear, kFormatR32Uint), ResourceClass::Texture);
    LaneInputs in = inputs();
    for (uint32_t lane = 0; lane < kLanes; ++lane) in.s0[lane] = lane;
    // v[6:7] = size at level v6 = 0; v1 = texel; v1 += width; v1 += height.
    const auto out = run({0x7e0c0280u, mimg(0x0e, 0) | 0x300u, 0x00040606u, mimg(0x00, 0),
                          kOperands, 0x4a020306u, 0x4a020307u},
                         in, row, 64);
    for (uint32_t lane = 0; lane < kLanes; ++lane)
        if (in.active[lane])
            EXPECT_EQ(out[lane], std::bit_cast<uint32_t>(texel(lane, 0)) + kWidth + 1u);
}

}   // namespace

TEST(IrImageOneRow, OnlyAnImageOfOneRowTakesA1dInstruction) {
    prosper::gpu::Rdna2Inst load;
    load.fmt = prosper::gpu::Rdna2Format::MIMG;
    prosper::gpu::ShaderResource image{};
    image.img_dim = 1;
    image.height = 1;
    EXPECT_TRUE(prosper::gpu::ir::one_row_image_access(load, image));
    image.height = 2;
    EXPECT_FALSE(prosper::gpu::ir::one_row_image_access(load, image));
}
