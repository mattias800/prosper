// The existing CUBE face clamp/round and vertical-stack transform, defined once for evaluation
// and emission. FMin/FMax intentionally retain the old GLSL instructions (not NMin/NMax).
#include "gpu/recompiler/ir/ops/image_cube_coordinates.hpp"

#include "gpu/recompiler/ir/emit/spirv_emitter.hpp"

#include <bit>
#include <vector>

namespace prosper::gpu::ir {

ImageCubeCoordinateBlock build_image_cube_coordinates(uint32_t first_slot) {
    ImageCubeCoordinateBlock out;
    out.slots = {first_slot, first_slot + 1u, first_slot + 2u};
    Builder ir(out.block);
    const Value x = ir.input(Type::U32), y = ir.input(Type::U32), fid = ir.input(Type::U32);
    const Value one = ir.c32(std::bit_cast<uint32_t>(1.0f)),
                zero = ir.c32(std::bit_cast<uint32_t>(0.0f));
    const Value uf = ir.f32sub(x, one);
    const Value vf = ir.f32max(ir.f32min(ir.f32sub(y, one), one), zero);
    const Value layer =
        ir.f32roundeven(ir.f32max(ir.f32min(fid, ir.c32(std::bit_cast<uint32_t>(5.0f))), zero));
    const Value v6 = ir.f32mul(ir.f32add(layer, vf), ir.c32(std::bit_cast<uint32_t>(1.0f / 6.0f)));
    out.values = {uf, vf, layer, v6};
    return out;
}

std::array<Known, 4> eval_image_cube_coordinates(const std::array<Known, 3>& coordinates) {
    const auto built = build_image_cube_coordinates();
    const auto values = evaluate(built.block, coordinates);
    std::array<Known, 4> out{};
    for (size_t i = 0; i < out.size(); ++i) out[i] = values[built.values[i].index];
    return out;
}

std::array<uint32_t, 4> emit_image_cube_coordinates(SpirvCompute& b, uint32_t first_slot,
                                                    const ImageAddressSlotReader& read) {
    const auto built = build_image_cube_coordinates(first_slot);
    const auto ids = emit_spirv_resolving_inputs(
        b, built.block, [&](uint32_t slot) { return read(built.slots[slot]); });
    std::array<uint32_t, 4> out{};
    for (size_t i = 0; i < out.size(); ++i) out[i] = ids[built.values[i].index];
    return out;
}

namespace {

// The point of the unit cube that `x` and `y` name on `face`, an integral float from 0 to 5.
std::array<Value, 3> direction_on_face(Builder& ir, Value x, Value y, Value face) {
    const auto constant = [&](float value) { return ir.c32(std::bit_cast<uint32_t>(value)); };
    const Value one = constant(1.0f), minus_one = constant(-1.0f), zero = constant(0.0f);
    // A face spans [1, 2]; here -1 to 1. Beyond that would be another face.
    const auto on_face = [&](Value coordinate) {
        const Value position = ir.f32sub(ir.f32add(coordinate, coordinate), constant(3.0f));
        return ir.f32max(ir.f32min(position, one), minus_one);
    };
    const Value s = on_face(x), t = on_face(y);
    const Value minus_s = ir.f32sub(zero, s), minus_t = ir.f32sub(zero, t);
    const Value on_x = ir.f32lt(face, constant(2.0f)), on_z = ir.f32ge(face, constant(4.0f));
    const auto by_sign = [&](float negative_face, Value positive, Value negative) {
        return ir.select(ir.f32eq(face, constant(negative_face)), negative, positive);
    };
    // Faces are +x, -x, +y, -y, +z, -z.
    std::array<Value, 3> direction;
    direction[0] = ir.select(on_x, by_sign(1.0f, one, minus_one), by_sign(5.0f, s, minus_s));
    direction[1] = ir.select(ir.f32eq(face, constant(2.0f)), one,
                             ir.select(ir.f32eq(face, constant(3.0f)), minus_one, minus_t));
    direction[2] =
        ir.select(on_x, by_sign(1.0f, minus_s, s),
                  ir.select(on_z, by_sign(5.0f, one, minus_one), by_sign(3.0f, t, minus_t)));
    return direction;
}

} // namespace

ImageCubeDirectionBlock build_image_cube_direction(uint32_t first_slot) {
    ImageCubeDirectionBlock out;
    out.slots = {first_slot, first_slot + 1u, first_slot + 2u};
    Builder ir(out.block);
    const auto constant = [&](float value) { return ir.c32(std::bit_cast<uint32_t>(value)); };
    const Value x = ir.input(Type::U32), y = ir.input(Type::U32), face_id = ir.input(Type::U32);
    const Value face =
        ir.f32roundeven(ir.f32max(ir.f32min(face_id, constant(5.0f)), constant(0.0f)));
    out.direction = direction_on_face(ir, x, y, face);
    return out;
}

std::array<Known, 3> eval_image_cube_direction(const std::array<Known, 3>& coordinates) {
    const auto built = build_image_cube_direction();
    const auto values = evaluate(built.block, coordinates);
    std::array<Known, 3> out{};
    for (size_t i = 0; i < out.size(); ++i) out[i] = values[built.direction[i].index];
    return out;
}

std::array<uint32_t, 3> emit_image_cube_direction(SpirvCompute& b, uint32_t first_slot,
                                                  const ImageAddressSlotReader& read) {
    const auto built = build_image_cube_direction(first_slot);
    const auto ids = emit_spirv_resolving_inputs(
        b, built.block, [&](uint32_t slot) { return read(built.slots[slot]); });
    std::array<uint32_t, 3> out{};
    for (size_t i = 0; i < out.size(); ++i) out[i] = ids[built.direction[i].index];
    return out;
}

ImageCubeArrayCoordinateBlock build_image_cube_array_coordinates(uint32_t first_slot) {
    ImageCubeArrayCoordinateBlock out;
    out.slots = {first_slot, first_slot + 1u, first_slot + 2u};
    Builder ir(out.block);
    const auto constant = [&](float value) { return ir.c32(std::bit_cast<uint32_t>(value)); };
    const Value x = ir.input(Type::U32), y = ir.input(Type::U32), face_id = ir.input(Type::U32);
    const Value id = ir.f32roundeven(ir.f32max(face_id, constant(0.0f)));
    const Value cube = ir.f32floor(ir.f32mul(id, constant(0.125f)));
    const Value face = ir.f32min(ir.f32sub(id, ir.f32mul(cube, constant(8.0f))), constant(5.0f));
    const auto direction = direction_on_face(ir, x, y, face);
    out.values = {direction[0], direction[1], direction[2], cube};
    return out;
}

std::array<Known, 4> eval_image_cube_array_coordinates(const std::array<Known, 3>& coordinates) {
    const auto built = build_image_cube_array_coordinates();
    const auto values = evaluate(built.block, coordinates);
    std::array<Known, 4> out{};
    for (size_t i = 0; i < out.size(); ++i) out[i] = values[built.values[i].index];
    return out;
}

std::array<uint32_t, 4> emit_image_cube_array_coordinates(SpirvCompute& b, uint32_t first_slot,
                                                          const ImageAddressSlotReader& read) {
    const auto built = build_image_cube_array_coordinates(first_slot);
    const auto ids = emit_spirv_resolving_inputs(
        b, built.block, [&](uint32_t slot) { return read(built.slots[slot]); });
    std::array<uint32_t, 4> out{};
    for (size_t i = 0; i < out.size(); ++i) out[i] = ids[built.values[i].index];
    return out;
}

} // namespace prosper::gpu::ir
