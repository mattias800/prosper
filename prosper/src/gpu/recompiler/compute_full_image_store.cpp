#include "gpu/recompiler/compute_full_image_store.hpp"

#include "gpu/recompiler/compute_dispatch_launch.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_launch_vgprs.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <optional>

namespace prosper::gpu {
namespace {

constexpr int kFirstSpecialSgpr = 106, kExecLo = 126, kExecHi = 127;
constexpr uint32_t kSop1MovB32 = 0x03, kSop2LshlB32 = 0x1e;
constexpr uint32_t kVop1MovB32 = 0x01, kVop2LshlrevB32 = 0x1a, kVop2AddNcU32 = 0x25;
constexpr uint32_t kVop3LshlAddU32 = 0x346;
constexpr uint32_t kMimgStore = 0x08, kMimgStoreMip = 0x09;
constexpr uint32_t kMimgDim2d = 1, kMimgDim3d = 2, kMimgDim2dArray = 5;
// The widest result any memory instruction returns, status word included, rounded up.
constexpr int kWidestMemoryResult = 8;

// constant + sum(group[a] * group id a) + sum(local[a] * local id a), all modulo 2^32.
struct Linear {
    uint32_t constant = 0;
    std::array<uint32_t, 3> group{}, local{};
};
using Value = std::optional<Linear>;

Value shifted(const Value& v, const Value& amount) {
    if (!v || !amount || amount->group != Linear{}.group || amount->local != Linear{}.local)
        return std::nullopt;
    Linear out = *v;
    const uint32_t bits = amount->constant & 31u;
    out.constant <<= bits;
    for (uint32_t& c : out.group) c <<= bits;
    for (uint32_t& c : out.local) c <<= bits;
    return out;
}

Value sum(const Value& a, const Value& b) {
    if (!a || !b) return std::nullopt;
    Linear out = *a;
    out.constant += b->constant;
    for (size_t axis = 0; axis < 3; ++axis) {
        out.group[axis] += b->group[axis];
        out.local[axis] += b->local[axis];
    }
    return out;
}

// The registers of one thread. Every invocation of every group runs the same walk.
class Registers {
public:
    explicit Registers(const ComputeShaderConfig& config) {
        size_t next = config.user_sgprs.size();
        const bool enabled[3] = {config.tgid_x_en, config.tgid_y_en, config.tgid_z_en};
        for (size_t axis = 0; axis < 3; ++axis) {
            if (!enabled[axis] || next >= sgpr_.size()) continue;
            Linear id;
            id.group[axis] = 1;
            sgpr_[next++] = id;
        }
        for (const LaunchVgpr& launch : compute_launch_vgprs(config.tidig_comp_cnt)) {
            if (launch.vgpr >= vgpr_.size() || launch.field >= 3) continue;
            Linear id;
            id.local[launch.field] = 1;
            vgpr_[launch.vgpr] = id;
        }
    }

    Value read(const Rdna2Inst& in, size_t source) const {
        const Operand& operand = in.src[source];
        if (in.src_neg[source] || in.src_abs[source]) return std::nullopt;
        switch (operand.kind) {
            case OperandKind::SGPR: return at(sgpr_, operand.value);
            case OperandKind::VGPR: return at(vgpr_, operand.value);
            case OperandKind::InlineInt:
                return Linear{static_cast<uint32_t>(operand.value), {}, {}};
            case OperandKind::Literal:
                return in.has_literal ? Value(Linear{in.literal, {}, {}}) : std::nullopt;
            default: return std::nullopt;
        }
    }
    Value vector(int reg) const { return at(vgpr_, reg); }
    bool scalars_untouched(int base, int count) const {
        return base >= 0 && base + count <= kFirstSpecialSgpr &&
               std::none_of(written_.begin() + base, written_.begin() + base + count,
                            [](bool w) { return w; });
    }
    void write_scalar(int reg, const Value& value) {
        if (reg < 0 || reg >= kFirstSpecialSgpr) return;
        sgpr_[static_cast<size_t>(reg)] = value;
        written_[static_cast<size_t>(reg)] = true;
    }
    void write_vector(int reg, const Value& value) {
        if (reg >= 0 && reg < static_cast<int>(vgpr_.size()))
            vgpr_[static_cast<size_t>(reg)] = value;
    }

private:
    template <size_t N>
    static Value at(const std::array<Value, N>& file, int reg) {
        return reg >= 0 && reg < static_cast<int>(N) ? file[static_cast<size_t>(reg)]
                                                     : std::nullopt;
    }
    std::array<Value, kFirstSpecialSgpr> sgpr_{};
    std::array<bool, kFirstSpecialSgpr> written_{};
    std::array<Value, 256> vgpr_{};
};

// The address arithmetic followed exactly. Everything else makes its destination unknown.
Value computed(const Rdna2Inst& in, const Registers& regs) {
    if (in.has_modifier || in.has_sdwa || in.has_dpp || in.clamp || in.omod) return std::nullopt;
    if ((in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1MovB32) ||
        (in.fmt == Rdna2Format::VOP1 && in.opcode == kVop1MovB32))
        return regs.read(in, 0);
    if (in.fmt == Rdna2Format::SOP2 && in.opcode == kSop2LshlB32)
        return shifted(regs.read(in, 0), regs.read(in, 1));
    if (in.fmt == Rdna2Format::VOP2 && in.opcode == kVop2LshlrevB32)
        return shifted(regs.read(in, 1), regs.read(in, 0));
    if (in.fmt == Rdna2Format::VOP2 && in.opcode == kVop2AddNcU32)
        return sum(regs.read(in, 0), regs.read(in, 1));
    if (in.fmt == Rdna2Format::VOP3 && in.opcode == kVop3LshlAddU32)
        return sum(shifted(regs.read(in, 0), regs.read(in, 1)), regs.read(in, 2));
    return std::nullopt;
}

bool memory_format(Rdna2Format fmt) {
    return fmt == Rdna2Format::MIMG || fmt == Rdna2Format::MUBUF || fmt == Rdna2Format::MTBUF ||
           fmt == Rdna2Format::DS || fmt == Rdna2Format::FLAT;
}

// Runs one instruction that is not the store. A reason ends the proof: some thread might not reach
// the store, or the instruction's results are not known well enough to keep following registers.
const char* step(const Rdna2Inst& in, Registers& regs) {
    if (in.is_end) return "the program does not store to this image";
    const Rdna2InstructionEffects& effects = rdna2_instruction_effects(in);
    if (effects.control != Rdna2ControlFlow::None) return "a branch before the store";
    if (rdna2_escapes_decoded_effects(in) || rdna2_writes_m0_relative_vgpr(in))
        return "an indirect register write or jump before the store";
    bool exec = effects.exec != Rdna2ExecEffect::None ||
                (effects.implicit_writes & kRdna2ImplicitExec) ||
                effects.scalar_result.destination == Rdna2ScalarDestination::Exec ||
                (in.fmt == Rdna2Format::VOPC && vopc_is_cmpx(in.opcode));
    const Value value = computed(in, regs);
    for_each_scalar_write(in, [&](int base, uint32_t width) {
        const int end = base + static_cast<int>(width);
        exec |= base <= kExecHi && end > kExecLo;
        for (int reg = base; reg < end; ++reg)
            regs.write_scalar(reg, width == 1 ? value : std::nullopt);
    });
    if (exec) return "the thread mask changes before the store";
    if (memory_format(in.fmt)) {
        if (in.dst.kind == OperandKind::VGPR && effects.memory.access != Rdna2MemoryAccess::Store)
            for (int word = 0; word < kWidestMemoryResult; ++word)
                regs.write_vector(in.dst.value + word, std::nullopt);
        return effects.memory.described ? nullptr : "an unknown instruction before the store";
    }
    if (effects.describes_vector_result()) {
        const int words = in.dst.kind == OperandKind::VGPR ? effects.vdst_dwords : 0;
        for (int word = 0; word < words; ++word)
            regs.write_vector(in.dst.value + word, words == 1 ? value : std::nullopt);
        if (effects.writes_src0 && in.src[0].kind == OperandKind::VGPR)
            regs.write_vector(in.src[0].value, std::nullopt);
        return nullptr;
    }
    return effects.known() ? nullptr : "an unknown instruction before the store";
}

// The image the recompiler binds for this store, where its key alone decides that.
const ShaderResource* store_target(const Rdna2Inst& in, const Registers& regs,
                                   const ShaderResourceTable& resources) {
    constexpr auto kStorage = ImageResourceRequirement::StorageOnly;
    if (const ShaderResource* found = resources.image_by_fetch_pc(in.pc, kStorage)) return found;
    if (in.src[1].kind != OperandKind::SGPR || !regs.scalars_untouched(in.src[1].value, 8))
        return nullptr;
    return resources.image_by_sgpr_base(static_cast<uint32_t>(in.src[1].value), kStorage);
}

const char* store_shape_gap(const Rdna2Inst& in) {
    if (in.opcode != kMimgStore || (in.mimg_dim != kMimgDim3d && in.mimg_dim != kMimgDim2d) ||
        in.mimg_dmask != 0xfu || in.mimg_a16 || in.mimg_d16 || in.mimg_r128 || in.mimg_tfe ||
        in.mimg_lwe || in.mimg_reserved)
        return "the store is not a plain four-component 2D or 3D store";
    return nullptr;
}

// Whether a store with two or three coordinates can reach all of the image.
const char* image_shape_gap(const Rdna2Inst& in, const ShaderResource& image) {
    const bool flat = (image.img_dim == kMimgDim2d || image.img_dim == kMimgDim2dArray) &&
                      image.depth <= 1;
    if ((in.mimg_dim == kMimgDim3d ? image.img_dim != kMimgDim3d : !flat) ||
        image.declared_mip_levels != 1 || image.in_mip_tail || image.sample_count > 1)
        return "the image is not one complete level";
    return nullptr;
}

const char* coordinate_gap(const Rdna2Inst& in, const Registers& regs,
                           const ComputeShaderConfig& config, const ShaderResource& image) {
    const uint32_t local[3] = {config.local_x, config.local_y, config.local_z};
    const uint32_t extent[3] = {image.width, image.height, image.depth};
    const auto& groups = config.dispatch_launch.dimensions;
    bool axis_used[3] = {};
    for (uint32_t c = 0; c < (in.mimg_dim == kMimgDim3d ? 3u : 2u); ++c) {
        const Value coordinate = regs.vector(rdna2_mimg_address_vgpr(in, c));
        if (!coordinate || coordinate->constant)
            return "a coordinate is not the thread's own position";
        size_t axis = 3;
        for (size_t a = 0; a < 3; ++a) {
            if (!coordinate->group[a] && !coordinate->local[a]) continue;
            if (axis != 3) return "a coordinate mixes two axes";
            axis = a;
        }
        if (axis == 3 || axis_used[axis] || coordinate->group[axis] != local[axis] ||
            coordinate->local[axis] != 1)
            return "a coordinate is not the thread's own position";
        axis_used[axis] = true;
        if (uint64_t{groups[axis]} * local[axis] < extent[c])
            return "too few groups for the image's size";
    }
    return nullptr;
}

}   // namespace

const char* compute_full_image_store_gap(std::span<const Rdna2Inst> program,
                                         const ComputeShaderConfig& config,
                                         const ShaderResourceTable& resources, uint32_t binding) {
    if (!compute_dispatch_has_complete_groups(config))
        return "the dispatch may have partial groups";
    Registers regs(config);
    const char* store_gap = nullptr;   // why an earlier store to this image was not enough
    for (const Rdna2Inst& in : program) {
        if (in.fmt == Rdna2Format::MIMG &&
            (in.opcode == kMimgStore || in.opcode == kMimgStoreMip)) {
            const ShaderResource* image = store_target(in, regs, resources);
            if (!image || image->binding != binding) continue;
            const char* gap = store_shape_gap(in);
            if (!gap) gap = image_shape_gap(in, *image);
            if (!gap) gap = coordinate_gap(in, regs, config, *image);
            if (!gap) return nullptr;
            store_gap = gap;
            continue;
        }
        if (const char* gap = step(in, regs)) return store_gap ? store_gap : gap;
    }
    return store_gap ? store_gap : "the program does not store to this image";
}

}   // namespace prosper::gpu
