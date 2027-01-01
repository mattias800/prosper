#include "gpu/execute/constant_store.hpp"

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/memory/guest_readable.hpp"
#include "gpu/memory/known_fills.hpp"
#include "host/memory/gpu_completion.hpp"

#include <algorithm>
#include <cstring>
#include <map>

namespace prosper::gpu {
namespace {
using Word = ConstantStore::Word;

// What a register holds.
struct Value {
    enum class Kind : uint8_t {
        Input,   // what the SGPR held at launch
        Word,
        GroupStart,   // workgroup * 64
        Thread,   // within its workgroup
        Index,   // workgroup * 64 + thread, and `first` if there is one
    } kind = Kind::Input;
    uint32_t group_sgpr = 0;
    Word word;   // of a Word, or `first` of an Index
    bool has_first = false;
};
constexpr int kNull = 125;
constexpr uint32_t kThreadsLog2 = 6;

class Reader {
public:
    std::optional<ConstantStore> read(std::span<const Rdna2Inst> program) {
        vgprs_[0] = {.kind = Value::Kind::Thread};
        if (program.empty() || !program.back().is_end) return std::nullopt;
        end_ = program.back().pc;
        for (const Rdna2Inst& in : program) {
            if (in.is_end) break;
            if (!step(in)) return std::nullopt;
        }
        return stored_ ? std::optional(out_) : std::nullopt;
    }

private:
    static std::optional<int> sgpr(const Operand& op) {
        if (op.kind == OperandKind::SGPR) return op.value;
        if (op.kind == OperandKind::Special && (op.value == 106 || op.value == 107))
            return op.value;
        return std::nullopt;
    }
    std::optional<Value> value(const Rdna2Inst& in, const Operand& op) const {
        const auto constant = [](uint32_t bits) {
            return Value{.kind = Value::Kind::Word, .word = {.value = bits}};
        };
        if (op.kind == OperandKind::InlineInt) return constant(static_cast<uint32_t>(op.value));
        if (op.kind == OperandKind::Literal) return constant(in.literal);
        if (op.kind == OperandKind::VGPR) {
            const auto found = vgprs_.find(op.value);
            return found == vgprs_.end() ? std::nullopt : std::optional(found->second);
        }
        const auto number = sgpr(op);
        if (!number) return std::nullopt;
        const auto found = sgprs_.find(*number);
        if (found != sgprs_.end()) return found->second;
        Value input{.kind = Value::Kind::Input, .group_sgpr = static_cast<uint32_t>(*number)};
        input.word = {.kind = Word::Kind::UserSgpr, .value = static_cast<uint32_t>(*number)};
        return *number < 106 ? std::optional(input) : std::nullopt;
    }
    static std::optional<Word> as_word(const std::optional<Value>& value) {
        if (!value || (value->kind != Value::Kind::Word && value->kind != Value::Kind::Input))
            return std::nullopt;
        return value->word;
    }
    // A descriptor is where it was at launch.
    std::optional<uint32_t> descriptor(const Operand& op) const {
        const auto first = sgpr(op);
        if (!first || *first + 3 >= 106) return std::nullopt;
        for (int i = 0; i < 4; ++i)
            if (sgprs_.contains(*first + i)) return std::nullopt;
        return static_cast<uint32_t>(*first);
    }
    std::optional<Value> shifted_group(const std::optional<Value>& base) const {
        if (!base || base->kind != Value::Kind::Input) return std::nullopt;
        return Value{.kind = Value::Kind::GroupStart, .group_sgpr = base->group_sgpr};
    }
    static std::optional<Value> sum(std::span<const std::optional<Value>> terms) {
        std::optional<Value> group;
        std::optional<Word> first;
        bool thread = false;
        for (const auto& term : terms) {
            if (!term) return std::nullopt;
            if (term->kind == Value::Kind::GroupStart && !group) {
                group = term;
            } else if (term->kind == Value::Kind::Thread && !thread) {
                thread = true;
            } else if (const auto word = as_word(term); word && !first) {
                first = word;
            } else {
                return std::nullopt;
            }
        }
        if (!group || !thread) return std::nullopt;
        group->kind = Value::Kind::Index;
        group->has_first = first.has_value();
        if (first) group->word = *first;
        return group;
    }
    static bool is_six(const Operand& op) {
        return op.kind == OperandKind::InlineInt && op.value == int(kThreadsLog2);
    }
    bool set(std::map<int, Value>& registers, int number, const std::optional<Value>& to) {
        if (!to) return false;
        registers[number] = *to;
        return true;
    }

    bool step(const Rdna2Inst& in) {
        if (in.has_modifier || in.has_sdwa || in.has_dpp || in.clamp || in.omod) return false;
        if (std::ranges::any_of(in.src_neg, std::identity{}) ||
            std::ranges::any_of(in.src_abs, std::identity{}))
            return false;
        switch (in.fmt) {
            case Rdna2Format::SOPP: return flow(in);
            case Rdna2Format::SOP1:   // s_mov_b32
                return in.opcode == 0x03u && in.dst.kind == OperandKind::SGPR &&
                       set(sgprs_, in.dst.value, value(in, in.src[0]));
            case Rdna2Format::SOP2:   // s_lshl_b32
                return in.opcode == 0x1eu && in.dst.kind == OperandKind::SGPR && !stored_ &&
                       is_six(in.src[1]) &&
                       set(sgprs_, in.dst.value, shifted_group(value(in, in.src[0])));
            case Rdna2Format::SMEM: return load(in);
            case Rdna2Format::VOP1:   // v_mov_b32
                return in.opcode == 0x01u && in.dst.kind == OperandKind::VGPR &&
                       set(vgprs_, in.dst.value, value(in, in.src[0]));
            case Rdna2Format::VOP3: return add(in);
            case Rdna2Format::VOPC: return keep_below(in);
            case Rdna2Format::MUBUF: return store(in);
            default: return false;
        }
    }
    bool flow(const Rdna2Inst& in) const {
        switch (in.opcode) {
            case 0x00u:   // s_nop
            case 0x0cu:   // s_waitcnt
            case 0x20u:   // s_inst_prefetch
                return true;
            case 0x08u:   // s_cbranch_execz: a wave without threads skips the store
                return in.pc + 1 + static_cast<uint32_t>(in.simm16) == end_;
            default: return false;
        }
    }
    bool load(const Rdna2Inst& in) {
        if (in.opcode < 0x08u || in.opcode > 0x0cu || in.dst.kind != OperandKind::SGPR ||
            in.src[1].kind != OperandKind::Special || in.src[1].value != kNull ||
            static_cast<int32_t>(in.literal) < 0 || in.literal % 4)
            return false;
        const auto from = descriptor(in.src[0]);
        if (!from) return false;
        for (uint32_t i = 0; i < 1u << (in.opcode - 0x08u); ++i)
            sgprs_[in.dst.value + static_cast<int>(i)] = {.kind = Value::Kind::Word,
                                                          .word = {.kind = Word::Kind::Buffer,
                                                                   .value = in.literal + 4 * i,
                                                                   .descriptor = *from}};
        return true;
    }
    bool add(const Rdna2Inst& in) {
        if (in.dst.kind != OperandKind::VGPR) return false;
        const auto a = value(in, in.src[0]), b = value(in, in.src[1]), c = value(in, in.src[2]);
        if (in.opcode == 0x346u && is_six(in.src[1]))   // v_lshl_add_u32
            return set(vgprs_, in.dst.value, sum(std::array{shifted_group(a), c}));
        if (in.opcode == 0x36du)   // v_add3_u32
            return set(vgprs_, in.dst.value, sum(std::array{a, b, c}));
        return false;
    }
    bool keep_below(const Rdna2Inst& in) {
        const auto index = value(in, in.src[1]);
        const auto limit = as_word(value(in, in.src[0]));
        if (in.opcode != 0xd4u || stored_ || out_.limit || !limit || !index ||   // v_cmpx_gt_u32
            index->kind != Value::Kind::Index)
            return false;
        limited_ = index;
        out_.limit = limit;
        return true;
    }
    bool store(const Rdna2Inst& in) {
        if (in.opcode >= 0x04u && in.opcode <= 0x07u) {   // buffer_store_format_x .. xyzw
            out_.words = in.opcode - 0x03u;
            out_.formatted = true;
        } else if (in.opcode >= 0x1cu && in.opcode <= 0x1fu) {   // dword, x2, x4, x3
            out_.words = std::array{1u, 2u, 4u, 3u}[in.opcode - 0x1cu];
        } else {
            return false;
        }
        constexpr uint32_t kOnlyIndexed = 0x2000u;   // IDXEN, no OFFEN, no offset
        const auto index = value(in, in.src[0]);
        const auto target = descriptor(in.src[1]);
        if (stored_ || in.literal != kOnlyIndexed || in.mubuf_lds || in.mubuf_tfe ||
            in.src[2].kind != OperandKind::InlineInt || in.src[2].value || !target || !index ||
            index->kind != Value::Kind::Index || in.dst.kind != OperandKind::VGPR)
            return false;
        if (limited_ &&
            (limited_->group_sgpr != index->group_sgpr || limited_->has_first != index->has_first ||
             !(limited_->word == index->word)))
            return false;
        for (uint32_t i = 0; i < out_.words; ++i) {
            const auto word =
                as_word(value(in, {OperandKind::VGPR, in.dst.value + static_cast<int>(i)}));
            if (!word) return false;
            out_.value[i] = *word;
        }
        out_.target = *target;
        out_.group_sgpr = index->group_sgpr;
        if (index->has_first) out_.first = index->word;
        stored_ = true;
        return true;
    }

    std::map<int, Value> sgprs_, vgprs_;
    std::optional<Value> limited_;
    ConstantStore out_;
    uint32_t end_ = 0;
    bool stored_ = false;
};

struct BufferDescriptor {
    uint64_t address = 0;
    uint32_t stride = 0, records = 0, format = 0, selectors = 0;
    bool plain = false;   // not swizzled, and no thread number added
};
std::optional<BufferDescriptor> buffer_descriptor(std::span<const uint32_t> user_sgprs,
                                                  uint32_t first) {
    if (first + 4 > user_sgprs.size()) return std::nullopt;
    const auto v = user_sgprs.subspan(first, 4);
    return BufferDescriptor{.address = v[0] | uint64_t{v[1] & 0xffffu} << 32,
                            .stride = (v[1] >> 16) & 0x3fffu,
                            .records = v[2],
                            .format = (v[3] >> 12) & 0x7fu,
                            .selectors = v[3] & 0xfffu,
                            .plain = !(v[1] >> 31) && !(v[3] & (1u << 23)) && v[3] >> 30 == 0};
}
std::optional<uint32_t> read_word(const Word& word, std::span<const uint32_t> user_sgprs) {
    if (word.kind == Word::Kind::Constant) return word.value;
    if (word.kind == Word::Kind::UserSgpr)
        return word.value < user_sgprs.size() ? std::optional(user_sgprs[word.value])
                                              : std::nullopt;
    const auto buffer = buffer_descriptor(user_sgprs, word.descriptor);
    if (!buffer) return std::nullopt;
    const uint64_t size = uint64_t{buffer->records} * std::max(buffer->stride, 1u);
    const uint64_t at = buffer->address + word.value;
    if (word.value + 4ull > size) return 0;   // as the hardware reads it
    if (host::pending_gpu_write(at, 4) || !guest_mapped_readable(at, 4)) return std::nullopt;
    uint32_t bits;
    std::memcpy(&bits, reinterpret_cast<const void*>(static_cast<uintptr_t>(at)), sizeof bits);
    return bits;
}
}   // namespace

std::optional<ConstantStore> constant_store(std::span<const Rdna2Inst> program) {
    constexpr size_t kLongest = 24;   // instructions; such programs have 5 to 14
    if (program.size() > kLongest) return std::nullopt;
    return Reader{}.read(program);
}

std::optional<GuestFill> guest_fill(const ConstantStore& store,
                                    std::span<const uint32_t> user_sgprs, uint32_t groups,
                                    uint32_t threads) {
    if (store.group_sgpr != user_sgprs.size()) return std::nullopt;
    const auto target = buffer_descriptor(user_sgprs, store.target);
    // CONFIDENCE: HIGH -- 20 and 22 are 32_UINT and 32_FLOAT, 75 and 77 the same of four words
    // (Gfx10BufferFormat): the stored bits reach memory as they are.
    const auto stores_bits = [&] {
        constexpr uint32_t kX = 4, kXyzw = 0xfac;
        if (store.words == 1)
            return (target->selectors & 7u) == kX && (target->format == 20 || target->format == 22);
        return store.words == 4 && target->selectors == kXyzw &&
               (target->format == 75 || target->format == 77);
    };
    if (!target || !target->plain || !target->address || target->address % 4 ||
        target->stride != store.words * 4 || (store.formatted && !stores_bits()))
        return std::nullopt;
    const auto word = read_word(store.value[0], user_sgprs);
    for (uint32_t i = 1; i < store.words; ++i)
        if (read_word(store.value[i], user_sgprs) != word) return std::nullopt;
    const auto first = store.first ? read_word(*store.first, user_sgprs) : std::optional(0u);
    const auto limit = store.limit ? read_word(*store.limit, user_sgprs) : std::optional(~0u);
    if (!word || !first || !limit) return std::nullopt;
    const uint64_t launched =
        std::min(uint64_t{groups} << kThreadsLog2, threads ? uint64_t{threads} : ~uint64_t{0});
    const uint64_t end = std::min({*first + launched, uint64_t{*limit}, uint64_t{target->records}});
    if (end <= *first) return std::nullopt;
    return GuestFill{.address = target->address + uint64_t{*first} * target->stride,
                     .bytes = (end - *first) * target->stride,
                     .word = *word};
}

void note_constant_store(const ComputeItem& item) {
    const auto& launch = item.launch;
    if (!item.constant_store || !item.recompile_config.tgid_x_en || launch.local_x != 64 ||
        launch.local_y != 1 || launch.local_z != 1 || launch.groups_y != 1 || launch.groups_z != 1)
        return;
    if (const auto fill =
            guest_fill(*item.constant_store, item.user_sgprs, launch.groups_x, launch.threads_x))
        note_known_fill(fill->address, fill->bytes, fill->word);
}

}   // namespace prosper::gpu
