#include "gpu/recompiler/rdna2_active_vector_words.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"

namespace prosper::gpu {
namespace {
constexpr int kAddtidSpillWordBase = 0x10000;   // DS offsets are 16 bits, VGPR numbers are 8
constexpr int kM0 = 124;
}   // namespace

// The constant `in` moves into M0, when it is a plain move of one.
std::optional<uint32_t> constant_m0_write(const Rdna2Inst& in) {
    if (in.fmt == Rdna2Format::SOPK && in.opcode == kSopkOpcodeMovkI32 && in.dst.value == kM0)
        return static_cast<uint32_t>(in.simm16);   // decoded sign-extended
    if (in.fmt != Rdna2Format::SOP1 || in.opcode != 0x03 || in.dst.value != kM0)   // S_MOV_B32
        return std::nullopt;
    if (in.src[0].kind == OperandKind::InlineInt) return static_cast<uint32_t>(in.src[0].value);
    if (in.src[0].kind == OperandKind::Literal) return in.literal;
    return std::nullopt;
}

int addtid_spill_word(const Rdna2Inst& in) {
    if (in.fmt != Rdna2Format::DS || in.ds_gds || (in.opcode != 0xb0 && in.opcode != 0xb1))
        return -1;
    return addtid_spill_word(in.literal);
}

int addtid_spill_word(uint32_t offset) {
    return kAddtidSpillWordBase + static_cast<int>(offset & 0xffffu);
}

void restore_active_vector_words(const std::set<int>& current, RegState& state) {
    if (!state.exec) return;
    for (int word : current) {
        const auto value = state.vreg.find(word);
        const auto mark = state.vreg_source_marks.find(word);
        if (value == state.vreg.end() || !value->second || mark == state.vreg_source_marks.end())
            continue;
        if (mark->second.placeholder && mark->second.hard &&
            !vector_word_defined_in_exec(state, mark->second,
                                         state.exec))   // or it names more lanes
            mark->second.outside_exec = state.exec;
    }
    const auto m0 = state.sreg.find(kM0);
    if (m0 == state.sreg.end()) return;
    for (auto& [key, mark] : state.lds_addtid_marks)
        if (key >> 32 == m0->second && mark.placeholder && mark.hard &&
            current.contains(addtid_spill_word(static_cast<uint32_t>(key))) &&
            !vector_word_defined_in_exec(state, mark, state.exec))   // or it names more lanes
            mark.outside_exec = state.exec;
}

void restore_active_vector_instruction(const std::map<uint32_t, std::set<int>>& after,
                                       const Rdna2Inst& in, RegState& state) {
    if (const auto facts = after.find(in.pc); facts != after.end())
        restore_active_vector_words(facts->second, state);
}

}   // namespace prosper::gpu
