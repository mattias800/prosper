// Static EXEC consumption and recovery of equal guest values; see exec_relation_consumer.hpp.
#include "gpu/recompiler/ir/cfg/exec_relation_consumer.hpp"
#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace prosper::gpu::ir::cfg {
namespace {
thread_local ExecRelationScope* g_scope = nullptr;
thread_local ExecRelationCapture* g_capture = nullptr;

template <class T>
T take_equal(std::optional<T> answer, T by_id, ExecRelationCounts* counts) {
    if (counts) {
        if (!answer)
            ++counts->unmapped;
        else if (*answer == by_id)
            ++counts->equal;
        else
            ++counts->differs;
    }
    return answer && *answer == by_id ? *answer : by_id;
}
}   // namespace

ExecRelationCapture::ExecRelationCapture(Mode mode) : mode(mode), previous_(g_capture) {
    g_capture = this;
}
ExecRelationCapture::~ExecRelationCapture() {
    g_capture = previous_;
}
ExecRelationCapture* ExecRelationCapture::active() {
    return g_capture;
}

bool ExecRelationCapture::withholds(ExecIdentityKind kind) const {
    return (kind == ExecIdentityKind::IdChurn && mode == Mode::DropIdChurn) ||
           (kind == ExecIdentityKind::SavedCopy && mode == Mode::DropSavedCopy) ||
           (kind == ExecIdentityKind::DispatchReload && mode == Mode::DropReload);
}

ExecRelationScope::ExecRelationScope(const SpirvCompute& builder)
    : builder_(builder), previous_(g_scope), next_id_(builder.next_id) {
    blocked_ = previous_ && previous_->blocked_;
    g_scope = this;
}
ExecRelationScope::~ExecRelationScope() {
    g_scope = previous_;
}
ExecRelationScope* ExecRelationScope::active() {
    return g_scope;
}

void ExecRelationScope::begin_program(const GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                                      bool dispatcher) {
    ins_.assign(ins.begin(), ins.end());
    index_of_pc_.clear();
    value_of_id_.clear();
    origin_of_id_.clear();
    matching_builder_ = false;
    next_id_ = builder_.next_id;
    // CONFIDENCE: MED in exec_values: WQM is modeled as a copy, while the ISA widens quads.
    // Keep the old consumer for any program containing it, even on a path not using that copy.
    allow_identity_ = !blocked_ && std::none_of(ins_.begin(), ins_.end(), [](const Rdna2Inst& in) {
        return in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeWqmB64;
    });
    if (!allow_identity_) withhold_identities();
    for (size_t i = 0; i < ins_.size(); ++i)
        index_of_pc_.emplace(ins_[i].pc, static_cast<uint32_t>(i));
    values_ = build_exec_values(cfg, ins_, {dispatcher});
}

void ExecRelationScope::note(uint32_t id, uint32_t value) {
    if (!id || value == kNone) return;
    const uint32_t origin = value;
    value = values_.representative(value);
    const auto [it, inserted] = value_of_id_.emplace(id, value);
    if (inserted) origin_of_id_.emplace(id, origin);
    if (!inserted && it->second != value) it->second = kNone;
}

void ExecRelationScope::observe(const SpirvCompute& b, const RegState& rs, const Rdna2Inst& in,
                                bool after) {
    matching_builder_ = &b == &builder_;
    if (!matching_builder_) return;
    if (b.next_id < next_id_) {
        value_of_id_.clear();
        origin_of_id_.clear();
    }
    next_id_ = b.next_id;
    pc_ = in.pc;
    const auto found = index_of_pc_.find(in.pc);
    if (found == index_of_pc_.end() || !(ins_[found->second] == in)) {
        matching_builder_ = false;
        return;
    }
    const uint32_t index = found->second;
    const uint32_t exec = after ? values_.exec_after[index] : values_.exec_before[index];
    if (exec == kNone) {
        matching_builder_ = false;
        return;
    }
    note(rs.exec, exec);
    if (!after) return;
    for (const auto& [location, value] : values_.defined[index]) {
        if (location == kExecLocation) continue;
        if (location == kVccLocation) note(rs.vcc, value);
        const auto saved = rs.sreg_bool.find(location);
        if (saved != rs.sreg_bool.end()) note(saved->second, value);
    }
}

uint32_t ExecRelationScope::value_of(uint32_t id) const {
    const auto found = value_of_id_.find(id);
    return found == value_of_id_.end() ? kNone : found->second;
}

uint32_t ExecRelationScope::id_of(uint32_t value) const {
    const uint32_t representative = values_.representative(value);
    for (const auto& [id, mapped] : value_of_id_)
        if (mapped != kNone && mapped == representative) return id;
    return 0;
}

std::optional<bool> ExecRelationScope::within(uint32_t reader, uint32_t owner) const {
    const uint32_t r = value_of(reader), o = value_of(owner);
    if (r == kNone || o == kNone) return std::nullopt;
    return values_.within(r, o);
}

std::optional<ExecPartition> ExecRelationScope::complement(uint32_t value) const {
    const uint32_t mapped = value_of(value);
    if (mapped == kNone) return std::nullopt;
    const ExecComplement fact = values_.complement(mapped);
    if (!fact.present()) return ExecPartition{};
    const uint32_t whole = id_of(fact.whole), part = id_of(fact.part);
    if (!whole || !part) return std::nullopt;
    return ExecPartition{{whole, part}};
}

// Classification follows alias links only. It never follows subset_of, including the static
// pass's induction edge at a loop phi. A reload wins over a saved move that copies that reload.
ExecIdentityKind ExecRelationScope::identity_kind(uint32_t value) const {
    bool copied = false;
    for (int hop = 0; hop < 64 && value < values_.values.size(); ++hop) {
        const ExecValue& current = values_.values[value];
        if (current.kind == ExecValue::Kind::DispatchReload)
            return ExecIdentityKind::DispatchReload;
        copied |= current.same_as != kNone && current.inst < ins_.size() &&
                  ins_[current.inst].fmt == Rdna2Format::SOP1 &&
                  ins_[current.inst].opcode == kSop1OpcodeMovB64;
        value = current.same_as;
    }
    return copied ? ExecIdentityKind::SavedCopy : ExecIdentityKind::IdChurn;
}

std::optional<ExecIdentityKind> ExecRelationScope::equal_identity(uint32_t reader,
                                                                  uint32_t owner) const {
    if (reader == owner || !allow_identity_ || !matching_builder_) return std::nullopt;
    const uint32_t r = value_of(reader), o = value_of(owner);
    if (r == kNone || r != o) return std::nullopt;
    const auto ri = origin_of_id_.find(reader), oi = origin_of_id_.find(owner);
    if (ri == origin_of_id_.end() || oi == origin_of_id_.end()) return std::nullopt;
    return std::max(identity_kind(ri->second), identity_kind(oi->second));
}

// A WQM copy or a missing dispatcher edge makes this emission's identity model insufficient.
// Its enclosing and later nested routes must not borrow identities from that same model.
void ExecRelationScope::withhold_identities() {
    for (auto* scope = this; scope; scope = scope->previous_) {
        scope->allow_identity_ = false;
        scope->blocked_ = true;
    }
}

bool guarded_exec_within(uint32_t reader, uint32_t owner, bool by_id) {
    std::optional<bool> answer = g_scope ? g_scope->within(reader, owner) : std::nullopt;
    if (g_capture && g_capture->mode == ExecRelationCapture::Mode::Withhold) answer.reset();
    if (g_capture && g_capture->mode == ExecRelationCapture::Mode::Corrupt && answer)
        answer = !*answer;
    const bool equal = take_equal(answer, by_id, g_capture ? &g_capture->within : nullptr);
    if (by_id || !answer || !*answer || !g_scope) return equal;
    const auto identity = g_scope->equal_identity(reader, owner);
    if (!identity) return equal;
    const bool admitted = !g_capture || !g_capture->withholds(*identity);
    if (g_capture) g_capture->record({*identity, g_scope->pc(), reader, owner, admitted});
    return admitted || equal;
}

ExecPartition guarded_exec_complement(uint32_t value, ExecPartition by_id) {
    std::optional<ExecPartition> answer = g_scope ? g_scope->complement(value) : std::nullopt;
    if (g_capture && g_capture->mode == ExecRelationCapture::Mode::Withhold) answer.reset();
    if (g_capture && g_capture->mode == ExecRelationCapture::Mode::Corrupt && answer)
        answer = *answer ? ExecPartition{} : ExecPartition{{0u, 0u}};
    return take_equal(answer, by_id, g_capture ? &g_capture->complement : nullptr);
}

}   // namespace prosper::gpu::ir::cfg
