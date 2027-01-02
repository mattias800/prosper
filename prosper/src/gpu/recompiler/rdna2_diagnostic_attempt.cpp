#include "gpu/recompiler/rdna2_diagnostic_attempt.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <utility>
#include <optional>
#include <vector>
#include <cstdint>
#include <cassert>

namespace prosper::gpu {
namespace {
thread_local std::vector<DeferredRecompileDiagnostic>* pending = nullptr;

// The records that log_recompile_diagnostic keeps as the reason of a refusal.
bool is_reason(const DeferredRecompileDiagnostic& record) {
    return record.terminal_only || (record.role && *record.role != "consequent");
}
}   // namespace

std::string pending_reject_reason(uint64_t program_address) {
    if (!pending) return last_terminal_reject_reason(program_address);
    const auto last = std::find_if(pending->rbegin(), pending->rend(), [&](const auto& record) {
        return is_reason(record) && record.context.program_address == program_address;
    });
    return last == pending->rend() ? std::string() : last->tag + " " + last->payload;
}

RecompileDiagnosticAttempt::RecompileDiagnosticAttempt()
    : previous_(std::exchange(pending, &records_)) {}

RecompileDiagnosticAttempt::~RecompileDiagnosticAttempt() {
    discard();
}

void RecompileDiagnosticAttempt::discard() {
    if (!active_) return;
    assert(pending == &records_);
    pending = previous_;
    active_ = false;
    records_.clear();
}

void RecompileDiagnosticAttempt::commit() {
    if (!active_) return;
    assert(pending == &records_);
    pending = previous_;
    active_ = false;
    for (const auto& record : records_)
        if (record.terminal_only)
            record_terminal_reject_reason(record.context.program_address, record.tag.c_str(),
                                          record.payload.c_str());
        else
            log_recompile_diagnostic(record.context, record.tag.c_str(),
                                     record.role ? record.role->c_str() : nullptr, "%s",
                                     record.payload.c_str());
    records_.clear();
}

void RecompileDiagnosticAttempt::replace_with(RecompileDiagnosticAttempt& selected) {
    assert(active_ && selected.active_ && selected.previous_ == &records_);
    assert(pending == &selected.records_);
    records_.clear();
    selected.commit();
    commit();
}

void RecompileDiagnosticAttempt::say_again(
    const std::vector<DeferredRecompileDiagnostic>& records) {
    assert(active_ && pending == &records_);
    records_.insert(records_.end(), records.begin(), records.end());
}

void RecompileDiagnosticAttempt::note_failed_retry(const char* name,
                                                   const RecompileDiagnosticAttempt& retry) {
    const auto why = std::find_if(retry.records_.rbegin(), retry.records_.rend(), is_reason);
    const auto ours = std::find_if(records_.rbegin(), records_.rend(), is_reason);
    if (why == retry.records_.rend() || ours == records_.rend()) return;
    ours->payload += std::string(" retry=") + name + "[" + why->tag + " " + why->payload + "]";
}

bool defer_recompile_diagnostic(const RecompileDiagnosticContext& context, const char* tag,
                                const char* role, const char* payload) {
    if (!pending) return false;
    pending->push_back({context, tag ? tag : "",
                        role ? std::optional<std::string>(role) : std::nullopt,
                        payload ? payload : ""});
    return true;
}

bool defer_terminal_reject_reason(uint64_t address, const char* tag, const char* payload) {
    if (!pending) return false;
    pending->push_back({{RecompileDiagnosticStage::Standalone, address},
                        tag ? tag : "",
                        std::nullopt,
                        payload ? payload : "",
                        true});
    return true;
}
} // namespace prosper::gpu
