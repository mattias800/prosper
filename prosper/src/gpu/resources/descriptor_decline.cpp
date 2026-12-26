#include "gpu/resources/descriptor_decline.hpp"

#include "gpu/agc/agc_shader_layout.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>

namespace prosper::gpu {
namespace {
constexpr size_t kSlots = 1u << 16;
constexpr uint32_t kMaxPc = 0xFFFF;
constexpr uint64_t kNoBuffer = 0x10000;   // the fold's lowest usable buffer base
constexpr uint64_t kMaxBuffer = 0x10000000;   // and its largest buffer

// Direct-mapped: a second use in the same slot replaces the first. `key` is 0 while a writer fills
// the slot, so a reader never pairs one use with the reason of another.
struct Slot {
    std::atomic<uint64_t> key{0};
    std::atomic<const char*> reason{nullptr};
    std::array<std::atomic<uint32_t>, 8> words{};
    std::atomic<uint32_t> count{0};
};
std::array<Slot, kSlots>& slots() {
    static auto* const value = new std::array<Slot, kSlots>;
    return *value;
}
uint64_t key_of(uint64_t program, uint32_t pc) {
    return (program << 16) | pc;
}
Slot& slot_of(uint64_t key) {
    return slots()[(key * 0x9E3779B97F4A7C15ull) >> 48];
}
thread_local uint64_t folded_program = 0, asked_program = 0;
}   // namespace

DescriptorDeclineAlias::DescriptorDeclineAlias(uint64_t folded, uint64_t asked)
    : folded_(folded_program), asked_(asked_program) {
    folded_program = folded;
    asked_program = asked;
}
DescriptorDeclineAlias::~DescriptorDeclineAlias() {
    folded_program = folded_;
    asked_program = asked_;
}

uint64_t descriptor_program_name(uint64_t program) {
    return program && program == folded_program ? asked_program : program;
}

void note_descriptor_decline(uint64_t program, uint32_t pc, std::span<const uint32_t> words,
                             const char* reason) {
    if (!program || pc > kMaxPc || !reason) return;
    program = descriptor_program_name(program);
    const uint64_t key = key_of(program, pc);
    Slot& slot = slot_of(key);
    if (slot.key.load(std::memory_order_relaxed) != key) slot.key.store(0);
    slot.reason.store(reason, std::memory_order_relaxed);
    const size_t count = std::min(words.size(), slot.words.size());
    for (size_t i = 0; i < count; ++i) slot.words[i].store(words[i], std::memory_order_relaxed);
    slot.count.store(static_cast<uint32_t>(count), std::memory_order_relaxed);
    slot.key.store(key, std::memory_order_release);
}

std::string descriptor_decline_text(uint64_t program, uint32_t pc) {
    const uint64_t key = key_of(program, pc);
    Slot& slot = slot_of(key);
    std::string text;
    if (program && pc <= kMaxPc && slot.key.load(std::memory_order_acquire) == key) {
        text = " (front end: ";
        const char* reason = slot.reason.load(std::memory_order_relaxed);
        text += reason ? reason : "unknown";
        const uint32_t count = slot.count.load(std::memory_order_relaxed);
        if (count) text += ", words";
        for (uint32_t i = 0; i < count; ++i) {
            char word[16];
            std::snprintf(word, sizeof word, " %08x",
                          slot.words[i].load(std::memory_order_relaxed));
            text += word;
        }
        if (slot.key.load(std::memory_order_acquire) == key) return text + ")";
    }
    return " (front end: no record of this use)";
}

const char* LostLoadCauses::load_cause(int base_reg, bool base_known, bool offset_known,
                                       uint64_t base) const {
    if (!base_known) return base_reg >= 0 && base_reg + 1 < kRegs ? reason(base_reg, 2) : nullptr;
    if (!offset_known) return "loaded-at-unknown-offset";
    return base ? "loaded-from-unmapped-memory" : "loaded-through-null-pointer";
}

void LostLoadCauses::lost(int first, uint32_t count, const char* cause) {
    for (int reg = first; reg < first + static_cast<int>(count); ++reg)
        if (reg >= 0 && reg < kRegs) why_[static_cast<size_t>(reg)] = cause;
}

const char* LostLoadCauses::reason(int first, uint32_t count) const {
    for (int reg = first; reg < first + static_cast<int>(count); ++reg)
        if (reg >= 0 && reg < kRegs && why_[static_cast<size_t>(reg)])
            return why_[static_cast<size_t>(reg)];
    return "words-unknown";
}

const char* buffer_decline_reason(const DecodedBufferDescriptor& d) {
    if (d.base == 0) return "buffer-base-zero";
    if (d.base <= kNoBuffer) return "buffer-base-below-low-pointer-guard";
    if (d.size_bytes == 0) return "buffer-empty";
    if (d.size_bytes > kMaxBuffer) return "buffer-larger-than-256MiB";
    return nullptr;
}

}   // namespace prosper::gpu
