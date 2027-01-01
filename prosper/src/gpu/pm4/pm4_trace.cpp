#include "gpu/pm4/pm4_trace.hpp"

#include "diagnostics/env_cache.hpp"
#include "gpu/execute/gpu_execute.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace prosper::gpu {
namespace {
struct Range {
    uint64_t first = 1, last = 0;
    uint64_t after = 0;     // the first order that counts as a use of `word`
    uint64_t after_ms = 0;  // and the first moment, from the first command on
    std::string word;     // " <hex>", as a command's text has it, or empty

    bool any() const { return first <= last || !word.empty(); }
};
Range traced_range() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read once; nothing changes the environment.
    const char* text = PROSPER_ENV_VALUE("PROSPER_PM4_TRACE");
    char* end = nullptr;
    if (!text) return {};
    if (const std::string_view asked = text; asked.starts_with("word:")) {
        Range found;
        const size_t from = asked.find('@');
        found.word = " " + std::string(asked.substr(5, from - 5));
        // NOLINTBEGIN(bugprone-suspicious-stringview-data-usage): the tail of a C string.
        const std::string_view when = from == std::string_view::npos ? "" : asked.substr(from + 1);
        if (when.starts_with("ms:"))
            found.after_ms = std::strtoull(when.data() + 3, nullptr, 10);
        else if (!when.empty())
            found.after = std::strtoull(when.data(), nullptr, 10);
        // NOLINTEND(bugprone-suspicious-stringview-data-usage)
        return found;
    }
    const uint64_t first = std::strtoull(text, &end, 10);
    if (end == text || *end != ':') return {};
    return {first, std::strtoull(end + 1, nullptr, 10)};
}
std::string hex(uint32_t value) {
    char text[12];
    (void)std::snprintf(text, sizeof text, " %x", value);
    return text;
}
}   // namespace

namespace {
std::string text_of(const Pm4Command& command, int depth) {
    constexpr uint32_t kWords = 40, kRegisters = 256;
    std::string text;
    const uint32_t words = command.len ? command.len - 1 : 0;
    for (uint32_t i = 0; command.payload && i < std::min(words, kWords); ++i)
        text += hex(command.payload[i]);
    if (command.kind == Pm4Command::Kind::SetRegsIndirect && command.regs_vaddr &&
        guest_readable(command.regs_vaddr, std::min(command.num_regs, kRegisters) * 8u)) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): a guest address.
        const auto* pair = reinterpret_cast<const uint32_t*>(command.regs_vaddr);
        text += " | regs class=" + std::to_string(static_cast<int>(command.reg_class)) +
                " n=" + std::to_string(command.num_regs) + ":";
        for (uint32_t i = 0; i < std::min(command.num_regs, kRegisters); ++i)
            text += hex(pair[size_t{i} * 2]) + "=" + hex(pair[size_t{i} * 2 + 1]).substr(1);
    }
    if (command.kind == Pm4Command::Kind::ContextState)
        text += " context-state=" + std::to_string(command.context_state_op);
    constexpr uint32_t kSegmentWords = 64;
    if (command.kind == Pm4Command::Kind::Jump && command.jump_addr &&
        guest_readable(command.jump_addr, std::min(command.jump_dwords, kSegmentWords) * 4u)) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): a guest address.
        const auto* segment = reinterpret_cast<const uint32_t*>(command.jump_addr);
        text += " | segment:";
        for (uint32_t i = 0; i < std::min(command.jump_dwords, kSegmentWords); ++i)
            text += hex(segment[i]);
    }
    return "[pm4] order=" + std::to_string(command.stream_order) +
           " depth=" + std::to_string(depth) +
           " kind=" + std::to_string(static_cast<int>(command.kind)) +
           " op=" + hex(command.op).substr(1) + "/" + hex(command.r).substr(1) +
           " len=" + std::to_string(command.len) + ":" + text +
           (command.marker_label ? std::string(" marker=") + command.marker_label : "");
}

// The commands around each of the first uses of a word: those before it wait in `earlier`.
void trace_around_word(const std::string& word, std::string text) {
    constexpr size_t kBefore = 300, kAfter = 200, kUses = 3;
    static std::mutex mutex;
    const std::scoped_lock lock(mutex);
    static std::deque<std::string> earlier;
    static size_t still = 0, uses = 0;
    const size_t at = text.find(word);
    const size_t end = at + word.size();
    const bool uses_it =
        at != std::string::npos && (word.back() == '=' || end == text.size() || text[end] == ' ');
    // A register's value stands behind its number.
    const size_t value = text.find("=" + word.substr(1));
    if ((uses_it || value != std::string::npos) && !still && uses < kUses) {
        ++uses;
        still = kAfter;
        (void)std::fprintf(stderr, "[pm4] == use %zu of%s\n", uses, word.c_str());
        for (const std::string& line : earlier) (void)std::fprintf(stderr, "%s\n", line.c_str());
        earlier.clear();
    }
    if (still) {
        --still;
        (void)std::fprintf(stderr, "%s\n", text.c_str());
        return;
    }
    earlier.push_back(std::move(text));
    if (earlier.size() > kBefore) earlier.pop_front();
}
}   // namespace

void trace_pm4_command(const Pm4Command& command, int depth) {
    static const Range range = traced_range();
    if (!range.any()) return;
    if (!range.word.empty()) {
        static const auto start = std::chrono::steady_clock::now();
        if (command.stream_order >= range.after &&
            (!range.after_ms || std::chrono::steady_clock::now() - start >=
                                    std::chrono::milliseconds(range.after_ms)))
            trace_around_word(range.word, text_of(command, depth));
        return;
    }
    if (command.stream_order < range.first || command.stream_order > range.last) return;
    (void)std::fprintf(stderr, "%s\n", text_of(command, depth).c_str());
}
}   // namespace prosper::gpu
