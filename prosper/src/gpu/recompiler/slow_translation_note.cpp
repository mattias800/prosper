#include "gpu/recompiler/slow_translation_note.hpp"
#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <ios>
#include <sstream>
#include <utility>

namespace prosper::gpu {
namespace {
constexpr uint32_t kListedPasses = 12;
thread_local SlowTranslationNote* current = nullptr;

std::string one_decimal(double seconds) {
    std::ostringstream text;
    text << std::fixed << std::setprecision(1) << seconds;
    return text.str();
}
}   // namespace

SlowTranslationNote::SlowTranslationNote(uint64_t program)
    : program_(program), previous_(std::exchange(current, this)) {
}

SlowTranslationNote::~SlowTranslationNote() {
    current = previous_;
    const std::string line = text(std::chrono::steady_clock::now() - begin_);
    if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
}

void SlowTranslationNote::pass(size_t instructions) {
    if (!current) return;
    current->instructions_ = std::max(current->instructions_, instructions);
    if (++current->passes_ > kListedPasses) return;
    const std::chrono::duration<double> since = std::chrono::steady_clock::now() - current->begin_;
    current->starts_ += " " + one_decimal(since.count());
}

std::string SlowTranslationNote::text(std::chrono::duration<double> took) const {
    if (took.count() < 0.5) return {};
    std::ostringstream line;
    line << "[slow-translation] program 0x" << std::hex << program_ << std::dec << " ("
         << instructions_ << " instructions): " << one_decimal(took.count()) << " s in "
         << passes_ << " passes, started at" << starts_ << (passes_ > kListedPasses ? " ..." : "")
         << " s";
    return line.str();
}
}   // namespace prosper::gpu
