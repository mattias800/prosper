// Reads known_failures.txt. Anything it does not understand is an error: a list that is read wrongly
// would hide failures.
#include "known.hpp"
#include "shrink.hpp"

#include <charconv>
#include <optional>
#include <sstream>

namespace prosper::shader_fuzz {
namespace {
std::optional<Verdict> failure_named(std::string_view text) {
    for (const auto verdict : {Verdict::Wrong, Verdict::Broken})
        if (name(verdict) == text) return verdict;
    return {};
}

bool read_targets(std::istringstream& words, Known& entry) {
    for (std::string word; words >> word;) {
        const auto equals = word.find('=');
        if (equals == std::string::npos) return false;
        const auto target = target_named(std::string_view(word).substr(0, equals));
        const auto verdict = failure_named(std::string_view(word).substr(equals + 1));
        if (!target || !verdict || !entry.verdicts.emplace(*target, *verdict).second) return false;
    }
    return !entry.verdicts.empty();
}

bool read_seeds(std::istringstream& words, Known& entry) {
    for (std::string word; words >> word;) {
        const auto slash = word.find('/');
        if (slash == std::string::npos) return false;
        const auto target = target_named(std::string_view(word).substr(slash + 1));
        uint32_t seed = 0;
        const auto end = std::from_chars(word.data(), word.data() + slash, seed);
        if (!target || end.ec != std::errc{} || end.ptr != word.data() + slash) return false;
        entry.seeds.emplace_back(seed, *target);
    }
    return true;
}
}   // namespace

bool read_known(std::string_view text, std::vector<Known>& out, std::string& error) {
    std::istringstream lines{std::string(text)};
    std::string body;
    const auto finish = [&] {
        if (out.empty()) return true;
        auto program = parse(body, error);
        body.clear();
        if (program && (program->empty() || out.back().verdicts.empty())) {
            error = "no program or no targets";
            program.reset();
        }
        if (!program) {
            error = out.back().name + ": " + error;
            return false;
        }
        out.back().program = std::move(*program);
        return true;
    };
    for (std::string line; std::getline(lines, line);) {
        if (line.empty() || line.front() == '#') continue;
        std::istringstream words(line);
        std::string first;
        words >> first;
        if (first == "==") {
            if (!finish()) return false;
            out.emplace_back();
            words >> out.back().name;
            continue;
        }
        if (out.empty()) {
            error = "text before the first entry";
            return false;
        }
        if (first == "every:") {
            out.back().every = line.substr(line.find(' ') + 1);
            continue;
        }
        const bool targets = first == "targets:", seeds = first == "seeds:";
        if (!targets && !seeds) {
            body += line + "\n";
        } else if (!(targets ? read_targets(words, out.back()) : read_seeds(words, out.back()))) {
            error = out.back().name + ": cannot read: " + line;
            return false;
        }
    }
    return finish();
}

std::string known_name(const std::vector<Known>& known, const Program& program, Target target,
                       const Outcome& outcome) {
    const auto wanted = shape(program);
    for (const auto& entry : known) {
        if (!entry.verdicts.contains(target)) continue;
        if (entry.every == outcome.detail && !entry.every.empty()) return entry.name;
        if (shape(entry.program) == wanted) return entry.name;
    }
    return {};
}

}   // namespace prosper::shader_fuzz
