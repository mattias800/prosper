// shader_fuzz -- random RDNA2 programs, prosper's recompiler, and an independent model of the wave.
//   shader_fuzz [--first N] [--count N] [--target NAME]... [--known FILE] [--gpu] [--no-shrink]
//               [--modules DIR]
//   shader_fuzz --print SEED      the program of one seed
//   shader_fuzz --run FILE        one program in the text form this tool prints
// Exit status: 0 no failure outside the known list, 1 a new failure, 2 could not evaluate.
#include "known.hpp"
#include "shrink.hpp"
#include "target.hpp"
#include "generate.hpp"
#ifdef PROSPER_SHADER_FUZZ_GPU
#include "gpu.hpp"
#endif

#include <charconv>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace {
using namespace prosper::shader_fuzz;

constexpr int kCouldNotEvaluate = 2;

struct Options {
    uint32_t first = 1, count = 1000;
    std::vector<Target> targets;
    std::string known, run, modules;
    std::optional<uint32_t> print;
    bool gpu = false, shrinks = true;
};

struct Group {
    size_t count = 0;
    uint32_t seed = 0;
    Program program;
    Outcome outcome;
    std::string known;
};

struct Totals {
    std::map<Target, std::map<Verdict, size_t>> verdicts;
    std::map<std::string, size_t> refusals, cannot;
    std::map<std::string, Group> groups;   // by target and shape
    std::vector<std::string> failed;
};

std::optional<std::string> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), {});
}

std::optional<uint32_t> number(const std::string& text) {
    uint32_t value = 0;
    const auto end = std::from_chars(text.data(), text.data() + text.size(), value);
    if (end.ec != std::errc{} || end.ptr != text.data() + text.size()) return {};
    return value;
}

std::optional<Options> read_options(const std::vector<std::string>& args) {
    Options out;
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& flag = args[i];
        if (flag == "--gpu") {
            out.gpu = true;
            continue;
        }
        if (flag == "--no-shrink") {
            out.shrinks = false;
            continue;
        }
        if (++i == args.size()) return {};
        const auto& value = args[i];
        const auto as_number = number(value);
        const auto as_target = target_named(value);
        if (flag == "--first" && as_number)
            out.first = *as_number;
        else if (flag == "--count" && as_number && *as_number)
            out.count = *as_number;
        else if (flag == "--print" && as_number)
            out.print = as_number;
        else if (flag == "--target" && as_target)
            out.targets.push_back(*as_target);
        else if (flag == "--known")
            out.known = value;
        else if (flag == "--run")
            out.run = value;
        else if (flag == "--modules")
            out.modules = value;
        else
            return {};
    }
    if (out.targets.empty()) out.targets.assign(kTargets.begin(), kTargets.end());
    return out;
}

// The words that say why, without the parts that differ from program to program.
std::string reason_key(const std::string& detail) {
    const auto word_after = [&](std::string_view field) {
        const auto at = detail.find(field);
        if (at == std::string::npos) return std::string{};
        const auto rest = detail.substr(at + field.size());
        return rest.substr(0, rest.find_first_of(" \n"));
    };
    if (const auto reason = word_after("reason="); !reason.empty()) return reason;
    if (const auto mode = word_after("mode="); !mode.empty())
        return mode + " fmt=" + word_after(" fmt=") + " op=" + word_after(" op=");
    return detail.empty() ? "(no reason recorded)" : detail.substr(0, detail.find(' '));
}

void save_module(const Options& options, const Outcome& outcome, const std::string& stem) {
    if (options.modules.empty() || outcome.module.empty()) return;
    std::ofstream out(options.modules + "/" + stem + ".spv", std::ios::binary);
    out.write(reinterpret_cast<const char*>(outcome.module.data()),
              static_cast<std::streamsize>(outcome.module.size() * sizeof(uint32_t)));
}

void record(const Options& options, const Harness& harness, const std::vector<Known>& known,
            uint32_t seed, Target target, Totals& totals) {
    auto program = for_target(generate(seed), target);
    if (!fits(program, target)) return;
    auto outcome = harness.run(program, target);
    ++totals.verdicts[target][outcome.verdict];
    save_module(options, outcome, std::to_string(seed) + "." + std::string(name(target)));
    if (outcome.verdict == Verdict::Refused) ++totals.refusals[reason_key(outcome.detail)];
    if (outcome.verdict == Verdict::CannotRun) ++totals.cannot[outcome.detail];
    if (!is_failure(outcome.verdict)) return;
    totals.failed.push_back(std::to_string(seed) + "/" + std::string(name(target)) + " " +
                            std::string(name(outcome.verdict)));
    if (options.shrinks) {
        program = shrink(program, harness, target, outcome.verdict);
        outcome = harness.run(program, target);
    }
    const auto key = std::string(name(target)) + " " + shape(program);
    auto& group = totals.groups[key];
    if (group.count++ && group.program.size() <= program.size()) return;
    group.seed = seed;
    group.program = program;
    group.outcome = outcome;
    group.known = known_name(known, program, target, outcome);
}

int report(const Totals& totals) {
    size_t passed = 0, fresh = 0;
    for (const auto& [target, verdicts] : totals.verdicts) {
        std::printf("%-17s", std::string(name(target)).c_str());
        for (const auto& [verdict, count] : verdicts)
            std::printf(" %s=%zu", std::string(name(verdict)).c_str(), count);
        std::printf("\n");
        if (const auto pass = verdicts.find(Verdict::Pass); pass != verdicts.end())
            passed += pass->second;
    }
    std::multimap<size_t, std::string, std::greater<>> reasons;
    for (const auto& [why, count] : totals.refusals) reasons.emplace(count, why);
    size_t shown = 0;
    for (const auto& [count, why] : reasons) {
        if (++shown > 15) break;
        std::printf("refused %6zu %s\n", count, why.c_str());
    }
    if (shown > 15) std::printf("... and %zu more reasons\n", reasons.size() - 15);
    for (const auto& [why, count] : totals.cannot)
        std::printf("cannot  %6zu %s\n", count, why.c_str());
    for (const auto& [key, group] : totals.groups) {
        fresh += group.known.empty();
        std::printf("\n%s x%zu, seed %u, %s: %s\n%s\n", key.substr(0, key.find(' ')).c_str(),
                    group.count, group.seed,
                    group.known.empty() ? "NEW" : ("known " + group.known).c_str(),
                    std::string(name(group.outcome.verdict)).c_str(), group.outcome.detail.c_str());
        std::printf("%s", to_text(group.program).c_str());
    }
    std::printf("\n");
    for (const auto& failure : totals.failed) std::printf("failed %s\n", failure.c_str());
    std::printf("%zu passed, %zu shapes of failure, %zu of them new\n", passed,
                totals.groups.size(), fresh);
    if (fresh) return 1;
    if (passed) return 0;
    std::printf("nothing passed: this run says nothing\n");
    return kCouldNotEvaluate;
}

int run_file(const Options& options, const Harness& harness) {
    const auto text = read_file(options.run);
    std::string error = "cannot open the file";
    const auto program = text ? parse(*text, error) : std::nullopt;
    if (!program) {
        std::fprintf(stderr, "shader_fuzz: %s: %s\n", options.run.c_str(), error.c_str());
        return kCouldNotEvaluate;
    }
    bool failed = false, ran = false;
    for (const auto target : options.targets) {
        const auto outcome = harness.run(*program, target);
        save_module(options, outcome, std::string(name(target)));
        std::printf("%-17s %s %s\n", std::string(name(target)).c_str(),
                    std::string(name(outcome.verdict)).c_str(), outcome.detail.c_str());
        failed = failed || is_failure(outcome.verdict);
        ran = ran || outcome.verdict == Verdict::Pass || outcome.verdict == Verdict::Refused;
    }
    return failed ? 1 : ran ? 0 : kCouldNotEvaluate;
}

int run(const std::vector<std::string>& args) {
    const auto options = read_options(args);
    if (!options) {
        std::fprintf(stderr, "shader_fuzz: bad arguments; the usage is at the top of main.cpp\n");
        return kCouldNotEvaluate;
    }
    if (options->print) {
        std::printf("%s", to_text(generate(*options->print)).c_str());
        return 0;
    }
    Harness harness;
    auto chosen = *options;
    if (options->gpu) {
#ifdef PROSPER_SHADER_FUZZ_GPU
        std::string error;
        if (!open_gpu(error)) {
            std::fprintf(stderr, "shader_fuzz: %s\n", error.c_str());
            return kCouldNotEvaluate;
        }
        harness.execute = execute_on_gpu;
        if (chosen.targets != std::vector{Target::Ballot64}) chosen.targets = {Target::Compute64};
#else
        std::fprintf(stderr, "shader_fuzz: built without the live renderer, so without --gpu\n");
        return kCouldNotEvaluate;
#endif
    }
    if (!chosen.run.empty()) return run_file(chosen, harness);
    std::vector<Known> known;
    if (!chosen.known.empty()) {
        const auto text = read_file(chosen.known);
        std::string error = "cannot open the file";
        if (!text || !read_known(*text, known, error)) {
            std::fprintf(stderr, "shader_fuzz: %s: %s\n", chosen.known.c_str(), error.c_str());
            return kCouldNotEvaluate;
        }
    }
    Totals totals;
    for (uint32_t i = 0; i < chosen.count; ++i)
        for (const auto target : chosen.targets)
            record(chosen, harness, known, chosen.first + i, target, totals);
    return report(totals);
}
}   // namespace

int main(int argc, char** argv) {
    try {
        return run(std::vector<std::string>(argv + 1, argv + argc));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "shader_fuzz: %s\n", error.what());
        return kCouldNotEvaluate;
    }
}
