// Where a program runs: the shader stage, and the host subgroup width the recompiler may rely on.
// Each target puts its own first and last instructions around a program's body.
#pragma once

#include "model.hpp"
#include "program.hpp"

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace prosper::shader_fuzz {

enum class Target : uint8_t { Compute0, Compute64, Pixel64 };
constexpr std::array kTargets{Target::Compute0, Target::Compute64, Target::Pixel64};
std::string_view name(Target target);
std::optional<Target> target_named(std::string_view name);
constexpr bool is_pixel(Target target) {
    return target == Target::Pixel64;
}

// Words per lane in the compute output buffer. Slot 0 takes the result; a body may use the others.
constexpr uint32_t kSlots = 4;

// The complete program: `body` with the lane number in v0 before it and the store or export of v3 after
// it, in every lane the wave started with.
Program with_frame(const Program& body, Target target);
bool fits(const Program& body, Target target);   // a pixel program has no output buffer
// Whether a random program is worth running on `target`: it fits, and has no instruction whose lowering is
// a known approximation. Those have an entry of their own in known_failures.txt (wqm-is-a-copy,
// pixel-readfirstlane); drawn at random they would hide every other error.
bool worth_running(const Program& body, Target target);
WaveInput model_input(Target target);

enum class Verdict : uint8_t {
    Pass,
    Refused,   // the recompiler said no: safe, and counted
    Wrong,   // it runs and computes something else
    Broken,   // it reads a value nothing wrote, or is not valid SPIR-V
    NoAnswer,   // the program itself has no right answer (WaveResult::Status)
    CannotRun,   // the executor lacks an instruction: says nothing about the recompiler
};
std::string_view name(Verdict verdict);
constexpr bool is_failure(Verdict verdict) {
    return verdict == Verdict::Wrong || verdict == Verdict::Broken;
}

struct Outcome {
    Verdict verdict = Verdict::Pass;
    std::string detail;   // the first wrong word, or the reason
    Words module;
};

struct Execution {
    Words words;
    std::string error;
};
// The two steps under test. A test replaces one to plant an error; the tool replaces the second to run
// on the GPU.
using Compiler = std::function<Words(const Words& code, Target target, std::string& reason)>;
using Executor = std::function<Execution(const Words& module, Target target)>;
Words recompile(const Words& code, Target target, std::string& reason);
Execution interpret(const Words& module, Target target);

struct Harness {
    Compiler compile = recompile;
    Executor execute = interpret;
    Outcome run(const Program& body, Target target) const;
};

}   // namespace prosper::shader_fuzz
