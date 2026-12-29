// The frame around a body, and the comparison of the model with an executor.
#include "target.hpp"

#include "wave32.hpp"

#include <algorithm>
#include <cstdio>

namespace prosper::shader_fuzz {
namespace {
constexpr uint32_t kFill = 0xdeadbeefu;
constexpr uint16_t kSavedExec = 84;

std::string hex(uint32_t value) {
    std::array<char, 16> text{};
    std::snprintf(text.data(), text.size(), "0x%x", value);
    return text.data();
}

std::string first_difference(const Words& got, const Words& want, uint32_t lanes) {
    if (got.size() != want.size()) return "the result has another size";
    size_t first = 0, count = 0;
    for (size_t i = want.size(); i-- > 0;)
        if (got[i] != want[i]) {
            first = i;
            ++count;
        }
    return "lane " + std::to_string(first % lanes) + " slot " + std::to_string(first / lanes) +
           ": got " + hex(got[first]) + ", want " + hex(want[first]) + " (" +
           std::to_string(count) + " words differ)";
}
}   // namespace

std::string_view name(Target target) {
    switch (target) {
        case Target::Compute0: return "compute-portable";
        case Target::Compute64: return "compute-native64";
        case Target::Ballot64: return "compute-ballot64";
        case Target::Pixel32: return "pixel-native32";
        default: return "pixel-native64";
    }
}

std::optional<Target> target_named(std::string_view text) {
    for (const auto target : kTargets)
        if (name(target) == text) return target;
    return {};
}

std::string_view name(Verdict verdict) {
    switch (verdict) {
        case Verdict::Pass: return "pass";
        case Verdict::Refused: return "refused";
        case Verdict::Wrong: return "wrong";
        case Verdict::Broken: return "broken";
        case Verdict::NoAnswer: return "no-answer";
        default: return "cannot-run";
    }
}

Program for_target(Program body, Target target) {
    return lanes(target) == 32 ? wave32_form(body) : std::move(body);
}

bool fits(const Program& body, Target target) {
    return !is_pixel(target) || std::none_of(body.begin(), body.end(), [](const Inst& inst) {
        const auto format = info(inst.op).format;
        return format == Format::BufferRead || format == Format::BufferWrite;
    });
}

Program with_frame(const Program& body, Target target) {
    Program out;
    if (is_pixel(target)) {
        out.push_back({Op::VMbcntLo, vgpr(0), inline_int(-1), inline_int(0)});
        out.push_back({Op::VMbcntHi, vgpr(0), inline_int(-1), vgpr(0)});
    }
    const bool moves_exec = std::any_of(body.begin(), body.end(), writes_exec);
    const Op move = lanes(target) == 32 ? Op::SMov32 : Op::SMov64;
    if (moves_exec) out.push_back({move, kSavedExec, kExecLo});
    out.insert(out.end(), body.begin(), body.end());
    if (moves_exec) out.push_back({move, kExecLo, kSavedExec});
    if (!is_pixel(target)) out.push_back({Op::BufferWrite, 0, vgpr(3)});
    return out;
}

WaveInput model_input(Target target) {
    if (is_pixel(target)) return {.slots = 0, .lanes = lanes(target), .exports_v3 = true};
    return {.slots = kSlots, .fill = kFill, .lane_in_v0 = true};
}

Outcome Harness::run(const Program& body, Target target) const {
    if (!fits(body, target)) return {Verdict::NoAnswer, "uses the compute output buffer", {}};
    const auto program = with_frame(body, target);
    auto code = encode(program);
    if (!code) return {Verdict::NoAnswer, "a branch has no label", {}};
    auto input = model_input(target);
    const auto model = run_model(program, input);
    if (model.status == WaveResult::Status::Endless) return {Verdict::NoAnswer, "endless", {}};
    if (model.status == WaveResult::Status::Undefined)
        return {Verdict::NoAnswer, "undefined value in " + model.why, {}};
    input.skips_empty_code = false;
    const auto unskipped = run_model(program, input);
    if (unskipped.status != WaveResult::Status::Finished || unskipped.memory != model.memory ||
        unskipped.exported != model.exported)
        return {Verdict::NoAnswer, "depends on skipping code with an empty EXEC", {}};
    if (is_pixel(target)) code->insert(code->end(), {0xf800180fu, 0x03030303u});   // exp mrt0 v3 x4
    code->push_back(0xbf810000u);   // s_endpgm
    Outcome out;
    out.module = compile(*code, target, out.detail);
    if (out.module.empty()) {
        out.verdict = Verdict::Refused;
        return out;
    }
    const auto got = execute(out.module, target);
    if (!got.error.empty()) {
        const bool lacks =
            got.error.starts_with("unsupported") && !got.error.ends_with("opcode 245");
        out.verdict = lacks ? Verdict::CannotRun : Verdict::Broken;
        out.detail = got.error;
        return out;
    }
    const auto& want = is_pixel(target) ? model.exported : model.memory;
    if (got.words != want) {
        out.verdict = Verdict::Wrong;
        out.detail = first_difference(got.words, want, lanes(target));
    }
    return out;
}

}   // namespace prosper::shader_fuzz
