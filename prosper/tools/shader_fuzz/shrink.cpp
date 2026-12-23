// Greedy delta debugging over the flat instruction list.
#include "shrink.hpp"

#include <algorithm>
#include <functional>

namespace prosper::shader_fuzz {
namespace {
using Accept = std::function<bool(const Program&)>;

bool drop_windows(Program& program, const Accept& fails) {
    bool changed = false;
    for (size_t size = std::max<size_t>(program.size() / 2, 1); size > 0; size /= 2) {
        for (size_t at = 0; at + size <= program.size();) {
            auto smaller = program;
            const auto from = smaller.begin() + static_cast<std::ptrdiff_t>(at);
            smaller.erase(from, from + static_cast<std::ptrdiff_t>(size));
            if (fails(smaller)) {
                program = std::move(smaller);
                changed = true;
            } else {
                ++at;
            }
        }
    }
    return changed;
}

// A label can go only together with every branch to it.
bool drop_labels(Program& program, const Accept& fails) {
    bool changed = false;
    for (size_t at = 0; at < program.size();) {
        if (program[at].op != Op::Label) {
            ++at;
            continue;
        }
        auto smaller = program;
        std::erase_if(smaller, [&](const Inst& inst) {
            const auto format = info(inst.op).format;
            return (format == Format::Label || format == Format::Branch) &&
                   inst.label == program[at].label;
        });
        if (fails(smaller)) {
            program = std::move(smaller);
            changed = true;
        } else {
            ++at;
        }
    }
    return changed;
}

// Pairs that only work together, such as saving EXEC and restoring it.
bool drop_two(Program& program, const Accept& fails) {
    if (program.size() > 24) return false;
    for (size_t first = 0; first < program.size(); ++first)
        for (size_t second = first + 2; second < program.size(); ++second) {
            auto smaller = program;
            smaller.erase(smaller.begin() + static_cast<std::ptrdiff_t>(second));
            smaller.erase(smaller.begin() + static_cast<std::ptrdiff_t>(first));
            if (fails(smaller)) {
                program = std::move(smaller);
                return true;
            }
        }
    return false;
}

bool simplify_operands(Program& program, const Accept& fails) {
    bool changed = false;
    for (size_t at = 0; at < program.size(); ++at) {
        const auto& op = info(program[at].op);
        if (!op.a || op.format == Format::Branch || op.format >= Format::Lane ||
            program[at].op == Op::VReadFirst)
            continue;
        for (const auto constant : {inline_int(0), inline_int(1)}) {
            if (is_inline(program[at].a)) break;
            auto simpler = program;
            simpler[at].a = constant;
            if (fails(simpler)) {
                program = std::move(simpler);
                changed = true;
                break;
            }
        }
    }
    return changed;
}
}   // namespace

Program shrink(Program program, const Harness& harness, Target target, Verdict verdict) {
    const Accept fails = [&](const Program& candidate) {
        return harness.run(candidate, target).verdict == verdict;
    };
    for (bool changed = true; changed;) {
        changed = drop_windows(program, fails);
        changed = drop_labels(program, fails) || changed;
        changed = simplify_operands(program, fails) || changed;
        if (!changed) changed = drop_two(program, fails);
    }
    return program;
}

std::string shape(const Program& program) {
    std::string out;
    for (const auto& inst : program) {
        if (!out.empty()) out += ' ';
        const auto text = info(inst.op).text;
        out += text.empty() ? ":" : text;
    }
    return out;
}

}   // namespace prosper::shader_fuzz
