#include "gpu/recompiler/shader_call_inline.hpp"

#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"

#include <algorithm>
#include <map>
#include <vector>
#include <utility>
#include <string>
#include <span>
#include <optional>
#include <cstdint>
#include <cstddef>
#include <set>

namespace prosper::gpu {
namespace {
constexpr uint32_t kSop1MovB32 = 0x03, kSop1MovB64 = 0x04, kSop1Getpc = 0x1f, kSop1Setpc = 0x20,
                   kSop1Swappc = 0x21;
constexpr uint32_t kSmemBufferLoadX4 = 0x0a, kVop1MovB32 = 0x01;
constexpr size_t kLargestProgram = 64000;   // the driver takes 6 s for half of it
constexpr uint32_t kHop = 14000;   // a branch reaches 32767 dwords: a function may have the rest
constexpr uint32_t kNullRegister = 125;
constexpr uint32_t kBranch = 0xbf820000u, kBranchScc0 = 0xbf840000u, kEndpgm = 0xbf810000u;
constexpr size_t kInstructionsBetween = 24;

struct Program {
    std::span<const uint32_t> words;
    std::vector<Rdna2Inst> ins;
    std::map<uint32_t, size_t> at;   // pc -> index
};
Program read(std::span<const uint32_t> words) {
    Program program{.words = words, .ins = {}, .at = {}};
    rdna2_walk(words.data(), words.size(), program.ins);
    for (size_t i = 0; i < program.ins.size(); ++i) program.at.emplace(program.ins[i].pc, i);
    return program;
}
Rdna2ControlFlow control_of(const Rdna2Inst& in) {
    return in.is_end ? Rdna2ControlFlow::End : rdna2_instruction_effects(in).control;
}
bool is_conditional(Rdna2ControlFlow control) {
    return control >= Rdna2ControlFlow::BranchScc0 && control <= Rdna2ControlFlow::BranchExecnz;
}

// Where execution goes after instruction `index`; false for a transfer that is not understood. A call and
// a return have `ends` set: whoever asks decides what comes after them.
struct Next {
    std::vector<uint32_t> pcs;
    bool ends = false;
};
bool successors(const Program& program, size_t index, Next& next) {
    const Rdna2Inst& in = program.ins[index];
    const uint32_t behind = in.pc + in.len_dwords;
    const Rdna2ControlFlow control = control_of(in);
    switch (control) {
        case Rdna2ControlFlow::None:
        case Rdna2ControlFlow::
            Trap:   // the handler returns; whether there is one is not asked here
            next.pcs = {behind};
            return true;
        case Rdna2ControlFlow::Jump: next.pcs = {scalar_branch_target(in)}; return true;
        case Rdna2ControlFlow::End: next.ends = true; return true;
        case Rdna2ControlFlow::IndirectCall: next.pcs = {behind}; return true;
        case Rdna2ControlFlow::Indirect: next.ends = true; return in.opcode == kSop1Setpc;
        default:
            if (!is_conditional(control)) return false;
            next.pcs = {behind, scalar_branch_target(in)};
            return true;
    }
}

// The instructions that can run, by pc. Nothing when the program leaves its own words.
std::optional<std::vector<size_t>> reachable(const Program& program) {
    std::vector<bool> seen(program.ins.size());
    std::vector<uint32_t> open{0};
    while (!open.empty()) {
        const auto found = program.at.find(open.back());
        open.pop_back();
        if (found == program.at.end()) return std::nullopt;
        if (seen[found->second]) continue;
        seen[found->second] = true;
        Next next;
        if (!successors(program, found->second, next)) return std::nullopt;
        open.insert(open.end(), next.pcs.begin(), next.pcs.end());
    }
    std::vector<size_t> order;
    for (size_t i = 0; i < seen.size(); ++i)
        if (seen[i]) order.push_back(i);
    return order;
}

// Whether SCC may be read from `pc` on before something writes it. Choosing the record needs it.
bool scc_is_live(const Program& program, uint32_t pc) {
    std::set<uint32_t> seen;
    std::vector<uint32_t> open{pc};
    while (!open.empty()) {
        const uint32_t here = open.back();
        open.pop_back();
        const auto found = program.at.find(here);
        if (found == program.at.end()) return true;
        if (!seen.insert(here).second) continue;
        const Rdna2Inst& in = program.ins[found->second];
        if (rdna2_operand_reads_scc(in) ||
            rdna2_reads_scc_implicitly(in.fmt, in.opcode) != Rdna2Answer::No)
            return true;
        if (rdna2_writes_scc(in.fmt, in.opcode) == Rdna2Answer::Yes) continue;
        Next next;
        if (!successors(program, found->second, next)) return true;
        open.insert(open.end(), next.pcs.begin(), next.pcs.end());
    }
    return false;
}

bool is_sop1(const Rdna2Inst& in, uint32_t opcode) {
    return in.fmt == Rdna2Format::SOP1 && in.opcode == opcode;
}
bool is_scalar_move(const Rdna2Inst& in) {
    return is_sop1(in, kSop1MovB32) || is_sop1(in, kSop1MovB64);
}
uint32_t offset_register(const Rdna2Inst& load) {
    return load.words[1] >> 25;
}
uint32_t pair_of(const Rdna2Inst& in) {
    return in.words[0] & 0xffu;
}   // SSRC0 of s_setpc / s_swappc

// Where the pair that `between` loads into `pair` is at its end, as one pair.
int data_at(std::span<const Rdna2Inst> between, uint32_t pair) {
    std::map<uint32_t, uint32_t> holds{{pair, 0}, {pair + 1, 1}};   // register -> dword
    for (const Rdna2Inst& in : between.subspan(1)) {
        if (!is_scalar_move(in)) continue;
        const uint32_t count = is_sop1(in, kSop1MovB64) ? 2 : 1;
        const std::map<uint32_t, uint32_t> before = holds;
        for (uint32_t k = 0; k < count; ++k) {
            const auto from = before.find(static_cast<uint32_t>(in.src[0].value) + k);
            const uint32_t to = static_cast<uint32_t>(in.dst.value) + k;
            holds.erase(to);
            if (from != before.end()) holds[to] = from->second;
        }
    }
    int found = -1;   // where the program moved it, before where it was loaded
    for (const auto& [reg, dword] : holds) {
        const auto high = holds.find(reg + 1);
        if (dword == 0 && high != holds.end() && high->second == 1 && (reg != pair || found < 0))
            found = static_cast<int>(reg);
    }
    return found;
}

// Fills `call` for the call at `index`: the load of its record, and only moves and waits in between.
const char* trace_call(std::span<const Rdna2Inst> program, const std::set<uint32_t>& targets,
                       size_t index, ShaderCall& call) {
    const Rdna2Inst& jump = program[index];
    const uint32_t pair = pair_of(jump);
    if (((jump.words[0] >> 16) & 0x7fu) != pair)
        return "the return address goes to another register";
    std::map<uint32_t, uint32_t> from{{pair, pair}, {pair + 1, pair + 1}};   // wanted -> held by
    const size_t earliest = index - std::min(index, kInstructionsBetween);
    for (size_t i = index; i > earliest;) {
        --i;
        const Rdna2Inst& in = program[i];
        if (in.fmt == Rdna2Format::SMEM && in.opcode == kSmemBufferLoadX4) {
            const uint32_t first = static_cast<uint32_t>(in.dst.value);
            if (from[pair] != first || from[pair + 1] != first + 1)
                return "the address is not the start of a record";
            if (in.literal % kShaderCallRecordBytes || in.literal > 0xffff0u)
                return "a record offset that is not a multiple of its size";
            // `program` may lack instructions, so the targets are not looked up one by one.
            const auto entry = targets.upper_bound(in.pc);
            if (entry != targets.end() && *entry <= jump.pc)
                return "a branch enters between the record and the call";
            call = {.call_pc = jump.pc,
                    .load_pc = in.pc,
                    .data = data_at(program.subspan(i, index - i), first + 2)};
            return nullptr;
        }
        if (is_scalar_move(in)) {
            if (in.src[0].kind != OperandKind::SGPR || in.has_literal) return "an unusual move";
            const uint32_t dst = static_cast<uint32_t>(in.dst.value);
            const uint32_t src = static_cast<uint32_t>(in.src[0].value);
            const uint32_t count = is_sop1(in, kSop1MovB64) ? 2 : 1;
            for (auto& [wanted, held] : from)
                if (held >= dst && held < dst + count) held = src + (held - dst);
            continue;
        }
        const bool wait = in.fmt == Rdna2Format::SOPP && control_of(in) == Rdna2ControlFlow::None;
        const bool move = in.fmt == Rdna2Format::VOP1 && in.opcode == kVop1MovB32;
        if (!wait && !move) return "something else between the record and the call";
    }
    return "no record load before the call";
}

// Of s_getpc: what the program finds from its own address, a table behind its end, would not move along.
constexpr const char* kKnowsItsPlace = "a program or function that uses its own address";

class Inliner {
public:
    explicit Inliner(std::string& refusal) : refusal_(refusal) {}

    std::vector<uint32_t> run(std::span<const uint32_t> words,
                              std::span<const ShaderCallTarget> calls) {
        const Program main = read(words);
        const auto order = reachable(main);
        if (!order) return refuse("the program leaves its own words");
        const Rdna2Inst& last = main.ins[order->back()];
        out_.assign(words.begin(), words.begin() + last.pc + last.len_dwords);
        if (falls_through(last)) return refuse("the program leaves its own words");
        for (const size_t index : *order) {
            const Rdna2Inst& in = main.ins[index];
            if (control_of(in) == Rdna2ControlFlow::Indirect)
                return refuse("a jump that is no call");
            if (is_sop1(in, kSop1Getpc)) return refuse(kKnowsItsPlace);
            if (control_of(in) != Rdna2ControlFlow::IndirectCall) continue;
            const auto call = std::ranges::find_if(
                calls, [&](const ShaderCallTarget& c) { return c.call.call_pc == in.pc; });
            if (call == calls.end()) return refuse("a call without a table");
            if (scc_is_live(main, in.pc + in.len_dwords)) return refuse("SCC is live over a call");
            sites_.push_back({&*call, pair_of(in), in.pc, in.pc + in.len_dwords});
            const auto first =
                main.ins.begin() + static_cast<std::ptrdiff_t>(main.at.at(call->call.load_pc));
            const auto jump = main.ins.begin() + static_cast<std::ptrdiff_t>(index);
            sites_.back().load.assign(first, jump);
        }
        bool has_end = false;
        for (const Rdna2Inst& in : main.ins) {
            if (in.pc > last.pc || control_of(in) != Rdna2ControlFlow::End) continue;
            if (!has_end) end_ = in.pc;
            has_end = true;
            if (!aim(in.pc, kBranch, in.pc == end_ ? in.pc + 1 : end_)) return refuse("a far end");
        }
        if (!has_end) return refuse("a program without an end");
        for (Site& site : sites_)
            if (!functions(site)) return {};
        if (!move_along() || !aim(end_, kBranch, here()))
            return refuse("an end that is out of reach");
        out_.push_back(kEndpgm);
        return std::move(out_);
    }

private:
    // `enter` is the branch that leads to the functions, `back` leads behind the call. Both start in the
    // program and move along with the text, so that the next function can reach them.
    struct Site {
        const ShaderCallTarget* target;
        uint32_t pair, enter, back;
        std::vector<Rdna2Inst> load = {};   // of the record, up to the call
        bool done = false;
    };
    struct Fixup {
        uint32_t at, target;
    };
    uint32_t here() const { return static_cast<uint32_t>(out_.size()); }
    std::vector<uint32_t> refuse(std::string why) {
        refusal_ = std::move(why);
        return {};
    }
    bool fail(const char* why) {
        refusal_ = why;
        return false;
    }
    static bool falls_through(const Rdna2Inst& in) {
        const Rdna2ControlFlow control = control_of(in);
        return control != Rdna2ControlFlow::Jump && control != Rdna2ControlFlow::End &&
               control != Rdna2ControlFlow::Indirect;
    }
    bool aim(uint32_t at, uint32_t opcode, uint32_t target) {
        const int64_t distance = static_cast<int64_t>(target) - at - 1;
        if (distance < INT16_MIN || distance > INT16_MAX) return false;
        out_[at] = opcode | (static_cast<uint32_t>(distance) & 0xffffu);
        return true;
    }

    // Nothing runs into the text here, so this is a place for branches of calls whose own are far behind.
    bool move_along() {
        if (here() - end_ > kHop) {
            if (!aim(end_, kBranch, here())) return false;
            end_ = here();
            out_.push_back(kBranch);
        }
        for (Site& site : sites_) {
            if (site.done) continue;
            if (here() - site.enter > kHop) {
                if (!aim(site.enter, kBranch, here())) return false;
                site.enter = here();
                out_.push_back(kBranch);
            }
            if (here() - site.back > kHop) {
                out_.push_back(kBranch);
                if (!aim(here() - 1, kBranch, site.back)) return false;
                site.back = here() - 1;
            }
        }
        return true;
    }

    bool functions(Site& site) {
        const auto& functions = site.target->functions;
        if (!move_along()) return fail("the functions are too long");
        if (!aim(site.enter, kBranch, here())) return fail("a call that cannot reach");
        site.enter = here();
        std::set<uint32_t> addresses;
        for (const ShaderCallFunction& function : functions) {
            uint32_t skip = 0;
            const Rdna2Inst& load = site.load.front();
            if (function.record && offset_register(load) == kNullRegister &&
                *function.record != load.literal / kShaderCallRecordBytes)
                continue;   // the call always takes the one record that the load names
            if (function.record) {
                if (!record(site, *function.record, skip)) return false;
            } else if (!addresses.insert(function.address).second) {
                return fail("two functions with one low address");
            } else if (functions.size() > 1) {
                out_.push_back(0xbf06ff00u | site.pair);   // s_cmp_eq_u32 pair, address
                out_.push_back(function.address);
                skip = here();
                out_.push_back(kBranchScc0);
            }
            if (!body(function.words, site)) return false;
            site.enter = here();
            if (!move_along()) return fail("the functions are too long");
            if (skip && !aim(skip, kBranchScc0, here())) return fail("a function that is too long");
            if (out_.size() > kLargestProgram) return fail("the functions are too long together");
        }
        // The record has none of them.
        if (functions.size() != 1 || functions[0].record) {
            out_.push_back(kBranch);
            if (!aim(here() - 1, kBranch, site.back)) return fail("a return that cannot reach");
        }
        site.done = true;
        return true;
    }

    // Chooses record `r` and loads it once more, for the resource fold to see.
    bool record(const Site& site, uint32_t r, uint32_t& skip) {
        const Rdna2Inst& load = site.load.front();
        const uint32_t table = static_cast<uint32_t>(load.src[0].value);
        const uint32_t offset = offset_register(load);
        // The load and the moves have run once when this runs them again.
        std::set<uint32_t> all, again;   // the registers they write, and those written again so far
        const auto writes = [&](const Rdna2Inst& in, std::set<uint32_t>& into) {
            const uint32_t count = &in == &load ? 4 : is_sop1(in, kSop1MovB64) ? 2 : 1;
            for (uint32_t k = 0; k < count; ++k)
                into.insert(static_cast<uint32_t>(in.dst.value) + k);
        };
        for (const Rdna2Inst& step : site.load)
            if (&step == &load || is_scalar_move(step)) writes(step, all);
        const auto changed = [&](uint32_t reg) {
            return all.contains(reg) && !again.contains(reg);
        };
        for (uint32_t k = 0; k < 4; ++k)
            if (all.contains(table + k)) return fail("the table is gone at the call");
        if (offset != kNullRegister && all.contains(offset))
            return fail("the offset is gone at the call");
        for (const Rdna2Inst& step : site.load) {
            if (&step != &load && !is_scalar_move(step)) continue;
            const auto source = static_cast<uint32_t>(step.src[0].value);
            if (&step != &load &&
                (changed(source) || (is_sop1(step, kSop1MovB64) && changed(source + 1))))
                return fail("a move before the call that cannot be repeated");
            writes(step, again);
        }
        const uint32_t at = r * kShaderCallRecordBytes;
        if (at > 0xffff0u) return fail("a record too far into its table");
        if (offset != kNullRegister) {
            out_.push_back(0xbf06ff00u | offset);   // s_cmp_eq_u32 offset, value
            out_.push_back(at - load.literal);
            skip = here();
            out_.push_back(kBranchScc0);
        }
        out_.push_back(load.words[0]);
        out_.push_back(kNullRegister << 25 | at);
        for (const Rdna2Inst& in : site.load)
            if (is_scalar_move(in)) out_.push_back(in.words[0]);
        return true;
    }

    bool body(std::span<const uint32_t> words, const Site& site) {
        const Program function = read(words);
        const auto order = reachable(function);
        if (!order || falls_through(function.ins[order->back()]))
            return fail("a function that leaves its own words");
        if (scc_is_live(function, 0)) return fail("a function that takes SCC");
        std::map<uint32_t, uint32_t> moved;
        std::vector<Fixup> fixups;
        for (const size_t index : *order) {
            const Rdna2Inst& in = function.ins[index];
            moved[in.pc] = here();
            if (is_sop1(in, kSop1Getpc)) return fail(kKnowsItsPlace);
            const Rdna2ControlFlow control = control_of(in);
            if (control == Rdna2ControlFlow::End) return fail("a function that ends the wave");
            if (control == Rdna2ControlFlow::IndirectCall)
                return fail("a function that calls another");
            if (control == Rdna2ControlFlow::Indirect) {
                if (pair_of(in) != site.pair) return fail("a return through another register");
                out_.push_back(kBranch);
                if (!aim(here() - 1, kBranch, site.back)) return fail("a return that cannot reach");
                continue;
            }
            if (control == Rdna2ControlFlow::Jump || is_conditional(control))
                fixups.push_back({here(), scalar_branch_target(in)});
            const auto copied = words.subspan(in.pc, in.len_dwords);
            out_.insert(out_.end(), copied.begin(), copied.end());
        }
        return std::ranges::all_of(fixups,
                                   [&](const Fixup& fixup) {
                                       return aim(fixup.at, out_[fixup.at] & 0xffff0000u,
                                                  moved.at(fixup.target));
                                   }) ||
               fail("a branch in a function that cannot reach");
    }

    std::string& refusal_;
    std::vector<uint32_t> out_;
    std::vector<Site> sites_;
    uint32_t end_ = 0;   // the branch to the end, which moves along like `enter`
};
}   // namespace

bool function_loads_through(std::span<const uint32_t> words, int data) {
    if (data < 0) return false;
    const Program function = read(words);
    std::set<std::pair<uint32_t, uint32_t>>
        seen;   // pc, which dwords of the address are still there
    std::vector<std::pair<uint32_t, uint32_t>> open{{0u, 3u}};
    while (!open.empty()) {
        auto [pc, held] = open.back();
        open.pop_back();
        const auto found = function.at.find(pc);
        if (!held || found == function.at.end() || !seen.emplace(pc, held).second) continue;
        const Rdna2Inst& in = function.ins[found->second];
        const auto reads = [&](int first, int count) {
            return ((held & 1u) && data >= first && data < first + count) ||
                   ((held & 2u) && data + 1 >= first && data + 1 < first + count);
        };
        // As the base of a load, or on its way into one.
        if (in.fmt == Rdna2Format::SMEM && reads(in.src[0].value, 2)) return true;
        const bool scalar = in.src[0].kind == OperandKind::SGPR && in.dst.value <= 105;
        if (scalar && is_scalar_move(in) &&
            reads(in.src[0].value, is_sop1(in, kSop1MovB64) ? 2 : 1))
            return true;
        if (in.fmt == Rdna2Format::SOP2 && in.opcode == 0x00 &&   // s_add_u32: of an address
            ((scalar && reads(in.src[0].value, 1)) ||
             (in.src[1].kind == OperandKind::SGPR && reads(in.src[1].value, 1))))
            return true;
        for_each_scalar_write(
            in,
            [&](int base, uint32_t width) {
                for (int k = 0; k < 2; ++k)
                    if (data + k >= base && data + k < base + static_cast<int>(width))
                        held &= ~(1u << k);
            },
            /*wave32_one_word_masks*/ true);
        Next next;
        if (!successors(function, found->second, next)) return true;
        for (const uint32_t target : next.pcs) open.emplace_back(target, held);
    }
    return false;
}

std::vector<ShaderCall> find_shader_calls(std::span<const Rdna2Inst> program,
                                          std::string& refusal) {
    std::vector<ShaderCall> calls;
    if (std::ranges::none_of(program, [](const auto& in) { return is_sop1(in, kSop1Swappc); }))
        return calls;
    std::set<uint32_t> targets;
    for (const Rdna2Inst& in : program)
        if (control_of(in) == Rdna2ControlFlow::Jump || is_conditional(control_of(in)))
            targets.insert(scalar_branch_target(in));
    for (size_t i = 0; i < program.size(); ++i) {
        if (!is_sop1(program[i], kSop1Swappc)) continue;
        ShaderCall call;
        if (const char* const why = trace_call(program, targets, i, call)) {
            refusal = "call at pc " + std::to_string(program[i].pc) + ": " + why;
            return {};
        }
        calls.push_back(call);
    }
    return calls;
}

std::vector<uint32_t> inline_shader_calls(std::span<const uint32_t> program,
                                          std::span<const ShaderCallTarget> calls,
                                          std::string& refusal) {
    return Inliner(refusal).run(program, calls);
}
}   // namespace prosper::gpu
