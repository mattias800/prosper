// test_ir_word_facts_soundness -- ir/analysis against an executed oracle. Random programs run
// lane by lane; every lane of every word carries its true validity, computed here from the
// instruction's own definition and never from the analysis' step tables. Before each executed
// instruction, every fact the analysis states must hold of the lanes it names.
#include "gpu/recompiler/ir/word_facts_fixture.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <random>
#include <sstream>
#include <vector>

using namespace prosper::test::word_facts;
using prosper::test::cfg_streams::kBranch;
using prosper::test::cfg_streams::kEndpgm;
using prosper::test::cfg_streams::kExecnz;
using prosper::test::cfg_streams::kExecz;
using prosper::test::cfg_streams::kNop;
using prosper::test::cfg_streams::kScc0;
using prosper::test::cfg_streams::kVccnz;
using prosper::test::cfg_streams::sopp;

namespace {

constexpr int kLanes = 4, kVgprs = 5, kSaved = 2;   // s[0:1], s[2:3] hold saved masks
constexpr uint32_t kFull = (1u << kLanes) - 1;
constexpr int kScratchSgpr = 8;
constexpr Validity D = Validity::Defined, A = Validity::Arbitrary, H = Validity::Hard;

struct Mask {
    uint32_t lanes = 0;
    Validity validity = H;
};

struct Wave {
    std::array<std::array<Validity, kLanes>, kVgprs> vgpr{};
    Mask exec{kFull, D}, vcc;
    std::array<Mask, kSaved> saved;
    Validity scratch = H, scc = D;
    std::map<LaneSet, uint32_t> named;   // the lanes of the latest instance of each EXEC value
};

using Rng = std::mt19937;

struct Op {
    uint32_t word = 0;
    std::vector<uint32_t> more;   // trailing dwords
    std::function<void(Wave&, Rng&)> run;
    int skip = 0;   // a branch: instructions to skip, relative to the next one
    std::function<bool(const Wave&, Rng&)> taken;
};

// A lane-wise write: the lanes in EXEC take `value`; if EXEC itself is not genuine, hardware may
// have written other lanes, so each lane also takes EXEC's validity.
template <class Value>
void write_lanes(Wave& w, int d, Value value) {
    std::array<Validity, kLanes> next = w.vgpr[d];
    for (int lane = 0; lane < kLanes; ++lane) {
        if (w.exec.lanes >> lane & 1u) next[lane] = value(lane);
        next[lane] = join(next[lane], w.exec.validity);
    }
    w.vgpr[d] = next;
}

Mask compare(const Wave& w, int a, int b, Rng& rng) {
    Mask out{w.exec.lanes & static_cast<uint32_t>(rng()), w.exec.validity};
    for (int lane = 0; lane < kLanes; ++lane)
        if (w.exec.lanes >> lane & 1u)
            out.validity = join(out.validity, join(w.vgpr[a][lane], w.vgpr[b][lane]));
    return out;
}

Op branch(uint32_t opcode, std::function<bool(const Wave&, Rng&)> taken) {
    Op op;
    op.word = sopp(opcode, 0);
    op.taken = std::move(taken);
    return op;
}

Op random_vector_op(Rng& rng, int d, int a, int b) {
    Op op;
    switch (rng() % 6) {
        case 0:
            op.word = v_mov(d, 128);
            op.run = [=](Wave& w, Rng&) { write_lanes(w, d, [](int) { return D; }); };
            break;
        case 1:
            op.word = v_mov(d, v(a));
            op.run = [=](Wave& w, Rng&) { write_lanes(w, d, [&](int l) { return w.vgpr[a][l]; }); };
            break;
        case 2:
            op.word = v_add(d, v(a), b);
            op.run = [=](Wave& w, Rng&) {
                write_lanes(w, d, [&](int l) { return join(w.vgpr[a][l], w.vgpr[b][l]); });
            };
            break;
        case 3:
            op.word = v_fmac(d, v(a), b);
            op.run = [=](Wave& w, Rng&) {
                write_lanes(w, d, [&](int l) {
                    return join(w.vgpr[d][l], join(w.vgpr[a][l], w.vgpr[b][l]));
                });
            };
            break;
        case 4: {
            const auto words = v_mov_next_lane(d, a);
            op.word = words[0];
            op.more = {words[1]};
            op.run = [=](Wave& w, Rng&) {
                const auto old = w.vgpr[a];
                write_lanes(w, d, [&](int l) { return old[(l + 1) % kLanes]; });
            };
            break;
        }
        default:
            op.word = v_cndmask(d, v(a), b);
            op.run = [=](Wave& w, Rng&) {
                write_lanes(w, d, [&](int l) {
                    return join(w.vcc.validity, join(w.vgpr[a][l], w.vgpr[b][l]));
                });
            };
    }
    return op;
}

Op random_mask_op(Rng& rng, int d, int a, int b) {
    Op op;
    const int s = static_cast<int>(rng() % kSaved);
    const uint32_t reg = static_cast<uint32_t>(2 * s);
    const auto combine = [](Validity x, Validity y) { return join(x, y); };
    switch (rng() % 15) {
        case 0:
            op.word = v_cmp(v(a), b);
            op.run = [=](Wave& w, Rng& r) { w.vcc = compare(w, a, b, r); };
            break;
        case 1:
            op.word = v_cmpx(v(a), b);
            op.run = [=](Wave& w, Rng& r) { w.exec = compare(w, a, b, r); };
            break;
        case 2:
        case 3:
            op.word = s_and_saveexec(reg, kVcc);
            op.run = [=](Wave& w, Rng&) {
                w.saved[s] = w.exec;
                w.exec = {w.exec.lanes & w.vcc.lanes, combine(w.exec.validity, w.vcc.validity)};
                w.scc = w.exec.validity;
            };
            break;
        case 4:
        case 5:
            op.word = s_andn2_64(kExec, reg, kExec);
            op.run = [=](Wave& w, Rng&) {
                w.exec = {w.saved[s].lanes & ~w.exec.lanes,
                          combine(w.exec.validity, w.saved[s].validity)};
                w.scc = w.exec.validity;
            };
            break;
        case 6:
            op.word = s_or_64(kExec, kExec, reg);
            op.run = [=](Wave& w, Rng&) {
                w.exec = {w.saved[s].lanes | w.exec.lanes,
                          combine(w.exec.validity, w.saved[s].validity)};
                w.scc = w.exec.validity;
            };
            break;
        case 7:
            op.word = s_mov64(kExec, reg);
            op.run = [=](Wave& w, Rng&) { w.exec = w.saved[s]; };
            break;
        case 8:
            op.word = s_mov64(reg, kExec);
            op.run = [=](Wave& w, Rng&) { w.saved[s] = w.exec; };
            break;
        case 11:
        case 12: {   // a mask narrowed or split while it is saved
            const bool keep = rng() % 2 == 0;
            op.word = keep ? s_and_64(reg, reg, kVcc) : s_andn2_64(reg, reg, kVcc);
            op.run = [=](Wave& w, Rng&) {
                Mask& saved = w.saved[s];
                saved.lanes &= keep ? w.vcc.lanes : ~w.vcc.lanes;
                w.scc = saved.validity = combine(saved.validity, w.vcc.validity);
            };
            break;
        }
        case 13:
            op.word = s_or_64(reg, reg, kVcc);
            op.run = [=](Wave& w, Rng&) {
                Mask& saved = w.saved[s];
                saved.lanes |= w.vcc.lanes;
                w.scc = saved.validity = combine(saved.validity, w.vcc.validity);
            };
            break;
        case 9:
        case 10: {
            const bool exec_first = rng() % 2 == 0;
            const uint32_t zero = 128, x = exec_first ? kExec : zero, y = exec_first ? zero : kExec;
            op.word = s_cselect_64(reg, x, y);
            op.run = [=](Wave& w, Rng& r) {
                const bool scc = r() % 2 == 0;
                w.saved[s] = {scc == exec_first ? w.exec.lanes : 0u,
                              combine(w.scc, w.exec.validity)};
            };
            break;
        }
        default:
            op.word = v_readfirstlane(kScratchSgpr, static_cast<uint32_t>(a));
            op.run = [=](Wave& w, Rng&) {
                int lane = 0;
                while (lane < kLanes && !(w.exec.lanes >> lane & 1u)) ++lane;
                w.scratch = join(w.exec.validity, w.vgpr[a][lane == kLanes ? 0 : lane]);
            };
    }
    (void)d;
    return op;
}

Op random_op(Rng& rng) {
    const int d = static_cast<int>(rng() % kVgprs), a = static_cast<int>(rng() % kVgprs),
              b = static_cast<int>(rng() % kVgprs);
    switch (rng() % 12) {
        case 0: return branch(kExecz, [](const Wave& w, Rng&) { return !w.exec.lanes; });
        case 1: return branch(kExecnz, [](const Wave& w, Rng&) { return w.exec.lanes != 0; });
        case 2: return branch(kVccnz, [](const Wave& w, Rng&) { return w.vcc.lanes != 0; });
        case 3: return branch(kScc0, [](const Wave&, Rng& r) { return r() % 2 == 0; });
        case 4: return branch(kBranch, [](const Wave&, Rng&) { return true; });
        case 5:
        case 6:
        case 7:
        case 8: return random_mask_op(rng, d, a, b);
        default: return random_vector_op(rng, d, a, b);
    }
}

struct Tally {
    size_t facts = 0, confined = 0, exact = 0;
};

struct Case {
    std::vector<Op> ops;
    std::vector<uint32_t> words;
    std::vector<Validity> seeds;
    std::unique_ptr<Program> program;
};

Case random_case(Rng& rng, size_t length) {
    Case out;
    for (size_t i = 0; i < length; ++i) out.ops.push_back(random_op(rng));
    std::vector<int> pc{0};
    for (const Op& op : out.ops) pc.push_back(pc.back() + 1 + static_cast<int>(op.more.size()));
    for (size_t i = 0; i < length; ++i) {
        Op& op = out.ops[i];
        if (op.taken) {
            const int target = static_cast<int>(rng() % (length + 1));
            op.skip = target - static_cast<int>(i) - 1;
            op.word |= static_cast<uint32_t>(pc[target] - pc[i] - 1) & 0xFFFFu;
        }
        out.words.push_back(op.word);
        out.words.insert(out.words.end(), op.more.begin(), op.more.end());
    }
    out.words.push_back(kEndpgm);
    Entry entry;
    for (int reg = 0; reg < kVgprs; ++reg) {
        const Validity seed = static_cast<Validity>(rng() % 3);
        out.seeds.push_back(seed);
        entry[vgpr_word(reg)] = seed;
    }
    entry[kVcc] = entry[kVcc + 1] = entry[kSccWord] =
        D;   // usable masks from the first instruction on
    out.program = analyze(out.words, entry);
    return out;
}

std::string listing(const Case& c) {
    std::ostringstream text;
    for (uint32_t word : c.words) text << std::hex << word << ' ';
    for (Validity seed : c.seeds) text << validity_name(seed) << ' ';
    return text.str();
}

uint32_t lanes_of(const Wave& w, LaneSet set) {
    if (set == kNoLanes) return 0;
    if (set == kAllLanes) return kFull;
    const auto found = w.named.find(set);
    EXPECT_NE(found, w.named.end()) << "a fact names an EXEC value no instance of which has run";
    return found == w.named.end() ? 0 : found->second;
}

// Does the fact hold of `truth`, one validity per lane?
bool holds(const Wave& w, const WordFact& fact, const std::array<Validity, kLanes>& truth) {
    const uint32_t defined = lanes_of(w, fact.defined_in), no_hard = lanes_of(w, fact.no_hard_in);
    for (int lane = 0; lane < kLanes; ++lane) {
        if ((defined >> lane & 1u) && truth[lane] != D) return false;
        if ((no_hard >> lane & 1u) && truth[lane] == H) return false;
    }
    return true;
}

// A scalar has one validity; the fact speaks when its set is not empty.
bool holds_scalar(const Wave& w, const WordFact& fact, Validity truth) {
    return !(lanes_of(w, fact.defined_in) && truth != D) &&
           !(lanes_of(w, fact.no_hard_in) && truth == H);
}

void check(const Case& c, const Wave& w, uint32_t block, uint32_t inst, Tally& tally) {
    const WordFacts& facts = *c.program->facts;
    const FactState state = facts.facts_at(block, inst);
    for (int reg = 0; reg < kVgprs; ++reg) {
        const WordFact fact = facts.fact(state, vgpr_word(reg));
        ASSERT_TRUE(holds(w, fact, w.vgpr[reg]))
            << "v" << reg << " at " << inst << ": " << listing(c);
        ++tally.facts;
        tally.confined += fact.defined_in != kAllLanes && fact.defined_in != kNoLanes;
        tally.exact += fact.defined_in == kAllLanes;
    }
    const auto scalar = [&](uint32_t word, Validity truth) {
        ASSERT_TRUE(holds_scalar(w, facts.fact(state, scalar_word(static_cast<int>(word))), truth))
            << "s" << word << " at " << inst << ": " << listing(c);
    };
    scalar(kVcc, w.vcc.validity);
    scalar(kExec, w.exec.validity);
    for (int s = 0; s < kSaved; ++s) scalar(static_cast<uint32_t>(2 * s), w.saved[s].validity);
    scalar(kScratchSgpr, w.scratch);
}

uint32_t lanes_at(const Wave& w, int location) {
    return location == cfg::kExecLocation  ? w.exec.lanes
           : location == cfg::kVccLocation ? w.vcc.lanes
                                           : w.saved[static_cast<size_t>(location) / 2].lanes;
}

// Entering a block makes a new instance of each of its phis.
void enter_block(const Program& p, Wave& w, uint32_t block) {
    for (uint32_t id = 0; id < p.values.values.size(); ++id) {
        const cfg::ExecValue& value = p.values.values[id];
        if (value.kind == cfg::ExecValue::Kind::Phi && value.block == block)
            w.named[p.lanes().of(id)] = lanes_at(w, value.location);
    }
}

void execute(const Case& c, Rng& rng, Tally& tally) {
    const Program& p = *c.program;
    Wave w;
    for (int reg = 0; reg < kVgprs; ++reg) w.vgpr[reg].fill(c.seeds[static_cast<size_t>(reg)]);
    w.named[p.lanes().of(0)] = kFull;
    w.vcc = {static_cast<uint32_t>(rng()) & kFull, D};
    int inst = 0;
    for (int steps = 0; steps < 60 && inst < static_cast<int>(c.ops.size()); ++steps) {
        const uint32_t at = static_cast<uint32_t>(inst);
        const uint32_t block = p.block_of(at);
        if (p.cfg.blocks[block].first == at) enter_block(p, w, block);
        check(c, w, block, at, tally);
        if (testing::Test::HasFatalFailure()) return;
        const Op& op = c.ops[at];
        if (op.taken) {
            inst += 1 + (op.taken(w, rng) ? op.skip : 0);
            continue;
        }
        op.run(w, rng);
        for (const auto& [location, value] : p.values.defined[at])
            if (p.values.values[value].same_as == cfg::kNone)
                w.named[p.lanes().of(value)] = lanes_at(w, location);
        ++inst;
    }
}

TEST(IrWordFactsSoundness, EveryFactHoldsOnEveryExecutedPath) {
    // NOLINTNEXTLINE(bugprone-random-generator-seed): a failure must be reproducible.
    Rng rng(20260101);
    Tally tally;
    for (int program = 0; program < 20000; ++program) {
        const Case c = random_case(rng, 6 + rng() % 18);
        for (int run = 0; run < 6; ++run) {
            execute(c, rng, tally);
            if (HasFatalFailure()) return;
        }
    }
    // The oracle only refutes; these show it had something to refute.
    EXPECT_GT(tally.facts, 500000u);
    EXPECT_GT(tally.confined, tally.facts / 50);
    EXPECT_GT(tally.exact, tally.facts / 20);
    RecordProperty("facts", std::to_string(tally.facts));
    RecordProperty("confined", std::to_string(tally.confined));
}

}   // namespace
