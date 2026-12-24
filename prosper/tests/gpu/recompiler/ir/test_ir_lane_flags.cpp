// test_ir_lane_flags -- ir/analysis/lane_flags: which lanes a bool kept in a VGPR can select.
//
// The random programs are executed with real values, so a claimed "these lanes lie within those" is
// compared with the lanes. LF_SEED=<n> draws other programs than the ones every run has.
#include "gpu/recompiler/ir/word_facts_fixture.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <vector>

using namespace prosper::test::word_facts;
using prosper::test::cfg_streams::kEndpgm;
using prosper::test::cfg_streams::kExecz;
using prosper::test::cfg_streams::kScc0;
using prosper::test::cfg_streams::sopp;

namespace {

constexpr Validity D = Validity::Defined, H = Validity::Hard;
constexpr uint32_t kZero = 128, kOne = 129;   // inline constants
constexpr uint32_t kNe = 0xc5, kLt = 0xc1, kEq = 0xc2, kX = 0x10;   // V_CMP_*_U32; + kX: V_CMPX

constexpr uint32_t compare_word(uint32_t op, uint32_t src0, uint32_t vsrc1) {
    return 0x7C000000u | op << 17 | vsrc1 << 9 | src0;
}
constexpr uint32_t v_and(uint32_t d, uint32_t src0, uint32_t v1) {
    return vop2(0x1b, d, src0, v1);
}
constexpr uint32_t v_or(uint32_t d, uint32_t src0, uint32_t v1) {
    return vop2(0x1c, d, src0, v1);
}

// v1 = v0; if (v1 != 0) { v3 = 1; v1 = <a bool>; } v1 &= v2; if (v1 != 0) read v3;
// Lanes that skipped the first arm still have v1 = 0, so none of them reads v3.
struct FlagProgram {
    uint32_t copy = v_mov(1, v(0)), first = compare_word(kNe + kX, kZero, 1),
             write = v_cndmask(1, kZero, 4), reset = s_mov64(kExec, 0), combine = v_and(1, v(2), 1),
             second = compare_word(kNe + kX, kZero, 1);
    Validity last_read() const {
        const std::vector<uint32_t> words{s_mov64(0, kExec),
                                          copy,
                                          first,
                                          sopp(kExecz, 2),
                                          v_mov(3, kOne),
                                          write,
                                          reset,
                                          combine,
                                          second,
                                          v_mov(5, v(3)),
                                          kEndpgm};
        return analyze(words, {{vgpr_word(0), D},
                               {vgpr_word(1), D},
                               {vgpr_word(2), D},
                               {vgpr_word(4), D},
                               {kVcc, D},
                               {kVcc + 1, D}})
            ->at(9, vgpr_word(3));
    }
};

TEST(IrLaneFlags, AWordWrittenWhereTheFlagIsSetIsKnownWhereTheFlagIsRead) {
    const FlagProgram same;
    EXPECT_EQ(same.last_read(), D);
    FlagProgram other = same;
    other.second = compare_word(kNe + kX, kZero, 2);
    EXPECT_EQ(other.last_read(), H) << "v2 is not the flag";
    other = same;
    other.combine = v_or(1, v(2), 1);
    EXPECT_EQ(other.last_read(), H) << "v2 can set it in other lanes";
    other = same;
    other.combine = v_or(1, kZero, 1);
    EXPECT_EQ(other.last_read(), D);
    other = same;
    other.combine = v_add(1, v(2), 1);
    EXPECT_EQ(other.last_read(), H) << "an addition is not followed";
    other = same;
    other.second = compare_word(kEq + kX, kZero, 1);
    EXPECT_EQ(other.last_read(), H) << "the lanes where it is zero";
    other = same;
    other.second = compare_word(kLt + kX, kZero, 1);
    EXPECT_EQ(other.last_read(), D);
    other = same;
    other.first = compare_word(kNe + kX, kOne, 1);
    EXPECT_EQ(other.last_read(), H) << "v1 is nonzero in lanes that skipped the arm";
}

// The relation between the masks two instructions define.
bool within(const Program& p, uint32_t inner, uint32_t outer) {
    const auto set = [&](uint32_t inst) {
        return p.lanes().of(p.values.defined[inst].front().second);
    };
    return p.lanes().within(set(inner), set(outer));
}

// v1 = 0; do { X = lanes where v1 != 0; S = lanes where v2 != 0; v1 = S ? 1 : 0; } while (scc);
// X lies within the S of the pass before, which is not the S that the pass goes on to make.
TEST(IrLaneFlags, AMaskOfThePassBeforeIsNotThisPassesMask) {
    const uint32_t test_v1 = compare_word(kNe, kZero, 1);
    const std::vector<uint32_t> once{v_mov(1, kZero),
                                     s_mov64(2, kVcc),
                                     compare_word(kNe, kZero, 2),
                                     v_cndmask(1, kZero, 4),
                                     s_mov64(2, kVcc),
                                     test_v1,
                                     kEndpgm};
    EXPECT_TRUE(within(*analyze(once, {}), 5, 2)) << "without a loop it is the same S";
    const std::vector<uint32_t> loop{
        v_mov(1, kZero),        test_v1,         s_mov64(2, kVcc), compare_word(kNe, kZero, 2),
        v_cndmask(1, kZero, 4), sopp(kScc0, -5), kEndpgm};
    EXPECT_FALSE(within(*analyze(loop, {}), 1, 3));
}

// S = lanes where v2 != 0; v1 = S ? 1 : 0; s[0:1] = EXEC;
// do { EXEC = W = lanes where v3 != 0; X = lanes where v1 != 0;
//      EXEC = s[0:1]; v1 = 1; EXEC = W; v1 = S ? 1 : 0; EXEC = s[0:1]; } while (scc);
// v1 is zero outside S in the W of the pass before only.
TEST(IrLaneFlags, ZeroesInAMaskOfThePassBeforeAreNotInThisPassesMask) {
    const auto body = [](uint32_t set_all) {
        return std::vector<uint32_t>{0xD4C50004u,
                                     kZero | v(2) << 9,   // s[4:5] = S
                                     0xD5010001u,
                                     kZero | kOne << 9 | 4u << 18,
                                     s_mov64(0, kExec),
                                     compare_word(kNe + kX, kZero, 3),
                                     s_mov64(2, kExec),   // W
                                     compare_word(kNe, kZero, 1),   // X
                                     s_mov64(kExec, 0),
                                     set_all,
                                     s_mov64(kExec, 2),
                                     0xD5010001u,
                                     kZero | kOne << 9 | 4u << 18,
                                     s_mov64(kExec, 0),
                                     sopp(kScc0, -10),
                                     kEndpgm};
    };
    EXPECT_TRUE(within(*analyze(body(v_mov(5, kOne)), {}), 5, 0)) << "v1 never set elsewhere";
    EXPECT_FALSE(within(*analyze(body(v_mov(1, kOne)), {}), 5, 0));
}

constexpr int kLanes = 4, kVgprs = 4, kPairs = 2;
constexpr uint32_t kFull = (1u << kLanes) - 1;
using Rng = std::mt19937;

struct Wave {
    std::array<std::array<uint32_t, kLanes>, kVgprs> vgpr{};
    std::map<uint32_t, uint32_t> mask;   // by SGPR
    uint32_t& exec() { return mask[kExec]; }
};

struct Op {
    uint32_t word = 0;
    uint32_t extra = 0;
    bool two = false;   // `extra` is part of it
    std::function<void(Wave&)> run;
    int branch = 0;   // 1: s_cbranch_execz, 2: s_cbranch_scc0
};

uint32_t source_word(int source) {   // 0 and 1 are themselves, then the VGPRs
    return source < 2 ? kZero + static_cast<uint32_t>(source)
                      : v(static_cast<uint32_t>(source - 2));
}
uint32_t read(const Wave& w, int source, int lane) {
    return source < 2 ? static_cast<uint32_t>(source)
                      : w.vgpr[static_cast<size_t>(source - 2)][static_cast<size_t>(lane)];
}

Op vector_op(uint32_t word, int d, std::function<uint32_t(const Wave&, int)> value) {
    Op op;
    op.word = word;
    op.run = [d, value = std::move(value)](Wave& w) {
        const Wave before = w;
        for (int lane = 0; lane < kLanes; ++lane)
            if (w.exec() >> lane & 1u)
                w.vgpr[static_cast<size_t>(d)][static_cast<size_t>(lane)] = value(before, lane);
    };
    return op;
}

Op compare_op(uint32_t kind, int a, int b, int to) {   // `to`: an SGPR pair, VCC or EXEC
    Op op;
    const uint32_t src1 = static_cast<uint32_t>(b);
    if (static_cast<uint32_t>(to) == kExec || static_cast<uint32_t>(to) == kVcc) {
        op.word = compare_word(kind + (static_cast<uint32_t>(to) == kExec ? kX : 0), source_word(a),
                               src1);
    } else {
        op.word = 0xD4000000u | kind << 16 | static_cast<uint32_t>(to);
        op.extra = source_word(a) | v(src1) << 9;
        op.two = true;
    }
    op.run = [=](Wave& w) {
        uint32_t lanes = 0;
        for (int lane = 0; lane < kLanes; ++lane) {
            const uint32_t x = read(w, a, lane), y = read(w, b + 2, lane);
            const bool hit = kind == kNe ? x != y : kind == kLt ? x < y : x == y;
            if (hit) lanes |= 1u << lane;
        }
        w.mask[static_cast<uint32_t>(to)] = lanes & w.exec();
    };
    return op;
}

Op random_op(Rng& rng) {
    const auto pick = [&](int n) { return static_cast<int>(rng() % static_cast<uint32_t>(n)); };
    const std::array<int, 4> masks{0, 2, static_cast<int>(kVcc), static_cast<int>(kExec)};
    const int d = pick(kVgprs), a = pick(kVgprs + 2), b = pick(kVgprs);
    const uint32_t ud = static_cast<uint32_t>(d), ub = static_cast<uint32_t>(b);
    Op op;
    switch (pick(12)) {
        case 0:
            return vector_op(v_mov(ud, source_word(a)), d,
                             [=](const Wave& w, int lane) { return read(w, a, lane); });
        case 1: {
            op = vector_op(v_cndmask(ud, source_word(pick(3) ? 0 : a), ub), d, {});
            const int zero = (op.word & 0x1ffu) == kZero ? 0 : a;
            return vector_op(op.word, d, [=](const Wave& w, int lane) {
                return w.mask.at(kVcc) >> lane & 1u ? read(w, b + 2, lane) : read(w, zero, lane);
            });
        }
        case 2: {   // v_cndmask_b32_e64 vD, 0, vB, s[n:n+1]
            const uint32_t from = static_cast<uint32_t>(2 * pick(kPairs));
            op = vector_op(0xD5010000u | ud, d, [=](const Wave& w, int lane) {
                return w.mask.at(from) >> lane & 1u ? read(w, b + 2, lane) : 0u;
            });
            op.extra = kZero | v(ub) << 9 | from << 18;
            op.two = true;
            return op;
        }
        case 3:
        case 4:
            return vector_op(v_and(ud, source_word(a), ub), d, [=](const Wave& w, int lane) {
                return read(w, a, lane) & read(w, b + 2, lane);
            });
        case 5:
            return vector_op(v_or(ud, source_word(a), ub), d, [=](const Wave& w, int lane) {
                return read(w, a, lane) | read(w, b + 2, lane);
            });
        case 6:
        case 7:
        case 8:
            return compare_op(std::array{kNe, kNe, kNe, kLt, kEq}[rng() % 5], pick(4) ? 0 : a, b,
                              masks[rng() % 4]);
        case 9: {   // a mask operation
            const uint32_t to = static_cast<uint32_t>(masks[rng() % 4]),
                           x = static_cast<uint32_t>(masks[rng() % 4]),
                           y = static_cast<uint32_t>(masks[rng() % 4]);
            const int kind = pick(3);
            op.word = kind == 0   ? s_and_64(to, x, y)
                      : kind == 1 ? s_or_64(to, x, y)
                                  : s_andn2_64(to, x, y);
            op.run = [=](Wave& w) {
                const uint32_t p = w.mask[x], q = w.mask[y];
                w.mask[to] = kind == 0 ? p & q : kind == 1 ? p | q : p & ~q;
            };
            return op;
        }
        case 10: {
            const uint32_t to = static_cast<uint32_t>(2 * pick(kPairs));
            const uint32_t from = pick(2) ? kVcc : 2 * static_cast<uint32_t>(pick(kPairs));
            if (pick(2)) {
                op.word = s_and_saveexec(to, from);
                op.run = [=](Wave& w) {
                    const uint32_t mask = w.mask[from], old = w.exec();
                    w.mask[to] = old;
                    w.exec() = mask & old;
                };
            } else {
                const bool save = pick(2);
                op.word = save ? s_mov64(to, kExec) : s_mov64(kExec, to);
                op.run = [=](Wave& w) {
                    if (save)
                        w.mask[to] = w.exec();
                    else
                        w.exec() = w.mask[to];
                };
            }
            return op;
        }
        default: op.branch = 1 + pick(2); return op;
    }
}

struct Tally {
    size_t claims = 0, by_flag = 0, tight = 0;
};

// Every relation between two masks that both name their latest instance here.
void check(const Program& p, const LaneSets& without, const std::map<LaneSet, uint32_t>& named,
           const std::set<LaneSet>& current, const std::string& text, Tally& tally) {
    for (const LaneSet inner : current)
        for (const LaneSet outer : current) {
            if (inner == outer || !p.lanes().within(inner, outer)) continue;
            const uint32_t in = named.at(inner), out = named.at(outer);
            ++tally.claims;
            if (!without.within(inner, outer)) {
                ++tally.by_flag;
                tally.tight += in != 0 && out != kFull;
            }
            ASSERT_EQ(in & ~out, 0u) << "set " << inner << " in " << outer << ": " << text;
        }
}

void execute(const Program& p, const LaneSets& without, const std::vector<Op>& ops,
             const std::vector<int>& targets, const std::string& text, Rng& rng, Tally& tally) {
    Wave w;
    for (auto& reg : w.vgpr)
        for (uint32_t& lane : reg) lane = rng() % 3;
    for (const uint32_t mask : {0u, 2u, kVcc}) w.mask[mask] = static_cast<uint32_t>(rng()) & kFull;
    w.exec() = kFull;
    std::map<LaneSet, uint32_t> named{{p.lanes().of(0), kFull}};
    std::set<LaneSet> current{p.lanes().of(0)};
    size_t at = 0;
    for (int steps = 0; steps < 60 && at < ops.size(); ++steps) {
        const uint32_t inst = static_cast<uint32_t>(at), block = p.block_of(inst);
        if (p.cfg.blocks[block].first == inst) {
            std::erase_if(current,
                          [&](LaneSet set) { return !p.lanes().valid_at_entry(set, block); });
            for (uint32_t id = 0; id < p.values.values.size(); ++id) {
                const cfg::ExecValue& value = p.values.values[id];
                if (value.kind != cfg::ExecValue::Kind::Phi || value.block != block ||
                    value.same_as != cfg::kNone)
                    continue;
                const uint32_t from = value.location == cfg::kExecLocation
                                          ? kExec
                                          : static_cast<uint32_t>(value.location);
                named[p.lanes().of(id)] = w.mask[from];
                current.insert(p.lanes().of(id));
            }
            check(p, without, named, current, text, tally);
        }
        const Op& op = ops[at];
        if (op.branch) {
            const bool taken = op.branch == 1 ? w.exec() == 0 : rng() % 2;
            at = taken ? static_cast<size_t>(targets[at]) : at + 1;
            continue;
        }
        op.run(w);
        for (const auto& [location, value] : p.values.defined[inst]) {
            if (p.values.values[value].same_as != cfg::kNone) continue;
            const uint32_t from =
                location == cfg::kExecLocation ? kExec : static_cast<uint32_t>(location);
            named[p.lanes().of(value)] = w.mask[from];
            current.insert(p.lanes().of(value));
        }
        check(p, without, named, current, text, tally);
        if (testing::Test::HasFailure()) return;
        ++at;
    }
}

TEST(IrLaneFlags, EveryRelationHoldsInExecutedPrograms) {
    const char* sweep = std::getenv("LF_SEED");   // NOLINT(concurrency-mt-unsafe): one thread
    // NOLINTNEXTLINE(bugprone-random-generator-seed): a failure must be reproducible.
    Rng rng(20261224u +
            (sweep ? 1000u * static_cast<uint32_t>(std::strtoul(sweep, nullptr, 10)) : 0u));
    Tally tally;
    for (int program = 0; program < 20000 && !HasFailure(); ++program) {
        std::vector<Op> ops(6 + rng() % 16);
        for (Op& op : ops) op = random_op(rng);
        std::vector<int> pc{0}, targets(ops.size(), 0);
        for (const Op& op : ops) pc.push_back(pc.back() + 1 + op.two);
        std::vector<uint32_t> words;
        std::ostringstream text;
        for (size_t i = 0; i < ops.size(); ++i) {
            if (ops[i].branch) {
                targets[i] = static_cast<int>(rng() % (ops.size() + 1));
                ops[i].word = sopp(ops[i].branch == 1 ? kExecz : kScc0,
                                   pc[static_cast<size_t>(targets[i])] - pc[i] - 1);
            }
            words.push_back(ops[i].word);
            if (ops[i].two) words.push_back(ops[i].extra);
        }
        words.push_back(kEndpgm);
        for (const uint32_t word : words) text << std::hex << word << ' ';
        const auto p = analyze(words, {});
        ASSERT_EQ(p->ins.size(), ops.size() + 1) << text.str();
        WordFactOptions plain;
        plain.ablations.lane_flags_unread = true;
        const auto q = analyze(words, {}, plain);
        for (int run = 0; run < 6 && !HasFailure(); ++run)
            execute(*p, q->lanes(), ops, targets, text.str(), rng, tally);
    }
    EXPECT_GT(tally.claims, 100000u);
    EXPECT_GT(tally.by_flag, 5000u) << "relations only the flags give";
    EXPECT_GT(tally.tight, 500u) << "of those, between lanes that exist and a set that is not all";
    RecordProperty("by_flag", static_cast<int>(tally.by_flag));
    RecordProperty("tight", static_cast<int>(tally.tight));
}

}   // namespace
