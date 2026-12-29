// test_ir_word_facts_soundness -- ir/analysis against an executed oracle. Random programs run
// lane by lane; every lane of every word carries its true validity, computed here from the
// instruction's own definition and never from the analysis' step tables. Before each executed
// instruction, every fact the analysis states must hold of the lanes it names.
//
// The programs are the same on every run. WF_SEED=<n> draws others. After a change to the analysis or
// to the oracle, sweep; a line is printed for each seed that fails:
//   seq 200 | xargs -P8 -I{} sh -c \
//     'WF_SEED={} ./test_ir_word_facts_soundness >wf_{}.log 2>&1 || echo seed {} fails'
#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"
#include "gpu/recompiler/ir/word_facts_fixture.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <set>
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
using prosper::test::cfg_streams::kVccz;
using prosper::test::cfg_streams::sopp;

namespace {

constexpr int kLanes = 4, kVgprs = 5, kSaved = 2;   // s[0:1], s[2:3] hold saved masks
constexpr uint32_t kFull = (1u << kLanes) - 1;
constexpr int kScratchSgpr = 8, kCountSgpr = 9, kLaneSgpr = 10;
constexpr Validity D = Validity::Defined, A = Validity::Arbitrary, H = Validity::Hard;

struct Mask {
    uint32_t lanes = 0;
    Validity validity = H;
    uint32_t id = 0;   // which mask it is: every write of one makes another, and 0 is two dwords
};

// 32 bits of storage as prosper has them: a dword, or the low (1) or high (2) half of a lane mask
// that is one Bool per lane and no dword.
struct Dword {
    Validity validity = H;
    int half = 0;
    uint32_t id = 0, lanes = 0;   // of a half, the mask's; of data, the lanes it would enable
    bool also_bool = false;   // a dword whose pair prosper has as a Bool too
    // Read from the first active lane of a VGPR of which some lane is not Defined. To the lowering of
    // s_bfm_b64 that is no proved source, whatever EXEC is.
    bool scoped = false;

    std::array<Validity, 2> bits{D,
                                 D};   // of the low and high 16 bits, where they were written apart

    // What an instruction that wants plain data gets: prosper has no dword for half a mask.
    Validity data() const { return join(data(0), data(1)); }
    Validity data(size_t word) const { return half ? H : join(validity, bits[word]); }
    void write_half(size_t word, Validity value) {
        bits = {data(0), data(1)};
        bits[word] = value;
        validity = D;
    }
    bool proved() const { return data() == D && !scoped; }
};
using Lanes = std::array<Dword, kLanes>;   // a VGPR
using Pair = std::array<Dword, 2>;

Lanes data_lanes(Validity validity) {
    Lanes out;
    out.fill({validity});
    return out;
}

struct Wave {
    std::array<Lanes, kVgprs> vgpr{};
    Mask exec{kFull, D, 1};
    Pair vcc;
    std::array<Pair, kSaved> saved;
    Dword scratch;
    // s9 and s10, which one_lane_acts() puts the number of a lane of EXEC in
    uint32_t count = 0, lane = 0;
    Validity count_validity = H, lane_validity = H;
    Validity scc = D;
    std::optional<bool> scc_set;   // its value where a mask operation wrote it
    void set_scc_of(const Mask& mask) { scc = mask.validity, scc_set = mask.lanes != 0; }
    void set_scc(Validity validity) { scc = validity, scc_set.reset(); }
    // Both words: only one of them may have been written since a comparison wrote the pair.
    bool vcc_zero() const { return !vcc[0].lanes && !vcc[1].lanes; }
    bool take_scc(bool guess) const { return scc_set.value_or(guess); }
    std::map<uint32_t, Dword> lds;   // by address; a dword not in it was never written
    uint32_t m0 = 0;
    Validity m0_validity = H;
    uint32_t masks = 1;   // ids handed out
    std::map<LaneSet, uint32_t> named;   // the lanes of the latest instance of each EXEC value
    std::set<LaneSet> awaited;   // values a fact may name before the program computes them
};

Mask make_mask(Wave& w, uint32_t lanes, Validity validity) {
    return {lanes, validity, ++w.masks};
}
// A pair of dwords read as a lane mask: two data dwords, or the halves of one mask.
Mask pair_mask(const Pair& pair) {
    const bool one = (!pair[0].half && !pair[1].half) ||
                     (pair[0].half == 1 && pair[1].half == 2 && pair[0].id == pair[1].id);
    return {pair[0].lanes, one ? join(pair[0].validity, pair[1].validity) : H, pair[0].id};
}
Dword half_of(const Mask& mask, int half) {
    return {mask.validity, mask.id ? half : 0, mask.id, mask.lanes};
}
Pair halves(const Mask& mask) {
    return {half_of(mask, 1), half_of(mask, 2)};
}
// The lowerings that keep a pair's dwords keep its Bool beside them.
Pair dwords(uint32_t lanes, Validity validity) {
    return {Dword{validity, 0, 0, lanes, true}, Dword{validity, 0, 0, lanes, true}};
}
bool has_bool(const Pair& pair) {
    return pair[0].half || pair[1].half || pair[0].also_bool;
}

using Rng = std::mt19937;

struct Op {
    uint32_t word = 0;
    std::vector<uint32_t> more;   // trailing dwords
    std::function<void(Wave&, Rng&)> run;
    int skip = 0;   // a branch: instructions to skip, relative to the next one
    int target = -1;   // the operation a branch goes to; -1: any
    std::function<bool(const Wave&, Rng&)> taken;
};

// A lane-wise write: `store` replaces what the lanes in EXEC hold. Where EXEC is Hard, hardware may
// have written any lanes. Where it is Arbitrary, prosper's lanes are ones hardware may have had: a
// lane that is on has the new word, and one that is off keeps a word that depends on the choice.
// `half`: the 16 bits written, or -1 for the dword.
template <class Value>
void store_lanes(const Wave& w, Lanes& cells, int half, Value value) {
    Lanes next = cells;
    for (int lane = 0; lane < kLanes; ++lane) {
        const bool on = w.exec.lanes >> lane & 1u;
        Dword& cell = next[lane];
        if (half < 0) {
            if (on) cell = {value(lane)};
            if (!on || w.exec.validity == H) cell.validity = join(cell.validity, w.exec.validity);
        } else {
            const size_t word = static_cast<size_t>(half);
            Validity now = on ? value(lane) : cell.data(word);
            if (!on || w.exec.validity == H) now = join(now, w.exec.validity);
            cell.write_half(word, now);
        }
    }
    cells = next;
}
template <class Value>
void write_lanes(Wave& w, int d, Value value) {
    store_lanes(w, w.vgpr[d], -1, value);
}

Mask compare(Wave& w, int a, int b, Rng& rng) {
    Mask out = make_mask(w, w.exec.lanes & static_cast<uint32_t>(rng()), w.exec.validity);
    for (int lane = 0; lane < kLanes; ++lane)
        if (w.exec.lanes >> lane & 1u)
            out.validity = join(out.validity, join(w.vgpr[a][lane].data(), w.vgpr[b][lane].data()));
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
            op.run = [=](Wave& w, Rng&) {
                write_lanes(w, d, [&](int l) { return w.vgpr[a][l].data(); });
            };
            break;
        case 2:
            op.word = v_add(d, v(a), b);
            op.run = [=](Wave& w, Rng&) {
                write_lanes(w, d,
                            [&](int l) { return join(w.vgpr[a][l].data(), w.vgpr[b][l].data()); });
            };
            break;
        case 3:
            op.word = v_fmac(d, v(a), b);
            op.run = [=](Wave& w, Rng&) {
                write_lanes(w, d, [&](int l) {
                    return join(w.vgpr[d][l].data(),
                                join(w.vgpr[a][l].data(), w.vgpr[b][l].data()));
                });
            };
            break;
        case 4: {
            const bool bound_ctrl = rng() % 2 == 0;
            const auto words = v_mov_next_lane(d, a, bound_ctrl);
            op.word = words[0];
            op.more = {words[1]};
            op.run = [=](Wave& w, Rng&) {
                const auto source = w.vgpr[a], old = w.vgpr[d];
                write_lanes(w, d, [&](int l) {
                    const int next = (l + 1) % kLanes;
                    if (w.exec.lanes >> next & 1u) return source[next].data();
                    return bound_ctrl ? D : old[l].data();
                });
            };
            break;
        }
        default:
            op.word = v_cndmask(d, v(a), b);
            op.run = [=](Wave& w, Rng&) {
                const Mask vcc = pair_mask(w.vcc);
                write_lanes(w, d, [&](int l) {   // a lane has one of the two
                    return join(vcc.validity, w.vgpr[vcc.lanes >> l & 1u ? b : a][l].data());
                });
            };
    }
    return op;
}

// A write of 16 bits, by SDWA with the rest preserved or by a 16-bit result.
Op random_half_op(Rng& rng, int d, int a) {
    const int half = static_cast<int>(rng() % 2);
    const uint32_t destination = static_cast<uint32_t>(d);
    Op op;
    if (rng() % 2) {   // v_mov_b32_sdwa, of either half of the source
        const uint32_t from = static_cast<uint32_t>(rng() % 2);
        op.word = v_mov(destination, 249);
        op.more = {static_cast<uint32_t>(a) | (4 + static_cast<uint32_t>(half)) << 8 | 2u << 11 |
                   (4 + from) << 16};
        op.run = [=](Wave& w, Rng&) {
            const Lanes source = w.vgpr[a];
            store_lanes(w, w.vgpr[d], half, [&](int lane) { return source[lane].data(from); });
        };
        return op;
    }
    op.word = 0xD58A0000u | static_cast<uint32_t>(half) << 14 | destination;   // v_cvt_f16_f32
    op.more = {v(static_cast<uint32_t>(a))};
    op.run = [=](Wave& w, Rng&) {
        const Lanes source = w.vgpr[a];
        store_lanes(w, w.vgpr[d], half, [&](int lane) { return source[lane].data(); });
    };
    return op;
}

// Pairs that prosper has as dwords, as a Bool or as both, and reads of one dword of them.
Op random_pair_op(Rng& rng) {
    Op op;
    const size_t to = rng() % (kSaved + 1), from = rng() % (kSaved + 1), half = rng() % 2;
    const auto pair_of = [](Wave& w, size_t at) -> Pair& {
        return at < kSaved ? w.saved[at] : w.vcc;
    };
    const auto number = [](size_t at) {
        return at < kSaved ? static_cast<uint32_t>(2 * at) : kVcc;
    };
    const uint32_t bits = rng() % 2 ? 193u : 128u;   // -1 or 0
    const uint32_t lanes = bits == 193u ? kFull : 0u;
    switch (rng() % 8) {
        case 0:
            op.word = s_mov64(number(to), bits);
            op.run = [=](Wave& w, Rng&) { pair_of(w, to) = dwords(lanes, D); };
            break;
        case 1:
            op.word = s_mov64(number(to), number(from));
            op.run = [=](Wave& w, Rng&) {
                const Pair source = pair_of(w, from);
                const Mask mask = pair_mask(source);
                pair_of(w, to) = source[0].half || source[1].half
                                     ? halves(make_mask(w, mask.lanes, mask.validity))
                                     : source;
                if (to == kSaved) w.vcc[0].also_bool = true;
            };
            break;
        case 2:   // s_bfm_b64: into VCC the Bool alone, elsewhere the dwords of a known width
            op.word = sop2(0x25, number(to), kScratchSgpr, 128);
            op.run = [=](Wave& w, Rng& r) {
                const uint32_t enabled = static_cast<uint32_t>(r()) & kFull;
                const Validity width = w.scratch.data();
                pair_of(w, to) = to == kSaved || !w.scratch.proved()
                                     ? halves(make_mask(w, enabled, width))
                                     : dwords(enabled, width);
            };
            break;
        case 3:
        case 4: {   // two Bools select a Bool; a pair with none is selected dword by dword
            op.word = s_cselect_64(number(to), number(from), bits);
            op.run = [=](Wave& w, Rng& r) {
                const Pair source = pair_of(w, from);
                const Mask mask = pair_mask(source);
                const uint32_t enabled = r() % 2 ? mask.lanes : lanes;
                const Validity validity = join(w.scc, mask.validity);
                pair_of(w, to) = has_bool(source) ? halves(make_mask(w, enabled, validity))
                                                  : dwords(enabled, validity);
                // Neither word: the high one can be spilled and reloaded as another pair's low one.
                if (!has_bool(source) && to < kSaved)
                    for (Dword& word : w.saved[to]) word.also_bool = false;
            };
            break;
        }
        case 5: {   // s_mov_b32 s8 from one dword: nothing to read in half a Bool
            const bool exec = rng() % 3 == 0;
            op.word = s_mov32(kScratchSgpr, (exec ? kExec : number(from)) + half);
            op.run = [=](Wave& w, Rng&) {
                const Dword& source = pair_of(w, from)[half];
                w.scratch = {exec ? H : source.data()};
                w.scratch.scoped = source.scoped;
            };
            break;
        }
        case 6:   // s_mov_b32 of a dword into half a pair: what Bool it had is gone
            op.word = s_mov32(number(from) + half, kScratchSgpr);
            op.run = [=](Wave& w, Rng& r) {
                Pair& pair = pair_of(w, from);
                pair[half] = {w.scratch.data(), 0, 0, static_cast<uint32_t>(r()) & kFull};
                pair[half].scoped = w.scratch.scoped;
                pair[0].also_bool = from == kSaved;
            };
            break;
        default:   // s_and_b32 vcc_lo/hi, s8, -1: the dword only when its source is known
            op.word = sop2(0x0e, kVcc + static_cast<uint32_t>(half), kScratchSgpr, 193);
            op.run = [=](Wave& w, Rng& r) {
                Dword& word = w.vcc[half];
                word = {w.scratch.data(), 0, 0, static_cast<uint32_t>(r()) & kFull, true};
                if (word.validity != D) word.half = static_cast<int>(half) + 1, word.id = ++w.masks;
                w.set_scc(word.validity);
            };
    }
    return op;
}

Op random_mask_op(Rng& rng, int d, int a, int b) {
    Op op;
    const int s = static_cast<int>(rng() % kSaved);
    const uint32_t reg = static_cast<uint32_t>(2 * s);
    const auto combine = [](Validity x, Validity y) { return join(x, y); };
    switch (rng() % 17) {
        case 16:   // s_not_b64 exec, exec
            op.word = sop1(0x08, kExec, kExec);
            op.run = [=](Wave& w, Rng&) {
                w.exec = make_mask(w, ~w.exec.lanes & kFull, w.exec.validity);
                w.set_scc_of(w.exec);
            };
            break;
        case 0:
            op.word = v_cmp(v(a), b);
            op.run = [=](Wave& w, Rng& r) { w.vcc = halves(compare(w, a, b, r)); };
            break;
        case 1:
            op.word = v_cmpx(v(a), b);
            op.run = [=](Wave& w, Rng& r) { w.exec = compare(w, a, b, r); };
            break;
        case 2:
        case 3:
            op.word = s_and_saveexec(reg, kVcc);
            op.run = [=](Wave& w, Rng&) {
                w.saved[s] = halves(make_mask(w, w.exec.lanes, w.exec.validity));
                w.exec = make_mask(w, w.exec.lanes & w.vcc[0].lanes,
                                   combine(w.exec.validity, pair_mask(w.vcc).validity));
                w.set_scc_of(w.exec);
            };
            break;
        case 4:
        case 5:
            op.word = s_andn2_64(kExec, reg, kExec);
            op.run = [=](Wave& w, Rng&) {
                const Mask saved = pair_mask(w.saved[s]);
                w.exec = make_mask(w, saved.lanes & ~w.exec.lanes,
                                   combine(w.exec.validity, saved.validity));
                w.set_scc_of(w.exec);
            };
            break;
        case 6:
            op.word = s_or_64(kExec, kExec, reg);
            op.run = [=](Wave& w, Rng&) {
                const Mask saved = pair_mask(w.saved[s]);
                w.exec = make_mask(w, saved.lanes | w.exec.lanes,
                                   combine(w.exec.validity, saved.validity));
                w.set_scc_of(w.exec);
            };
            break;
        case 7:
            op.word = s_mov64(kExec, reg);
            op.run = [=](Wave& w, Rng&) {
                const Mask saved = pair_mask(w.saved[s]);
                w.exec = make_mask(w, saved.lanes, saved.validity);
            };
            break;
        case 8:
            op.word = s_mov64(reg, kExec);
            op.run = [=](Wave& w, Rng&) {
                w.saved[s] = halves(make_mask(w, w.exec.lanes, w.exec.validity));
            };
            break;
        case 11:
        case 12: {   // a mask narrowed or split while it is saved
            const bool keep = rng() % 2 == 0;
            op.word = keep ? s_and_64(reg, reg, kVcc) : s_andn2_64(reg, reg, kVcc);
            op.run = [=](Wave& w, Rng&) {
                const Mask old = pair_mask(w.saved[s]);
                const Mask left =
                    make_mask(w, old.lanes & (keep ? w.vcc[0].lanes : ~w.vcc[0].lanes),
                              combine(old.validity, pair_mask(w.vcc).validity));
                w.set_scc_of(left);
                w.saved[s] = halves(left);
            };
            break;
        }
        case 13:
            op.word = s_or_64(reg, reg, kVcc);
            op.run = [=](Wave& w, Rng&) {
                const Mask old = pair_mask(w.saved[s]);
                const Mask both = make_mask(w, old.lanes | w.vcc[0].lanes,
                                            combine(old.validity, pair_mask(w.vcc).validity));
                w.set_scc_of(both);
                w.saved[s] = halves(both);
            };
            break;
        case 9:
        case 10: {
            const bool exec_first = rng() % 2 == 0;
            const uint32_t zero = 128, x = exec_first ? kExec : zero, y = exec_first ? zero : kExec;
            op.word = s_cselect_64(reg, x, y);
            op.run = [=](Wave& w, Rng& r) {
                const bool scc = w.take_scc(r() % 2 == 0);
                w.saved[s] = halves(make_mask(w, scc == exec_first ? w.exec.lanes : 0u,
                                              combine(w.scc, w.exec.validity)));
            };
            break;
        }
        case 14: return random_pair_op(rng);
        default:
            op.word = v_readfirstlane(kScratchSgpr, static_cast<uint32_t>(a));
            op.run = [=](Wave& w, Rng&) {
                int lane = 0;
                while (lane < kLanes && !(w.exec.lanes >> lane & 1u)) ++lane;
                w.scratch = {join(w.exec.validity, w.vgpr[a][lane == kLanes ? 0 : lane].data())};
                for (const Dword& cell : w.vgpr[a]) w.scratch.scoped |= cell.data() != D;
            };
    }
    (void)d;
    return op;
}

// Few VGPRs, lanes and addresses, so that slots are reused, overwritten and reread.
Op random_lane_spill(Rng& rng) {
    Op op;
    const uint32_t vgpr = 3 + rng() % 2, lane = rng() % 2;
    const size_t s = rng() % kSaved, half = rng() % 2;
    const uint32_t reg = static_cast<uint32_t>(2 * s + half);
    const auto store = [&](uint32_t source, uint32_t selector, auto value) {
        op.word = 0xD7610000u | vgpr;
        op.more = {source | selector << 9};
        op.run = [=](Wave& w, Rng&) { w.vgpr[vgpr][lane] = value(w); };
    };
    switch (rng() % 8) {
        case 0:
        case 1:
        case 2: store(reg, 128 + lane, [=](const Wave& w) { return w.saved[s][half]; }); break;
        case 3:
            store(kExec + static_cast<uint32_t>(half), 128 + lane,
                  [=](const Wave& w) { return half_of(w.exec, static_cast<int>(half) + 1); });
            break;
        case 4: {
            const bool ones = rng() % 2 == 0;
            store(ones ? 193u : 128u, 128 + lane,
                  [=](const Wave&) { return Dword{D, 0, 0, ones ? kFull : 0u}; });
            break;
        }
        case 5:   // the lane is chosen by s8: an unknown one may have hit any lane
            op.word = 0xD7610000u | vgpr;
            op.more = {reg | kScratchSgpr << 9};
            op.run = [=](Wave& w, Rng& r) {
                for (Dword& cell : w.vgpr[vgpr])
                    cell.validity = join(cell.validity, w.scratch.data());
                Dword& written = w.vgpr[vgpr][r() % kLanes];
                written = w.saved[s][half];
                written.validity = join(written.validity, w.scratch.data());
            };
            break;
        case 6:
            op.word = 0xD7600000u | kScratchSgpr;
            op.more = {v(vgpr) | (128 + lane) << 9};
            op.run = [=](Wave& w, Rng&) { w.scratch = w.vgpr[vgpr][lane]; };
            break;
        default:
            op.word = 0xD7600000u | reg;
            op.more = {v(vgpr) | (128 + lane) << 9};
            op.run = [=](Wave& w, Rng&) { w.saved[s][half] = w.vgpr[vgpr][lane]; };
    }
    return op;
}

Op random_lds_spill(Rng& rng) {
    static constexpr uint32_t kOffsets[] = {0, 4, 256};
    Op op;
    const uint32_t vgpr = rng() % kVgprs, offset = kOffsets[rng() % 3], base = rng() % 2 * 256;
    switch (rng() % 8) {
        case 0:
        case 1:
        case 2:   // ds_write_addtid_b32
            op.word = 0xDAC00000u | offset;
            op.more = {vgpr << 8};
            op.run = [=](Wave& w, Rng&) {
                if (w.m0_validity != D) return w.lds.clear();   // any dword may have been hit
                Lanes cells;
                for (uint32_t l = 0; l < kLanes; ++l) cells[l] = w.lds[w.m0 + offset + 4 * l];
                for (int half = 0; half < 2; ++half)
                    store_lanes(w, cells, half, [&](int lane) {
                        return w.vgpr[vgpr][lane].data(static_cast<size_t>(half));
                    });
                for (uint32_t l = 0; l < kLanes; ++l) w.lds[w.m0 + offset + 4 * l] = cells[l];
            };
            break;
        case 3:
        case 4:
        case 5:   // ds_read_addtid_b32
            op.word = 0xDAC40000u | offset;
            op.more = {vgpr << 24};
            op.run = [=](Wave& w, Rng&) {
                for (int half = 0; half < 2; ++half)
                    store_lanes(w, w.vgpr[vgpr], half, [&](int l) {
                        const auto cell = w.lds.find(w.m0 + offset + 4 * static_cast<uint32_t>(l));
                        return w.m0_validity != D || cell == w.lds.end()
                                   ? H
                                   : cell->second.data(static_cast<size_t>(half));
                    });
            };
            break;
        case 6:   // s_movk_i32 m0
            op.word = 0xB0000000u | kM0 << 16 | base;
            op.run = [=](Wave& w, Rng&) { w.m0 = base, w.m0_validity = D; };
            break;
        default:   // s_mov_b32 m0, s8, or ds_write_b32
            if (rng() % 2) {
                op.word = s_mov32(kM0, kScratchSgpr);
                op.run = [=](Wave& w, Rng&) { w.m0 = base, w.m0_validity = w.scratch.data(); };
            } else {
                op.word = 0xD8340000u;
                op.more = {vgpr << 8 | vgpr};
                op.run = [](Wave& w, Rng&) { w.lds.clear(); };
            }
    }
    return op;
}

enum class Spills { None, Lanes, Lds };

Op random_op(Rng& rng, Spills spills) {
    if (spills != Spills::None && rng() % 2)
        return spills == Spills::Lanes ? random_lane_spill(rng) : random_lds_spill(rng);
    const int d = static_cast<int>(rng() % kVgprs), a = static_cast<int>(rng() % kVgprs),
              b = static_cast<int>(rng() % kVgprs);
    switch (rng() % 12) {
        case 0: return branch(kExecz, [](const Wave& w, Rng&) { return !w.exec.lanes; });
        case 1: return branch(kExecnz, [](const Wave& w, Rng&) { return w.exec.lanes != 0; });
        case 2: return branch(kVccnz, [](const Wave& w, Rng&) { return !w.vcc_zero(); });
        case 3:
            return branch(kScc0, [](const Wave& w, Rng& r) { return !w.take_scc(r() % 2 != 0); });
        case 4: return branch(kBranch, [](const Wave&, Rng&) { return true; });
        case 5:
        case 6:
        case 7:
        case 8: return random_mask_op(rng, d, a, b);
        case 9:   // a lane slot is a whole dword here, so its VGPRs are never written by halves
            if (spills != Spills::Lanes) return random_half_op(rng, d, a);
            [[fallthrough]];
        default: return random_vector_op(rng, d, a, b);
    }
}

// d = a or a & ~b, or a & b; EXEC, VCC or a saved mask each.
Op mask_step(uint32_t op, uint32_t d, uint32_t a, uint32_t b = 0) {
    constexpr uint32_t kMove = 0, kAnd = 0x0f;
    const auto read = [](Wave& w, uint32_t reg) {
        return reg == kExec  ? make_mask(w, w.exec.lanes, w.exec.validity)
               : reg == kVcc ? pair_mask(w.vcc)
                             : pair_mask(w.saved[reg / 2]);
    };
    Op out;
    out.word = op == kMove ? sop1(0x04, d, a) : sop2(op, d, a, b);
    out.run = [=](Wave& w, Rng&) {
        Mask value = read(w, a);
        if (op != kMove) {
            const Mask other = read(w, b);
            value = make_mask(w, value.lanes & (op == kAnd ? other.lanes : ~other.lanes),
                              join(value.validity, other.validity));
            w.set_scc_of(value);
        }
        if (d == kExec)
            w.exec = value;
        else
            (d == kVcc ? w.vcc : w.saved[d / 2]) = halves(value);
    };
    return out;
}

// A loop that takes lanes out of EXEC and out of the mask it carries, sometimes one that is almost
// that: the shape random programs never get to. Its back edge's target is operation `back`.
std::vector<Op> narrowing_loop(Rng& rng, size_t& back) {
    std::vector<Op> ops;
    const auto step = [&](const Op& op) {
        if (rng() % 24) ops.push_back(op);
        while (rng() % 8 == 0) ops.push_back(random_op(rng, Spills::None));
    };
    const auto vgpr = [&] { return static_cast<int>(rng() % kVgprs); };
    const uint32_t mask = 2 * static_cast<uint32_t>(rng() % kSaved);
    const uint32_t op = rng() % 3 ? 0x15 : 0x0f;
    const auto mostly = [&](uint32_t reg) {
        return rng() % 6 ? reg : 2 * static_cast<uint32_t>(rng() % kSaved);
    };
    if (rng() % 2) {   // enter with fewer lanes than a mask saved before has
        for (uint32_t saved = 0; saved < 2 * kSaved; saved += 2)
            if (saved != mask) ops.push_back(mask_step(0, saved, kExec));
        ops.push_back(mask_step(0x0f, kExec, kExec, kVcc));
    }
    step(mask_step(0, mask, rng() % 6 ? kExec : kVcc));
    back = ops.size();
    const int a = vgpr(), b = vgpr();
    Op compared;
    compared.word = v_cmp(v(a), b);
    compared.run = [=](Wave& w, Rng& r) { w.vcc = halves(compare(w, a, b, r)); };
    step(compared);
    step(mask_step(op, kExec, kExec, kVcc));
    step(mask_step(op, mostly(mask), mostly(mask), kVcc));
    step(random_vector_op(rng, vgpr(), vgpr(), vgpr()));
    step(mask_step(0, kExec, mostly(mask)));
    if (rng() % 2) step(random_mask_op(rng, vgpr(), vgpr(), vgpr()));
    ops.push_back(
        rng() % 2 ? branch(kExecnz, [](const Wave& w, Rng&) { return w.exec.lanes != 0; })
                  : branch(kScc0, [](const Wave& w, Rng& r) { return !w.take_scc(r() % 4 == 0); }));
    return ops;
}

// The same with several ways out, each with the lanes the carried mask then has: the ones it may
// still have after EXEC lost them are those a compare in the loop took out of EXEC alone.
std::vector<Op> loop_with_exits(Rng& rng) {
    constexpr uint32_t kAnd = 0x0f, kAndn2 = 0x15;
    std::vector<Op> ops;
    std::vector<size_t> exits;
    const auto step = [&](const Op& op) {
        if (rng() % 24) ops.push_back(op);
        if (rng() % 12 == 0) ops.push_back(random_op(rng, Spills::None));
    };
    const auto exit = [&](uint32_t opcode, std::function<bool(const Wave&, Rng&)> taken) {
        exits.push_back(ops.size());
        ops.push_back(branch(opcode, std::move(taken)));
    };
    const auto exec_empty = [](const Wave& w, Rng&) { return !w.exec.lanes; };
    const auto vgpr = [&] { return static_cast<int>(rng() % kVgprs); };
    const auto vectors = [&] {
        for (uint32_t i = rng() % 3; i; --i) step(random_vector_op(rng, vgpr(), vgpr(), vgpr()));
    };
    const auto compared = [&] {
        Op op;
        const int a = vgpr(), b = vgpr();
        op.word = v_cmp(v(a), b);
        op.run = [=](Wave& w, Rng& r) { w.vcc = halves(compare(w, a, b, r)); };
        return op;
    };
    const uint32_t mask = 2 * static_cast<uint32_t>(rng() % kSaved);
    const auto narrow = [&](uint32_t op) {
        const bool mask_first = rng() % 2;
        if (mask_first) step(mask_step(op, mask, mask, kVcc));
        step(mask_step(op, kExec, kExec, kVcc));
        if (!mask_first) step(mask_step(op, mask, mask, kVcc));
    };
    if (rng() % 3 == 0) ops.push_back(mask_step(kAnd, kExec, kExec, kVcc));
    if (rng() % 2) step(mask_step(0, 2 - mask, kExec));
    step(mask_step(0, mask, kExec));
    const size_t back = ops.size();
    if (rng() % 2) exit(kExecz, exec_empty);
    vectors();
    if (rng() % 2) {
        step(compared());
        narrow(kAnd);
        exit(kVccz, [](const Wave& w, Rng&) { return w.vcc_zero(); });
    }
    vectors();
    if (rng() % 4) {
        Op left;
        const int a = vgpr(), b = vgpr();
        left.word = v_cmpx(v(a), b);
        left.run = [=](Wave& w, Rng& r) { w.exec = compare(w, a, b, r); };
        step(left);
        exit(kExecz, exec_empty);
        vectors();
    }
    step(compared());
    narrow(kAndn2);
    ops.push_back(branch(kExecnz, [](const Wave& w, Rng&) { return w.exec.lanes != 0; }));
    ops.back().target = static_cast<int>(back);
    for (const size_t from : exits) ops[from].target = static_cast<int>(ops.size());
    ops.push_back(mask_step(0, kExec, rng() % 6 ? mask : 2 - mask));
    return ops;
}

// One lane does the work and hands its result to the others: a lane EXEC is reduced to, or the
// first or last lane of EXEC, found with a scan. Sometimes it is almost that.
std::vector<Op> one_lane_acts(Rng& rng, Spills spills) {
    std::vector<Op> ops;
    const auto step = [&](const Op& op) {
        if (rng() % 16) ops.push_back(op);
        while (rng() % 8 == 0) ops.push_back(random_op(rng, spills));
    };
    const auto vgpr = [&] { return static_cast<int>(rng() % kVgprs); };
    const auto run = [&](uint32_t word, std::function<void(Wave&, Rng&)> body) {
        Op op;
        op.word = word;
        op.run = std::move(body);
        step(op);
    };
    const auto fixed = [&](uint32_t bits) {   // EXEC, or EXEC and a saved mask, cut to `bits`
        const bool alone = rng() % 4 == 0;
        run(alone ? s_mov64(kExec, 128 + bits) : s_and_64(kExec, kExec, 128 + bits),
            [=](Wave& w, Rng&) {
                w.exec = make_mask(w, alone ? bits & kFull : w.exec.lanes & bits,
                                   alone ? D : w.exec.validity);
                if (!alone) w.set_scc_of(w.exec);
            });
    };
    const bool scan = rng() % 2, first = rng() % 2;
    const uint32_t bits = 1 + rng() % 7;
    const int source = spills == Spills::Lanes ? 3 : vgpr(), a = vgpr(), b = vgpr();
    if (rng() % 2) run(v_cmpx(v(a), b), [=](Wave& w, Rng& r) { w.exec = compare(w, a, b, r); });
    if (scan && first) {
        run(sop1(0x14, kLaneSgpr, kExec), [](Wave& w, Rng&) {
            w.lane = static_cast<uint32_t>(std::countr_zero(w.exec.lanes)) & 63u;
            if (!w.exec.lanes) w.lane = 63;
            w.lane_validity = w.exec.validity;
        });
    } else if (scan) {
        run(sop1(0x16, kCountSgpr, kExec), [](Wave& w, Rng&) {
            w.count =
                w.exec.lanes ? 32u + static_cast<uint32_t>(std::countl_zero(w.exec.lanes)) : ~0u;
            w.count_validity = w.exec.validity;
        });
        run(sop2(rng() % 2 ? 0x01 : 0x03, kLaneSgpr, 128 + 63, kCountSgpr), [](Wave& w, Rng&) {
            w.lane = (63u - w.count) & 63u;
            w.lane_validity = w.count_validity;
            w.set_scc(w.count_validity);
        });
    } else {
        fixed(bits);
    }
    if (rng() % 2) {
        ops.push_back(branch(kExecz, [](const Wave& w, Rng&) { return !w.exec.lanes; }));
        ops.back().target = static_cast<int>(ops.size() + 1 + rng() % 3);
    }
    step(random_vector_op(rng, source, vgpr(), vgpr()));
    if (scan || spills != Spills::Lanes) {
        Op read;
        read.word = 0xD7600000u | kScratchSgpr;
        read.more = {v(source) | kLaneSgpr << 9};
        read.run = [=](Wave& w, Rng&) {
            bool scoped = false;
            // No lane was on: the lane read is past these four, and as good as the worst of them.
            Validity read_lane = w.lane < kLanes ? w.vgpr[source][w.lane].data() : D;
            for (const Dword& cell : w.vgpr[source]) {
                if (w.lane >= kLanes) read_lane = join(read_lane, cell.data());
                scoped |= cell.data() != D;
            }
            w.scratch = {join(w.lane_validity, read_lane), 0, 0, 0, false, scoped};
        };
        step(read);
    } else {
        const uint32_t lane = rng() % 2;
        Op read;
        read.word = 0xD7600000u | kScratchSgpr;
        read.more = {v(source) | (128 + lane) << 9};
        read.run = [=](Wave& w, Rng&) { w.scratch = w.vgpr[source][lane]; };
        ops.push_back(read);
    }
    return ops;
}

// if (a) { x = .. } else if (b) { x = .. } else { x = .. }, with either arm split again and any
// branch around an arm left out. Sometimes a step is missing, so that some lanes keep the old word.
void nested_arms(Rng& rng, uint32_t depth, int target, std::vector<Op>& ops) {
    constexpr uint32_t kAnd = 0x0f, kAndn2 = 0x15;
    const auto step = [&](const Op& op) {
        if (rng() % 24) ops.push_back(op);
        if (rng() % 16 == 0) ops.push_back(random_op(rng, Spills::None));
    };
    const auto vgpr = [&] { return static_cast<int>(rng() % kVgprs); };
    const auto arm = [&] {
        size_t skip = 0;
        const bool skipped = rng() % 2;
        if (skipped) {
            skip = ops.size();
            ops.push_back(branch(kExecz, [](const Wave& w, Rng&) { return !w.exec.lanes; }));
        }
        if (depth + 1 < kSaved && rng() % 2) {
            nested_arms(rng, depth + 1, target, ops);
        } else {
            Op write;
            write.word = v_mov(target, 128);
            write.run = [=](Wave& w, Rng&) { write_lanes(w, target, [](int) { return D; }); };
            step(write);
        }
        if (skipped) ops[skip].target = static_cast<int>(ops.size());
    };
    const uint32_t mask = 2 * depth;
    step(mask_step(0, mask, kExec));
    Op compared;
    const int a = vgpr(), b = vgpr();
    compared.word = v_cmp(v(a), b);
    compared.run = [=](Wave& w, Rng& r) { w.vcc = halves(compare(w, a, b, r)); };
    step(compared);
    step(mask_step(kAnd, kExec, kExec, kVcc));
    arm();
    step(mask_step(kAndn2, kExec, mask, kExec));
    arm();
    if (rng() % 8) ops.push_back(mask_step(0, kExec, mask));
}

struct Tally {
    size_t scanned = 0;   // s8, read from a lane that a scan found, known while EXEC is not empty
    size_t one_lane = 0;   // a lane slot known where the VGPR is not
    size_t facts = 0, confined = 0, exact = 0, slots = 0, dwords = 0, pairs = 0, lds = 0, left = 0;
    size_t narrowed = 0;   // left, of a loop that narrows its own mask
    size_t in_mask = 0;   // known in a mask that differs between the ways into a block
    size_t united = 0;   // known in several sets, no one of which has all those lanes
    size_t halves = 0, chosen = 0;   // one half known alone; known only under an Arbitrary EXEC
    size_t lds_halves = 0;   // the same of a spill slot
};

struct Case {
    std::vector<Op> ops;
    std::vector<uint32_t> words;
    std::vector<Validity> seeds;
    std::unique_ptr<Program> program;
};

enum class Shape : uint8_t { Random, NarrowingLoop, LoopWithExits, OneLaneActs, NestedArms };

Case random_case(Rng& rng, size_t length, Spills spills, Shape shape) {
    Case out;
    if (shape == Shape::NarrowingLoop) {
        size_t back = 0;
        out.ops = narrowing_loop(rng, back);
        out.ops.back().target = static_cast<int>(back);
    } else if (shape == Shape::LoopWithExits) {
        out.ops = loop_with_exits(rng);
    } else if (shape == Shape::NestedArms) {
        nested_arms(rng, 0, static_cast<int>(rng() % kVgprs), out.ops);
        out.ops.push_back(mask_step(0x0f, kExec, kExec, kVcc));
    } else if (shape == Shape::OneLaneActs) {
        out.ops = one_lane_acts(rng, spills);
    }
    if (shape != Shape::Random) length = out.ops.size() + 3;
    while (out.ops.size() < length) out.ops.push_back(random_op(rng, spills));
    std::vector<int> pc{0};
    for (const Op& op : out.ops) pc.push_back(pc.back() + 1 + static_cast<int>(op.more.size()));
    for (size_t i = 0; i < length; ++i) {
        Op& op = out.ops[i];
        if (op.taken) {
            const int target = op.target >= 0 ? op.target : static_cast<int>(rng() % (length + 1));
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
    WordFactOptions options;
    options.addtid_is_spill_slot = spills == Spills::Lds;
    options.lanes_from_zero = true;
    out.program = analyze(out.words, entry, options);
    return out;
}

std::string listing(const Case& c) {
    std::ostringstream text;
    for (uint32_t word : c.words) text << std::hex << word << ' ';
    for (Validity seed : c.seeds) text << validity_name(seed) << ' ';
    return text.str();
}

uint32_t lanes_of(const Case& c, const Wave& w, LaneSet set) {
    if (set == kNoLanes) return 0;
    if (set == kAllLanes) return kFull;
    if (const auto members = c.program->lanes().members(set); members.size() > 1) {
        uint32_t lanes = 0;
        for (const LaneSet member : members) lanes |= lanes_of(c, w, member);
        return lanes;
    }
    if (set >= c.program->values.values.size()) {   // the lanes that left a loop
        const LaneSets::Partition split = c.program->lanes().partitions(set).front();
        return lanes_of(c, w, split.whole) & ~lanes_of(c, w, split.part);
    }
    const auto found = w.named.find(set);
    if (found == w.named.end() && w.awaited.contains(set)) return 0;
    EXPECT_NE(found, w.named.end())
        << "a fact names an EXEC value no instance of which has run: " << set << " in "
        << listing(c);
    return found == w.named.end() ? 0 : found->second;
}

// Does the fact hold of a VGPR (or an LDS slot)? Its readers want data.
bool holds(const Case& c, const Wave& w, const WordFact& fact, const Lanes& truth) {
    const uint32_t defined = lanes_of(c, w, fact.defined_in),
                   no_hard = lanes_of(c, w, fact.no_hard_in);
    for (size_t lane = 0; lane < kLanes; ++lane) {
        if ((defined >> lane & 1u) && truth[lane].data() != D) return false;
        if ((no_hard >> lane & 1u) && truth[lane].data() == H) return false;
    }
    return true;
}

// A scalar has one validity; the fact speaks when its set is not empty.
bool holds_scalar(const Case& c, const Wave& w, const SourceFacts& fact, Validity truth) {
    return !(lanes_of(c, w, fact.defined_in) && truth != D) &&
           !(lanes_of(c, w, fact.no_hard_in) && truth == H);
}

struct Scalar {
    WordId word;
    Dword truth;
};

// The dwords that can hold half a lane mask: the SGPRs, EXEC and the lane slots.
std::vector<Scalar> scalars(const Case& c, const Wave& w) {
    std::vector<Scalar> out{
        {kScratchSgpr, w.scratch}, {kExec, half_of(w.exec, 1)}, {kExec + 1, half_of(w.exec, 2)}};
    for (WordId half = 0; half < 2; ++half)
        out.push_back({static_cast<WordId>(kVcc + half), w.vcc[half]});
    for (int s = 0; s < 2 * kSaved; ++s)
        out.push_back({static_cast<WordId>(s), w.saved[static_cast<size_t>(s / 2)][s % 2]});
    for (WordId slot : c.program->facts->program().words.slots())
        if (is_lane_slot(slot))
            out.push_back({slot, w.vgpr[slot_vgpr(slot) - kVgprWords][(slot - kLaneSlots) % 64]});
    return out;
}

void check(const Case& c, const Wave& w, uint32_t block, uint32_t inst, Tally& tally) {
    const WordFacts& facts = *c.program->facts;
    const StepProgram& program = facts.program();
    const FactState state = facts.facts_at(block, inst);
    for (int reg = 0; reg < kVgprs; ++reg) {
        const WordFact fact = facts.fact(state, vgpr_word(reg));
        ASSERT_TRUE(holds(c, w, fact, w.vgpr[reg]))
            << "v" << reg << " at " << inst << ": " << listing(c) << "\nknown in set "
            << fact.defined_in << ", lanes " << lanes_of(c, w, fact.defined_in) << "; not hard in "
            << fact.no_hard_in << ", lanes " << lanes_of(c, w, fact.no_hard_in) << "; it is "
            << validity_name(w.vgpr[reg][0].data()) << ' ' << validity_name(w.vgpr[reg][1].data())
            << ' ' << validity_name(w.vgpr[reg][2].data()) << ' '
            << validity_name(w.vgpr[reg][3].data()) << ", EXEC " << w.exec.lanes;
        ++tally.facts;
        tally.confined += fact.defined_in != kAllLanes && fact.defined_in != kNoLanes;
        tally.exact += fact.defined_in == kAllLanes;
        const LaneSet set = fact.defined_in;
        if (const auto members = facts.lanes().members(set); members.size() > 1)
            tally.united += std::ranges::none_of(members, [&](LaneSet member) {
                return lanes_of(c, w, member) == lanes_of(c, w, set);
            });
        else if (set != kAllLanes && set != kNoLanes && set >= c.program->values.values.size()) {
            const bool some = lanes_of(c, w, set) != 0;
            tally.left += some;
            for (uint32_t header = 0; some && header < c.program->cfg.blocks.size(); ++header)
                for (const LaneSets::LoopLeft& loop : facts.lanes().left_loops(header))
                    tally.narrowed += loop.left == set && !loop.narrowed.empty();
        }
        if (set != kAllLanes && set != kNoLanes)
            for (const cfg::ExecValues::MaskPhi& phi : c.program->values.mask_phis)
                tally.in_mask += facts.lanes().of(phi.value) == set && lanes_of(c, w, set) != 0;
        tally.chosen += w.exec.validity == A && w.exec.lanes && fact.defined_in != kAllLanes &&
                        facts.lanes().validity(fact, facts.exec_before(inst)) == D;
        for (int half = 0; half < 2; ++half) {
            const WordId word = vgpr_half(vgpr_word(reg), half);
            if (program.words.index(word) == kNoWord) continue;
            Lanes truth;
            for (size_t lane = 0; lane < kLanes; ++lane)
                truth[lane] = {w.vgpr[reg][lane].data(static_cast<size_t>(half))};
            const WordFact known = facts.fact(state, word);
            ASSERT_TRUE(holds(c, w, known, truth))
                << word_name(word) << " at " << inst << ": " << listing(c);
            tally.halves += known.defined_in != kNoLanes && fact.defined_in == kNoLanes;
        }
    }
    // Every scalar as its bits and as data, and every two of them as a lane mask.
    const auto readable = [&](const WordRead& read, Validity truth) {
        if (program.words.index(read.word) == kNoWord ||
            (read.pair_hi != kNoWord && program.words.index(read.pair_hi) == kNoWord))
            return false;
        SourceFacts source;
        add_source(source, program, facts.lanes(), facts.exec_before(inst), state, read);
        EXPECT_TRUE(holds_scalar(c, w, source, truth))
            << word_name(read.word) << (read.any_domain ? " bits" : "") << "/"
            << word_name(read.pair_hi) << " at " << inst << " is " << validity_name(truth)
            << ", said good in " << source.defined_in << "/" << source.no_hard_in << ": "
            << listing(c);
        return source.defined_in != kNoLanes;
    };
    const std::vector<Scalar> words = scalars(c, w);
    for (const Scalar& low : words) {
        const bool known = readable({.word = low.word, .any_domain = true}, low.truth.validity);
        tally.slots += known && is_lane_slot(low.word);
        tally.dwords += readable({.word = low.word}, low.truth.data()) && low.word < kM0;
        for (const Scalar& high : words) {
            if (low.word == high.word) continue;
            const Mask pair = pair_mask({low.truth, high.truth});
            const bool mask = readable({.word = low.word, .pair_hi = high.word}, pair.validity);
            tally.pairs += mask && low.truth.half && is_lane_slot(low.word) && high.word < 4;
        }
    }
    const WordFact scratch = facts.fact(state, kScratchSgpr);
    tally.scanned += scratch.defined_in != kAllLanes && lanes_of(c, w, scratch.defined_in);
    for (WordId slot : program.words.slots()) {
        if (is_lane_slot(slot))
            tally.one_lane += facts.fact(state, slot).defined_in == kAllLanes &&
                              facts.fact(state, slot_vgpr(slot)).defined_in != kAllLanes;
        if (!is_addtid_slot(slot)) continue;
        Lanes truth;
        for (uint32_t l = 0; l < kLanes; ++l)
            if (const auto cell = w.lds.find((slot - kAddtidSlots) * 4u + 4 * l);
                cell != w.lds.end())
                truth[l] = cell->second;
        const WordFact fact = facts.fact(state, slot);
        ASSERT_TRUE(holds(c, w, fact, truth)) << "slot " << slot << " at " << inst << listing(c);
        tally.lds += fact.defined_in != kNoLanes;
        for (int half = 0; half < 2; ++half) {
            const WordId word = addtid_half(slot, half);
            if (word == kNoWord || program.words.index(word) == kNoWord) continue;
            Lanes kept;
            for (size_t lane = 0; lane < kLanes; ++lane)
                kept[lane] = {truth[lane].data(static_cast<size_t>(half))};
            const WordFact known = facts.fact(state, word);
            ASSERT_TRUE(holds(c, w, known, kept))
                << word_name(word) << " at " << inst << ": " << listing(c);
            tally.lds_halves += known.defined_in != kNoLanes && fact.defined_in == kNoLanes;
        }
    }
}

uint32_t lanes_at(const Wave& w, int location) {
    return location == cfg::kExecLocation  ? w.exec.lanes
           : location == cfg::kVccLocation ? w.vcc[0].lanes
                                           : w.saved[static_cast<size_t>(location) / 2][0].lanes;
}

// Entering a block makes a new instance of each of its phis.
void enter_block(const Program& p, Wave& w, uint32_t block) {
    for (uint32_t id = 0; id < p.values.values.size(); ++id) {
        const cfg::ExecValue& value = p.values.values[id];
        if (value.kind == cfg::ExecValue::Kind::Phi && value.block == block)
            w.named[p.lanes().of(id)] = lanes_at(w, value.location);
    }
    // A write under E op C may name W op C before the program computes it. The name's fact is
    // checked from then on; until then the last pass's mask must not stand in for it.
    for (const LaneSets::LoopLeft& loop : p.lanes().left_loops(block))
        for (const auto& [exec, mask] : loop.narrowed) {
            w.named.erase(mask);
            w.awaited.insert(mask);
        }
}

void execute(const Case& c, Rng& rng, Tally& tally) {
    const Program& p = *c.program;
    Wave w;
    for (int reg = 0; reg < kVgprs; ++reg)
        w.vgpr[reg] = data_lanes(c.seeds[static_cast<size_t>(reg)]);
    w.named[p.lanes().of(0)] = kFull;
    w.vcc = dwords(static_cast<uint32_t>(rng()) & kFull, D);
    int inst = 0;
    for (int steps = 0; steps < 60 && inst < static_cast<int>(c.ops.size()); ++steps) {
        const uint32_t at = static_cast<uint32_t>(inst);
        const uint32_t block = p.block_of(at);
        if (p.cfg.blocks[block].first == at) enter_block(p, w, block);
        check(c, w, block, at, tally);
        if (testing::Test::HasFailure()) return;
        const Op& op = c.ops[at];
        if (op.taken) {
            const bool taken = op.taken(w, rng);
            inst += 1 + (taken ? op.skip : 0);
            // Where the branch goes when it finds VCC zero, VCC is zero whatever it was made of.
            // Nothing is learnt where both ways go to one place.
            const uint32_t opcode = op.word >> 16 & 0x7Fu;
            if (op.skip && ((opcode == kVccz && taken) || (opcode == kVccnz && !taken))) {
                ASSERT_TRUE(w.vcc_zero());
                w.vcc = dwords(0, D);
            }
            continue;
        }
        op.run(w, rng);
        for (const auto& [location, value] : p.values.defined[at])
            if (p.values.values[value].same_as == cfg::kNone)
                w.named[p.lanes().of(value)] = lanes_at(w, location);
        ++inst;
    }
}

// WF_SEED, or null for the programs every run has.
const char* swept_seed() {
    return std::getenv("WF_SEED");   // NOLINT(concurrency-mt-unsafe): the test has one thread.
}

Tally run_programs(uint32_t seed, int programs, Spills spills, Shape shape = Shape::Random) {
    if (const char* sweep = swept_seed())
        seed += 1000u * static_cast<uint32_t>(std::strtoul(sweep, nullptr, 10));
    // NOLINTNEXTLINE(bugprone-random-generator-seed): a failure must be reproducible.
    Rng rng(seed);
    Tally tally;
    for (int program = 0; program < programs; ++program) {
        const Case c = random_case(rng, 6 + rng() % 18, spills, shape);
        for (int run = 0; run < 6 && !testing::Test::HasFailure(); ++run) execute(c, rng, tally);
        if (testing::Test::HasFailure()) break;
    }
    return tally;
}

// The oracle only refutes; the counts show it had something to refute.
TEST(IrWordFactsSoundness, EveryFactHoldsOnEveryExecutedPath) {
    const Tally tally = run_programs(20260101, 40000, Spills::None);
    EXPECT_GT(tally.facts, 500000u);
    EXPECT_GT(tally.confined, tally.facts / 50);
    EXPECT_GT(tally.exact, tally.facts / 20);
    RecordProperty("left", static_cast<int>(tally.left));
    // Few random programs get there, so the count varies much with the seed. A sweep asks for less of
    // each; it has 200 of them.
    EXPECT_GT(tally.left, swept_seed() ? 400u : 1000u)
        << "words known in the lanes that left a loop";
    EXPECT_GT(tally.dwords, 100000u) << "one dword of a pair that also is a lane mask";
    EXPECT_GT(tally.halves, 1000u) << "16 bits known where the dword is not";
    EXPECT_GT(tally.chosen, 1000u) << "words known only under the EXEC of the moment";
}

TEST(IrWordFactsSoundness, LanesThatLeftALoopThatNarrowsItsOwnMask) {
    const Tally tally = run_programs(20260104, 40000, Spills::None, Shape::NarrowingLoop);
    EXPECT_GT(tally.narrowed, 400u);
}

TEST(IrWordFactsSoundness, ArmsWithinArmsThatEachWriteTheWord) {
    const Tally tally = run_programs(20260106, 40000, Spills::None, Shape::NestedArms);
    EXPECT_GT(tally.united, 1000u) << "words known in several sets at once";
}

TEST(IrWordFactsSoundness, LanesALoopStillHasInItsOwnMaskAtEveryWayOut) {
    const Tally tally = run_programs(20260105, 15000, Spills::None, Shape::LoopWithExits);
    EXPECT_GT(tally.narrowed, 20u);
    EXPECT_GT(tally.in_mask, 300u);
}

TEST(IrWordFactsSoundness, TheLaneThatActsIsTheLaneThatIsRead) {
    const Tally scans = run_programs(20260106, 20000, Spills::None, Shape::OneLaneActs);
    EXPECT_GT(scans.scanned, 1000u);
    const Tally slots = run_programs(20260107, 20000, Spills::Lanes, Shape::OneLaneActs);
    EXPECT_GT(slots.one_lane, 1000u);
}

TEST(IrWordFactsSoundness, ALaneSlotHoldsWhatWasSpilled) {
    const Tally tally = run_programs(20260102, 20000, Spills::Lanes);
    EXPECT_GT(tally.slots, 100000u);
    EXPECT_GT(tally.pairs, 1000u) << "halves reunited through a slot";
}

TEST(IrWordFactsSoundness, AnAddtidSlotHoldsWhatWasSpilled) {
    const Tally tally = run_programs(20260103, 20000, Spills::Lds);
    EXPECT_GT(tally.lds, 10000u);
    EXPECT_GT(tally.lds_halves, 500u) << "16 bits known where the dword is not";
}

}   // namespace
