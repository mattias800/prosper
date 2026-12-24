// word_facts_fixture.hpp -- encoders and a program builder for the ir/analysis tests.
#pragma once

#include "gpu/recompiler/ir/analysis/word_facts.hpp"
#include "gpu/recompiler/ir/cfg_streams.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

namespace prosper::test::word_facts {

using namespace prosper::gpu;
using namespace prosper::gpu::ir::analysis;
namespace cfg = prosper::gpu::ir::cfg;

inline constexpr uint32_t kVcc = 106, kExec = 126, kM0 = 124;
constexpr uint32_t v(uint32_t reg) {
    return 256 + reg;
}   // a 9-bit source field

constexpr uint32_t v_mov(uint32_t d, uint32_t src) {
    return 0x7E000200u | d << 17 | src;
}
constexpr uint32_t v_readfirstlane(uint32_t sd, uint32_t vs) {
    return 0x7E000400u | sd << 17 | v(vs);
}
constexpr uint32_t vop2(uint32_t op, uint32_t d, uint32_t src0, uint32_t vsrc1) {
    return op << 25 | d << 17 | vsrc1 << 9 | src0;
}
constexpr uint32_t v_add(uint32_t d, uint32_t src0, uint32_t v1) {
    return vop2(0x25, d, src0, v1);
}
constexpr uint32_t v_fmac(uint32_t d, uint32_t src0, uint32_t v1) {
    return vop2(0x2b, d, src0, v1);
}
constexpr uint32_t v_cndmask(uint32_t d, uint32_t src0, uint32_t v1) {
    return vop2(0x01, d, src0, v1);
}
constexpr uint32_t v_cmp(uint32_t src0, uint32_t v1) {
    return 0x7C080000u | v1 << 9 | src0;
}
constexpr uint32_t v_cmpx(uint32_t src0, uint32_t v1) {
    return 0x7C280000u | v1 << 9 | src0;
}
constexpr uint32_t sop1(uint32_t op, uint32_t d, uint32_t src) {
    return 0xBE800000u | d << 16 | op << 8 | src;
}
constexpr uint32_t s_mov32(uint32_t d, uint32_t src) {
    return sop1(0x03, d, src);
}
constexpr uint32_t s_mov64(uint32_t d, uint32_t src) {
    return sop1(0x04, d, src);
}
constexpr uint32_t s_and_saveexec(uint32_t d, uint32_t src) {
    return sop1(0x24, d, src);
}
constexpr uint32_t sop2(uint32_t op, uint32_t d, uint32_t s0, uint32_t s1) {
    return 0x80000000u | op << 23 | d << 16 | s1 << 8 | s0;
}
constexpr uint32_t s_andn2_64(uint32_t d, uint32_t a, uint32_t b) {
    return sop2(0x15, d, a, b);
}
constexpr uint32_t s_or_64(uint32_t d, uint32_t a, uint32_t b) {
    return sop2(0x11, d, a, b);
}
constexpr uint32_t s_and_64(uint32_t d, uint32_t a, uint32_t b) {
    return sop2(0x0f, d, a, b);
}
constexpr uint32_t s_cselect_64(uint32_t d, uint32_t a, uint32_t b) {
    return sop2(0x0b, d, a, b);
}
constexpr uint32_t s_add32(uint32_t d, uint32_t a, uint32_t b) {
    return sop2(0x00, d, a, b);
}
// v_mov_b32 with DPP quad_perm:[1,2,3,0]: each lane reads the next lane of its quad. When that lane
// is off, the reader gets 0 with BOUND_CTRL and is not written without it.
inline std::vector<uint32_t> v_mov_next_lane(uint32_t d, uint32_t vs, bool bound_ctrl = false) {
    return {v_mov(d, 250), 0xFF003900u | (bound_ctrl ? 1u << 19 : 0u) | vs};
}
struct Program {
    std::vector<Rdna2Inst> ins;
    cfg::GuestCfg cfg;
    cfg::ExecValues values;
    std::unique_ptr<WordFacts> facts;

    const LaneSets& lanes() const { return facts->lanes(); }
    uint32_t block_of(uint32_t inst) const {
        for (uint32_t b = 0; b < cfg.blocks.size(); ++b)
            if (cfg.blocks[b].first <= inst && inst <= cfg.blocks[b].last) return b;
        return cfg::kNone;
    }
    // What the lanes active at instruction `inst` read in `word`.
    Validity at(uint32_t inst, WordId word) const {
        return facts->validity(block_of(inst), inst, word);
    }
    WordFact fact(uint32_t inst, WordId word) const {
        return facts->fact(facts->facts_at(block_of(inst), inst), word);
    }
};

using Entry = std::map<WordId, Validity>;   // every other word is Hard

inline std::unique_ptr<Program> analyze(const std::vector<uint32_t>& words, const Entry& entry,
                                        const WordFactOptions& options = {}) {
    auto out = std::make_unique<Program>();
    out->ins = cfg_streams::walk(words);
    out->cfg = cfg::build_guest_cfg(out->ins, cfg::SplitPolicy{});
    out->values = cfg::build_exec_values(
        out->cfg, out->ins, {.ancestor_relations = true, .wave32_masks = options.wave_size == 32});
    out->facts = std::make_unique<WordFacts>(
        out->cfg, out->ins, out->values,
        [entry](WordId word) {
            const auto found = entry.find(word);
            return uniform_fact(found == entry.end() ? Validity::Hard : found->second);
        },
        options);
    return out;
}

}   // namespace prosper::test::word_facts
