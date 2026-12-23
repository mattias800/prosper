// random_region.hpp -- random Wave64 programs with nested control flow, and what each must compute.
//
// A program is a tree of statements. It is written out as guest words, and it is run here as one
// guest wave, so the expected values come from neither form of the dispatcher. v4 collects a mix of
// every statement a lane runs, in order: running one too many, one too few or two swapped shows.
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace prosper::test::dispatcher {

inline constexpr uint32_t kLanes = 64;

struct Statement {
    enum Kind : uint8_t {
        Mix,   // v4 = v4 * 5 + value
        Swizzle,   // v5 = v4 of the neighbour lane, then v4 += v5
        FirstLane,   // v4 += v4 of the lowest lane that is on
        IfScalar,   // a loop counter or a constant decides: then, or els
        IfAnyLane,   // body for the whole wave when v0 < value in a lane that is on (vccz)
        IfLane,   // body for the lanes with v0 < value (saveexec, execz)
        Counted,   // body, `value` times
        PerLane,   // body, 1 + (v1 & 3) times per lane: lanes switch off, the wave leaves (execnz)
        LeaveAnyLane,   // leaves the loop when v5 > value in a lane that is on (vccnz)
        SkipRest,   // goes to the end of the loop body when its counter is `value`
        Trap,   // ends the wave when the loop counter is `value`
    };
    Kind kind = Mix;
    uint32_t value = 0;
    std::vector<Statement> body, els;
};
using Block = std::vector<Statement>;

// The registers of nesting depth d: s20+d counts, s[24+2d] saves EXEC, v8+d counts per lane.
constexpr uint32_t counter_sgpr(uint32_t depth) {
    return 20 + depth;
}
constexpr uint32_t saved_exec_sgpr(uint32_t depth) {
    return 24 + 2 * depth;
}
constexpr uint32_t lane_counter_vgpr(uint32_t depth) {
    return 8 + depth;
}

class RegionWriter {
public:
    static std::vector<uint32_t> write(const Block& block) {
        RegionWriter w;
        for (uint32_t depth = 0; depth < 4; ++depth) w.put(0xbe800380u | counter_sgpr(depth) << 16);
        w.statements(block, 0, nullptr);
        w.put(0xbf810000u);   // s_endpgm
        return std::move(w.code_);
    }

private:
    struct LoopLabels {
        uint32_t counter = 0;
        std::vector<size_t> leave, next;   // branches to patch
    };

    void put(uint32_t word) { code_.push_back(word); }
    size_t branch(uint32_t opcode) {
        put(0xbf800000u | opcode << 16);
        return code_.size() - 1;
    }
    void land(size_t at) { patch(at, code_.size()); }
    void patch(size_t at, size_t target) {
        code_[at] = (code_[at] & 0xffff0000u) | (static_cast<uint32_t>(target - at - 1) & 0xffffu);
    }
    void compare_scalar(uint32_t sgpr, uint32_t value) {
        put(0xbf060000u | (128 + value) << 8 | sgpr);
    }
    // vcc = value > v[reg], or value < v[reg]
    void compare_lanes(bool above, uint32_t value, uint32_t reg) {
        put(0x7c000000u | (above ? 0xc4u : 0xc1u) << 17 | reg << 9 | (128 + value));
    }
    void add(uint32_t dst, uint32_t src0, uint32_t src1) {
        put(0x4a000000u | dst << 17 | src1 << 9 | src0);
    }

    void statements(const Block& block, uint32_t depth, LoopLabels* loop) {
        for (const auto& s : block) statement(s, depth, loop);
    }
    void statement(const Statement& s, uint32_t depth, LoopLabels* loop) {
        switch (s.kind) {
            case Statement::Mix:
                put(0xd5690004u);   // v_mul_lo_u32 v4, v4, 5
                put(0x104u | 133u << 9);
                add(4, 128 + s.value, 4);
                break;
            case Statement::Swizzle:
                put(0xd8d480b1u);   // ds_swizzle_b32 v5, v4, quad (1,0,3,2)
                put(0x05000004u);
                add(4, 0x105, 4);
                break;
            case Statement::FirstLane:
                put(0x7e200504u);   // v_readfirstlane_b32 s16, v4
                add(4, 16, 4);
                break;
            case Statement::IfScalar: {
                compare_scalar(loop ? loop->counter : counter_sgpr(3), s.value);
                const size_t skip = branch(0x04);   // s_cbranch_scc0
                statements(s.body, depth, loop);
                if (s.els.empty()) {
                    land(skip);
                    break;
                }
                const size_t end = branch(0x02);
                land(skip);
                statements(s.els, depth, loop);
                land(end);
                break;
            }
            case Statement::IfAnyLane: {
                compare_lanes(true, s.value, 0);
                const size_t skip = branch(0x06);   // s_cbranch_vccz
                statements(s.body, depth, loop);
                land(skip);
                break;
            }
            case Statement::IfLane: {
                const uint32_t saved = saved_exec_sgpr(depth);
                compare_lanes(true, s.value, 0);
                put(0xbe80246au | saved << 16);   // s_and_saveexec_b64 saved, vcc
                const size_t skip = branch(0x08);   // s_cbranch_execz
                statements(s.body, depth + 1, nullptr);
                land(skip);
                put(0xbefe0400u | saved);
                break;
            }
            case Statement::Counted:
            case Statement::PerLane: loop_statement(s, depth); break;
            case Statement::LeaveAnyLane:
                compare_lanes(false, s.value, 5);
                loop->leave.push_back(branch(0x07));   // s_cbranch_vccnz
                break;
            case Statement::SkipRest:
                compare_scalar(loop->counter, s.value);
                loop->next.push_back(branch(0x05));
                break;
            case Statement::Trap: {
                compare_scalar(loop ? loop->counter : counter_sgpr(3), s.value);
                const size_t skip = branch(0x04);
                put(0xbf920002u);
                land(skip);
                break;
            }
        }
    }
    void loop_statement(const Statement& s, uint32_t depth) {
        LoopLabels loop{counter_sgpr(depth), {}, {}};
        const uint32_t counter = loop.counter, lanes = lane_counter_vgpr(depth);
        const uint32_t saved = saved_exec_sgpr(depth);
        const bool per_lane = s.kind == Statement::PerLane;
        put(0xbe800300u | counter << 16 | (128 + (per_lane ? 0 : s.value)));
        if (per_lane) {
            put(0xbe80047eu | saved << 16);   // s_mov_b64 saved, exec
            put(0x36000000u | lanes << 17 | 1u << 9 | 131u);   // v_and_b32 lanes, 3, v1
        }
        const size_t header = code_.size();
        statements(s.body, depth + 1, &loop);
        for (size_t at : loop.next) land(at);
        put((per_lane ? 0x81008100u : 0x8100c100u) | counter << 16 | counter);   // counter +-1
        if (per_lane) {
            compare_lanes(false, 0, lanes);   // vcc = 0 < lanes
            add(lanes, 193, lanes);   // lanes -= 1
            put(0x87fe6a7eu);   // s_and_b64 exec, exec, vcc
        } else {
            put(0xbf078000u | counter);   // s_cmp_lg_u32 counter, 0
        }
        patch(branch(per_lane ? 0x09 : 0x05), header);
        for (size_t at : loop.leave) land(at);
        if (per_lane) put(0xbefe0400u | saved);
    }

    std::vector<uint32_t> code_;
};

// One guest wave running the tree.
struct RegionWave {
    std::array<uint32_t, kLanes> v0{}, v1{}, v4{}, v5{};
    uint64_t exec = ~0ull;
    bool ended = false;

    enum class Go : uint8_t { On, Leave, Next };

    bool on(uint32_t lane) const { return exec >> lane & 1; }
    template <class Test>
    uint64_t lanes(Test test) const {
        uint64_t mask = 0;
        for (uint32_t lane = 0; lane < kLanes; ++lane)
            if (on(lane) && test(lane)) mask |= 1ull << lane;
        return mask;
    }
    void add_to_v4(const std::array<uint32_t, kLanes>& value) {
        for (uint32_t lane = 0; lane < kLanes; ++lane)
            if (on(lane)) v4[lane] += value[lane];
    }

    // `counter` is the scalar counter of the innermost loop, 0 outside.
    Go run(const Block& block, uint32_t counter) {
        for (const auto& s : block) {
            const Go go = statement(s, counter);
            if (go != Go::On || ended) return go;
        }
        return Go::On;
    }
    Go statement(const Statement& s, uint32_t counter) {
        const auto below = [&](uint32_t lane) { return v0[lane] < s.value; };
        std::array<uint32_t, kLanes> value{};
        switch (s.kind) {
            case Statement::Mix:
                for (uint32_t lane = 0; lane < kLanes; ++lane)
                    if (on(lane)) v4[lane] = v4[lane] * 5 + s.value;
                break;
            case Statement::Swizzle:
                for (uint32_t lane = 0; lane < kLanes; ++lane)
                    value[lane] = on(lane ^ 1u) ? v4[lane ^ 1u] : 0u;
                for (uint32_t lane = 0; lane < kLanes; ++lane)
                    if (on(lane)) v5[lane] = value[lane];
                add_to_v4(value);
                break;
            case Statement::FirstLane:
                value.fill(v4[exec ? std::countr_zero(exec) : 0]);
                add_to_v4(value);
                break;
            case Statement::IfScalar: return run(counter == s.value ? s.body : s.els, counter);
            case Statement::IfAnyLane:
                if (lanes(below)) return run(s.body, counter);
                break;
            case Statement::IfLane: {
                const uint64_t saved = exec;
                exec = lanes(below);
                if (exec) run(s.body, 0);
                exec = saved;
                break;
            }
            case Statement::Counted:
                for (uint32_t left = s.value; left && !ended; --left)
                    if (run(s.body, left) == Go::Leave) break;
                break;
            case Statement::PerLane: {
                const uint64_t saved = exec;
                for (uint32_t trip = 0; !ended; ++trip) {
                    if (run(s.body, trip) == Go::Leave) break;
                    exec = lanes([&](uint32_t lane) { return trip < (v1[lane] & 3); });
                    if (!exec) break;
                }
                exec = saved;
                break;
            }
            case Statement::LeaveAnyLane:
                if (lanes([&](uint32_t lane) { return v5[lane] > s.value; })) return Go::Leave;
                break;
            case Statement::SkipRest: return counter == s.value ? Go::Next : Go::On;
            case Statement::Trap: ended = counter == s.value; break;
        }
        return Go::On;
    }
};

class RegionGenerator {
public:
    explicit RegionGenerator(uint32_t seed) : random_(seed) {}
    Block program() {
        Block block = list(0, false, 5);
        block.push_back({Statement::Mix, 1, {}, {}});
        return block;
    }

private:
    uint32_t below(uint32_t count) {
        return std::uniform_int_distribution<uint32_t>(0, count - 1)(random_);
    }
    Block list(uint32_t depth, bool in_loop, uint32_t longest) {
        Block block;
        for (uint32_t left = 1 + below(longest); left; --left)
            block.push_back(statement(depth, in_loop));
        return block;
    }
    Statement statement(uint32_t depth, bool in_loop) {
        const uint32_t kind = below(depth < 3 ? (in_loop ? 16 : 13) : 4);
        const auto body = [&](bool loop, uint32_t deeper = 1) {
            return list(depth + deeper, loop, 3);
        };
        switch (kind) {
            case 2: return {Statement::FirstLane, 0, {}, {}};
            case 3: return {Statement::Swizzle, 0, {}, {}};
            case 4: return {Statement::IfScalar, below(3), body(in_loop), {}};
            case 5:
            case 6: return {Statement::IfScalar, below(3), body(in_loop), body(in_loop)};
            case 7: return {Statement::IfAnyLane, below(3), body(in_loop), {}};
            case 8: return {Statement::IfLane, below(9), body(false), {}};
            case 9:
            case 10: return {Statement::Counted, 1 + below(3), body(true), {}};
            case 11: return {Statement::PerLane, 0, body(true), {}};
            case 12:
                // An end inside a loop or a nested if does not nest: the region keeps the switch.
                if (depth == 0) return {Statement::Trap, below(3), {}, {}};
                return {Statement::Swizzle, 0, {}, {}};
            case 13:
            case 14: return {Statement::LeaveAnyLane, below(60), {}, {}};
            case 15: return {Statement::SkipRest, 1 + below(2), {}, {}};
            default: return {Statement::Mix, 1 + below(60), {}, {}};
        }
    }
    std::mt19937 random_;
};

}   // namespace prosper::test::dispatcher
