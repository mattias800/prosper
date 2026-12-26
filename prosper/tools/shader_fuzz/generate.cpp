// The generator. Each seed switches a random part of the features on, so that a program is often about
// one or two of them: with all of them on, nearly every program has something the recompiler refuses.
#include "generate.hpp"

#include <array>
#include <initializer_list>
#include <random>

namespace prosper::shader_fuzz {
namespace {
constexpr std::array<uint16_t, 4> kPairs{14, 16, 18, kVccLo};
constexpr std::array<uint16_t, 4> kWords{20, 21, 22, 23};
constexpr std::array<uint16_t, 5> kVectors{vgpr(1), vgpr(2), vgpr(4), vgpr(5), vgpr(6)};
constexpr uint16_t kLane = vgpr(0), kResult = vgpr(3), kKey = vgpr(9);
constexpr uint16_t kFirstCounter = 30, kFirstSave = 40, kLastSave = 78;

enum Feature : uint32_t {
    PairLogic = 1u << 0,
    Halves = 1u << 1,   // 32-bit writes to one half of a pair
    Scans = 1u << 2,   // population count, first bit, bit fields of a pair
    Saveexec = 1u << 3,
    MaskReads = 1u << 4,   // v_cndmask, carry
    LaneMoves = 1u << 5,   // v_readfirstlane, v_readlane, v_writelane
    PartialWords = 1u << 6,
    Spills = 1u << 7,
    Memory = 1u << 8,
    Branches = 1u << 9,
    MaskBranches = 1u << 10,   // vccz and friends
    CountedLoops = 1u << 11,
    LaneLoops = 1u << 12,   // loops that lanes leave one by one
    Waterfalls = 1u << 13,
    Dispatched = 1u << 14,   // begin with a loop only the CFG dispatcher can emit
    HalfReads = 1u << 15,   // the halves of a pair as numbers
    AllFeatures = (1u << 16) - 1,
};

class Generator {
public:
    explicit Generator(uint32_t seed) : random_(seed) {
        features_ = static_cast<uint32_t>(random_()) & AllFeatures;
        if (chance(4)) features_ |= static_cast<uint32_t>(random_()) & AllFeatures;
        if (!chance(4)) features_ &= ~uint32_t{Dispatched};
    }

    Program run() {
        define_registers();
        if (has(Dispatched)) dispatched_loop();
        const uint32_t parts = 1 + below(3);
        for (uint32_t i = 0; i < parts; ++i) block(2);
        observe(any_word());
        if (chance(2)) observe(any_vector());
        return std::move(out_);
    }

private:
    uint32_t below(uint32_t limit) { return static_cast<uint32_t>(random_()) % limit; }
    bool chance(uint32_t one_in) { return below(one_in) == 0; }
    bool has(Feature feature) const { return features_ & feature; }
    template <typename T, size_t N>
    T pick(const std::array<T, N>& from) {
        return from.at(below(static_cast<uint32_t>(N)));
    }
    template <typename T>
    T pick(std::initializer_list<T> from) {
        return *(from.begin() + below(static_cast<uint32_t>(from.size())));
    }

    // Braces, not arguments: an initializer list is evaluated in order, so every compiler draws the
    // same random numbers for the same operand.
    void add(const Inst& inst) { out_.push_back(inst); }
    void branch(Op op, int label) { out_.push_back({.op = op, .label = label}); }
    void place(int label) { branch(Op::Label, label); }
    int new_label() { return labels_++; }

    uint16_t pair() { return pick(kPairs); }
    uint16_t half() {
        const auto low = pair();
        return static_cast<uint16_t>(low + below(2));
    }
    uint16_t any_word() { return has(HalfReads) && chance(2) ? half() : pick(kWords); }
    uint16_t any_vector() { return pick(kVectors); }
    uint16_t small() { return inline_int(static_cast<int>(below(65))); }
    uint16_t word_or_constant() { return chance(3) ? small() : any_word(); }
    uint16_t vector_source() {
        switch (below(6)) {
            case 0: return small();
            case 1: return kLane;
            case 2: return any_word();
            default: return any_vector();
        }
    }
    uint16_t mask_source() {
        switch (below(8)) {
            case 0: return kExecLo;
            case 1: return inline_int(chance(2) ? 0 : -1);
            default: return pair();
        }
    }

    // v3 = (v3 << 1) ^ value, in the lanes that run.
    void observe(uint16_t value) {
        add({Op::VLshl, kResult, inline_int(1), kResult});
        add({Op::VXor, kResult, value, kResult});
    }

    void define_registers() {
        add({Op::VMov, kResult, inline_int(0)});
        for (const auto reg : kVectors) {
            if (chance(2))
                add({Op::VMov, reg, small()});
            else
                add({Op::VAdd, reg, small(), kLane});
        }
        for (const auto reg : kWords) add({Op::SMov32, reg, small()});
        for (const auto reg : kPairs) {
            if (!chance(4)) {
                compare(reg);
                continue;
            }
            add({Op::SMov32, reg, pick({inline_int(0), inline_int(-1), small()})});
            add({Op::SMov32, static_cast<uint16_t>(reg + 1), pick({inline_int(0), small()})});
        }
        if (has(Waterfalls)) add({Op::VAnd, kKey, inline_int(3), pick({kLane, any_vector()})});
        if (has(Spills)) {
            add({Op::SMov32, kM0, inline_int(0)});
            spill(0);
            spill(1);
        }
    }

    void compare(uint16_t to) {
        const uint32_t kind = below(5);
        const uint16_t a = small(), b = chance(3) ? any_vector() : kLane;
        if (to == kVccLo && !chance(4))
            add({static_cast<Op>(static_cast<uint32_t>(Op::VCmpLt) + kind), 0, a, b});
        else
            add({static_cast<Op>(static_cast<uint32_t>(Op::VCmpLt64) + kind), to, a, b});
    }

    void spill(uint32_t slot) {
        out_.push_back({.op = Op::DsWrite, .a = any_vector(), .literal = slot * 256});
    }

    void leaf() {
        switch (below(14)) {
            case 0:
            case 1: compare(pair()); break;
            case 2: observe(any_word()); break;
            case 3: observe(any_vector()); break;
            case 4: vector_math(); break;
            case 5: scalar_math(); break;
            case 6: add({Op::SMov64, pair(), pair()}); break;
            case 7:
            case 8:
                if (has(PairLogic)) return pair_logic();
                break;
            case 9:
                if (has(Halves)) return half_write();
                break;
            case 10:
                if (has(Scans)) return scan();
                break;
            case 11:
                if (has(MaskReads)) return mask_read();
                break;
            case 12:
                if (has(LaneMoves)) return lane_move();
                break;
            default: return storage();
        }
    }

    void vector_math() {
        const auto op =
            pick({Op::VAnd, Op::VOr, Op::VXor, Op::VAdd, Op::VSub, Op::VLshr, Op::VLshl});
        if (chance(3))
            add({Op::VMov, any_vector(), vector_source()});
        else
            add({op, any_vector(), vector_source(), chance(3) ? kLane : any_vector()});
    }

    void scalar_math() {
        const auto op = pick({Op::SAddU32, Op::SSubU32, Op::SAddI32, Op::SAddc, Op::SSubb,
                              Op::SMinU32, Op::SMaxU32, Op::SAnd32, Op::SOr32, Op::SXor32,
                              Op::SLshl32, Op::SLshr32, Op::SAshr32, Op::SBfm32, Op::SMul});
        if ((op == Op::SAddc || op == Op::SSubb) && !scc_known_)
            add({Op::SAddU32, pick(kWords), any_word(), any_word()});
        add({op, pick(kWords), any_word(), word_or_constant()});
        if (op != Op::SBfm32 && op != Op::SMul) scc_known_ = true;
        if (scc_known_ && chance(3))
            add({Op::SCselect32, pick(kWords), any_word(), word_or_constant()});
    }

    void pair_logic() {
        if (scc_known_ && chance(5))
            return add({Op::SCselect64, pair(), mask_source(), mask_source()});
        if (chance(5)) {
            add({pick({Op::SNot64, Op::SNot64, Op::SWqm64}), pair(), mask_source()});
        } else {
            const auto op = pick({Op::SAnd64, Op::SAnd64, Op::SAndn2_64, Op::SAndn2_64, Op::SOr64,
                                  Op::SXor64, Op::SOrn2_64, Op::SNand64, Op::SNor64, Op::SXnor64});
            add({op, pair(), pair(), mask_source()});
        }
        scc_known_ = true;
    }

    // Both halves of a pair as dwords. A path that keeps the mask often meets this one, and either
    // form may be read before that.
    void words_write() {
        const auto to = pair();
        add({Op::SMov32, to, word_or_constant()});
        add({Op::SMov32, static_cast<uint16_t>(to + 1), word_or_constant()});
    }

    void half_write() {
        if (chance(3)) return words_write();
        const auto to = half();
        switch (below(4)) {
            case 0: return add({Op::SMov32, to, word_or_constant()});
            case 1: add({Op::SAnd32, to, any_word(), word_or_constant()}); break;
            case 2: add({Op::SAddI32, to, any_word(), small()}); break;
            default:
                add({pick({Op::SNot32, Op::SOrn2_32, Op::SAndn2_32}), to, any_word(), any_word()});
        }
        scc_known_ = true;
    }

    void scan() {
        switch (below(7)) {
            case 0: add({Op::SBcnt64, any_word(), mask_source()}); break;
            case 1: return add({Op::SFf1_64, any_word(), pair()});
            case 2: return add({Op::SFlbit64, any_word(), pair()});
            case 3: return add({Op::SBfm64, pair(), word_or_constant(), small()});
            case 4: add({pick({Op::SLshl64, Op::SLshr64}), pair(), pair(), small()}); break;
            case 5: add({pick({Op::SCmpEqU64, Op::SCmpLgU64}), 0, mask_source(), pair()}); break;
            default:
                add({Op::SBfeU64, pair(), pair(), kLiteral});
                out_.back().literal = pick({0x40000u, 0x180010u, 0x200020u});
        }
        scc_known_ = true;
    }

    void mask_read() {
        switch (below(4)) {
            case 0: add({Op::VCndmask, any_vector(), vector_source(), any_vector()}); break;
            case 1: add({Op::VAddCarry, any_vector(), vector_source(), any_vector()}); break;
            default: add({Op::VCndmask64, any_vector(), any_vector(), any_vector(), pair()}); break;
        }
    }

    void lane_move() {
        const auto lane = chance(4) ? pick(kWords) : small();
        switch (below(3)) {
            case 0: add({Op::VReadFirst, pick(kWords), chance(2) ? kLane : any_vector()}); break;
            case 1: add({Op::VReadLane, pick(kWords), any_vector(), lane}); break;
            default: add({Op::VWriteLane, any_vector(), word_or_constant(), lane}); break;
        }
    }

    void storage() {
        const uint32_t kind = below(3), slot = below(2);
        if (kind == 0 && has(PartialWords)) {
            add({chance(2) ? Op::VMovToLow : Op::VMovToHigh, any_vector(), any_vector()});
        } else if (kind == 1 && has(Spills)) {
            if (chance(2)) return spill(slot);
            out_.push_back({.op = Op::DsRead, .dst = any_vector(), .literal = slot * 256});
        } else if (kind == 2 && has(Memory)) {
            const bool store = chance(2);
            out_.push_back({.op = store ? Op::BufferWrite : Op::BufferRead,
                            .dst = store ? uint16_t{0} : any_vector(),
                            .a = store ? any_vector() : uint16_t{0},
                            .literal = 1 + slot});
        }
    }

    void block(uint32_t depth) {
        const uint32_t count = 1 + below(4);
        for (uint32_t i = 0; i < count; ++i) {
            if (depth && below(5) < 2)
                region(depth - 1);
            else
                leaf();
        }
    }

    void region(uint32_t depth) {
        switch (below(7)) {
            case 0:
            case 1:
                if (has(Branches)) scalar_if(depth);
                break;
            case 2:
                if (has(Saveexec)) lane_if(depth);
                break;
            case 3:
                if (has(CountedLoops) && loops_ < 2) counted_loop(depth);
                break;
            case 4:
            case 5:
                if (has(LaneLoops) && loops_ < 2) lane_loop(depth);
                break;
            default:
                if (has(Waterfalls) && loops_ < 2) waterfall(depth);
        }
        scc_known_ = false;
    }

    // A branch every lane takes together, on SCC or on a whole mask.
    void scalar_if(uint32_t depth) {
        const int skip = new_label(), end = new_label();
        if (has(MaskBranches) && chance(3)) {
            branch(chance(2) ? Op::BranchVccz : Op::BranchVccnz, skip);
        } else {
            if (!scc_known_ || !chance(3))
                add({pick({Op::SCmpEqU32, Op::SCmpLgU32, Op::SCmpLtU32, Op::SCmpGtU32,
                           Op::SCmpLtI32, Op::SBitcmp1}),
                     0, any_word(), small()});
            branch(chance(2) ? Op::BranchScc0 : Op::BranchScc1, skip);
        }
        block(depth);
        const bool other = chance(2);
        if (other) branch(Op::Branch, end);
        place(skip);
        if (other) {
            scc_known_ = false;
            block(depth);
            place(end);
        }
    }

    uint16_t new_save() {
        const auto save = static_cast<uint16_t>(kFirstSave + 2 * saves_);
        if (save < kLastSave) ++saves_;
        return save;
    }

    // An if the lanes decide one by one: EXEC narrows, and comes back at the end.
    void lane_if(uint32_t depth) {
        const uint16_t save = new_save();
        const int other = new_label(), end = new_label();
        if (chance(3)) {
            add({Op::SMov64, save, kExecLo});
            add({pick({Op::VCmpxLt, Op::VCmpxGt, Op::VCmpxEq, Op::VCmpxNe}), 0, small(),
                 chance(2) ? kLane : any_vector()});
        } else {
            const uint16_t mask = pair();
            if (chance(2)) compare(mask);
            const uint32_t kind = below(16);
            add({kind < 10 ? Op::SAndSave
                           : static_cast<Op>(static_cast<uint32_t>(Op::SOrSave) + kind - 10),
                 save, mask});
            scc_known_ = true;
        }
        branch(Op::BranchExecz, other);
        block(depth);
        place(other);
        if (chance(2)) {
            add({Op::SAndn2_64, kExecLo, save, kExecLo});
            branch(Op::BranchExecz, end);
            scc_known_ = false;
            block(depth);
            place(end);
        }
        add({Op::SMov64, kExecLo, save});
    }

    uint16_t new_counter() {
        const auto counter = static_cast<uint16_t>(kFirstCounter + loops_++);
        add({Op::SMov32, counter, inline_int(0)});
        return counter;
    }

    void counted_loop(uint32_t depth) {
        const uint16_t counter = new_counter();
        const int again = new_label();
        place(again);
        scc_known_ = false;
        block(depth);
        add({Op::SAddI32, counter, counter, inline_int(1)});
        add({Op::SCmpLtU32, 0, counter, inline_int(2 + static_cast<int>(below(2)))});
        branch(Op::BranchScc1, again);
        --loops_;
    }

    void lane_loop(uint32_t depth) {
        const uint16_t save = new_save(), live = new_save(), counter = new_counter();
        const int again = new_label(), end = new_label();
        const uint32_t kind = below(4);
        const auto step = inline_int(16 + static_cast<int>(below(20)));
        add({Op::SMov64, save, kExecLo});
        if (kind == 2) add({Op::SMov64, live, kExecLo});
        place(again);
        scc_known_ = false;
        if (kind == 0) {   // tested at the top
            add({chance(2) ? Op::VCmpxLt : Op::VCmpxLe, 0, counter, kLane});
            branch(Op::BranchExecz, end);
        }
        block(depth);
        add({Op::SAddI32, counter, counter, step});
        switch (kind) {
            case 0: branch(Op::Branch, again); break;
            case 1:
                add({Op::VCmpxLt, 0, counter, kLane});
                branch(Op::BranchExecnz, again);
                break;
            case 2: {   // a mask of the lanes still in the loop
                const uint16_t left = pair();
                add({Op::VCmpGt64, left, counter, kLane});
                add({Op::SAndn2_64, live, live, left});
                add({Op::SAnd64, kExecLo, kExecLo, live});
                branch(Op::BranchExecnz, again);
                break;
            }
            default:
                add({Op::VCmpLt, 0, counter, kLane});
                add({Op::SAnd64, kExecLo, kExecLo, kVccLo});
                branch(chance(2) ? Op::BranchVccnz : Op::BranchExecnz, again);
        }
        place(end);
        add({Op::SMov64, kExecLo, save});
        --loops_;
    }

    // One pass for every value of the key: its lanes run, then leave.
    void waterfall(uint32_t depth) {
        const uint16_t save = new_save(), inner = new_save(), value = pick(kWords), mask = pair();
        const int again = new_label();
        ++loops_;
        add({Op::SMov64, save, kExecLo});
        place(again);
        scc_known_ = false;
        add({Op::VReadFirst, value, kKey});
        if (mask == kVccLo)
            add({Op::VCmpEq, 0, value, kKey});
        else
            add({Op::VCmpEq64, mask, value, kKey});
        add({Op::SAndSave, inner, mask});
        block(depth);
        // The mask operation also leaves "any lane left" in SCC, and prosper drops that branch.
        add({chance(2) ? Op::SXor64 : Op::SAndn2_64, kExecLo, inner, kExecLo});
        branch(chance(2) ? Op::BranchScc1 : Op::BranchExecnz, again);
        add({Op::SMov64, kExecLo, save});
        --loops_;
    }

    // Two exits from the middle to the same place and a back edge that is not at the end.
    void dispatched_loop() {
        const int again = new_label(), end = new_label();
        add({Op::SMov32, 28, inline_int(0)});
        place(again);
        add({Op::SAddI32, 28, 28, inline_int(1)});
        add({Op::SCmpEqU32, 0, 28, inline_int(3)});
        branch(Op::BranchScc1, end);
        add({Op::SCmpEqU32, 0, 28, inline_int(2)});
        branch(Op::BranchScc1, end);
        branch(Op::Branch, again);
        place(end);
    }

    std::mt19937 random_;
    Program out_;
    uint32_t features_ = 0;
    uint32_t loops_ = 0, saves_ = 0;
    int labels_ = 0;
    bool scc_known_ = false;
};
}   // namespace

Program generate(uint32_t seed) {
    return Generator(seed).run();
}

}   // namespace prosper::shader_fuzz
