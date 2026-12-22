// #5600: a loop limit stored as a float and converted with the recompiler's saturating conversion is as
// uniform as the word it came from. Every guard of that conversion is load-bearing: without one,
// OpConvertFToU is undefined for some word, and lanes that share the word may disagree.
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/spirv_fragment_vote_lowering.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <map>
#include <vector>

using namespace prosper::gpu;

namespace {

enum class Conversion { Signed, Unsigned };
enum class Word { Constant, FragmentCoordinate };

// if (any(convert(word) != 5)) colour = red
std::vector<uint32_t>
make_module(Conversion conversion, Word source,
            FloatTransportProfile profile = FloatTransportProfile::ExplicitNonFinite32,
            uint32_t unused_ids = 0) {
    SpirvCompute b;
    b.float_transport.profile = profile;
    b.begin_fragment();
    for (uint32_t i = 0; i < unused_ids; ++i) (void)b.id();
    const uint32_t word =
        source == Word::Constant ? b.uconst(0x40800000U) : b.fragcoord_component(0);
    const uint32_t value = conversion == Conversion::Signed ? b.cvt_f2i(word) : b.cvt_f2u(word);
    const uint32_t vote = b.fragment_wave_any(b.ucmp(Op_INotEqual, value, b.uconst(5)));
    const uint32_t arm = b.id(), merge = b.id();
    SpirvCompute::put(b.code, Op_SelectionMerge, {merge, 0});
    SpirvCompute::put(b.code, Op_BranchConditional, {vote, arm, merge});
    SpirvCompute::put(b.code, Op_Label, {arm});
    b.export_color(0, b.uconst(fbits(1.0F)), b.uconst(0), b.uconst(0), b.uconst(fbits(1.0F)));
    SpirvCompute::put(b.code, Op_Branch, {merge});
    SpirvCompute::put(b.code, Op_Label, {merge});
    return b.finish();
}

struct Instruction {
    size_t at;
    uint32_t op, count;
};

std::map<uint32_t, Instruction> definitions(const std::vector<uint32_t>& words) {
    std::map<uint32_t, Instruction> found;
    for (size_t at = 5; at < words.size() && (words[at] >> 16) != 0; at += words[at] >> 16) {
        const uint32_t op = words[at] & 0xffffU, count = words[at] >> 16;
        const bool value = op == 12 || op == 43 || op == 109 || op == 124 || op == 130 ||
                           op == 169 || op == 171 || (op >= 180 && op <= 191) || op == 335;
        if (value && count >= 3) found[words[at + 2]] = {at, op, count};
    }
    return found;
}

bool admitted(const std::vector<uint32_t>& words) {
    const auto lowered = lower_fragment_votes(words, true, true);
    return lowered.refusal == FragmentVoteRefusal::None && lowered.uniform_votes == 1;
}

// The conversion's own instructions: everything the vote's predicate is computed from.
std::vector<Instruction> conversion_slice(const std::vector<uint32_t>& words) {
    const auto defs = definitions(words);
    std::vector<uint32_t> pending;
    for (const auto& [id, in] : defs)
        if (in.op == 335) pending.push_back(words[in.at + 4]);
    std::map<uint32_t, Instruction> slice;
    while (!pending.empty()) {
        const uint32_t id = pending.back();
        pending.pop_back();
        const auto def = defs.find(id);
        if (def == defs.end() || !slice.emplace(id, def->second).second || def->second.op == 43)
            continue;
        const uint32_t first = def->second.op == 12 ? 5 : 3;
        for (uint32_t i = first; i < def->second.count; ++i)
            pending.push_back(words[def->second.at + i]);
    }
    std::vector<Instruction> out;
    for (const auto& [id, in] : slice)
        if (in.op != 43 && in.op != 171) out.push_back(in);
    return out;
}

TEST(FragmentGuardedConversion, AConvertedUniformWordIsUniform) {
    EXPECT_TRUE(admitted(make_module(Conversion::Signed, Word::Constant)));
    EXPECT_TRUE(admitted(make_module(Conversion::Unsigned, Word::Constant)));
}

// The width in OpTypeInt and the mode in OpExecutionMode sit where other instructions hold their result id.
TEST(FragmentGuardedConversion, TheAnswerDoesNotDependOnIdNumbers) {
    for (const uint32_t base : {0U, 4400U})
        for (uint32_t offset = 0; offset < 64; ++offset)
            for (const auto conversion : {Conversion::Signed, Conversion::Unsigned})
                EXPECT_TRUE(admitted(make_module(conversion, Word::Constant,
                                                 FloatTransportProfile::ExplicitNonFinite32,
                                                 base + offset)))
                    << "ids shifted by " << base + offset;
}

TEST(FragmentGuardedConversion, AConvertedVaryingWordIsNot) {
    EXPECT_FALSE(admitted(make_module(Conversion::Signed, Word::FragmentCoordinate)));
    EXPECT_FALSE(admitted(make_module(Conversion::Unsigned, Word::FragmentCoordinate)));
}

TEST(FragmentGuardedConversion, ItNeedsNanPreservationAndAnExactBitcast) {
    // Without them the compiler may assume no NaN and drop the test that replaces it.
    EXPECT_FALSE(
        admitted(make_module(Conversion::Signed, Word::Constant, FloatTransportProfile::Unknown)));
    EXPECT_FALSE(admitted(
        make_module(Conversion::Unsigned, Word::Constant, FloatTransportProfile::Unknown)));
}

TEST(FragmentGuardedConversion, TheConvertedBitcastItselfMustBeExact) {
    auto words = make_module(Conversion::Signed, Word::Constant);
    uint32_t bitcast = 0;
    for (const auto& in : conversion_slice(words))
        if (in.op == 124) bitcast = words[in.at + 2];
    ASSERT_NE(bitcast, 0U);
    bool removed = false;
    for (size_t at = 5; at < words.size() && !removed; at += words[at] >> 16) {
        if (words[at] != ((4U << 16) | 71U) || words[at + 1] != bitcast ||
            words[at + 2] != Dec_FPFastMathMode)
            continue;
        words.erase(words.begin() + static_cast<std::ptrdiff_t>(at),
                    words.begin() + static_cast<std::ptrdiff_t>(at) + 4);
        removed = true;
    }
    ASSERT_TRUE(removed);
    EXPECT_FALSE(admitted(words));
}

// Replace every value operand of every instruction in the conversion, in turn, by each other value of the same
// type that is defined before it. Nothing but the emitted form may be admitted.
void expect_every_operand_matters(Conversion conversion) {
    const auto original = make_module(conversion, Word::Constant);
    ASSERT_TRUE(admitted(original));
    const auto defs = definitions(original);
    const auto slice = conversion_slice(original);
    ASSERT_GE(slice.size(), 8U);
    size_t mutants = 0;
    for (const auto& in : slice) {
        if (in.op == 124) continue;   // its operand is the word itself; any uniform word is as good
        const uint32_t first = in.op == 12 ? 5 : 3;
        for (uint32_t i = first; i < in.count; ++i) {
            const uint32_t used = original[in.at + i];
            const auto definition = defs.find(used);
            if (definition == defs.end()) continue;
            const uint32_t type = original[definition->second.at + 1];
            for (const auto& [other, candidate] : defs) {
                if (other == used || original[candidate.at + 1] != type || candidate.at >= in.at)
                    continue;
                auto mutated = original;
                mutated[in.at + i] = other;
                ++mutants;
                EXPECT_FALSE(admitted(mutated))
                    << "op " << in.op << " word " << i << ": %" << used << " -> %" << other;
            }
        }
    }
    EXPECT_GE(mutants, 20U);
}

TEST(FragmentGuardedConversion, EveryOperandOfTheSignedFormMatters) {
    expect_every_operand_matters(Conversion::Signed);
}

TEST(FragmentGuardedConversion, EveryOperandOfTheUnsignedFormMatters) {
    expect_every_operand_matters(Conversion::Unsigned);
}

TEST(FragmentGuardedConversion, EveryOperationMatters) {
    for (const auto conversion : {Conversion::Signed, Conversion::Unsigned}) {
        const auto original = make_module(conversion, Word::Constant);
        for (const auto& in : conversion_slice(original)) {
            auto mutated = original;
            if (in.op == 12) {
                mutated[in.at + 4] = in.count == 6 ? 8U : (mutated[in.at + 4] == 37 ? 40U : 37U);
            } else if (in.op >= 180 && in.op <= 191) {
                mutated[in.at] = (in.count << 16) | (in.op == 183 ? 182U : 183U);
            } else if (in.op == 109) {
                mutated[in.at] = (in.count << 16) | 110U;
            } else if (in.op == 130) {
                mutated[in.at] = (in.count << 16) | 128U;
            } else {
                continue;
            }
            EXPECT_FALSE(admitted(mutated)) << "op " << in.op << " at word " << in.at;
        }
    }
}

}   // namespace
