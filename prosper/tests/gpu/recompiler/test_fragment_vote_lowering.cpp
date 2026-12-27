#include "gpu/recompiler/spirv_fragment_vote_lowering.hpp"
#include <gtest/gtest.h>
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/spirv_fragment_zero_relation.hpp"
#include "../../fixtures/spirv_fragment_vote_fixtures.hpp"
#include <cstdio>

TEST(FragmentVoteLowering, Contract) {
    using namespace prosper::gpu;
    namespace f = prosper::test::fragment_votes;
    int failures = 0;
    const auto check = [&](bool ok, const char* name) {
        std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", name);
        failures += !ok;
    };
    for (const auto& fixture : f::fixtures()) {
        const auto unchanged = fixture.words;
        const auto lowered = lower_fragment_votes(fixture.words, fixture.immutable_storage, true);
        const bool admitted = lowered.refusal == FragmentVoteRefusal::None;
        check(admitted == fixture.admitted &&
              lowered.uniform_votes == fixture.uniform_votes && lowered.dead_votes == fixture.dead_votes &&
              fixture.words == unchanged && lowered.words.empty() == !admitted, fixture.name.c_str());
        if (!admitted) {
            check(lowered.refusal == (fixture.inventory_refusal ? FragmentVoteRefusal::UnsupportedWaveOperation :
                                                                FragmentVoteRefusal::UnprovedVote),
                  "refusal is the expected proof/inventory, not malformed input");
            continue;
        }
        check(f::find(lowered.words, 335) == lowered.words.size(), "effective module has no Any");
        check(fragment_spirv_required_subgroup_size(lowered.words) == 0 &&
              fragment_spirv_required_subgroup_reasons(lowered.words) == 0 &&
              fragment_spirv_required_subgroup_features(lowered.words) == 0, "effective contract is subgroup-free");
        size_t copies = 0;
        for (size_t at = 5; at < lowered.words.size(); at += lowered.words[at] >> 16)
            copies += (lowered.words[at] & 0xffffu) == 83;
        check(copies == lowered.uniform_votes + lowered.dead_votes, "Any becomes typed CopyObject, not a Boolean literal");
        for (size_t at = 5; at < fixture.words.size(); at += fixture.words[at] >> 16) {
            if ((fixture.words[at] & 0xffffu) != 335) continue;
            bool exact_copy = false;
            for (size_t effective = 5; effective < lowered.words.size(); effective += lowered.words[effective] >> 16)
                if (lowered.words[effective] == ((4u << 16) | 83u) &&
                    lowered.words[effective + 1] == fixture.words[at + 1] &&
                    lowered.words[effective + 2] == fixture.words[at + 2] &&
                    lowered.words[effective + 3] == fixture.words[at + 4]) exact_copy = true;
            check(exact_copy, "typed CopyObject preserves the exact vote result and predicate IDs");
        }
        check(lowered.words.size() + copies == fixture.words.size() - 4,
              "only vote lengths and two unused capabilities change module size");
    }
    const auto baseline = f::fixtures().front().words;
    check(lower_fragment_votes(f::storage_predicate(), true, false).refusal == FragmentVoteRefusal::UnprovedVote,
          "ordinary robust access is not a defined uniform-load certificate");
    const auto refusal = [&](std::vector<uint32_t> words, FragmentVoteRefusal expected, const char* name) {
        const auto lowered = lower_fragment_votes(words, true, true);
        check(lowered.refusal == expected && lowered.words.empty() &&
              lowered.uniform_votes == 0 && lowered.dead_votes == 0, name);
    };
    auto words = baseline;
    std::vector<uint32_t> metadata;
    f::marker(metadata, "Prosper.FragmentSubgroupSize=64");
    f::insert(words, f::find(words, 71), metadata);
    refusal(words, FragmentVoteRefusal::InconsistentContract, "duplicate size marker refused even when equal");
    words = baseline;
    const auto marker = f::find(words, 330);
    words.erase(words.begin() + marker, words.begin() + marker + (words[marker] >> 16));
    refusal(words, FragmentVoteRefusal::InconsistentContract, "missing marker never defaults to an admission proof");
    words = baseline;
    words[f::find(words, 335) + 3] = 9; // Device instead of Subgroup
    refusal(words, FragmentVoteRefusal::MalformedModule, "wrong vote scope refused");
    words = baseline;
    words[f::find(words, 335)] = (5u << 16) | 334u; // All cannot be smuggled past inventory
    refusal(words, FragmentVoteRefusal::UnsupportedWaveOperation, "another collective refused");
    words = baseline;
    words.back() = 0;
    refusal(words, FragmentVoteRefusal::MalformedModule, "zero word count refused");
    words = baseline;
    words.pop_back();
    refusal(words, FragmentVoteRefusal::MalformedModule, "unclosed function refused");
    EXPECT_EQ(failures, 0);
}

// Barycentric inputs belong to one pixel, like FragCoord. Subgroup inputs do depend on the wave width.
TEST(FragmentVoteLowering, OnlyInputsOfThePixelItselfAreAdmitted) {
    using namespace prosper::gpu;
    namespace f = prosper::test::fragment_votes;
    const auto with_input = [](uint32_t builtin) {
        auto words = f::fixtures().front().words;
        f::insert(words, f::find(words, 71), {(4u << 16) | 71u, 1, 11, builtin});
        return lower_fragment_votes(words, true, true).refusal;
    };
    for (const uint32_t builtin : {15u, 5286u, 5287u})   // FragCoord, BaryCoord, BaryCoordNoPersp
        EXPECT_EQ(with_input(builtin), FragmentVoteRefusal::None) << builtin;
    // SubgroupSize, SubgroupLocalInvocationId, SubgroupEqMask, and one nobody has classified
    for (const uint32_t builtin : {36u, 41u, 4416u, 5288u})
        EXPECT_EQ(with_input(builtin), FragmentVoteRefusal::UnsupportedWaveOperation) << builtin;
}

// #5638: a store of a transported value defines nothing, so it is not a second, malformed transport.
TEST(FragmentVoteLowering, ATransportedValueMayBeStoredDirectly) {
    using namespace prosper::gpu;
    namespace f = prosper::test::fragment_votes;
    const auto stored = lower_fragment_votes(f::stored_transport(false), true, true);
    EXPECT_EQ(stored.refusal, FragmentVoteRefusal::None);
    EXPECT_EQ(stored.uniform_votes, 1u);
    bool kept = false;
    for (size_t at = 5; at < stored.words.size(); at += stored.words[at] >> 16)
        kept |= stored.words[at] == ((3u << 16) | 62u) && stored.words[at + 1] == 111 &&
                stored.words[at + 2] == 102;
    EXPECT_TRUE(kept) << "the depth export is gone";
    const auto negated = lower_fragment_votes(f::stored_transport(true), true, true);
    EXPECT_EQ(negated.refusal, FragmentVoteRefusal::UnsupportedWaveOperation);
    EXPECT_TRUE(negated.words.empty());
}

// #5604: a relation against zero is certified by restating it for every reader.
TEST(FragmentVoteLowering, AZeroRelationIsRestated) {
    using namespace prosper::gpu;
    namespace f = prosper::test::fragment_votes;
    for (uint32_t relation = 184; relation <= 191; ++relation)
        for (const uint32_t zero : {0u, 0x80000000u})
            for (const bool zero_first : {false, true}) {
                const auto words = f::transported_compare(relation, zero,
                                                          f::TransportedCompare::Exact, zero_first);
                const auto lowered = lower_fragment_votes(words, true, true);
                ASSERT_EQ(lowered.refusal, FragmentVoteRefusal::None) << relation;
                EXPECT_EQ(lowered.uniform_votes, 1u);
                const auto expected = flush_invariant_zero_relation(relation, !zero_first);
                ASSERT_TRUE(expected);
                EXPECT_EQ(f::find(lowered.words, relation), lowered.words.size());
                const size_t at = f::find(lowered.words, expected->opcode);
                ASSERT_LT(at, lowered.words.size());
                EXPECT_EQ(lowered.words[at + 2], 93u);   // the original result keeps its readers
                EXPECT_EQ(lowered.words[at + (zero_first ? 4 : 3)], 102u);
                const uint32_t bound = lowered.words[at + (zero_first ? 3 : 4)];
                EXPECT_EQ(bound, words[3]);
                EXPECT_EQ(lowered.words[3], words[3] + 1);
                bool defined = false;
                for (size_t i = 5; i < lowered.words.size(); i += lowered.words[i] >> 16)
                    defined |= lowered.words[i] == ((4u << 16) | 43u) &&
                               lowered.words[i + 1] == 4 && lowered.words[i + 2] == bound &&
                               lowered.words[i + 3] == expected->bound;
                EXPECT_TRUE(defined) << relation;
            }
    const auto refused = [](const std::vector<uint32_t>& words, bool immutable) {
        return lower_fragment_votes(words, immutable, true).refusal ==
               FragmentVoteRefusal::UnprovedVote;
    };
    using Shape = f::TransportedCompare;
    EXPECT_TRUE(refused(f::transported_compare(186, 0), false));
    EXPECT_TRUE(refused(f::transported_compare(186, 0, Shape::UndecoratedWord), true));
    EXPECT_TRUE(refused(f::transported_compare(186, 0, Shape::BothDynamic), true));

    // Without SignedZeroInfNanPreserve a NaN operand has no defined answer.
    auto unpreserved = f::transported_compare(186, 0);
    for (size_t at = 5; at < unpreserved.size(); at += unpreserved[at] >> 16)
        if (unpreserved[at] == ((4u << 16) | 16u) && unpreserved[at + 2] == 4461) {
            unpreserved.erase(unpreserved.begin() + at, unpreserved.begin() + at + 4);
            break;
        }
    ASSERT_NE(unpreserved, f::transported_compare(186, 0));
    EXPECT_NE(lower_fragment_votes(unpreserved, true, true).refusal, FragmentVoteRefusal::None);

    // DenormPreserve already defines the comparison, and restating it would change the answer. The
    // general rule for that mode does not certify a transported word, so the vote stays refused.
    auto preserving = f::transported_compare(186, 0);
    f::insert(preserving, f::find(preserving, 16), {(4u << 16) | 16u, 40, 4459, 32});
    f::insert(preserving, 5, {(2u << 16) | 17u, 4464});
    EXPECT_TRUE(refused(preserving, true));

    // A relation that gains no certificate keeps its original form: here on `word << 0`.
    auto two = f::transported_compare(186, 0);
    two[3] = 108;
    f::insert(two, f::find(two, 186),
              {(5u << 16) | 196u, 3, 105, 91, 101, (4u << 16) | 124u, 4, 106, 105,
               (5u << 16) | 186u, 2, 107, 106, 103});
    f::insert(two, f::find(two, 71), {(4u << 16) | 71u, 106, 40, 0});
    const auto kept = lower_fragment_votes(two, true, true);
    ASSERT_EQ(kept.refusal, FragmentVoteRefusal::None);
    const size_t other = f::find(kept.words, 186);
    ASSERT_LT(other, kept.words.size());
    EXPECT_EQ(kept.words[other + 2], 107u);
    EXPECT_EQ(kept.words[other + 4], 103u);
}

// #5570: a DPP quad_perm is a quad broadcast, whose lane is the same at every subgroup width.
TEST(FragmentVoteLowering, AQuadReadSurvivesAndProvesNothing) {
    using namespace prosper::gpu;
    namespace f = prosper::test::fragment_votes;
    const auto baseline = f::fixtures().front().words;
    ASSERT_TRUE(f::fixtures().front().admitted);
    const auto build = [&](bool vote_reads_it) {
        auto words = baseline;
        const size_t vote = f::find(words, 335);
        const uint32_t type = words[vote + 1], scope = words[vote + 3], operand = words[vote + 4];
        const uint32_t broadcast = words[3]++;
        if (vote_reads_it) words[vote + 4] = broadcast;
        f::insert(words, vote, {(6u << 16) | 365u, type, broadcast, scope, operand, scope});
        f::insert(words, 5, {(2u << 16) | 17u, 68u});
        return words;
    };
    const auto capability = [](const std::vector<uint32_t>& words, uint32_t wanted) {
        for (size_t at = 5; at < words.size(); at += words[at] >> 16)
            if (words[at] == ((2u << 16) | 17u) && words[at + 1] == wanted) return true;
        return false;
    };
    const auto lowered = lower_fragment_votes(build(false), true, true);
    ASSERT_EQ(lowered.refusal, FragmentVoteRefusal::None);
    EXPECT_NE(f::find(lowered.words, 365), lowered.words.size());
    EXPECT_EQ(f::find(lowered.words, 335), lowered.words.size());
    EXPECT_TRUE(capability(lowered.words, 68));
    EXPECT_FALSE(capability(lowered.words, 62));
    EXPECT_EQ(fragment_spirv_required_subgroup_size(lowered.words), 0u);
    EXPECT_EQ(fragment_spirv_required_subgroup_features(lowered.words), kFragmentSubgroupQuad);

    EXPECT_EQ(lower_fragment_votes(build(true), true, true).refusal,
              FragmentVoteRefusal::UnprovedVote);
}
