// test_ir_cfg_block_structure -- build_block_structure: what nests, what is refused, and that the
// structure visits the same blocks as the graph for the same branch decisions.
#include "gpu/recompiler/ir/cfg/block_structure.hpp"

#include "gpu/recompiler/ir/block_structure_walk.hpp"

#include <gtest/gtest.h>

#include <random>
#include <string>
#include <vector>

using namespace prosper::gpu::ir::cfg;
using prosper::test::walk_block_structure;

namespace {

using Graph = std::vector<std::vector<uint32_t>>;

std::vector<uint32_t> walk_graph(const Graph& graph, const std::vector<bool>& choices) {
    std::vector<uint32_t> visited;
    size_t next = 0;
    for (uint32_t block = 0; visited.size() < choices.size();) {
        visited.push_back(block);
        const auto& edges = graph[block];
        if (edges.empty()) break;
        block = edges[edges.size() > 1 ? size_t{choices[next++]} : 0];
    }
    return visited;
}

// Runs the graph and the structure on the same random branch decisions.
void expect_same_walks(const Graph& graph, const BlockStructure& structure, uint32_t runs = 200) {
    // NOLINTNEXTLINE(bugprone-random-generator-seed): the same walks on every run
    std::mt19937 random(7);
    for (uint32_t run = 0; run < runs; ++run) {
        std::vector<bool> choices(400);
        for (size_t i = 0; i < choices.size(); ++i) choices[i] = random() & 1u;
        size_t next = 0;
        const auto walked = walk_block_structure(
            structure, graph, [&](uint32_t) { return size_t{choices[next++]}; }, choices.size());
        ASSERT_EQ(walked, walk_graph(graph, choices)) << "run " << run;
    }
}

BlockStructure expect_structured(const Graph& graph, uint32_t loops, uint32_t ifs) {
    BlockStructure built = build_block_structure(graph);
    EXPECT_TRUE(built.found()) << built.reason;
    EXPECT_EQ(built.loops, loops);
    EXPECT_EQ(built.ifs, ifs);
    if (built.found()) expect_same_walks(graph, built);
    return built;
}

void expect_refused(const Graph& graph, const std::string& reason) {
    const BlockStructure built = build_block_structure(graph);
    EXPECT_FALSE(built.found());
    EXPECT_EQ(built.reason, reason);
}

}   // namespace

TEST(IrCfgBlockStructure, AStraightLineIsOneList) {
    const auto built = expect_structured({{1}, {2}, {}}, 0, 0);
    EXPECT_EQ(built.lists.at(built.root).size(), 3u);
}

TEST(IrCfgBlockStructure, AnIfWithOneArmJoinsAfterIt) {
    const auto built = expect_structured({{2, 1}, {2}, {}}, 0, 1);
    const auto& root = built.lists.at(built.root);
    ASSERT_EQ(root.size(), 2u);
    EXPECT_EQ(root[0].arm[0], kNone);   // the taken edge goes straight to the join
    EXPECT_NE(root[0].arm[1], kNone);
}

TEST(IrCfgBlockStructure, AnIfWithTwoArms) {
    expect_structured({{2, 1}, {3}, {3}, {}}, 0, 1);
}

TEST(IrCfgBlockStructure, ArmsThatBothEndTheProgram) {
    expect_structured({{2, 1}, {}, {}}, 0, 1);
}

TEST(IrCfgBlockStructure, IfsNest) {
    expect_structured({{5, 1}, {3, 2}, {4}, {4}, {6}, {6}, {}}, 0, 2);
}

TEST(IrCfgBlockStructure, ATopTestedLoop) {
    const auto built = expect_structured({{1}, {3, 2}, {1}, {}}, 1, 0);
    const auto& root = built.lists.at(built.root);
    ASSERT_EQ(root.size(), 3u);
    EXPECT_EQ(root[1].block, 1u);
    EXPECT_EQ(root[1].follow, 3u);
    EXPECT_NE(root[1].body, kNone);
}

TEST(IrCfgBlockStructure, ALoopOfOneBlock) {
    expect_structured({{1}, {1, 2}, {}}, 1, 0);
}

TEST(IrCfgBlockStructure, ABreakAndAContinueInsideAnIf) {
    // 1 header, 2 breaks out of an if arm, 4 continues early, 5 is the latch.
    expect_structured({{1}, {6, 2}, {3, 4}, {6, 5}, {1, 5}, {1}, {}}, 1, 1);
}

TEST(IrCfgBlockStructure, CodeBetweenABreakAndTheLoopExitRunsInTheLoop) {
    // The second exit runs block 4 and then joins the first one at 5.
    expect_structured({{1}, {5, 2}, {4, 3}, {1}, {5}, {}}, 1, 1);
}

TEST(IrCfgBlockStructure, ALoopOnTheWayOutOfAShorterLoop) {
    // Blocks 4 to 7 are a loop that runs after the loop at 1 is left early, before the join at 8.
    expect_structured({{1}, {8, 2}, {4, 3}, {1}, {8, 5}, {6}, {7}, {4}, {}}, 2, 1);
}

TEST(IrCfgBlockStructure, AnInnerLoopThatExitsToTheOuterHeader) {
    expect_structured({{1}, {4, 2}, {1, 3}, {2}, {}}, 2, 0);
}

TEST(IrCfgBlockStructure, ABreakOutOfTwoLoopsIsRefused) {
    // Block 2 leaves both loops, which one structured break cannot.
    expect_refused({{1}, {2}, {4, 3}, {2, 1}, {}}, "a loop has exits to two places at block 2");
}

TEST(IrCfgBlockStructure, UnreachableBlocksAreLeftOut) {
    expect_structured({{2}, {2}, {}}, 0, 0);
}

TEST(IrCfgBlockStructure, ABranchIntoALoopIsRefused) {
    expect_refused({{2, 1}, {2}, {3, 1}, {}}, "a branch enters the middle of a loop at block 2");
}

TEST(IrCfgBlockStructure, ALoopWithTwoDifferentExitsIsRefused) {
    // Block 7 is reached from before the loop too, so it cannot move into the loop.
    expect_refused({{7, 1}, {4, 2}, {5, 3}, {1}, {6}, {7}, {7}, {8}, {}},
                   "a loop has exits to two places at block 1");
}

TEST(IrCfgBlockStructure, CrossingBranchesAreRefused) {
    // Block 4 is entered from both arms of the outer if.
    expect_refused({{4, 1}, {4, 2}, {3}, {5}, {5}, {}}, "branches cross at block 0");
    expect_refused({{1, 4}, {2, 4}, {3}, {5}, {5}, {}}, "branches cross at block 0");
}

// Random nested programs, built the other way round: from a structure to a graph.
class RandomProgram {
public:
    explicit RandomProgram(uint32_t seed) : random_(seed) {}
    Graph build() {
        const uint32_t entry = block();
        const uint32_t last = sequence(entry, 4, kNone, kNone);
        if (last != kNone) graph_[last] = {block()};
        return std::move(graph_);
    }

private:
    uint32_t block() {
        graph_.push_back({});
        return static_cast<uint32_t>(graph_.size() - 1);
    }
    // Extends the program after `at`; returns the block it falls out of, kNone if it cannot.
    uint32_t sequence(uint32_t at, uint32_t depth, uint32_t header, uint32_t follow) {
        for (uint32_t n = 1 + random_() % 3; n-- && at != kNone;) {
            const uint32_t kind = depth ? random_() % 5 : 0;
            if (kind == 1 || kind == 2)
                at = branch(at, depth, header, follow, kind == 2);
            else if (kind == 3)
                at = loop(at, depth);
            else if (kind == 4 && header != kNone && random_() % 2) {
                graph_[at] = {random_() % 2 ? header : follow};
                return kNone;
            } else {
                const uint32_t next = block();
                graph_[at] = {next};
                at = next;
            }
        }
        return at;
    }
    uint32_t branch(uint32_t at, uint32_t depth, uint32_t header, uint32_t follow, bool two) {
        const uint32_t first = block();
        const uint32_t first_end = sequence(first, depth - 1, header, follow);
        const uint32_t second = two ? block() : kNone;
        const uint32_t second_end = two ? sequence(second, depth - 1, header, follow) : kNone;
        if (two && first_end == kNone && second_end == kNone) {
            graph_[at] = {second, first};
            return kNone;
        }
        const uint32_t join = block();
        if (first_end != kNone) graph_[first_end] = {join};
        if (second_end != kNone) graph_[second_end] = {join};
        graph_[at] = {two ? second : join, first};
        return join;
    }
    uint32_t loop(uint32_t at, uint32_t depth) {
        const uint32_t header = block(), body = block(), follow = block();
        graph_[at] = {header};
        graph_[header] = {follow, body};
        const uint32_t end = sequence(body, depth - 1, header, follow);
        if (end != kNone) graph_[end] = {header};
        return follow;
    }
    Graph graph_;
    std::mt19937 random_;
};

TEST(IrCfgBlockStructure, EveryNestedProgramIsFoundAgain) {
    uint32_t loops = 0, ifs = 0;
    for (uint32_t seed = 0; seed < 400; ++seed) {
        const Graph graph = RandomProgram(seed).build();
        const BlockStructure built = build_block_structure(graph);
        ASSERT_TRUE(built.found()) << "seed " << seed << ": " << built.reason;
        expect_same_walks(graph, built, 10);
        if (HasFatalFailure()) FAIL() << "seed " << seed;
        loops += built.loops;
        ifs += built.ifs;
    }
    EXPECT_GT(loops, 200u);   // the generator really makes both
    EXPECT_GT(ifs, 400u);
}
