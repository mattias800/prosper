// analysis_answers.cpp -- linked into test_suites_under_analysis. The suites compiled into that
// binary run with ValiditySource::Analysis; their own binaries run them with the plan's solvers.
// So one expectation holds for both, and a rule the analysis lacks fails here by name.
#include "gpu/recompiler/dispatcher/validity_source.hpp"

#include <gtest/gtest.h>

#include <memory>

namespace {

using prosper::gpu::dispatcher::ValiditySource;
using prosper::gpu::dispatcher::ValiditySourceScope;

// The scope is per thread, and the suites compile on the thread that runs the tests.
class AnalysisAnswers : public testing::Environment {
public:
    void SetUp() override {
        scope_ = std::make_unique<ValiditySourceScope>(ValiditySource::Analysis);
    }
    void TearDown() override {
        ASSERT_NE(scope_, nullptr);
        EXPECT_GT(scope_->regions, 0u) << "no suite here reached the dispatcher";
        scope_.reset();
    }

private:
    std::unique_ptr<ValiditySourceScope> scope_;
};

// NOLINTNEXTLINE(bugprone-throwing-static-initialization): GoogleTest's own way to add one
[[maybe_unused]] testing::Environment* const kAnalysisAnswers =
    testing::AddGlobalTestEnvironment(new AnalysisAnswers);

}   // namespace
