// Drives the CFG dispatcher through every service kind and hashes each module it produces.
// The assertions keep the matrix honest (each kind really is selected, on the portable and on the
// native variant, and compilation is deterministic). Comparing two builds byte for byte is done by
// the caller: run each build with PROSPER_DISPATCHER_DIGESTS=<file> and diff the two files. No
// golden hashes are committed: other lanes change emission on purpose.
#include "gpu/recompiler/dispatcher/dispatcher_matrix.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

namespace {
namespace matrix = prosper::test::dispatcher;
namespace witnesses = prosper::test::cfg_services;
namespace quad_or = prosper::test::compute_quad_or;
using prosper::gpu::ir::cfg::kServiceKindCount;
using prosper::gpu::ir::cfg::service_kind_name;
using prosper::gpu::ir::cfg::ServiceKind;

struct Row {
    std::string name;
    bool native = false;
    matrix::Compiled compiled;
};

std::string digest(const std::vector<uint32_t>& words) {
    uint64_t hash = 14695981039346656037ull;
    for (const uint32_t word : words)
        for (uint32_t byte = 0; byte < 4; ++byte)
            hash = (hash ^ ((word >> (8 * byte)) & 0xffu)) * 1099511628211ull;
    char text[48];
    std::snprintf(text, sizeof text, "%zu:%016llx", words.size(),
                  static_cast<unsigned long long>(hash));
    return text;
}

std::vector<Row> compile_all() {
    std::vector<Row> rows;
    for (const auto& body : matrix::bodies())
        for (uint32_t frame = 0; frame < static_cast<uint32_t>(matrix::Frame::Count); ++frame)
            for (const auto& variant : matrix::compute_variants()) {
                const auto shape = static_cast<matrix::Frame>(frame);
                rows.push_back(
                    {std::string("compute/") + body.name + '/' + matrix::frame_name(shape) + '/' +
                         variant.name(),
                     variant.native != 0,
                     matrix::compile_compute(matrix::program(body, shape, variant.wave), variant)});
            }
    witnesses::publish_support();
    for (const auto& witness : witnesses::witnesses())
        rows.push_back(
            {std::string("witness/") + witness.name, false, matrix::compile_witness(witness)});
    for (const uint32_t native : {0u, 64u})
        for (int shape = 0; shape <= static_cast<int>(quad_or::Shape::TooManyGenerations); ++shape)
            rows.push_back({"quad-or/" + std::to_string(shape) + (native ? "/native" : "/portable"),
                            native != 0,
                            matrix::compile_quad_or(static_cast<quad_or::Shape>(shape), native)});
    return rows;
}

const std::vector<Row>& rows() {
    static const std::vector<Row> values = compile_all();
    return values;
}

std::string missing_kinds(bool native, const std::set<ServiceKind>& exempt) {
    std::set<ServiceKind> reached;
    for (const auto& row : rows())
        if (row.native == native && !row.compiled.module.empty())
            reached.insert(row.compiled.reached.begin(), row.compiled.reached.end());
    std::string out;
    for (size_t kind = 0; kind < kServiceKindCount; ++kind)
        if (const auto value = static_cast<ServiceKind>(kind);
            reached.contains(value) == exempt.contains(value))
            out += std::string(service_kind_name(value)) + ' ';
    return out;
}

TEST(DispatcherModuleDigests, AcceptedPortableModulesReachEveryServiceKind) {
    EXPECT_EQ(missing_kinds(false, {}), "");
}

// Exempt: services that exist only on the portable, fragment or owned-packet dispatcher. A kind
// that starts to be reached must leave this list, so it cannot go stale silently.
TEST(DispatcherModuleDigests, AcceptedNativeModulesReachEveryNativeServiceKind) {
    EXPECT_EQ(missing_kinds(true, {ServiceKind::FragmentDppMinRowShr, ServiceKind::MaskFfbh,
                                   ServiceKind::MaskShift, ServiceKind::MaskReduction,
                                   ServiceKind::PacketWqm, ServiceKind::Readlane,
                                   ServiceKind::Readfirstlane}),
              "");
}

TEST(DispatcherModuleDigests, CompilationIsDeterministicAndDigestsAreExported) {
    const auto again = compile_all();
    ASSERT_EQ(again.size(), rows().size());
    // NOLINTNEXTLINE(concurrency-mt-unsafe): a single-threaded test binary.
    const char* path = std::getenv("PROSPER_DISPATCHER_DIGESTS");
    std::ofstream out;
    if (path) out.open(path);
    size_t accepted = 0;
    for (size_t i = 0; i < again.size(); ++i) {
        const auto& row = rows()[i];
        EXPECT_EQ(again[i].compiled.module, row.compiled.module) << row.name;
        EXPECT_EQ(again[i].compiled.rejection, row.compiled.rejection) << row.name;
        accepted += !row.compiled.module.empty();
        if (!path) continue;
        out << row.name << '\t'
            << (row.compiled.module.empty() ? "refused " + row.compiled.rejection
                                            : digest(row.compiled.module))
            << '\t';
        for (const auto kind : row.compiled.reached) out << service_kind_name(kind) << ' ';
        out << '\n';
    }
    if (path) {
        out.close();
        EXPECT_TRUE(static_cast<bool>(out)) << path;
    }
    std::printf("dispatcher-digests rows=%zu accepted=%zu\n", again.size(), accepted);
    EXPECT_GT(accepted, again.size() / 2);
}
}   // namespace
