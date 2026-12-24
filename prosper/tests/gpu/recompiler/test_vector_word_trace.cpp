// `shader_inspect --trace-words` answers "where did this register stop being defined?".
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_reg_state.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"
#include "gpu/recompiler/rdna2_vector_word_trace.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

namespace {
using namespace prosper::gpu;

struct Close {
    void operator()(std::FILE* file) const { std::fclose(file); }
};

// What recording `v8 = v6` prints for one state of v6 and of the old v8.
std::string traced(const ScalarSourceMarks& source, const ScalarSourceMarks& old, bool enabled) {
    const std::unique_ptr<std::FILE, Close> out(std::tmpfile());
    EXPECT_NE(out, nullptr);
    if (!out) return {};
    RegState rs;
    rs.exec = 5;
    rs.exec_narrowed = true;
    rs.vreg[6] = 11;
    rs.vreg[8] = 12;
    rs.max_vgpr = 8;
    rs.vreg_source_marks[6] = source;
    rs.vreg_source_marks[8] = old;
    const uint32_t copy = 0x7e100306u;
    auto in = rdna2_decode_one(&copy, 1);
    in.pc = 42;
    if (enabled) set_vector_word_trace(out.get());
    record_vector_word_marks(rs, in, source);
    set_vector_word_trace(nullptr);
    EXPECT_EQ(std::fseek(out.get(), 0, SEEK_SET), 0);
    std::string text;
    std::array<char, 256> buffer{};
    while (std::fgets(buffer.data(), buffer.size(), out.get())) text += buffer.data();
    return text;
}
ScalarSourceMarks missing(uint32_t outside = 0) {
    ScalarSourceMarks marks;
    marks.placeholder = marks.hard = true;
    marks.outside_exec = outside;
    return marks;
}
}   // namespace

TEST(VectorWordTrace, OneLineNamesTheSourceTheOldWordAndTheResult) {
    EXPECT_EQ(traced(missing(), {}, true),
              "word pc=42 exec=%5 src v6=missing-everywhere old v8=defined -> "
              "v8=missing-everywhere\n");
    EXPECT_EQ(traced({}, missing(), true),
              "word pc=42 exec=%5 src v6=defined old v8=missing-everywhere -> "
              "v8=missing-outside-%5\n");
}

TEST(VectorWordTrace, NothingIsPrintedUnlessTheToolAsks) {
    EXPECT_EQ(traced(missing(), {}, false), "");
}

// What `s_add_u32 s4, s5, vcc_hi` prints when s5 is a loop's counter and VCC is a compare's mask,
// and what a join with a path that never had s4 prints after it.
TEST(ScalarWordTrace, NamesTheScalarSourcesTheResultAndAWorseJoin) {
    const std::unique_ptr<std::FILE, Close> out(std::tmpfile());
    ASSERT_NE(out, nullptr);
    RegState rs;
    rs.vector_wave_size = 64;
    rs.track_scc_definition = true;
    rs.vcc = 9;
    rs.sreg[4] = 10;
    rs.sreg[5] = 11;
    rs.sreg_merge_placeholder.insert(5);
    rs.sreg_loop_blanket[5] = {blanket_root(7, 5)};
    rs.scc = 12;
    const uint32_t add = 0x80046b05u;
    auto in = rdna2_decode_one(&add, 1);
    in.pc = 42;
    const auto before = snapshot_saved_b64_masks(rs, in);
    set_vector_word_trace(out.get());
    record_scalar_write(rs, in, false, before);
    join_merge_placeholder(rs, 4, true, false);
    join_merge_placeholder(rs, 4, true, false);   // no worse than before: no line
    set_vector_word_trace(nullptr);
    ASSERT_EQ(std::fseek(out.get(), 0, SEEK_SET), 0);
    std::string text;
    std::array<char, 256> buffer{};
    while (std::fgets(buffer.data(), buffer.size(), out.get())) text += buffer.data();
    EXPECT_EQ(text,
              "word pc=42 scalar src s5=loop(s5@7) src s107=mask -> s4=loop(s5@7) scc=loop(s5@7)\n"
              "word join s4=loop(s5@7) -> s4=missing\n");
}
