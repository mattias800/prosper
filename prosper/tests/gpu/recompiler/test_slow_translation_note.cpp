// test_slow_translation_note -- the line that names a program whose translation held a thread up.
#include "gpu/recompiler/slow_translation_note.hpp"
#include <gtest/gtest.h>

namespace prosper::gpu {
namespace {
using Seconds = std::chrono::duration<double>;

TEST(SlowTranslationNote, NamesTheProgramAndItsPasses) {
    SlowTranslationNote::pass(5);   // no translation: goes nowhere
    const SlowTranslationNote note(0x1234);
    SlowTranslationNote::pass(100);
    SlowTranslationNote::pass(40);
    EXPECT_EQ(note.text(Seconds(0.49)), "");
    EXPECT_EQ(note.text(Seconds(2.0)),
              "[slow-translation] program 0x1234 (100 instructions): 2.0 s in 2 passes, started at "
              "0.0 0.0 s");
}

TEST(SlowTranslationNote, APassBelongsToTheInnermostTranslation) {
    const SlowTranslationNote outer(1);
    {
        const SlowTranslationNote inner(2);
        SlowTranslationNote::pass(7);
        EXPECT_NE(inner.text(Seconds(1)).find("in 1 passes"), std::string::npos);
    }
    EXPECT_NE(outer.text(Seconds(1)).find("in 0 passes"), std::string::npos);
    for (int i = 0; i < 20; ++i) SlowTranslationNote::pass(7);
    const std::string line = outer.text(Seconds(1));
    EXPECT_NE(line.find("in 20 passes"), std::string::npos);
    EXPECT_NE(line.find("0.0 ... s"), std::string::npos) << "a list with an end";
}
}   // namespace
}   // namespace prosper::gpu
