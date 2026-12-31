// The on-screen keyboard: what its keys do to the text.
#include "text_entry_keys.hpp"

#include <gtest/gtest.h>

using prosper::TextEntryKeys;
using Result = TextEntryKeys::Result;

namespace {
TEST(TextEntryKeys, ANameTypedWithTheControllerAlone) {
    TextEntryKeys keys("", 20, false);
    keys.shift();
    keys.select(2, 0);
    keys.press();   // A, and shift is over
    keys.move(-1, 0);   // around the edge, to the apostrophe
    keys.move(1, 0);
    keys.move(1, 0);
    keys.press();   // s
    EXPECT_EQ(keys.text(), "As");
    keys.erase();
    EXPECT_EQ(keys.text(), "A");
    keys.move(0, 2);   // the bottom row, below the letters
    EXPECT_EQ(keys.rows()[keys.row()][keys.column()].label, "Shift");
    keys.move(-1, 0);
    EXPECT_EQ(keys.result(), Result::Editing);
    keys.press();
    EXPECT_EQ(keys.result(), Result::Accepted);
}

TEST(TextEntryKeys, UpAndDownKeepThePlaceAcrossKeysOfOtherWidths) {
    TextEntryKeys keys("", 20, false);
    keys.select(3, 9);   // the last key above "Done"
    keys.move(0, 1);
    EXPECT_EQ(keys.rows()[keys.row()][keys.column()].label, "Done");
    keys.move(0, 1);   // around to the digits
    EXPECT_EQ(keys.row(), 0u);
    EXPECT_EQ(keys.column(), 9u);
}

TEST(TextEntryKeys, TheTextStaysWithinWhatTheGameHasRoomFor) {
    TextEntryKeys keys("", 3, false);
    keys.type("\xC3\xA5\xF0\x9F\x98\x80");   // one unit and two
    keys.type("x");
    EXPECT_EQ(keys.text(), "\xC3\xA5\xF0\x9F\x98\x80");
    keys.erase();   // a whole character
    EXPECT_EQ(keys.text(), "\xC3\xA5");
    keys.type("y\xF0\x9F\x98\x80");   // the second one no longer fits
    EXPECT_EQ(keys.text(), "\xC3\xA5y");
}

TEST(TextEntryKeys, ANumberHasNoLetters) {
    TextEntryKeys keys("4", 4, true);
    for (const auto& row : keys.rows())
        for (const auto& key : row)
            EXPECT_TRUE(!key.types || (key.types >= '0' && key.types <= '9'));
    keys.press();
    keys.type("a2\xC3\xA5-3");   // from a real keyboard
    EXPECT_EQ(keys.text(), "4123");
    keys.cancel();
    EXPECT_EQ(keys.result(), Result::Cancelled);
}
}   // namespace
