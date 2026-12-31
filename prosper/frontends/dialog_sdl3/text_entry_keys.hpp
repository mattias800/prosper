#pragma once
// The keys of the on-screen keyboard and what they do to the text. No SDL: text_entry_window.cpp
// draws it and turns controller, keyboard and mouse input into the calls below.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace prosper {

class TextEntryKeys {
public:
    enum class Result : uint8_t { Editing, Accepted, Cancelled };
    struct Key {
        std::string label;
        char types = 0;   // 0: one of the named keys of the bottom row
        float width = 1;   // in letter keys; every row is ten wide
    };

    // `max_units` is in UTF-16 units, as the game counts. `digits` leaves out the letters.
    TextEntryKeys(std::string text, uint32_t max_units, bool digits);

    void move(int across, int down);   // wraps around at the edges
    void select(size_t row, size_t column);
    void press();   // the selected key
    void type(const std::string& utf8);   // the part that fits
    void erase();
    void shift() { shifted_ = !shifted_; }
    void accept() { result_ = Result::Accepted; }
    void cancel() { result_ = Result::Cancelled; }

    [[nodiscard]] const std::vector<std::vector<Key>>& rows() const { return rows_; }
    [[nodiscard]] char shown(const Key& key) const;   // as shift makes it
    [[nodiscard]] size_t row() const { return row_; }
    [[nodiscard]] size_t column() const { return column_; }
    [[nodiscard]] bool shifted() const { return shifted_; }
    [[nodiscard]] const std::string& text() const { return text_; }
    [[nodiscard]] Result result() const { return result_; }

private:
    std::vector<std::vector<Key>> rows_;
    std::string text_;
    uint32_t max_units_;
    bool digits_ = false;
    size_t row_ = 1, column_ = 0;
    bool shifted_ = false;
    Result result_ = Result::Editing;
};

}   // namespace prosper
