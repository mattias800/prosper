// text_entry_keys.cpp -- see text_entry_keys.hpp.
#include "text_entry_keys.hpp"

#include <algorithm>
#include <cctype>
#include <string_view>
#include <utility>

namespace prosper {
namespace {
constexpr const char* kShift = "Shift";
constexpr const char* kSpace = "Space";
constexpr const char* kDelete = "Delete";
constexpr const char* kDone = "Done";

bool continues(char byte) {
    return (static_cast<unsigned char>(byte) & 0xC0u) == 0x80u;
}
// The bytes of the character at `at`, and its length in UTF-16.
std::pair<size_t, uint32_t> character(const std::string& text, size_t at) {
    size_t bytes = 1;
    while (at + bytes < text.size() && continues(text[at + bytes])) ++bytes;
    return {bytes, bytes == 4 ? 2u : 1u};
}
uint32_t units(const std::string& text) {
    uint32_t count = 0;
    for (size_t at = 0; at < text.size();) {
        const auto [bytes, wide] = character(text, at);
        at += bytes;
        count += wide;
    }
    return count;
}
float centre(const std::vector<TextEntryKeys::Key>& row, size_t column) {
    float left = 0;
    for (size_t i = 0; i < column; ++i) left += row[i].width;
    return left + row[column].width / 2;
}
}   // namespace

TextEntryKeys::TextEntryKeys(std::string text, uint32_t max_units, bool digits)
    : text_(std::move(text)), max_units_(max_units), digits_(digits) {
    const auto letters = [&](std::string_view keys) {
        auto& row = rows_.emplace_back();
        for (const char key : keys) row.push_back({std::string(1, key), key, 1});
    };
    letters("1234567890");
    if (!digits) {
        letters("qwertyuiop");
        letters("asdfghjkl'");
        letters("zxcvbnm,.-");
        rows_.push_back({{kShift, 0, 2}, {kSpace, 0, 4}, {kDelete, 0, 2}, {kDone, 0, 2}});
    } else {
        rows_.push_back({{kDelete, 0, 5}, {kDone, 0, 5}});
        row_ = 0;
    }
}

char TextEntryKeys::shown(const Key& key) const {
    return shifted_ ? static_cast<char>(std::toupper(static_cast<unsigned char>(key.types)))
                    : key.types;
}

void TextEntryKeys::move(int across, int down) {
    const auto wrap = [](size_t at, int by, size_t count) {
        const int all = static_cast<int>(count);
        return static_cast<size_t>(((static_cast<int>(at) + by) % all + all) % all);
    };
    if (down) {
        // To the key that lies closest below or above, rows being cut differently.
        const float from = centre(rows_[row_], column_);
        row_ = wrap(row_, down, rows_.size());
        const auto& row = rows_[row_];
        column_ = 0;
        float left = 0;
        while (column_ + 1 < row.size() && left + row[column_].width <= from)
            left += row[column_++].width;
    }
    if (across) column_ = wrap(column_, across, rows_[row_].size());
}

void TextEntryKeys::select(size_t row, size_t column) {
    if (row >= rows_.size() || column >= rows_[row].size()) return;
    row_ = row;
    column_ = column;
}

void TextEntryKeys::press() {
    const Key& key = rows_[row_][column_];
    if (key.types) {
        type(std::string(1, shown(key)));
        shifted_ = false;   // one capital, as on the console
    } else if (key.label == kShift) {
        shift();
    } else if (key.label == kSpace) {
        type(" ");
    } else if (key.label == kDelete) {
        erase();
    } else {
        accept();
    }
}

void TextEntryKeys::type(const std::string& utf8) {
    uint32_t have = units(text_);
    for (size_t at = 0; at < utf8.size();) {
        const auto [bytes, wide] = character(utf8, at);
        if (digits_ && (utf8[at] < '0' || utf8[at] > '9')) {
            at += bytes;
            continue;
        }
        if (have + wide > max_units_) return;
        text_.append(utf8, at, bytes);
        have += wide;
        at += bytes;
    }
}

void TextEntryKeys::erase() {
    if (text_.empty()) return;
    size_t at = text_.size() - 1;
    while (at > 0 && continues(text_[at])) --at;
    text_.resize(at);
}

}   // namespace prosper
