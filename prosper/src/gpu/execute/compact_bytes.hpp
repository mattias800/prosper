// Values as bytes and back: whole numbers and enums take seven bits at a time, like LEB128.
#pragma once

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace prosper::gpu {

class ByteWriter {
public:
    std::vector<uint8_t> take() { return std::move(bytes_); }

    template <typename T>
        requires std::integral<T> || std::is_enum_v<T>
    void one(T value) {
        auto rest = static_cast<uint64_t>(value);
        do {
            bytes_.push_back(static_cast<uint8_t>((rest & 0x7fu) | (rest > 0x7fu ? 0x80u : 0u)));
            rest >>= 7;
        } while (rest);
    }
    void raw(std::span<const uint8_t> bytes) {
        bytes_.insert(bytes_.end(), bytes.begin(), bytes.end());
    }
    void text(std::string_view value) {
        one(value.size());
        bytes_.insert(bytes_.end(), value.begin(), value.end());
    }

private:
    std::vector<uint8_t> bytes_;
};

// Past the end every value is zero, and `whole` is false.
class ByteReader {
public:
    explicit ByteReader(std::span<const uint8_t> bytes) : bytes_(bytes) {}

    uint64_t number() {
        uint64_t value = 0;
        for (unsigned shift = 0; shift < 70; shift += 7) {
            if (at_ >= bytes_.size()) break;
            const uint8_t byte = bytes_[at_++];
            if (shift < 64) value |= uint64_t{byte & 0x7fu} << shift;
            if (!(byte & 0x80u)) return value;
        }
        whole_ = false;
        return 0;
    }
    template <typename T>
    void one(T& value) {
        value = static_cast<T>(number());
    }
    void text(std::string& value) {
        const uint64_t size = number();
        if (size > bytes_.size() - at_) {
            whole_ = false;
            return;
        }
        value.assign(bytes_.begin() + static_cast<std::ptrdiff_t>(at_),
                     bytes_.begin() + static_cast<std::ptrdiff_t>(at_ + size));
        at_ += size;
    }
    bool whole() const { return whole_; }

private:
    std::span<const uint8_t> bytes_;
    size_t at_ = 0;
    bool whole_ = true;
};

}   // namespace prosper::gpu
