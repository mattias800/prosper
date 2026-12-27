#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

namespace prosper::gpu {

struct SpirvReflection;

// An immutable SPIR-V module. Equal words are one shared object, so copies are cheap, identity
// decides equality, and what is known about the words is worked out once per module.
class SpirvModule {
public:
    SpirvModule() = default;
    // Hashes the words and looks for a live module that holds the same.
    SpirvModule(std::vector<uint32_t> words);   // NOLINT(google-explicit-constructor)
    SpirvModule(std::initializer_list<uint32_t> words) : SpirvModule(std::vector(words)) {}

    const std::vector<uint32_t>& words() const;
    operator const std::vector<uint32_t>&() const {   // NOLINT(google-explicit-constructor)
        return words();
    }
    // Never null.
    std::shared_ptr<const std::vector<uint32_t>> shared_words() const;
    // Names the content: zero for no words, never given to other words in this process.
    uint64_t id() const;
    // The descriptor interface, before any runtime table is compared with it.
    const SpirvReflection& reflection() const;

    bool empty() const { return !state_; }
    size_t size() const { return words().size(); }
    const uint32_t* data() const { return words().data(); }
    auto begin() const { return words().begin(); }
    auto end() const { return words().end(); }
    uint32_t operator[](size_t at) const { return words()[at]; }
    friend bool operator==(const SpirvModule&, const SpirvModule&) = default;

private:
    struct State;
    std::shared_ptr<const State> state_;
};

}   // namespace prosper::gpu
