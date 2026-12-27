#include "gpu/resources/spirv_module.hpp"

#include <mutex>
#include <unordered_map>
#include <utility>

#include "gpu/resources/shader_resources.hpp"

namespace prosper::gpu {

struct SpirvModule::State {
    std::vector<uint32_t> words;
    uint64_t id = 0;
    mutable std::once_flag reflected;
    mutable SpirvReflection reflection;
};

namespace {

uint64_t hash_words(const std::vector<uint32_t>& words) {
    uint64_t hash = words.size();
    for (const uint32_t word : words) {
        hash = (hash ^ word) * 0x9e3779b97f4a7c15ull;
        hash ^= hash >> 32;
    }
    return hash;
}

}   // namespace

SpirvModule::SpirvModule(std::vector<uint32_t> words) {
    if (words.empty()) return;
    struct Live {
        std::mutex mutex;
        std::unordered_multimap<uint64_t, std::weak_ptr<const State>> modules;
        uint64_t last_id = 0;
        size_t prune_at = 1024;
    };
    // Never destroyed: a module may outlive every other static.
    static Live& live = *new Live;
    const uint64_t hash = hash_words(words);
    std::shared_ptr<const State> other;   // released after the lock
    const std::lock_guard lock(live.mutex);
    const auto [first, last] = live.modules.equal_range(hash);
    for (auto it = first; it != last; ++it) {
        other = it->second.lock();
        if (other && other->words == words) {
            state_ = std::move(other);
            return;
        }
    }
    if (live.modules.size() >= live.prune_at) {
        std::erase_if(live.modules, [](const auto& entry) { return entry.second.expired(); });
        live.prune_at = live.modules.size() * 2 + 1024;
    }
    auto state = std::make_shared<State>();
    state->words = std::move(words);
    state->id = ++live.last_id;
    live.modules.emplace(hash, state);
    state_ = std::move(state);
}

const std::vector<uint32_t>& SpirvModule::words() const {
    static const std::vector<uint32_t>& none = *new std::vector<uint32_t>;
    return state_ ? state_->words : none;
}

std::shared_ptr<const std::vector<uint32_t>> SpirvModule::shared_words() const {
    return {state_, &words()};
}

uint64_t SpirvModule::id() const {
    return state_ ? state_->id : 0;
}

const SpirvReflection& SpirvModule::reflection() const {
    if (!state_) {
        static const SpirvReflection& none = *new SpirvReflection(reflect_spirv({}));
        return none;
    }
    std::call_once(state_->reflected,
                   [this] { state_->reflection = reflect_spirv(state_->words); });
    return state_->reflection;
}

}   // namespace prosper::gpu
