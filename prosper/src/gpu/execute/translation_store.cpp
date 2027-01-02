#include "gpu/execute/translation_store.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <mutex>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace prosper::gpu {
namespace {

constexpr uint64_t kFileMagic = 0x3230524c534e5254ull;   // "TRNSLR02"
constexpr uint32_t kEntryMagic = 0x59544e45u;            // "ENTY"
constexpr size_t kMostBytes = 64u << 20;   // of a key, and of reports
constexpr size_t kMostWords = 64u << 20;

struct EntryHeader {
    uint32_t magic = kEntryMagic;
    uint32_t key_bytes = 0;
    uint32_t words = 0;
    uint32_t report_bytes = 0;
    uint32_t translate_us = 0;
    uint32_t unused_word = 0;
    uint64_t key_hash = 0;
    uint64_t content_hash = 0;
    uint64_t unused = 0;   // for a later version

    bool plausible() const {
        return magic == kEntryMagic && key_bytes <= kMostBytes && report_bytes <= kMostBytes &&
               words <= kMostWords;
    }
    uint64_t size() const { return sizeof *this + key_bytes + words * 4ull + report_bytes; }
};
static_assert(sizeof(EntryHeader) == 48 && std::has_unique_object_representations_v<EntryHeader>);

uint64_t hash_bytes(std::span<const uint8_t> bytes, uint64_t hash) {
    constexpr uint64_t kPrime = 0x9e3779b97f4a7c15ull;
    const auto mix = [&](uint64_t value) {
        hash = (hash ^ value) * kPrime;
        hash ^= hash >> 29;
    };
    size_t at = 0;
    for (; at + 8 <= bytes.size(); at += 8) {
        uint64_t value = 0;
        std::memcpy(&value, bytes.data() + at, 8);
        mix(value);
    }
    uint64_t rest = 0;
    if (at < bytes.size()) std::memcpy(&rest, bytes.data() + at, bytes.size() - at);
    mix(rest);
    mix(bytes.size());
    return hash;
}

uint64_t key_hash(std::span<const uint8_t> key) {
    return hash_bytes(key, 0x243f6a8885a308d3ull);
}

uint64_t content_hash(std::span<const uint8_t> key, std::span<const uint32_t> module,
                      std::span<const uint8_t> reports) {
    const auto words = std::as_bytes(module);
    return hash_bytes({reinterpret_cast<const uint8_t*>(words.data()), words.size()},
                      hash_bytes(reports, hash_bytes(key, 0x13198a2e03707344ull)));
}

template <typename T>
void append_value(std::vector<char>& out, const T& value) {
    const char* const bytes = reinterpret_cast<const char*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof value);
}

template <typename T>
bool read_value(std::istream& in, T& value) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&value), sizeof value));
}

}   // namespace

struct TranslationStore::State {
    std::mutex mutex;
    std::filesystem::path path;
    std::ifstream in;
    std::ofstream out;   // append only, one write per entry
    std::unordered_multimap<uint64_t, uint64_t> offsets;   // key hash -> where the entry begins
};

TranslationStore::TranslationStore(std::unique_ptr<State> state) : state_(std::move(state)) {}
TranslationStore::~TranslationStore() = default;

std::unique_ptr<TranslationStore> TranslationStore::open(const std::filesystem::path& file,
                                                         std::span<const uint8_t> identity) {
    std::error_code error;
    std::filesystem::create_directories(file.parent_path(), error);
    auto state = std::make_unique<State>();
    state->path = file;
    std::vector<char> head;
    append_value(head, kFileMagic);
    append_value(head, static_cast<uint64_t>(identity.size()));
    head.insert(head.end(), identity.begin(), identity.end());

    // Up to the first entry that is not whole: a run that was killed may have left half of one.
    uint64_t good = 0;
    const uint64_t size = std::filesystem::file_size(file, error);
    if (!error && size >= head.size()) {
        std::ifstream in(file, std::ios::binary);
        std::vector<char> found(head.size());
        if (in.read(found.data(), static_cast<std::streamsize>(found.size())) && found == head) {
            good = head.size();
            EntryHeader entry;
            while (good + sizeof entry <= size && in.seekg(static_cast<std::streamoff>(good)) &&
                   read_value(in, entry) && entry.plausible() && good + entry.size() <= size) {
                state->offsets.emplace(entry.key_hash, good);
                good += entry.size();
            }
        }
    }
    error.clear();
    if (good) {
        if (good < size) std::filesystem::resize_file(file, good, error);
        state->out.open(file, std::ios::binary | std::ios::app);
    } else {
        state->out.open(file, std::ios::binary | std::ios::trunc);
        state->out.write(head.data(), static_cast<std::streamsize>(head.size()));
        state->out.flush();
        state->out.close();
        state->out.open(file, std::ios::binary | std::ios::app);
    }
    state->in.open(file, std::ios::binary);
    if (error || !state->out || !state->in) return nullptr;
    return std::unique_ptr<TranslationStore>(new TranslationStore(std::move(state)));
}

std::optional<TranslationStore::Entry> TranslationStore::find(std::span<const uint8_t> key) {
    const std::scoped_lock lock(state_->mutex);
    const auto [first, last] = state_->offsets.equal_range(key_hash(key));
    for (auto at = first; at != last; ++at) {
        state_->in.clear();
        EntryHeader entry;
        if (!state_->in.seekg(static_cast<std::streamoff>(at->second)) ||
            !read_value(state_->in, entry) || !entry.plausible() || entry.key_bytes != key.size())
            continue;
        std::vector<uint8_t> written(entry.key_bytes);
        Entry result{std::vector<uint32_t>(entry.words), std::vector<uint8_t>(entry.report_bytes),
                     entry.translate_us / 1000.0};
        if (!state_->in.read(reinterpret_cast<char*>(written.data()),
                             static_cast<std::streamsize>(written.size())) ||
            !state_->in.read(reinterpret_cast<char*>(result.module.data()),
                             static_cast<std::streamsize>(entry.words * 4ull)) ||
            !state_->in.read(reinterpret_cast<char*>(result.reports.data()),
                             static_cast<std::streamsize>(entry.report_bytes)))
            continue;
        if (std::ranges::equal(written, key) &&
            content_hash(written, result.module, result.reports) == entry.content_hash)
            return result;
    }
    return std::nullopt;
}

void TranslationStore::add(std::span<const uint8_t> key, std::span<const uint32_t> module,
                           std::span<const uint8_t> reports, double translate_ms) {
    if (key.empty() || module.empty() || key.size() > kMostBytes || module.size() > kMostWords ||
        reports.size() > kMostBytes)
        return;
    const EntryHeader entry{.key_bytes = static_cast<uint32_t>(key.size()),
                            .words = static_cast<uint32_t>(module.size()),
                            .report_bytes = static_cast<uint32_t>(reports.size()),
                            .translate_us = static_cast<uint32_t>(translate_ms * 1000.0),
                            .key_hash = key_hash(key),
                            .content_hash = content_hash(key, module, reports)};
    std::vector<char> bytes;
    bytes.reserve(entry.size());
    append_value(bytes, entry);
    bytes.insert(bytes.end(), key.begin(), key.end());
    const auto words = std::as_bytes(module);
    bytes.insert(bytes.end(), reinterpret_cast<const char*>(words.data()),
                 reinterpret_cast<const char*>(words.data()) + words.size());
    bytes.insert(bytes.end(), reports.begin(), reports.end());
    const std::scoped_lock lock(state_->mutex);
    if (!state_->out) return;   // a full disk: what is there stays good
    state_->out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!state_->out.flush()) return;
    // Where this write ended, also if another prosper appends to the same file.
    const auto end = static_cast<uint64_t>(std::streamoff(state_->out.tellp()));
    state_->offsets.emplace(entry.key_hash, end - bytes.size());
}

size_t TranslationStore::entries() const {
    const std::scoped_lock lock(state_->mutex);
    return state_->offsets.size();
}

}   // namespace prosper::gpu
