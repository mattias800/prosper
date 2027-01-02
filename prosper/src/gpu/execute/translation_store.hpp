// Translated shaders kept on disk, so that a title's second launch does not translate them again:
// the submit thread waits for a translation, and Sifu or 007 First Light spend 20 to 40 seconds of a
// session in them.
//
// One file per title and build of the translator. An entry holds the whole compile key beside the
// module, and a lookup compares all of it. Refusals are not kept: they stay visible in every run.
// Nothing is opened until a frontend asks for it, so tests and tools translate for themselves.
#pragma once

#include "gpu/recompiler/rdna2_missing_register_reads.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace prosper::gpu {

struct ShaderCompileKey;

class TranslationStore {
public:
    // `identity` names the translator and whatever else decides its output beside the key. A file
    // that was written under another one, or is not ours, is started over.
    static std::unique_ptr<TranslationStore> open(const std::filesystem::path& file,
                                                  std::span<const uint8_t> identity);
    ~TranslationStore();
    TranslationStore(const TranslationStore&) = delete;
    TranslationStore& operator=(const TranslationStore&) = delete;

    struct Entry {
        std::vector<uint32_t> module;
        std::vector<uint8_t> reports;   // translation_report_bytes
        double translate_ms = 0;   // what it took when it was made
    };
    // Nothing for a key that is not there, and for an entry whose bytes are not what was written.
    std::optional<Entry> find(std::span<const uint8_t> key);
    void add(std::span<const uint8_t> key, std::span<const uint32_t> module,
             std::span<const uint8_t> reports, double translate_ms);
    size_t entries() const;

private:
    struct State;
    explicit TranslationStore(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

// Every field of the key that the module depends on, with the code. Empty for a key that is armed
// with a diagnostic the store does not know how to keep.
std::vector<uint8_t> translation_key_bytes(const ShaderCompileKey& key);

// What the translator said about the module, and back.
std::vector<uint8_t> translation_report_bytes(std::span<const TranslationReport> reports);
std::vector<TranslationReport> translation_reports(std::span<const uint8_t> written);

// The environment settings with which a run keeps nothing and reads nothing.
std::span<const char* const> settings_read_by_translations();

// Opens the store of this title below the user's cache directory. Says why where it does not.
void open_translation_store(const std::string& title);

// The module of `key`, or what `translate` makes, which is then kept.
template <typename Translate>
std::vector<uint32_t> stored_translation(const ShaderCompileKey& key, uint64_t program_address,
                                         Translate&& translate);

namespace detail {
// What the store holds for this key. `bytes` receives the key for the add; empty: no store.
std::optional<std::vector<uint32_t>>
take_stored(const ShaderCompileKey& key, uint64_t program_address, std::vector<uint8_t>& bytes);
bool verifies_stored();
void compare_stored(uint64_t program_address, std::span<const uint32_t> stored,
                    std::span<const uint32_t> made);
void keep_translation(std::span<const uint8_t> bytes, std::span<const uint32_t> module,
                      const TranslationReportCapture& said, double translate_ms);
double milliseconds_now();
}   // namespace detail

template <typename Translate>
std::vector<uint32_t> stored_translation(const ShaderCompileKey& key, uint64_t program_address,
                                         Translate&& translate) {
    std::vector<uint8_t> bytes;
    auto stored = detail::take_stored(key, program_address, bytes);
    if (stored && !detail::verifies_stored()) return std::move(*stored);
    const double begin = detail::milliseconds_now();
    const TranslationReportCapture said;
    std::vector<uint32_t> made = translate();
    if (stored)
        detail::compare_stored(program_address, *stored, made);
    else
        detail::keep_translation(bytes, made, said, detail::milliseconds_now() - begin);
    return made;
}

}   // namespace prosper::gpu
