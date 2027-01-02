// The store of translated shaders (translation_store.hpp): what was written is what is read, by the
// whole key, and nothing that was damaged or made by another build is returned.
#include "gpu/execute/shader_cache_internal.hpp"
#include "gpu/execute/translation_store.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <regex>
#include <set>
#include <string>
#include <vector>

using namespace prosper::gpu;

namespace {

constexpr std::array<uint8_t, 4> kBuild{1, 2, 3, 4}, kOtherBuild{1, 2, 3, 5};
constexpr std::array<uint8_t, 3> kKeyA{10, 11, 12}, kKeyB{10, 11, 13};
constexpr std::array<uint32_t, 4> kModuleA{0x07230203u, 1, 2, 3}, kModuleB{0x07230203u, 7, 8, 9};

constexpr std::array<uint8_t, 2> kReports{77, 78};

using Module = std::vector<uint32_t>;
Module words(std::span<const uint32_t> module) {
    return {module.begin(), module.end()};
}
// The module the store holds for `key`, empty without one.
Module module_of(TranslationStore& store, std::span<const uint8_t> key) {
    auto entry = store.find(key);
    return entry ? std::move(entry->module) : Module{};
}

template <typename Range, typename Value>
bool contains(const Range& range, const Value& value) {
    return std::ranges::find(range, value) != range.end();
}

class StoredTranslations : public ::testing::Test {
protected:
    void SetUp() override {
        const auto* const info = ::testing::UnitTest::GetInstance()->current_test_info();
        directory_ = std::filesystem::path(::testing::TempDir()) /
                     (std::string("prosper-translations-") + info->name());
        std::filesystem::remove_all(directory_);
        file_ = directory_ / "deeper" / "a.translations";
    }
    void TearDown() override { std::filesystem::remove_all(directory_); }

    Module read(std::span<const uint8_t> key, std::span<const uint8_t> build = kBuild) const {
        const auto store = TranslationStore::open(file_, build);
        return store ? module_of(*store, key) : Module{};
    }
    void write_both() const {
        const auto store = TranslationStore::open(file_, kBuild);
        ASSERT_TRUE(store);
        store->add(kKeyA, kModuleA, kReports, 12.5);
        store->add(kKeyB, kModuleB, {}, 1);
    }

    std::filesystem::path directory_, file_;
};

TEST_F(StoredTranslations, AnotherRunReadsWhatThisOneMade) {
    {
        const auto store = TranslationStore::open(file_, kBuild);
        ASSERT_TRUE(store);
        EXPECT_TRUE(module_of(*store, kKeyA).empty());
        store->add(kKeyA, kModuleA, kReports, 12.5);
        EXPECT_EQ(module_of(*store, kKeyA), words(kModuleA));   // without opening it again
        store->add(kKeyB, kModuleB, {}, 1);
    }
    const auto store = TranslationStore::open(file_, kBuild);
    ASSERT_TRUE(store);
    EXPECT_EQ(store->entries(), 2u);
    EXPECT_EQ(module_of(*store, kKeyB), words(kModuleB));
    EXPECT_TRUE(module_of(*store, std::span(kKeyA).first(2)).empty());
    const auto entry = store->find(kKeyA);
    if (!entry) FAIL() << "the first entry is gone";
    EXPECT_EQ(entry->module, words(kModuleA));
    EXPECT_TRUE(std::ranges::equal(entry->reports, kReports));
    EXPECT_DOUBLE_EQ(entry->translate_ms, 12.5);
}

TEST_F(StoredTranslations, AnotherBuildStartsOver) {
    write_both();
    EXPECT_TRUE(read(kKeyA, kOtherBuild).empty());
    EXPECT_TRUE(read(kKeyA).empty());   // and its file took the place of the old one
}

// A run that was killed while it wrote: the whole entries stay, and new ones follow them.
TEST_F(StoredTranslations, HalfAnEntryIsDropped) {
    write_both();
    std::filesystem::resize_file(file_, std::filesystem::file_size(file_) - 3);
    EXPECT_EQ(read(kKeyA), words(kModuleA));
    EXPECT_TRUE(read(kKeyB).empty());
    TranslationStore::open(file_, kBuild)->add(kKeyB, kModuleB, {}, 1);
    EXPECT_EQ(read(kKeyA), words(kModuleA));
    EXPECT_EQ(read(kKeyB), words(kModuleB));
}

TEST_F(StoredTranslations, ADamagedModuleIsNotReturned) {
    write_both();
    std::fstream file(file_, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(static_cast<std::streamoff>(std::filesystem::file_size(file_)) - 2);
    file.put('\x5a');
    file.close();
    EXPECT_EQ(read(kKeyA), words(kModuleA));
    EXPECT_TRUE(read(kKeyB).empty());
}

TEST_F(StoredTranslations, AFileThatIsNotOursIsReplaced) {
    std::filesystem::create_directories(file_.parent_path());
    std::ofstream(file_, std::ios::binary) << std::string(100, 'x');
    EXPECT_TRUE(read(kKeyA).empty());
    write_both();
    EXPECT_EQ(read(kKeyB), words(kModuleB));
}

ShaderCompileKey some_key() {
    ShaderCompileKey key;
    key.stage = ShaderProgramStage::Fragment;
    std::vector<uint32_t> code(40);
    std::iota(code.begin(), code.end(), 0xbf800000u);
    key.code = std::make_shared<const std::vector<uint32_t>>(code);
    key.resources.resize(2);
    return key;
}

TEST(TranslationKey, EveryPartOfTheKeyIsInTheBytes) {
    const auto original = translation_key_bytes(some_key());
    EXPECT_EQ(original, translation_key_bytes(some_key()));
    const std::vector<std::function<void(ShaderCompileKey&)>> changes = {
        [](auto& key) { key.stage = ShaderProgramStage::Vertex; },
        [](auto& key) { key.vertex_wave64 = true; },
        [](auto& key) { key.pixel_inputs.controls[31] = 1; },
        [](auto& key) { key.system_inputs.barycentrics = PixelBarycentrics::PerPixelAndSample; },
        [](auto& key) { key.fragment_float_flags.fp16_overflow.saturate = true; },
        [](auto& key) { key.compute_dispatch_launch.dimensions[2] = 1; },
        [](auto& key) { key.compute_choices.set(CompilerChoice::MimgSoft, 0); },
        [](auto& key) { key.native_storage_format_support = 0x80000000u; },
        [](auto& key) { key.resources[1].beside_atomics = true; },
        [](auto& key) { key.resources[1].gather_lod.bias = -0.5f; },
        [](auto& key) { key.resources[0].selected_sbuffer_words[3] = 1; },
        [](auto& key) { key.resources[0].indirect_pointer_proof_fingerprint = uint64_t{1} << 63; },
        [](auto& key) { key.resources.emplace_back(); },
        [](auto& key) { key.chain_code = key.code; },
        [](auto& key) { std::swap(key.code, key.chain_code); },
        [](auto& key) {
            auto code = *key.code;
            code.back() ^= 0x100u;
            key.code = std::make_shared<const std::vector<uint32_t>>(code);
        },
    };
    std::vector<std::vector<uint8_t>> seen{original};
    for (size_t at = 0; at < changes.size(); ++at) {
        ShaderCompileKey key = some_key();
        changes[at](key);
        auto bytes = translation_key_bytes(key);
        EXPECT_FALSE(contains(seen, bytes)) << "change " << at;
        seen.push_back(std::move(bytes));
    }
}

// Another run decodes the same program at another address and in another order.
TEST(TranslationKey, WhatBelongsToOneRunIsNotInTheBytes) {
    ShaderCompileKey key = some_key();
    key.code_hash = 5;
    key.code_analysis_identity = 6;
    key.chain_analysis_identity = 7;
    key.cached_hash = 8;
    EXPECT_EQ(translation_key_bytes(key), translation_key_bytes(some_key()));
}

TEST(TranslationKey, ABoundedLoopIsNotKept) {
    ShaderCompileKey key = some_key();
    key.trip_bound.bound = 100;
    EXPECT_TRUE(translation_key_bytes(key).empty());
}

// Without a store, as in every test and tool, each request translates.
TEST(TranslationKey, NothingIsKeptUntilAFrontendOpensAStore) {
    int translated = 0;
    for (int i = 0; i < 2; ++i)
        EXPECT_EQ(stored_translation(some_key(), 0x1000,
                                     [&] {
                                         ++translated;
                                         return words(kModuleA);
                                     }),
                  words(kModuleA));
    EXPECT_EQ(translated, 2);
}

// A setting the translator reads and the store does not know would bring back a module that was
// made without it.
TEST(TranslationKey, EverySettingTheTranslatorReadsIsKnown) {
    std::set<std::string> known;
    for (const char* const name : settings_read_by_translations()) known.insert(name);
    const std::filesystem::path sources =
        std::filesystem::path(PROSPER_TEST_SOURCE_DIR) / "src" / "gpu" / "recompiler";
    const std::regex quoted("\"(PROSPER_[A-Z0-9_]+)\"");
    size_t found = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(sources)) {
        if (!entry.is_regular_file()) continue;
        std::ifstream in(entry.path(), std::ios::binary);
        for (std::string line; std::getline(in, line);) {
            if (line.find("\"PROSPER_") == std::string::npos) continue;
            for (std::sregex_iterator at(line.begin(), line.end(), quoted), end; at != end; ++at) {
                ++found;
                EXPECT_TRUE(known.contains((*at)[1].str())) << entry.path() << ": " << (*at)[1];
            }
        }
    }
    EXPECT_GE(found, 20u);
}

TEST(TranslationReports, ComeBackAsTheyWere) {
    const std::vector<TranslationReport> written{
        {.stage = RecompileDiagnosticStage::Fragment,
         .wave_size = 64,
         .reads = {{.pc = 300,
                    .file = PlaceholderFile::Vector,
                    .reg = 7,
                    .cause = MissingReadCause::LostWrite},
                   {.pc = 301}},
         .readfirst = {{.pc = 9, .dst = -1, .src = 255, .route = ReadfirstRoute::Wave}},
         .float_mode = {.available = true, .mode = 0xf0, .missing = "one,two"},
         .admits_placeholders = true,
         .fresh_mask = 3,
         .loop_carry = 400},
        {}};
    const auto bytes = translation_report_bytes(written);
    const auto read = translation_reports(bytes);
    ASSERT_EQ(read.size(), 2u);
    EXPECT_EQ(read[0].stage, written[0].stage);
    EXPECT_EQ(read[0].wave_size, 64u);
    EXPECT_EQ(read[0].reads, written[0].reads);
    EXPECT_EQ(read[0].readfirst, written[0].readfirst);
    EXPECT_TRUE(read[0].float_mode.available);
    EXPECT_EQ(read[0].float_mode.mode, 0xf0);
    EXPECT_EQ(read[0].float_mode.missing, "one,two");
    EXPECT_TRUE(read[0].admits_placeholders);
    EXPECT_EQ(read[0].fresh_mask, 3u);
    EXPECT_EQ(read[0].loop_carry, 400u);
    EXPECT_TRUE(read[1].reads.empty());
    EXPECT_TRUE(translation_reports(std::span(bytes).first(bytes.size() - 1)).empty());
    EXPECT_TRUE(translation_report_bytes({}).empty());
}

// Last, because the store stays open: what a run translates is not translated by a later launch,
// and what the translator said about it is said again.
TEST(TranslationProcess, KeepsAModuleAndWhatWasSaidAboutIt) {
    const auto directory = std::filesystem::path(::testing::TempDir()) / "prosper-translation-run";
    std::filesystem::remove_all(directory);
#ifdef _WIN32
    _putenv_s("LOCALAPPDATA", directory.string().c_str());
#else
    setenv("XDG_CACHE_HOME", directory.c_str(), 1);   // NOLINT(concurrency-mt-unsafe): one thread
#endif
    open_translation_store("TEST00001");
    // Nothing loads s60, which the translator reports: v_mov_b32 v0, s60
    const std::array<uint32_t, 2> reads_s60{0x7e00023cu, 0xbf810000u};
    int translated = 0;
    Module first;
    for (int i = 0; i < 2; ++i) {
        const MissingRegisterReadCapture heard;
        const auto module = stored_translation(some_key(), 0x1000, [&] {
            ++translated;
            return recompile_compute(reads_s60.data(), reads_s60.size(), nullptr,
                                     ComputeShaderConfig{});
        });
        ASSERT_EQ(heard.reads().size(), 1u) << i;
        EXPECT_EQ(heard.reads()[0].reg, 60);
        if (i == 0) first = module;
        EXPECT_FALSE(module.empty());
        EXPECT_EQ(module, first);
    }
    EXPECT_EQ(translated, 1);
}

}   // namespace
