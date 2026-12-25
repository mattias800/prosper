// A refusal for a missing table entry says why the front end published none.
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/resources/descriptor_decline.hpp"
#include "gpu/diagnostics/dropped_image_descriptor.hpp"
#include "gpu/execute/gpu_execute.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

using namespace prosper::gpu;

namespace {
// Little Nightmares 2: a container record that the guest wrote over a descriptor table.
constexpr std::array<uint32_t, 8> kRecycled = {0x00000b7bu, 0x000026d7u, 0x30ed66e2u, 0u,
                                               0x078802d0u, 0x00000050u, 0xffffffffu, 0x000026e2u};
}   // namespace

TEST(DescriptorDecline, NamesTheReasonAndTheWords) {
    note_descriptor_decline(0x5009010000, 40, kRecycled, "bad-image-type");
    EXPECT_EQ(descriptor_decline_text(0x5009010000, 40),
              " (front end: bad-image-type, words 00000b7b 000026d7 30ed66e2 00000000 078802d0 "
              "00000050 ffffffff 000026e2)");
}

TEST(DescriptorDecline, UnknownWordsPrintNone) {
    note_descriptor_decline(0x5009010000, 41, {}, "words-unknown");
    EXPECT_EQ(descriptor_decline_text(0x5009010000, 41), " (front end: words-unknown)");
}

TEST(DescriptorDecline, AnotherUseHasNoRecord) {
    note_descriptor_decline(0x1000, 1, {}, "words-unknown");
    const std::string none = " (front end: no record of this use)";
    EXPECT_EQ(descriptor_decline_text(0x1000, 2), none);
    EXPECT_EQ(descriptor_decline_text(0x2000, 1), none);
    EXPECT_EQ(descriptor_decline_text(0, 1), none);
    note_descriptor_decline(0x3000, 1, {}, nullptr);
    EXPECT_EQ(descriptor_decline_text(0x3000, 1), none);
}

TEST(DescriptorDecline, TheLastReasonOfAUseWins) {
    note_descriptor_decline(0x4000, 9, kRecycled, "bad-image-type");
    note_descriptor_decline(0x4000, 9, {}, "words-unknown");
    EXPECT_EQ(descriptor_decline_text(0x4000, 9), " (front end: words-unknown)");
}

// The printed line is capped per process. The refusal must still get its reason after the cap.
TEST(DescriptorDecline, ADroppedImageKeepsItsReasonAfterThePrintCap) {
    bool printed = true;
    uint32_t pc = 0;
    for (; pc <= kDroppedImageDescriptorMaxReports; ++pc)
        printed = note_dropped_image_descriptor(0x500f0f0000, pc, 24, kRecycled, "bad-image-type");
    ASSERT_FALSE(printed);
    EXPECT_NE(descriptor_decline_text(0x500f0f0000, pc - 1).find("bad-image-type, words 00000b7b"),
              std::string::npos);
}

TEST(DescriptorDecline, BufferReasonNamesBaseAndSize) {
    DecodedBufferDescriptor d{};
    EXPECT_STREQ(buffer_decline_reason(d), "buffer-base-zero");
    d.base = 0x10000;
    EXPECT_STREQ(buffer_decline_reason(d), "buffer-base-below-low-pointer-guard");
    d.base = 0x10001;
    EXPECT_STREQ(buffer_decline_reason(d), "buffer-empty");
    d.size_bytes = 0x10000001;
    EXPECT_STREQ(buffer_decline_reason(d), "buffer-larger-than-256MiB");
    d.size_bytes = 0x10000000;
    EXPECT_EQ(buffer_decline_reason(d), nullptr);
}

// The fold follows a V# back to the pointer it was loaded through. The Blood of Dawnwalker and
// Blasphemous 2 both launch programs whose table pointer is null.
namespace {
std::string table_buffer_decline(const std::vector<uint32_t>& code, uint64_t table) {
    const std::array<uint32_t, 4> user_data = {static_cast<uint32_t>(table),
                                               static_cast<uint32_t>(table >> 32), 0, 0};
    std::vector<SrtUse> uses;
    resolve_dynamic_fetch(code.data(), code.size(), user_data.data(), user_data.size(), 0, &uses);
    return descriptor_decline_text(reinterpret_cast<uintptr_t>(code.data()), 2);
}
// s_load_dwordx4 s[4:7], s[0:1], 0; s_buffer_load_dword s8, s[4:7], 0
std::vector<uint32_t> table_buffer_load() {
    return {0xf4080100u, 0xfa000000u, 0xf4200202u, 0xfa000000u, 0xbf810000u};
}
}   // namespace

TEST(DescriptorDecline, NamesANullTablePointer) {
    const auto code = table_buffer_load();
    EXPECT_EQ(table_buffer_decline(code, 0), " (front end: loaded-through-null-pointer)");
}

TEST(DescriptorDecline, NamesATableThatIsNotMapped) {
    const auto code = table_buffer_load();
    EXPECT_EQ(table_buffer_decline(code, 0x10000), " (front end: loaded-from-unmapped-memory)");
}

TEST(DescriptorDecline, ATableLoadedThroughANullPointerKeepsThatCause) {
    LostLoadCauses lost;
    lost.lost(0, 2, lost.load_cause(0, true, true, 0));
    EXPECT_STREQ(lost.load_cause(0, false, true, 0), "loaded-through-null-pointer");
    lost.clear(0);
    lost.clear(1);
    EXPECT_STREQ(lost.load_cause(0, false, true, 0), "words-unknown");
    EXPECT_STREQ(lost.load_cause(2, true, false, 8), "loaded-at-unknown-offset");
}

TEST(DescriptorDecline, ALinkedProgramIsFiledUnderTheAddressTheCompilerAsksWith) {
    constexpr uint64_t kHostCopy = 0x7f0000001000, kGuest = 0x500000100;
    {
        const DescriptorDeclineAlias alias(kHostCopy, kGuest);
        EXPECT_EQ(descriptor_program_name(kHostCopy), kGuest);
        EXPECT_EQ(descriptor_program_name(0x1234), 0x1234u) << "another program keeps its name";
        note_descriptor_decline(kHostCopy, 67, {}, "words-unknown");
    }
    EXPECT_EQ(descriptor_program_name(kHostCopy), kHostCopy) << "the alias ends with its scope";
    EXPECT_EQ(descriptor_decline_text(kGuest, 67), " (front end: words-unknown)");
}
