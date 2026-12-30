// A dump may carry its own code where an import stub was. The loader puts the jump back, so that the
// call reaches prosper.
#include "self/module.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

using namespace prosper;
namespace {

constexpr uint64_t kBase = 0x800000000ull, kPlt = 0x100, kSlots = 0x800;
constexpr uint32_t kImports = 8;

struct Fixture {
    Module module;
    LoadedImage image;
    std::vector<uint8_t> original;
    uint8_t* entry(uint32_t i) { return image.mem.data() + kPlt + size_t{16} * i; }
};

// `spacing` bytes from one stub to the next: jmp [rip + slot]; push i; jmp plt0.
Fixture fixture(uint64_t spacing = 16) {
    Fixture f;
    f.image.base = kBase;
    f.image.max_vaddr = 0x1000;
    f.image.mem.assign(0x1000, 0);
    for (uint32_t i = 0; i < kImports; ++i) {
        f.module.relocs.push_back(
            {.offset = kSlots + uint64_t{8} * i, .type = R_X86_64_JUMP_SLOT, .sym = i});
        f.image.import_addr[i] = 0x900000000ull + uint64_t{0x20} * i;
        uint8_t* stub = f.image.mem.data() + kPlt + size_t{spacing} * i;
        const auto distance = static_cast<int32_t>(kSlots + uint64_t{8} * i) -
                              static_cast<int32_t>(kPlt + uint64_t{spacing} * i + 6);
        stub[0] = 0xff, stub[1] = 0x25;
        std::memcpy(stub + 2, &distance, 4);
        stub[6] = 0x68;
        std::memcpy(stub + 7, &i, 4);
        stub[11] = 0xe9;
    }
    f.original = f.image.mem;
    return f;
}
constexpr uint8_t kReturnZero[] = {0xb8, 0, 0, 0, 0, 0xc3};   // mov eax, 0; ret

TEST(PatchedImportStubs, TheJumpThroughTheSlotIsPutBack) {
    Fixture f = fixture();
    std::memcpy(f.entry(3), kReturnZero, sizeof kReturnZero);
    std::memcpy(f.entry(7), kReturnZero, sizeof kReturnZero);
    EXPECT_EQ(apply_relocations(f.module, f.image), kImports);
    for (uint32_t i = 0; i < kImports; ++i) {
        SCOPED_TRACE(i);
        EXPECT_EQ(std::memcmp(f.entry(i), f.original.data() + kPlt + size_t{16} * i, 6), 0);
        uint64_t target = 0;
        std::memcpy(&target, f.image.mem.data() + kSlots + size_t{8} * i, 8);
        EXPECT_EQ(target, 0x900000000ull + 0x20ull * i);
    }
}

// Without entries of the known shape there is no telling where a stub starts.
TEST(PatchedImportStubs, AnUnknownLayoutIsLeftAlone) {
    Fixture wide = fixture(32);
    Fixture few = fixture();
    for (uint32_t i = 0; i < 5; ++i) std::memcpy(few.entry(i), kReturnZero, sizeof kReturnZero);
    for (Fixture* f : {&wide, &few}) {
        const std::vector<uint8_t> before = f->image.mem;
        apply_relocations(f->module, f->image);
        EXPECT_EQ(std::memcmp(f->image.mem.data(), before.data(), kSlots), 0);
    }
}

}   // namespace
