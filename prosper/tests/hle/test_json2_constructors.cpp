// The constructors of sce::Json::Value write into storage that held something else before. One that
// is missing leaves that residue behind as a live value, so each starts from filled storage here.
#include "hle/dispatch/dispatch.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>

using namespace prosper;

namespace {
constexpr uint32_t kNull = 0, kBoolean = 1, kInteger = 2, kUnsigned = 3, kReal = 4, kString = 5,
                   kArray = 6, kObject = 7;

struct JsonValue {
    void* parent;
    void* root_parameter;
    uint64_t payload;
    uint8_t reserved[4];
    uint32_t type;
};

uint64_t at(const void* p) {
    return reinterpret_cast<uintptr_t>(p);
}

class JsonConstructors : public testing::Test {
protected:
    void SetUp() override {
        register_builtin_hle();
        std::memset(static_cast<void*>(&value), 0xa5, sizeof value);
    }
    void construct(const char* nid, uint64_t argument) {
        const HleFn fn = Hle::lookup(nid);
        ASSERT_NE(fn, nullptr) << nid;
        EXPECT_EQ(fn(at(&value), argument, 0, 0, 0, 0), at(&value)) << nid;
    }
    uint64_t count(const JsonValue& of) {
        return Hle::lookup("RBw+4NukeGQ")(at(&of), 0, 0, 0, 0, 0);
    }
    void destroy(JsonValue& of) { Hle::lookup("WTtYf+cNnXI")(at(&of), 0, 0, 0, 0, 0); }
    JsonValue value;
};
}   // namespace

TEST_F(JsonConstructors, AValueOfEachTypeStartsEmpty) {
    for (const char* nid : {"CbrT3dwDILo", "PWm9MyJJVqU"})
        for (const uint32_t type :
             {kNull, kBoolean, kInteger, kUnsigned, kReal, kString, kArray, kObject}) {
            std::memset(static_cast<void*>(&value), 0xa5, sizeof value);
            construct(nid, type);
            EXPECT_EQ(value.type, type);
            EXPECT_EQ(value.parent, nullptr);
            if (type < kString) EXPECT_EQ(value.payload, 0u);
            if (type >= kArray) EXPECT_EQ(count(value), 0u);
            destroy(value);
        }
}

TEST_F(JsonConstructors, AScalarKeepsItsValue) {
    construct("UeuWT+yNdCQ",
              0xffffff00u);   // a bool is one byte; the rest of the register is residue
    EXPECT_EQ(value.type, kBoolean);
    EXPECT_EQ(value.payload & 0xffu, 0u);
    construct("0lLK8+kDqmE", static_cast<uint64_t>(-7));
    EXPECT_EQ(value.type, kInteger);
    EXPECT_EQ(static_cast<int64_t>(value.payload), -7);
    construct("x4AUdbhpRB0", 7);
    EXPECT_EQ(value.type, kUnsigned);
    EXPECT_EQ(value.payload, 7u);
}

TEST_F(JsonConstructors, ACopyOwnsItsOwnContents) {
    JsonValue parsed{};
    const char* text = "{\"list\":[1,2,3]}";
    ASSERT_EQ(Hle::lookup("S5JxQnoGF3E")(at(&parsed), at(text), std::strlen(text), 0, 0, 0), 0u);
    construct("fSb2oQTNrgA", at(&parsed));
    destroy(parsed);
    EXPECT_EQ(value.type, kObject);
    EXPECT_EQ(count(value), 1u);
    destroy(value);
}

TEST_F(JsonConstructors, AnArrayIsCopiedIntoTheValue) {
    JsonValue parsed{};
    const char* text = "[1,2,3]";
    ASSERT_EQ(Hle::lookup("S5JxQnoGF3E")(at(&parsed), at(text), std::strlen(text), 0, 0, 0), 0u);
    const uint64_t array = Hle::lookup("ONT8As5R1ug")(at(&parsed), 0, 0, 0, 0, 0);
    construct("iZeYfOxtMRg", array);
    EXPECT_EQ(count(parsed), 3u) << "the source keeps its elements";
    destroy(parsed);
    EXPECT_EQ(value.type, kArray);
    EXPECT_EQ(count(value), 3u);
    destroy(value);
}
