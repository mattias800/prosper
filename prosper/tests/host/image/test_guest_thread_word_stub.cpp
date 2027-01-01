// The import stub that answers "which thread am I" from the thread's own control block. A guest spin
// lock asks for the thread id while it holds its lock byte, so the answer must not cost a host call.
#include "hle/dispatch/dispatch.hpp"
#include "host/image/guest_fs_swap_stub.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <thread>

namespace {

using prosper::GuestThreadWord;

int g_calls = 0;
uint64_t g_fs_in_handler = 0;

uint64_t read_fs() {
    uint64_t fs = 0;
    __asm__ volatile("rdfsbase %0" : "=r"(fs));
    return fs;
}

extern "C" uint64_t thread_word_test_handler() {
    ++g_calls;
    g_fs_in_handler = read_fs();
    return 0x1122334455667788ull;
}

struct Answer {
    uint64_t value;
    uint64_t fs_after;
};

// Call `stub` with %fs = `fs`, as guest code does. No host TLS is touched until %fs is back.
__attribute__((noinline, optimize("no-stack-protector"))) Answer call_with_fs(const void* stub,
                                                                              uint64_t fs) {
    Answer answer{};
    __asm__ volatile("rdfsbase %%rbx\n"
                     "wrfsbase %[fs]\n"
                     "movq %%rsp, %%r12\n"
                     "andq $-16, %%rsp\n"
                     "callq *%[stub]\n"
                     "movq %%r12, %%rsp\n"
                     "rdfsbase %%rcx\n"
                     "wrfsbase %%rbx\n"
                     : "=a"(answer.value), "=c"(answer.fs_after)
                     : [fs] "D"(fs), [stub] "S"(stub)
                     : "rbx", "r12", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    return answer;
}

class GuestThreadWordStub : public ::testing::Test {
protected:
    void SetUp() override {
        if ((getauxval(AT_HWCAP2) & 2u) == 0) GTEST_SKIP() << "no user-mode FSGSBASE";
        code_ = static_cast<uint8_t*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        ASSERT_NE(code_, MAP_FAILED);
        g_calls = 0;
        const auto fn = reinterpret_cast<uint64_t>(&thread_word_test_handler);
        EXPECT_EQ(prosper::emit_guest_thread_word_stub(code_, GuestThreadWord::kThreadId, fn),
                  prosper::kGuestThreadWordStubBytes);
    }
    void TearDown() override {
        if (code_ && code_ != MAP_FAILED) munmap(code_, 4096);
    }
    uint64_t block(uint32_t magic, uint64_t word) {
        const uint64_t host_fs = read_fs();
        std::memcpy(tcb_ + prosper::kGuestTcbHostFsOffset, &host_fs, 8);
        std::memcpy(tcb_ + prosper::kGuestTcbMagicOffset, &magic, 4);
        std::memcpy(tcb_ + prosper::guest_thread_word_offset(GuestThreadWord::kThreadId), &word, 8);
        return reinterpret_cast<uint64_t>(tcb_);
    }
    uint8_t* code_ = nullptr;
    alignas(64) uint8_t tcb_[prosper::kGuestTcbSize]{};
};

TEST_F(GuestThreadWordStub, APublishedWordIsReturnedWithoutTheHandler) {
    const uint64_t fs = block(prosper::kGuestTcbMagic, 42);
    const Answer answer = call_with_fs(code_, fs);
    EXPECT_EQ(answer.value, 42u);
    EXPECT_EQ(answer.fs_after, fs);
    EXPECT_EQ(g_calls, 0);
}

TEST_F(GuestThreadWordStub, AnUnpublishedWordCallsTheHandlerOnTheHostBlock) {
    const uint64_t fs = block(prosper::kGuestTcbMagic, 0);
    const Answer answer = call_with_fs(code_, fs);
    EXPECT_EQ(answer.value, 0x1122334455667788ull);
    EXPECT_EQ(answer.fs_after, fs);
    EXPECT_EQ(g_calls, 1);
    EXPECT_EQ(g_fs_in_handler, read_fs());
}

TEST_F(GuestThreadWordStub, AForeignBlockNeverAnswers) {
    // A host thread: whatever its block holds at the word's place is not an answer.
    const uint64_t host_fs = read_fs();
    const Answer answer = call_with_fs(code_, host_fs);
    EXPECT_EQ(answer.value, 0x1122334455667788ull);
    EXPECT_EQ(g_calls, 1);
}

TEST(GuestThreadWord, TheHandlersPublishTheirAnswersForTheirOwnThread) {
    prosper::register_builtin_hle();
    prosper::guest_tls_set_templates(nullptr, 0);
    if (!prosper::guest_tls_enabled() || (getauxval(AT_HWCAP2) & 2u) == 0)
        GTEST_SKIP() << "guest TLS is off";
    using Fn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    struct Case {
        const char* name;
        GuestThreadWord word;
    };
    for (const Case& c : {Case{"scePthreadGetthreadid", GuestThreadWord::kThreadId},
                          Case{"pthread_getthreadid_np", GuestThreadWord::kThreadId},
                          Case{"scePthreadSelf", GuestThreadWord::kSelf},
                          Case{"pthread_self", GuestThreadWord::kSelf}}) {
        const std::string nid = prosper::nid_hash(c.name);
        EXPECT_EQ(prosper::Hle::thread_word_of(nid), c.word) << c.name;
        const auto fn = reinterpret_cast<Fn>(prosper::Hle::lookup(nid));
        ASSERT_NE(fn, nullptr) << c.name;
        uint64_t answers[2] = {}, words[2] = {};
        for (int i = 0; i < 2; ++i) {
            std::thread([&, i] {
                const uint64_t host_fs = read_fs();
                const uint64_t tp = prosper::guest_tls_activate_thread();
                __asm__ volatile("wrfsbase %0" : : "r"(host_fs));
                answers[i] = fn(0, 0, 0, 0, 0, 0);
                std::memcpy(&words[i],
                            reinterpret_cast<const uint8_t*>(tp) +
                                prosper::guest_thread_word_offset(c.word),
                            8);
            }).join();
            EXPECT_NE(answers[i], 0u) << c.name;
            EXPECT_EQ(words[i], answers[i]) << c.name;
        }
        if (c.word == GuestThreadWord::kThreadId) EXPECT_NE(answers[0], answers[1]) << c.name;
    }
}

}   // namespace
