// The keys some thread is making a value for outside a cache's lock.
//
// The shader cache used to compile under its own exclusive lock. The threads that prepare a batch of
// draws then compiled one after another, and every other lookup waited too: Onimusha's level load had
// one busy core for minutes.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <vector>

namespace prosper::gpu {

template <typename Key, typename Mutex>
class CompilesInFlight {
public:
    // One compile. It ends the entry itself when the compile throws.
    class Turn {
    public:
        Turn(CompilesInFlight& owner, Mutex& mutex, const Key& key)
            : owner_(owner), mutex_(mutex), key_(&key) {
            owner_.keys_.push_back(key_);
        }
        Turn(const Turn&) = delete;
        Turn& operator=(const Turn&) = delete;
        ~Turn() {
            if (!key_) return;
            const std::unique_lock lock(mutex_);
            finish();
        }
        // With the cache locked, before the key changes and in the same hold as the insertion.
        void finish() {
            std::erase(owner_.keys_, key_);
            key_ = nullptr;
            owner_.done_.notify_all();
        }

    private:
        CompilesInFlight& owner_;
        Mutex& mutex_;
        const Key* key_;
    };

    // Returns, with `lock` held again, once no other thread compiles an equal key. Look the key up
    // after this: the other thread may have stored it, or may not (too large, or it threw).
    void wait(std::unique_lock<Mutex>& lock, const Key& key) {
        done_.wait(lock, [&] {
            return std::ranges::none_of(keys_, [&](const Key* other) { return *other == key; });
        });
    }

private:
    std::condition_variable_any done_;
    std::vector<const Key*> keys_;   // each is on its compiling thread's stack
};

}   // namespace prosper::gpu
