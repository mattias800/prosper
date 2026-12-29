#pragma once

namespace prosper::gpu {
// While one exists, recompile_fragment leaves out its attempt that reads mask words by ballot. For the
// tests of what the other attempts refuse; the attempt itself is held against a 64-lane wave in
// test_fragment_parked_masks, test_fragment_empty_vcc_words and test_fragment_mask_branches.
class FragmentMaskWordsOff {
public:
    FragmentMaskWordsOff() noexcept;
    ~FragmentMaskWordsOff();
    FragmentMaskWordsOff(const FragmentMaskWordsOff&) = delete;
    FragmentMaskWordsOff& operator=(const FragmentMaskWordsOff&) = delete;
};
}   // namespace prosper::gpu
