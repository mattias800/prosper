#pragma once
// Which bits of a launch VGPR a program can read before replacing it (#5518).
//
// ANCILLARY packs several fields into one word and this backend binds only some of them. Whether
// that matters is a question about the program: one that extracts only bound bits observes exactly
// the word hardware loads, one that reads anything else does not.
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace prosper::gpu {

// The union of the bits every possible read of the entry value of `vgpr` observes. Conservative:
// a constant V_BFE_U32, V_AND_B32 or V_LSHRREV_B32 names its bits, every other read is all 32, and
// a write replaces the word only where it is complete for every launched lane. Control flow the
// decoded branches do not describe answers all 32.
uint32_t launch_word_bits_read(const std::vector<Rdna2Inst>& instructions, uint32_t vgpr,
                               uint32_t wave_size);

// The same question for an I/J word in a native pixel module, where VINTRP is no reader: the backend
// interpolates the attribute itself.
class InterpolationWordUse {
public:
    explicit InterpolationWordUse(const std::vector<Rdna2Inst>& instructions);
    ~InterpolationWordUse();
    InterpolationWordUse(const InterpolationWordUse&) = delete;
    InterpolationWordUse& operator=(const InterpolationWordUse&) = delete;
    // Observed: some lane can read the word. Kept: an instruction names the register while some
    // lane outside EXEC may still hold the word. The emitter selects between a new value and the
    // old one for such lanes, so a program can need the word to compile although nothing reads it.
    enum Lanes : uint8_t { Observed, Kept };
    // Whether an instruction other than VINTRP reads the entry value of `vgpr`.
    // False also when the program can read what V_INTERP_P1 left in `vgpr`: native lowering emits
    // nothing for P1, so a bound entry value would stand there for the guest's partial result.
    bool reads_entry_word(uint32_t vgpr, Lanes lanes = Observed) const;
    // The pc of a V_INTERP_P1/P2 whose I/J source register can hold a word the program wrote, or
    // null. The backend interpolates at the launch position, so the changed weights are not used.
    std::optional<uint32_t> altered_interpolation() const;
    struct Flow;

private:
    std::unique_ptr<Flow> flow_;
};

}   // namespace prosper::gpu
