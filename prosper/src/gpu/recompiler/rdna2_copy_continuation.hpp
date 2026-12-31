#pragma once

#include "gpu/recompiler/rdna2_launch_word_use.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <memory>

namespace prosper::gpu {
class SavedMaskCopyFrame;
// Shared classification; it grants no lineage or scalar-word authority.
std::unordered_set<uint32_t> fragment_mask_test_branches(const std::vector<Rdna2Inst>&,
                                                         std::span<const uint32_t> code,
                                                         bool wave32);

// Only the fragment entry which actually validates and applies a PC-relative
// dispatch may bind the original Bool-copy proof to its selected instruction stream.
// How a compile of a pixel program takes its branches.
enum class BranchRoute : uint8_t {
    Usual,
    NestedIfs,    // an execz branch inside another one's region is an if of its own
    Dispatcher,   // no structured body, even where the control flow has one
    MaskWords,    // as Dispatcher, and its masks give their dwords by ballot (mask_gives_words)
};

class SavedMaskCopyFragmentDispatchScope {
    friend std::vector<uint32_t> recompile_fragment_impl(
        const uint32_t*, size_t, const ShaderResourceTable*, const PixelSystemInputMapping*,
        uint32_t, const FragmentInterpolationLayout*, uint32_t, const RecompileDiagnosticContext&,
        FragmentFloatMode, FloatTransportConfig, FragmentFloatFlags, FragmentExportFormats,
        FragmentLaunchRsrc1, uint32_t, InterpolationWordUse::Lanes, BranchRoute,
        bool* structure_cannot_hold_a_mask);
    SpirvCompute& builder_;
    std::shared_ptr<SavedMaskCopyFrame> frame_, previous_;
    SavedMaskCopyFragmentDispatchScope(SpirvCompute&, RegState&, const std::vector<Rdna2Inst>&,
                                       const uint32_t*, size_t, uint32_t);
    ~SavedMaskCopyFragmentDispatchScope();
    SavedMaskCopyFragmentDispatchScope(const SavedMaskCopyFragmentDispatchScope&) = delete;
    SavedMaskCopyFragmentDispatchScope&
    operator=(const SavedMaskCopyFragmentDispatchScope&) = delete;
};

// Only the actual body selector can manufacture this scoped lineage. Original full-program
// initialization remains public; a caller-supplied slice cannot manufacture a continuation.
class SavedMaskCopyBodyScope {
    friend bool emit_body(SpirvCompute&, RegState&, const std::vector<Rdna2Inst>&,
                          const std::unordered_set<uint32_t>&, const ShaderResourceTable*, bool,
                          bool, const std::function<bool(RegState&, const Rdna2Inst&)>&,
                          const uint32_t*, size_t, const std::unordered_set<uint32_t>*, bool,
                          uint32_t, bool, bool);

    SpirvCompute& builder_;
    RegState& state_;
    const std::vector<Rdna2Inst>& instructions_;
    const uint32_t* code_;
    size_t dwords_;
    std::shared_ptr<SavedMaskCopyFrame> frame_, previous_;

    SavedMaskCopyBodyScope(SpirvCompute&, RegState&, const std::vector<Rdna2Inst>&, const uint32_t*,
                           size_t, uint32_t);
    ~SavedMaskCopyBodyScope();
    SavedMaskCopyBodyScope(const SavedMaskCopyBodyScope&) = delete;
    SavedMaskCopyBodyScope& operator=(const SavedMaskCopyBodyScope&) = delete;
    SavedMaskCopyBodyScope(SavedMaskCopyBodyScope&&) = delete;
    SavedMaskCopyBodyScope& operator=(SavedMaskCopyBodyScope&&) = delete;

    bool emit_counted_postlude(uint32_t exit_pc, const std::unordered_set<uint32_t>& safe,
                               const ShaderResourceTable*, bool allow_exec_update, bool allow_smem,
                               const std::function<bool(RegState&, const Rdna2Inst&)>&);

    bool emit_barrier_phase(size_t begin, size_t end, const std::unordered_set<uint32_t>& safe,
                            const ShaderResourceTable*, bool allow_exec_update, bool allow_smem,
                            const std::function<bool(RegState&, const Rdna2Inst&)>&,
                            uint32_t initial_active, bool synchronize_lds_fminmax,
                            NativeBarrierHalfProof* barrier_halves);
};

// A one-shot initializer permit, never a reusable mask or participation fact.
bool consume_saved_mask_copy_continuation(SpirvCompute&, const std::vector<Rdna2Inst>&,
                                          const uint32_t*, size_t, uint32_t, const RegState*);
void revoke_saved_mask_copy_proof(SpirvCompute&);
} // namespace prosper::gpu
