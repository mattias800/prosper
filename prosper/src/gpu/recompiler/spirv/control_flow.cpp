// Generated move, not new code: `SpirvCompute`'s method bodies, lifted out of
// gpu/recompiler/rdna2_to_spirv_internal.hpp. outline_methods.py checked each body byte for byte.

#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

namespace prosper::gpu {

uint32_t SpirvCompute::emit_phi2(uint32_t type, uint32_t v0, uint32_t l0, size_t& patch_off) {
        uint32_t r = id();
        put(code, Op_Phi, {type, r, v0, l0, 0u, 0u});
        // The trailing {v1, l1} placeholders. Counted from the end of the local variables, as
        // function_var() may add one before the phi is patched and moves all code after it.
        patch_off = code.size() - 2 - function_var_insert;
        propagate_fragment_wave_vote(r, v0);
        fragment_wave_vote_phi_patch_results[patch_off] = r;
        return r;
    }

void SpirvCompute::patch_phi(size_t patch_off, uint32_t v1, uint32_t l1) {
    code[function_var_insert + patch_off] = v1;
    code[function_var_insert + patch_off + 1] = l1;
    const auto result = fragment_wave_vote_phi_patch_results.find(patch_off);
    if (result != fragment_wave_vote_phi_patch_results.end())
        propagate_fragment_wave_vote(result->second, v1);
    }

void SpirvCompute::emit_switch(uint32_t selector, uint32_t fallback,
                     const std::vector<std::pair<uint32_t, uint32_t>>& cases) {
        std::vector<uint32_t> operands{selector, fallback};
        for (const auto& c : cases) { operands.push_back(c.first); operands.push_back(c.second); }
        write_merge();
        putv(code, Op_Switch, operands);
    }

uint32_t SpirvCompute::logical_not(uint32_t value) {
        uint32_t result = id();
        put(code, Op_LogicalNot, {t_bool, result, value});
        propagate_fragment_wave_vote(result, value);
        return result;
    }

    uint32_t SpirvCompute::mask_high_half(uint32_t mask) {
        const uint32_t half = id();
        put(code, Op_CopyObject, {t_bool, half, mask});
        mask_high_halves.emplace(half, mask);
        return half;
    }

void SpirvCompute::discard_unless(uint32_t alive) {
        uint32_t killL = id(), mergeL = id();
        put(code, Op_SelectionMerge, {mergeL, 0});
        put(code, Op_BranchConditional, {alive, mergeL, killL});
        emit_label(killL); put(code, Op_Kill, {});
        emit_label(mergeL);
        lanes_discarded = true;
    }

uint32_t SpirvCompute::emit_phi_2way(uint32_t type, uint32_t va, uint32_t la, uint32_t vb, uint32_t lb) {
        uint32_t r = id();
        put(code, Op_Phi, {type, r, va, la, vb, lb});
        propagate_fragment_wave_vote(r, va, vb);
        return r;
    }

void SpirvCompute::device_uniform_release_barrier() {
        put(code, Op_MemoryBarrier,
            {uconst(Scope_Device), uconst(MemSem_UniformRelease)});
    }

void SpirvCompute::barrier() {
        if (ngg_private_lds) return; // exact one-lane wrapper has no peer requiring synchronization
        if (part_wave_guard) {
            // The group is one subgroup, whose lanes past the group have ended.
            put(code, Op_ControlBarrier,
                {uconst(Scope_Subgroup), uconst(Scope_Workgroup), uconst(MemSem_WGAcqRel)});
            return;
        }
        uses_barrier = true;
        put(code, Op_ControlBarrier, {uconst(Scope_Workgroup), uconst(Scope_Workgroup), uconst(MemSem_WGAcqRel)});
    }

    void SpirvCompute::guest_barrier() {
        if (ngg_private_lds) return;
        if (part_wave_guard) {
            put(code, Op_ControlBarrier,
                {uconst(Scope_Subgroup), uconst(Scope_Workgroup), uconst(MemSem_AllAcqRel)});
            return;
        }
        uses_barrier = true;
        put(code, Op_ControlBarrier,
            {uconst(Scope_Workgroup), uconst(Scope_Workgroup), uconst(MemSem_AllAcqRel)});
    }

uint32_t SpirvCompute::land(uint32_t a, uint32_t b_) {
        uint32_t r = id();
        put(code, Op_LogicalAnd, {t_bool, r, a, b_});
        propagate_fragment_wave_vote(r, a, b_);
        return r;
    }

uint32_t SpirvCompute::lor(uint32_t a, uint32_t b_) {
        const auto absorbed = [&](uint32_t zero, uint32_t range) {
            const auto equal = guest_f32_zero_equal_words.find(zero);
            const auto magnitude = guest_f32_abs_normal_le_words.find(range);
            return equal != guest_f32_zero_equal_words.end() &&
                   magnitude != guest_f32_abs_normal_le_words.end() &&
                   equal->second == magnitude->second;
        };
        // Ordered guest EQ(U,+/-0) implies ABS(U)<=K for every positive NORMAL K, including
        // flushed subnormals. EQ alone is NOT an integer-zero test. Only explicit unmasked guest
        // comparison facts permit this absorption; no arbitrary FP cone acquires uniformity.
        if (absorbed(a, b_)) return b_;
        if (absorbed(b_, a)) return a;
        uint32_t r = id();
        put(code, Op_LogicalOr, {t_bool, r, a, b_});
        propagate_fragment_wave_vote(r, a, b_);
        return r;
    }

std::vector<uint32_t> SpirvCompute::finish() {
        if (invalid_cbuf_array_access) return {};
        if (!settle_lost_scalar_words(*this)) return {};
        if (invocation_guard_merge) {
            emit_branch(invocation_guard_merge);
            emit_label(invocation_guard_merge);
        }
        put(code, Op_Return, {}); put(code, Op_FunctionEnd, {});
        // EntryPoint is emitted here (not in begin_*) so lazily-declared Input/Output varyings — added
        // to `iface` as v_interp / EXP PARAM are encountered — appear in the interface list (SPIR-V 1.3).
        { std::vector<uint32_t> o{exec_model, f_main}; pstr(o, "main");
          for (uint32_t v : iface) o.push_back(v); putv(entry, Op_EntryPoint, o); }
        if (is_compute && compute_min_subgroup_size) {
            char marker[64];
            std::snprintf(marker, sizeof marker, "Prosper.ComputeSubgroupMin=%u",
                          compute_min_subgroup_size);
            std::vector<uint32_t> words;
            pstr(words, marker);
            putv(debug, Op_ModuleProcessed, words);
        }
        if (is_compute && wave64_exchange_dispatcher) {
            std::vector<uint32_t> words;
            pstr(words, "Prosper.ComputeWave64Exchange=1");
            putv(debug, Op_ModuleProcessed, words);
        }
        if (is_fragment && fragment_required_subgroup_size) {
            char marker[64];
            std::snprintf(marker, sizeof marker, "Prosper.FragmentSubgroupSize=%u",
                          fragment_required_subgroup_size);
            std::vector<uint32_t> words;
            pstr(words, marker);
            putv(debug, Op_ModuleProcessed, words);
            // A SEPARATE marker, not a wider one: a module cached or captured before #2147
            // carries the size and not this, and a reader must be able to tell 'reasons
            // unknown' from 'reasons none'. Absent and zero are the same number and opposite
            // facts -- a zero would assert that nothing required a width this module demands.
            std::snprintf(marker, sizeof marker, "Prosper.FragmentSubgroupWhy=%u",
                          fragment_wave_reasons);
            words.clear();
            pstr(words, marker);
            putv(debug, Op_ModuleProcessed, words);
            for (const uint32_t vote : fragment_exec_skip_votes) {
                std::snprintf(marker, sizeof marker, "Prosper.FragmentExecSkipVote=%u", vote);
                words.clear();
                pstr(words, marker);
                putv(debug, Op_ModuleProcessed, words);
            }
        }
        for (const auto& [binding, semantic] : cbuf_zero_pad_candidates) {
            if (cbuf_ordinary_accesses.count(binding)) continue;
            char marker[96];
            const char* token = semantic == StorageBufferTailSemantic::Uint16    ? "u16"
                                : semantic == StorageBufferTailSemantic::Float16 ? "f16"
                                : semantic == StorageBufferTailSemantic::Uint8   ? "u8"
                                                                                 : nullptr;
            if (!token) continue;
            std::snprintf(marker, sizeof marker, "Prosper.StorageBufferZeroPad=%u,%u,%u,4,%s",
                          desc_set, binding, storage_buffer_tail_record_bytes(semantic), token);
            std::vector<uint32_t> words;
            pstr(words, marker);
            putv(debug, Op_ModuleProcessed, words);
        }
        if (refuse_zero_id_operand()) return {};
        realize_float_mode();
        std::vector<uint32_t> m{0x07230203u, 0x00010300u, 0u, next_id, 0u};
        for (auto* s : {&caps, &exts, &extimp, &mem, &entry, &exec, &debug, &deco, &types, &code})
            m.insert(m.end(), s->begin(), s->end());
        return m;
    }

}  // namespace prosper::gpu
