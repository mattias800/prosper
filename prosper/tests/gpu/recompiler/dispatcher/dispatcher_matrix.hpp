// dispatcher_matrix.hpp -- small streams that take the CFG dispatcher through every service kind,
// terminator and common phase, for each wave size and for the portable and native variants.
//
// The recorded shader corpus observes the dispatcher route least: 11 of the 21 service kinds never
// occur in it. These streams exist so that a change to the dispatcher can be compared module by
// module against another build (see test_dispatcher_module_digests.cpp). They pin emission, not
// guest results; the services' value oracles are the test_compute_dpp_* / test_*_execution tests.
#pragma once

#include "fixtures/compute_quad_or.hpp"
#include "gpu/recompiler/compute_dispatch_launch.hpp"
#include "gpu/recompiler/ir/cfg/service_census.hpp"
#include "gpu/recompiler/ir/cfg_service_witnesses.hpp"
#include "gpu/recompiler/rdna2_cfg_branch_helpers.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_recompile_shared.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace prosper::test::dispatcher {
using gpu::ir::cfg::ServiceKind;
using Words = std::vector<uint32_t>;

struct Body {
    const char* name;
    ServiceKind target;   // Count: a control-flow body, no service of its own
    Words code;
};

// Each body may read v0..v7 (seeded per lane), s8..s11 (masks written by the prologue), M0 and VCC.
inline std::vector<Body> bodies() {
    using K = ServiceKind;
    return {
        {"MbcntVcc", K::Mbcnt, {0xd7650004u, 0x0001006au, 0xd7660004u, 0x0002086bu}},
        {"MbcntExec", K::Mbcnt, {0xd7650004u, 0x0001007eu, 0xd7660004u, 0x0002087fu}},
        {"MbcntSaved", K::Mbcnt, {0xd7650004u, 0x00010008u, 0xd7660004u, 0x00020809u}},
        {"AppendGds", K::Append, {0xd8fa0008u, 0x03000000u, 0xd8f60008u, 0x04000000u}},
        {"AppendLds", K::Append, {0xd8f80008u, 0x03000000u, 0xd8f40008u, 0x04000000u}},
        {"AppendBoth", K::Append, {0xd8fa0008u, 0x03000000u, 0xd8f80008u, 0x04000000u}},
        {"LdsStoreFmin",
         K::LdsStore,
         {0xd8340000u, 0x00000100u, 0xd8480000u, 0x00000200u, 0xd84c0000u, 0x00000200u}},
        {"LdsStoreWide",
         K::LdsStore,
         {0xd9340008u, 0x00000200u, 0xd8380201u, 0x00020100u, 0xdb7c0010u, 0x00000200u, 0xd8480000u,
          0x00000200u}},
        {"LdsFminmax", K::LdsFminmax, {0xd8480000u, 0x00000200u, 0xd84c0004u, 0x00000300u}},
        {"SwizzleBitmask", K::Swizzle, {0xd8d4041fu, 0x04000001u, 0xd8d4081fu, 0x05000004u}},
        {"SwizzleQuad", K::Swizzle, {0xd8d480b1u, 0x04000001u}},
        {"Bpermute", K::Bpermute, {0xdacc0000u, 0x03000102u, 0xdacc0004u, 0x04000103u}},
        {"RowShrAdd", K::ComputeDppRowShr, {0x4a0202fau, 0xff011101u, 0x4a0202fau, 0xff011201u}},
        {"RowShrMax", K::ComputeDppRowShr, {0x280202fau, 0xff011101u, 0x280202fau, 0xff011801u}},
        {"RowShrOr", K::ComputeDppRowShr, {0x380202fau, 0xff011101u, 0x380202fau, 0xff011401u}},
        {"RowShrMixed",
         K::ComputeDppRowShr,
         {0x4a0202fau, 0xff011101u, 0x280404fau, 0xff011202u, 0x380202fau, 0xff011401u}},
        {"RowRor8Mov", K::ComputeDppRowRor8, {0x7e0602fau, 0xff092802u}},
        {"RowRor8Fmin", K::ComputeDppRowRor8, {0x1e0606fau, 0xff092802u}},
        {"RowRor8Fmax", K::ComputeDppRowRor8, {0x200606fau, 0xff092802u}},
        {"RowRor8Fadd", K::ComputeDppRowRor8, {0x060206fau, 0xff092802u}},
        {"AddRowMask", K::ComputeDppAddRowMask, {0x4a0204fau, 0xaf00e401u}},
        {"MaskFfbhLow", K::MaskFfbh, {0x7e147208u}},
        {"MaskFfbhHigh", K::MaskFfbh, {0x7e147209u, 0x7e16720bu}},
        {"MaskShift", K::MaskShift, {0xd700000au, 0x00001101u}},
        {"MaskCount", K::MaskReduction, {0xbe841008u, 0xbe85147eu}},
        {"MaskCountVcc", K::MaskReduction, {0xbe84106au, 0xbe85140au}},
        {"Readlane", K::Readlane, {0xd7600005u, 0x00010701u, 0xd7600006u, 0x00010102u}},
        {"Readfirstlane", K::Readfirstlane, {0x7e0a0501u, 0x7e080502u}},
        {"MaskZeroVcc", K::MaskZeroCompare, {0xbf13806au, 0xbf840000u}},
        {"MaskZeroSavedEq", K::MaskZeroCompare, {0xbf128008u, 0xbf850000u}},
        {"MaskZeroWord", K::MaskZeroCompare, {0xbf07806au, 0xbf840000u}},
        {"ExecSaved", K::ExecSavedMaskCompare, {0xbf13087eu, 0xbf840000u}},
        {"ExecSavedEq", K::ExecSavedMaskCompare, {0xbf127e08u, 0xbf850000u}},
        {"SavedPair", K::SavedMaskPairCompare, {0xbf130a08u, 0xbf840000u}},
        {"SavedPairEq", K::SavedMaskPairCompare, {0xbf120a08u, 0xbf850000u}},
        {"SavedPairVcc", K::SavedMaskPairCompare, {0xbf13086au, 0xbf840000u}},
        {"VopcMaskZero", K::VopcMaskZeroCompare, {0xd4e4006au, 0x0001006au}},
        {"VopcMaskZeroEq", K::VopcMaskZeroCompare, {0xd4e2006au, 0x0001006au}},
        {"MaskSccVote", K::B64MaskSccVote, {0x878c6a08u, 0xbf840000u}},
        {"MaskSccVoteWord", K::Count, {0x870c6a08u, 0xbf850000u}},
        {"GuestBarrier", K::GuestBarrier, {0xbf8a0000u}},
        {"Trap", K::Count, {0xbf870001u, 0xbf920001u, 0xbf800000u}},
        {"Writelane",
         K::Count,
         {0xd7610007u, 0x0001027eu, 0xd7610007u, 0x0001047fu, 0xbf820000u, 0xd760000cu, 0x00010307u,
          0xd760000du, 0x00010507u}},
        {"M0Save", K::Count, {0xbe8e037cu, 0xbf820000u, 0xbefc030eu}},
        {"Services",
         K::Mbcnt,
         {0xd7650004u, 0x0001007eu, 0x7e0a0501u, 0xd8d4041fu, 0x05000001u, 0xbe841008u, 0xbf13806au,
          0xbf840000u}},
    };
}

enum class Frame : uint8_t { Straight, Loop, VccGuard, ExecGuard, Count };

inline const char* frame_name(Frame frame) {
    constexpr const char* names[] = {"straight", "loop", "vcc-guard", "exec-guard"};
    return names[static_cast<size_t>(frame)];
}

// Prologue: M0 = 0, s[8:9] and s[10:11] hold saved compares, VCC holds a third one.
inline Words program(const Body& body, Frame frame, uint32_t wave) {
    Words out{0xbefc0380u,   // s_mov_b32 m0, 0
              0xd4c20008u, 0x00010100u,   // v_cmp_eq_u32 s[8:9], v0, 0
              0xd4c5000au, 0x00010101u,   // v_cmp_ne_u32 s[10:11], v1, 0
              0x7d840501u};   // v_cmp_eq_u32 vcc, v1, v2
    const auto length = static_cast<uint32_t>(body.code.size());
    const auto append_body = [&] { out.insert(out.end(), body.code.begin(), body.code.end()); };
    switch (frame) {
        case Frame::Loop:
            out.push_back(0xbe940382u);   // s_mov_b32 s20, 2
            append_body();
            out.push_back(0x8114c114u);   // s_add_i32 s20, s20, -1
            out.push_back(0xbf078014u);   // s_cmp_lg_u32 s20, 0
            out.push_back(0xbf850000u | ((0u - (length + 3u)) & 0xffffu));   // s_cbranch_scc1
            break;
        case Frame::VccGuard:
            out.push_back(0xbf860000u | length);   // s_cbranch_vccz
            append_body();
            break;
        case Frame::ExecGuard:
            // s_and_saveexec_b64 s[18:19], s[8:9]; Wave32 uses the B32 form on s8.
            out.push_back(wave == 32 ? 0xbe923c08u : 0xbe922408u);
            out.push_back(0xbf880000u | length);   // s_cbranch_execz
            append_body();
            out.push_back(wave == 32 ? 0xbefe0312u : 0xbefe0412u);   // restore EXEC
            break;
        default: append_body(); break;
    }
    out.push_back(0x7e0c0301u);   // v_mov_b32 v6, v1: a block after the last service
    out.push_back(0xbf810000u);
    return out;
}

struct Variant {
    uint32_t wave = 64;
    uint32_t native = 0;
    uint32_t lanes = 64;
    bool synchronize_lds = false;
    bool partial = false;   // a padded launch with an ACTIVE mask
    bool body = false;   // the ordinary route chooser instead of the dispatcher

    std::string name() const {
        return "wave" + std::to_string(wave) + (native ? "-native" : "-portable") + "-lanes" +
               std::to_string(lanes) + (synchronize_lds ? "-lds" : "") +
               (partial ? "-partial" : "") + (body ? "-body" : "");
    }
};

inline std::vector<Variant> compute_variants() {
    std::vector<Variant> out;
    for (uint32_t wave : {64u, 32u})
        for (uint32_t native : {0u, wave})
            for (uint32_t lanes : {wave, 128u})
                for (bool lds : {false, true})
                    if (!lds || lanes == wave) out.push_back({wave, native, lanes, lds});
    out.push_back({64, 0, 64, false, true});
    return out;
}

struct Compiled {
    Words module;   // empty when refused
    std::string rejection;
    std::set<ServiceKind> reached;
};

inline std::set<ServiceKind> selected(const gpu::ir::cfg::ServiceCapture& capture) {
    std::set<ServiceKind> out;
    for (const auto& record : capture.records())
        for (const auto& event : record.dispatcher) out.insert(event.event.kind);
    return out;
}

// Enters the dispatcher directly, so that every body takes this route in every variant but `body`,
// which goes through emit_body as recompile_compute does and reaches the structured emitters.
// `prepare`
// changes the state the region is entered with, `inspect` sees the state behind it.
inline Compiled
compile_compute(const Words& code, const Variant& variant,
                const std::function<void(gpu::SpirvCompute&, gpu::RegState&)>& prepare = {},
                const std::function<void(const gpu::RegState&)>& inspect = {}) {
    using namespace gpu;
    static uint64_t next_address = 0x7d15000000ull;
    Compiled out;
    SpirvCompute b;
    b.diagnostic = {RecompileDiagnosticStage::Compute, next_address++};
    b.native_subgroup_size = variant.native;
    b.allow_b32_masks = variant.wave == 32;
    b.portable_readfirstlane_shader = !variant.native;   // as every portable launch sets it
    b.begin(8, nullptr, variant.lanes, 1, 1, variant.wave, 0, true, true);
    RegState state;
    state.exec = b.btrue();
    state.vcc = b.bfalse();
    state.scc = b.bfalse();
    state.max_vgpr = 12;
    state.vector_wave_size = variant.wave;
    for (uint32_t reg = 0; reg < 8; ++reg) state.vreg[static_cast<int>(reg)] = b.load_input(reg);
    if (prepare) prepare(b, state);
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code.data(), code.size(), ins);
    if (variant.synchronize_lds)
        for (const auto& in : ins)
            if (in.fmt == Rdna2Format::DS && !in.ds_gds &&
                (in.opcode == 0x0d || in.opcode == 0x4d || in.opcode == 0x0e || in.opcode == 0xdf))
                b.atomicized_lds_store_pcs.insert(in.pc);
    const uint32_t active = variant.partial ? b.invocation_within_extent(100, 1, 1) : 0u;
    ir::cfg::ServiceCapture capture;
    const auto no_export = [](RegState&, const Rdna2Inst&) { return false; };
    auto safe = variant.body ? safe_execz_branches(ins) : std::unordered_set<uint32_t>{};
    if (variant.body) safe.merge(waterfall_branches(ins));
    const bool ok = variant.body ? emit_body(b, state, ins, safe, nullptr, true, false, no_export,
                                             code.data(), code.size(), nullptr, true, active)
                                 : emit_cfg_state_machine(b, state, ins, {}, nullptr, true, false,
                                                          no_export, code.data(), code.size(),
                                                          active, variant.synchronize_lds);
    out.reached = selected(capture);
    if (!ok) {
        out.rejection = last_terminal_reject_reason(b.diagnostic.program_address);
        return out;
    }
    if (inspect) inspect(state);
    // Observe the reloaded terminal state, so load_state's last call is part of the module.
    for (int reg = 0; reg < 12; ++reg)
        if (const auto value = state.vreg.find(reg); value != state.vreg.end())
            b.store_output_word(value->second, 12, static_cast<uint32_t>(reg));
    out.module = b.finish();
    return out;
}

inline Compiled compile_witness(const cfg_services::Witness& witness) {
    Compiled out;
    gpu::ir::cfg::ServiceCapture capture;
    out.module = cfg_services::compile(witness);
    out.reached = selected(capture);
    return out;
}

inline Compiled compile_quad_or(compute_quad_or::Shape shape, uint32_t native) {
    Compiled out;
    gpu::ir::cfg::ServiceCapture capture;
    out.module = compute_quad_or::compile(
        compute_quad_or::program(shape), compute_quad_or::table(compute_quad_or::lanes),
        compute_quad_or::config(native, compute_quad_or::lanes, 64), compute_quad_or::address());
    out.reached = selected(capture);
    return out;
}

}   // namespace prosper::test::dispatcher
