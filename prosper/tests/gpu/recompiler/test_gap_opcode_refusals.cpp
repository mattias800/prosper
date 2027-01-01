// test_gap_opcode_refusals — fail-visible refusal pins: instructions the recompiler decodes but
// does not lower, and guards of lowerings that stay fail-visible for inputs they cannot represent
// (s_movrels_b32). The image_gather4 arm checks where 0x40 is admitted.
//
// Per the recompiler charter an unsupported op is a FATAL gap, and the loud refusal is only the
// backstop. These arms pin that backstop: the guest word decodes to the right instruction, the
// compile returns no module, and the terminal reject record names THIS instruction. They are pins,
// not goals. WHEN A LOWERING LANDS, ITS ARM GOES RED (the module is no longer empty); replace that
// arm with an execution test of the new lowering rather than deleting the assertion.
//
// Each arm is paired with a control built from the SAME program with ONLY the gap instruction
// swapped for a lowered sibling with identical operand fields (v_sad_u32 for the VOP3A arms,
// v_mad_u64_u32 for the VOP3B arm, image_gather4_lz for image_gather4; each s_movrels_b32 guard
// arm instead changes the program in one place so the lowering admits it). The control compiling is what makes the refusal about the opcode rather than the
// operands, the resource table or the program shape.
//
// Why the reject `mode` is `unresolved-operand` and not `unknown-encoding`: `emit_alu` returns
// handled=true for every instruction in a VALU/SALU/MIMG format and reports a missing lowering by
// clearing `ok` in the format's fall-through arm, which the reject formatter cannot tell apart from
// an operand it failed to resolve (rdna2_emit_cfg.cpp, the `mode=` comment). So the mode is pinned
// as measured, and the opcode/pc/words fields plus the one-instruction-changed control carry the
// discrimination. If the taxonomy is ever split so a missing lowering reports its own mode, update
// the expected mode here.
//
// Encodings: every word below was assembled and disassembled with llvm-mc (-mcpu=gfx1010 and
// gfx1030), used as an encoding oracle only. No device is created; compile-only, runs everywhere.
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <algorithm>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace prosper::gpu;

namespace {

bool is_vgpr(const Operand& o, uint32_t n) {
    return o.kind == OperandKind::VGPR && o.value == static_cast<int>(n);
}
bool is_sgpr(const Operand& o, uint32_t n) {
    return o.kind == OperandKind::SGPR && o.value == static_cast<int>(n);
}

constexpr uint32_t kEndpgm = 0xbf810000u;

// v_mov_b32 v1, 1 / v2, 2 / v3, 3 / v4, 0 -- inline-constant sources (0x81..0x83, 0x80). Every
// source of the VOP3 arms is defined in-shader, including the high half of v[3:4].
const std::vector<uint32_t> kVop3Prologue = {
    0x7e020281u,   // v_mov_b32 v1, 1
    0x7e040282u,   // v_mov_b32 v2, 2
    0x7e060283u,   // v_mov_b32 v3, 3
    0x7e080280u,   // v_mov_b32 v4, 0
};

// One parsed terminal reject record: "<tag> key=value key=value ...".
struct RejectRecord {
    std::string tag;
    std::map<std::string, std::string> fields;
};

RejectRecord parse_reject(const std::string& text) {
    RejectRecord record;
    std::istringstream in(text);
    in >> record.tag;
    std::string token;
    while (in >> token) {
        const size_t eq = token.find('=');
        if (eq == std::string::npos) continue;
        record.fields.emplace(token.substr(0, eq), token.substr(eq + 1));
    }
    return record;
}

std::string hex(uint32_t value, bool prefix) {
    char buf[16];
    std::snprintf(buf, sizeof buf, prefix ? "0x%x" : "%08x", value);
    return buf;
}

std::vector<uint32_t> program(const std::vector<uint32_t>& prologue,
                              const std::vector<uint32_t>& inst) {
    std::vector<uint32_t> code = prologue;
    code.insert(code.end(), inst.begin(), inst.end());
    code.push_back(kEndpgm);
    return code;
}

std::vector<uint32_t> compile(const std::vector<uint32_t>& code, uint64_t addr,
                              const ShaderResourceTable* rt = nullptr,
                              const ComputeShaderConfig& config = {}) {
    return recompile_compute(code.data(), code.size(), rt, config,
                             RecompileDiagnosticContext{RecompileDiagnosticStage::Compute, addr});
}

// The refusal contract: no module, and the TERMINAL record for this program is the
// `recompile-reject` line for the gap instruction itself -- its pc, its complete words, its
// format and opcode -- not merely some line mentioning one of its words.
void expect_gap_refusal(const std::vector<uint32_t>& code, uint64_t addr, uint32_t gap_pc,
                        const std::vector<uint32_t>& gap_words, Rdna2Format fmt, uint32_t opcode,
                        const ShaderResourceTable* rt = nullptr,
                        const ComputeShaderConfig& config = {}) {
    const std::vector<uint32_t> spv = compile(code, addr, rt, config);
    const std::string reason = last_terminal_reject_reason(addr);
    std::printf("  [0x%llx] spv_words=%zu reason=%s\n", static_cast<unsigned long long>(addr),
                spv.size(), reason.c_str());
    EXPECT_TRUE(spv.empty()) << "the gap instruction must refuse the whole compile";

    RejectRecord r = parse_reject(reason);
    EXPECT_EQ(r.tag, "recompile-reject") << reason;
    EXPECT_EQ(r.fields["mode"], "unresolved-operand") << reason;
    EXPECT_EQ(r.fields["pc"], std::to_string(gap_pc)) << "the reject must name the gap pc";
    std::string words;
    for (size_t i = 0; i < gap_words.size(); ++i)
        words += (i ? "," : "") + hex(gap_words[i], false);
    EXPECT_EQ(r.fields["words"], words) << reason;
    EXPECT_EQ(r.fields["fmt"], std::to_string(static_cast<int>(fmt))) << reason;
    EXPECT_EQ(r.fields["op"], hex(opcode, true)) << reason;
    EXPECT_EQ(r.fields["len"], std::to_string(gap_words.size())) << reason;
    // Shader identity: the first code dword and the span, so the record belongs to THIS program.
    EXPECT_EQ(r.fields["sh"], hex(code[0], false) + "/" + std::to_string(code.size())) << reason;
}

void expect_compiles(const std::vector<uint32_t>& code, uint64_t addr, const char* what,
                     const ShaderResourceTable* rt = nullptr,
                     const ComputeShaderConfig& config = {}) {
    const std::vector<uint32_t> spv = compile(code, addr, rt, config);
    EXPECT_FALSE(spv.empty()) << what << " -- reason=" << last_terminal_reject_reason(addr);
    if (!spv.empty()) { EXPECT_EQ(spv[0], 0x07230203u) << what << ": not a SPIR-V module"; }
}

// Decode check shared by the VOP3A arms: vdst v5, sources v1, v2, v3, no modifiers.
void expect_vop3a_v5_v1_v2_v3(const uint32_t (&w)[2], uint32_t opcode) {
    const Rdna2Inst dec = rdna2_decode_one(w, 2);
    EXPECT_EQ(dec.fmt, Rdna2Format::VOP3);
    EXPECT_EQ(dec.opcode, opcode);
    EXPECT_EQ(dec.len_dwords, 2u);
    EXPECT_TRUE(is_vgpr(dec.dst, 5));
    EXPECT_EQ(dec.n_src, 3u);
    EXPECT_TRUE(is_vgpr(dec.src[0], 1));
    EXPECT_TRUE(is_vgpr(dec.src[1], 2));
    EXPECT_TRUE(is_vgpr(dec.src[2], 3));
    EXPECT_EQ(dec.sdst.kind, OperandKind::None);
    for (int k = 0; k < 3; ++k) {
        EXPECT_FALSE(dec.src_abs[k]);
        EXPECT_FALSE(dec.src_neg[k]);
    }
    EXPECT_FALSE(dec.clamp);
    EXPECT_FALSE(dec.has_modifier);
}

// The three VOP3A arms use the same operand fields as this lowered sibling:
// v_sad_u32 v5, v1, v2, v3 (VOP3 0x15d).
constexpr uint32_t kSadU32[2] = {0xd55d0005u, 0x040e0501u};

}   // namespace

// CONTROL for the VOP3A arms: the identical program with the lowered v_sad_u32 in the gap
// slot. Same prologue, same vdst/src fields; only the opcode differs.
TEST(GapOpcodeRefusals, ControlVop3aSiblingCompiles) {
    expect_vop3a_v5_v1_v2_v3(kSadU32, 0x15du);
    expect_compiles(program(kVop3Prologue, {kSadU32[0], kSadU32[1]}), 0xA000ull,
                    "v_sad_u32 v5, v1, v2, v3 with the shared VOP3 prologue");
}

// S_MOVRELS_B32 s0, s1 (SOP1 0x2e) reads s[1 + M0] and is lowered (rdna2_movrels.cpp); these arms
// pin its fail-visible guards. Each refusal is paired with a control that differs in one place and
// compiles, so the refusal is about that guard rather than the program shape. Execution coverage
// of the admitted paths is tests/gpu/execute/test_compute_s_movrels.cpp.
//
// Untracked M0: with M0 never written the index is unknown, so it must refuse rather than read
// s1. Control: s_mov_b32 s0, s1 (SOP1 0x03) in the same slot compiles without M0.
TEST(GapOpcodeRefusals, MovrelsB32) {
    static const uint32_t w = 0xbe802e01u;
    static const uint32_t control = 0xbe800301u;
    const std::vector<uint32_t> prologue = {
        0xbe810387u,   // s_mov_b32 s1, 7 (M0 untracked!)
    };
    for (uint32_t word : {w, control}) {
        const Rdna2Inst dec = rdna2_decode_one(&word, 1);
        EXPECT_EQ(dec.fmt, Rdna2Format::SOP1);
        EXPECT_EQ(dec.opcode, word == w ? 0x2eu : 0x03u);
        EXPECT_EQ(dec.len_dwords, 1u);
        EXPECT_TRUE(is_sgpr(dec.dst, 0));
        EXPECT_TRUE(is_sgpr(dec.src[0], 1));
    }
    expect_compiles(program(prologue, {control}), 0xA040ull, "control: s_mov_b32 s0, s1");
    expect_gap_refusal(program(prologue, {w}), 0xA041ull, 1, {w}, Rdna2Format::SOP1, 0x2eu);
}

// Non-SGPR base: s_movrels_b32 s0, vcc_lo (0xbe802e6a) names a special register, not an indexable
// SGPR. Control: the same program with base s1 (0xbe802e01) and the same constant M0 compiles.
TEST(GapOpcodeRefusals, MovrelsB32NonSgprBase) {
    static const uint32_t w = 0xbe802e6au;
    static const uint32_t control = 0xbe802e01u;
    const std::vector<uint32_t> prologue = {
        0xbefc0382u,   // s_mov_b32 m0, 2
    };
    const Rdna2Inst dec = rdna2_decode_one(&w, 1);
    EXPECT_EQ(dec.fmt, Rdna2Format::SOP1);
    EXPECT_EQ(dec.opcode, 0x2eu);
    EXPECT_NE(dec.src[0].kind, OperandKind::SGPR) << "vcc_lo must not decode as an ordinary SGPR";
    expect_compiles(program(prologue, {control}), 0xA042ull, "control: s_movrels_b32 s0, s1");
    expect_gap_refusal(program(prologue, {w}), 0xA043ull, 1, {w}, Rdna2Format::SOP1, 0x2eu);
}

// Constant M0 past s105: m0 = 0xc8 makes s1 + 200 = s201, outside the SGPR file the fold may
// read. Control: the identical s_movrels_b32 with m0 = 2 (s3) compiles.
TEST(GapOpcodeRefusals, MovrelsB32ConstantIndexPastS105) {
    static const uint32_t w = 0xbe802e01u;                            // s_movrels_b32 s0, s1
    const std::vector<uint32_t> far = {0xbefc03ffu, 0x000000c8u};   // s_mov_b32 m0, 0xc8
    const std::vector<uint32_t> near = {0xbefc0382u};                // s_mov_b32 m0, 2
    expect_compiles(program(near, {w}), 0xA044ull, "control: m0 = 2 folds to s3");
    expect_gap_refusal(program(far, {w}), 0xA045ull, 2, {w}, Rdna2Format::SOP1, 0x2eu);
    // m0 = 0x7fffffff: base + M0 must be bounded before it is added, not after (signed overflow).
    const std::vector<uint32_t> huge = {0xbefc03ffu, 0x7fffffffu};   // s_mov_b32 m0, 0x7fffffff
    expect_gap_refusal(program(huge, {w}), 0xA048ull, 2, {w}, Rdna2Format::SOP1, 0x2eu);
    // The bound is inclusive: m0 = 104 from s1 reads s105, the last SGPR the fold may read.
    const std::vector<uint32_t> edge = {0xbefc03ffu, 0x00000068u};   // s_mov_b32 m0, 104
    expect_compiles(program(edge, {w}), 0xA049ull, "control: m0 = 104 folds to s105");
}

// Dynamic M0 reaching an unrepresentable register: s5 saves the ENTRY value of M0 (an opaque
// token, #3133) before M0 is given a runtime value, so the select over s4..s105 would have to
// read the token. Control: the same program reading from base s6, past the token, compiles.
// v_readfirstlane routes this program through the CFG recompiler, whose terminal record is tagged
// `cfg-recompile-reject` and carries no `sh` field, so the record is checked field by field here
// instead of through expect_gap_refusal's straight-line contract.
TEST(GapOpcodeRefusals, MovrelsB32DynamicReachesSavedEntryM0) {
    static const uint32_t w = 0xbe802e04u;         // s_movrels_b32 s0, s4
    static const uint32_t control = 0xbe802e06u;   // s_movrels_b32 s0, s6
    const std::vector<uint32_t> prologue = {
        0xbe85037cu,   // s_mov_b32 s5, m0 (entry M0 saved as a token)
        0x7e000500u,   // v_readfirstlane_b32 s0, v0
        0xbefc0300u,   // s_mov_b32 m0, s0 (M0 now a runtime value)
    };
    expect_compiles(program(prologue, {control}), 0xA046ull, "control: base s6 skips the token");
    EXPECT_TRUE(compile(program(prologue, {w}), 0xA047ull).empty())
        << "a candidate holding the entry-M0 token must refuse the whole compile";
    const std::string reason = last_terminal_reject_reason(0xA047ull);
    RejectRecord r = parse_reject(reason);
    EXPECT_EQ(r.tag, "cfg-recompile-reject") << reason;
    EXPECT_EQ(r.fields["pc"], "3") << "the reject must name the s_movrels_b32 pc";
    EXPECT_EQ(r.fields["words"], hex(w, false)) << reason;
    EXPECT_EQ(r.fields["op"], "0x2e") << reason;
    EXPECT_EQ(r.fields["fmt"], std::to_string(static_cast<int>(Rdna2Format::SOP1))) << reason;
}

// IMAGE_GATHER4 v[0:3], v[0:1], s[12:19], s[20:23] dmask:0x1 dim:SQ_RSRC_IMG_2D (MIMG 0x40). A
// gather selects ONE channel, so dmask must be 1, 2, 4 or 8 (llvm-mc rejects 0xf). A direct T# at
// s12 and S# at s20 are supplied, with defined coordinates. image_gather4 is no longer a gap: it
// is admitted where reading LOD 0 is exact (a single-level resource, or a non-fragment stage with
// no derivatives), and then must compile to the SAME module as image_gather4_lz (0x47, the same
// word with only the opcode field changed), so the _lz execution coverage applies to it. In a
// fragment shader a multi-level resource must refuse; the single-level twin of that program
// compiling is what shows the refusal comes from the mip gate.
TEST(GapOpcodeRefusals, ImageGather4) {
    static const uint32_t w[2] = {0xf1000108u, 0x00a30000u};
    static const uint32_t control[2] = {0xf11c0108u, 0x00a30000u};
    for (const uint32_t* words : {w, control}) {
        const Rdna2Inst dec = rdna2_decode_one(words, 2);
        EXPECT_EQ(dec.fmt, Rdna2Format::MIMG);
        EXPECT_EQ(dec.opcode, words == w ? 0x40u : 0x47u);
        EXPECT_EQ(dec.len_dwords, 2u);
        EXPECT_TRUE(is_vgpr(dec.dst, 0));
        EXPECT_TRUE(is_vgpr(dec.src[0], 0));
        EXPECT_TRUE(is_sgpr(dec.src[1], 12));
        EXPECT_TRUE(is_sgpr(dec.src[2], 20));
        EXPECT_EQ(dec.mimg_dmask, 0x1u);
        EXPECT_EQ(dec.mimg_dim, 1u) << "SQ_RSRC_IMG_2D";
    }

    ShaderResourceTable rt;
    {
        ShaderResource texture{};
        texture.cls = ResourceClass::Texture;
        texture.binding = 4;
        texture.img_dim = 1;
        texture.width = texture.height = 4;
        texture.sgpr_base = 12;
        texture.sampler_sgpr_base = 20;
        rt.resources.push_back(texture);
    }
    ComputeShaderConfig config;
    config.user_sgprs.resize(24);   // s12..s19 T#, s20..s23 S# are entry-time user data
    const std::vector<uint32_t> prologue = {
        0x7e0002f0u,   // v_mov_b32 v0, 0.5
        0x7e0202f0u,   // v_mov_b32 v1, 0.5
    };

    const auto spv_control =
        compile(program(prologue, {control[0], control[1]}), 0xA050ull, &rt, config);
    EXPECT_FALSE(spv_control.empty()) << "control: image_gather4_lz with the texture table";
    const auto spv_gather = compile(program(prologue, {w[0], w[1]}), 0xA051ull, &rt, config);
    EXPECT_FALSE(spv_gather.empty()) << "image_gather4 with the texture table";
    EXPECT_EQ(spv_gather, spv_control) << "image_gather4 on single-level resource must produce "
                                          "word-for-word identical module to image_gather4_lz";

    EXPECT_TRUE(
        compile(program(prologue, {control[0], control[1]}), 0xA052ull, nullptr, config).empty())
        << "control without a resource table must refuse, or the table is not load-bearing";
    EXPECT_TRUE(compile(program(prologue, {w[0], w[1]}), 0xA053ull, nullptr, config).empty())
        << "image_gather4 without a resource table must refuse, or the table is not load-bearing";

    // Gate checks in fragment stage: multi-level texture (declared_mip_levels == 2) must refuse;
    // single-level texture (declared_mip_levels == 1) must compile.
    // A fragment program must export, or recompile_fragment refuses it for that reason alone.
    const auto fragment_prog =
        program(prologue, {w[0], w[1], 0xf800180fu, 0x03020100u});   // exp mrt0 v0-v3 done vm
    ShaderResourceTable frag_rt_single = rt;
    frag_rt_single.resources[0].declared_mip_levels = 1u;
    EXPECT_FALSE(
        recompile_fragment(fragment_prog.data(), fragment_prog.size(), &frag_rt_single).empty())
        << "image_gather4 in fragment stage must compile for single-level resource";

    ShaderResourceTable frag_rt_multi = rt;
    frag_rt_multi.resources[0].declared_mip_levels = 2u;
    EXPECT_TRUE(
        recompile_fragment(fragment_prog.data(), fragment_prog.size(), &frag_rt_multi).empty())
        << "image_gather4 in fragment stage must refuse for multi-level resource";
}

// The gathers with a reference value (_c), an offset (_o) and both (_c_o) compute their level like the
// plain one, and are the _lz form of the same address words where there is one level (Ninja Gaiden 4).
TEST(GapOpcodeRefusals, ImageGather4WithAReferenceOrAnOffset) {
    const std::vector<uint32_t> prologue = {
        0x7e000280u,   // v_mov_b32 v0, 0: the offset, where there is one
        0x7e0202f0u,   // v_mov_b32 v1, 0.5
        0x7e0402f0u,   // v_mov_b32 v2, 0.5
        0x7e0602f0u,   // v_mov_b32 v3, 0.5
    };
    ShaderResource texture{};
    texture.cls = ResourceClass::Texture;
    texture.binding = 4;
    texture.img_dim = 1;
    texture.width = texture.height = 4;
    texture.sgpr_base = 12;
    texture.sampler_sgpr_base = 20;
    for (const uint32_t opcode : {0x48u, 0x50u, 0x58u}) {
        const auto pixel = [&](uint32_t op, uint32_t levels) {
            const auto code =
                program(prologue, {0xf0000108u | op << 18, 0x00a30000u, 0xf800180fu, 0x03020100u});
            ShaderResourceTable table;
            texture.declared_mip_levels = levels;
            texture.depth_compare = opcode != 0x50u;
            texture.depth_compare_func = 3u;
            table.resources = {texture};
            return recompile_fragment(code.data(), code.size(), &table);
        };
        const auto base_level = pixel(opcode + 7, 1);
        EXPECT_FALSE(base_level.empty()) << opcode;
        EXPECT_EQ(pixel(opcode, 1), base_level) << opcode;
        EXPECT_FALSE(pixel(opcode + 7, 2).empty()) << opcode;
        EXPECT_TRUE(pixel(opcode, 2).empty()) << opcode << ": the level depends on the quad";
    }
}

// Unlowered float MIMG atomics must refuse fail-visibly. image_atomic_fmin
// (0x1e) and image_atomic_fmax (0x1f) need float-typed atomic lowering, which
// does not exist (only the integer/R32_UINT atomic path is lowered); forcing
// them through it would silently reinterpret float bits as integers. Words are
// llvm-mc gfx1030 round-tripped (an earlier revision of this arm mislabeled
// them by one opcode). The add words are the byte-exact Astro Bot packet from
// test_game_compute.cpp; fmin/fmax differ from them only in the opcode field.
// The refusals use StorageImage entries -- the control's own Uint32 table, and
// the realistic R32_FLOAT storage target -- because a real float lowering must
// make these storage ops (#4211); today the op is classified sampled-only, so
// a storage entry does not resolve and the arm refuses. A Texture entry would
// keep refusing at the sampled-op allowlist after that lowering lands, so it
// could never go red. image_atomic_fcmpswap (0x1d) is pinned separately
// (ImageAtomicFCmpswapRefuse). WHEN a float lowering lands, ITS CASE GOES RED;
// replace it with an execution test of the new lowering.
TEST(GapOpcodeRefusals, ImageAtomicFloatRefuse) {
    // image_atomic_{fmin,fmax,add} v9, v[0:1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D glc
    static const uint32_t fmin[2] = {0xf0782108u, 0x00000900u};
    static const uint32_t fmax[2] = {0xf07c2108u, 0x00000900u};
    static const uint32_t add[2] = {0xf0442108u, 0x00000900u};
    for (const uint32_t* words : {fmin, fmax, add}) {
        const Rdna2Inst dec = rdna2_decode_one(words, 2);
        EXPECT_EQ(dec.fmt, Rdna2Format::MIMG);
        EXPECT_EQ(dec.len_dwords, 2u);
    }
    EXPECT_EQ(rdna2_decode_one(fmin, 2).opcode, 0x1eu);
    EXPECT_EQ(rdna2_decode_one(fmax, 2).opcode, 0x1fu);
    EXPECT_EQ(rdna2_decode_one(add, 2).opcode, 0x11u);

    std::vector<uint8_t> backing(8u * 8u * 4u, 0);
    auto table = [&](DataFormat format) {
        ShaderResourceTable rt;
        ShaderResource image{};
        image.cls = ResourceClass::StorageImage;
        image.format = format;
        image.num_components = 1;
        image.binding = 4;
        image.img_dim = 1;
        image.width = image.height = 8;
        image.depth = 1;
        image.sample_count = 1;
        image.sgpr_base = 0;
        image.gpu_addr = reinterpret_cast<uint64_t>(backing.data());
        image.size = static_cast<uint32_t>(backing.size());
        rt.resources.push_back(image);
        return rt;
    };
    ComputeShaderConfig config;
    config.user_sgprs.resize(8);   // s0..s7 T# are entry-time user data
    const std::vector<uint32_t> prologue = {
        0x7e000280u,   // v_mov_b32 v0, 0 (coord)
        0x7e020280u,   // v_mov_b32 v1, 0 (coord)
        0x7e120281u,   // v_mov_b32 v9, 1 (data/dst)
    };
    const ShaderResourceTable uint_rt = table(DataFormat::Uint32);
    const ShaderResourceTable float_rt = table(DataFormat::Float32);
    expect_compiles(program(prologue, {add[0], add[1]}), 0xA010ull,
                    "control: image_atomic_add over the Uint32 storage entry", &uint_rt,
                    config);
    // Same table as the control: only the opcode differs.
    expect_gap_refusal(program(prologue, {fmin[0], fmin[1]}), 0xA011ull, 3,
                       {fmin[0], fmin[1]}, Rdna2Format::MIMG, 0x1eu, &uint_rt, config);
    expect_gap_refusal(program(prologue, {fmax[0], fmax[1]}), 0xA012ull, 3,
                       {fmax[0], fmax[1]}, Rdna2Format::MIMG, 0x1fu, &uint_rt, config);
    // The realistic R32_FLOAT storage target; a float lowering must turn these red too.
    expect_gap_refusal(program(prologue, {fmin[0], fmin[1]}), 0xA013ull, 3,
                       {fmin[0], fmin[1]}, Rdna2Format::MIMG, 0x1eu, &float_rt, config);
    expect_gap_refusal(program(prologue, {fmax[0], fmax[1]}), 0xA014ull, 3,
                       {fmax[0], fmax[1]}, Rdna2Format::MIMG, 0x1fu, &float_rt, config);
}

// Unlowered float compare-swap MIMG atomic must refuse fail-visibly.
// image_atomic_fcmpswap (0x1d) needs a float compare-and-swap lowering, which
// does not exist: the lowered image atomics are integer swap, add, sub,
// min/max and and/or/xor over R32_UINT. Accepting it as one of those would
// silently drop the comparison. The word is the canonical llvm-mc gfx1030
// encoding; a compare-swap carries a data pair (v9 data, v10 compare), so it
// requires dmask 0x3. The control is image_atomic_add (the byte-exact Astro
// Bot packet); lowered image atomics require dmask 0x1, so the control
// differs from the refused word in the opcode AND the dmask field. Both refuse
// against the control's own Uint32 StorageImage entry, plus the realistic
// R32_FLOAT storage target: today fcmpswap is classified sampled-only, so a
// storage entry does not resolve and the arm refuses; a real lowering must make
// it a storage op (#4211), at which point this arm goes red. A Texture entry
// would keep refusing at the sampled-op allowlist and could never go red.
// fmin/fmax are pinned in ImageAtomicFloatRefuse. Integer image_atomic_dec
// (0x1c) is also unlowered and is pinned on the same Uint32 storage entry; its
// word differs from the add control only in the opcode field. WHEN a fcmpswap
// or dec lowering lands, ITS CASE GOES RED; replace it with an execution test.
TEST(GapOpcodeRefusals, ImageAtomicFCmpswapRefuse) {
    // image_atomic_fcmpswap v[9:10], v[0:1], s[0:7] dmask:0x3 dim:SQ_RSRC_IMG_2D glc
    static const uint32_t fcs[2] = {0xf0742308u, 0x00000900u};
    // image_atomic_dec v9, v[0:1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D glc
    static const uint32_t dcr[2] = {0xf0702108u, 0x00000900u};
    // image_atomic_add v9, v[0:1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D glc
    static const uint32_t add[2] = {0xf0442108u, 0x00000900u};
    for (const uint32_t* words : {fcs, dcr, add}) {
        const Rdna2Inst dec = rdna2_decode_one(words, 2);
        EXPECT_EQ(dec.fmt, Rdna2Format::MIMG);
        EXPECT_EQ(dec.len_dwords, 2u);
    }
    EXPECT_EQ(rdna2_decode_one(fcs, 2).opcode, 0x1du);
    EXPECT_EQ(rdna2_decode_one(dcr, 2).opcode, 0x1cu);
    EXPECT_EQ(rdna2_decode_one(add, 2).opcode, 0x11u);

    std::vector<uint8_t> backing(8u * 8u * 4u, 0);
    auto table = [&](DataFormat format) {
        ShaderResourceTable rt;
        ShaderResource image{};
        image.cls = ResourceClass::StorageImage;
        image.format = format;
        image.num_components = 1;
        image.binding = 4;
        image.img_dim = 1;
        image.width = image.height = 8;
        image.depth = 1;
        image.sample_count = 1;
        image.sgpr_base = 0;
        image.gpu_addr = reinterpret_cast<uint64_t>(backing.data());
        image.size = static_cast<uint32_t>(backing.size());
        rt.resources.push_back(image);
        return rt;
    };
    ComputeShaderConfig config;
    config.user_sgprs.resize(8);   // s0..s7 T# are entry-time user data
    const std::vector<uint32_t> prologue = {
        0x7e000280u,   // v_mov_b32 v0, 0 (coord)
        0x7e020280u,   // v_mov_b32 v1, 0 (coord)
        0x7e120281u,   // v_mov_b32 v9, 1 (data/dst)
        0x7e140281u,   // v_mov_b32 v10, 1 (fcmpswap compare value)
    };
    const ShaderResourceTable uint_rt = table(DataFormat::Uint32);
    const ShaderResourceTable float_rt = table(DataFormat::Float32);
    expect_compiles(program(prologue, {add[0], add[1]}), 0xA018ull,
                    "control: image_atomic_add over the Uint32 storage entry", &uint_rt,
                    config);
    expect_gap_refusal(program(prologue, {fcs[0], fcs[1]}), 0xA019ull, 4,
                       {fcs[0], fcs[1]}, Rdna2Format::MIMG, 0x1du, &uint_rt, config);
    expect_gap_refusal(program(prologue, {fcs[0], fcs[1]}), 0xA01Aull, 4,
                       {fcs[0], fcs[1]}, Rdna2Format::MIMG, 0x1du, &float_rt, config);
    expect_gap_refusal(program(prologue, {dcr[0], dcr[1]}), 0xA01Bull, 4,
                       {dcr[0], dcr[1]}, Rdna2Format::MIMG, 0x1cu, &uint_rt, config);
}

// Unlowered arithmetic x2 MUBUF atomics must refuse fail-visibly. sub/inc/
// dec_x2 need a true qword RMW like the add/and_x2 family pinned in
// BufferAtomicX2Refuse. All words below are llvm-mc gfx1030 round-tripped in
// the idxen form (VDATA v[0:1], VADDR v2), and the control is the same-shape
// 32-bit buffer_atomic_add that BufferAtomicX2Refuse already proves compiles,
// so each pair differs only in the opcode. (cmpswap_x2, 0x51, also refuses but
// carries a four-VGPR data operand -- `buffer_atomic_cmpswap_x2 v[0:3], v4,
// s[8:11], 0 idxen` = {0xe1442000, 0x80020004} -- so it needs its own arm.)
// WHEN an x2 lowering lands, ITS CASE GOES RED; replace it with an execution
// test of the new lowering.
TEST(GapOpcodeRefusals, BufferAtomicX2ArithmeticRefuse) {
    static const uint32_t subx2[2] = {0xe14c2000u, 0x80020002u};
    static const uint32_t incx2[2] = {0xe1702000u, 0x80020002u};
    static const uint32_t decx2[2] = {0xe1742000u, 0x80020002u};
    static const uint32_t add[2] = {0xe0c82000u, 0x80020002u};   // atomic_add v0, v2 idxen
    for (const uint32_t* words : {subx2, incx2, decx2, add}) {
        const Rdna2Inst dec = rdna2_decode_one(words, 2);
        EXPECT_EQ(dec.fmt, Rdna2Format::MUBUF);
        EXPECT_EQ(dec.len_dwords, 2u);
    }
    EXPECT_EQ(rdna2_decode_one(subx2, 2).opcode, 0x53u);
    EXPECT_EQ(rdna2_decode_one(incx2, 2).opcode, 0x5cu);
    EXPECT_EQ(rdna2_decode_one(decx2, 2).opcode, 0x5du);
    EXPECT_EQ(rdna2_decode_one(add, 2).opcode, 0x32u);

    ShaderResourceTable rt;
    {
        ShaderResource buf{};
        buf.cls = ResourceClass::ConstantBuffer;
        buf.format = DataFormat::Uint32;
        buf.num_components = 1;
        buf.binding = 3;
        buf.stride = 4;
        buf.sgpr_base = 8;
        rt.resources.push_back(buf);
    }
    ComputeShaderConfig config;
    config.user_sgprs.resize(12);   // s8..s11 V# are entry-time user data
    const std::vector<uint32_t> prologue = {
        0x7e000280u,   // v_mov_b32 v0, 0 (data, low dword)
        0x7e020283u,   // v_mov_b32 v1, 3 (data, high dword)
        0x7e040280u,   // v_mov_b32 v2, 0 (VADDR: the idxen element index)
    };
    // swap_x2 was tried as the same-shape control first, but its separately
    // guarded lowering needs fuller backing than this bare entry provides. The
    // idxen 32-bit add -- the control BufferAtomicX2Refuse compiles over this
    // same table and prologue -- proves the harness instead.
    expect_compiles(program(prologue, {add[0], add[1]}), 0xA0F5ull,
                    "control: same-shape 32-bit add over the same entry", &rt, config);
    expect_gap_refusal(program(prologue, {subx2[0], subx2[1]}), 0xA0F6ull, 3,
                       {subx2[0], subx2[1]}, Rdna2Format::MUBUF, 0x53u, &rt,
                       config);
    expect_gap_refusal(program(prologue, {incx2[0], incx2[1]}), 0xA0F7ull, 3,
                       {incx2[0], incx2[1]}, Rdna2Format::MUBUF, 0x5cu, &rt,
                       config);
    expect_gap_refusal(program(prologue, {decx2[0], decx2[1]}), 0xA0F8ull, 3,
                       {decx2[0], decx2[1]}, Rdna2Format::MUBUF, 0x5du, &rt,
                       config);
}

// Unlowered program-counter and code-end operations must refuse fail-visibly.
// s_swappc_b64 swaps the program counter with a register pair -- control flow
// prosper cannot model straight-line. s_code_end raises an illegal-instruction
// trap if executed; it is end-of-buffer padding for debug tools, normally
// placed after s_endpgm where the walk never reaches it. Reached in
// straight-line code, dropping it as a no-op would silently run past a trap,
// so it must refuse. All words below are llvm-mc gfx1030 round-tripped.
// Controls are s_mov_b32 (SOP1, lowered) with swappc's SDST/SSRC0 fields, and
// s_nop (SOPP no-op) with code_end's SIMM16. WHEN a lowering lands for either,
// ITS CASE GOES RED; replace it with an execution test of the new lowering.
TEST(GapOpcodeRefusals, SwapPcCodeEndRefuse) {
    static const uint32_t swappc[1] = {0xbe802102u};
    static const uint32_t codeend[1] = {0xbf9f0000u};
    {
        const Rdna2Inst dec = rdna2_decode_one(swappc, 1);
        EXPECT_EQ(dec.fmt, Rdna2Format::SOP1);
        EXPECT_EQ(dec.opcode, 0x21u);
        EXPECT_EQ(dec.len_dwords, 1u);
    }
    {
        const Rdna2Inst dec = rdna2_decode_one(codeend, 1);
        EXPECT_EQ(dec.fmt, Rdna2Format::SOPP);
        EXPECT_EQ(dec.opcode, 0x1fu);
        EXPECT_EQ(dec.len_dwords, 1u);
    }

    const std::vector<uint32_t> sprologue = {
        0xbe810387u,   // s_mov_b32 s1, 7
        0xbe800301u,   // s_mov_b32 s0, s1
        0xbe820301u,   // s_mov_b32 s2, s1 (swappc source pair base)
        0xbe830301u,   // s_mov_b32 s3, s1
    };
    static const uint32_t movb[1] = {0xbe800302u};   // s_mov_b32 s0, s2: swappc's fields
    expect_compiles(program(sprologue, {movb[0]}), 0xA0D8ull,
                    "control: s_mov_b32 in the swappc slot");
    expect_gap_refusal(program(sprologue, {swappc[0]}), 0xA0D9ull, 4,
                       {swappc[0]}, Rdna2Format::SOP1, 0x21u);
    expect_compiles(program(kVop3Prologue, {0xbf800000u}), 0xA0DAull,
                    "control: s_nop in the code-end slot");
    expect_gap_refusal(program(kVop3Prologue, {codeend[0]}), 0xA0DBull, 4,
                       {codeend[0]}, Rdna2Format::SOPP, 0x1fu);
}

// Unlowered signed scalar bitfield-extracts and FP-mode setters must refuse
// fail-visibly. s_bfe_i64 and s_bfe_i32 need a signed extract lowering (only
// the unsigned s_bfe_u64 and s_bfe_u32 are lowered); s_denorm_mode and
// s_round_mode need in-shader FP-mode changes, which are not modeled (only the
// dispatch-time PGM_RSRC1 mode is). All words below are llvm-mc gfx1030
// round-tripped. Controls are the unsigned SOP2 siblings (same operand fields,
// only the opcode differs) and s_nop (SOPP no-op, same SIMM16). WHEN a
// lowering lands for any of the four, ITS CASE GOES RED; replace it with an
// execution test of the new lowering.
TEST(GapOpcodeRefusals, Bfe64ModeRefuse) {
    static const uint32_t bfei[1] = {0x95000402u};   // s_bfe_i64 s[0:1], s[2:3], s4
    static const uint32_t bfei32[1] = {0x94000402u};   // s_bfe_i32 s0, s2, s4
    static const uint32_t denorm[1] = {0xbfa50000u};
    static const uint32_t round[1] = {0xbfa40000u};
    {
        const Rdna2Inst dec = rdna2_decode_one(bfei, 1);
        EXPECT_EQ(dec.fmt, Rdna2Format::SOP2);
        EXPECT_EQ(dec.len_dwords, 1u);
    }
    EXPECT_EQ(rdna2_decode_one(bfei, 1).opcode, 0x2au);
    EXPECT_EQ(rdna2_decode_one(bfei32, 1).fmt, Rdna2Format::SOP2);
    EXPECT_EQ(rdna2_decode_one(bfei32, 1).opcode, 0x28u);
    for (const uint32_t* words : {denorm, round}) {
        const Rdna2Inst dec = rdna2_decode_one(words, 1);
        EXPECT_EQ(dec.fmt, Rdna2Format::SOPP);
        EXPECT_EQ(dec.len_dwords, 1u);
    }
    EXPECT_EQ(rdna2_decode_one(denorm, 1).opcode, 0x25u);
    EXPECT_EQ(rdna2_decode_one(round, 1).opcode, 0x24u);

    const std::vector<uint32_t> sprologue = {
        0xbe810387u,   // s_mov_b32 s1, 7
        0xbe800301u,   // s_mov_b32 s0, s1
        0xbe820301u,   // s_mov_b32 s2, s1
        0xbe830301u,   // s_mov_b32 s3, s1
        0xbe840301u,   // s_mov_b32 s4, s1
    };
    static const uint32_t bfeu[1] = {0x94800402u};     // s_bfe_u64 s[0:1], s[2:3], s4 (lowered)
    static const uint32_t bfeu32[1] = {0x93800402u};   // s_bfe_u32 s0, s2, s4 (lowered)
    expect_compiles(program(sprologue, {bfeu[0]}), 0xA110ull,
                    "control: s_bfe_u64 in the bfe_i64 slot");
    expect_gap_refusal(program(sprologue, {bfei[0]}), 0xA111ull, 5, {bfei[0]},
                       Rdna2Format::SOP2, 0x2au);
    expect_compiles(program(sprologue, {bfeu32[0]}), 0xA112ull,
                    "control: s_bfe_u32 in the bfe_i32 slot");
    expect_compiles(program(sprologue, {bfei32[0]}), 0xA116ull,
                    "control: s_bfe_i32 in the bfe_i64 slot");

    static const uint32_t nop[1] = {0xbf800000u};
    expect_compiles(program(kVop3Prologue, {nop[0]}), 0xA113ull,
                    "control: s_nop in the mode slot");
    expect_gap_refusal(program(kVop3Prologue, {denorm[0]}), 0xA114ull, 4,
                       {denorm[0]}, Rdna2Format::SOPP, 0x25u);
    expect_gap_refusal(program(kVop3Prologue, {round[0]}), 0xA115ull, 4,
                       {round[0]}, Rdna2Format::SOPP, 0x24u);
}

// Unlowered end-of-program variants must refuse fail-visibly. Only the exact
// s_endpgm word terminates a stream (rdna2_decode.cpp S_ENDPGM); the saved
// and ordered forms fall through to the SOPP reject. Accepting either as a
// plain terminator would silently drop its ordering/save semantics. All words
// below are llvm-mc gfx1030 round-tripped. The control is s_endpgm in the
// same slot, which terminates cleanly. WHEN a lowering lands for either
// variant, ITS CASE GOES RED; replace it with an execution test of the new
// lowering.
TEST(GapOpcodeRefusals, EndpgmVariantRefuse) {
    static const uint32_t saved[1] = {0xbf9b0000u};
    static const uint32_t ordered[1] = {0xbf9e0000u};
    for (const uint32_t* words : {saved, ordered}) {
        const Rdna2Inst dec = rdna2_decode_one(words, 1);
        EXPECT_EQ(dec.fmt, Rdna2Format::SOPP);
        EXPECT_EQ(dec.len_dwords, 1u);
        EXPECT_FALSE(dec.is_end) << "variants must not terminate the walk";
    }
    EXPECT_EQ(rdna2_decode_one(saved, 1).opcode, 0x1bu);
    EXPECT_EQ(rdna2_decode_one(ordered, 1).opcode, 0x1eu);

    static const uint32_t endpgm[1] = {0xbf810000u};
    EXPECT_TRUE(rdna2_decode_one(endpgm, 1).is_end) << "the control is the real terminator";
    expect_compiles(program(kVop3Prologue, {endpgm[0]}), 0xA120ull,
                    "control: s_endpgm terminates in the variant slot");
    expect_gap_refusal(program(kVop3Prologue, {saved[0]}), 0xA121ull, 4, {saved[0]},
                       Rdna2Format::SOPP, 0x1bu);
    expect_gap_refusal(program(kVop3Prologue, {ordered[0]}), 0xA122ull, 4, {ordered[0]},
                       Rdna2Format::SOPP, 0x1eu);
}

// Unlowered SOPK immediate-hardware-register write must refuse fail-visibly.
// s_setreg_imm32_b32 (SOPK 0x15) has no lowering: the SOPK switch admits only
// the s_setreg_b32 full flat-scratch-base form (0x13). Accepting it would
// silently drop a hardware-register write. The refused word names the same
// hwreg as the control (HW_REG_FLAT_SCR_LO, offset 0, width 32), so only the
// opcode differs -- plus the data dword 0x15 requires -- and a lowering that
// extends the flat-scratch admission to 0x15 turns this arm red. The record's
// words field prints the trailing literal as 00000000 (#4483), so only its
// first word is asserted. WHEN a lowering lands, THIS ARM GOES RED; replace
// it with an execution test of the new lowering.
TEST(GapOpcodeRefusals, SetregImm32Refuse) {
    // s_setreg_imm32_b32 hwreg(HW_REG_FLAT_SCR_LO), 1
    static const uint32_t setimm[2] = {0xba80f814u, 0x00000001u};
    {
        const Rdna2Inst dec = rdna2_decode_one(setimm, 2);
        EXPECT_EQ(dec.fmt, Rdna2Format::SOPK);
        EXPECT_EQ(dec.opcode, 0x15u);
        EXPECT_EQ(dec.len_dwords, 2u);
    }
    // s_setreg_b32 s0, hwreg(20,0,31): full FLAT_SCRATCH_LO base write,
    // the exact form sopk_sets_full_flat_scratch_base admits (id 20,
    // offset 0, width-1 31 -> simm 0xF814).
    static const uint32_t setreg[1] = {0xb980f814u};
    {
        const Rdna2Inst dec = rdna2_decode_one(setreg, 1);
        EXPECT_EQ(dec.fmt, Rdna2Format::SOPK);
        EXPECT_EQ(dec.opcode, 0x13u);
    }

    const std::vector<uint32_t> sprologue = {
        0xbe810387u,   // s_mov_b32 s1, 7
        0xbe800301u,   // s_mov_b32 s0, s1
    };
    expect_compiles(program(sprologue, {setreg[0]}), 0xA130ull,
                    "control: s_setreg_b32 full flat-scratch base");
    const std::vector<uint32_t> refused_code = program(sprologue, {setimm[0], setimm[1]});
    const std::vector<uint32_t> refused = compile(refused_code, 0xA131ull);
    EXPECT_TRUE(refused.empty()) << "s_setreg_imm32_b32 must refuse";
    {
        RejectRecord r = parse_reject(last_terminal_reject_reason(0xA131ull));
        EXPECT_EQ(r.tag, "recompile-reject");
        EXPECT_EQ(r.fields["mode"], "unresolved-operand");
        EXPECT_EQ(r.fields["pc"], "2") << "the reject must name the gap pc";
        EXPECT_EQ(r.fields["fmt"], std::to_string(static_cast<int>(Rdna2Format::SOPK)));
        EXPECT_EQ(r.fields["op"], "0x15");
        EXPECT_EQ(r.fields["len"], "2");
        EXPECT_EQ(r.fields["words"].substr(0, 8), hex(setimm[0], false))
            << "the record names the refused word (its literal prints as 0, #4483)";
        EXPECT_EQ(r.fields["sh"],
                  hex(refused_code[0], false) + "/" + std::to_string(refused_code.size()));
    }
}

// Deferred 32-bit MUBUF atomics must refuse fail-visibly. csub/dec/inc do
// mem = mem OP VDATA with wrap/conditional semantics the generic atomic shape
// does not cover (rdna2_emit_alu.cpp names all three as deferred). All words
// below are llvm-mc gfx1030 round-tripped in the same idxen form (VDATA v0,
// VADDR v2). The control is buffer_atomic_add with those same fields over the
// same entry (lowered); each pair differs only in the opcode. WHEN a
// lowering lands for any of the three, ITS CASE GOES RED; replace it with an
// execution test of the new lowering.
TEST(GapOpcodeRefusals, BufferAtomicDeferred32Refuse) {
    // buffer_atomic_{csub,dec,inc,add} v0, v2, s[8:11], 0 idxen
    static const uint32_t csub[2] = {0xe0d02000u, 0x80020002u};
    static const uint32_t dec[2] = {0xe0f42000u, 0x80020002u};
    static const uint32_t inc[2] = {0xe0f02000u, 0x80020002u};
    static const uint32_t add[2] = {0xe0c82000u, 0x80020002u};
    for (const uint32_t* words : {csub, dec, inc, add}) {
        const Rdna2Inst d = rdna2_decode_one(words, 2);
        EXPECT_EQ(d.fmt, Rdna2Format::MUBUF);
        EXPECT_EQ(d.len_dwords, 2u);
    }
    EXPECT_EQ(rdna2_decode_one(csub, 2).opcode, 0x34u);
    EXPECT_EQ(rdna2_decode_one(dec, 2).opcode, 0x3du);
    EXPECT_EQ(rdna2_decode_one(inc, 2).opcode, 0x3cu);
    EXPECT_EQ(rdna2_decode_one(add, 2).opcode, 0x32u);

    ShaderResourceTable rt;
    {
        ShaderResource buf{};
        buf.cls = ResourceClass::ConstantBuffer;
        buf.format = DataFormat::Uint32;
        buf.num_components = 1;
        buf.binding = 3;
        buf.stride = 4;
        buf.sgpr_base = 8;
        rt.resources.push_back(buf);
    }
    ComputeShaderConfig config;
    config.user_sgprs.resize(12);   // s8..s11 V# are entry-time user data
    const std::vector<uint32_t> prologue = {
        0x7e000280u,   // v_mov_b32 v0, 0 (VDATA: the atomic's data)
        0x7e020283u,   // v_mov_b32 v1, 3 (unused; keeps the gap at pc 3)
        0x7e040280u,   // v_mov_b32 v2, 0 (VADDR: the idxen element index)
    };
    expect_compiles(program(prologue, {add[0], add[1]}), 0xA100ull,
                    "control: buffer_atomic_add with the refused words' fields",
                    &rt, config);
    expect_gap_refusal(program(prologue, {csub[0], csub[1]}), 0xA101ull, 3,
                       {csub[0], csub[1]}, Rdna2Format::MUBUF, 0x34u, &rt,
                       config);
    expect_gap_refusal(program(prologue, {dec[0], dec[1]}), 0xA102ull, 3,
                       {dec[0], dec[1]}, Rdna2Format::MUBUF, 0x3du, &rt,
                       config);
    expect_gap_refusal(program(prologue, {inc[0], inc[1]}), 0xA103ull, 3,
                       {inc[0], inc[1]}, Rdna2Format::MUBUF, 0x3cu, &rt,
                       config);
}

// Unlowered f64 transcendental VOP1 must refuse fail-visibly. v_rcp_f64,
// v_rsq_f64 and v_sqrt_f64 need f64 reciprocal/root lowering, which does not
// exist (f16/f32 siblings are lowered); accepting them would silently compute
// in the wrong precision. All words below are llvm-mc gfx1030 round-tripped.
// The control is v_rcp_f32 in the same slot, which is lowered. WHEN an f64
// lowering lands, ITS CASE GOES RED; replace it with an execution test of
// the new lowering.
TEST(GapOpcodeRefusals, VopF64TranscendentalRefuse) {
    static const uint32_t rcp[1] = {0x7e005f02u};
    static const uint32_t rsq[1] = {0x7e006302u};
    static const uint32_t sqrt[1] = {0x7e006902u};
    static const uint32_t control[1] = {0x7e005501u};
    for (const uint32_t* words : {rcp, rsq, sqrt, control}) {
        const Rdna2Inst dec = rdna2_decode_one(words, 1);
        EXPECT_EQ(dec.fmt, Rdna2Format::VOP1);
        EXPECT_EQ(dec.len_dwords, 1u);
    }
    EXPECT_EQ(rdna2_decode_one(rcp, 1).opcode, 0x2fu);
    EXPECT_EQ(rdna2_decode_one(rsq, 1).opcode, 0x31u);
    EXPECT_EQ(rdna2_decode_one(sqrt, 1).opcode, 0x34u);
    EXPECT_EQ(rdna2_decode_one(control, 1).opcode, 0x2au);

    const std::vector<uint32_t> prologue = {
        0x7e0402f0u,   // v_mov_b32 v2, 0.5 (f64 source low)
        0x7e060280u,   // v_mov_b32 v3, 0 (f64 source high)
        0x7e0202f0u,   // v_mov_b32 v1, 0.5 (f32 control source)
    };
    expect_compiles(program(prologue, {control[0]}), 0xA0C0ull,
                    "control: v_rcp_f32 in the f64 slot");
    expect_gap_refusal(program(prologue, {rcp[0]}), 0xA0C1ull, 3, {rcp[0]},
                       Rdna2Format::VOP1, 0x2fu);
    expect_gap_refusal(program(prologue, {rsq[0]}), 0xA0C2ull, 3, {rsq[0]},
                       Rdna2Format::VOP1, 0x31u);
    expect_gap_refusal(program(prologue, {sqrt[0]}), 0xA0C3ull, 3, {sqrt[0]},
                       Rdna2Format::VOP1, 0x34u);
}

// Unlowered fused-multiply-add-with-scale division helpers must refuse
// fail-visibly. v_div_fmas_f32/f64 need the scaled-FMA division lowering,
// which does not exist (only v_div_fixup_f32 is lowered, #4391); accepting
// one would silently compute an unscaled multiply-add. All words below are
// llvm-mc gfx1030 round-tripped. The control is v_div_fixup_f32 in the same
// slot, which is lowered. WHEN a lowering lands, ITS CASE GOES RED; replace
// it with an execution test of the new lowering.
TEST(GapOpcodeRefusals, DivFmasRefuse) {
    static const uint32_t fmas32[2] = {0xd56f0000u, 0x040e0501u};
    static const uint32_t fmas64[2] = {0xd5700000u, 0x041a0902u};
    static const uint32_t fixup32[2] = {0xd55f0000u, 0x040e0501u};
    for (const uint32_t* words : {fmas32, fmas64, fixup32}) {
        const Rdna2Inst dec = rdna2_decode_one(words, 2);
        EXPECT_EQ(dec.fmt, Rdna2Format::VOP3);
        EXPECT_EQ(dec.len_dwords, 2u);
    }
    EXPECT_EQ(rdna2_decode_one(fmas32, 2).opcode, 0x16fu);
    EXPECT_EQ(rdna2_decode_one(fmas64, 2).opcode, 0x170u);
    EXPECT_EQ(rdna2_decode_one(fixup32, 2).opcode, 0x15fu);

    const std::vector<uint32_t> prologue = {
        0x7e020281u,   // v_mov_b32 v1, 1
        0x7e040282u,   // v_mov_b32 v2, 2
        0x7e060283u,   // v_mov_b32 v3, 3
        0x7e080280u,   // v_mov_b32 v4, 0
        0x7e0a0281u,   // v_mov_b32 v5, 1
        0x7e0c0282u,   // v_mov_b32 v6, 2
        0x7e0e0283u,   // v_mov_b32 v7, 3
    };
    expect_compiles(program(prologue, {fixup32[0], fixup32[1]}), 0xA0D0ull,
                    "control: v_div_fixup_f32 in the fmas slot");
    expect_gap_refusal(program(prologue, {fmas32[0], fmas32[1]}), 0xA0D1ull, 7,
                       {fmas32[0], fmas32[1]}, Rdna2Format::VOP3, 0x16fu);
    expect_gap_refusal(program(prologue, {fmas64[0], fmas64[1]}), 0xA0D2ull, 7,
                       {fmas64[0], fmas64[1]}, Rdna2Format::VOP3, 0x170u);
}

// Unlowered scalar miscellany must refuse fail-visibly. s_cmovk_i32 (an SCC-conditional move,
// D = SCC ? sext(SIMM16) : D -- ordinary scalar ALU that simply has no case in the SOPK switch
// yet), s_getreg_b32 (a hardware-register read), s_call_b64 (a call) and s_rfe_b64 (an
// exception return) all reach the emitter's default arm; the last three are control flow or
// driver state that accepting would invent. All words below are llvm-mc gfx1030
// round-tripped. Controls are s_movk_i32 (SOPK, lowered) and s_mov_b32
// (SOP1, lowered) in matching slots. WHEN a lowering lands for any of the
// four, ITS CASE GOES RED; replace it with an execution test of the new
// lowering.
TEST(GapOpcodeRefusals, ScalarMiscRefuse) {
    const std::vector<uint32_t> sprologue = {
        0xbe810387u,   // s_mov_b32 s1, 7
        0xbe800301u,   // s_mov_b32 s0, s1
    };
    auto sprog = [&](std::vector<uint32_t> inst) {
        std::vector<uint32_t> code = sprologue;
        code.insert(code.end(), inst.begin(), inst.end());
        code.push_back(kEndpgm);
        return code;
    };
    // Controls first: the lowering siblings compile in these exact slots.
    static const uint32_t movk[1] = {0xb0001234u};   // s_movk_i32 s0, 0x1234
    {
        const Rdna2Inst dec = rdna2_decode_one(movk, 1);
        EXPECT_EQ(dec.fmt, Rdna2Format::SOPK);
        EXPECT_EQ(dec.opcode, 0x00u);
    }
    expect_compiles(sprog({movk[0]}), 0xA0B0ull, "control: s_movk_i32");
    static const uint32_t movb[1] = {0xbe800301u};   // s_mov_b32 s0, s1
    expect_compiles(sprog({movb[0]}), 0xA0B1ull, "control: s_mov_b32");

    struct Case {
        std::vector<uint32_t> words;
        Rdna2Format fmt;
        uint32_t opcode;
        uint64_t addr;
    };
    // s_setreg_imm32_b32 (SOPK 0x15, words 0xba801234 + literal) is deliberately
    // NOT pinned here: the walk stores its trailing literal outside in.words,
    // so the terminal record prints a zero second dword and the shared
    // word-exact harness cannot assert it. It gets its own record-shape-aware
    // arm once that shape is decided, not an assertion on an artifact.
    const std::vector<Case> cases = {
        {{0xb900f801u}, Rdna2Format::SOPK, 0x12u, 0xA0B3ull},   // s_getreg_b32 s0, hwreg(MODE)
        {{0xbb001234u}, Rdna2Format::SOPK, 0x16u, 0xA0B5ull},   // s_call_b64 s[0:1], 4660
        {{0xbe802200u}, Rdna2Format::SOP1, 0x22u, 0xA0B6ull},   // s_rfe_b64 s[0:1]
    };
    for (const auto& c : cases) {
        const Rdna2Inst dec =
            rdna2_decode_one(c.words.data(), c.words.size());
        EXPECT_EQ(dec.fmt, c.fmt);
        EXPECT_EQ(dec.opcode, c.opcode);
        EXPECT_EQ(dec.len_dwords, (uint32_t)c.words.size());
        expect_gap_refusal(sprog(c.words), c.addr, 2, c.words, c.fmt, c.opcode);
    }
}

// Unlowered float VOP3P dot product must refuse fail-visibly. v_dot2_f32_f16
// needs an f32 pairwise dot lowering, which does not exist (only the integer
// 0x14-0x19 family is lowered in rdna2_dot.cpp); accepting it as the integer
// form would silently compute garbage. All words below are llvm-mc gfx1030
// round-tripped. The control is v_dot2_i32_i16 in the same slot, which is
// lowered. Both use op_sel_hi:[0,0,0] so neither touches the decoder's VOP3P
// modifier gate and the refusal is the missing lowering itself; the
// realistic default-op_sel_hi encoding of 0x13 is refused earlier, by that
// gate in rdna2_decode.cpp, so a float-dot lowering also has to model it.
// V_FMA_MIX_F32/MIXLO/HI need no pins: already lowered, #273. V_SUB_CO_U32 (VOP3 0x310) is
// lowered too. V_INTERP_P1LL/P1LV/P2_F16 (VOP3 0x342/0x343/0x35a) are RDNA2 instructions with
// no lowering yet; they are fragment-stage and want their own arm. WHEN a float-dot lowering
// lands, THIS ARM GOES RED; replace it with an execution test of the new lowering.
TEST(GapOpcodeRefusals, Dot2F32Refuse) {
    // v_dot2_{f32_f16,i32_i16} v0, v1, v2, v3 op_sel_hi:[0,0,0]
    static const uint32_t dotf[2] = {0xcc130000u, 0x040e0501u};
    static const uint32_t doti[2] = {0xcc140000u, 0x040e0501u};
    for (const uint32_t* words : {dotf, doti}) {
        const Rdna2Inst dec = rdna2_decode_one(words, 2);
        EXPECT_EQ(dec.fmt, Rdna2Format::VOP3P);
        EXPECT_EQ(dec.len_dwords, 2u);
        EXPECT_FALSE(dec.has_modifier)
            << "the refusal must come from the missing lowering, not the modifier gate";
    }
    EXPECT_EQ(rdna2_decode_one(dotf, 2).opcode, 0x13u);
    EXPECT_EQ(rdna2_decode_one(doti, 2).opcode, 0x14u);

    expect_compiles(program(kVop3Prologue, {doti[0], doti[1]}), 0xA0E0ull,
                    "control: v_dot2_i32_i16 in the float-dot slot");
    expect_gap_refusal(program(kVop3Prologue, {dotf[0], dotf[1]}), 0xA0E1ull, 4,
                       {dotf[0], dotf[1]}, Rdna2Format::VOP3P, 0x13u);
}

// Unlowered 64-bit (x2) MUBUF atomics must refuse fail-visibly.
// buffer_atomic_add_x2/and_x2 need a true qword RMW, which does not exist
// (only swap_x2/or_x2 have separately guarded lowerings, and widening a
// 32-bit atomic in place would be a different operation). All words below
// are llvm-mc gfx1030 round-tripped with the idxen form. The control is the
// 32-bit buffer_atomic_add with the x2 words' operand fields (idxen, VADDR v2,
// data v0) over the same table entry -- only the opcode differs -- and it is
// lowered.
// WHEN an x2 lowering lands, ITS CASE GOES RED; replace it with an execution
// test of the new lowering.
TEST(GapOpcodeRefusals, BufferAtomicX2Refuse) {
    static const uint32_t addx2[2] = {0xe1482000u, 0x80020002u};
    static const uint32_t andx2[2] = {0xe1642000u, 0x80020002u};
    static const uint32_t add[2] = {0xe0c82000u, 0x80020002u};   // add v0, v2, idxen
    for (const uint32_t* words : {addx2, andx2, add}) {
        const Rdna2Inst dec = rdna2_decode_one(words, 2);
        EXPECT_EQ(dec.fmt, Rdna2Format::MUBUF);
        EXPECT_EQ(dec.len_dwords, 2u);
    }
    EXPECT_EQ(rdna2_decode_one(addx2, 2).opcode, 0x52u);
    EXPECT_EQ(rdna2_decode_one(andx2, 2).opcode, 0x59u);
    EXPECT_EQ(rdna2_decode_one(add, 2).opcode, 0x32u);

    ShaderResourceTable rt;
    {
        ShaderResource buf{};
        buf.cls = ResourceClass::ConstantBuffer;
        buf.format = DataFormat::Uint32;
        buf.num_components = 1;
        buf.binding = 3;
        buf.stride = 4;
        buf.sgpr_base = 8;
        rt.resources.push_back(buf);
    }
    ComputeShaderConfig config;
    config.user_sgprs.resize(12);   // s8..s11 V# are entry-time user data
    const std::vector<uint32_t> prologue = {
        0x7e000280u,   // v_mov_b32 v0, 0 (data, low dword)
        0x7e020283u,   // v_mov_b32 v1, 3 (data, high dword of the x2 forms)
        0x7e040280u,   // v_mov_b32 v2, 0 (idxen element index)
    };
    expect_compiles(program(prologue, {add[0], add[1]}), 0xA0F0ull,
                    "control: 32-bit buffer_atomic_add over the same entry",
                    &rt, config);
    expect_gap_refusal(program(prologue, {addx2[0], addx2[1]}), 0xA0F1ull, 3,
                       {addx2[0], addx2[1]}, Rdna2Format::MUBUF, 0x52u, &rt,
                       config);
    expect_gap_refusal(program(prologue, {andx2[0], andx2[1]}), 0xA0F2ull, 3,
                       {andx2[0], andx2[1]}, Rdna2Format::MUBUF, 0x59u, &rt,
                       config);
}

// Unlowered SOPP halt/kill terminators must refuse fail-visibly. s_sethalt 1
// (debug halt), s_setkill 1 (kill the wave) and s_sendmsghalt (message + halt,
// regardless of its immediate) have no lowering in the per-invocation model --
// accepting any of them as a no-op would silently execute past a guest-visible
// termination. The imm-0 forms of s_sethalt/s_setkill (resume / do not kill)
// ARE hardware no-ops, so the terminating imm-1 forms are pinned instead
// (llvm-mc gfx1030: 0xbf8d0001 = s_sethalt 1, 0xbf8b0001 = s_setkill 1). The
// control is s_nop in the same slot, which is a documented no-op and compiles.
// WHEN a lowering lands for any of the three, ITS CASE GOES RED; replace it
// with an execution test of the new lowering.
TEST(GapOpcodeRefusals, SoppHaltKillRefuse) {
    static const uint32_t kNop = 0xbf800000u;
    {
        const Rdna2Inst dec = rdna2_decode_one(&kNop, 1);
        EXPECT_EQ(dec.fmt, Rdna2Format::SOPP);
        EXPECT_EQ(dec.opcode, 0x00u);
    }
    expect_compiles(program(kVop3Prologue, {kNop}), 0xA080ull,
                    "control: s_nop in the halt slot");
    for (const auto [word, opcode, addr] :
         {std::tuple<uint32_t, uint32_t, uint64_t>{0xbf8d0001u, 0x0du, 0xA081ull},
          {0xbf8b0001u, 0x0bu, 0xA082ull},
          {0xbf910000u, 0x11u, 0xA083ull}}) {
        const Rdna2Inst dec = rdna2_decode_one(&word, 1);
        EXPECT_EQ(dec.fmt, Rdna2Format::SOPP);
        EXPECT_EQ(dec.opcode, opcode);
        EXPECT_EQ(dec.len_dwords, 1u);
        expect_gap_refusal(program(kVop3Prologue, {word}), addr, 4, {word},
                           Rdna2Format::SOPP, opcode);
    }
}

// Unlowered 64-bit DS (LDS) atomics must refuse fail-visibly. ds_add_u64 (0x40) and ds_or_b64
// (0x4a) are outside the compute DS opcode allowlist in rdna2_emit_alu.cpp; the LDS model is a
// Workgroup uint32 array, so a lowering needs a 64-bit atomic view (Int64Atomics) or a two-dword
// compare-exchange loop. Words below are llvm-mc gfx1030 round-tripped. The control is ds_add_u32
// (0x00) with identical operand fields, which the recompiler lowers as an LDS atomic add.
// WHEN a 64-bit LDS lowering lands, ITS CASE GOES RED; replace it with an
// execution test of the new lowering.
TEST(GapOpcodeRefusals, Ds64Refuse) {
    static const uint32_t add_u64[2] = {0xd9000000u, 0x00000100u};
    static const uint32_t or_b64[2] = {0xd9280000u, 0x00000100u};
    static const uint32_t add_u32[2] = {0xd8000000u, 0x00000100u};
    for (const uint32_t* words : {add_u64, or_b64, add_u32}) {
        const Rdna2Inst dec = rdna2_decode_one(words, 2);
        EXPECT_EQ(dec.fmt, Rdna2Format::DS);
        EXPECT_EQ(dec.len_dwords, 2u);
    }
    EXPECT_EQ(rdna2_decode_one(add_u64, 2).opcode, 0x40u);
    EXPECT_EQ(rdna2_decode_one(or_b64, 2).opcode, 0x4au);
    EXPECT_EQ(rdna2_decode_one(add_u32, 2).opcode, 0x00u);

    const std::vector<uint32_t> prologue = {
        0x7e0002f0u,   // v_mov_b32 v0, 0.5 (address)
        0x7e0202f0u,   // v_mov_b32 v1, 0.5 (data)
        0x7e040280u,   // v_mov_b32 v2, 0 (data high half)
    };
    expect_compiles(program(prologue, {add_u32[0], add_u32[1]}), 0xA090ull,
                    "control: ds_add_u32 in the 64-bit slot");
    expect_gap_refusal(program(prologue, {add_u64[0], add_u64[1]}), 0xA091ull, 3,
                       {add_u64[0], add_u64[1]}, Rdna2Format::DS, 0x40u);
    expect_gap_refusal(program(prologue, {or_b64[0], or_b64[1]}), 0xA092ull, 3,
                       {or_b64[0], or_b64[1]}, Rdna2Format::DS, 0x4au);
}

// Unlowered DS_WRXCHG2_RTN (two-address exchange returning both prior dwords/qwords) must refuse
// fail-visibly. 0x2e/0x6e are outside the compute DS allowlist in rdna2_emit_alu.cpp, which
// admits the single-address ds_wrxchg_rtn_b32 (0x2d, an OpAtomicExchange) and write2/read2, but
// not the paired exchange; a lowering is two OpAtomicExchange calls with the equal-offset
// single-access rule write2 already applies. Words below are llvm-mc gfx1030 round-tripped. Each
// control is the write2 sibling with IDENTICAL operand fields (ds_write2_b32 v2, v3, v4 and
// ds_write2_b64 v4, v[5:6], v[7:8]), so only the opcode differs. WHEN an exchange lowering
// lands, ITS CASE GOES RED; replace it with an execution test of the new lowering.
TEST(GapOpcodeRefusals, DsWrxchg2Refuse) {
    static const uint32_t xchg2_b32[2] = {0xd8b80000u, 0x00040302u};
    static const uint32_t xchg2_b64[2] = {0xd9b80000u, 0x00070504u};
    static const uint32_t write2[2] = {0xd8380000u, 0x00040302u};
    static const uint32_t write2_b64[2] = {0xd9380000u, 0x00070504u};
    for (const uint32_t* words : {xchg2_b32, xchg2_b64, write2, write2_b64}) {
        const Rdna2Inst dec = rdna2_decode_one(words, 2);
        EXPECT_EQ(dec.fmt, Rdna2Format::DS);
        EXPECT_EQ(dec.len_dwords, 2u);
    }
    EXPECT_EQ(rdna2_decode_one(xchg2_b32, 2).opcode, 0x2eu);
    EXPECT_EQ(rdna2_decode_one(xchg2_b64, 2).opcode, 0x6eu);
    EXPECT_EQ(rdna2_decode_one(write2, 2).opcode, 0x0eu);
    EXPECT_EQ(rdna2_decode_one(write2_b64, 2).opcode, 0x4eu);

    const std::vector<uint32_t> prologue = {
        0x7e0002f0u,   // v_mov_b32 v0, 0.5
        0x7e0202f0u,   // v_mov_b32 v1, 0.5
        0x7e0402f0u,   // v_mov_b32 v2, 0.5
        0x7e0602f0u,   // v_mov_b32 v3, 0.5
        0x7e0802f0u,   // v_mov_b32 v4, 0.5
        0x7e0a02f0u,   // v_mov_b32 v5, 0.5
        0x7e0c02f0u,   // v_mov_b32 v6, 0.5
        0x7e0e02f0u,   // v_mov_b32 v7, 0.5
        0x7e1002f0u,   // v_mov_b32 v8, 0.5
    };
    expect_compiles(program(prologue, {write2[0], write2[1]}), 0xA0A0ull,
                    "control: ds_write2_b32 with the b32 exchange's operand fields");
    expect_compiles(program(prologue, {write2_b64[0], write2_b64[1]}), 0xA0A3ull,
                    "control: ds_write2_b64 with the b64 exchange's operand fields");
    expect_gap_refusal(program(prologue, {xchg2_b32[0], xchg2_b32[1]}), 0xA0A1ull,
                       9, {xchg2_b32[0], xchg2_b32[1]}, Rdna2Format::DS, 0x2eu);
    expect_gap_refusal(program(prologue, {xchg2_b64[0], xchg2_b64[1]}), 0xA0A2ull,
                       9, {xchg2_b64[0], xchg2_b64[1]}, Rdna2Format::DS, 0x6eu);
}

// Fragment IMAGE_LOAD_MIP on a multi-level resource. The words are the live GTA V 2D packet
// (test_dynfetch_fold.cpp): mip address VGPR v2, T# s[20:27]. The level is fetched in
// test_texture_mip_render.
TEST(GapOpcodeRefusals, ImageLoadMipMultiLevelTranslatesInAFragment) {
    static const uint32_t w[2] = {0xf0043108u, 0x00050000u};
    static const uint32_t plain[2] = {0xf0003108u, 0x00050000u};
    static const uint32_t exp_mrt0[2] = {0xf800180fu, 0x03020100u};   // exp mrt0 v0-v3 done vm

    auto table = [](uint32_t levels) {
        ShaderResourceTable rt;
        ShaderResource texture{};
        texture.cls = ResourceClass::Texture;
        texture.binding = 4;
        texture.img_dim = 1;
        texture.width = texture.height = 8;
        texture.sgpr_base = 20;
        texture.declared_mip_levels = levels;
        texture.proven_zero_mip = true;   // held fixed: only the level count varies
        rt.resources.push_back(texture);
        return rt;
    };
    const std::vector<uint32_t> prologue = {
        0x7e0002f0u,   // v_mov_b32 v0, 0.5
        0x7e0202f0u,   // v_mov_b32 v1, 0.5
        0x7e040281u,   // v_mov_b32 v2, 1 (mip address; never read by the gate)
        0x7e0602f0u,   // v_mov_b32 v3, 0.5
    };
    const ShaderResourceTable multi_rt = table(2u);

    auto with_export = [&](const uint32_t pkg[2]) {
        std::vector<uint32_t> code = prologue;
        code.push_back(pkg[0]);
        code.push_back(pkg[1]);
        code.push_back(exp_mrt0[0]);
        code.push_back(exp_mrt0[1]);
        code.push_back(kEndpgm);
        return code;
    };
    // A draw binds every level the guest declares (test_texture_mip_render fetches them).
    EXPECT_FALSE(recompile_fragment(with_export(w).data(), prologue.size() + 5u, &multi_rt).empty())
        << "fragment IMAGE_LOAD_MIP on a multi-level resource";
    const ShaderResourceTable single_rt = table(1u);
    EXPECT_FALSE(
        recompile_fragment(with_export(w).data(), prologue.size() + 5u, &single_rt).empty())
        << "control: identical IMAGE_LOAD_MIP against a single-level, proven-zero-mip resource";
    EXPECT_FALSE(
        recompile_fragment(with_export(plain).data(), prologue.size() + 5u, &multi_rt).empty())
        << "control: fragment plain IMAGE_LOAD with identical fields";
}

// IMAGE_STORE_MIP on a genuinely multi-level storage image must refuse
// fail-visibly. Words below are the live GTA V NSA 2D packet
// (test_dynfetch_fold.cpp): x = v4, y = v3, mip = v5, T# s[12:19]. That packet
// is admitted against a single-level, proven-zero-mip entry (it compiles and
// executes in test_game_compute.cpp), so this arm holds proven_zero_mip fixed
// and its primary control is the identical STORE_MIP against the same entry at
// one level: the refusal is the `declared_mip_levels != 1u` term of the
// storage-image STORE_MIP gate in rdna2_emit_alu.cpp, nothing else. The
// record of an NSA packet (len > 2) must keep the line with the cause and every
// dword, so the pin asserts that record shape. A second control, the consecutive plain IMAGE_STORE (GTA V chain
// `0xf0200108, 0x00020004`, coords [v4,v5], T# s[8:15]), shows the storage path
// itself works. WHEN a multi-level storage-image binding lets the guest mip
// reach the image write, THIS ARM GOES RED; replace it with an execution test.
// (The load-side analogue landed as #3048; no store-side route exists yet.)
TEST(GapOpcodeRefusals, ImageStoreMipMultiLevelRefuses) {
    static const uint32_t w[3] = {0xf024310au, 0x00030004u, 0x00000503u};
    {
        const Rdna2Inst dec = rdna2_decode_one(w, 3);
        EXPECT_EQ(dec.fmt, Rdna2Format::MIMG);
        EXPECT_EQ(dec.opcode, 0x09u);
        EXPECT_EQ(dec.len_dwords, 3u);
    }
    static const uint32_t plain[2] = {0xf0200108u, 0x00020004u};
    {
        const Rdna2Inst dec = rdna2_decode_one(plain, 2);
        EXPECT_EQ(dec.fmt, Rdna2Format::MIMG);
        EXPECT_EQ(dec.opcode, 0x08u);
        EXPECT_EQ(dec.len_dwords, 2u);
    }

    std::vector<uint8_t> backing(8u * 8u * 4u, 0);
    ShaderResourceTable rt;
    {
        ShaderResource image{};
        image.cls = ResourceClass::StorageImage;
        image.binding = 4;
        image.format = DataFormat::Uint32;
        image.num_components = 1;
        image.img_dim = 1;
        image.width = image.height = 8;
        image.depth = 1;
        image.sample_count = 1;
        image.sgpr_base = 12;   // STORE_MIP word1 names s12 as the T# base
        image.declared_mip_levels = 2u;
        image.proven_zero_mip = true;   // held fixed: only the level count varies
        image.gpu_addr = reinterpret_cast<uint64_t>(backing.data());
        image.size = static_cast<uint32_t>(backing.size());
        rt.resources.push_back(image);
    }
    {
        ShaderResource image{};
        image.cls = ResourceClass::StorageImage;
        image.binding = 5;
        image.format = DataFormat::Uint32;
        image.num_components = 1;
        image.img_dim = 1;
        image.width = image.height = 8;
        image.depth = 1;
        image.sample_count = 1;
        image.sgpr_base = 8;    // plain-STORE word1 names s8 as the T# base
        image.gpu_addr = reinterpret_cast<uint64_t>(backing.data());
        image.size = static_cast<uint32_t>(backing.size());
        rt.resources.push_back(image);
    }
    ComputeShaderConfig config;
    config.user_sgprs.resize(20);   // s8..s19 T#s are entry-time user data
    const std::vector<uint32_t> prologue = {
        0x7e0002f0u,   // v_mov_b32 v0, 0.5 (store data)
        0x7e080281u,   // v_mov_b32 v4, 1 (x)
        0x7e0a0280u,   // v_mov_b32 v5, 0 (STORE_MIP mip; plain IMAGE_STORE y)
        0x7e0202f0u,   // v_mov_b32 v1, 0.5
        0x7e040280u,   // v_mov_b32 v2, 0
        0x7e0602f0u,   // v_mov_b32 v3, 0.5 (STORE_MIP y)
    };
    const std::vector<uint32_t> refused =
        compile(program(prologue, {w[0], w[1], w[2]}), 0xA070ull, &rt, config);
    EXPECT_TRUE(refused.empty()) << "NSA IMAGE_STORE_MIP on multi-level must refuse";
    {
        RejectRecord r = parse_reject(last_terminal_reject_reason(0xA070ull));
        // A later address-only line used to replace the cause in this record.
        EXPECT_EQ(r.tag, "recompile-reject") << "the record must keep the line with the cause";
        EXPECT_EQ(r.fields["mode"], "unresolved-operand");
        EXPECT_EQ(r.fields["pc"], "6") << "the reject must name the gap pc";
        const auto& words = r.fields["words"];
        EXPECT_EQ(std::count(words.begin(), words.end(), ','), 2)
            << "the NSA dword is in " << words;
    }
    ShaderResourceTable single_rt = rt;
    single_rt.resources[0].declared_mip_levels = 1u;
    expect_compiles(program(prologue, {w[0], w[1], w[2]}), 0xA071ull,
                    "control: identical IMAGE_STORE_MIP, single-level proven-zero-mip entry",
                    &single_rt, config);
    expect_compiles(program(prologue, {plain[0], plain[1]}), 0xA072ull,
                    "control: consecutive IMAGE_STORE with backed storage entry",
                    &rt, config);
}
