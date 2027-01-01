// ngg_subgroup_abi.hpp -- static admission of a LINKED merged ES+GS NGG program for the subgroup
// shell (#3135 P2, design section 4). Pure analysis over decoded instructions: no SPIR-V, no Vulkan.
//
// The shell supplies exactly the launch state the hardware contract establishes (launch research on
// #3135): s3 (merged wave info, without the GS wave id in [23:16]), s2 (the subgroup's ES vertex
// count [20:12] and primitive count [30:22], nothing else), user SGPRs s8.. from push
// constants, s0:s1 only when the caller knows the user-data address, VGPRs v0..v3/v5/v8, and an
// EXEC the program must write before it reads it. Everything else is refused here, by name:
//
//   ngg-abi-read-s0-s1                 s0:s1 read before written without a known user-data address
//   ngg-abi-read-s2                    a launch s2 read whose demanded bits leave [20:12]/[30:22].
//                                      The RDNA2 ISA's initial-state table names s2 the GS2VS ring
//                                      offset or ordered wave id; Mesa and LLPC read the NGG
//                                      subgroup counts there, and so does guest code (Yakuza
//                                      Kiwami's NGG VS builds its GS_ALLOC_REQ M0 from exactly those
//                                      two fields). CONFIDENCE: MED
//   ngg-abi-read-s3-gs-wave-id         a launch s3 read whose demanded bits include [23:16]
//                                      that can show in what the program does with the result
//   ngg-abi-read-s4-s5                 off-chip LDS base / scratch offset
//   ngg-abi-read-s6-s7                 the GS program address (only the link may use it)
//   ngg-abi-read-undefined-sgpr        any other SGPR (s8+user_sgprs.. included) read before written
//   ngg-abi-read-undefined-vcc / -m0 / -scc / ngg-abi-read-ttmp
//   ngg-abi-unclassified-vector-width  a vector source whose register count is not classified
//   ngg-abi-exec-read-before-write     EXEC (explicitly, or implicitly by a vector instruction)
//   ngg-abi-read-v4                    adjacency offsets 4/5 read before written on the lane
//   ngg-abi-read-v6-v7                 ES user VGPRs read before written on the lane
//   ngg-side-effect                    memory stores/atomics, GDS/GWS/ordered count, scratch
//   ngg-sendmsg-missing                no GS_ALLOC_REQ at all
//   ngg-sendmsg-unsupported            any s_sendmsg/s_sendmsghalt other than GS_ALLOC_REQ (msg 9)
//   ngg-sendmsg-m0-unproven            GS_ALLOC_REQ whose M0 is not written on every path by a
//                                      scalar ALU instruction
//   ngg-export-in-cycle / ngg-export-compressed / ngg-export-target-unsupported /
//   ngg-export-pos1-channels (POS1 other than the layer, z) /
//   ngg-export-duplicate-target / ngg-export-prim-channels / ngg-export-missing-prim /
//   ngg-export-missing-pos0 / ngg-export-too-many-params
//   ngg-abi-control-transfer           s_setpc/s_swappc/s_call/M0-relative moves/subvector loops
//   ngg-abi-cfg-unresolved             a branch target that is not a decoded instruction
//   ngg-abi-undecoded                  an instruction the decoder could not identify
//
// "Read before written" is a MUST analysis over the CFG: a register counts as written only when
// every path from entry writes it. An SGPR from s40 up, or VCC, that only some paths write is admitted
// and reported (`unproven_reads`, NeverLoaded): no launch of this packet loads it, so the other paths
// hold any word at all. V_READLANE and V_WRITELANE name their lane and do not read EXEC; a Wave32
// lane mask, implicit VCC included, is one word. A VGPR counts as written for a lane only through a full-dword
// write while that lane is in EXEC: either under a provably full EXEC, under an EXEC that has only
// narrowed since the write, or under an EXEC restored (s_mov_b64 exec, sP) from a pair that saved
// the EXEC of the write (s_mov_b64 sP, exec or a SAVEEXEC) and was not overwritten since (#3135 P6:
// the compiler's if/else idiom, which Kena's indexed producer uses for v7). A read that this does not
// settle, with no named slot in play, is asked of the word facts (ngg_launch_vgprs.hpp); one they
// cannot settle either is admitted and reported when a path wrote the register in some lanes, for v4
// only while EXEC is narrowed (`unproven_reads`). The read inventory is fail-closed where it is unsure: an unknown scalar
// source width reads two registers, DS data fields are always read, a MIMG address is charged
// through v7, and a vector source whose width is not classified refuses the program. Not
// inventoried: ordinary cross-lane reads (v_readlane, ds_permute, ds_bpermute, permlane) of lanes outside the
// EXEC a definition covered. The bounded named-slot path for v4/v6/v7 is separate: canonical
// inline WRITELANE creates only its matching peer, independently of EXEC, and READLANE must find
// that peer on every path. Ordinary overlapping writers retire slots; full ordinary definitions
// end the named lifetime. Until then, a cross-lane read needs its slot or an all-lane definition,
// never merely a current-EXEC fact. This does not seed any whole launch VGPR. CONFIDENCE: HIGH for
// the named-slot lifetime; MED on the completeness of the legacy 64-bit opcode lists.
#pragma once

#include "gpu/recompiler/ngg_export_record.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_missing_register_reads.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace prosper::gpu {

struct NggSubgroupAbiLaunch {
    uint32_t user_sgprs = 0;   // s8 .. s8+user_sgprs-1 hold user data
    // The waves are Wave32 (VGT_SHADER_STAGES_EN.GS_W32_EN): EXEC is EXEC_LO alone, so
    // s_mov_b32 exec_lo, -1 fills it and a read needs only EXEC_LO defined.
    bool wave32 = false;
    bool user_data_address_known = false;   // s0:s1 hold SPI_SHADER_USER_DATA_ADDR_LO/HI_GS
};

struct NggSubgroupAbiFacts {
    std::string refusal;   // empty when admitted; "reason=<name> pc=<pc> ..."
    std::string reason;   // the bare reason name
    // The SGPR a read-before-write refusal names (ngg-abi-read-*), -1 for any other refusal.
    int refused_sgpr = -1;
    NggExportRecordLayout layout;   // valid only when admitted
    std::vector<uint32_t> alloc_request_pcs;   // every s_sendmsg GS_ALLOC_REQ
    // Admitted reads of v4/v6/v7 under a narrowed EXEC, after a write on some path, that no fact
    // relates to the lanes written: data decides which lanes read. Silent Hill 2 loads v[4:7] in the vertex lanes and stores them
    // in the lanes whose vertex a flag in LDS marks. A program that is right about its own data
    // reads no launch value there; a lane that no write covered reads zero, and the shell reports
    // the site. CONFIDENCE: MED
    std::vector<MissingRegisterRead> unproven_reads;
    bool ok() const { return refusal.empty(); }
};

// `ins` is the complete decoded linked program (rdna2_walk of the linked words).
NggSubgroupAbiFacts analyze_ngg_subgroup_abi(const std::vector<Rdna2Inst>& ins,
                                             const NggSubgroupAbiLaunch& launch);

}   // namespace prosper::gpu
