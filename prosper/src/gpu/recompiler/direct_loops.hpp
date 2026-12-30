// direct_loops.hpp -- loops that go round by way of a flag in a VGPR, with the branch written out.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prosper::gpu {

// The program with each such loop turned into one that branches on what the flag was made from, every
// instruction at its place. Empty when there is none.
//
//          v_mov_b32 F, 0                          v_mov_b32 F, 0
//   head:  v_cmpx_eq_u32 0, F                      s_nop
//          s_cbranch_execz exit                    s_nop
//          body                             body:  body
//          s_cmp_lg_u64 M, 0                       s_cmp_lg_u64 M, 0
//          s_cselect_b64 C, exec, 0                s_cselect_b64 C, exec, 0
//          v_cndmask_b32 F, 3, 0, C                v_cndmask_b32 F, 3, 0, C
//          s_branch head                           s_cbranch_scc1 body
//   exit:  s_mov_b64 exec, S                exit:  s_mov_b64 exec, S
//
// Every lane has the same flag, so the test at the head repeats SCC. A compiler that makes structured
// control flow of any loop leaves this one (Resident Evil Requiem's materials serve one material index
// at a time this way). Behind it nothing shows that each lane has been in the body, and the values
// made there look unwritten.
//
// For a refused program only, so that no accepted module changes.
std::vector<uint32_t> with_direct_loops(const uint32_t* code, size_t dwords, uint32_t wave_size);

}   // namespace prosper::gpu
