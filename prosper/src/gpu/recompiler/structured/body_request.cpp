// body_request.cpp -- a body request handed on whole: to the CFG dispatcher, or back to emit_body.
#include "gpu/recompiler/structured/body_request.hpp"

namespace prosper::gpu::structured {

bool dispatch_body(SpirvCompute& b, RegState& rs, const BodyRequest& q,
                   bool synchronize_lds_fminmax) {
    return emit_cfg_state_machine(b, rs, q.ins, q.safe, q.rt, q.allow_exec_update, q.allow_smem,
                                  q.exp_fn, q.code, q.dwords, q.initial_dispatch_active,
                                  synchronize_lds_fminmax);
}

bool retry_in_barrier_phases(SpirvCompute& b, RegState& rs, const BodyRequest& q) {
    return emit_body(b, rs, q.ins, q.safe, q.rt, q.allow_exec_update, q.allow_smem, q.exp_fn,
                     q.code, q.dwords, &q.dead_masks, q.allow_cfg_dispatcher,
                     /*initial_dispatch_active=*/0, /*force_barrier_phases=*/true);
}

}   // namespace prosper::gpu::structured
