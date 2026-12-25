// Counts one storage image whose first texels are filled from guest bytes on the CPU, and says why
// neither the renderer's image nor a retained one could supply them. Counters only.
#pragma once

#include "diagnostics/transfer_pressure.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "shared/compute/host_image_census.hpp"
#include "shared/compute/storage_materialize_census.hpp"
#include "shared/live/live_compute_bound_resources.hpp"

#include <cstdint>
#include <mutex>

namespace prosper::frontend {

struct StorageLoad {
    uint64_t guest_bytes = 0;   // tightly packed guest texels
    bool renderer_owned = false;
    bool dcc_cache_safe = false;
    bool cache_enabled = false;
};

inline const char* storage_load_reason(const BoundImage& bi, const StorageLoad& load) {
    // A reused allocation is "persistent" too, but its old contents were never a candidate.
    if (bi.persistent) return load.dcc_cache_safe ? "changed-in-guest-memory" : "compressed";
    if (bi.cache_candidate) return "not-in-cache";
    if (load.renderer_owned) return "renderer-owned";
    if (bi.storage_write_mask) return "partial-write";
    if (!load.dcc_cache_safe) return "compressed";
    return load.cache_enabled ? "format-not-exact" : "small";
}

inline void note_storage_load(const BoundImage& bi, const prosper::gpu::ShaderResource& r,
                              const StorageLoad& load) {
    register_storage_materialize_census();
    host_image_census().note("storage-load", r, load.guest_bytes, storage_load_reason(bi, load));
    auto& c = storage_materialize_counters();
    if (bi.storage_write_mask) {
        c.seed_n.fetch_add(1);
        c.seed_b.fetch_add(load.guest_bytes);
    }
    // detile_surface already reports a direct detile's bytes, and there is no second copy then.
    if (!bi.direct_storage_detile_used)
        prosper::diagnostics::note_transfer(prosper::diagnostics::Transfer::StorageMaterialize,
                                            load.guest_bytes);
    {   // Distinct sources against all copies: how much of this is copying the same image again.
        const std::lock_guard<std::mutex> lock(c.distinct_mutex);
        if (c.distinct.size() < 200000) c.distinct.insert({r.gpu_addr, load.guest_bytes});
    }
    // Why the image cache did not save the copy: it was never asked, it did not hold the image, or
    // it held one whose contents are out of date. Each has another remedy.
    if (bi.persistent) {
        c.persistent_not_skipped.fetch_add(1);
    } else {
        c.not_persistent.fetch_add(1);
        if (bi.cache_candidate) {
            c.candidate_refused.fetch_add(1);
        } else {
            c.not_candidate.fetch_add(1);
            // The renderer owns the image and could not seed it on the GPU, so its pixels came to
            // the CPU and go back to the same device.
            if (load.renderer_owned) {
                c.not_candidate_owned.fetch_add(1);
                seed_refusal_census().note(bi.standalone_seed_decision, load.guest_bytes);
            }
        }
    }
    auto& count = bi.direct_storage_detile_used ? c.direct_n
                  : bi.exact_storage_bytes()    ? c.exact_n
                                                : c.unpack_n;
    auto& bytes = bi.direct_storage_detile_used ? c.direct_b
                  : bi.exact_storage_bytes()    ? c.exact_b
                                                : c.unpack_b;
    count.fetch_add(1);
    bytes.fetch_add(load.guest_bytes);
}

}   // namespace prosper::frontend
