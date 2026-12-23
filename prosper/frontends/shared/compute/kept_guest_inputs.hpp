#pragma once

#include "gpu/resources/shader_resources.hpp"
#include "host/memory/deferred_guest_result.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// What one dispatch reads of guest memory. A range that is one compute result still kept on the GPU
// side (host/memory/deferred_guest_result.hpp) is read where it lies, so reading it copies nothing
// home; anything else is read through the guest's address. The bytes stay readable while this lives.
namespace prosper::frontend {

class KeptGuestInputs {
public:
    struct Bytes {
        const uint8_t* data = nullptr;
        host::GuestResultView result;   // the kept result they are, empty when they are not one
    };

    Bytes read(const gpu::ShaderResource& resource, size_t bytes) {
        if (resource.host_data && resource.host_data_size >= bytes) return {resource.host_data, {}};
        host::GuestResultView view;
        if (host::find_deferred_guest_result(resource.gpu_addr, bytes, view)) {
            owners_.push_back(view.owner);
            return {view.bytes, view};
        }
        return {reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(resource.gpu_addr)), {}};
    }

private:
    std::vector<std::shared_ptr<void>> owners_;
};

// The version of the kept result that is all of [addr, addr+bytes) right now, 0 when there is none.
inline uint64_t kept_result_version(uint64_t addr, uint64_t bytes) {
    host::GuestResultView view;
    return host::find_deferred_guest_result(addr, bytes, view) ? view.version : 0;
}

}   // namespace prosper::frontend
