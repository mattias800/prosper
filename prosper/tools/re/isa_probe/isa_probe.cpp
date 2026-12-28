// isa_probe -- runs a few shader instructions on this machine's AMD GPU and prints what they return.
// Driven by isa_probe.py, which assembles the instructions and formats the words.
//
//   isa_probe <code.bin> <rsrc1 float mode> <hex word>...
//
// The words are taken four at a time, one group per lane: lane i starts with its group in v[1:4] and
// leaves its result in v5.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

namespace {

void check(hsa_status_t status, const char* what) {
    if (status == HSA_STATUS_SUCCESS || status == HSA_STATUS_INFO_BREAK) return;
    const char* text = "?";
    hsa_status_string(status, &text);
    std::fprintf(stderr, "isa_probe: %s: %s\n", what, text);
    std::exit(2);
}

struct Pools {
    hsa_agent_t cpu{}, gpu{};
    hsa_amd_memory_pool_t shared{};
};

hsa_status_t find_agent(hsa_agent_t agent, void* data) {
    auto* pools = static_cast<Pools*>(data);
    hsa_device_type_t type{};
    hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
    if (type == HSA_DEVICE_TYPE_CPU && !pools->cpu.handle) pools->cpu = agent;
    if (type == HSA_DEVICE_TYPE_GPU && !pools->gpu.handle) pools->gpu = agent;
    return HSA_STATUS_SUCCESS;
}

hsa_status_t find_pool(hsa_amd_memory_pool_t pool, void* data) {
    uint32_t flags = 0;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    if (!(flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT)) return HSA_STATUS_SUCCESS;
    static_cast<Pools*>(data)->shared = pool;
    return HSA_STATUS_INFO_BREAK;
}

// CPU memory the GPU may read, write and run.
void* allocate(const Pools& pools, size_t bytes) {
    void* memory = nullptr;
    check(hsa_amd_memory_pool_allocate(pools.shared, bytes, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG,
                                       &memory),
          "allocate");
    check(hsa_amd_agents_allow_access(1, &pools.gpu, nullptr, memory), "allow access");
    std::memset(memory, 0, bytes);
    return memory;
}

struct KernelDescriptor {
    uint32_t group_bytes, private_bytes, kernarg_bytes, reserved0;
    int64_t entry_offset;
    uint8_t reserved1[20];
    uint32_t rsrc3, rsrc1, rsrc2;
    uint16_t properties, preload;
    uint8_t reserved2[4];
};
static_assert(sizeof(KernelDescriptor) == 64);

}   // namespace

int main(int argc, char** argv) {
    if (argc < 7 || (argc - 3) % 4 != 0) {
        std::fprintf(stderr, "usage: isa_probe code.bin float-mode word word word word ...\n");
        return 2;
    }
    std::ifstream file(argv[1], std::ios::binary);
    const std::vector<char> code((std::istreambuf_iterator<char>(file)), {});
    const auto lanes = static_cast<uint32_t>(argc - 3) / 4u;

    check(hsa_init(), "init");
    Pools pools;
    check(hsa_iterate_agents(find_agent, &pools), "agents");
    if (!pools.gpu.handle || !pools.cpu.handle) {
        std::fprintf(stderr, "isa_probe: no AMD GPU\n");
        return 2;
    }
    check(hsa_amd_agent_iterate_memory_pools(pools.cpu, find_pool, &pools), "pools");

    constexpr size_t kEntry = 256;   // the program starts on its own cache line
    auto* program = static_cast<uint8_t*>(allocate(pools, kEntry + code.size() + 1024));
    KernelDescriptor descriptor{};
    descriptor.kernarg_bytes = 16;
    descriptor.entry_offset = kEntry;
    descriptor.rsrc1 = 7u | (static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 0)) << 12u) |
                       (1u << 21u) | (1u << 30u);   // DX10_CLAMP as games set it; ordered memory
    descriptor.rsrc2 = 2u << 1u;   // s[0:1]: the argument pointer
    descriptor.properties = (1u << 3u) | (1u << 10u);   // argument pointer, 32 lanes
    std::memcpy(program, &descriptor, sizeof descriptor);
    std::memcpy(program + kEntry, code.data(), code.size());

    auto* in = static_cast<uint32_t*>(allocate(pools, 4096 + lanes * 16u));
    auto* out = static_cast<uint32_t*>(allocate(pools, 4096 + lanes * 4u));
    for (uint32_t i = 0; i < lanes * 4u; ++i)
        in[i] = static_cast<uint32_t>(std::strtoul(argv[3 + i], nullptr, 16));
    auto** arguments = static_cast<uint32_t**>(allocate(pools, 4096));
    arguments[0] = in;
    arguments[1] = out;

    hsa_queue_t* queue = nullptr;
    check(hsa_queue_create(pools.gpu, 64, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, 0, 0, &queue),
          "queue");
    hsa_signal_t done{};
    check(hsa_signal_create(1, 0, nullptr, &done), "signal");
    const uint64_t slot = hsa_queue_add_write_index_relaxed(queue, 1);
    auto* packet = static_cast<hsa_kernel_dispatch_packet_t*>(queue->base_address) + slot;
    packet->workgroup_size_x = packet->grid_size_x = static_cast<uint16_t>(lanes);
    packet->workgroup_size_y = packet->workgroup_size_z = 1;
    packet->grid_size_y = packet->grid_size_z = 1;
    packet->kernel_object = reinterpret_cast<uint64_t>(program);
    packet->kernarg_address = arguments;
    packet->completion_signal = done;
    const uint32_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    __atomic_store_n(reinterpret_cast<uint32_t*>(packet), header | (1u << 16u), __ATOMIC_RELEASE);
    hsa_signal_store_screlease(queue->doorbell_signal, static_cast<hsa_signal_value_t>(slot));
    if (hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 2'000'000'000,
                                  HSA_WAIT_STATE_BLOCKED) != 0) {
        std::fprintf(stderr, "isa_probe: the program did not finish\n");
        return 3;
    }
    for (uint32_t i = 0; i < lanes; ++i) std::printf("%08x\n", out[i]);
    hsa_queue_destroy(queue);
    hsa_shut_down();
    return 0;
}
