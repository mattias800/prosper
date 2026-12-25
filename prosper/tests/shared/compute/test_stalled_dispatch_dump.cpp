// A dispatch that hung the GPU leaves its buffers on disk; one that finished leaves nothing.
#include "shared/compute/stalled_dispatch_dump.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <iterator>
#include <memory>
#include <vector>

using namespace prosper::gpu;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

namespace {
std::string read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
}   // namespace

TEST(StalledDispatchDump, KeepsTheBuffersItWalked) {
    const fs::path root = fs::path(testing::TempDir()) / "stalled_dispatch_dump";
    fs::remove_all(root);
    fs::create_directories(root);
    reset_refused_shader_dump_for_test(root.string());

    std::vector<uint32_t> parents{8, 16, 8};
    ShaderResource links{}, gone{};
    links.cls = gone.cls = ResourceClass::ConstantBuffer;
    links.binding = 3;
    links.gpu_addr = reinterpret_cast<uint64_t>(parents.data());
    links.size = 12;
    gone.binding = 4;
    gone.gpu_addr = 0x10;
    gone.size = 64;
    ComputeItem item;
    item.code_addr = 0x417e6ec00;
    item.command_order = 488416;
    item.user_sgprs = {0xabcd};
    item.resources = std::make_shared<ShaderResourceTable>();
    std::const_pointer_cast<ShaderResourceTable>(
        std::shared_ptr<const ShaderResourceTable>(item.resources))
        ->resources = {links, gone};

    prosper::frontend::note_stalled_dispatch(item, 999ms);
    EXPECT_TRUE(refused_shader_dump_directory().empty());
    prosper::frontend::note_stalled_dispatch(item, 2s);
    const fs::path dump =
        fs::path(refused_shader_dump_directory()) / "stalled_cs_417e6ec00_order488416";
    const std::string text = read(dump / "dispatch.txt");
    EXPECT_NE(text.find("user data 0xabcd"), std::string::npos) << text;
    EXPECT_NE(text.find("bytes 12 stride 0 -> binding3.bin"), std::string::npos) << text;
    EXPECT_NE(text.find("bytes 64 stride 0 not readable"), std::string::npos) << text;
    EXPECT_EQ(read(dump / "binding3.bin"),
              std::string(reinterpret_cast<const char*>(parents.data()), 12));
    reset_refused_shader_dump_for_test("");
    fs::remove_all(root);
}
