// Entry descriptor identity is separate from scalar storage allocated by the dispatcher.
#pragma once
#include <set>
#include <utility>
namespace prosper::gpu {
struct ShaderResourceTable;
// `system_sgprs` are the registers [first, end) the launch fills after the user data.
std::set<int> cfg_direct_descriptor_sregs(const ShaderResourceTable* rt,
                                          std::pair<int, int> system_sgprs = {});
} // namespace prosper::gpu
