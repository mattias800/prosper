// VCC written by a VALU instruction, implicitly or named by a compare (for_each_scalar_write leaves
// both out); no ADR 0038 scalar-result facts consumed.
#pragma once
namespace prosper::gpu {
struct Rdna2Inst;
bool legacy_valu_writes_vcc(const Rdna2Inst&);
} // namespace prosper::gpu
