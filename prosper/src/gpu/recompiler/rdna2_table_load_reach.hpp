// Which load gave a buffer read its descriptor words, on every path.
#pragma once
#include "gpu/recompiler/rdna2_decode.hpp"
#include <cstdint>
#include <map>
#include <vector>

namespace prosper::gpu {
struct ShaderResourceTable;

// Whether every path to the MUBUF at `read_pc` last wrote its four descriptor words, or to the MIMG
// there its eight, with the scalar load at `load_pc`. Only then is the record that load chose the one the read uses: not where another
// load, a changed word or the launch may have supplied them instead. A read that the program never
// reaches uses none.
bool table_load_reaches_read(const std::vector<Rdna2Inst>& program, uint32_t load_pc,
                             uint32_t read_pc, bool wave32);

// The buffer reads whose descriptor comes from one immediate scalar load on every path, by pc, with
// the offset of that load: the key that its resource is published under. Only reads that have no
// resource of their own, and only keys that are published.
std::map<uint32_t, uint32_t> loaded_buffer_keys(const std::vector<Rdna2Inst>& program,
                                                const ShaderResourceTable& resources, bool wave32);

// The scalar buffer loads and the buffer_load_dword* ones, by pc, whose descriptor words are real data on every path: each path last
// wrote all four with one scalar buffer load. The words another load leaves may be placeholders,
// which only the front half knows the meaning of.
std::vector<uint32_t> reads_through_loaded_descriptor(const std::vector<Rdna2Inst>& program);

// The same as table_load_reaches_read for every buffer that `resources` says a load of the program chooses at run time.
bool chosen_buffers_have_one_load(const std::vector<Rdna2Inst>& program,
                                  const ShaderResourceTable* resources, bool wave32);
}   // namespace prosper::gpu
