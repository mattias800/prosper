// Which load gave a buffer read its descriptor words, on every path.
#pragma once
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

namespace prosper::gpu {
struct ShaderResourceTable;

// Where the reads of one program have their descriptors from. Building it walks the whole program: make
// one for all questions about a program.
class DescriptorSources {
public:
    DescriptorSources(const std::vector<Rdna2Inst>& program, bool wave32);
    const ir::cfg::GuestCfg& cfg() const { return cfg_; }
    // Is there a path to the instruction at `pc`?
    bool reached(uint32_t pc) const;
    // The index of the one instruction that last wrote any of the `words` registers from `descriptor`
    // on, over all paths to the instruction with index `read`. None when there are several, or when the
    // launch gave them on some path.
    std::optional<uint32_t> only_writer(uint32_t read, int descriptor, int words) const;
    // The pc of the instruction that gave the MUBUF at `read_pc` its four descriptor words, or the
    // MIMG there its eight, on every path and from its first word on. None otherwise.
    std::optional<uint32_t> load_of(uint32_t read_pc) const;
    // Is the load at `load_pc` that one? Only then is the record that it chose the one the read uses:
    // not where another load, a changed word or the launch may have supplied them instead. A read that
    // the program never reaches uses none.
    bool load_reaches(uint32_t load_pc, uint32_t read_pc) const;

private:
    const std::vector<Rdna2Inst>& program_;
    bool wave32_;
    ir::cfg::GuestCfg cfg_;
    std::vector<uint32_t> block_of_;   // by instruction
};

// DescriptorSources::load_reaches, for one question.
bool table_load_reaches_read(const std::vector<Rdna2Inst>& program, uint32_t load_pc,
                             uint32_t read_pc, bool wave32);

// The buffer reads whose descriptor comes from one immediate scalar load on every path, by pc, with
// the offset of that load: the key that its resource is published under. Only reads that have no
// resource of their own, and only keys that are published.
std::map<uint32_t, uint32_t> loaded_buffer_keys(const std::vector<Rdna2Inst>& program,
                                                const ShaderResourceTable& resources, bool wave32);

// DescriptorSources::load_reaches for every buffer that `resources` says a load of the program chooses
// at run time.
bool chosen_buffers_have_one_load(const std::vector<Rdna2Inst>& program,
                                  const ShaderResourceTable* resources, bool wave32);
}   // namespace prosper::gpu
