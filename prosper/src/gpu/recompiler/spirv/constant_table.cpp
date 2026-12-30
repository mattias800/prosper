// A table that a shader carries behind its code, as an array the module can index.
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu {

uint32_t SpirvCompute::constant_table_word(std::span<const uint32_t> words, uint32_t index) {
    const auto length = static_cast<uint32_t>(words.size());
    uint32_t& table = constant_tables[{words.begin(), words.end()}];
    if (!table) {
        const uint32_t array = id();
        put(types, Op_TypeArray, {array, t_u32, uconst(length)});
        std::vector<uint32_t> composite = {array, 0u};
        for (const uint32_t word : words) composite.push_back(uconst(word));
        composite[1] = id();
        putv(types, Op_ConstantComposite, composite);
        // Drivers recognise a function variable that nobody writes and read it from constant memory.
        uint32_t pointer = 0;
        table = function_var(array, pointer, composite[1]);
    }
    if (!t_ptr_table_word) {
        t_ptr_table_word = id();
        put(types, Op_TypePointer, {t_ptr_table_word, SC_Function, t_u32});
    }
    const uint32_t inside = ucmp(Op_ULessThan, index, uconst(length));
    const uint32_t element = id(), value = id();
    put(code, Op_AccessChain, {t_ptr_table_word, element, table, sel(inside, index, uconst(0))});
    put(code, Op_Load, {t_u32, value, element});
    return sel(inside, value, uconst(0));
}

}   // namespace prosper::gpu
