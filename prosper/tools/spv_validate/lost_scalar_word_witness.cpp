// Loop headers, joins and loop exits of words that only a lane mask holds: a ballot or a phi in the
// wrong place gives a module that drivers take and spirv-val refuses.
#include "lost_scalar_word_witness.hpp"

#include "fixtures/arbitrary_placeholder.hpp"
#include "fixtures/lost_scalar_words.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

namespace prosper::spv_validation {
std::vector<std::pair<std::string, std::vector<uint32_t>>> lost_scalar_word_witnesses() {
    namespace fixture = prosper::test::arbitrary_placeholder;
    namespace programs = prosper::test::lost_scalar_words;
    using namespace prosper::gpu;
    struct Program {
        std::string name;
        programs::Words code;
        uint32_t wave = 64;
    };
    const std::vector<Program> all = {
        {"field_carried", programs::vcc_field_carried()},
        {"field_carried_dispatched", programs::dispatched(programs::vcc_field_carried())},
        {"mask_or_words", programs::mask_or_words(10)},
        {"mask_or_words_dispatched", programs::dispatched(programs::mask_or_words(10)), 32},
        {"compare_in_first_arm", programs::number_or_mask(10, false)},
        {"compare_in_second_arm", programs::number_or_mask(10, true)},
        {"mask_enters_loop", programs::mask_enters_loop()},
        {"compare_nested_in_loop", programs::compare_nested_in_loop()},
        {"number_in_one_arm", programs::number_in_one_arm()},
    };
    const auto resources = fixture::table();
    std::vector<std::pair<std::string, std::vector<uint32_t>>> modules;
    for (const auto& [name, code, wave] : all) {
        auto config = fixture::config();
        config.wave_size = config.native_subgroup_size = wave;
        modules.emplace_back("lost_word_" + name,
                             recompile_compute(code.data(), code.size(), &resources, config,
                                               {RecompileDiagnosticStage::Compute, 0}));
    }
    return modules;
}
}   // namespace prosper::spv_validation
