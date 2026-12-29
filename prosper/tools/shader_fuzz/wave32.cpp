#include "wave32.hpp"

#include <map>

namespace prosper::shader_fuzz {
namespace {
Op narrowed(Op op) {
    static const std::map<Op, Op> forms{
        {Op::SMov64, Op::SMov32},           {Op::SCmov64, Op::SCmov32},
        {Op::SNot64, Op::SNot32},           {Op::SWqm64, Op::SWqm32},
        {Op::SBcnt64, Op::SBcnt32},         {Op::SFf1_64, Op::SFf1_32},
        {Op::SFlbit64, Op::SFlbit32},       {Op::SAndSave, Op::SAndSave32},
        {Op::SOrSave, Op::SOrSave32},       {Op::SXorSave, Op::SXorSave32},
        {Op::SAndn2Save, Op::SAndn2Save32}, {Op::SOrn2Save, Op::SOrn2Save32},
        {Op::SNandSave, Op::SNandSave32},   {Op::SNorSave, Op::SNorSave32},
        {Op::SXnorSave, Op::SXnorSave32},   {Op::SAndn1Save, Op::SAndn1Save32},
        {Op::SOrn1Save, Op::SOrn1Save32},   {Op::SCselect64, Op::SCselect32},
        {Op::SAnd64, Op::SAnd32},           {Op::SOr64, Op::SOr32},
        {Op::SXor64, Op::SXor32},           {Op::SAndn2_64, Op::SAndn2_32},
        {Op::SOrn2_64, Op::SOrn2_32},       {Op::SNand64, Op::SNand32},
        {Op::SNor64, Op::SNor32},           {Op::SXnor64, Op::SXnor32},
        {Op::SLshl64, Op::SLshl32},         {Op::SLshr64, Op::SLshr32},
        {Op::SBfm64, Op::SBfm32},           {Op::SBfeU64, Op::SBfeU32},
        {Op::SCmpEqU64, Op::SCmpEqU32},     {Op::SCmpLgU64, Op::SCmpLgU32},
        {Op::VCmpLtU64, Op::VCmpLt64},      {Op::VCmpEqU64, Op::VCmpEq64},
        {Op::VCmpLeU64, Op::VCmpLe64},      {Op::VCmpGtU64, Op::VCmpGt64},
        {Op::VCmpNeU64, Op::VCmpNe64},      {Op::VCmpGeU64, Op::VCmpNe64}};
    const auto form = forms.find(op);
    return form == forms.end() ? op : form->second;
}

uint16_t first_word(uint16_t code) {
    if (code == kExecHi) return kExecLo;
    return code == kVccHi ? kVccLo : code;
}
}   // namespace

Program wave32_form(const Program& program) {
    Program out = program;
    for (Inst& inst : out) {
        inst.op = narrowed(inst.op);
        for (uint16_t* const operand : {&inst.dst, &inst.a, &inst.b, &inst.c})
            *operand = first_word(*operand);
    }
    return out;
}

}   // namespace prosper::shader_fuzz
