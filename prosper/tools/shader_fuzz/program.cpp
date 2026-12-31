// Encoder and text form of the fuzzer's programs.
#include "program.hpp"

#include <array>
#include <charconv>
#include <map>

namespace prosper::shader_fuzz {
namespace {
constexpr std::array<OpInfo, static_cast<size_t>(Op::Count)> kOps{{
#define OP(id, text, format, opcode, dst, a, b) {text, Format::format, opcode, dst, a, b},
#include "ops.inc"
#undef OP
}};

constexpr uint32_t kSlotBytes = kLanes * 4;
constexpr std::string_view kToLow = " dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:WORD_0";
constexpr std::string_view kToHigh = " dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:WORD_0";

std::string scalar_name(uint16_t code, uint32_t width) {
    if (code == kVccLo && width == 2) return "vcc";
    if (code == kExecLo && width == 2) return "exec";
    switch (code) {
        case kVccLo: return "vcc_lo";
        case kVccHi: return "vcc_hi";
        case kM0: return "m0";
        case kExecLo: return "exec_lo";
        case kExecHi: return "exec_hi";
        default: break;
    }
    const auto n = std::to_string(code);
    return width == 2 ? "s[" + n + ":" + std::to_string(code + 1) + "]" : "s" + n;
}

std::string operand(uint16_t code, uint32_t width, uint32_t literal) {
    if (is_vgpr(code)) {
        const std::string first = std::to_string(code - kVgpr);
        return width == 2 ? "v[" + first + ":" + std::to_string(code - kVgpr + 1) + "]"
                          : "v" + first;
    }
    if (code == kLiteral) {
        std::array<char, 16> text{'0', 'x'};
        const auto end = std::to_chars(text.data() + 2, text.data() + text.size(), literal, 16);
        return {text.data(), end.ptr};
    }
    if (is_inline(code)) return std::to_string(inline_value(code));
    return scalar_name(code, width);
}

// Splits "a, b, s[2:3]" at commas.
std::vector<std::string_view> split_operands(std::string_view text) {
    std::vector<std::string_view> out;
    while (!text.empty()) {
        const auto comma = text.find(',');
        auto part = text.substr(0, comma);
        while (!part.empty() && part.front() == ' ') part.remove_prefix(1);
        while (!part.empty() && part.back() == ' ') part.remove_suffix(1);
        out.push_back(part);
        if (comma == std::string_view::npos) break;
        text.remove_prefix(comma + 1);
    }
    return out;
}

std::optional<uint32_t> number(std::string_view text) {
    const bool negative = text.starts_with('-');
    if (negative) text.remove_prefix(1);
    const int base = text.starts_with("0x") ? 16 : 10;
    if (base == 16) text.remove_prefix(2);
    uint32_t value = 0;
    const auto end = std::from_chars(text.data(), text.data() + text.size(), value, base);
    if (text.empty() || end.ec != std::errc{} || end.ptr != text.data() + text.size()) return {};
    return negative ? 0u - value : value;
}

// The operand code of `text`; a value with no inline form becomes the instruction's literal.
std::optional<uint16_t> read_operand(std::string_view text, uint32_t& literal) {
    static const std::map<std::string_view, uint16_t> names{
        {"vcc", kVccLo},   {"vcc_lo", kVccLo},   {"vcc_hi", kVccHi},   {"m0", kM0},
        {"exec", kExecLo}, {"exec_lo", kExecLo}, {"exec_hi", kExecHi},
    };
    if (const auto named = names.find(text); named != names.end()) return named->second;
    if (text.starts_with("s[")) {
        const auto first = number(text.substr(2, text.find(':') - 2));
        return first && *first < kVccLo ? std::optional(static_cast<uint16_t>(*first))
                                        : std::nullopt;
    }
    if (text.starts_with("v[")) {
        const auto first = number(text.substr(2, text.find(':') - 2));
        return first && *first < 255 ? std::optional(vgpr(*first)) : std::nullopt;
    }
    if (text.starts_with('s') || text.starts_with('v')) {
        const auto index = number(text.substr(1));
        if (!index || *index >= (text[0] == 's' ? kVccLo : 256u)) return {};
        return text[0] == 's' ? static_cast<uint16_t>(*index) : vgpr(*index);
    }
    const auto value = number(text);
    if (!value) return {};
    const int as_int = static_cast<int>(*value);
    if (as_int >= -16 && as_int <= 64) return inline_int(as_int);
    literal = *value;
    return kLiteral;
}

std::optional<Op> find_op(std::string_view name) {
    for (size_t i = 1; i < kOps.size(); ++i)
        if (kOps[i].text == name) return static_cast<Op>(i);
    return {};
}

// "offset:256" at the end of a memory operand list; absent means 0.
uint32_t read_offset(std::string_view line) {
    const auto at = line.find("offset:");
    if (at == std::string_view::npos) return 0;
    auto digits = line.substr(at + 7);
    digits = digits.substr(0, digits.find(' '));
    return number(digits).value_or(0);
}

bool read_memory(Inst& inst, const OpInfo& op, std::string_view rest) {
    inst.literal = read_offset(rest);
    if (op.format == Format::BufferWrite || op.format == Format::BufferRead)
        inst.literal /= kSlotBytes;
    const auto first = rest.substr(0, rest.find_first_of(", "));
    uint32_t unused = 0;
    const auto code = read_operand(first, unused);
    if (!code || !is_vgpr(*code)) return false;
    (op.dst ? inst.dst : inst.a) = *code;
    return true;
}

bool read_line(std::string_view line, std::map<std::string, int, std::less<>>& labels, Inst& inst) {
    const auto label = [&](std::string_view name) {
        return labels.try_emplace(std::string(name), static_cast<int>(labels.size())).first->second;
    };
    if (line.ends_with(':')) {
        inst.label = label(line.substr(0, line.size() - 1));
        return true;
    }
    const bool high_word = line.ends_with(kToHigh);
    if (high_word || line.ends_with(kToLow)) line.remove_suffix(kToLow.size());
    const auto space = line.find(' ');
    const auto op = find_op(line.substr(0, space));
    if (!op) return false;
    inst.op = high_word ? Op::VMovToHigh : *op;
    const auto rest = space == std::string_view::npos ? std::string_view{} : line.substr(space + 1);
    const auto& row = info(*op);
    if (row.format == Format::Branch) {
        inst.label = label(rest);
        return !rest.empty();
    }
    if (row.format >= Format::DsWrite) return read_memory(inst, row, rest);
    auto operands = split_operands(rest);
    // VCC is spelled out where the encoding implies it.
    if (row.format == Format::Vopc || row.format == Format::Vop2Carry)
        operands.erase(operands.begin() + (row.format == Format::Vop2Carry));
    if (row.format == Format::Vop2Mask || row.format == Format::Vop2Carry) operands.pop_back();
    std::vector<uint16_t*> fields;
    if (row.dst) fields.push_back(&inst.dst);
    if (row.a) fields.push_back(&inst.a);
    if (row.b) fields.push_back(&inst.b);
    if (row.format == Format::Vop3Mask) fields.push_back(&inst.c);
    if (fields.size() != operands.size()) return false;
    for (size_t i = 0; i < fields.size(); ++i) {
        const auto code = read_operand(operands[i], inst.literal);
        if (!code) return false;
        *fields[i] = *code;
    }
    return true;
}

void encode_vector(Words& out, const Inst& inst, const OpInfo& op) {
    const uint32_t code = op.opcode, dst = inst.dst & 0xffu, b = inst.b & 0xffu;
    switch (op.format) {
        case Format::Vop1: out.push_back(0x7e000000u | dst << 17 | code << 9 | inst.a); break;
        case Format::Vop2:
        case Format::Vop2Mask:
        case Format::Vop2Carry: out.push_back(code << 25 | dst << 17 | b << 9 | inst.a); break;
        case Format::Vopc:
        case Format::Vopcx: out.push_back(0x7c000000u | code << 17 | b << 9 | inst.a); break;
        case Format::Vop3:
        case Format::Vop3Mask:
        case Format::Vop3c:
        case Format::Lane:
            out.push_back(0xd4000000u | code << 16 | dst);
            out.push_back(inst.a | uint32_t{inst.b} << 9 | uint32_t{inst.c} << 18);
            break;
        case Format::SdwaWord:   // src0_sel WORD_0, dst_unused UNUSED_PRESERVE
            out.push_back(0x7e0002f9u | dst << 17);
            out.push_back((inst.a & 0xffu) | code << 8 | 2u << 11 | 4u << 16);
            break;
        case Format::DsWrite:
            out.push_back(0xd8000000u | code << 18 | inst.literal);
            out.push_back((inst.a & 0xffu) << 8);
            break;
        case Format::DsRead:
            out.push_back(0xd8000000u | code << 18 | inst.literal);
            out.push_back(dst << 24);
            break;
        case Format::BufferWrite:
        case Format::BufferRead:   // vaddr v0, srsrc s[8:11], soffset 0, idxen
            out.push_back(0xe0002000u | code << 18 | inst.literal * kSlotBytes);
            out.push_back(0x80020000u | (op.dst ? dst : inst.a & 0xffu) << 8);
            break;
        default: break;
    }
}
}   // namespace

const OpInfo& info(Op op) {
    return kOps.at(static_cast<size_t>(op));
}

bool writes_exec(const Inst& inst) {
    const auto& op = info(inst.op);
    if (op.format == Format::Vopcx) return true;
    if (op.format == Format::Sop1 && op.text.find("saveexec") != std::string_view::npos)
        return true;
    const bool scalar =
        op.format == Format::Sop1 || op.format == Format::Sop2 || op.format == Format::Vop3c;
    return scalar && inst.dst + op.dst > kExecLo && inst.dst <= kExecHi;
}

std::string to_text(const Inst& inst) {
    const auto& op = info(inst.op);
    if (op.format == Format::Label) return "L" + std::to_string(inst.label) + ":";
    std::string out(op.text);
    if (op.format == Format::Branch) return out + " L" + std::to_string(inst.label);
    std::string separator = " ";
    const auto add = [&](const std::string& text) {
        out += separator + text;
        separator = ", ";
    };
    if (op.dst) add(operand(inst.dst, op.dst, 0));
    if (op.format == Format::Vopc || op.format == Format::Vop2Carry) add("vcc");
    if (op.a) add(operand(inst.a, op.a, inst.literal));
    if (op.b) add(operand(inst.b, op.b, inst.literal));
    if (op.format == Format::Vop3Mask) add(operand(inst.c, 2, inst.literal));
    if (op.format == Format::Vop2Mask || op.format == Format::Vop2Carry) add("vcc");
    if (op.format == Format::SdwaWord) out += inst.op == Op::VMovToHigh ? kToHigh : kToLow;
    if (op.format == Format::DsWrite || op.format == Format::DsRead)
        return inst.literal ? out + " offset:" + std::to_string(inst.literal) : out;
    if (op.format == Format::BufferWrite || op.format == Format::BufferRead) {
        out += ", v0, s[8:11], 0 idxen";
        if (inst.literal) out += " offset:" + std::to_string(inst.literal * kSlotBytes);
    }
    return out;
}

std::string to_text(const Program& program) {
    std::string out;
    for (const auto& inst : program) out += to_text(inst) + "\n";
    return out;
}

std::optional<Program> parse(std::string_view text, std::string& error) {
    Program program;
    std::map<std::string, int, std::less<>> labels;
    while (!text.empty()) {
        const auto end = text.find('\n');
        auto line = text.substr(0, end);
        text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
        line = line.substr(0, std::min(line.find(';'), line.find("//")));
        while (!line.empty() && line.front() == ' ') line.remove_prefix(1);
        while (!line.empty() && (line.back() == ' ' || line.back() == '\r')) line.remove_suffix(1);
        if (line.empty()) continue;
        Inst inst;
        if (!read_line(line, labels, inst)) {
            error = "cannot read: " + std::string(line);
            return {};
        }
        program.push_back(inst);
    }
    return program;
}

std::optional<Words> encode(const Program& program) {
    Words out;
    std::map<int, size_t> labels;
    std::vector<std::pair<size_t, int>> branches;
    for (const auto& inst : program) {
        const auto& op = info(inst.op);
        const uint32_t code = op.opcode, dst = inst.dst, a = inst.a, b = inst.b;
        switch (op.format) {
            case Format::Label:
                if (!labels.emplace(inst.label, out.size()).second) return {};
                continue;
            case Format::Branch:
                branches.emplace_back(out.size(), inst.label);
                out.push_back(0xbf800000u | code << 16);
                continue;
            case Format::Sop1: out.push_back(0xbe800000u | dst << 16 | code << 8 | a); break;
            case Format::Sop2:
                out.push_back(0x80000000u | code << 23 | dst << 16 | b << 8 | a);
                break;
            case Format::Sopc: out.push_back(0xbf000000u | code << 16 | b << 8 | a); break;
            default: encode_vector(out, inst, op); break;
        }
        if ((op.a && a == kLiteral) || (op.b && b == kLiteral)) out.push_back(inst.literal);
    }
    for (const auto& [at, label] : branches) {
        const auto target = labels.find(label);
        if (target == labels.end()) return {};
        out[at] |= static_cast<uint32_t>(target->second - at - 1) & 0xffffu;
    }
    return out;
}

}   // namespace prosper::shader_fuzz
