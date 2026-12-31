#include "gpu/execute/shader_call_link.hpp"

#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/shader_call_inline.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>

namespace prosper::gpu {
namespace {
constexpr uint64_t kMostRecords = 65536;
constexpr size_t kKeptPrograms = 16;

using FunctionWords = std::shared_ptr<const std::vector<uint32_t>>;

// What has been called, by address. The words are compared with guest memory at every use, so equal
// pointers mean equal words.
struct KnownFunction {
    FunctionWords words;
    std::map<int, bool> loads_through;   // by data register: function_loads_through
};
std::map<uint64_t, KnownFunction>& known_functions() {
    static std::map<uint64_t, KnownFunction>& known = *new std::map<uint64_t, KnownFunction>;
    return known;
}

// A program that has been joined, and what it was joined from.
struct Part {
    FunctionWords words;   // null between two calls
    uint32_t address = 0;
    std::optional<uint32_t> record;
    bool operator==(const Part&) const = default;
};
struct Joined {
    std::vector<uint32_t> program;
    std::vector<Part> parts;
    SharedShaderWords text;   // null: that was not possible
};

// The functions in the table that the call at `call` loads its record from.
bool read_table(const ShaderCall& call, std::span<const SrtUse> uses, std::vector<Part>& parts,
                std::string& refusal) {
    const auto use = std::ranges::find_if(
        uses, [&](const SrtUse& u) { return u.kind == 1 && u.use_pc == call.load_pc; });
    const std::string where = "call at pc " + std::to_string(call.call_pc) + ": ";
    if (use == uses.end()) {
        refusal = where + "its table is not known";
        return false;
    }
    const DecodedBufferDescriptor table = decode_buffer_descriptor(use->v4.data());
    const uint64_t records = table.size_bytes / kShaderCallRecordBytes;
    if (!records || records > kMostRecords ||
        !guest_readable(table.base, records * kShaderCallRecordBytes)) {
        refusal = where + "its table has " + std::to_string(records) + " records";
        return false;
    }
    struct Record {
        uint64_t function, data;
    };
    std::vector<Record> table_records(records);
    std::memcpy(table_records.data(),
                reinterpret_cast<const void*>(static_cast<uintptr_t>(table.base)),
                records * kShaderCallRecordBytes);
    std::map<uint64_t, std::vector<uint32_t>> callers;   // the records of each function
    for (uint32_t r = 0; r < records; ++r)
        if (table_records[r].function) callers[table_records[r].function].push_back(r);
    for (const auto& [address, of] : callers) {
        const auto* const header =
            static_cast<const AgcShaderHeader*>(prosper_agc_shader_header_for_code(address));
        const size_t dwords = header ? registered_shader_dwords(*header, address) : 0;
        if (!dwords) {
            refusal = where + "a record names no registered function";
            return false;
        }
        const std::span<const uint32_t> words{
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(address)), dwords};
        KnownFunction& function = known_functions()[address];
        if (!function.words || !std::ranges::equal(*function.words, words))
            function = {std::make_shared<const std::vector<uint32_t>>(words.begin(), words.end()),
                        {}};
        const auto [through, fresh] = function.loads_through.try_emplace(call.data);
        if (fresh) through->second = function_loads_through(*function.words, call.data);
        const auto low = static_cast<uint32_t>(address);
        if (!through->second)
            parts.push_back({function.words, low, std::nullopt});
        else
            for (const uint32_t r : of) parts.push_back({function.words, low, r});
    }
    parts.push_back({});
    return true;
}

void say_once(uint64_t program, size_t before, size_t calls, size_t functions, size_t after,
              const std::string& refusal) {
    static std::mutex mutex;
    static std::set<std::pair<uint64_t, std::string>> said;
    const std::lock_guard lock(mutex);
    std::string what = after ? std::to_string(calls) + " calls joined with " +
                                   std::to_string(functions) + " functions (" +
                                   std::to_string(before) + " dwords -> " + std::to_string(after) +
                                   ")"
                             : "not joined: " + refusal;
    if (said.size() < 64 && said.emplace(program, what).second)
        std::fprintf(stderr, "[shader-calls] program 0x%llx: %s\n",
                     static_cast<unsigned long long>(program), what.c_str());
}
}   // namespace

bool program_makes_calls(std::span<const Rdna2Inst> program) {
    return std::ranges::any_of(program, [](const Rdna2Inst& in) {
        return in.fmt == Rdna2Format::SOP1 && in.opcode == 0x21;   // s_swappc_b64
    });
}

SharedShaderWords link_shader_calls(uint64_t program, const std::vector<uint32_t>& words,
                                    std::span<const Rdna2Inst> instructions,
                                    std::span<const SrtUse> uses) {
    static std::mutex mutex;
    static std::list<Joined>& kept = *new std::list<Joined>;   // the last one used first
    const std::lock_guard lock(mutex);
    std::string refusal;
    std::vector<Part> parts;
    const std::vector<ShaderCall> calls = find_shader_calls(instructions, refusal);
    for (const ShaderCall& call : calls)
        if (!read_table(call, uses, parts, refusal)) break;
    if (!refusal.empty()) {
        say_once(program, words.size(), 0, 0, 0, refusal);
        return nullptr;
    }
    const auto found = std::ranges::find_if(
        kept, [&](const Joined& old) { return old.parts == parts && old.program == words; });
    if (found != kept.end()) {
        kept.splice(kept.begin(), kept, found);
        return found->text;
    }
    std::vector<ShaderCallTarget> targets;
    targets.reserve(calls.size());
    for (const ShaderCall& call : calls) targets.push_back({call, {}});
    size_t next = 0;
    for (const Part& part : parts) {
        if (part.words)
            targets[next].functions.push_back({part.address, part.record, *part.words});
        else
            ++next;
    }
    std::vector<uint32_t> joined = inline_shader_calls(words, targets, refusal);
    say_once(program, words.size(), calls.size(), parts.size() - calls.size(), joined.size(),
             refusal);
    kept.push_front({.program = words, .parts = std::move(parts), .text = nullptr});
    if (kept.size() > kKeptPrograms) kept.pop_back();
    if (!joined.empty())
        kept.front().text = std::make_shared<const std::vector<uint32_t>>(std::move(joined));
    return kept.front().text;
}
}   // namespace prosper::gpu
