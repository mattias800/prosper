// What the translator reported about a module, as the store of translated shaders keeps it.
#include "gpu/execute/compact_bytes.hpp"
#include "gpu/execute/translation_store.hpp"
#include "gpu/recompiler/rdna2_missing_register_reads.hpp"

namespace prosper::gpu {
namespace {

// The same walk writes and reads. The bindings name all members, so a new one does not compile here
// until it is listed.
void walk_number(ByteWriter& bytes, const auto& value) {
    bytes.one(value);
}
void walk_number(ByteReader& bytes, auto& value) {
    bytes.one(value);
}
void walk_list(ByteWriter& bytes, const auto& list, const auto& each) {
    bytes.one(list.size());
    for (const auto& value : list) each(value);
}
void walk_list(ByteReader& bytes, auto& list, const auto& each) {
    for (uint64_t left = bytes.number(); left && bytes.whole(); --left) each(list.emplace_back());
}

void walk(auto& bytes, auto& reports) {
    const auto all = [&](auto&... values) { (walk_number(bytes, values), ...); };
    walk_list(bytes, reports, [&](auto& report) {
        auto& [stage, wave_size, reads, readfirst, float_mode, admits_placeholders, fresh_mask,
               loop_carry] = report;
        all(stage, wave_size, admits_placeholders, fresh_mask, loop_carry);
        walk_list(bytes, reads, [&](auto& read) {
            auto& [pc, file, reg, cause] = read;
            all(pc, file, reg, cause);
        });
        walk_list(bytes, readfirst, [&](auto& site) {
            auto& [pc, dst, src, route] = site;
            all(pc, dst, src, route);
        });
        auto& [available, mode, missing] = float_mode;
        all(available, mode);
        bytes.text(missing);
    });
}

}   // namespace

std::vector<uint8_t> translation_report_bytes(std::span<const TranslationReport> reports) {
    if (reports.empty()) return {};
    ByteWriter bytes;
    walk(bytes, reports);
    return bytes.take();
}

std::vector<TranslationReport> translation_reports(std::span<const uint8_t> written) {
    std::vector<TranslationReport> reports;
    if (written.empty()) return reports;
    ByteReader bytes(written);
    walk(bytes, reports);
    if (!bytes.whole()) reports.clear();
    return reports;
}

}   // namespace prosper::gpu
