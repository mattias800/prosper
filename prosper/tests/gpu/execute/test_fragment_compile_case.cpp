#include "gpu/recompiler/rdna2_diagnostic_identity.hpp"
#include "gpu/capture/fragment_compile_case.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/compiler_resource_access.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_buffer_shadow.hpp"
#include "diagnostics/perf/perf_ledger.hpp"
#include "build_revision.hpp"
#include "fixtures/test_scratch.h"
#include <bit>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <thread>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

using namespace prosper::gpu;
static unsigned checks = 0, failures = 0, field_checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { ++failures; std::printf("[FAIL] line %u: %s\n", __LINE__, #x); } } while (0)
static void env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}
template<class F> static std::string error(F&& f) {
    try { f(); return {}; } catch (const std::exception& e) { return e.what(); }
}
template<class F> static std::string capture_stderr(F&& body) {
    const auto path = prosper_test::test_scratch_path("case-arithmetic.log");
    FILE* output = std::fopen(path.string().c_str(), "w+b");
    CHECK(output != nullptr); if (!output) return {};
    std::fflush(stderr);
#ifdef _WIN32
    const int fd = _fileno(stderr), saved = _dup(fd);
    const bool redirected = saved >= 0 && _dup2(_fileno(output), fd) == 0;
#else
    const int fd = fileno(stderr), saved = dup(fd);
    const bool redirected = saved >= 0 && dup2(fileno(output), fd) >= 0;
#endif
    CHECK(redirected);
    const auto restore = [&] {
        std::fflush(stderr);
#ifdef _WIN32
        if (saved >= 0) { CHECK(_dup2(saved, fd) == 0); _close(saved); }
#else
        if (saved >= 0) { CHECK(dup2(saved, fd) >= 0); close(saved); }
#endif
    };
    try { if (redirected) body(); } catch (...) { restore(); std::fclose(output); throw; }
    restore(); std::rewind(output);
    std::string text; char bytes[4096];
    for (size_t n; (n = std::fread(bytes, 1, sizeof bytes, output)) != 0;) text.append(bytes, n);
    std::fclose(output); std::filesystem::remove(path); return text;
}
static const std::vector<uint32_t> green = {
    0x7e000280, 0x7e0202f2, 0x7e040280, 0x7e0602f2,
    0xf800180f, 0x03020100, 0xbf810000,
};
// Defined raw integer literal -> ordered F32 zero compare -> live MRT0.r. No float Input,
// runtime memory or host FP is involved: guest preserve compares subnormal != zero; flush equals.
static const std::vector<uint32_t> mode_probe = {
    0x7e0002ffu, 1u,                    // v0 raw bits = smallest positive subnormal
    0xd402006au, 128u | (256u << 9),   // v_cmp_eq_f32_e64 VCC, 0, v0
    0xd5010000u, 128u | (242u << 9) | (106u << 18), // v0 = VCC ? 1.0 : 0.0
    0x7e0202f2u, 0x7e040280u, 0x7e0602f2u,
    0xf800180fu, 0x03020100u, 0xbf810000u,
};
static const std::vector<uint32_t> add_probe = {
    0x7e0002ffu, 0x3f800000u, 0x7e0202ffu, 0x40000000u, // v0=1, v1=2
    0x06000300u,                                        // v_add_f32 v0,v0,v1
    0x7e020280u, 0x7e040280u, 0x7e0602f2u,
    0xf800180fu, 0x03020100u, 0xbf810000u,
};
static std::string identity() {
    return std::string(prosper::embedded_build_revision()) + ':' + prosper::embedded_build_source_identity();
}
static FragmentCompileCase produce(std::vector<uint32_t> code, bool wave32 = false,
                                   const ShaderResourceTable* table = nullptr,
                                   FragmentFloatMode mode = {}, FloatTransportConfig transport = {},
                                   FragmentFloatFlags flags = {}, FragmentLaunchRsrc1 raw = {},
                                   FragmentExportFormats exports = {}) {
    FragmentCompileCase c;
    c.compiler = identity(); c.program_address = 0x123400;
    c.code = std::move(code); c.wave32 = wave32; c.float_mode = mode;
    c.float_transport = transport;
    c.float_flags = flags;
    c.launch_rsrc1 = raw;
    c.export_formats = exports;
    own_fragment_compile_case_resources(c, table);
    c.interpolation = fragment_interpolation_layout(c.code.data(), c.code.size());
    std::vector<uint32_t> source;
    { CompilerChoiceScope choices(c.choices); TerminalRejectCapture rejection;
        source = recompile_fragment(c.code.data(), c.code.size(), table, nullptr, UINT32_MAX,
                                    &c.interpolation, wave32,
                                    {RecompileDiagnosticStage::Fragment, c.program_address}, mode,
                                    nullptr, transport, flags, exports);
        const auto rejects = rejection.take();
        c.expected_reject =
            rejects.empty() ? std::string{} : rejects.back().first + " " + rejects.back().second;
    }
    finish_fragment_compile_case(c, std::move(source)); return c;
}
// Fail-closed typed oracle for this project's constant MRT fixture, independent of round-trip
// equality. Only defined constants, a bounded typed UInt32/Boolean relation, selects and
// composites feeding the live location-0 Output qualify. Only the exact normal 1+2 ADD fixture
// is evaluated; arbitrary FP, Input and Undef dependencies fail. This is not a host FP interpreter.
static bool constant_color(const std::vector<uint32_t>& w, const std::vector<uint32_t>& expected) {
    if (w.size() < 5 || w[0] != 0x07230203) return false;
    std::map<uint32_t, std::vector<uint32_t>> value;
    std::map<uint32_t, uint32_t> storage, location, types;
    std::map<uint32_t, uint32_t> kind, operation;
    std::map<uint32_t, std::vector<uint32_t>> operands;
    uint32_t output = 0, stored = 0;
    for (size_t k = 5; k < w.size();) {
        const unsigned n = w[k] >> 16, op = w[k] & 65535;
        if (!n || n > w.size() - k) return false;
        if (op == 22 && n == 3 && w[k + 2] == 32) types[w[k + 1]] = 1; // float32
        if (op == 21 && n == 4 && w[k + 2] == 32 && w[k + 3] == 0) types[w[k + 1]] = 2; // uint32
        if (op == 20 && n == 2) types[w[k + 1]] = 3; // Boolean
        if (op == 23 && n == 4 && w[k + 3] == 4 && types[w[k + 2]] == 1) types[w[k + 1]] = 4;
        if (op == 43 && n == 4 && (types[w[k + 1]] == 1 || types[w[k + 1]] == 2)) {
            value[w[k + 2]] = {w[k + 3]}; kind[w[k + 2]] = types[w[k + 1]];
        }
        if ((op == 41 || op == 42) && n == 3 && types[w[k + 1]] == 3) {
            value[w[k + 2]] = {op == 41 ? 1u : 0u}; kind[w[k + 2]] = 3;
        }
        if ((op == 80 || op == 83 || op == 124 || op == 128 || op == 129 || op == 132 || op == 168 || op == 169 ||
             op == 170 || op == 171 || op == 174 || op == 199) && n >= 4) {
            if (types[w[k + 1]] >= 1 && types[w[k + 1]] <= 4) {
                operands[w[k + 2]] = std::vector<uint32_t>(w.begin() + k + 3, w.begin() + k + n);
                kind[w[k + 2]] = types[w[k + 1]]; operation[w[k + 2]] = op;
            }
        }
        if (op == 59 && n >= 4) storage[w[k + 2]] = w[k + 3];
        if (op == 71 && n == 4 && w[k + 2] == 30) location[w[k + 1]] = w[k + 3];
        k += n;
    }
    for (auto [id, cls] : storage) if (cls == 3 && location.contains(id) && location[id] == 0) {
        if (output) return false; output = id;
    }
    for (size_t k = 5; k < w.size(); k += w[k] >> 16) if ((w[k] & 65535) == 62 && (w[k] >> 16) == 3 && w[k + 1] == output) {
        if (stored) return false; stored = w[k + 2];
    }
    for (unsigned iteration = 0; iteration < w[3] && !value.contains(stored); ++iteration) {
        bool progress = false;
        for (const auto& [id, inputs] : operands) if (!value.contains(id)) {
            std::vector<uint32_t> v; bool known = true;
            for (auto x : inputs) { if (!value.contains(x)) { known = false; break; }
                v.insert(v.end(), value[x].begin(), value[x].end()); }
            if (!known) continue;
            const auto op = operation[id], result_kind = kind[id];
            bool typed = false;
            if (op == 80) typed = result_kind == 4 && inputs.size() == 4 && v.size() == 4 &&
                std::all_of(inputs.begin(), inputs.end(), [&](auto x) { return kind[x] == 1 && value[x].size() == 1; });
            else if (op == 83 || op == 124) typed = inputs.size() == 1 &&
                (op == 83 ? kind[inputs[0]] == result_kind :
                    (result_kind == 1 && kind[inputs[0]] == 2) || (result_kind == 2 && kind[inputs[0]] == 1));
            else if (op == 129 && result_kind == 1 && inputs.size() == 2 && v.size() == 2 &&
                     kind[inputs[0]] == 1 && kind[inputs[1]] == 1 && v[0] == 0x3f800000u && v[1] == 0x40000000u) {
                typed = true; v = {0x40400000u}; // exact binary32 1+2=3, without executing host FP
            }
            else if (op == 168 && result_kind == 3 && inputs.size() == 1 && v.size() == 1 && kind[inputs[0]] == 3) {
                typed = true; v[0] = !v[0];
            } else if (op == 169 && inputs.size() == 3 && kind[inputs[0]] == 3 && value[inputs[0]].size() == 1 &&
                       kind[inputs[1]] == result_kind && kind[inputs[2]] == result_kind) {
                typed = true; v = value[inputs[value[inputs[0]][0] ? 1 : 2]];
            } else if (inputs.size() == 2 && v.size() == 2 && kind[inputs[0]] == 2 && kind[inputs[1]] == 2) {
                if (op == 128 && result_kind == 2) { typed = true; v = {v[0] + v[1]}; }
                if (op == 132 && result_kind == 2) { typed = true; v = {v[0] * v[1]}; }
                if (op == 199 && result_kind == 2) { typed = true; v = {v[0] & v[1]}; }
                if (result_kind == 3 && (op == 170 || op == 171 || op == 174)) {
                    typed = true; v = {uint32_t(op == 170 ? v[0] == v[1] : op == 171 ? v[0] != v[1] : v[0] >= v[1])};
                }
            }
            if (typed) { value[id] = std::move(v); progress = true; }
        }
        if (!progress) break;
    }
    return output && stored && value.contains(stored) &&
        value[stored] == expected;
}
static bool solid_green(const std::vector<uint32_t>& w) {
    return constant_color(w, {0, 0x3f800000, 0, 0x3f800000});
}
static std::vector<std::filesystem::path> files(const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> result;
    if (std::filesystem::exists(dir)) for (auto& e : std::filesystem::directory_iterator(dir))
        if (e.is_regular_file() && e.path().extension() == ".prfc") result.push_back(e.path());
    return result;
}
static void rechecksum(std::vector<uint8_t>& bytes) {
    uint64_t hash = 14695981039346656037ull;
    for (size_t k = 0; k + 8 < bytes.size(); ++k) { hash ^= bytes[k]; hash *= 1099511628211ull; }
    for (unsigned k = 0; k < 8; ++k) bytes[bytes.size() - 8 + k] = uint8_t(hash >> (k * 8));
}
// Schemas 6/7 append export formats and front-face encoding after every older tail. The
// tests below derive each OLDER schema by stripping tails off the end at fixed offsets, so they
// start from the schema-5 wire a current case would have been written as. export_format_tests()
// owns the schema-6 tail itself.
static constexpr size_t kExportFormatTail = 6u;
static std::vector<uint8_t> encode_v6(const FragmentCompileCase& c) {
    auto bytes = encode_fragment_compile_case(c);
    CHECK(bytes.size() > 9u && bytes[8] == 7);
    CHECK(c.system_inputs.front_face_encoding == FragmentFrontFaceEncoding::Unavailable);
    bytes.erase(bytes.end() - 9);   // strip the new field, preserving the official schema-6 prefix
    bytes[8] = 6;
    rechecksum(bytes);
    return bytes;
}
static std::vector<uint8_t> encode_v5(const FragmentCompileCase& c) {
    auto bytes = encode_v6(c);
    CHECK(bytes.size() > 8u + kExportFormatTail && bytes[8] == 6);
    bytes.erase(bytes.end() - 8 - kExportFormatTail, bytes.end() - 8);
    bytes[8] = 5;
    rechecksum(bytes);
    return bytes;
}
static void codec_tests(const FragmentCompileCase& produced) {
    const auto wire = encode_v5(produced);
    CHECK(replay_fragment_compile_case(decode_fragment_compile_case(wire), true) == produced.source);
    CHECK(solid_green(produced.source));
    auto wrong_source = produced; wrong_source.source.back() ^= 1;
    CHECK(error([&] { replay_fragment_compile_case(wrong_source, true); }).find("SOURCE differs") != std::string::npos);
    auto wrong_raw = produced; wrong_raw.code[1] ^= 2;
    CHECK(!error([&] { replay_fragment_compile_case(wrong_raw, true); }).empty());
    auto identity_loss = produced; identity_loss.compiler = "unknown:unknown";
    CHECK(!error([&] { encode_fragment_compile_case(identity_loss); }).empty());
    auto different_compiler = produced; different_compiler.compiler = "other";
    CHECK(error([&] { replay_fragment_compile_case(different_compiler, true); }).find("identity mismatch") != std::string::npos);
    CHECK(replay_fragment_compile_case(different_compiler, false) == produced.source);
    // A declared-outcome unit control, NOT evidence of a captured refused producer. Candidate
    // must actually compile and cannot veto a Produced result because the old expectation refused.
    // The executed late-refusal mutation separately verifies a genuine two-compiler transition.
    auto declared_refusal = produced; declared_refusal.expected_produced = false;
    declared_refusal.source.clear(); declared_refusal.expected_reject = "unit declared refusal";
    CHECK(replay_fragment_compile_case(declared_refusal, false) == produced.source);
    CHECK(error([&] { replay_fragment_compile_case(declared_refusal, true); }).find("SOURCE differs") != std::string::npos);
    auto input_loss = produced; input_loss.code.clear();
    CHECK(!error([&] { replay_fragment_compile_case(input_loss, false); }).empty());
    auto trace_loss = produced; trace_loss.choices.reads.clear();
    CHECK(error([&] { replay_fragment_compile_case(trace_loss, false); }).find("trace diverged") != std::string::npos);
    auto extra_read = produced; extra_read.choices.reads.push_back({CompilerChoice::MimgSoft, 0});
    CHECK(error([&] { replay_fragment_compile_case(extra_read, false); }).find("not completely consumed") != std::string::npos);
    for (size_t length : {size_t(0), size_t(19), wire.size() - 1})
        CHECK(!error([&] { decode_fragment_compile_case(std::span(wire).first(length)); }).empty());
    for (size_t offset : {size_t(0), size_t(8), wire.size() - 12}) {
        auto bad = wire; bad[offset] ^= 0x80;
        CHECK(error([&] { decode_fragment_compile_case(bad); }).find("checksum") != std::string::npos);
    }
    auto schema = wire;
    schema[8] = 255;   // outside the supported range, including the new schema 9
    rechecksum(schema);
    CHECK(error([&] { decode_fragment_compile_case(schema); }).find("schema") != std::string::npos);
    auto boolean = wire; boolean[12] = 2; rechecksum(boolean);
    CHECK(error([&] { decode_fragment_compile_case(boolean); }).find("boolean") != std::string::npos);
    auto count = wire; for (size_t k = 13; k < 17; ++k) count[k] = 255; rechecksum(count);
    CHECK(error([&] { decode_fragment_compile_case(count); }).find("count bound") != std::string::npos);
    auto trailing = wire; trailing.insert(trailing.end() - 8, 0); rechecksum(trailing);
    CHECK(error([&] { decode_fragment_compile_case(trailing); }).find("trailing") != std::string::npos);
    auto refused = produce({0xbf810000});
    CHECK(refused.complete && !refused.expected_produced && refused.source.empty() && refused.choices.reads.empty());
    CHECK(refused.expected_reject.find("no supported export") != std::string::npos);
    CHECK(replay_fragment_compile_case(decode_fragment_compile_case(encode_fragment_compile_case(refused)), true).empty());
    CHECK(replay_fragment_compile_case(refused, false).empty());
    std::string actual_refusal;
    CHECK(replay_fragment_compile_case(refused, false, &actual_refusal).empty() && actual_refusal == refused.expected_reject);
    CHECK(replay_fragment_compile_case(produced, false, &actual_refusal) == produced.source && actual_refusal.empty());
    auto unrecorded = refused; unrecorded.expected_reject.clear();
    finish_fragment_compile_case(unrecorded, {});
    CHECK(!unrecorded.complete && unrecorded.reason == "compiler-refusal-diagnostic-unavailable");
    CHECK(error([&] { replay_fragment_compile_case(unrecorded, false); }).find("INCOMPLETE") != std::string::npos);
    auto oversized_reason = refused; oversized_reason.expected_reject.assign(257, 'x');
    finish_fragment_compile_case(oversized_reason, {});
    CHECK(!oversized_reason.complete && oversized_reason.reason == "compiler-refusal-diagnostic-budget");
    CHECK(!encode_fragment_compile_case(oversized_reason).empty());
    refused.expected_reject = "wrong refusal";
    CHECK(error([&] { replay_fragment_compile_case(refused, true); }).find("refusal diagnostic differs") != std::string::npos);
}
static void resource_tests(const FragmentCompileCase& produced) {
    ShaderResourceTable table;
    auto allocation = std::make_shared<std::vector<uint8_t>>(256, 0x5a);
    table.owned_host_data = {allocation}; table.owned_diagnostic_data = {allocation};
    ShaderResource r; r.cls = ResourceClass::ConstantBuffer; r.host_data = allocation->data() + 16;
    r.host_data_size = 128; r.host_data_prefix_bytes = 8; r.size = 128; r.binding = 5;
    r.table_entries.resize(1); r.table_entries[0].host_data = allocation->data() + 32;
    r.table_entries[0].host_data_size = 64;
    table.resources.push_back(r);
    auto c = produce(green, false, &table);
    CHECK(c.complete && solid_green(c.source));
    CHECK(c.blobs.size() == 2 && c.blobs[1].alias_of == 0 && c.blobs[0].bytes == c.blobs[1].bytes);
    CHECK(c.resources.owned_host_data[0] == c.resources.owned_diagnostic_data[0]);
    CHECK(c.resources.resources[0].host_data == c.blobs[0].bytes->data() + 16);
    (*allocation)[16] = 0xa5;
    CHECK((*c.blobs[0].bytes)[16] == 0x5a);
    auto decoded = decode_fragment_compile_case(encode_fragment_compile_case(c));
    CHECK(decoded.resources.resources[0].host_data_prefix_bytes == 8);
    CHECK(decoded.resources.resources[0].table_entries[0].host_data == decoded.blobs[0].bytes->data() + 32);
    // Public in-memory pointers are untrusted; replay rehydrates checked references into a local
    // table rather than compiling these deliberately invalid addresses.
    decoded.resources.resources[0].host_data = reinterpret_cast<uint8_t*>(uintptr_t(1));
    CHECK(replay_fragment_compile_case(decoded, true) == c.source);
    auto overflow = c; overflow.backing[0].host.offset = UINT64_MAX;
    CHECK(!error([&] { replay_fragment_compile_case(overflow, false); }).empty());
    auto missing = c; missing.backing[0].host.blob = CompileCaseBacking::kUnavailable;
    CHECK(!error([&] { replay_fragment_compile_case(missing, false); }).empty());
    auto alias = c; alias.blobs[1].alias_of = 1;
    CHECK(!error([&] { encode_fragment_compile_case(alias); }).empty());
    auto special = table; special.resources[0].indirect_buffer_contract_tag = 1;
    CHECK(!produce(green, false, &special).complete);
    auto too_many = table; too_many.resources.resize(kCompileCaseMaxResources + 1);
    FragmentCompileCase budget;
    CHECK(error([&] { own_fragment_compile_case_resources(budget, &too_many); }).find("count budget") != std::string::npos);
    auto huge = table; huge.owned_host_data[0] = std::make_shared<std::vector<uint8_t>>(kCompileCaseMaxPayloadBytes + 1);
    huge.owned_diagnostic_data.clear(); huge.resources[0].host_data = huge.owned_host_data[0]->data();
    huge.resources[0].host_data_prefix_bytes = 0; huge.resources[0].host_data_size = huge.owned_host_data[0]->size();
    CHECK(error([&] { FragmentCompileCase x; own_fragment_compile_case_resources(x, &huge); }).find("payload budget") != std::string::npos);
    // Metadata-only pixels can be huge and unowned; no tiny dummy allocation is substituted.
    ShaderResourceTable opaque_table; ShaderResource image; image.cls = ResourceClass::Texture;
    image.host_data = reinterpret_cast<uint8_t*>(uintptr_t(0x100000)); image.host_data_size = UINT64_C(1) << 40;
    image.dcc_metadata_host_data = image.host_data; image.dcc_metadata_host_data_size = 32;
    opaque_table.resources = {image};
    auto opaque = produce(green, false, &opaque_table);
    CHECK(opaque.complete && opaque.blobs.size() == 1 && opaque.blobs[0].opaque && !opaque.blobs[0].bytes);
    CHECK(opaque.backing[0].host.blob == opaque.backing[0].dcc.blob && opaque.resources.resources[0].host_data == nullptr);
    CHECK(replay_fragment_compile_case(opaque, true) == opaque.source);
    { const auto& input = opaque.resources.resources[0];
      CompilerResourceScope scope({{&input, true, false, {}}});
      CHECK(compiler_resource_has_host_data(input));
      CHECK(error([&] { compiler_resource_data(input, 1); }).find("opaque") != std::string::npos);
      CHECK(error([&] { compiler_resource_forbid_guest_read(); }).find("guest-memory") != std::string::npos);
      ShaderResource unknown;
      CHECK(error([&] { compiler_resource_has_host_data(unknown); }).find("unknown") != std::string::npos); }
    // The resource class does not turn a live guest pointer into a compiler byte dependency.
    // Ordinary unowned buffers are complete when the actual invocation consumes metadata only.
    for (const auto cls : {ResourceClass::ConstantBuffer, ResourceClass::VertexBuffer}) {
        auto live = opaque_table; live.resources[0].cls = cls;
        auto metadata_only = produce(green, false, &live);
        CHECK(metadata_only.complete && solid_green(metadata_only.source));
        CHECK(metadata_only.blobs[0].opaque && !metadata_only.blobs[0].bytes);
        CHECK(replay_fragment_compile_case(metadata_only, true) == metadata_only.source);
        const auto& input = metadata_only.resources.resources[0];
        CompilerResourceScope scope({{&input, true, false, {}}});
        CHECK(compiler_resource_has_host_data(input));
        CHECK(error([&] { compiler_resource_data(input, 4); }).find("opaque") != std::string::npos);
        // Exercise a real existing live-validation entry, not a synthetic dereference. It must
        // decline its guest reread before parsing any pointer packet under offline ownership.
        CHECK(error([&] { current_indirect_buffer_shadow_matches(metadata_only.resources,
            input, IndirectBufferShadowLayout{}, {}); }).find("guest-memory") != std::string::npos);
    }
    { const auto& input = c.resources.resources[0];
      CompilerResourceScope scope({{&input, true, true, {input.host_data, size_t(input.host_data_size)}}});
      CHECK(compiler_resource_data(input, 4) == input.host_data);
      CHECK(compiler_resource_data(input, 4)[0] == 0x5a);
      CHECK(error([&] { compiler_resource_data(input, input.host_data_size + 1); }).find("out-of-bounds") != std::string::npos); }
    // Independent per-field mutation coverage prevents the shared encoder/decoder walk from
    // making an omitted field invisible to a same-schema round trip.
    auto specimen = c; specimen.complete = false; specimen.reason = "schema-field-test";
    const auto original = encode_fragment_compile_case(specimen);
#define FIELD(member, v) do { auto x = specimen; x.resources.resources[0].member = (v); \
    auto bytes = encode_fragment_compile_case(x); CHECK(bytes != original); \
    auto y = decode_fragment_compile_case(bytes); CHECK(y.resources.resources[0].member == (v)); ++field_checks; } while (0)
    FIELD(cls, ResourceClass::Texture); FIELD(format, DataFormat::Uint32); FIELD(num_components, 4u);
    FIELD(binding, 9u); FIELD(gpu_addr, UINT64_C(0x888880)); FIELD(size, 96u); FIELD(stride, 16u);
    FIELD(srt_offset, 7u); FIELD(sgpr_base, 24u); FIELD(table_index_count, 2u); FIELD(table_entry_stride, 32u);
    FIELD(table_index_sgpr, 3u); FIELD(table_selector_mode, BufferTableSelectorMode::DynamicSbufferByteOffset);
    FIELD(table_load_pc, 17u); FIELD(direct_vsharp_sh_register_base, 77u); FIELD(fetch_pc, 11u);
    FIELD(nested_raw_snapshot_admitted, true); FIELD(fetch_index_mode, VertexFetchIndexMode::Instance);
    FIELD(owned_nested_snapshot_bytes, UINT32_MAX);
    FIELD(bvh_box_grow, 8u); FIELD(bvh_sort_enabled, true); FIELD(flat_base_sgpr, 28u);
    FIELD(img_dim, 2u); FIELD(width, 64u); FIELD(height, 48u); FIELD(depth, 3u); FIELD(sample_count, 4u);
    FIELD(tile_mode, 5u); FIELD(linear_row_pitch_bytes, 512u); FIELD(declared_mip_levels, 3u);
    FIELD(mip_chain_element_width, 32u); FIELD(mip_chain_element_height, 16u); FIELD(mip_chain_bytes_per_block, 4u);
    FIELD(mip_chain_max_level, 5u); FIELD(mip_chain_base_level, 2u); FIELD(in_mip_tail, true);
    FIELD(mip_tail_offset, 64u); FIELD(mip_tail_bytes, 128u); FIELD(mip_tail_x, 2u); FIELD(mip_tail_y, 3u);
    FIELD(layer_stride_bytes, 512u); FIELD(layer_mip_offset_bytes, 128u); FIELD(proven_zero_mip, true);
    FIELD(srgb, true); FIELD(sampler_sgpr_base, 32u); FIELD(mag_filter, 0u); FIELD(min_filter, 0u);
    FIELD(mip_filter, 2u); FIELD(addr_uvw[0], 1u); FIELD(addr_uvw[1], 1u); FIELD(addr_uvw[2], 3u);
    FIELD(border_color_type, 2u); FIELD(min_lod, 1.0f); FIELD(max_lod, 2.0f); FIELD(lod_bias, 0.5f);
    FIELD(max_aniso_ratio, 3u); FIELD(depth_compare_func, 2u); FIELD(depth_compare, true); FIELD(unnormalized, true);
    FIELD(swizzle[0], 6u); FIELD(swizzle[1], 7u); FIELD(swizzle[2], 1u); FIELD(swizzle[3], 0u);
    FIELD(max_uncompressed_block_size, 1u); FIELD(max_compressed_block_size, 1u); FIELD(meta_pipe_aligned, true);
    FIELD(write_compress_enabled, true); FIELD(compression_enabled, true); FIELD(alpha_is_on_msb, true);
    FIELD(color_transform, true); FIELD(metadata_addr, UINT64_C(0x333330)); FIELD(dcc_metadata_size, 8u);
    FIELD(dcc_metadata_host_data_size, UINT64_C(8));
    FIELD(host_data_size, UINT64_C(100)); FIELD(host_data_prefix_bytes, UINT64_C(12));
    FIELD(atomic_x2_record_count, 3u); FIELD(scalar_raw_pointer_word_hi, 17u); FIELD(selected_sbuffer_soffset, 8u);
    FIELD(selected_sbuffer_words[0], 1u); FIELD(selected_sbuffer_words[1], 2u);
    FIELD(selected_sbuffer_words[2], 3u); FIELD(selected_sbuffer_words[3], 4u);
    FIELD(indirect_buffer_contract_tag, 1u); FIELD(indirect_buffer_binding_bytes, 8u); FIELD(indirect_buffer_slot_count, 3u);
    FIELD(indirect_buffer_header_bytes, 16u); FIELD(indirect_buffer_slot_bytes, 32u);
    FIELD(indirect_pointer_relocation.carrier_version, 1u); FIELD(indirect_pointer_relocation.proof_schema, 2u);
    FIELD(indirect_pointer_relocation.binding_bytes, 64u); FIELD(indirect_pointer_relocation.record_count, 2u);
    FIELD(indirect_pointer_relocation.segment_count, 3u); FIELD(indirect_pointer_relocation.segment_directory_byte_offset, 16u);
    FIELD(indirect_pointer_relocation.proof_fingerprint, UINT64_C(0x12345)); FIELD(scalar_buffer_dword_count, 16u);
    FIELD(raw_register_snapshot, true); FIELD(owned_raw_snapshot_bytes, 16u);
#undef FIELD
    auto invalid_enum = specimen; invalid_enum.resources.resources[0].cls = static_cast<ResourceClass>(999);
    CHECK(!error([&] { encode_fragment_compile_case(invalid_enum); }).empty());
    (void)produced;
}
static void owned_marker_tests() {
    // Independent schema-1 wire fixture, without the current encoder or shared field walk.
    // It is an inspectable incomplete case: no code, resource payload or semantic choices.
    std::vector<uint8_t> legacy{'P','R','F','C','A','S','E',0};
    const auto put = [&](uint64_t value, unsigned bytes) {
        for (unsigned k = 0; k < bytes; ++k) legacy.push_back(uint8_t(value >> (8u * k)));
    };
    const auto text = [&](std::string_view value) {
        put(value.size(), 4); legacy.insert(legacy.end(), value.begin(), value.end());
    };
    put(1, 4); put(0, 1); text("hand-built-v1"); text(""); text("");
    put(0, 1); put(0x123400, 8); put(0, 4); put(0, 4); // outcome, address, code, SOURCE
    for (unsigned k = 0; k < 3; ++k) put(0, 1); // optional input tables
    for (unsigned k = 0; k < 35; ++k) put(0, 4); // 32 controls and three masks
    put(0, 1); put(0, 4); put(0, 4); // consumption known, system input ena/addr
    for (unsigned k = 0; k < 103; ++k) put(UINT32_MAX, 4); // interpolation locations
    for (unsigned k = 0; k < 4; ++k) put(0, 4); // interpolation masks
    put(0, 1); put(1, 1); put(0, 1); put(0, 1); put(0, 1); // geometry, valid, wave, MODE
    put(UINT32_MAX, 4); put(0, 4); put(0, 8); put(UINT32_MAX, 4); put(UINT32_MAX, 4);
    for (unsigned k = 0; k < 5; ++k) put(0, 4); // vertices, resources, blobs, backing, choice error
    put(0, 4); put(0, 8); rechecksum(legacy); // choice count and checksum
    const auto old = decode_fragment_compile_case(legacy);
    CHECK(!old.complete && old.reason == "hand-built-v1" && old.program_address == 0x123400);
    CHECK(old.resources.resources.empty() && old.resources.owned_raw_snapshot_requirements.empty());

    for (bool wide8 : {false, true}) {
        const uint32_t size = wide8 ? 32u : 16u, last = wide8 ? 7u : 3u;
        // Highest parent word determines the register-offset child read. Both are ordinary
        // scalar-address data; SOURCE consumes metadata, not the backing bytes themselves.
        const std::vector<uint32_t> code{
            wide8 ? 0xf40c0600u : 0xf4080600u, 0xfa000004u,
            0xbe800380u, 0xbe810380u,
            0x8f6b8400u | (24u + last), 0x876bff6bu, 0x1f0u,
            wide8 ? 0xf40c0201u : 0xf4080201u, 0xd6000000u,
            wide8 ? 0x7e00020fu : 0x7e00020bu,
            0x7c040080u, 0xd5010001u, 128u | (242u << 9u) | (106u << 18u),
            0xf800180fu, 0x01010101u, 0xbf810000u};
        ShaderResourceTable table;
        for (uint32_t k = 0; k < 2; ++k) {
            auto allocation = std::make_shared<std::vector<uint8_t>>(size, 0x5a);
            ShaderResource resource;
            resource.cls = ResourceClass::ConstantBuffer; resource.format = DataFormat::Uint32;
            resource.binding = 2u + k; resource.gpu_addr = k ? 0x300020 : 0x200004;
            resource.size = size; resource.fetch_pc = k ? 7u : 0u;
            resource.host_data = allocation->data(); resource.host_data_size = size;
            resource.owned_raw_snapshot_bytes = k ? 0u : size;
            resource.raw_register_snapshot = k != 0;
            table.owned_host_data.push_back(std::move(allocation));
            table.resources.push_back(resource);
        }
        table.owned_raw_snapshot_requirements.emplace_back(0u, size);
        std::vector<Rdna2Inst> ins; rdna2_walk(code.data(), code.size(), ins);
        CHECK(rdna2_owned_raw_wide_data_loads(ins) == std::vector<uint32_t>{0u});
        const auto check_roundtrip = [&](const ShaderResourceTable& input, bool produced) {
            const auto c = produce(code, false, &input);
            CHECK(c.complete && c.expected_produced == produced && c.source.empty() == !produced);
            const auto wire = encode_v5(c);
            CHECK(wire[8] == 5 && wire[9] == 0 && wire[10] == 0 && wire[11] == 0);
            const auto decoded = decode_fragment_compile_case(wire);
            CHECK(decoded.resources.resources[0].owned_raw_snapshot_bytes ==
                  input.resources[0].owned_raw_snapshot_bytes);
            CHECK(decoded.resources.owned_raw_snapshot_requirements.empty());
            CHECK(decoded.blobs[0].opaque == c.blobs[0].opaque &&
                  (c.blobs[0].opaque ? !decoded.blobs[0].bytes :
                      decoded.blobs[0].bytes && *decoded.blobs[0].bytes == *c.blobs[0].bytes));
            CHECK(replay_fragment_compile_case(decoded, true) == c.source);
            std::string refusal;
            CHECK(replay_fragment_compile_case(decoded, false, &refusal) == c.source);
            CHECK(produced ? refusal.empty()
                           : !refusal.empty() &&
                                 recompile_refusal_identity(refusal) == c.expected_reject);
            return wire;
        };
        const auto wire = check_roundtrip(table, true);
        auto malformed = table; malformed.resources[0].owned_raw_snapshot_bytes = wide8 ? 16u : 32u;
        check_roundtrip(malformed, false);
        malformed.resources[0].owned_raw_snapshot_bytes = UINT32_MAX;
        check_roundtrip(malformed, false);
        auto short_parent = table; short_parent.resources[0].host_data_size = size - 4u;
        check_roundtrip(short_parent, false);
        auto missing_parent = table; missing_parent.resources[0].host_data = nullptr;
        missing_parent.resources[0].host_data_size = 0;
        check_roundtrip(missing_parent, false);

        // Opaque original presence is metadata, not a dummy pointer or an owned byte span.
        auto opaque = table; opaque.owned_host_data.clear();
        for (auto& r : opaque.resources) r.host_data = reinterpret_cast<uint8_t*>(uintptr_t(r.gpu_addr));
        check_roundtrip(opaque, true);
        auto opaque_bad = opaque; opaque_bad.resources[0].owned_raw_snapshot_bytes = wide8 ? 16u : 32u;
        check_roundtrip(opaque_bad, false);
        auto opaque_short = opaque; opaque_short.resources[0].host_data_size = size - 4u;
        check_roundtrip(opaque_short, false);
        auto opaque_missing = opaque; opaque_missing.resources[0].host_data = nullptr;
        opaque_missing.resources[0].host_data_size = 0;
        check_roundtrip(opaque_missing, false);
        const auto opaque_case = produce(code, false, &opaque);
        CHECK(opaque_case.complete && opaque_case.blobs.size() == 2);
        CHECK(opaque_case.source == produce(code, false, &table).source);
        const auto& input = opaque_case.resources.resources[0];
        CHECK(!input.host_data && opaque_case.blobs[0].opaque && !opaque_case.blobs[0].bytes);
        { CompilerResourceScope scope({{&input, true, false, {}}});
          CHECK(compiler_resource_has_host_data(input));
          CHECK(error([&] { compiler_resource_data(input, size); }).find("opaque") != std::string::npos); }

        // The append-only tail's count must match the prefix's exact resource count.
        const size_t tail = wire.size() - 8u - 8u - 1u - 8u * (1u + table.resources.size());
        auto wrong_count = wire; wrong_count[tail] = 1; rechecksum(wrong_count);
        CHECK(error([&] { decode_fragment_compile_case(wrong_count); }).find("marker/resource count") != std::string::npos);
        auto huge_count = wire; huge_count[tail] = 1; huge_count[tail + 1] = 2; rechecksum(huge_count);
        CHECK(error([&] { decode_fragment_compile_case(huge_count); }).find("count bound") != std::string::npos);
        auto short_tail = wire; short_tail.erase(short_tail.end() - 9); rechecksum(short_tail);
        CHECK(error([&] { decode_fragment_compile_case(short_tail); }).find("truncated") != std::string::npos);
        auto extra_tail = wire; extra_tail.insert(extra_tail.end() - 8, 0); rechecksum(extra_tail);
        CHECK(error([&] { decode_fragment_compile_case(extra_tail); }).find("trailing") != std::string::npos);

        // Strip nested schema5 before constructing the genuine official schema4 prefix.
        auto v4 = wire;
        const size_t nested_tail = 4u * (1u + table.resources.size());
        v4.erase(v4.end() - 8u - nested_tail, v4.end() - 8u); v4[8] = 4; rechecksum(v4);
        const auto decoded_v4 = decode_fragment_compile_case(v4);
        CHECK(decoded_v4.complete && decoded_v4.resources.resources[0].owned_raw_snapshot_bytes == size &&
              replay_fragment_compile_case(decoded_v4, true) == produce(code, false, &table).source);
        // A historical v3 retains its exact markers/profile but lacks launch flags.
        auto v3 = v4; v3.erase(v3.end() - 16, v3.end() - 8); v3[8] = 3; rechecksum(v3);
        const auto decoded_v3 = decode_fragment_compile_case(v3);
        CHECK(!decoded_v3.complete && decoded_v3.reason == "fragment-float-flags-unavailable" &&
              decoded_v3.float_transport == FloatTransportConfig{} &&
              decoded_v3.float_flags == FragmentFloatFlags{} &&
              decoded_v3.resources.resources[0].owned_raw_snapshot_bytes == size);
        CHECK(error([&] { replay_fragment_compile_case(decoded_v3, true); }).find("INCOMPLETE") != std::string::npos);
        // A historical v2 retains its exact markers but lacks transport, so cannot replay.
        auto v2 = v3; v2.erase(v2.end() - 9); v2[8] = 2; rechecksum(v2);
        const auto decoded_v2 = decode_fragment_compile_case(v2);
        CHECK(!decoded_v2.complete && decoded_v2.reason == "fragment-transport-config-unavailable" &&
              decoded_v2.float_transport == FloatTransportConfig{} &&
              decoded_v2.resources.resources[0].owned_raw_snapshot_bytes == size);
        CHECK(error([&] { replay_fragment_compile_case(decoded_v2, true); }).find("INCOMPLETE") != std::string::npos);
        // A historical v1 resource has no marker or transport. Its retained code/payload
        // remain inspectable, but neither absent input is invented for replay.
        auto markerless = table; markerless.resources[0].owned_raw_snapshot_bytes = 0;
        auto v1 = check_roundtrip(markerless, true);
        const size_t v1_tail = v1.size() - 8u - 8u - 1u - 8u * (1u + markerless.resources.size());
        v1.erase(v1.begin() + v1_tail, v1.end() - 8); v1[8] = 1; rechecksum(v1);
        const auto decoded_v1 = decode_fragment_compile_case(v1);
        CHECK(decoded_v1.resources.resources[0].owned_raw_snapshot_bytes == 0 && !decoded_v1.complete &&
              decoded_v1.float_transport == FloatTransportConfig{} &&
              decoded_v1.source == produce(code, false, &markerless).source);
        CHECK(error([&] { replay_fragment_compile_case(decoded_v1, true); }).find("INCOMPLETE") != std::string::npos);
    }
}
static void nested_marker_tests() {
    for (bool wide8 : {false, true}) {
        const uint32_t width = wide8 ? 32u : 16u;
        const std::vector<uint32_t> code{
            wide8 ? 0xf40c0a00u : 0xf4080a00u, 0xfa000004u,
            wide8 ? 0xf40c0b14u : 0xf4080b14u, 0xfa000010u,
            0x7e000200u | (wide8 ? 51u : 47u),
            0x7e0202f0u, 0x7e0402f2u, 0x7e0602f2u,
            0xf800180fu, 0x03020100u, 0xbf810000u};
        std::vector<Rdna2Inst> ins; rdna2_walk(code.data(), code.size(), ins);
        CHECK((rdna2_owned_nested_wide_chains(ins) ==
            std::vector<RawNestedWideChain>{{0u, 2u, width, width, 4u, 16u}}));
        ShaderResourceTable table;
        for (uint32_t pc : {0u, 2u}) {
            auto owner = std::make_shared<std::vector<uint8_t>>(width, 0x5a);
            const uint64_t pointer = 0x300000u;
            if (pc == 0u) std::memcpy(owner->data(), &pointer, sizeof(pointer));
            ShaderResource r; r.cls = ResourceClass::ConstantBuffer;
            r.format = DataFormat::Uint32; r.num_components = 1;
            r.binding = pc ? 3u : 2u; r.fetch_pc = pc;
            r.gpu_addr = pc ? 0x300010u : 0x200004u; r.size = width;
            r.host_data = owner->data(); r.host_data_size = width;
            r.owned_nested_snapshot_bytes = width;
            table.resources.push_back(r); table.owned_host_data.push_back(std::move(owner));
        }
        constexpr FloatTransportConfig explicit_transport{FloatTransportProfile::ExplicitNonFinite32};
        constexpr FragmentFloatFlags launch_flags{true, true, false};
        constexpr FragmentLaunchRsrc1 launch_word{true, 0x20810000u};
        const auto roundtrip = [&](const ShaderResourceTable& input, bool produced,
                                   FloatTransportConfig transport = {FloatTransportProfile::ExplicitNonFinite32}) {
            const auto c = produce(code, false, &input, {}, transport, launch_flags, launch_word);
            CHECK(c.complete && c.expected_produced == produced && c.source.empty() == !produced);
            const auto wire = encode_v5(c);
            const auto decoded = decode_fragment_compile_case(wire);
            CHECK(wire[8] == 5u && decoded.float_transport == transport &&
                  decoded.float_flags == launch_flags && decoded.launch_rsrc1 == launch_word);
            CHECK(decoded.resources.owned_nested_snapshot_requirements.empty());
            for (size_t k = 0; k < input.resources.size(); ++k)
                CHECK(decoded.resources.resources[k].owned_nested_snapshot_bytes ==
                      input.resources[k].owned_nested_snapshot_bytes);
            for (size_t k = 0; k < c.blobs.size(); ++k)
                CHECK(decoded.blobs[k].opaque == c.blobs[k].opaque &&
                      (c.blobs[k].opaque ? !decoded.blobs[k].bytes :
                          decoded.blobs[k].bytes && *decoded.blobs[k].bytes == *c.blobs[k].bytes));
            std::string refusal;
            CHECK(replay_fragment_compile_case(decoded, true) == c.source);
            CHECK(replay_fragment_compile_case(decoded, false, &refusal) == c.source);
            CHECK(produced ? refusal.empty()
                           : !refusal.empty() &&
                                 recompile_refusal_identity(refusal) == c.expected_reject);
            return c;
        };
        const auto positive = roundtrip(table, true);
        CHECK(!float_transport_module_supported(positive.source.data(), positive.source.size(),
              {FloatTransportProfile::Implicit}));
        for (const FloatTransportConfig transport : {FloatTransportConfig{},
                                                    FloatTransportConfig{FloatTransportProfile::Implicit}}) {
            const auto ordinary = roundtrip(table, true, transport);
            CHECK(float_transport_module_supported(ordinary.source.data(), ordinary.source.size(),
                  {FloatTransportProfile::Implicit}));
        }
        clear_shader_recompile_cache();
        uint64_t identity = 0;
        const auto warm_source = recompile_graphics_shader_cached(ShaderProgramStage::Fragment,
            code.data(), code.size(), &table, nullptr, nullptr, &identity,
            false, 0u, false, {}, {}, explicit_transport, launch_flags, launch_word);
        CHECK(warm_source == positive.source && identity != 0u);
        const uint64_t valid_identity = identity;
        ShaderResourceTable empty;
        CHECK(recompile_graphics_shader_cached(ShaderProgramStage::Fragment,
            code.data(), code.size(), &empty, nullptr, nullptr, &identity,
            false, 0u, false, {}, {}, explicit_transport, launch_flags, launch_word).empty() && identity != 0u && identity != valid_identity);
        CHECK(recompile_graphics_shader_cached(ShaderProgramStage::Fragment,
            code.data(), code.size(), &table, nullptr, nullptr, &identity,
            false, 0u, false, {}, {}, explicit_transport, launch_flags, launch_word) == warm_source && identity == valid_identity);
        auto opaque = table; opaque.owned_host_data.clear();
        const auto opaque_positive = roundtrip(opaque, true);
        CHECK(opaque_positive.source == positive.source && opaque_positive.blobs.size() == 2u);
        { const auto& resource = opaque_positive.resources.resources[0];
          CompilerResourceScope scope({{&resource, true, false, {}}});
          CHECK(compiler_resource_has_host_data(resource));
          CHECK(error([&] { compiler_resource_data(resource, width); }).find("opaque") != std::string::npos); }
        for (uint32_t index : {0u, 1u}) {
            for (uint32_t marker : {0u, wide8 ? 16u : 32u, UINT32_MAX}) {
                auto bad = table; bad.resources[index].owned_nested_snapshot_bytes = marker;
                roundtrip(bad, false);
                auto opaque_bad = opaque; opaque_bad.resources[index].owned_nested_snapshot_bytes = marker;
                roundtrip(opaque_bad, false);
            }
            auto short_source = opaque; short_source.resources[index].host_data_size = width - 4u;
            roundtrip(short_source, false);
            auto missing = opaque; missing.resources[index].host_data = nullptr;
            missing.resources[index].host_data_size = 0;
            roundtrip(missing, false);
        }
        auto duplicate = table; duplicate.resources.push_back(table.resources[0]);
        roundtrip(duplicate, false);
        // A genuine main schema 4 retains profile, launch context and SOURCE without a nested obligation.
        // It decodes completely but cannot replay the schema-5 owned result.
        auto legacy = encode_v5(positive);
        const size_t tail = legacy.size() - 8u - 4u * (1u + table.resources.size());
        legacy.erase(legacy.begin() + tail, legacy.end() - 8); legacy[8] = 4; rechecksum(legacy);
        const auto old = decode_fragment_compile_case(legacy);
        CHECK(old.complete && old.float_transport == explicit_transport &&
              old.float_flags == launch_flags && old.launch_rsrc1 == launch_word && old.source == positive.source &&
              old.resources.resources[0].owned_nested_snapshot_bytes == 0u);
        CHECK(!error([&] { replay_fragment_compile_case(old, true); }).empty());
        std::string legacy_refusal;
        CHECK(replay_fragment_compile_case(old, false, &legacy_refusal).empty() && !legacy_refusal.empty());
        auto writer = code; writer.insert(writer.end() - 1, {0xe0700000u, 0x80000100u});
        std::vector<Rdna2Inst> with_writer; rdna2_walk(writer.data(), writer.size(), with_writer);
        CHECK(rdna2_owned_nested_wide_chains(with_writer).empty());
        const auto refused = produce(writer, false, &table);
        CHECK(refused.complete && !refused.expected_produced && refused.source.empty());
    }
}

static void cache_tests() {
    const auto root = prosper_test::test_scratch_dir();
    const auto cold_dir = root / "cold", warm_dir = root / "warm", missing_dir = root / "missing";
    env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", cold_dir.string().c_str()); clear_shader_recompile_cache();
    ShaderResourceTable table; ShaderResource r; r.gpu_addr = 0x111000; r.size = 128; table.resources.push_back(r);
    auto code = green;
    auto cold = recompile_graphics_shader_cached(ShaderProgramStage::Fragment, code.data(), code.size(), &table);
    CHECK(solid_green(cold)); CHECK(files(cold_dir).size() == 1);
    if (files(cold_dir).empty()) return;
    const auto producer = read_fragment_compile_case(files(cold_dir)[0]);
    CHECK(producer.complete && producer.code == code && producer.resources.resources[0].gpu_addr == 0x111000);
    const auto before = shader_recompile_cache_stats();
    table.resources[0].gpu_addr = 0x222000; table.resources[0].size = 256;
    env("PROSPER_FS_TAP", "0:0"); env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", warm_dir.string().c_str());
    auto warm = recompile_graphics_shader_cached(ShaderProgramStage::Fragment, code.data(), code.size(), &table);
    const auto after = shader_recompile_cache_stats();
    CHECK(warm == cold && after.hits == before.hits + 1 && after.misses == before.misses);
    CHECK(files(warm_dir).size() == 1);
    if (!files(warm_dir).empty()) {
        const auto retained = read_fragment_compile_case(files(warm_dir)[0]);
        CHECK(encode_fragment_compile_case(retained) == encode_fragment_compile_case(producer));
        CHECK(replay_fragment_compile_case(retained, true) == cold);
    }
    auto same = recompile_graphics_shader_cached(ShaderProgramStage::Fragment, code.data(), code.size(), &table);
    CHECK(same == warm && files(warm_dir).size() == 1);
    env("PROSPER_FS_TAP", nullptr);
    env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", nullptr); clear_shader_recompile_cache();
    (void)recompile_graphics_shader_cached(ShaderProgramStage::Fragment, code.data(), code.size(), &table);
    env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", missing_dir.string().c_str());
    (void)recompile_graphics_shader_cached(ShaderProgramStage::Fragment, code.data(), code.size(), &table);
    CHECK(files(missing_dir).size() == 1);
    if (!files(missing_dir).empty()) {
        const auto missing = read_fragment_compile_case(files(missing_dir)[0]);
        CHECK(!missing.complete && missing.reason == "producing-context-not-retained");
        CHECK(error([&] { replay_fragment_compile_case(missing, false); }).find("INCOMPLETE") != std::string::npos);
    }
    const auto bypass_dir = root / "bypass"; env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", bypass_dir.string().c_str());
    env("PROSPER_NO_SHADER_CACHE", "1");
    auto bypass = recompile_graphics_shader_cached(ShaderProgramStage::Fragment, code.data(), code.size(), &table);
    CHECK(bypass == cold && files(bypass_dir).size() == 1);
    env("PROSPER_NO_SHADER_CACHE", nullptr);
    // Project-owned getpc/V# fixture proves that the producing cache retains compiler-consumed
    // table bytes beyond ENDPGM, rather than capturing only the decoded instruction prefix.
    const std::vector<uint32_t> pcrel = {0xbe841f00u,0x800404b0u,0x82050580u,0xbe860390u,
        0xbe8703ffu,0x10005004u,0x7e020280u,0xe0301000u,0x80010101u,0xbf8c3f70u,
        0xf800180fu,0x01010101u,0xbf810000u,7u,11u,13u,17u};
    const auto tail_dir = root / "tail"; env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", tail_dir.string().c_str());
    ShaderResourceTable empty;
    auto with_tail = recompile_graphics_shader_cached(ShaderProgramStage::Fragment, pcrel.data(), pcrel.size(), &empty);
    CHECK(!with_tail.empty() && files(tail_dir).size() == 1);
    if (!files(tail_dir).empty()) {
        const auto retained = read_fragment_compile_case(files(tail_dir)[0]);
        CHECK(retained.complete && retained.code == pcrel && replay_fragment_compile_case(retained, true) == with_tail);
        auto lost = retained; lost.code.resize(13);
        CHECK(!error([&] { replay_fragment_compile_case(lost, true); }).empty());
    }
    env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", nullptr);
}
static void atomic_tests(const FragmentCompileCase& c) {
    const auto path = prosper_test::test_scratch_path("atomic.prfc"); write_fragment_compile_case(path, c);
    auto invalid = c; invalid.code.clear();
    CHECK(!error([&] { write_fragment_compile_case(path, invalid); }).empty());
    CHECK(encode_fragment_compile_case(read_fragment_compile_case(path)) == encode_fragment_compile_case(c));
    auto other = produce(green, true);
    CHECK(!error([&] { write_fragment_compile_case(path, other, false); }).empty());
    CHECK(encode_fragment_compile_case(read_fragment_compile_case(path)) == encode_fragment_compile_case(c));
    std::atomic<unsigned> errors{0};
    std::thread a([&] { for (unsigned k = 0; k < 8; ++k) if (!error([&] { write_fragment_compile_case(path, c); }).empty()) ++errors; });
    std::thread b([&] { for (unsigned k = 0; k < 8; ++k) if (!error([&] { write_fragment_compile_case(path, other); }).empty()) ++errors; });
    a.join(); b.join(); CHECK(errors == 0);
    const auto final = encode_fragment_compile_case(read_fragment_compile_case(path));
    CHECK(final == encode_fragment_compile_case(c) || final == encode_fragment_compile_case(other));
    for (const auto& item : std::filesystem::directory_iterator(path.parent_path()))
        CHECK(item.path().filename().string().find("atomic.prfc.tmp-") == std::string::npos);
}
static void mode_tests() {
    const auto compare = rdna2_decode_one(mode_probe.data() + 2, 2);
    CHECK(compare.fmt == Rdna2Format::VOPC && compare.opcode == 2 && compare.dst.value == 106 &&
          compare.src[0].kind == OperandKind::InlineInt && compare.src[0].value == 0 &&
          compare.src[1].kind == OperandKind::VGPR && compare.src[1].value == 0);
    for (const bool wave32 : {false, true}) {
        const auto flush = produce(mode_probe, wave32, nullptr, {true, 0});
        const auto preserve = produce(mode_probe, wave32, nullptr, {true, 16});
        CHECK(flush.complete && preserve.complete && flush.source != preserve.source);
        CHECK(constant_color(flush.source, {0x3f800000, 0x3f800000, 0, 0x3f800000}));
        CHECK(solid_green(preserve.source));
        CHECK(replay_fragment_compile_case(decode_fragment_compile_case(encode_fragment_compile_case(flush)), true) == flush.source);
        CHECK(replay_fragment_compile_case(decode_fragment_compile_case(encode_fragment_compile_case(preserve)), true) == preserve.source);
        auto lost_mode = flush; lost_mode.float_mode = preserve.float_mode;
        CHECK(error([&] { replay_fragment_compile_case(lost_mode, true); }).find("SOURCE differs") != std::string::npos);
    }
    for (unsigned byte = 0; byte < 256; ++byte) {
        const FragmentFloatMode mode{true, uint8_t(byte)};
        const auto c = produce(green, false, nullptr, mode);
        const auto decoded = decode_fragment_compile_case(encode_fragment_compile_case(c));
        CHECK(c.complete && decoded.float_mode == mode && replay_fragment_compile_case(decoded, true) == c.source);
    }
    const auto directory = prosper_test::test_scratch_dir() / "mode";
    clear_shader_recompile_cache(); env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", directory.string().c_str());
    const auto compile = [&](FragmentFloatMode mode) {
        return recompile_graphics_shader_cached(ShaderProgramStage::Fragment, mode_probe.data(), mode_probe.size(),
            nullptr, nullptr, nullptr, nullptr, false, 0, false, {}, mode);
    };
    const auto flush = compile({true, 0}), preserve = compile({true, 16});
    const auto before = shader_recompile_cache_stats();
    CHECK(flush != preserve && solid_green(preserve));
    CHECK(compile({true, 0}) == flush && shader_recompile_cache_stats().hits == before.hits + 1);
    CHECK(files(directory).size() == 2);
    for (const auto& path : files(directory)) {
        const auto c = read_fragment_compile_case(path);
        CHECK(c.complete && c.float_mode.available && (c.float_mode.value == 0 || c.float_mode.value == 16));
        CHECK(c.source == (c.float_mode.value == 0 ? flush : preserve) && replay_fragment_compile_case(c, true) == c.source);
    }
    env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", nullptr);
}
static void transport_tests() {
    reset_float_controls_support_for_test();
    constexpr FloatTransportConfig profiles[] = {{FloatTransportProfile::Unknown},
        {FloatTransportProfile::Implicit}, {FloatTransportProfile::ExplicitNonFinite32}};
    const std::vector<uint32_t> color = {0x40400000u, 0, 0, 0x3f800000u};
    for (bool wave32 : {false, true}) for (const auto profile : profiles) {
        const auto c = produce(add_probe, wave32, nullptr, {true, 0x31}, profile);
        CHECK(c.complete && constant_color(c.source, color));
        const auto wire = encode_v5(c);
        CHECK(wire.size() > 33 && wire[8] == 5 && wire[wire.size() - 21] == uint8_t(profile.profile));
        const auto decoded = decode_fragment_compile_case(wire);
        CHECK(decoded.complete && decoded.float_transport == profile && decoded.code == c.code);
        CHECK(replay_fragment_compile_case(decoded, true) == c.source);
        unsigned legacy_reads = 0;
        for (const auto& read : c.choices.reads) if (read.choice == CompilerChoice::FloatControls) ++legacy_reads;
        CHECK(legacy_reads == (profile.explicit_nonfinite32() ? 0u : 1u));
        CHECK(float_transport_module_supported(c.source.data(), c.source.size(),
            {FloatTransportProfile::Implicit}) == !profile.explicit_nonfinite32());

        auto legacy4 = wire;
        legacy4.erase(legacy4.end() - 12, legacy4.end() - 8); legacy4[8] = 4; rechecksum(legacy4);
        const auto retained = decode_fragment_compile_case(legacy4);
        CHECK(retained.complete && retained.float_transport == profile && retained.source == c.source &&
              replay_fragment_compile_case(retained, true) == c.source);
        auto legacy3 = legacy4;
        legacy3.erase(legacy3.end() - 16, legacy3.end() - 8); // genuine schema-3 prefix
        legacy3[8] = 3; rechecksum(legacy3);
        const auto old3 = decode_fragment_compile_case(legacy3);
        CHECK(!old3.complete && old3.reason == "fragment-float-flags-unavailable" &&
            old3.float_transport == profile && old3.float_flags == FragmentFloatFlags{} &&
            old3.source == c.source && old3.code == c.code);
        CHECK(error([&] { replay_fragment_compile_case(old3, false); }).find("INCOMPLETE") != std::string::npos);
        auto legacy = legacy3;
        legacy.erase(legacy.end() - 9); // genuine schema-2 payload, NOT a version-only relabel
        legacy[8] = 2; rechecksum(legacy);
        const auto old = decode_fragment_compile_case(legacy);
        CHECK(!old.complete && old.reason == "fragment-transport-config-unavailable" &&
            old.float_transport == FloatTransportConfig{} && old.source == c.source && old.code == c.code);
        CHECK(error([&] { replay_fragment_compile_case(old, false); }).find("INCOMPLETE") != std::string::npos);
        // Resource-free schema 2 has an exact zero marker count before its checksum.
        CHECK(legacy.size() > 12 && std::all_of(legacy.end() - 12, legacy.end() - 8, [](uint8_t b) { return b == 0; }));
        legacy.erase(legacy.end() - 12, legacy.end() - 8); legacy[8] = 1; rechecksum(legacy);
        const auto oldest = decode_fragment_compile_case(legacy);
        CHECK(!oldest.complete && oldest.reason == "fragment-transport-config-unavailable" &&
              oldest.float_transport == FloatTransportConfig{} && oldest.source == c.source && oldest.code == c.code);
        CHECK(error([&] { replay_fragment_compile_case(oldest, false); }).find("INCOMPLETE") != std::string::npos);
        auto relabel = wire; relabel[8] = 2; rechecksum(relabel);
        CHECK(error([&] { decode_fragment_compile_case(relabel); }).find("trailing data") != std::string::npos);
        auto missing = wire; missing.erase(missing.end() - 21); rechecksum(missing);
        CHECK(error([&] { decode_fragment_compile_case(missing); }).find("truncated") != std::string::npos);
        auto invalid = wire; invalid[invalid.size() - 21] = 3; rechecksum(invalid);
        CHECK(error([&] { decode_fragment_compile_case(invalid); }).find("noncanonical float transport") != std::string::npos);
        auto invalid_input = c; invalid_input.float_transport.profile = static_cast<FloatTransportProfile>(3);
        CHECK(error([&] { encode_fragment_compile_case(invalid_input); }).find("noncanonical float transport") != std::string::npos);
        if (profile.explicit_nonfinite32()) {
            auto loss = c; loss.float_transport = {};
            CHECK(!error([&] { replay_fragment_compile_case(loss, false); }).empty());
        }
    }
    // The legacy ambient read remains captured only when consumed, and replay does not replace
    // that producing choice with a later publication. Explicit attempts are independent of it.
    const auto implicit = produce(add_probe, false, nullptr, {true, 0x31}, profiles[1]);
    const auto explicit_case = produce(add_probe, false, nullptr, {true, 0x31}, profiles[2]);
    publish_float_controls_support(true, true);
    CHECK(replay_fragment_compile_case(implicit, true) == implicit.source);
    CHECK(replay_fragment_compile_case(explicit_case, true) == explicit_case.source);
    reset_float_controls_support_for_test();

    const auto directory = prosper_test::test_scratch_dir() / "transport";
    clear_shader_recompile_cache(); env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", directory.string().c_str());
    const auto compile = [&](FloatTransportConfig profile) {
        return recompile_graphics_shader_cached_shared(ShaderProgramStage::Fragment,
            add_probe.data(), add_probe.size(), nullptr, nullptr, nullptr, nullptr,
            false, 0, false, {}, {true, 0x31}, profile);
    };
    std::array<SharedShaderWords, 3> outputs;
    for (size_t k = 0; k < 3; ++k) { outputs[k] = compile(profiles[k]); CHECK(outputs[k] && constant_color(*outputs[k], color)); }
    CHECK(outputs[0] != outputs[1] && outputs[1] != outputs[2] && outputs[0] != outputs[2]);
    const auto before = shader_recompile_cache_stats();
    for (size_t k = 0; k < 3; ++k) CHECK(compile(profiles[k]) == outputs[k]);
    const auto after = shader_recompile_cache_stats();
    CHECK(after.hits == before.hits + 3 && after.misses == before.misses);
    const auto captured = files(directory); CHECK(captured.size() == 3);
    unsigned seen = 0;
    for (const auto& path : captured) {
        const auto c = read_fragment_compile_case(path);
        const auto k = size_t(c.float_transport.profile);
        CHECK(c.complete && k < 3);
        if (k < 3) { seen |= 1u << k; CHECK(c.source == *outputs[k] && replay_fragment_compile_case(c, true) == c.source); }
    }
    CHECK(seen == 7);
    env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", nullptr); clear_shader_recompile_cache();
}
static void float_flags_tests() {
    constexpr FragmentFloatFlags flags[] = {{}, {true,false,false}, {true,true,false},
        {true,false,true}, {true,true,true}};
    constexpr FloatTransportConfig profiles[] = {{FloatTransportProfile::Unknown},
        {FloatTransportProfile::Implicit}, {FloatTransportProfile::ExplicitNonFinite32}};
    // Flags, MODE and the host profile are independent retained inputs. This fixture has no
    // OMOD/CLAMP, so its green sink is intentionally invariant, not a modifier-semantics oracle.
    for (bool wave32 : {false,true}) for (auto mode : {FragmentFloatMode{}, FragmentFloatMode{true,0xab}})
        for (auto profile : profiles) for (auto flag : flags) {
            const auto c = produce(green, wave32, nullptr, mode, profile, flag);
            const auto unchanged = produce(green, wave32, nullptr, mode, profile);
            CHECK(c.complete && solid_green(c.source));
            CHECK(c.source == unchanged.source); // retention alone grants no numerical behavior
            const auto wire = encode_v5(c);
            CHECK(wire[8] == 5 && wire[wire.size()-21] == uint8_t(profile.profile) &&
                wire[wire.size()-20] == uint8_t(flag.available) &&
                wire[wire.size()-19] == uint8_t(flag.ieee_mode) &&
                wire[wire.size()-18] == uint8_t(flag.dx10_clamp) &&
                wire[wire.size()-17] == 0);
            const auto decoded = decode_fragment_compile_case(wire);
            CHECK(decoded.complete && decoded.float_flags == flag && decoded.float_mode == mode &&
                decoded.float_transport == profile && decoded.wave32 == wave32);
            CHECK(replay_fragment_compile_case(decoded, true) == c.source);
        }
    const auto c = produce(green, false, nullptr, {}, profiles[2], flags[4]);
    const auto wire = encode_v5(c);
    for (size_t offset : {wire.size()-20, wire.size()-19, wire.size()-18}) {
        auto bad = wire; bad[offset] = 2; rechecksum(bad);
        CHECK(error([&] { decode_fragment_compile_case(bad); }).find("boolean") != std::string::npos);
    }
    auto bad = wire; bad[bad.size()-20] = 0; rechecksum(bad);
    CHECK(error([&] { decode_fragment_compile_case(bad); }).find("noncanonical float flags") != std::string::npos);
    auto bad_input = c; bad_input.float_flags = {false,true,false};
    CHECK(error([&] { encode_fragment_compile_case(bad_input); }).find("noncanonical float flags") != std::string::npos);
    auto relabel = wire; relabel[8] = 2; rechecksum(relabel);
    CHECK(error([&] { decode_fragment_compile_case(relabel); }).find("trailing data") != std::string::npos);
    auto prior = c; prior.complete = false; prior.reason = "prior-input-loss";
    auto old_wire = encode_v5(prior);
    old_wire.erase(old_wire.end()-12, old_wire.end()-8);
    old_wire.erase(old_wire.end()-16, old_wire.end()-8); old_wire[8] = 3; rechecksum(old_wire);
    const auto old = decode_fragment_compile_case(old_wire);
    CHECK(!old.complete && old.reason == "prior-input-loss" && old.float_flags == FragmentFloatFlags{} &&
        old.float_transport == profiles[2]);
    CHECK(error([&] { replay_fragment_compile_case(old, false); }).find("INCOMPLETE") != std::string::npos);

    clear_shader_recompile_cache();
    const auto directory = prosper_test::test_scratch_dir() / "float-flags";
    env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", directory.string().c_str());
    std::array<std::array<SharedShaderWords,5>,3> outputs;
    std::set<const void*> ownership;
    const auto compile = [&](FloatTransportConfig profile, FragmentFloatFlags flag) {
        return recompile_graphics_shader_cached_shared(ShaderProgramStage::Fragment,
            green.data(), green.size(), nullptr, nullptr, nullptr, nullptr, false, 0, false,
            {}, {}, profile, flag);
    };
    for (size_t p=0; p<3; ++p) for (size_t f=0; f<5; ++f) {
        outputs[p][f] = compile(profiles[p],flags[f]);
        CHECK(outputs[p][f] && solid_green(*outputs[p][f]));
        ownership.insert(outputs[p][f].get());
    }
    CHECK(ownership.size() == 15); // actual compiled cache entries, not just a key-container test
    const auto before = shader_recompile_cache_stats();
    for (size_t p=0; p<3; ++p) for (size_t f=0; f<5; ++f)
        CHECK(compile(profiles[p],flags[f]) == outputs[p][f]);
    const auto after = shader_recompile_cache_stats();
    CHECK(after.hits == before.hits+15 && after.misses == before.misses);
    const auto captured = files(directory); CHECK(captured.size() == 15);
    unsigned seen = 0;
    for (const auto& path : captured) {
        const auto saved = read_fragment_compile_case(path);
        const size_t p = size_t(saved.float_transport.profile);
        const size_t f = saved.float_flags.available ? 1u+unsigned(saved.float_flags.ieee_mode)+2u*unsigned(saved.float_flags.dx10_clamp) : 0u;
        CHECK(saved.complete && p<3 && f<5 && !saved.float_mode.available);
        if (p<3 && f<5) {
            seen |= 1u << (p*5+f);
            CHECK(saved.float_flags == flags[f] && saved.source == *outputs[p][f] &&
                replay_fragment_compile_case(saved, true) == saved.source);
        }
    }
    CHECK(seen == 0x7fffu);
    env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", nullptr); clear_shader_recompile_cache();
}
static void raw_launch_tests() {
    // Bits other than MODE/IEEE/DX10 must survive as evidence even when those consumed inputs
    // are explicitly Unknown. In particular bit29 retention does NOT enable FP16_OVFL lowering.
    constexpr FragmentLaunchRsrc1 raw[] = {{}, {true,0}, {true,1u<<29},
        {true,(1u<<29)|(1u<<22)}, {true,UINT32_MAX}};
    for (auto word : raw) {
        const auto c=produce(green,false,nullptr,{}, {}, {},word);
        const auto decoded=decode_fragment_compile_case(encode_fragment_compile_case(c));
        CHECK(decoded.complete && decoded.launch_rsrc1==word &&
            decoded.float_flags==FragmentFloatFlags{} && decoded.float_mode==FragmentFloatMode{});
        CHECK(replay_fragment_compile_case(decoded,true)==c.source &&
            c.source==produce(green).source);
    }
    const auto c=produce(green,false,nullptr,{}, {}, {},raw[2]);
    const auto wire = encode_v5(c);
    auto bad=wire; bad[bad.size()-17]=2; rechecksum(bad);
    CHECK(error([&] { decode_fragment_compile_case(bad); }).find("boolean")!=std::string::npos);
    bad=wire; bad[bad.size()-17]=0; rechecksum(bad);
    CHECK(error([&] { decode_fragment_compile_case(bad); }).find("noncanonical RSRC1_PS")!=std::string::npos);
    auto invalid=c; invalid.launch_rsrc1={false,1};
    CHECK(error([&] { encode_fragment_compile_case(invalid); }).find("noncanonical RSRC1_PS")!=std::string::npos);
    auto legacy=wire; legacy.erase(legacy.end()-12,legacy.end()-8);
    legacy.erase(legacy.end()-16,legacy.end()-8); legacy[8]=3; rechecksum(legacy);
    const auto old=decode_fragment_compile_case(legacy);
    CHECK(!old.complete && old.launch_rsrc1==FragmentLaunchRsrc1{} &&
        old.float_flags==FragmentFloatFlags{} && old.reason=="fragment-float-flags-unavailable");
    CHECK(error([&] { replay_fragment_compile_case(old,false); }).find("INCOMPLETE")!=std::string::npos);

    clear_shader_recompile_cache();
    const auto directory=prosper_test::test_scratch_dir()/"raw-launch-word";
    env("PROSPER_FRAGMENT_COMPILE_CASE_DIR",directory.string().c_str());
    std::array<SharedShaderWords,2> outputs;
    uint64_t identities[2]{};
    for (unsigned i=0;i<2;++i) {
        outputs[i]=recompile_graphics_shader_cached_shared(ShaderProgramStage::Fragment,
            green.data(),green.size(),nullptr,nullptr,nullptr,&identities[i],false,0,false,
            {}, {}, {}, {},raw[i+2]);
        CHECK(outputs[i] && solid_green(*outputs[i]) && identities[i]);
    }
    CHECK(identities[0]!=identities[1] && outputs[0]!=outputs[1] && *outputs[0]==*outputs[1]);
    const auto before=shader_recompile_cache_stats();
    for (unsigned i=0;i<2;++i) {
        uint64_t warm=0;
        CHECK(recompile_graphics_shader_cached_shared(ShaderProgramStage::Fragment,
            green.data(),green.size(),nullptr,nullptr,nullptr,&warm,false,0,false,
            {}, {}, {}, {},raw[i+2])==outputs[i] && warm==identities[i]);
    }
    const auto after=shader_recompile_cache_stats();
    CHECK(after.hits==before.hits+2 && after.misses==before.misses);
    const auto cases=files(directory); CHECK(cases.size()==2);
    unsigned seen=0;
    for (const auto& path:cases) {
        const auto saved=read_fragment_compile_case(path);
        const unsigned index=saved.launch_rsrc1==raw[2] ? 0u : 1u;
        CHECK(saved.launch_rsrc1==raw[index+2] && saved.float_flags==FragmentFloatFlags{} &&
            saved.float_mode==FragmentFloatMode{} && saved.source==*outputs[index]);
        CHECK(replay_fragment_compile_case(saved,true)==saved.source);
        seen|=1u<<index;
    }
    CHECK(seen==3);
    uint64_t rejected=99;
    CHECK(!recompile_graphics_shader_cached_shared(ShaderProgramStage::Fragment,
        green.data(),green.size(),nullptr,nullptr,nullptr,&rejected,false,0,false,
        {}, {}, {}, {},{false,1}) && rejected==0);
    env("PROSPER_FRAGMENT_COMPILE_CASE_DIR",nullptr); clear_shader_recompile_cache();
}
static std::vector<uint32_t> arithmetic_accounting_tests() {
    namespace perf = prosper::diagnostics::perf;
    const auto count = [](perf::Counter counter) { return perf::ledger().counters[size_t(counter)].load(); };
    const auto requests = [&] { return count(perf::Counter::FragmentArithmeticRequests); };
    const auto additions = [&] { return count(perf::Counter::FragmentArithmeticAddRequests); };
    const auto color = std::vector<uint32_t>{0x40400000u, 0, 0, 0x3f800000u};
    const auto decode = rdna2_decode_one(add_probe.data() + 4, 1);
    CHECK(decode.fmt == Rdna2Format::VOP2 && decode.opcode == 3 && decode.dst.value == 0);
    clear_shader_recompile_cache();
    const auto directory = prosper_test::test_scratch_dir() / "arithmetic";
    env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", directory.string().c_str());
    auto code = add_probe, alias = code;
    const auto compile = [](const std::vector<uint32_t>& input) {
        return recompile_graphics_shader_cached_shared(ShaderProgramStage::Fragment,
            input.data(), input.size(), nullptr, nullptr, nullptr, nullptr, false, 0, false, {}, {true, 0x31});
    };
    const auto before = requests(), add_before = additions();
    SharedShaderWords cold, warm, bypass;
    const auto cold_log = capture_stderr([&] { cold = compile(code); });
    CHECK(cold && !cold->empty() && constant_color(*cold, color));
    if (!cold || cold->empty()) { env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", nullptr); return {}; }
    CHECK(requests() == before + 1 && additions() == add_before + 1); // owned auto baseline adds zero
    CHECK(cold_log.find("family=F32-ADD") != std::string::npos && cold_log.find("pc=4 ") != std::string::npos);
    const auto recorded = files(directory);
    CHECK(recorded.size() == 1);
    if (recorded.empty()) { env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", nullptr); return {}; }
    const auto saved = read_fragment_compile_case(recorded.front());
    CHECK(saved.complete && saved.source == *cold && saved.float_mode == FragmentFloatMode({true, 0x31}));
    const auto warm_log = capture_stderr([&] { warm = compile(alias); });
    CHECK(warm == cold && requests() == before + 2 && additions() == add_before + 2);
    const auto address = [](const void* pointer) {
        char text[32]; std::snprintf(text, sizeof text, "0x%llx", (unsigned long long)reinterpret_cast<uintptr_t>(pointer));
        return std::string(text);
    };
    CHECK(warm_log.find("program=" + address(alias.data()) + " ") != std::string::npos &&
          warm_log.find("producing-program=" + address(code.data()) + " ") != std::string::npos &&
          warm_log.find("family=F32-ADD") != std::string::npos);
    env("PROSPER_NO_SHADER_CACHE", "1");
    capture_stderr([&] { bypass = compile(alias); });
    env("PROSPER_NO_SHADER_CACHE", nullptr);
    CHECK(bypass && *bypass == *cold && requests() == before + 3 && additions() == add_before + 3);
    capture_stderr([&] { CHECK(replay_fragment_compile_case(saved, true) == *cold); });
    CHECK(requests() == before + 4 && additions() == add_before + 4); // explicit replay remains visible
    std::array<std::vector<uint32_t>, 8> aliases;
    for (auto& input : aliases) input = code;
    std::atomic<bool> same{true}; std::vector<std::thread> threads;
    capture_stderr([&] {
        for (auto& input : aliases) threads.emplace_back([&, input_pointer = &input] {
            if (compile(*input_pointer) != cold) same.store(false);
        });
        for (auto& thread : threads) thread.join();
    });
    CHECK(same.load() && requests() == before + 12 && additions() == add_before + 12);
    const auto exported = files(directory);
    for (const auto& input : aliases) {
        char prefix[32]; std::snprintf(prefix, sizeof prefix, "f_%016llx_",
            (unsigned long long)reinterpret_cast<uintptr_t>(input.data()));
        unsigned matches = 0;
        for (const auto& path : exported) if (path.filename().string().starts_with(prefix)) {
            ++matches;
            const auto concurrent_case = read_fragment_compile_case(path);
            CHECK(concurrent_case.complete && concurrent_case.program_address == saved.program_address &&
                  concurrent_case.code == saved.code && concurrent_case.source == saved.source &&
                  concurrent_case.float_mode == saved.float_mode && concurrent_case.compiler == saved.compiler);
        }
        CHECK(matches == 1); // every lookup exports the same immutable producing context
    }
    env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", nullptr);
    auto wrong = *cold;
    bool changed = false;
    for (size_t k = 5; k < wrong.size(); k += wrong[k] >> 16) if ((wrong[k] & 65535u) == 129) {
        wrong[k] = (wrong[k] & 0xffff0000u) | 133u; changed = true; break;
    }
    CHECK(changed && !constant_color(wrong, color)); // same operands but MUL cannot prove the ADD output
    return *cold;
}
// Schema 6 (#4703): the colour-export compile input is retained, replayed, and rejected when it
// is not a value a module could have been built from.
static void export_format_tests() {
    // v0 = (r,g) = (1, 0xBEEF), v1 = (b,a) = (3, 2); exp mrt0 compr en=0xF done vm.
    const std::vector<uint32_t> compressed = {0x7e0002ffu, 0xbeef0001u, 0x7e0202ffu, 0x00020003u,
                                              0xf8001c0fu, 0x00000100u, 0xbf810000u};
    FragmentExportFormats uint16{};
    uint16.compressed_formats = 0x7u;
    uint16.uint_outputs = 1u;
    const auto legacy = produce(compressed);
    const auto c = produce(compressed, false, nullptr, {}, {}, {}, {}, uint16);
    CHECK(legacy.complete && c.complete && c.expected_produced && legacy.expected_produced);
    CHECK(c.source != legacy.source);   // the input changes the module, so it must be retained
    const auto wire = encode_v6(c);
    CHECK(wire[8] == 6);
    CHECK(wire[wire.size() - 14] == 0x7u && wire[wire.size() - 10] == 1u &&
          wire[wire.size() - 9] == 0u);
    const auto decoded = decode_fragment_compile_case(wire);
    CHECK(decoded.complete && decoded.export_formats == uint16);
    CHECK(replay_fragment_compile_case(decoded, true) == c.source);
    for (int field = 0; field < 3; ++field) {
        auto x = c;
        if (field == 0) x.export_formats.compressed_formats = 0x80u;
        if (field == 1) x.export_formats.uint_outputs = 2u;
        if (field == 2) {
            x.export_formats.uint_outputs = 0u;
            x.export_formats.sint_outputs = 1u;
        }
        const auto bytes = encode_fragment_compile_case(x);
        CHECK(bytes != wire &&
              decode_fragment_compile_case(bytes).export_formats == x.export_formats);
    }
    // A schema-5 file predates the input; its compiler built what {} builds, so it stays complete.
    // Relabelling a schema-6 case whose input was NOT {} cannot pass for one: its SOURCE differs.
    const auto v5 = decode_fragment_compile_case(encode_v5(legacy));
    CHECK(v5.complete && v5.export_formats == FragmentExportFormats{} &&
          replay_fragment_compile_case(v5, true) == legacy.source);
    const auto stripped = decode_fragment_compile_case(encode_v5(c));
    CHECK(stripped.export_formats == FragmentExportFormats{});
    CHECK(error([&] { replay_fragment_compile_case(stripped, true); }).find("SOURCE differs") !=
          std::string::npos);
    auto invalid = c;
    invalid.export_formats.compressed_formats = 0x3u;   // 32_AR is never retained
    CHECK(error([&] {
              encode_fragment_compile_case(invalid);
          }).find("noncanonical export formats") != std::string::npos);
    auto both = c;
    both.export_formats.sint_outputs = 1u;   // uint AND sint
    CHECK(error([&] { encode_fragment_compile_case(both); }).find("noncanonical export formats") !=
          std::string::npos);
    auto bad = wire;
    bad[bad.size() - 14] = 0x4u;
    rechecksum(bad);   // FP16 is stored as 0
    CHECK(error([&] { decode_fragment_compile_case(bad); }).find("noncanonical export formats") !=
          std::string::npos);
    auto truncated = wire;
    truncated.erase(truncated.end() - 9);
    rechecksum(truncated);
    CHECK(error([&] { decode_fragment_compile_case(truncated); }).find("truncated") !=
          std::string::npos);
}
int main(int argc, char** argv) {
    try {
        env("PROSPER_FRAGMENT_COMPILE_CASE_DIR", nullptr); env("PROSPER_FS_TAP", nullptr);
        env("PROSPER_NO_PERF_ALARMS", nullptr);
        if (argc == 3 && std::string_view(argv[1]) == "--emit-attempt") {
            // Captures the real producing outcome without prescribing Produced versus Refused.
            // This supports an executed late-refusal mutation/restored-compiler transition check.
            auto attempt = produce(green); CHECK(attempt.complete);
            write_fragment_compile_case(argv[2], attempt);
        } else if (argc == 3 && std::string_view(argv[1]) == "--emit") {
            const std::filesystem::path dir = argv[2]; std::filesystem::create_directories(dir);
            for (bool wave32 : {false, true}) {
                auto c = produce(green, wave32); CHECK(c.complete && solid_green(c.source));
                write_fragment_compile_case(dir / (wave32 ? "wave32.prfc" : "wave64.prfc"), c);
            }
            auto rejected = produce({0xbf810000}); CHECK(rejected.complete && rejected.source.empty());
            write_fragment_compile_case(dir / "refused.prfc", rejected);
            auto incomplete = produce(green); incomplete.complete = false; incomplete.reason = "input-loss-control";
            write_fragment_compile_case(dir / "incomplete.prfc", incomplete);
            auto mismatch = produce(green); mismatch.compiler = "different-compiler";
            write_fragment_compile_case(dir / "different.prfc", mismatch);
            auto broken_source = produce(green); broken_source.source.back() ^= 1;
            write_fragment_compile_case(dir / "wrong-source.prfc", broken_source);
            for (uint8_t mode : {uint8_t(0), uint8_t(16)}) {
                auto c = produce(mode_probe, false, nullptr, {true, mode}); CHECK(c.complete);
                CHECK(constant_color(c.source, {mode ? 0u : 0x3f800000u, 0x3f800000u, 0, 0x3f800000u}));
                write_fragment_compile_case(dir / (mode ? "preserve.prfc" : "flush.prfc"), c);
            }
            for (const auto profile : {FloatTransportProfile::Unknown, FloatTransportProfile::Implicit,
                                      FloatTransportProfile::ExplicitNonFinite32}) {
                auto c = produce(add_probe, false, nullptr, {true, 0x31}, {profile}); CHECK(c.complete);
                write_fragment_compile_case(dir / (std::string("transport-") +
                    float_transport_profile_name({profile}) + ".prfc"), c);
            }
            for (bool ieee : {false,true}) for (bool dx10 : {false,true}) {
                auto c = produce(green, false, nullptr, {}, {}, {true,ieee,dx10});
                CHECK(c.complete && solid_green(c.source));
                write_fragment_compile_case(dir / (std::string("flags-i") + (ieee ? "1" : "0") +
                    "-d" + (dx10 ? "1" : "0") + ".prfc"), c);
            }
            for (uint32_t value : {0u,1u<<29,(1u<<29)|(1u<<22)}) {
                auto c=produce(green,false,nullptr,{}, {}, {},{true,value});
                write_fragment_compile_case(dir/("raw-launch-"+std::to_string(value)+".prfc"),c);
            }
        } else {
            CHECK(argc == 1 || (argc == 3 && std::string_view(argv[1]) == "--dump"));
            auto c = produce(green); CHECK(c.complete);
            codec_tests(c); resource_tests(c); owned_marker_tests(); nested_marker_tests(); cache_tests(); atomic_tests(c); mode_tests(); transport_tests(); float_flags_tests(); raw_launch_tests();
            export_format_tests();
            const auto add = arithmetic_accounting_tests();
            auto wave32 = produce(green, true); CHECK(wave32.complete && solid_green(wave32.source));
            CHECK(wave32.wave32 && !c.wave32); // width need not alter a wave-insensitive program
            auto unknown = c; unknown.float_mode = {false, 1};
            CHECK(!error([&] { encode_fragment_compile_case(unknown); }).empty());
            if (argc == 3) { const std::filesystem::path dir = argv[2]; std::filesystem::create_directories(dir);
                write_fragment_compile_source(dir / "wave64.spv", c.source);
                write_fragment_compile_source(dir / "wave32.spv", wave32.source);
                write_fragment_compile_source(dir / "arithmetic-add.spv", add);
                for (bool narrow : {false, true}) for (uint8_t mode : {uint8_t(0), uint8_t(16)}) {
                    auto known = produce(mode_probe, narrow, nullptr, {true, mode}); CHECK(known.complete);
                    write_fragment_compile_source(dir / (std::string("mode") + std::to_string(mode) +
                        "-wave" + (narrow ? "32" : "64") + ".spv"), known.source);
                }
                for (bool narrow : {false, true}) for (const auto profile : {
                    FloatTransportProfile::Unknown, FloatTransportProfile::Implicit,
                    FloatTransportProfile::ExplicitNonFinite32}) {
                    auto known = produce(add_probe, narrow, nullptr, {true, 0x31}, {profile}); CHECK(known.complete);
                    write_fragment_compile_source(dir / (std::string("transport-") +
                        float_transport_profile_name({profile}) + "-wave" + (narrow ? "32" : "64") + ".spv"), known.source);
                }
            }
        }
    } catch (const std::exception& e) { ++failures; std::printf("[FAIL] unexpected: %s\n", e.what()); }
    std::printf("fragment compile case: %u checks, %u independent resource fields, %u failures\n", checks, field_checks, failures);
    return failures ? 1 : 0;
}
