// Project-owned SOURCE shape and transactional host-wire controls, no device or guest data.
// Shape checks do not replace strict spirv-val or the actual registered DrawItem execution case.
#include "gpu/recompiler/raster_quad_collector.hpp"
#include "gpu/state/render_state.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>

using namespace prosper::gpu;
static unsigned checks = 0, failures = 0;
static void check(bool ok, const char* name) {
    ++checks; failures += !ok;
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", name);
}
static void dump(const std::filesystem::path& directory, const char* name,
                 const std::vector<uint32_t>& words) {
    if (directory.empty()) return;
    std::ofstream file(directory / name, std::ios::binary);
    file.write(reinterpret_cast<const char*>(words.data()), words.size() * sizeof(uint32_t));
    check(bool(file), "positive SOURCE dump written");
}
static RasterQuadInputs inputs() {
    RasterQuadInputs in;
    // V_READLANE_B32 s20,v0,40; V_MOV_B32 v4,s20; EXP MRT0(v4); END.
    const std::vector<uint32_t> raw{0xd7600014u, 256u | (168u << 9),
        0x7e080214u, 0xf800180fu, 0x04040404u, 0xbf810000u};
    in.raw_code = std::make_shared<const std::vector<uint32_t>>(raw);
    in.raw_matches_producing_source = true;
    in.system_inputs = {0x300u, 0x300u}; in.has_system_inputs = true;
    in.launch.input_ena_available = in.launch.input_addr_available = true;
    in.launch.input_ena = in.launch.input_addr = 0x300u;
    in.float_transport = {FloatTransportProfile::ExplicitNonFinite32};
    in.interpolation = fragment_interpolation_layout(raw.data(), raw.size(), &in.system_inputs);
    in.source_fs = std::make_shared<const std::vector<uint32_t>>(
        recompile_fragment(raw.data(), raw.size(), nullptr, &in.system_inputs, UINT32_MAX,
                           &in.interpolation, false, {}, {}, in.float_transport));
    return in;
}
static bool quad_operand_types_ok(const std::vector<uint32_t>& words) {
    std::set<uint32_t> unsigned32;
    std::map<uint32_t, uint32_t> types;
    std::map<uint32_t, uint32_t> constants;
    uint32_t count = 0;
    for (size_t p = 5; p < words.size();) {
        const uint32_t n = words[p] >> 16, op = words[p] & 65535;
        if (!n || p + n > words.size()) return false;
        if (op == 21 && n == 4 && words[p + 2] == 32 && words[p + 3] == 0)
            unsigned32.insert(words[p + 1]);
        if ((op == 43 || op == 61 || op == 81 || op == 124 || op == 169 || op == 365) && n >= 3)
            types[words[p + 2]] = words[p + 1];
        if (op == 43 && n == 4) constants[words[p + 2]] = words[p + 3];
        if (op == 365) {
            ++count;
            if (n != 6 || !unsigned32.count(words[p + 1]) ||
                !types.count(words[p + 4]) || !unsigned32.count(types.at(words[p + 4])) ||
                !types.count(words[p + 3]) || !unsigned32.count(types.at(words[p + 3])) ||
                !constants.count(words[p + 3]) || constants.at(words[p + 3]) != 3 ||
                !types.count(words[p + 5]) || !unsigned32.count(types.at(words[p + 5])) ||
                !constants.count(words[p + 5]) || constants.at(words[p + 5]) >= 4) return false;
        }
        p += n;
    }
    return count != 0;
}
static bool geometry_invocations_one(const std::vector<uint32_t>& words) {
    // Independent SPIR-V fields: Geometry=3, OpEntryPoint=15, OpExecutionMode=16,
    // Invocations=0 (one literal U32 operand), OpFunction=54. This checks the identified entry,
    // not an opcode anywhere in the module; strict spirv-val does not enforce Vulkan stage-00715.
    if (words.size() < 5 || words[0] != 0x07230203u) return false;
    uint32_t entry = 0, invocation_owner = 0, invocation_count = 0;
    unsigned entries = 0, modes = 0;
    std::set<uint32_t> functions;
    for (size_t p = 5; p < words.size();) {
        const uint32_t n = words[p] >> 16, op = words[p] & 65535;
        if (!n || n > words.size() - p) return false;
        if (op == 15) {
            if (n < 5 || words[p + 1] != 3) return false;
            entry = words[p + 2]; ++entries;
        }
        if (op == 16) {
            if (n < 3) return false;
            if (words[p + 2] == 0) {
                if (n != 4) return false;
                invocation_owner = words[p + 1]; invocation_count = words[p + 3]; ++modes;
            }
        }
        if (op == 54) {
            if (n != 5 || !functions.insert(words[p + 2]).second) return false;
        }
        p += n;
    }
    return entries == 1 && entry && functions.count(entry) && modes == 1 &&
        invocation_owner == entry && invocation_count == 1;
}
static void geometry_invocation_controls(const std::vector<uint32_t>& words) {
    size_t mode = words.size();
    for (size_t p = 5; p < words.size();) {
        const uint32_t n = words[p] >> 16, op = words[p] & 65535;
        if (!n || n > words.size() - p) break;
        if (op == 16 && n == 4 && words[p + 2] == 0) { mode = p; break; }
        p += n;
    }
    check(mode < words.size(), "actual generated GS supplies load-bearing Invocations instruction");
    if (mode == words.size()) return;
    auto changed = words;
    changed.erase(changed.begin() + mode, changed.begin() + mode + 4);
    check(!geometry_invocations_one(changed), "actual former GS omission fails invocation observer");
    for (uint32_t count : {0u,2u}) {
        changed = words; changed[mode + 3] = count;
        check(!geometry_invocations_one(changed), "zero or duplicated-per-primitive count fails invocation observer");
    }
    changed = words; changed[mode + 1] = words[3];
    check(!geometry_invocations_one(changed), "a count not owned by the actual GS entry fails invocation observer");
    changed = words;
    changed.insert(changed.begin() + mode, words.begin() + mode, words.begin() + mode + 4);
    check(!geometry_invocations_one(changed), "duplicate Invocations cannot satisfy the actual GS contract");
    changed = words;
    changed[mode] = (3u << 16) | 16u; changed.erase(changed.begin() + mode + 3);
    check(!geometry_invocations_one(changed), "Invocations without its literal count fails invocation observer");
}
static bool retry_loop_scopes_ok(const std::vector<uint32_t>& words) {
    std::set<uint32_t> continues, selections;
    for (size_t p = 5; p < words.size();) {
        const uint32_t n = words[p] >> 16, op = words[p] & 65535;
        if (!n || p + n > words.size()) return false;
        if (op == 246) {
            if (n != 4 || words[p + 1] == words[p + 2]) return false;
            continues.insert(words[p + 2]);
        }
        if (op == 247) {
            if (n != 3) return false;
            selections.insert(words[p + 1]);
        }
        p += n;
    }
    if (continues.size() != 1) return false; // this fixture has exactly one bounded CAS loop
    for (uint32_t target : continues) if (selections.count(target)) return false;
    return true;
}
static std::vector<uint32_t> former_cas_selection(const std::vector<uint32_t>& words) {
    // Restore the actual former invalid CFG in emitted SOURCE, not a call-shaped assertion:
    // CAS body selects loop-merge/continue while naming the continue as its own selection merge.
    uint32_t block = 0, header = 0, cont = 0, done = 0, attempt = 0, won = 0;
    for (size_t p = 5; p < words.size();) {
        const uint32_t n = words[p] >> 16, op = words[p] & 65535;
        if (!n || p + n > words.size()) return {};
        if (op == 248 && n == 2) block = words[p + 1];
        if (op == 246 && n == 4) { header = block; done = words[p + 1]; cont = words[p + 2]; }
        if (op == 230) attempt = block;
        if (op == 170 && n == 5 && block == attempt && attempt) won = words[p + 2];
        p += n;
    }
    if (!header || !cont || !done || !attempt || !won) return {};
    std::vector<uint32_t> out(words.begin(),words.begin() + 5);
    block = 0;
    for (size_t p = 5; p < words.size();) {
        const uint32_t n = words[p] >> 16, op = words[p] & 65535;
        if (op == 248) block = words[p + 1];
        if (block == attempt && op == 249 && n == 2) {
            out.insert(out.end(),{(3u << 16) | 247u,cont,0,(4u << 16) | 250u,won,done,cont});
        } else if (block == cont && op == 250 && n == 4) {
            out.insert(out.end(),{(2u << 16) | 249u,header});
        } else {
            const auto start = out.size();
            out.insert(out.end(),words.begin() + p,words.begin() + p + n);
            if (block == done && op == 245 && n == 7 && out[start + 6] == cont)
                out[start + 6] = attempt;
        }
        p += n;
    }
    return out;
}
static void source_shape(const std::vector<uint32_t>& words, const RasterQuadCollector& contract) {
    bool before_control = true, malformed = words.size() < 5;
    uint32_t broadcasts = 0, cas = 0, load = 0, overflow = 0, adds = 0, outputs = 0;
    std::array<uint32_t, 4> index_counts{};
    std::map<uint32_t, uint32_t> constants;
    for (size_t p = 5; p < words.size();) {
        const uint32_t n = words[p] >> 16, op = words[p] & 0xffff;
        if (!n || p + n > words.size()) { malformed = true; break; }
        if (op == 43 && n == 4) constants[words[p + 2]] = words[p + 3];
        if (op == 365) {
            ++broadcasts;
            check(before_control && n == 6, "each actual QuadBroadcast precedes all election/control");
            const auto index = n == 6 ? constants.find(words[p + 5]) : constants.end();
            check(index != constants.end() && index->second < 4, "quad source index is literal0..3");
            if (index != constants.end() && index->second < 4) ++index_counts[index->second];
        }
        if (op == 246 || op == 247 || op == 249 || op == 250 || op == 251) before_control = false;
        if (op == 230) ++cas;
        if (op == 227) ++load;
        if (op == 241) ++overflow;
        if (op == 234) ++adds;
        if (op == 59 && n >= 4 && words[p + 3] == 3) ++outputs;
        p += n;
    }
    check(!malformed && broadcasts == contract.lane_words * 4, "all four actual quad sources are retained");
    for (uint32_t count : index_counts) check(count == contract.lane_words, "every word is gathered from each source");
    check(cas == 1 && load == 1 && overflow == 1 && adds == 0, "bounded append uses saturating CAS, never wrapping Add");
    check(outputs == 0, "collector has no attachment, depth or coverage Output variables");
    check(fragment_spirv_required_subgroup_size(words) == 0, "collector grants no exact native64 contract");
    check(quad_operand_types_ok(words), "actual scope/index/value/result domains are all exact U32");
    check(retry_loop_scopes_ok(words), "bounded CAS loop never aliases a selection merge with its continue construct");
}
static std::vector<uint32_t> wire(const RasterQuadCollector& c) {
    std::vector<uint32_t> out(kRasterQuadBufferHeaderWords + c.record_words * c.max_quads, 0);
    out[0] = 2; out[2] = c.record_words; out[3] = kRasterQuadMagic;
    for (uint32_t q = 0; q < 2; ++q) for (uint32_t lane = 0; lane < 4; ++lane) {
        auto* w = out.data() + kRasterQuadBufferHeaderWords + q * c.record_words + lane * c.lane_words;
        w[0] = lane != q; w[1] = !w[0]; w[2] = w[0] ? 0xdeadbeefu : 1u;
        w[3] = 1; w[4] = q; // overlapping primitives must remain distinct
        w[5] = std::bit_cast<uint32_t>(0.5f + float(lane & 1));
        w[6] = std::bit_cast<uint32_t>(0.5f + float(lane >> 1));
        w[7] = 0x80000000u; w[8] = 0x3f800000u;
    }
    return out;
}
int main(int argc, char** argv) {
    std::filesystem::path directory;
    if (argc == 3 && std::strcmp(argv[1], "--dump-directory") == 0) {
        directory = argv[2]; std::filesystem::create_directories(directory);
    } else if (argc != 1) return 2;
    auto in = inputs(); RasterQuadCollector c;
    const auto source = build_raster_quad_collector(in, 2, c);
    check(in.source_fs && !in.source_fs->empty() && !source.empty() && c.rejection.empty(), "actual owned guest SOURCE produces collector");
    if (source.empty()) return 1;
    source_shape(source, c); dump(directory, "raster_quad_source.spv", source);
    const auto invalid_loop = former_cas_selection(source);
    check(!invalid_loop.empty() && !retry_loop_scopes_ok(invalid_loop),
        "actual former invalid CAS/selection CFG fails the loop-scope observer");
    auto wrong_type = source;
    uint32_t signed_type = 0;
    for (size_t p = 5; p < wrong_type.size();) {
        const uint32_t n = wrong_type[p] >> 16, op = wrong_type[p] & 65535;
        if (!n || p + n > wrong_type.size()) break;
        if (op == 21 && n == 4 && wrong_type[p + 2] == 32 && wrong_type[p + 3] == 1)
            signed_type = wrong_type[p + 1];
        if (op == 365 && signed_type) { wrong_type[p + 1] = signed_type; break; }
        p += n;
    }
    check(signed_type && !quad_operand_types_ok(wrong_type), "actual changed result type cannot fool SOURCE shape oracle");
    dump(directory, "raster_quad_guest_source.spv", *in.source_fs);
    // Actual project-owned explicit-parameter interpolation program, also used by strict corpus.
    const uint32_t parameter_raw[]{0xc80e0000u,0xc8120001u,0xc8160002u,
        0xd54b0003u,0x04160103u,0xd54b0003u,0x040e0304u,0x7e080280u,0x7e0a0280u,
        0x7e0c02f2u,0xf800000fu,0x06050403u,0xbf810000u};
    PixelSystemInputMapping center{2,2}; PixelInputMapping pixel;
    pixel.valid_mask = 1;
    const auto layout = fragment_interpolation_layout(parameter_raw,std::size(parameter_raw),&center,&pixel);
    const auto native_geometry = recompile_interpolation_geometry(layout,false,false,in.float_transport);
    check(layout.valid && layout.requires_geometry && !native_geometry.empty() && native_geometry ==
        recompile_interpolation_geometry(layout,false,false,in.float_transport,false),
        "default GS API selects unchanged no-PrimitiveId-publisher form");
    const auto id_geometry = recompile_interpolation_geometry(layout,false,false,in.float_transport,true);
    check(geometry_invocations_one(native_geometry), "actual native interpolation GS declares exactly one invocation on its entry");
    check(geometry_invocations_one(id_geometry), "actual PrimitiveId publisher GS declares exactly one invocation on its entry");
    geometry_invocation_controls(native_geometry);
    struct GeometryForm { bool capture, rect, publisher; const char* dump_name; };
    const GeometryForm geometry_forms[]{
        {false,true,false,"raster_quad_geometry_rect.spv"},
        {true,false,false,"raster_quad_geometry_capture.spv"},
        {true,true,false,"raster_quad_geometry_capture_rect.spv"},
        {true,false,true,"raster_quad_geometry_capture_ids.spv"}};
    for (const auto& form : geometry_forms) {
        const auto geometry = recompile_interpolation_geometry(
            layout,form.capture,form.rect,in.float_transport,form.publisher);
        check(geometry_invocations_one(geometry), "actual RectList/XFB/publisher form declares exactly one invocation on its entry");
        dump(directory,form.dump_name,geometry);
    }
    std::map<uint32_t,uint32_t> builtin, storage;
    uint32_t id_input = 0, id_output = 0, id_value = 0, stores = 0, emits = 0;
    bool id_ready = false, all_emits_owned = true;
    for (size_t p = 5; p < id_geometry.size();) {
        const auto n = id_geometry[p] >> 16, op = id_geometry[p] & 65535;
        if (!n || p + n > id_geometry.size()) { all_emits_owned = false; break; }
        if (op == 71 && n == 4 && id_geometry[p + 2] == 11) builtin[id_geometry[p + 1]] = id_geometry[p + 3];
        if (op == 59 && n >= 4) storage[id_geometry[p + 2]] = id_geometry[p + 3];
        for (const auto& [variable,kind] : storage) if (builtin.count(variable) && builtin.at(variable) == 7) {
            if (kind == 1) id_input = variable;
            if (kind == 3) id_output = variable;
        }
        if (op == 61 && n == 4 && id_geometry[p + 3] == id_input) id_value = id_geometry[p + 2];
        if (op == 62 && n == 3 && id_geometry[p + 1] == id_output) {
            id_ready = id_geometry[p + 2] == id_value && id_value != 0; ++stores;
        }
        if (op == 218) { ++emits; all_emits_owned &= id_ready; id_ready = false; }
        p += n;
    }
    check(id_input && id_output && stores == 3 && emits == 3 && all_emits_owned,
        "actual generated GS publishes the same primitive to every emitted vertex");
    check(recompile_interpolation_geometry(layout,false,true,in.float_transport,true).empty(),
        "PrimitiveId publisher never guesses RectList primitive identity");
    dump(directory,"raster_quad_geometry_native.spv",native_geometry);
    dump(directory,"raster_quad_geometry_ids.spv",id_geometry);
    auto parameter = in;
    parameter.raw_code = std::make_shared<const std::vector<uint32_t>>(parameter_raw,parameter_raw+std::size(parameter_raw));
    parameter.system_inputs = center; parameter.pixel_inputs = pixel; parameter.has_pixel_inputs = true;
    parameter.interpolation = layout; parameter.generated_interpolation_geometry = true;
    parameter.launch.input_ena = parameter.launch.input_addr = 2;
    parameter.source_fs = std::make_shared<const std::vector<uint32_t>>(
        recompile_fragment(parameter_raw, std::size(parameter_raw), nullptr, &center, UINT32_MAX,
                           &layout, false, {}, {}, in.float_transport));
    RasterQuadCollector parameter_contract;
    const auto parameter_collector = build_raster_quad_collector(parameter,2,parameter_contract);
    check(!parameter_collector.empty() && parameter_contract.rejection.empty() && !parameter_contract.fields.empty(),
        "actual parameter SOURCE uses explicit routed input fields");
    if (parameter_collector.empty()) return 1;
    source_shape(parameter_collector,parameter_contract);
    for (const auto& field : parameter_contract.fields)
        check(!field.guest_initialization_proved, "interface presence cannot prove guest register initialization");
    dump(directory,"raster_quad_parameter_source.spv",parameter_collector);
    dump(directory,"raster_quad_parameter_guest.spv",*parameter.source_fs);
    auto reject = [&](RasterQuadInputs bad, uint32_t maximum, const char* reason) {
        RasterQuadCollector got;
        check(build_raster_quad_collector(bad, maximum, got).empty() && got.rejection == reason, reason);
    };
    auto bad = in; bad.raw_code.reset(); reject(bad, 2, "quad-collector-producing-source-unavailable");
    bad = in; bad.raw_matches_producing_source = false;
    reject(bad, 2, "quad-collector-producing-source-replaced");
    bad = in; bad.interpolation.valid = false; reject(bad, 2, "quad-collector-interpolation-layout-unavailable");
    bad = in; bad.float_transport = {}; reject(bad, 2, "quad-collector-explicit-transport-unavailable");
    reject(in, 0, "quad-collector-budget-invalid"); reject(in, 4097, "quad-collector-budget-invalid");
    bad = in; bad.interpolation.requires_geometry = true;
    reject(bad, 2, "quad-collector-parameter-producer-unavailable");
    bad.generated_interpolation_geometry = true; bad.interpolation.system_locations[0] = 1;
    reject(bad, 2, "quad-collector-sample-interpolation-unimplemented");
    bad = in; bad.interpolation.attribute_mask = 1;
    reject(bad, 2, "quad-collector-interpolant-routing-unavailable");

    const auto original = wire(c);
    std::vector<std::vector<uint32_t>> quads;
    check(decode_raster_quad_records(c, original.data(), original.size(), 2, quads).empty() && quads.size() == 2,
        "exact-capacity complete overlapping primitive records remain distinct");
    check(quads.size() == 2 && quads[0][c.lane_words + 2] == 0xdeadbeefu &&
        quads[0][c.lane_words + 1] == 0, "helper mask stays observed but unavailable, never synthesized as coverage");
    auto reject_wire = [&](std::vector<uint32_t> raw, size_t length, uint32_t primitives, const char* reason) {
        quads = {{0xa5a5a5a5u}};
        check(decode_raster_quad_records(c, raw.data(), length, primitives, quads) == reason && quads.empty(), reason);
    };
    auto damaged = original; damaged[1] = 1;
    reject_wire(damaged, damaged.size(), 2, "quad-collector-output-overflow");
    damaged = original; damaged[0] = 3;
    reject_wire(damaged, damaged.size(), 2, "quad-collector-output-header-malformed");
    reject_wire(original, original.size() - 1, 2, "quad-collector-output-header-malformed");
    reject_wire(original, original.size(), 1, "quad-collector-output-provenance-malformed");
    damaged = original; damaged[4 + c.record_words + c.lane_words + 5] ^= 0x00800000u;
    reject_wire(damaged, damaged.size(), 2, "quad-collector-output-topology-malformed");
    damaged = original; damaged[4 + c.lane_words + 1] = 1;
    reject_wire(damaged, damaged.size(), 2, "quad-collector-output-provenance-malformed");
    damaged = original; damaged[4 + 2] = 0;
    reject_wire(damaged, damaged.size(), 2, "quad-collector-output-provenance-malformed");
    auto partitioned = original;
    for (uint32_t lane = 0; lane < 4; ++lane) partitioned[4 + c.record_words + lane * c.lane_words + 4] = 0;
    // Two Vulkan scopes can observe the same geometric quad with complementary nonhelper lanes
    // (llvmpipe runs one quad this way, #4277). They are reassembled into ONE record, each lane
    // taken from the scope that ran it as a nonhelper; a lane's helper observation in the other
    // scope is not a guest input and is dropped. Lanes 2/3 are helpers in both and agree.
    partitioned[4 + c.lane_words + 7] = 0x7fc12345u; // first scope's helper lane1 raw Z
    partitioned[4 + c.record_words + 7] = 0x80000001u; // second scope's helper lane0 raw Z
    for (bool reverse : {false,true}) {
        auto ordered = partitioned;
        if (reverse) for (uint32_t word = 0; word < c.record_words; ++word)
            std::swap(ordered[4 + word],ordered[4 + c.record_words + word]);
        const bool accepted = decode_raster_quad_records(c, ordered.data(), ordered.size(), 2, quads).empty();
        check(accepted && quads.size() == 1,
            "same-origin disjoint nonhelper scopes reassemble into one record in either append order");
        std::vector<uint32_t> expected(ordered.begin() + 4, ordered.begin() + 4 + c.record_words);
        for (uint32_t lane = 0; lane < 4; ++lane) {
            const auto* second = ordered.data() + 4 + c.record_words + lane * c.lane_words;
            if (second[0] == 0)
                std::copy_n(second, c.lane_words, expected.begin() + lane * c.lane_words);
        }
        check(accepted && quads.size() == 1 && quads[0] == expected,
            "each lane comes from the scope that ran it as a nonhelper; first-scope order kept");
        check(accepted && quads.size() == 1 && quads[0][7] != 0x80000001u &&
            quads[0][c.lane_words + 7] != 0x7fc12345u,
            "neither scope's helper observation of a lane the other ran replaces the real input");
    }
    auto parameter_wire = wire(parameter_contract);
    for (uint32_t q = 0; q < 2; ++q) for (uint32_t lane = 0; lane < 4; ++lane) {
        auto* row = parameter_wire.data() + 4 + q * parameter_contract.record_words + lane * parameter_contract.lane_words;
        row[4] = 0;
        for (uint32_t word = kRasterQuadLaneFixedWords; word < parameter_contract.lane_words; ++word)
            row[word] = 0x3f800000u + 0x10000u * q + 0x100u * lane + word;
    }
    // Lanes 2/3 are helpers in both scopes but carry different parameter words: reassembly would
    // have to choose one, so the whole collection is refused rather than invent an input.
    quads = {{0xa5a5a5a5u}};
    check(decode_raster_quad_records(parameter_contract, parameter_wire.data(), parameter_wire.size(), 2, quads) ==
        "quad-collector-split-scope-helper-inputs-disagree" && quads.empty(),
        "split scopes whose shared helper lanes disagree discard the entire transaction");
    // Equal helper observations reassemble, keeping each nonhelper lane's own parameter words.
    for (uint32_t lane = 2; lane < 4; ++lane) {
        const auto* first = parameter_wire.data() + 4 + lane * parameter_contract.lane_words;
        std::copy_n(first, parameter_contract.lane_words,
            parameter_wire.data() + 4 + parameter_contract.record_words + lane * parameter_contract.lane_words);
    }
    const bool parameter_merged = decode_raster_quad_records(parameter_contract,
        parameter_wire.data(),parameter_wire.size(),2,quads).empty();
    check(parameter_merged && quads.size() == 1 &&
        std::equal(quads[0].begin() + parameter_contract.lane_words, quads[0].begin() + 2 * parameter_contract.lane_words,
                   parameter_wire.begin() + 4 + parameter_contract.record_words + parameter_contract.lane_words),
        "a reassembled lane keeps every parameter/system field word of the scope that ran it");
    damaged = partitioned;
    damaged[4 + c.record_words] = 0;
    damaged[4 + c.record_words + 1] = 1;
    damaged[4 + c.record_words + 2] = 1;
    reject_wire(damaged, damaged.size(), 2, "quad-collector-overlapping-nonhelper-scopes-unproved");
    damaged = partitioned;
    std::copy_n(damaged.begin() + 4,c.record_words,damaged.begin() + 4 + c.record_words);
    reject_wire(damaged, damaged.size(), 2, "quad-collector-overlapping-nonhelper-scopes-unproved");
    auto three_contract = c; three_contract.max_quads = 3;
    auto three = wire(three_contract); three[0] = 3;
    std::copy(partitioned.begin() + 4,partitioned.end(),three.begin() + 4);
    std::copy_n(partitioned.begin() + 4 + c.record_words,c.record_words,three.begin() + 4 + 2 * c.record_words);
    quads = {{0xa5a5a5a5u}};
    check(decode_raster_quad_records(three_contract,three.data(),three.size(),2,quads) ==
        "quad-collector-overlapping-nonhelper-scopes-unproved" && quads.empty(),
        "third scope overlap with the accumulated second mask discards the entire transaction");
    damaged = original;
    for (uint32_t lane = 0; lane < 4; ++lane) {
        damaged[4 + c.record_words + lane * c.lane_words] = 1;
        damaged[4 + c.record_words + lane * c.lane_words + 1] = 0;
    }
    reject_wire(damaged, damaged.size(), 2, "quad-collector-helper-only-publication");

    namespace P = prosper::agc::Pm4;
    GpuState state;
    const auto unknown = extract_render_state(state).ps_raster_launch;
    check(!unknown.ps_in_control_available && !unknown.baryc_cntl_available &&
        !unknown.input_ena_available && !unknown.input_addr_available, "absent launch is unknown, not mode0");
    state.cx[P::SPI_PS_IN_CONTROL] = 0; state.cx[P::SPI_BARYC_CNTL] = 0xa5a5f00du;
    state.cx[P::SPI_PS_INPUT_ENA] = 0; state.cx[P::SPI_PS_INPUT_ADDR] = 0xfedcba98u;
    const auto known = extract_render_state(state).ps_raster_launch;
    check(known.ps_in_control_available && known.ps_in_control == 0 && known.baryc_cntl_available &&
        known.baryc_cntl == 0xa5a5f00du && known.input_ena_available && known.input_ena == 0 &&
        known.input_addr_available && known.input_addr == 0xfedcba98u, "all full raw launch bits and known zero survive");
    std::printf("[raster-quad-contract] checks=%u failures=%u; no GPU or guest raster admission\n", checks, failures);
    return failures ? 1 : 0;
}
