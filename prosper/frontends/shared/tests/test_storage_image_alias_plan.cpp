// Metadata-only storage alias access union. Expectations are hand-built member sets and access
// verdicts, never calls to the same identity helper used by the planner as a second oracle.
#include "shared/compute/storage_image_alias_plan.hpp"
#include <gtest/gtest.h>

#include <array>
#include <cstdio>
#include <initializer_list>
#include <string_view>
#include <vector>

using namespace prosper::gpu;
using prosper::frontend::StorageImageAliasPlan;
using prosper::frontend::plan_storage_image_aliases;

static const char* context = "initial";
#define CHECK(condition) EXPECT_TRUE(condition)

static ShaderResource resource(uint32_t binding, uint64_t address = 0x10000) {
    ShaderResource r;
    r.cls = ResourceClass::StorageImage;
    r.binding = binding;
    r.gpu_addr = address;
    r.size = 256;
    r.width = r.height = 8;
    r.depth = 1;
    r.img_dim = 1;
    r.format = DataFormat::Unorm8;
    r.num_components = 4;
    r.tile_mode = 27;
    return r;
}

static SpirvDescriptorBinding descriptor(uint32_t binding, bool read, bool write) {
    SpirvDescriptorBinding d;
    d.binding = binding;
    d.kind = SpirvDescriptorKind::StorageImage;
    d.stage = SpirvShaderStage::Compute;
    d.image_dim = 1;
    d.storage_float = true;
    d.image_numeric_class = SpirvImageNumericClass::Float;
    d.readable = read;
    d.writable = write;
    return d;
}

static void group(const StorageImageAliasPlan& plan, size_t index, size_t owner,
                  std::initializer_list<uint32_t> members,
                  bool read, bool write, bool atomic, bool discard) {
    CHECK(index < plan.groups.size());
    if (index >= plan.groups.size()) return;
    const auto& g = plan.groups[index];
    CHECK(g.owner_index == owner);
    CHECK(g.bindings == std::vector<uint32_t>(members));
    CHECK(g.readable == read);
    CHECK(g.writable == write);
    CHECK(g.atomic == atomic);
    CHECK(g.write_only() == discard);
}

static ShaderResourceTable pair_resources() {
    ShaderResourceTable table;
    table.resources = {resource(5), resource(26)};
    return table;
}

template<class Mutate>
static void resource_split(const char* label, Mutate mutate) {
    context = label;
    auto table = pair_resources();
    mutate(table.resources[1]);
    const std::array ds{descriptor(5, false, true), descriptor(26, true, false)};
    const auto plan = plan_storage_image_aliases(ds, table);
    CHECK(plan.valid);
    CHECK(plan.groups.size() == 2);
    CHECK((plan.group_for_image == std::vector<size_t>{0, 1}));
    group(plan, 0, 0, {5}, false, true, false, true);
    group(plan, 1, 1, {26}, true, false, false, false);
}

TEST(StorageImageAliasPlan, Contract) {
    auto table = pair_resources();
    // Reverse descriptor visitation, but not the resource-table order: lookup is by binding.
    for (bool reverse : {false, true}) {
        context = reverse ? "reader then writer" : "writer then reader";
        std::array ds{descriptor(5, false, true), descriptor(26, true, false)};
        if (reverse) std::swap(ds[0], ds[1]);
        auto plan = plan_storage_image_aliases(ds, table);
        CHECK(plan.valid);
        CHECK(plan.groups.size() == 1);
        CHECK((plan.group_for_image == std::vector<size_t>{0, 0}));
        group(plan, 0, 0, {5, 26}, true, true, false, false);

        context = reverse ? "atomic then writer" : "writer then atomic";
        ds = {descriptor(5, false, true), descriptor(26, false, true)};
        ds[1].atomic_access = true;
        if (reverse) std::swap(ds[0], ds[1]);
        plan = plan_storage_image_aliases(ds, table);
        CHECK(plan.groups.size() == 1);
        group(plan, 0, 0, {5, 26}, false, true, true, false);
    }

    context = "write-only union and distinct reader";
    table.resources.push_back(resource(42, 0x20000));
    std::array ds{descriptor(26, false, true), descriptor(5, false, true),
                  descriptor(42, true, false)};
    auto plan = plan_storage_image_aliases(ds, table);
    CHECK(plan.valid);
    CHECK((plan.group_for_image == std::vector<size_t>{0, 0, 1}));
    group(plan, 0, 0, {5, 26}, false, true, false, true);
    group(plan, 1, 2, {42}, true, false, false, false);

    context = "sampled image is not a storage-group reader";
    ds[2].kind = SpirvDescriptorKind::CombinedImageSampler;
    table.resources[2].gpu_addr = 0x10000;
    plan = plan_storage_image_aliases(ds, table);
    CHECK(plan.valid);
    CHECK(plan.groups.size() == 1);
    CHECK((plan.group_for_image == std::vector<size_t>{0, 0, SIZE_MAX}));
    group(plan, 0, 0, {5, 26}, false, true, false, true);

    context = "read-only and inactive groups cannot discard";
    std::array only{descriptor(5, true, false)};
    group(plan_storage_image_aliases(only, table), 0, 0, {5}, true, false, false, false);
    only[0].readable = false;
    group(plan_storage_image_aliases(only, table), 0, 0, {5}, false, false, false, false);

    // Distinct full-view fields must not turn a separate reader into this writer's alias.
#define SPLIT(field, value) resource_split(#field, [](ShaderResource& r) { r.field = value; })
    SPLIT(gpu_addr, 0x20000);
    SPLIT(size, 512);
    SPLIT(width, 16);
    SPLIT(height, 16);
    SPLIT(depth, 2);
    SPLIT(format, DataFormat::Float32);
    SPLIT(num_components, 2);
    SPLIT(tile_mode, 0);
    SPLIT(img_dim, 2);
    SPLIT(layer_stride_bytes, 1024);
    SPLIT(layer_mip_offset_bytes, 128);
    SPLIT(in_mip_tail, true);
    SPLIT(mip_tail_x, 1);
    SPLIT(mip_tail_y, 1);
    SPLIT(declared_mip_levels, 2);
    SPLIT(srgb, true);
    SPLIT(host_data_size, 256);
    SPLIT(host_data_prefix_bytes, 64);
    SPLIT(max_uncompressed_block_size, 1);
    SPLIT(max_compressed_block_size, 1);
    SPLIT(meta_pipe_aligned, true);
    SPLIT(write_compress_enabled, true);
    SPLIT(compression_enabled, true);
    SPLIT(alpha_is_on_msb, true);
    SPLIT(color_transform, true);
    SPLIT(metadata_addr, 0x40000);
    SPLIT(dcc_metadata_size, 64);
    SPLIT(dcc_metadata_host_data_size, 64);
#undef SPLIT
    std::array<uint8_t, 512> blob_a{}, blob_b{};
    resource_split("DCC host backing identity", [&](ShaderResource& r) {
        r.dcc_metadata_host_data = blob_a.data();
    });

    context = "same guest range in independently owned capture blobs";
    table = pair_resources();
    table.resources[0].host_data = blob_a.data() + 64;
    table.resources[1].host_data = blob_b.data() + 64;
    for (auto& r : table.resources) { r.host_data_size = 256; r.host_data_prefix_bytes = 64; }
    const std::array pair{descriptor(5, false, true), descriptor(26, true, false)};
    plan = plan_storage_image_aliases(pair, table);
    CHECK(plan.groups.size() == 1);
    group(plan, 0, 0, {5, 26}, true, true, false, false);
    context = "capture replacement owns a different prefix";
    table.resources[1].host_data_prefix_bytes = 0;
    plan = plan_storage_image_aliases(pair, table);
    CHECK(plan.groups.size() == 2);
    CHECK((plan.group_for_image == std::vector<size_t>{0, 1}));

    context = "arrayed reflection changes realized layers";
    table = pair_resources();
    for (auto& r : table.resources) { r.img_dim = 5; r.depth = 3; }
    auto shape_pair = pair;
    shape_pair[1].image_arrayed = true;
    plan = plan_storage_image_aliases(shape_pair, table);
    CHECK(plan.groups.size() == 2);
    CHECK((plan.group_for_image == std::vector<size_t>{0, 1}));
    shape_pair[0].image_arrayed = true;
    CHECK(plan_storage_image_aliases(shape_pair, table).groups.size() == 1);

    // An ordinary 2D guest surface needs two different VkImageView types when the
    // reflected declarations disagree on Arrayed. A writable pair cannot simply
    // split into two images: the later whole-image writeback would erase one writer.
    table = pair_resources();
    for (bool reverse : {false, true}) {
        for (bool first_writes : {false, true}) {
            context = "mixed 2D/2D_ARRAY writable aliases decline in either order";
            auto mixed = std::array{descriptor(5, !first_writes, first_writes),
                                    descriptor(26, first_writes, !first_writes)};
            mixed[1].image_arrayed = true;
            if (reverse) std::swap(mixed[0], mixed[1]);
            plan = plan_storage_image_aliases(mixed, table);
            CHECK(!plan.valid);
            CHECK(plan.decline_reason &&
                  std::string_view(plan.decline_reason) == "storage-alias-mixed-array-view");
        }
    }
    context = "mixed read-only 2D/2D_ARRAY views also decline before binding";
    auto read_only_mixed = std::array{descriptor(5, true, false),
                                      descriptor(26, true, false)};
    read_only_mixed[1].image_arrayed = true;
    plan = plan_storage_image_aliases(read_only_mixed, table);
    CHECK(!plan.valid);
    CHECK(plan.decline_reason &&
          std::string_view(plan.decline_reason) == "storage-alias-mixed-array-view");
    context = "identical one-layer array storage declarations still alias";
    read_only_mixed[0].image_arrayed = true;
    read_only_mixed[0].writable = true;
    plan = plan_storage_image_aliases(read_only_mixed, table);
    CHECK(plan.valid && plan.groups.size() == 1);
    group(plan, 0, 0, {5, 26}, true, true, false, false);

    context = "3D shape is metadata, not allocation validation";
    auto volume = resource(5);
    volume.img_dim = 2; volume.depth = 3;
    const auto shape = prosper::frontend::compute_image_alias_shape(volume, pair[0]);
    CHECK(shape.storage && shape.texel_depth == 3 && shape.array_layers == 1);

    // Single-level provenance is deliberately irrelevant; a real mip chain makes it identity.
    for (bool multilevel : {false, true}) {
        context = multilevel ? "mip-chain provenance splits" : "single-level provenance ignored";
        table = pair_resources();
        for (auto& r : table.resources) r.declared_mip_levels = multilevel ? 2 : 1;
        table.resources[1].mip_chain_element_width = 32;
        plan = plan_storage_image_aliases(pair, table);
        CHECK(plan.groups.size() == (multilevel ? 2u : 1u));
    }

    context = "reflected format must not hide a late-folded reader";
    table = pair_resources();
    auto reflected_pair = pair;
    reflected_pair[1].storage_image_format = 33; // R32ui versus the first binding's Unknown.
    reflected_pair[1].storage_float = false;
    reflected_pair[1].image_numeric_class = SpirvImageNumericClass::Uint;
    plan = plan_storage_image_aliases(reflected_pair, table);
    CHECK(plan.groups.size() == 1);
    group(plan, 0, 0, {5, 26}, true, true, false, false);

    context = "member set survives address movement, changes on join and split";
    table.resources.push_back(resource(42, 0x20000));
    ds = {descriptor(26, false, true), descriptor(5, false, true), descriptor(42, false, true)};
    plan = plan_storage_image_aliases(ds, table);
    group(plan, 0, 0, {5, 26}, false, true, false, true);
    group(plan, 1, 2, {42}, false, true, false, true);
    for (auto& r : table.resources) r.gpu_addr += 0x80000;
    plan = plan_storage_image_aliases(ds, table);
    group(plan, 0, 0, {5, 26}, false, true, false, true);
    group(plan, 1, 2, {42}, false, true, false, true);
    table.resources[2].gpu_addr = table.resources[0].gpu_addr;
    plan = plan_storage_image_aliases(ds, table);
    CHECK(plan.groups.size() == 1);
    group(plan, 0, 0, {5, 26, 42}, false, true, false, true);
    table.resources[1].gpu_addr += 0x10000;
    plan = plan_storage_image_aliases(ds, table);
    CHECK((plan.group_for_image == std::vector<size_t>{0, 1, 1}));
    group(plan, 0, 0, {26}, false, true, false, true);
    group(plan, 1, 1, {5, 42}, false, true, false, true);

    context = "missing storage resource fails closed without hiding valid groups";
    table = pair_resources();
    table.resources.pop_back();
    plan = plan_storage_image_aliases(pair, table);
    CHECK(!plan.valid);
    CHECK((plan.group_for_image == std::vector<size_t>{0, SIZE_MAX}));
    group(plan, 0, 0, {5}, false, true, false, true);
    auto missing_first = pair;
    std::swap(missing_first[0], missing_first[1]);
    plan = plan_storage_image_aliases(missing_first, table);
    CHECK(!plan.valid);
    CHECK((plan.group_for_image == std::vector<size_t>{SIZE_MAX, 0}));
    group(plan, 0, 1, {5}, false, true, false, true);
    missing_first[0].kind = SpirvDescriptorKind::CombinedImageSampler;
    CHECK(plan_storage_image_aliases(missing_first, table).valid);
    const std::array<SpirvDescriptorBinding, 0> empty{};
    plan = plan_storage_image_aliases(empty, table);
    CHECK(plan.valid && plan.groups.empty() && plan.group_for_image.empty());

    // #657: the cube-sampled predicate and the layer count it drives. This is the agreement the
    // header exists to enforce -- `compute_image_alias_shape` sizes what the live gate admits, and
    // a term in one and not the other allocates staging for one layer while the decode reads six
    // (a measured SIGSEGV in storage_pack_float16x4_f16c). Asserted through BOTH entry points so a
    // change to either alone reddens.
    {
        ShaderResource cube;
        cube.cls = ResourceClass::Texture;
        cube.img_dim = 3;                 // guest cube T#
        cube.depth = 6;
        cube.binding = 0;
        SpirvDescriptorBinding cube_view{};
        cube_view.kind = SpirvDescriptorKind::CombinedImageSampler;
        cube_view.image_dim = 3u;         // module declares OpTypeImage Dim=Cube
        cube_view.image_arrayed = false;
        cube_view.image_multisampled = false;

        context = "a cube T# sampled as a declared Cube is the native-cube shape, sized 6 layers";
        CHECK(prosper::frontend::compute_native_cube_sampled(cube, cube_view));
        CHECK(prosper::frontend::compute_image_alias_shape(cube, cube_view).array_layers == 6u);

        // ONE property per arm, and that is load-bearing rather than tidiness: an arm that varies
        // two terms at once isolates NEITHER, so deleting either leaves the suite green. That
        // happened twice while writing this block (`kind`, then `image_dim`/`image_arrayed`), and
        // both times the arm still passed, which is exactly how the gap hides. Every term of
        // `compute_native_cube_sampled` has an arm below that differs from the positive case in
        // that term alone.
        context = "an array of cubes needs a module that declares one, and has all their faces";
        ShaderResource cube_array = cube; cube_array.depth = 18;
        CHECK(!prosper::frontend::compute_native_cube_sampled(cube_array, cube_view));
        CHECK(prosper::frontend::compute_image_alias_shape(cube_array, cube_view).array_layers == 1u);
        SpirvDescriptorBinding array_view = cube_view;
        array_view.image_arrayed = true;
        CHECK(prosper::frontend::compute_native_cube_sampled(cube_array, array_view));
        CHECK(prosper::frontend::compute_image_alias_shape(cube_array, array_view).array_layers ==
              18u);
        CHECK(!prosper::frontend::compute_native_cube_sampled(cube, array_view));

        context = "a STORAGE descriptor over the same cube is NOT a cube view -- "
                  "storage_cubes_as_arrays turns it into an array first (#3742)";
        SpirvDescriptorBinding storage_view = cube_view;
        storage_view.kind = SpirvDescriptorKind::StorageImage;
        storage_view.image_dim = 1u; storage_view.image_arrayed = true;
        CHECK(!prosper::frontend::compute_native_cube_sampled(cube, storage_view));
        CHECK(prosper::frontend::compute_image_alias_shape(cube, storage_view).array_layers == 1u);

        // This arm exists because the one above does NOT isolate the `kind` term: it also changes
        // image_dim and image_arrayed, so deleting the StorageImage exclusion leaves it green
        // (measured). Here `kind` is the ONLY difference from the positive arm.
        context = "kind alone: a StorageImage descriptor of otherwise identical Cube shape is NOT admitted";
        SpirvDescriptorBinding storage_cube_shape = cube_view;
        storage_cube_shape.kind = SpirvDescriptorKind::StorageImage;
        CHECK(!prosper::frontend::compute_native_cube_sampled(cube, storage_cube_shape));
        CHECK(prosper::frontend::compute_image_alias_shape(cube, storage_cube_shape).array_layers == 1u);

        // `image_dim` alone. This term is load-bearing, not a formality: without it the predicate
        // is exactly `cube_face_as_2d`'s shape at depth 6, and since the view chain tests
        // `native_cube_sampled` first, every established face-zero binding would silently become a
        // six-face VK_IMAGE_VIEW_TYPE_CUBE.
        context = "image_dim alone: a cube declared Dim=2D is NOT the native-cube shape";
        SpirvDescriptorBinding declared_2d = cube_view;
        declared_2d.image_dim = 1u;
        CHECK(!prosper::frontend::compute_native_cube_sampled(cube, declared_2d));
        CHECK(prosper::frontend::compute_image_alias_shape(cube, declared_2d).array_layers == 1u);

        // `image_arrayed` alone. A Cube declaration that ALSO retains the layer coordinate is a
        // cube array in the module's own terms, which is the case the depth bound refuses.
        context = "image_arrayed alone: a Cube declaration that is arrayed is NOT the native-cube shape";
        SpirvDescriptorBinding arrayed = cube_view;
        arrayed.image_arrayed = true;
        CHECK(!prosper::frontend::compute_native_cube_sampled(cube, arrayed));
        CHECK(prosper::frontend::compute_image_alias_shape(cube, arrayed).array_layers == 1u);

        context = "a multisampled declaration is NOT the native-cube shape";
        SpirvDescriptorBinding ms = cube_view; ms.image_multisampled = true;
        CHECK(!prosper::frontend::compute_native_cube_sampled(cube, ms));

        context = "a non-cube guest resource declared Cube is NOT the native-cube shape";
        ShaderResource not_cube = cube; not_cube.img_dim = 5;
        CHECK(!prosper::frontend::compute_native_cube_sampled(not_cube, cube_view));
    }

}
