#include "sierra/sculpt.hpp"
#include "sierra/texture.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <set>
#include <map>

using namespace sierra;
namespace fs = std::filesystem;
namespace {
void check(bool ok, const char* test) {
    if (!ok) throw std::runtime_error(test);
}
void rejects(auto fn, const char* test) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(test);
}
struct Workspace {
    fs::path path =
        fs::temp_directory_path() /
        ("sierra-sculpt-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Workspace() { check(fs::create_directory(path), "Temporary workspace"); }
    ~Workspace() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};
Mesh grid(int n) {
    Mesh m;
    m.name = "slope";
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            float u = x / float(n - 1), v = y / float(n - 1);
            m.positions.emplace_back(x - n / 2, n / 2 - y, 0);
            m.uvs.emplace_back(u, v);
            if (x + 1 < n && y + 1 < n) {
                uint32_t a = y * n + x, b = a + n;
                m.indices.insert(m.indices.end(), {a, b, a + 1, a + 1, b, b + 1});
            }
        }
    geom_ops::compute_normals(m);
    geom_ops::compute_tangents(m);
    return m;
}
void textures_and_io(const fs::path& dir) {
    auto image = ImageTexture::generate(2, 2, [](Vec2 uv) { return Vec4(uv.x, uv.y, .18f, .6f); });
    auto decoded = ImageTexture::decode(image.png(ColorSpace::SRGB), ColorSpace::SRGB);
    check(std::abs(decoded.sample({.25f, .25f}).z - .18f) < .004, "sRGB decode before filtering");
    check(image.sample({-.25f, .25f}).x == .75f && image.sample({-.25f, .25f}, Wrap::Clamp).x == .25f &&
              image.sample({0, 0}).x == .5f && image.sample({1.25f, .25f}, Wrap::Mirror).x == .75f,
          "Texel centres, seams and wraps");
    std::vector<uint8_t> invalid{1, 2, 3};
    rejects([&] { ImageTexture::decode(invalid); }, "Bad image rejected");
    auto t = std::make_shared<PbrMaterialTextures>();
    t->albedo.image = std::make_shared<ImageTexture>(image);
    auto solid = [](Vec3 c) { return std::make_shared<ImageTexture>(1, 1, std::vector{Vec4(c, 1)}); };
    t->normal.image = solid({.7f, .5f, .95f});
    t->roughness.image = t->metallic.image = solid({.8f, .35f, .1f});
    t->roughness.channel = 1;
    t->metallic.channel = 2;
    t->nir.image = solid(Vec3(.64f));
    t->ao.image = solid(Vec3(.82f));
    t->opacity.image = solid(Vec3(.75f));
    auto sample = t->sample({.25f, .25f});
    check(std::abs(sample.opacity - .45f) < 1e-5f, "Albedo alpha multiplied by opacity");
    AssetGeometry a;
    auto& m = a.meshes.emplace_back(grid(3));
    for (auto& p : m.positions)
        p.z += .6f;
    m.default_material =
        a.custom_materials.register_material({.name = "mineral", .roughness = 1, .metallic = 1, .textures = t});
    for (auto suffix : {"glb", "gltf", "obj", "ply", "ascii.ply"}) {
        auto file = dir / ("panel." + std::string(suffix));
        export_mesh(file, a, {.binary_ply = std::string_view(suffix) != "ascii.ply"});
        auto back = import_mesh(file);
        auto& v = back.meshes.at(0);
        check(v.triangle_count() == 8 && v.positions.size() == 9 && v.normals.size() == 9 && v.uvs.size() == 9 &&
                  v.tangents.size() == 9 && v.attrs.size() == 9,
              "Round-trip geometry and surface bake");
        check(std::abs(back.bounds.min.z - .6f) < 1e-5 && length(v.normals.front() - Vec3{0, 0, 1}) < 1e-5,
              "Z-up normals");
        for (size_t i = 0; i < v.positions.size(); ++i)
            check(std::abs(v.uvs[i].x - (v.positions[i].x + 1) / 2) < 1e-5 &&
                      std::abs(v.uvs[i].y - (1 - v.positions[i].y) / 2) < 1e-5 &&
                      std::abs(v.attrs[i].height_above_ground - .6f) < 1e-5,
                  "UV seam order and baked height");
        if (file.extension() == ".ply") {
            check(std::abs(v.vertex_albedo.at(1).w - .64f) < 1e-5, "PLY linear NIR");
            continue;
        }
        auto& mat = back.custom_materials.get(v.default_material);
        check(bool(mat.textures), "PBR material rebound");
        auto p = mat.textures->sample({.25f, .25f});
        check(p.has_normal && p.has_albedo && p.has_ao && p.has_nir && p.has_roughness && p.has_metallic &&
                  std::abs(p.roughness - .35f) < .005f && std::abs(p.metallic - .1f) < .005f &&
                  std::abs(p.nir - .64f) < .005f && std::abs(p.albedo.z - .18f) < .005f &&
                  std::abs(p.opacity - .45f) < .01f,
              "PBR map channels and decoding");
        auto surface = [&](InstanceState state) {
            return evaluate_surface_material(mat, {}, {}, {0, 0, 1}, {0, 0, 1}, {1, 0, 0}, {.25f, .25f}, {}, state);
        };
        auto dry = surface({}), snow = surface({.snow = 1});
        check(dry.bump_normal.x > .3f && std::abs(dry.nir_reflectance - .64f * (1 - .27f * .67f * .18f)) < .005f &&
                  snow.albedo.x > .8f && snow.nir_reflectance > dry.nir_reflectance,
              "Texture sample participates in spectral weathering");
    }
    AssetGeometry assembly;
    Prototype p;
    p.meshes.push_back(grid(3));
    p.meshes.front().vertex_albedo.assign(9, {.12, .18, .22, .53});
    InstanceGroup g;
    g.prototype_index = assembly.add_prototype(std::move(p));
    g.add(Mat4::translation({4, 3, 1}) * Mat4::scale({-2, 3, 1}));
    g.add(Mat4::translation({1, 3, 8}));
    assembly.instances.push_back(g);
    export_mesh(dir / "assembly.glb", assembly);
    auto back = import_mesh(dir / "assembly.glb");
    check(back.meshes.size() == 2 && back.bounds.max.z == 8 && back.bounds.max.x == 6 && back.bounds.min.y == 0 &&
              back.meshes[0].vertex_albedo[0].w == .53f,
          "Shared GLB mesh, mirrored node and NIR attributes");
    auto& mirror = back.meshes.front();
    auto i = mirror.indices;
    check(
        cross(mirror.positions[i[1]] - mirror.positions[i[0]], mirror.positions[i[2]] - mirror.positions[i[0]]).z >
            0,
        "Mirror winding");
    fs::resize_file(dir / "assembly.glb", 35);
    rejects([&] { import_mesh(dir / "assembly.glb"); }, "Reject truncated GLB");
    std::ofstream(dir / "quad.obj") << "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 -3 -2 -1\n";
    check(import_mesh(dir / "quad.obj").meshes[0].triangle_count() == 2, "OBJ face splitting and relative indices");
}

void terrain(const fs::path& dir) {
    auto base = grid(41);
    SculptLayer l;
    l.seed = UINT64_MAX;
    l.patches.push_back({19, 19, 2, 2, {0, 1, 2, 3}, {0, .5, .5, 1}});
    l.terrain = {{.op = TerrainOp::Raise, .radius = 15, .strength = 9},
                 {.op = TerrainOp::Paint,
                  .radius = 4,
                  .material = 13,
                  .landcover = 2,
                  .albedo = {.1, .2, .3},
                  .moisture = .4,
                  .wear = .6,
                  .snow_m = .024,
                  .burn = .2}};
    for (bool binary : {false, true}) {
        auto file = dir / "terrain.sierra_sculpt.json";
        l.save(file, binary);
        auto copy = SculptLayer::load(file);
        check(copy.seed == UINT64_MAX && copy.patches[0].mask == l.patches[0].mask,
              "Layer seed and mask round trip");
        auto m = base;
        sculpt_terrain(m, 41, 41, copy);
        check(m.positions[840].z == 12 && m.attrs[840].wear == .6f && m.attrs[840].moisture == .4f &&
                  m.event_field->snow_depth_m[840] == .024f && m.event_field->burn_severity[840] == .2f &&
                  m.vertex_albedo[840].y == .2f && m.face_materials[1640] == 13 && m.face_parts[1640] == 2,
              "Sparse patch, material and event channels");
    }
    fs::resize_file(dir / "terrain.sierra_sculpt.f32", 7);
    rejects([&] { SculptLayer::load(dir / "terrain.sierra_sculpt.json"); }, "Truncated mask");
    l.patches.clear();
    l.terrain.resize(1);
    sculpt_terrain(base, 41, 41, l);
    for (auto op : {TerrainOp::HydraulicErosion, TerrainOp::ThermalErosion}) {
        SculptLayer erode;
        erode.patches.push_back({2, 2, 37, 37, {}, std::vector<float>(37 * 37, 1)});
        erode.patches[0].mask[18 * 37 + 18] = 0;
        erode.terrain.push_back({.op = op,
                                 .radius = 16,
                                 .hardness = .65,
                                 .mask = 0,
                                 .iterations = 3,
                                 .droplets = 1500,
                                 .talus_deg = 19});
        auto m = base, replay = base;
        sculpt_terrain(m, 41, 41, erode);
        sculpt_terrain(replay, 41, 41, erode);
        double mass = 0;
        float carved = 0, deposited = 0;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            auto p = m.positions[i];
            double diff = double(p.z) - base.positions[i].z;
            if (p.x * p.x + p.y * p.y >= 256 || i == 840) check(diff == 0, "Outside mask unchanged");
            check(replay.positions[i].z == p.z, "Deterministic erosion replay");
            mass += diff;
            carved = std::max(carved, float(-diff));
            deposited = std::max(deposited, float(diff));
        }
        check(std::abs(mass) < .0001 && carved > .05f && deposited > .05f, "Conservative erosion and deposition");
    }
    for (auto op : {TerrainOp::Lower, TerrainOp::Flatten, TerrainOp::Smooth, TerrainOp::Pinch, TerrainOp::Terrace,
                    TerrainOp::NoiseDisplace, TerrainOp::CarveChannel, TerrainOp::GradePad}) {
        auto m = base;
        SculptLayer layer;
        layer.terrain.push_back({.op = op, .radius = 7, .height = 2, .spacing = 1.37f});
        sculpt_terrain(m, 41, 41, layer);
        check(m.positions[843].z != base.positions[843].z && m.positions[0].z == base.positions[0].z,
              "Local terrain brush");
    }
}

void mesh_and_tree() {
    auto m = grid(7);
    m.face_materials.resize(m.triangle_count(), 13);
    m.face_parts.resize(m.triangle_count(), 4);
    m.vertex_albedo.resize(m.positions.size(), {.1, .3, .5, .6});
    sculpt_mesh(m, {.op = MeshOp::ChiselCrack,
                    .axis = {1, 0, 0},
                    .radius = 1.4,
                    .strength = .25,
                    .edge_length = .09,
                    .width = .21});
    check(m.positions.size() > 250 && m.positions.size() < 4500 && m.positions[24].z < -.2f && m.attrs[24].ao < 1 &&
              m.tangents.size() == m.positions.size(),
          "Adaptive chisel and geometric AO");
    check(m.face_parts.size() == m.triangle_count() && m.vertex_albedo.size() == m.positions.size() &&
              m.face_materials.size() == m.triangle_count(),
          "Refined face and vertex attributes");
    std::map<std::pair<uint32_t, uint32_t>, int> edges;
    for (size_t i = 0; i < m.indices.size(); i += 3)
        for (int j = 0; j < 3; ++j)
            ++edges[std::minmax(m.indices[i + j], m.indices[i + (j + 1) % 3])];
    for (auto [edge, n] : edges) {
        auto a = m.positions[edge.first], b = m.positions[edge.second];
        bool boundary = (a.x == b.x && std::abs(a.x) == 3) || (a.y == b.y && std::abs(a.y) == 3);
        check(n == (boundary ? 1 : 2), "Conforming refinement");
    }
    for (auto op : {MeshOp::Grab, MeshOp::Inflate, MeshOp::Crease, MeshOp::Flatten, MeshOp::Smooth,
                    MeshOp::ClayBuild, MeshOp::BendTwist}) {
        auto patch = grid(5);
        patch.positions[12].z = .1f;
        sculpt_mesh(patch, {.op = op, .delta = {.2f, 0, .1f}, .radius = 2, .strength = .4f, .angle_deg = 21});
        check(length(patch.positions[12] - Vec3{0, 0, .1f}) > .001f, "Mesh brush displaces surface");
    }
    AssetGeometry a;
    auto& tree = a.skeletons.emplace_back();
    tree.nodes = {{{0, 0, 0}, .15, -1, 1, 1}, {{0, 0, 1}, .12, 0, 1, 1}, {{0, 0, 2}, .08, 1, 1, 1}};
    a.prototypes.emplace_back().meshes.push_back(geom_ops::make_box({.1f, .12f, .04f}, 4));
    auto& group = a.instances.emplace_back();
    group.add(Mat4::translation({.04f, 0, 1.5f}), {.instance_id = 25});
    sculpt_tubes(a, {.op = TubeOp::Bend, .node = 1, .axis = {0, 1, 0}, .angle_deg = 90});
    check(length(tree.nodes[2].pos - Vec3{1, 0, 1}) < 1e-4 && !a.meshes[0].empty() &&
              length(group.transforms[0].transform_point({}) - Vec3{.5f, 0, .96f}) < 1e-4 &&
              group.transforms[0].transform_vector({0, 0, 1}).x > .99f,
          "Branch and foliage follow a common rest frame");
    sculpt_tubes(a, {.op = TubeOp::Prune, .node = 2});
    check(group.count() == 0 && group.states.empty() && tree.nodes.size() == 2, "Pruning removes bound sprays");
    sculpt_tubes(a, {.op = TubeOp::Graft, .node = 1, .delta = {0, .5, .2}});
    check(tree.nodes.size() == 3 && tree.nodes.back().parent == 1 && a.meshes.size() == 1, "Graft and remesh");
}

void tile(const fs::path& dir, const fs::path& plugin) {
    std::vector<float> dem(81, 1500);
    std::ofstream(dir / "dem.f32", std::ios::binary)
        .write(reinterpret_cast<char*>(dem.data()), dem.size() * sizeof(float));
    std::vector<uint8_t> classes(81, 3);
    std::ofstream(dir / "lc.u8", std::ios::binary).write(reinterpret_cast<char*>(classes.data()), classes.size());
    auto file = dir / "tile.json";
    std::ofstream(file) << R"({"tile_id":"grade","seed":38,"bounds_xy":{"x_min":-4,"x_max":4,"y_min":-4,"y_max":4},
        "terrain":{"rows":9,"cols":9,"dem_f32":"dem.f32","landcover_u8":"lc.u8"}})";
    auto base = compile_tile(file);
    SculptLayer layer;
    layer.terrain = {{.op = TerrainOp::GradePad,
                      .radius = 1,
                      .height = 1501,
                      .half_extents = {1, 1},
                      .material = 13,
                      .burn = .3}};
    layer.instances = {{.op = InstanceOp::Add, .id = 51, .source = dir / "panel.glb", .pad_half_extents = {2, 1}},
                       {.op = InstanceOp::Add, .id = 52, .source = dir / "panel.glb", .position = {3, 0, 0}},
                       {.op = InstanceOp::Rotate, .id = 51, .angle_deg = 90},
                       {.op = InstanceOp::Scale, .id = 51, .scale = 1.5}};
    layer.save(dir / "site.sierra_sculpt.json");
    auto edited = sculpted_tile(base, SculptLayer::load(dir / "site.sierra_sculpt.json"));
    check(base.elevation({}) == 1500 && base.scene.assets.empty() && !base.event_field &&
              base.scene.terrain.terrain_raster->landcover[40] == 3,
          "Base tile retains survey and event state");
    check(edited.elevation({}) == 1501 && edited.scene.terrain.terrain_raster->landcover[40] == 0 &&
              edited.event_field->burn_severity[40] == .3f && edited.scene.assets.size() == 2 &&
              edited.scene.assets[0].asset == edited.scene.assets[1].asset && edited.instances[0].instance_id == 51,
          "Tile raster override, new instances and prototype sharing");
    auto xf = edited.scene.assets.front().world_transform.relative_to({});
    check(std::abs(xf.m[4] - 1.5f) < 1e-4, "Rotate and scale");
    for (auto suffix : {"sub.glb", "sub.obj"}) {
        export_mesh(dir / suffix, edited, {.crop = MeshCrop{{-1.7f, -1.9f}, {1.7f, 1.9f}}});
        auto part = import_mesh(dir / suffix);
        check(part.bounds.max.x <= 1.70001 && part.bounds.min.y >= -1.90001 && part.meshes.size() >= 2,
              "Clipped terrain and hero export");
    }
    export_mesh(dir / "dem.glb", base, {.include_assets = false, .crop = MeshCrop{{-2.2f, -2.5f}, {2.9f, 2.1f}}});
    auto surface = import_mesh(dir / "dem.glb");
    check(!capture_terrain_patch(base, surface), "Unedited DEM round trip introduces no deltas");
    for (auto& mesh : surface.meshes)
        for (auto& p : mesh.positions)
            if (p.x == 1 && p.y == -1) p.z -= .375f;
    auto patch = capture_terrain_patch(base, surface);
    check(patch && patch->rows == 1 && patch->cols == 1 && patch->row == 5 && patch->col == 5 &&
              patch->heights[0] == -.375f,
          "Capture and trim a Blender-style edit in north-up coordinates");
    SculptLayer sculpt;
    sculpt.patches.push_back(*patch);
    auto rebuilt = sculpted_tile(base, sculpt);
    check(rebuilt.elevation({1, -1}) == 1499.625f && base.elevation({1, -1}) == 1500, "Terrain-only replay");
    auto unstructured = base.scene;
    std::vector<std::unique_ptr<AssetGeometry>> owner;
    SculptLayer placement;
    placement.instances.push_back({.op = InstanceOp::Add, .id = 777, .source = dir / "panel.glb"});
    apply_sculpt_layer(unstructured, owner, placement);
    check(std::abs(unstructured.assets.at(0).world_transform.m[11] - 1499.4) < .001,
          "Scene placement without DEM metadata");
    SculptLayer next;
    next.instances = {{.op = InstanceOp::Move, .id = 52, .position = {-3, 0, .25f}},
                      {.op = InstanceOp::Replace, .id = 51, .source = plugin, .grade = false}};
    auto changed = sculpted_tile(edited, next);
    check(changed.scene.assets[0].asset->asset_name != edited.scene.assets[0].asset->asset_name &&
              changed.scene.assets[1].world_transform.m[3] == -3 &&
              changed.scene.assets[1].asset != edited.scene.assets[1].asset,
          "Plugin replacement, moved mesh and independent ownership");
    next.instances = {{.op = InstanceOp::Delete, .id = 51},
                      {.op = InstanceOp::Prune, .position = {-3, 0, 0}, .radius = .5f}};
    apply_sculpt_layer(changed, next);
    check(changed.instances.empty() && changed.scene.assets.empty(),
          "Deletion and spatial pruning keep labels aligned");

    // Replacing a procedural asset's meshes with preserve_structure keeps strands, curve prototypes and skeletons.
    AssetGeometry tree;
    tree.asset_name = "test_pine";
    tree.category = "vegetation";
    tree.meshes.push_back(geom_ops::make_cylinder(.2f, .1f, 2.f, 8, 2, mat_id(BuiltinMaterial::SierraSoil)));
    auto& skel = tree.skeletons.emplace_back();
    skel.name = "trunk";
    skel.add_node({.pos = {0, 0, 0}, .radius = .2f, .parent = -1});
    skel.add_node({.pos = {0, 0, 2}, .radius = .1f, .parent = 0});
    Prototype twig;
    twig.name = "needles";
    twig.meshes.push_back(geom_ops::make_cylinder(.01f, .005f, .2f, 4, 1, mat_id(BuiltinMaterial::SierraSoil)));
    auto& cs = twig.curves.emplace_back();
    cs.add_strand({{0, 0, 0}, {0, 0, .08f}}, {.002f, .0005f});
    tree.add_prototype(std::move(twig));
    tree.instances.emplace_back().add(Mat4::translation({0, 0, 1.8f}));
    tree.bounds = geom_ops::compute_asset_bounds(tree);
    export_mesh(dir / "pine_body.glb", tree, {.include_curves = false});

    CompiledTile pine_tile;
    pine_tile.prototypes.push_back(std::make_unique<AssetGeometry>(tree));
    pine_tile.scene.assets.push_back({pine_tile.prototypes.back().get(), {}, {.instance_id = 1}});
    SculptLayer preserve_layer;
    preserve_layer.instances.push_back({.op = InstanceOp::Replace, .id = 1, .source = dir / "pine_body.glb",
                                        .seat = false, .grade = false, .preserve_structure = true});
    preserve_layer.save(dir / "preserve.sierra_sculpt.json");
    apply_sculpt_layer(pine_tile, SculptLayer::load(dir / "preserve.sierra_sculpt.json"));
    const auto* replaced = pine_tile.scene.assets[0].asset;
    check(replaced->skeletons.size() == 1 && replaced->skeletons[0].nodes.size() == 2 &&
              replaced->prototypes.size() == 1 && replaced->prototypes[0].curves.size() == 1 &&
              replaced->prototypes[0].meshes.empty() && replaced->instances.size() == 1 && !replaced->meshes.empty(),
          "preserve_structure keeps skeletons and needle curves while replacing sculpted meshes");
}
} // namespace
int main(int argc, char** argv) {
    try {
        check(argc == 2, "Pass the procedural plugin path");
        Workspace w;
        textures_and_io(w.path);
        terrain(w.path);
        mesh_and_tree();
        tile(w.path, argv[1]);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
