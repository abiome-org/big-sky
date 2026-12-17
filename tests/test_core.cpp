#include "sierra/geom_ops.hpp"

#include <iostream>
#include <stdexcept>

using namespace sierra;
using namespace sierra::geom_ops;

namespace {
#define CHECK(expr)                                                                                               \
    do {                                                                                                          \
        if (!(expr)) throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " #expr);      \
    } while (false)
using B = BuiltinMaterial;
const Seed seed = Seed::from_string("Sierra");
constexpr MaterialId stone = mat_id(B::SierraGranite);
bool near(float a, float b, float eps = 1e-5f) {
    return std::abs(a - b) < eps;
}
bool near(Vec3 a, Vec3 b, float eps = 1e-5f) {
    return length(a - b) < eps;
}

void math_tests() {
    Mat4 shear = Mat4::from_basis({2, 1, 3}, {-1, 2, 4}, {.3, .7, -1}, {11, 12, -45});
    auto xf = Mat4::rotation_axis({.4, .2, .1}, .7) * shear * Mat4::scale({2, .25, 1});
    auto inv = xf.inverse_affine();
    for (Mat4 m : {xf * inv, inv * xf})
        for (int i = 0; i < 16; ++i) CHECK(near(m.m[i], Mat4{}.m[i], .0001));
    CHECK(near(Mat4::scale(1e-6f).inverse_affine().m[0], 1e6f, 1));
    bool singular = false;
    try {
        Mat4::scale({1, 0, 1}).inverse_affine();
    } catch (const std::domain_error&) {
        singular = true;
    }
    CHECK(singular);
    Vec3 p{-1.33f, 2.7f, .321f};
    CHECK(near(gradient_noise({2, -3, 4}), 0));
    CHECK(near(fbm(p, 1), gradient_noise(p)));
    CHECK(near(fbm(p, 0), 0));
    CHECK(near(hash_float(312), hash_float(312)) && hash_float(312) != hash_float(313));
    Rng rng(seed);
    float lo = 1, hi = 0;
    for (int i = 0; i < 512; ++i) {
        Vec3 q = rng.unit_sphere() * 13;
        float value = value_noise(q);
        CHECK(value >= 0 && value <= 1);
        CHECK(value == value_noise(q));
        CHECK(fbm(q) == fbm(q));
        CHECK(ridged_fbm(q) >= 0 && ridged_fbm(q) <= 1);
        Vec2 w = worley_noise(q);
        CHECK(w.x >= 0 && w.y >= w.x && w.y < 1.74f);
        Vec3 d{.0001f, 0, 0};
        CHECK(std::abs(worley_noise(q + d).y - w.y) < .00012f);
        CHECK(std::abs(gradient_noise(q + d) - gradient_noise(q)) < .0006f);
        lo = std::min(lo, value);
        hi = std::max(hi, value);
    }
    CHECK(hi - lo > .65f);
    CHECK(length(curl_noise(p)) > .1f);
    float div = 0;
    for (int i = 0; i < 3; ++i) {
        Vec3 d;
        d[i] = .01;
        div += (curl_noise(p + d)[i] - curl_noise(p - d)[i]) / .02f;
    }
    CHECK(std::abs(div) < .003f);
}

void modeling() {
    constexpr Vec3 cube[] = {{-1,-1,-1}, {1,-1,-1}, {1,1,-1}, {-1,1,-1},
                             {-1,-1,1}, {1,-1,1}, {1,1,1}, {-1,1,1}};
    constexpr Quad cage[] = {{0,3,2,1}, {4,5,6,7}, {0,1,5,4}, {1,2,6,5}, {2,3,7,6}, {3,0,4,7}};
    auto rounded = catmull_clark(cube, cage, 1, stone, 2);
    CHECK(rounded.positions.size() == 26 && rounded.indices.size() == 48 * 3);
    CHECK(near(rounded.positions[0], Vec3(-5.f/9)));
    CHECK(rounded.default_material == stone && rounded.default_part == 2);
    for (size_t i = 0; i < rounded.positions.size(); ++i)
        CHECK(dot(rounded.positions[i], rounded.normals[i]) > .85f);
    auto surface = catmull_clark(cube, std::span(cage).first(1), 1, stone);
    CHECK(near(surface.positions[0], {-.75f,-.75f,-1}));
    bool invalid = false;
    try {
        constexpr Quad malformed[] = {{0,1,2,3},{0,1,5,4}};
        catmull_clark(cube, malformed, 1, stone);
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    CHECK(invalid);

    constexpr Vec2 shape[] = {{-.1f,-.05f}, {.1f,-.05f}, {.1f,.05f}, {-.1f,.05f}};
    constexpr SweepKnot path[] = {{{0,0,0}}, {{0,0,2}}, {{1,0,3},{.5f,1}}};
    auto rail = sweep_profile(shape, path, {.cap_ends = true, .material = stone});
    CHECK(rail.indices.size() == (8 * 8 + 4) * 3);
    for (size_t i = 0; i < 9; ++i) {
        CHECK(near(rail.positions[i*5], rail.positions[i*5+4]));
        CHECK(near(rail.normals[i*5], rail.normals[i*5+4]));
        CHECK(near(rail.uvs[i*5+4].x, .6f));
        CHECK(i == 0 || rail.uvs[i*5].y > rail.uvs[(i-1)*5].y);
    }
    CHECK(near(length(rail.positions[41] - rail.positions[40]), .1f));
    CHECK(near(rail.normals[45], {0,0,-1}));
    CHECK(near(rail.normals.back(), normalize(Vec3{1,0,1})));

    auto points = poisson_disk(seed, {-1,0}, {2,2}, .19f);
    auto replay = poisson_disk(seed, {-1,0}, {2,2}, .19f);
    CHECK(points.size() > 75 && points.size() == replay.size());
    for (size_t i = 0; i < points.size(); ++i) {
        auto p = points[i];
        CHECK(length(p - replay[i]) == 0 && p.x >= -1 && p.x < 2 && p.y >= 0 && p.y < 2);
        for (size_t j = 0; j < i; ++j) CHECK(length(p - points[j]) >= .19f);
    }
}

void materials() {
    CHECK(near(Spectrum12(.37f).to_linear_srgb(), Vec3(.37f)));
    Spectrum12 narrow(0);
    narrow.v[3] = 1;
    CHECK(near(narrow.to_linear_srgb(), {-.28628, .45883, .00291}, .0001));
    narrow.v[10] = .9;
    CHECK(near(narrow.to_linear_srgb(), {-.28628, .45883, .00291}, .0001));
    for (auto rgb : {Vec3(.18f), Vec3{.37, .18, .063}, Vec3{.05, .2, .1}, Vec3{.2, .3, .69}}) {
        auto spec = Spectrum12::from_rgb_and_nir(rgb, .52);
        CHECK(near(spec.to_linear_srgb(), rgb, .0002));
        CHECK(near(spec.nir_850nm(), .52));
        CHECK(spec.v[9] >= std::min(spec.v[8], spec.v[10]) && spec.v[9] <= std::max(spec.v[8], spec.v[10]));
    }
    auto& lib = MaterialLibrary::default_library();
    CHECK(lib.size() == mat_id(B::BuiltinCount));
    auto material = [&](B id) -> const PhysicalMaterial& { return lib.get(mat_id(id)); };
    for (B id : {B::PonderosaNeedleLive, B::LiveGrass, B::MossLichen}) {
        auto& r = material(id).reflectance;
        CHECK(r.nir_850nm() > 3 * r.to_linear_srgb().y);
        CHECK(r.v[7] < r.v[8] && r.v[8] < r.v[9]);
        CHECK(r.nir_850nm() > material(B::GalvanizedSteel).reflectance.nir_850nm());
        CHECK(r.nir_850nm() > material(B::CastConcrete).reflectance.nir_850nm());
    }
    CHECK(material(B::PonderosaNeedleLive).transmittance.nir_850nm() > .2);
    CHECK(material(B::ShallowWater).reflectance.nir_850nm() < .01);
    CHECK(material(B::DarkInterior).reflectance.nir_850nm() < .02);
    CHECK(material(B::PonderosaNeedleDry).combustibility > material(B::PonderosaNeedleLive).combustibility);
    CHECK(material(B::ArchitecturalGlass).mat_class == MaterialClass::ThinGlass);
    auto eval = [](const PhysicalMaterial& m, Vec3 p, SurfaceAttrs attrs = {}, InstanceState state = {}) {
        return evaluate_surface_material(m, p, p, {0, 0, 1}, {0, 0, 1}, {1, 0, 0}, {.23, .58}, attrs, state);
    };
    Rng rng(seed);
    for (MaterialId i = 0; i < lib.size(); ++i) {
        const auto& m = lib.get(i);
        CHECK(m.id == i && !m.name.empty() && lib.find_by_name(m.name) == i);
        CHECK(m.thermal_emissivity > 0 && m.thermal_emissivity <= 1 && m.density_kg_m3 > 0 &&
              m.specific_heat_j_kgk > 0);
        for (int j = 0; j < 12; ++j) {
            CHECK(m.reflectance.v[j] >= 0 && m.transmittance.v[j] >= 0);
            CHECK(m.reflectance.v[j] + m.transmittance.v[j] <= 1);
        }
        float max_tilt = 0;
        for (int j = 0; j < 20; ++j) {
            auto s = eval(m, rng.unit_sphere());
            CHECK(near(length(s.bump_normal), 1) && s.bump_normal.z > 0);
            max_tilt = std::max(max_tilt, length(s.bump_normal - Vec3{0, 0, 1}));
            CHECK(s.roughness > 0 && s.roughness <= 1);
            CHECK(s.nir_reflectance >= 0 && s.nir_reflectance + s.nir_transmittance <= 1.00001);
            for (int k = 0; k < 3; ++k) CHECK(s.albedo[k] >= 0 && s.albedo[k] + s.transmittance[k] <= 1.00001);
        }
        if (m.micro_detail != MicroDetailType::None) CHECK(max_tilt > .002);
    }
    auto& brick = material(B::WeatheredRedBrick);
    Vec3 p{.123, .342, .523};
    auto dry = eval(brick, p);
    auto wet = eval(brick, p, {}, {.moisture = 1});
    CHECK(wet.roughness < dry.roughness && wet.coat_weight > dry.coat_weight);
    CHECK(luminance(wet.albedo) < luminance(dry.albedo));
    CHECK(near(wet.albedo, eval(brick, p, {.moisture = 1}).albedo));
    CHECK(eval(brick, p, {.curvature = -1, .ao = .1}).nir_reflectance < dry.nir_reflectance);
    CHECK(eval(brick, p, {.color_jitter = .9}).albedo.x > dry.albedo.x);
    CHECK(eval(brick, p, {}, {.tint_scale = Vec3(.5f)}).albedo.x < dry.albedo.x);
    CHECK(!near(eval(brick, p, {.drip_factor = 1, .wear = 1}, {.weathering = .9}).albedo, dry.albedo));
    CHECK(eval(brick, p, {}, {.scorch = 1}).nir_reflectance < .03);
    CHECK(eval(brick, p, {}, {.snow = 1}).albedo.x > .8);
    CHECK(near(eval(brick, p, {.sky_exposure = 0}, {.snow = 1}).albedo, dry.albedo));
    auto& cement = material(B::CastConcrete);
    CHECK(!near(eval(cement, p, {.height_above_ground = 0, .sky_exposure = 0}).albedo, eval(cement, p).albedo));
    MaterialLibrary custom, merged;
    PhysicalMaterial extra = brick;
    extra.name = "fired_clay";
    auto id = custom.register_material(extra);
    merged.merge_from(custom);
    merged.merge_from(merged);
    CHECK(merged.size() == custom.size());
    CHECK(merged.find_by_name(extra.name) == id && merged.get(id).id == id);
}

void validate(const Mesh& m) {
    CHECK(!m.empty() && m.indices.size() % 3 == 0);
    auto count = m.positions.size();
    CHECK(m.normals.size() == count && m.uvs.size() == count && m.tangents.size() == count &&
          m.attrs.size() == count);
    CHECK(m.face_materials.empty() || m.face_materials.size() == m.triangle_count());
    CHECK(m.face_parts.empty() || m.face_parts.size() == m.triangle_count());
    for (size_t i = 0; i < count; ++i) {
        CHECK(std::isfinite(length(m.positions[i])));
        CHECK(near(length(m.normals[i]), 1, .0001));
        CHECK(near(length(m.tangents[i]), 1, .0001));
        CHECK(std::abs(dot(m.normals[i], m.tangents[i])) < .001);
    }
    for (auto i : m.indices) CHECK(i < count);
    for (size_t i = 0; i < m.indices.size(); i += 3) {
        auto a = m.indices[i], b = m.indices[i + 1], c = m.indices[i + 2];
        auto n = cross(m.positions[b] - m.positions[a], m.positions[c] - m.positions[a]);
        CHECK(length(n) > 1e-11f);
        CHECK(dot(n, m.normals[a] + m.normals[b] + m.normals[c]) > 0);
    }
}

void primitives() {
    auto box = make_box({1, 2, 3}, stone, 5, 2);
    validate(box);
    CHECK(box.triangle_count() == 48);
    auto bevel = make_beveled_box({1, 2, 3}, .1, stone, 7);
    validate(bevel);
    CHECK(bevel.triangle_count() == 44);
    CHECK(near(compute_mesh_bounds(bevel).extent(), {2, 4, 6}));
    for (size_t i = 0; i < bevel.positions.size(); ++i) CHECK(dot(bevel.positions[i], bevel.normals[i]) > 0);
    append_mesh(box, bevel, Mat4::translation({5, 0, 0}) * Mat4::scale({-1, 2, .5}), .25);
    validate(box);
    CHECK(box.face_parts[47] == 5 && box.face_parts[48] == 7);
    CHECK(near(box.attrs.back().color_jitter, .25));
    CHECK(near(compute_mesh_bounds(box).max, {6, 4, 3}));
    Mesh raw;
    raw.positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
    raw.indices = {0, 1, 2};
    Mesh dst;
    append_mesh(dst, raw);
    validate(dst);
    CHECK(near(dst.normals[0], {0, 0, 1}));
    auto cylinder = make_cylinder(1, .7, 2, 24, 3, stone);
    validate(cylinder);
    CHECK(cylinder.triangle_count() == 192);
    CHECK(near(compute_mesh_bounds(cylinder).max, {1, 1, 2}));
    validate(make_cylinder(1, 0, 2, 12, 2, stone));
    auto pipe = make_hollow_cylinder(.8, 1, 2, 24, 3, stone);
    validate(pipe);
    CHECK(pipe.triangle_count() == 384);
    for (size_t i = 0; i < pipe.positions.size(); ++i) {
        auto p = pipe.positions[i], n = pipe.normals[i];
        p.z = 0;
        CHECK(length(p) > .799);
        if (std::abs(n.z) < .5) CHECK(dot(n, p) * (length(p) - .9f) > 0);
    }
    auto sheet = make_corrugated_sheet(2, 3, .045, .25, .003, 96, 3, stone);
    validate(sheet);
    CHECK(near(compute_mesh_bounds(sheet).extent(), {2, 3, .093}, .0001));
    validate(make_corrugated_sheet(1, 1, .035, .15, 0, 50, 5, stone));
    auto rock = make_displaced_rock(seed, {2, 1, .5}, {});
    validate(rock);
    CHECK(rock.triangle_count() == 1280 && rock.positions.size() == 642);
    auto b = compute_mesh_bounds(rock);
    CHECK(b.min.z > -.405 && b.max.z > .28 && b.max.z < .59);
    CHECK(b.extent().x > 2.7 && b.extent().x < 4.6);
    CHECK(near(rock.positions[12], make_displaced_rock(seed, {2, 1, .5}, {}).positions[12]));
    CHECK(!near(rock.positions[12], make_displaced_rock(seed.child(1), {2, 1, .5}, {}).positions[12]));
}

void structures() {
    BrickWallOptions opts;
    opts.length = 3;
    opts.height = 2;
    opts.brick_part = 7;
    opts.mortar_part = 8;
    opts.openings = {{-.53, .39, .367, 1.42, true}, {.7, 1.25, 0, 1.74, false}};
    auto wall = make_brick_wall(seed, opts);
    validate(wall);
    bool mortar = false, soldier = false;
    for (size_t i = 0; i < wall.triangle_count(); ++i) {
        AABB box;
        for (int j = 0; j < 3; ++j) box.expand(wall.positions[wall.indices[3 * i + j]]);
        for (auto hole : opts.openings) {
            CHECK(box.min.x >= hole.x_max - 1e-5f || box.max.x <= hole.x_min + 1e-5f ||
                  box.min.z >= hole.z_max - 1e-5f || box.max.z <= hole.z_min + 1e-5f);
        }
        if (wall.face_parts[i] == 8) {
            mortar = true;
            CHECK(wall.face_materials[i] == opts.mortar_material);
            CHECK(box.max.y < opts.thickness * .5f);
        } else {
            CHECK(wall.face_materials[i] == opts.brick_material);
            if (box.extent().z > .16f && box.center().x > -.5f && box.center().x < .36f) soldier = true;
        }
    }
    CHECK(mortar && soldier);
    TubeGraph g;
    g.add_node({{0, 0, 0}, .41, -1, 1, 1, 0, 1, .52});
    g.add_node({{0, 0, 1}, .26, 0, 1, 1, 0, 1, .15});
    g.add_node({{.1, 0, 2}, .11, 1, 1, 1});
    g.add_node({{.65, 0, 1.45}, .064, 1, 2, 2, 1});
    g.add_node({{1.19, 0, 1.62}, .029, 3, 2, 2, 1});
    TubeMeshOptions o;
    o.bark_ridge_depth = .115;
    o.radial_segments_base = 24;
    o.subdivisions_per_segment = 4;
    auto tree = mesh_tube_graph(g, o, seed);
    validate(tree);
    CHECK(compute_mesh_bounds(tree).extent().x > 1.55);
    CHECK(tree.face_parts.front() == 1 && tree.face_parts.back() == 2 && tree.face_materials.back() == 2);
    CHECK(near(tree.positions[0], tree.positions[24]) && near(tree.normals[0], tree.normals[24]));
    CHECK(near(tree.uvs[0].x, 0) && near(tree.uvs[24].x, 1));
    o.radial_segments_min = 24;
    CHECK(mesh_tube_graph(g, o, seed).triangle_count() > tree.triangle_count());
}

void stats() {
    AssetGeometry a;
    CHECK(!compute_asset_bounds(a).valid());
    a.meshes.push_back(make_box(Vec3(1), stone));
    CurveSet stem;
    stem.add_strand({{0, 0, 0}, {0, 0, 1}, {0, 0, 2}}, {.1, .1, .05});
    Prototype twig;
    twig.curves.push_back(stem);
    twig.meshes.push_back(make_box(Vec3(.25f), stone));
    Prototype tree;
    InstanceGroup twigs;
    twigs.prototype_index = a.add_prototype(std::move(twig));
    for (float x : {-2.f, 0.f, 2.f}) twigs.add(Mat4::translation({x, 0, 1}));
    tree.sub_instances.push_back(twigs);
    tree.meshes.push_back(make_cylinder(.25, .125, 1, 8, 1, stone));
    InstanceGroup trees;
    trees.prototype_index = a.add_prototype(std::move(tree));
    trees.add(Mat4::translation({8, 0, 0}));
    trees.add(Mat4::translation({-8, 0, 0}) * Mat4::scale(2));
    a.instances.push_back(trees);
    a.skeletons.emplace_back().add_node({});
    auto s = compute_asset_stats(a);
    CHECK(s.unique_triangles == 12 + 12 + 32 && s.unique_curve_segments == 2);
    CHECK(s.virtual_triangles == 12 + 2 * (32 + 3 * 12) && s.virtual_curve_segments == 12);
    CHECK(s.total_instances == 8 && s.skeleton_nodes == 1);
    CHECK(s.memory_bytes > sizeof(a) + s.unique_vertices * sizeof(Vec3));
    auto prior = a.meshes.front().attrs.capacity();
    a.meshes.front().attrs.reserve(prior + 100);
    CHECK(compute_asset_stats(a).memory_bytes - s.memory_bytes ==
          (a.meshes.front().attrs.capacity() - prior) * sizeof(SurfaceAttrs));
    auto bounds = compute_asset_bounds(a);
    CHECK(near(bounds.min.x, -12.5) && near(bounds.max.x, 10.25) && near(bounds.max.z, 6.1));
    populate_surface_attrs(a, {.ao_samples = 4});
    a.prototypes[0].sub_instances.push_back(trees);
    bool cyclic = false;
    try {
        compute_asset_stats(a);
    } catch (const std::invalid_argument&) {
        cyclic = true;
    }
    CHECK(cyclic);
}

void bake() {
    AssetGeometry a;
    a.meshes.push_back(make_box({1, 1, .1}, stone, 0, 8));
    auto& floor = a.meshes.front();
    size_t center = 0;
    for (size_t i = 0; i < floor.positions.size(); ++i)
        if (near(floor.positions[i], {0, 0, .1})) center = i;
    CHECK(center != 0);
    AttrBakeOptions opts;
    opts.ground_z = -.31f;
    opts.ao_samples = 48;
    populate_surface_attrs(a, opts);
    auto open = floor.attrs[center];
    CHECK(near(open.ao, 1) && near(open.sky_exposure, 1) && near(open.curvature, 0));
    CHECK(near(open.height_above_ground, .41));
    CHECK(floor.attrs[0].curvature > .25);
    CHECK(std::any_of(floor.attrs.begin(), floor.attrs.end(), [](auto attr) { return attr.drip_factor > .2; }));
    Prototype roof;
    roof.meshes.push_back(make_box({2, 2, .12}, stone));
    InstanceGroup group;
    group.prototype_index = a.add_prototype(std::move(roof));
    group.add(Mat4::translation({0, 0, .52}));
    a.instances.push_back(group);
    populate_surface_attrs(a, opts);
    auto covered = floor.attrs[center];
    CHECK(covered.ao < .1 && covered.sky_exposure < .1);
    opts.compute_sky_exposure = false;
    opts.ao_radius = .05;
    populate_surface_attrs(a, opts);
    CHECK(near(floor.attrs[center].ao, 1) && near(floor.attrs[center].sky_exposure, covered.sky_exposure));
    Prototype room;
    room.meshes.push_back(floor);
    room.sub_instances.push_back(group);
    a.add_prototype(std::move(room));
    populate_surface_attrs(a, {.ao_samples = 48});
    CHECK(a.prototypes.back().meshes.front().attrs[center].ao < .1);
    AssetGeometry large;
    large.meshes.push_back(make_box({2, 2, .2}, stone, 0, 66));
    populate_surface_attrs(large, {.ao_samples = 4});
    for (const auto& attr : large.meshes.front().attrs) CHECK(near(attr.ao, 1));
}

void terrain() {
    TerrainHint hint;
    hint.patch_radius = 6;
    hint.accent_radius = 2.7;
    CHECK(near(sample_terrain_height(0, 0, hint, {}, seed), 0));
    CHECK(
        !near(sample_terrain_height(2, 1, hint, {}, seed), sample_terrain_height(2, 1, hint, {}, seed.child(1))));
    using Kind = CutoutVolume::Kind;
    CutoutVolume pad;
    pad.center = {-3, 0, 0};
    pad.half_extents = {.9, .7, 1};
    pad.target_z = .2;
    pad.surface_material = mat_id(B::GravelRoad);
    CutoutVolume channel;
    channel.kind = Kind::ChannelTrough;
    channel.center = {3, 0, 0};
    channel.half_extents = {1, .7, 1};
    channel.target_z = -1;
    CutoutVolume berm;
    berm.kind = Kind::EmbankmentBerm;
    berm.half_extents = {.7, 3, 1};
    berm.target_z = 1.4;
    berm.blend_width = .7;
    std::vector<CutoutVolume> cuts = {channel, pad, berm};
    CHECK(near(sample_terrain_height(-3, 0, hint, cuts, seed), .2));
    CHECK(near(sample_terrain_height(3, 0, hint, cuts, seed), -1));
    CHECK(near(sample_terrain_height(0, 0, hint, cuts, seed), 1.4));
    auto rotated = pad;
    rotated.axis_x = {0, 1, 0};
    rotated.axis_y = {-1, 0, 0};
    rotated.blend_width = 0;
    CHECK(near(sample_terrain_height(-3, .87, hint, {rotated}, seed), .2));
    CHECK(!near(sample_terrain_height(-2.13, 0, hint, {rotated}, seed), .2));
    auto patch = build_terrain_patch(hint, cuts, {}, seed);
    auto& m = patch.terrain_mesh;
    validate(m);
    for (auto id : {hint.ground_material, hint.accent_material, pad.surface_material})
        CHECK(std::find(m.face_materials.begin(), m.face_materials.end(), id) != m.face_materials.end());
    for (size_t i = 0; i < m.positions.size(); i += 41) {
        auto p = m.positions[i];
        CHECK(near(p.z, sample_terrain_height(p.x, p.y, hint, cuts, seed)));
    }
    CHECK(!patch.ground_curves.empty() && !patch.scatter_instances.empty());
    auto outside = [&](Vec3 p) {
        for (auto c : cuts)
            CHECK(std::abs(p.x - c.center.x) > c.half_extents.x || std::abs(p.y - c.center.y) > c.half_extents.y);
    };
    for (auto& set : patch.ground_curves)
        for (auto p : set.vertices) outside(p.xyz());
    for (auto& group : patch.scatter_instances) {
        CHECK(group.prototype_index < patch.scatter_prototypes.size());
        for (auto xf : group.transforms) outside(xf.transform_point({}));
    }
    hint.slope_deg = hint.relief_amplitude = 0;
    hint.scatter_grass = false;
    CutoutVolume tunnel;
    tunnel.kind = Kind::TunnelHole;
    tunnel.half_extents = {2, 1, 1};
    tunnel.radius = .46;
    auto hole = build_terrain_patch(hint, {tunnel}, {}, seed);
    CHECK(hole.ground_curves.empty() && hole.terrain_mesh.triangle_count() < m.triangle_count());
    validate(hole.terrain_mesh);
    for (auto i : hole.terrain_mesh.indices) {
        auto p = hole.terrain_mesh.positions[i];
        CHECK(std::abs(p.x) >= 2 || std::abs(p.y) >= .46f);
    }
    tunnel.center.z = -1;
    CHECK(build_terrain_patch(hint, {tunnel}, {}, seed).terrain_mesh.triangle_count() == m.triangle_count());
    tunnel.center.z = 0;
    auto bridge = build_terrain_patch(hint, {berm, tunnel}, {}, seed);
    CHECK(std::any_of(bridge.terrain_mesh.indices.begin(), bridge.terrain_mesh.indices.end(),
                      [&](auto i) { return near(bridge.terrain_mesh.positions[i], {0, 0, 1.4}); }));
    tunnel.axis_x = {0, 1, 0};
    tunnel.axis_y = {-1, 0, 0};
    tunnel.radius = 0;
    tunnel.half_extents = {1, .3, .3};
    auto box_cut = build_terrain_patch(hint, {tunnel}, {}, seed);
    for (auto i : box_cut.terrain_mesh.indices) {
        auto p = box_cut.terrain_mesh.positions[i];
        CHECK(std::abs(p.y) >= 1 || std::abs(p.x) >= .3f);
    }
    hint.enabled = false;
    CHECK(build_terrain_patch(hint, {}, {}, seed).terrain_mesh.empty());
}
} // namespace

int main() {
    try {
        math_tests();
        modeling();
        materials();
        primitives();
        structures();
        stats();
        bake();
        terrain();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    std::cout << "Sierra core tests passed\n";
}
