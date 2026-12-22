#include "sierra/ground_gen.hpp"
#include "sierra/structure_gen.hpp"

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
    // A shoot of needles traps near infrared that a broad leaf returns.
    {
        auto infrared = [&](B id) { return material(id).reflectance.nir_850nm() + material(id).transmittance.nir_850nm(); };
        float ratio = infrared(B::PonderosaNeedleLive) / infrared(B::LiveGrass);
        CHECK(ratio > .45f && ratio < .7f);
    }
    {
        auto& asphalt = material(B::AsphaltWeathered).reflectance;
        float red = asphalt.to_linear_srgb().x, nir = asphalt.nir_850nm();
        CHECK((nir - red) / (nir + red) > 0 && (nir - red) / (nir + red) < .05f);
    }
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
    // Pores darken a bank before a film makes it shine.
    auto& earth = material(B::SierraSoil);
    auto mean = [&](const PhysicalMaterial& m, SurfaceAttrs attrs, auto measure) {
        float sum = 0;
        for (int i = 0; i < 400; ++i) sum += measure(eval(m, {.37f * (i % 20), .41f * (i / 20), 0}, attrs)) / 400;
        return sum;
    };
    auto light = [](const EvaluatedSurface& s) { return luminance(s.albedo); };
    auto glossy = [](const EvaluatedSurface& s) { return float(s.roughness >= .18f && s.roughness <= .32f); };
    float soaked = mean(earth, {.moisture = 1}, light) / mean(earth, {}, light);
    CHECK(soaked > .35f && soaked < .6f);
    CHECK(near(mean(earth, {.moisture = 1}, light), mean(earth, {.moisture = .6f}, light), .01f));
    CHECK(mean(earth, {.moisture = 1}, glossy) > .1f && mean(earth, {.moisture = .6f}, glossy) == 0);
    // A slope is weathered in patches, without streaks down the fall line.
    {
        Vec3 n = normalize(Vec3{0, -.5f, 1}), up = normalize(Vec3{0, 1, .5f});
        constexpr int size = 128;
        std::vector<float> rows(size), cols(size);
        for (int i = 0; i < size; ++i)
            for (int j = 0; j < size; ++j) {
                Vec3 q = Vec3{.08f * j, 0, 0} + up * (.08f * i);
                float v = luminance(evaluate_surface_material(earth, q, q, n, n, {1, 0, 0}, {.2f, .3f}, {}, {}).albedo);
                rows[i] += v / size;
                cols[j] += v / size;
            }
        auto variance = [](const std::vector<float>& v) {
            double sum = 0, squares = 0;
            for (float x : v) sum += x, squares += double(x) * x;
            return squares / v.size() - sum * sum / v.size() / v.size();
        };
        double anisotropy = variance(cols) / variance(rows);
        CHECK(anisotropy > .33 && anisotropy < 3);
    }
    // Water that knows its flow stays an interface. The renderer clouds it with depth, and foam lies on it as a film.
    {
        auto stream = material(B::ShallowWater);
        stream.micro_detail = MicroDetailType::WaterFlow;
        stream.subsurface = 1;
        auto still = eval(stream, {.2f, .3f, 0}, {.height_above_ground = 2});
        CHECK(still.mat_class == MaterialClass::Water && still.subsurface == 1 && still.coat_weight == 0);
        auto film = [](const EvaluatedSurface& s) { return s.coat_weight; };
        float some = mean(stream, {.wear = .3f}, film), full = mean(stream, {.wear = 1}, film);
        CHECK(some > .02f && some < .5f * full && full > .1f && full < .7f);
        for (int i = 0; i < 400; ++i) {
            auto foam = eval(stream, {.37f * (i % 20), .41f * (i / 20), 0}, {.wear = 1});
            CHECK(foam.mat_class == MaterialClass::Water && foam.coat_weight <= .82f);
            CHECK(foam.coat_weight == 0 || (foam.coat_roughness >= .45f && foam.coat_roughness <= .75f));
        }
    }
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

template <class Call> bool rejects(Call call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

bool sound(const Mesh& m) {
    for (Vec3 p : m.positions)
        if (!std::isfinite(p.x + p.y + p.z)) return false;
    for (size_t i = 0; i < m.indices.size(); i += 3) {
        Vec3 a = m.positions[m.indices[i]], b = m.positions[m.indices[i + 1]], c = m.positions[m.indices[i + 2]];
        if (!(length_sq(cross(b - a, c - a)) > 0)) return false;
    }
    return true;
}

void structure_parameters() {
    using namespace structgen;
    StructureParams house;
    house.width = 9;
    house.depth = 6;
    house.stories = 2;
    house.eave_height = 5.8f;
    house.foundation_height = .4f;
    house.ridge_height = 7.8f;
    house.wall_tint = {.9f, .8f, .7f};
    house.wall_material = "stucco";
    house.roof_chimney = .5f;
    auto same = StructureParams::from_asset_params({}, house);
    CHECK(same.width == 9 && same.eave_height == 5.8f && same.ridge_height == 7.8f && same.wall_material == "stucco");
    CHECK(near(same.wall_tint, house.wall_tint) && same.roof_chimney == .5f && same.roof_debris == 0 && same.site_context == 1);
    CHECK(!same.has("width") && near(same.roof_pitch_deg, rad_to_deg(std::atan2(2.f, 3.f)), 1e-3f));

    AssetParams in;
    in.scalars = {{"width", 12}, {"stories", 1}, {"wall_g", 1.4f}, {"roof_chimney", 0}, {"roof_debris", 3}, {"site_context", 0}};
    in.strings = {{"roof_type", "hip"}, {"roof_material", "slate"}, {"width", "12"}}; // the CLI repeats numbers as text
    auto p = StructureParams::from_asset_params(in, house, {.width = {4, 10}});
    CHECK(p.width == 10 && p.has("width") && p.has("roof_type") && !p.has("depth"));
    CHECK(near(p.eave_height, .4f + 2.7f) && p.roof_type == RoofType::Hip && p.roof_material == "slate");
    CHECK(near(p.ridge_height - p.eave_height, 2, 1e-3f)); // pitch and run are unchanged
    CHECK(near(p.wall_tint, {.9f, 1.4f, .7f}) && p.roof_chimney == 0 && p.roof_debris == 1 && p.site_context == 0);

    AssetParams steep;
    steep.scalars = {{"roof_pitch_deg", 45}};
    CHECK(near(StructureParams::from_asset_params(steep, house).ridge_height, 8.8f, 1e-3f));
    for (auto type : {"gable", "hip", "gambrel", "shed", "flat", "parapet", "mansard", "arched", "conical", "tent"})
        CHECK(roof_type_name(parse_roof_type(type)) == type);
    AssetParams wrong;
    wrong.strings = {{"width", "wide"}};
    CHECK(rejects([&] { StructureParams::from_asset_params(wrong, house); }));
    wrong.strings = {{"roof_type", "dome"}};
    CHECK(rejects([&] { StructureParams::from_asset_params(wrong, house); }));
}

void structure_surfaces() {
    using namespace structgen;
    CHECK(near(polygon_area(clip_polygon(rect_polygon({{0, 0}, {2, 2}}), {1, 1}, 2)), 2));
    std::vector<Vec2> ring{{1, 1}, {-1, -1}, {1, -1}, {-1, 1}};
    sort_polygon_ccw(ring);
    CHECK(near(polygon_area(ring), 4));

    // A gable elevation with a window, a door on the lower edge, and an opening that overlaps the window.
    WallArea wall{{{{-4, 0}, {4, 0}, {4, 3}, {0, 5}, {-4, 3}}}, {}};
    wall.holes = {Rect2D::at(-2, 1, 1, 1.2f), Rect2D::at(1.5f, 0, .9f, 2.1f), Rect2D::at(-1.8f, 1.4f, 1, 1)};
    float open = 1.2f + .9f * 2.1f + 1 - .8f * .8f;
    CHECK(near(wall.area(), 32 - open, 1e-3f));
    Mesh m;
    Frame f{m, 3, Mat4::translation({0, 0, 1})};
    f.panel(wall, rect_polygon(wall.bounds()), [](Vec2) { return .1f; }, stone);
    CHECK(sound(m) && wall.cut(rect_polygon(Rect2D::at(-2, 1.1f, .5f, .5f))).empty());
    float area = 0;
    for (size_t i = 0; i < m.indices.size(); i += 3) {
        Vec3 a = m.positions[m.indices[i]], b = m.positions[m.indices[i + 1]], c = m.positions[m.indices[i + 2]];
        Vec3 n = cross(b - a, c - a), mid = (a + b + c) / 3;
        CHECK(n.z > 0 && near(mid.z, 1.1f));
        for (auto& h : wall.holes) CHECK(!h.contains({mid.x, mid.y}));
        area += .5f * length(n);
    }
    CHECK(near(area, wall.area(), 1e-3f));

    Mesh edge;
    Frame{edge}.add(make_grid(0, 3, stone, 2, [](float u, float v) { return Vec3{u, v, safe_pow(v - 1, .5f)}; }));
    CHECK(edge.triangle_count() == 6 && sound(edge));
    CHECK(near(Frame{edge}.facing({1, 2, 3}, {0, 1, 0}).xf.transform_vector({1, 0, 0}), {-1, 0, 0}));
    auto tinted = tint_spectrum(MaterialLibrary().get(stone).reflectance, {.5f, .8f, 1.2f});
    CHECK(near(tinted.nir_850nm(), MaterialLibrary().get(stone).reflectance.nir_850nm()));
}

void structure_assemblies() {
    using namespace structgen;
    StructureParams p;
    p.width = 7;
    p.depth = 5;
    Rect2D footprint{{-3.5f, -2.5f}, {3.5f, 2.5f}};
    auto build = [&](const StructureParams& params, uint64_t key, AssetGeometry& asset) {
        StructureKit kit(asset, params, Seed(key), {});
        auto roof = RoofSpec::from(params);
        add_foundation_skirt(kit, footprint, params.foundation_height);
        add_flatten_cutout(asset, footprint);
        for (auto side : kWallSides) {
            Opening holes[]{window_opening(-1, 1.1f, {}), window_opening(1, 40, {})};
            if (side == WallSide::Front) holes[1] = door_opening(1, params.foundation_height, {.stoop_drop = .3f});
            add_wall(kit, wall_frame(kit.group("Wall", kit.parts.wall), roof, side), Seed(key).child(uint64_t(side)),
                     roof_wall_area(roof, side, params.foundation_height), {}, holes);
        }
        add_roof_envelope(kit, kit.group("Roof", kit.parts.roof), roof, Seed(key));
        bool apron = add_feathered_apron(kit, footprint);
        CHECK(kit.finish(1000, {.ao_samples = 1}));
        return apron;
    };
    auto has_part = [](const AssetGeometry& a, std::string_view cls) {
        return std::any_of(a.meshes.begin(), a.meshes.end(), [&](auto& m) {
            return a.parts[m.default_part].semantic_class == cls ||
                   std::any_of(m.face_parts.begin(), m.face_parts.end(), [&](PartId id) { return a.parts[id].semantic_class == cls; });
        });
    };
    for (auto type : {RoofType::Gable, RoofType::Hip, RoofType::Gambrel, RoofType::Shed, RoofType::Flat, RoofType::Parapet,
                      RoofType::Mansard, RoofType::Arched, RoofType::Conical, RoofType::Tent}) {
        p.roof_type = type;
        p.ridge_height = type == RoofType::Flat ? 3 : 4.6f;
        p.site_context = 0;
        AssetGeometry bare, yard;
        CHECK(!build(p, 3, bare) && !has_part(bare, "ground.soil") && bare.curves.empty());
        for (auto& m : bare.meshes) CHECK(!m.empty() && sound(m));
        CHECK(has_part(bare, "building.roof") && has_part(bare, "building.glass") && has_part(bare, "building.foundation"));
        CHECK(bare.cutouts.size() == 1 && bare.cutouts[0].kind == CutoutVolume::Kind::FlattenPad);
        CHECK(bare.bounds.min.z < -.5f && bare.bounds.max.z > (type == RoofType::Flat ? 3 : 4.4f) && bare.bounds.max.z < 6);
        if (type != RoofType::Gable) continue;
        p.site_context = 1;
        CHECK(build(p, 3, yard) && has_part(yard, "ground.soil"));
        CHECK(yard.bounds.extent().x > bare.bounds.extent().x + 1);
    }

    AssetGeometry library;
    MaterialKit kit(library);
    for (auto& preset : material_presets()) {
        auto plain = kit.get(kit.named(preset.name)), warm = kit.get(kit.named(preset.name, {1.2f, .8f, .5f}));
        CHECK(near(plain.reflectance.nir_850nm(), preset.nir, .02f) && near(warm.reflectance.nir_850nm(), plain.reflectance.nir_850nm()));
        CHECK(warm.reflectance.to_linear_srgb().z < plain.reflectance.to_linear_srgb().z);
        CHECK(covering_of(preset.name) == preset.covering);
    }
    CHECK(rejects([&] { kit.named("no_such_finish"); }));
}

void structure_facades() {
    using namespace structgen;
    auto house = [&](auto set) {
        AssetParams in;
        in.scalars["site_context"] = 0;
        set(in);
        auto p = StructureParams::from_asset_params(in, {.width = 6, .depth = 5, .eave_height = 2.8f, .roof_type = RoofType::Shed});
        p.native_door = .25f;
        AssetGeometry a;
        StructureKit kit(a, p, Seed(4), {});
        auto roof = RoofSpec::from(p);
        for (auto side : kWallSides) {
            std::vector<Opening> holes{window_opening(side == WallSide::Front ? 1.5f : 0, 1.1f, {})};
            if (side == WallSide::Front) holes.push_back(door_opening(-1.5f, p.foundation_height, {.stoop_drop = p.foundation_height}));
            auto f = wall_frame(kit.group("Wall", kit.parts.wall), roof, side);
            auto area = roof_wall_area(roof, side, p.foundation_height);
            holes = arrange_openings(kit, f, area, holes);
            add_wall(kit, f, Seed(4).child(uint64_t(side)), area, {}, holes);
        }
        add_roof_envelope(kit, kit.group("Roof", kit.parts.roof), roof, Seed(4));
        dress_facade(kit);
        CHECK(kit.finish(1000, {.ao_samples = 1}));
        for (auto& m : a.meshes) CHECK(m.empty() || sound(m));
        return a;
    };
    auto box_of = [](const AssetGeometry& a, std::string_view cls) {
        AABB box;
        for (auto& m : a.meshes)
            for (size_t i = 0; i < m.indices.size(); ++i)
                if (a.parts[m.face_parts.empty() ? m.default_part : m.face_parts[i / 3]].semantic_class == cls) box.expand(m.positions[m.indices[i]]);
        return box;
    };
    auto door = [&](const AssetGeometry& a) { return box_of(a, "building.door").center().x; };

    // Seen from the street the entrance starts on the left, which is +X, and the plan turns over to bring it to the right.
    CHECK(door(house([](auto&) {})) > 1 && door(house([](auto& in) { in.scalars["door_position"] = .9f; })) < -1);
    // Nothing reaches past a shared wall, and the free side keeps its eaves.
    auto row = house([](auto& in) {
        in.scalars["party_left"] = 1;
        in.scalars["facade_seed"] = 77;
        in.strings["lean_to"] = "right";
        in.strings["awning_kind"] = "corrugated_veranda";
    });
    CHECK(row.bounds.max.x < 3.002f && row.bounds.min.x < -4);
    // Posts, lean-tos and steps stay seated where the ground falls away.
    CHECK(box_of(row, "building.framing").min.z < -.45f && box_of(row, "building.stairs").min.z < -.45f);

    auto painted = [&](float seed) {
        return house([&](auto& in) {
            in.scalars["facade_seed"] = seed;
            in.strings["awning_kind"] = "tarp_poles";
        });
    };
    auto one = painted(5), again = painted(5), other = painted(6);
    auto same = [](const AssetGeometry& a, const AssetGeometry& b) {
        return a.meshes.size() == b.meshes.size() &&
               std::equal(a.meshes.begin(), a.meshes.end(), b.meshes.begin(), [](auto& x, auto& y) {
                   return x.positions.size() == y.positions.size() &&
                          std::equal(x.positions.begin(), x.positions.end(), y.positions.begin(), [](Vec3 p, Vec3 q) { return length(p - q) == 0; });
               });
    };
    CHECK(same(one, again) && !same(one, other));
    for (auto [key, value] : {std::pair{"door_kind", "portcullis"}, {"shutter_kind", "velvet"}, {"awning_kind", "parasol"},
                              {"stair_kind", "spiral"}, {"lean_to", "above"}, {"panel_mix", "gold:1"}})
        CHECK(rejects([&] { house([&](auto& in) { in.strings[key] = value; }); }));
}

void roof_clutter() {
    using namespace structgen;
    StructureParams clean;
    clean.roof_type = RoofType::Shed;
    clean.roof_pitch_deg = 8;
    clean.eave_height = 2.6f;
    clean.ridge_height = 2.6f + 8 * std::tan(deg_to_rad(8.f));
    clean.roof_material = "corrugated_metal";
    auto scatter = [](const StructureParams& p, uint64_t key, Mesh& m) {
        AssetGeometry asset;
        StructureKit kit(asset, p, Seed(key), {});
        auto surface = roof_surface(RoofSpec::from(p));
        auto count = scatter_roof_clutter(kit, {m, kit.parts.roof}, surface, Seed(key));
        for (Vec3 q : m.positions) CHECK(q.z > surface.z(q.x, q.y) - .75f && q.z < 12);
        return count;
    };
    Mesh none;
    CHECK(scatter(clean, 1, none).total() == 0 && none.positions.empty() && none.indices.empty());
    auto busy = clean;
    using P = StructureParams;
    for (auto knob : {&P::roof_debris, &P::roof_weights, &P::roof_tarp_patch, &P::roof_solar, &P::roof_hvac,
                      &P::roof_chimney, &P::roof_antenna, &P::roof_water_tank}) {
        auto one = clean;
        one.*knob = busy.*knob = 1;
        Mesh m;
        CHECK(scatter(one, 5, m).total() > 0 && !m.empty() && sound(m));
    }
    Mesh a, b, again;
    auto count = scatter(busy, 1, a);
    scatter(busy, 2, b);
    scatter(busy, 1, again);
    CHECK(count.chimneys == 1 && count.water_tanks == 1 && count.antennas == 1 && count.tarps == 1 && count.hvac_units > 0 &&
          count.solar_panels > 0 && count.debris > 0 && count.tires + count.blocks + count.stones > 0);
    CHECK(sound(a) && sound(b));
    auto equal = [](const Mesh& x, const Mesh& y) {
        return std::equal(x.positions.begin(), x.positions.end(), y.positions.begin(), y.positions.end(),
                          [](Vec3 p, Vec3 q) { return near(p, q, 1e-7f); });
    };
    CHECK(equal(a, again) && !equal(a, b));
}

using ground::GroundBiome;
using ground::GroundFamily;
using ground::GroundPalette;
using ground::GroundQuery;
using ground::GroundSample;

template <class Error, class F> bool throws(F&& f) {
    try {
        f();
    } catch (const Error&) {
        return true;
    }
    return false;
}

void ground_prototypes() {
    using ground::ground_biome_name;
    using ground::parse_ground_biome;
    CHECK(parse_ground_biome("montane_conifer") == GroundBiome::MontaneConifer);
    CHECK(parse_ground_biome("riparian_valley") == GroundBiome::RiparianValley);
    CHECK(throws<std::invalid_argument>([] { parse_ground_biome("moon"); }));
    for (size_t b = 0; b < ground::kGroundBiomeCount; ++b) {
        auto biome = GroundBiome(b);
        CHECK(parse_ground_biome(ground_biome_name(biome)) == biome);
        MaterialLibrary library;
        auto palette = GroundPalette::build(library, seed, biome);
        CHECK(palette.prototypes.size() >= 36 && palette.stats().memory_bytes < (16u << 20));
        auto registered = library.size();
        for (size_t f = 0; f < ground::kGroundFamilyCount; ++f) {
            auto family = GroundFamily(f);
            auto& info = palette.info(family);
            CHECK(info.count >= 3 && info.count <= 4 && info.height > .01f && info.height < 1);
            CHECK(info.albedo.x > .01f && info.albedo.x < .35f && info.nir > .02f && info.nir < .5f);
            for (auto& proto : palette.variants(family)) {
                size_t triangles = 0, segments = 0;
                bool tagged = false;
                float low = 1;
                AABB box;
                auto material = [&](MaterialId id, PartId part) {
                    CHECK(id >= mat_id(B::BuiltinCount) && id < registered);
                    auto& m = library.get(id);
                    CHECK(m.micro_detail != MicroDetailType::ConcreteCast && m.micro_detail != MicroDetailType::GraniteMineral);
                    CHECK(part >= 1 && part <= 3);
                    tagged |= part == info.part;
                };
                for (auto& m : proto.meshes) {
                    auto n = m.positions.size();
                    CHECK(!m.empty() && m.indices.size() % 3 == 0 && m.attrs.size() == n);
                    CHECK((m.normals.empty() || m.normals.size() == n) && (m.uvs.empty() || m.uvs.size() == n));
                    CHECK(m.face_materials.size() == m.triangle_count() && m.face_parts.size() == m.triangle_count());
                    for (Vec3 p : m.positions) {
                        CHECK(std::isfinite(length(p)));
                        box.expand(p);
                    }
                    for (Vec3 v : m.normals) CHECK(near(length(v), 1, .0001f));
                    for (auto& a : m.attrs) CHECK(std::isfinite(a.color_jitter) && std::abs(a.color_jitter) <= 1);
                    for (size_t i = 0; i < m.triangle_count(); ++i) {
                        auto t = &m.indices[3 * i];
                        CHECK(t[0] < n && t[1] < n && t[2] < n);
                        CHECK(length(cross(m.positions[t[1]] - m.positions[t[0]], m.positions[t[2]] - m.positions[t[0]])) > 0);
                        material(m.face_materials[i], m.face_parts[i]);
                    }
                    triangles += m.triangle_count();
                }
                for (auto& c : proto.curves) {
                    size_t n = c.vertices.size(), span = c.type == CurveSet::CurveType::FlatLinear ? 2 : 4;
                    CHECK(!c.empty() && c.vertex_tints.size() == n && c.vertex_v.size() == n);
                    for (Vec4 p : c.vertices) {
                        CHECK(std::isfinite(length(p.xyz())) && p.w > 0 && p.w < .02f);
                        box.expand(p.xyz());
                    }
                    for (float tint : c.vertex_tints) CHECK(std::abs(tint) <= .8f);
                    for (auto i : c.indices) CHECK(i + span <= n);
                    material(c.material, c.part);
                    segments += c.segment_count();
                }
                low = box.min.z;
                CHECK(tagged && triangles + segments >= 400 && triangles <= 3900 && segments <= 1900);
                // Rooted below grade, and centred on the documented footprint.
                CHECK(low < -.004f && low > -.35f && near(box.max.z, std::min(box.max.z, info.height)));
                for (float reach : {-box.min.x, -box.min.y, box.max.x, box.max.y})
                    CHECK(reach > .35f * info.radius && reach < 1.7f * info.radius);
            }
        }
        // Live cover keeps its red edge, char does not.
        CHECK(palette.info(GroundFamily::MossCushion).nir > .30f && palette.info(GroundFamily::TurfMed).nir > .28f);
        CHECK(palette.info(GroundFamily::BurnCharDebris).nir < .11f);
        // Rebuilding reuses materials and reproduces the geometry.
        auto again = GroundPalette::build(library, seed, biome);
        CHECK(library.size() == registered && again.prototypes.size() == palette.prototypes.size());
        for (size_t i = 0; i < again.prototypes.size(); ++i) {
            auto &x = palette.prototypes[i], &y = again.prototypes[i];
            CHECK(x.meshes.size() == y.meshes.size() && x.curves.size() == y.curves.size());
            for (size_t k = 0; k < x.meshes.size(); ++k)
                CHECK(x.meshes[k].indices == y.meshes[k].indices &&
                      near(x.meshes[k].positions.back(), y.meshes[k].positions.back(), 0x1p-30f));
        }
    }
    MaterialLibrary library;
    auto forbs = GroundPalette::build(library, seed, GroundBiome::Default, true);
    auto plain = GroundPalette::build(library, seed, GroundBiome::Default, false);
    CHECK(plain.stats().unique_triangles < forbs.stats().unique_triangles);
}

void ground_population() {
    using F = GroundFamily;
    auto query = [](float half, auto shape) {
        GroundQuery q;
        q.min_xy = Vec2(-half);
        q.max_xy = Vec2(half);
        q.seed = seed;
        q.sample = [shape](Vec2 p) {
            GroundSample s;
            shape(p, s);
            return s;
        };
        return q;
    };
    auto run = [&](GroundBiome biome, const GroundQuery& q, auto check) {
        MaterialLibrary library;
        auto palette = GroundPalette::build(library, seed, biome);
        auto population = populate_ground(palette, q);
        CHECK(population.groups.size() == palette.prototypes.size());
        for (auto& g : population.groups) {
            CHECK(g.states.size() == g.count());
            for (auto& m : g.transforms)
                for (float v : m.m) CHECK(std::isfinite(v));
        }
        check(palette, population, [&](F f) { return population.count(palette, f); });
        return population;
    };
    auto each = [](const GroundPalette& palette, const ground::GroundPopulation& pop, F f, auto visit) {
        auto& info = palette.info(f);
        for (uint32_t i = info.first; i < info.first + info.count; ++i)
            for (size_t k = 0; k < pop.groups[i].count(); ++k) {
                auto& m = pop.groups[i].transforms[k].m;
                visit(Vec3{m[3], m[7], m[11]}, length(Vec3{m[0], m[4], m[8]}), pop.groups[i].states[k]);
            }
    };

    // Forest floor and dry country
    auto woods = query(15, [](Vec2 p, GroundSample& s) {
        s.z = .1f * p.x;
        s.normal = normalize(Vec3{-.1f, 0, 1});
        s.canopy = .8f;
        s.moisture = .3f;
    });
    auto first = run(GroundBiome::MontaneConifer, woods, [&](auto& palette, auto& pop, auto count) {
        CHECK(count(F::ConiferDuff) > 300 && count(F::MossCushion) > 20 && count(F::SoilClods) > 0);
        CHECK(count(F::ConiferDuff) > 8 * count(F::BroadleafLitter) && !count(F::BurnCharDebris) && !count(F::RiverCobble));
        each(palette, pop, F::ConiferDuff, [](Vec3 p, float scale, auto&) {
            CHECK(near(p.z, .1f * p.x, 1e-4f) && scale > .2f && scale < 2);
        });
    });
    auto repeat = run(GroundBiome::MontaneConifer, woods, [](auto&&...) {});
    CHECK(first.count() == repeat.count());
    for (size_t i = 0; i < first.groups.size(); ++i) {
        CHECK(first.groups[i].count() == repeat.groups[i].count());
        for (size_t k = 0; k < first.groups[i].count(); ++k) {
            for (int j = 0; j < 16; ++j) CHECK(first.groups[i].transforms[k].m[j] == repeat.groups[i].transforms[k].m[j]);
            CHECK(near(first.groups[i].states[k].tint_scale, repeat.groups[i].states[k].tint_scale, 0x1p-30f));
        }
    }
    auto reseeded = woods;
    reseeded.seed = seed.child(1);
    CHECK(run(GroundBiome::MontaneConifer, reseeded, [](auto&&...) {}).count() != first.count());
    run(GroundBiome::TemperateBroadleaf, woods, [](auto&, auto&, auto count) {
        CHECK(count(F::BroadleafLitter) > 300 && count(F::BroadleafLitter) > 4 * count(F::ConiferDuff));
    });
    auto bare = query(20, [](Vec2, GroundSample&) {});
    run(GroundBiome::AridChaparral, bare, [](auto&, auto&, auto count) {
        CHECK(count(F::SoilClods) > 200 && count(F::Bunchgrass) > 20 && count(F::ScreeTalus) > 5);
        CHECK(!count(F::MossCushion) && !count(F::TurfMed));
    });
    run(GroundBiome::PostWildfireBurn, bare, [](auto&, auto&, auto count) { CHECK(count(F::BurnCharDebris) > 200); });

    // Trodden earth sheds its weeds.
    auto trodden = query(20, [](Vec2, GroundSample& s) { s.wear = 1; });
    run(GroundBiome::CampEarth, trodden, [](auto&, auto&, auto count) {
        CHECK(count(F::SoilClods) > 200 && !count(F::Bunchgrass));
    });

    // Grass, a cliff, and the feathered boundary between grass and soil
    auto field = query(15, [](Vec2 p, GroundSample& s) {
        s.part = p.x < 0 ? 3 : 1;
        if (p.y > 8) {
            s.part = 2;
            s.normal = normalize(Vec3{0, -1, 1});
        }
    });
    run(GroundBiome::Default, field, [&](auto& palette, auto& pop, auto count) {
        CHECK(count(F::TurfMed) > 100 && count(F::TurfFine) > 40 && count(F::ScreeTalus) > 50);
        bool crossed = false;
        each(palette, pop, F::TurfFine, [&](Vec3 p, float, auto&) { crossed |= p.x > 0; });
        each(palette, pop, F::TurfMed, [](Vec3 p, float, auto&) { CHECK(p.x < .6f); });
        CHECK(crossed);
    });

    // A building keeps every footprint out. Water keeps every centre out.
    auto site = query(16, [](Vec2 p, GroundSample& s) {
        s.part = p.x > 0 ? 3 : 1;
        s.canopy = .5f;
        s.paving_clearance = std::max(std::abs(p.x), std::abs(p.y)) - 5;
        s.water_dist = p.y + 12;
        s.flow_dir = {0, 1};
    });
    run(GroundBiome::RiparianValley, site, [&](auto& palette, auto& pop, auto count) {
        CHECK(count(F::RiverCobble) > 60 && count(F::RiparianSedge) > 15);
        for (size_t f = 0; f < ground::kGroundFamilyCount; ++f)
            each(palette, pop, F(f), [&](Vec3 p, float scale, auto&) {
                float clear = std::max(std::abs(p.x), std::abs(p.y)) - 5;
                CHECK(clear >= 0 && scale * palette.info(F(f)).radius <= clear + 1e-4f && p.y + 12 >= 0);
            });
        each(palette, pop, F::RiverCobble, [](Vec3 p, float, auto&) { CHECK(p.y + 12 < 3.5f); });
        each(palette, pop, F::RiparianSedge, [](Vec3 p, float, auto&) { CHECK(p.y + 12 < 3.5f); });
        auto& cobbles = pop.groups[palette.info(F::RiverCobble).first].transforms;
        for (auto& m : cobbles) CHECK(m.m[4] > .7f * length(Vec3{m.m[0], m.m[4], m.m[8]})); // +X runs downstream
    });

    // Gravel covers an unpaved carriageway and keeps the road's identity. Asphalt stays clean.
    for (bool unpaved : {true, false}) {
        auto road = query(15, [unpaved](Vec2 p, GroundSample& s) {
            s.road_dist = std::abs(p.x) - 2.5f;
            s.road_half_width = 2.5f;
            s.road_unpaved = unpaved;
            s.road_instance_id = 77;
            if (s.road_dist <= 0) s.part = 5;
            if (!unpaved) s.paving_clearance = s.road_dist;
        });
        run(GroundBiome::Default, road, [&](auto& palette, auto& pop, auto) {
            size_t track = 0, shoulder = 0, far = 0;
            each(palette, pop, F::GravelCarpet, [&](Vec3 p, float, const InstanceState& s) {
                float edge = std::abs(p.x) - 2.5f;
                bool on = edge <= 0;
                CHECK(s.part_override == (on ? 5 : 0) && s.instance_id == (on ? 77u : 0u));
                ++(on ? track : edge < 1.5f ? shoulder : far);
            });
            CHECK(shoulder > 10 && shoulder * 5 > far);
            CHECK(unpaved ? track > 200 : track == 0);
        });
    }

    // Tints approach the local prior without leaving physical bounds.
    for (Vec4 prior : {Vec4{.9f, .1f, .9f, .9f}, Vec4{.02f, .02f, .02f, .02f}}) {
        auto tinted = query(8, [prior](Vec2 p, GroundSample& s) {
            s.part = p.x < 0 ? 3 : 1;
            s.has_albedo_prior = true;
            s.albedo_rgbnir = prior;
        });
        run(GroundBiome::Default, tinted, [&](auto& palette, auto& pop, auto) {
            std::array<float, ground::kGroundFamilyCount> mean{};
            for (F f : {F::TurfMed, F::SoilClods})
                each(palette, pop, f, [&](Vec3, float, const InstanceState& s) {
                    auto& info = palette.info(f);
                    Vec3 rgb = info.albedo * s.tint_scale;
                    float nir = info.nir * s.nir_scale;
                    CHECK(max_component(rgb) < .62f && std::min({rgb.x, rgb.y, rgb.z}) > .005f);
                    CHECK(info.live ? nir > .15f && nir < .8f : nir > .03f && nir < .6f);
                    mean[size_t(f)] += luminance(rgb) / luminance(info.albedo) / float(pop.count(palette, f));
                });
            for (F f : {F::TurfMed, F::SoilClods}) CHECK(prior.x < .1f ? mean[size_t(f)] < .8f : mean[size_t(f)] > 1.2f);
        });
    }

    // Density scales cover and the budget caps it evenly.
    auto dense = woods, capped = woods, empty = woods;
    dense.detail_density = 2;
    capped.max_instances = 400;
    empty.detail_density = 0;
    CHECK(run(GroundBiome::MontaneConifer, dense, [](auto&&...) {}).count() > 1.7 * first.count());
    auto thin = run(GroundBiome::MontaneConifer, capped, [](auto&&...) {});
    CHECK(thin.count() == 400 && thin.candidates > 400 && thin.cell_m > first.cell_m);
    CHECK(run(GroundBiome::MontaneConifer, empty, [](auto&&...) {}).count() == 0);
    MaterialLibrary library;
    auto palette = GroundPalette::build(library, seed, GroundBiome::Default);
    CHECK(throws<std::invalid_argument>([&] { populate_ground(palette, {}); }));

    // Undergrowth follows its masks, and shoots travel with the plants that are built from them.
    using S = ground::GroundStratum;
    auto floor = [&](float understory, float refuse) {
        return query(20, [=](Vec2, GroundSample& s) {
            s.canopy = .5f;
            s.moisture = .4f;
            s.understory = understory;
            s.refuse = refuse;
        });
    };
    auto strata = [&](float understory, float refuse, S kind) {
        size_t n = 0;
        run(GroundBiome::MontaneConifer, floor(understory, refuse), [&](auto& palette, auto& pop, auto&&) { n = pop.count(palette, kind); });
        return n;
    };
    for (S kind : {S::ConiferSapling, S::Shrub}) {
        CHECK(!strata(0, 0, kind));
        CHECK(strata(1, 0, kind) > 10 && strata(1, 0, kind) > strata(.4f, 0, kind));
    }
    CHECK(strata(0, 0, S::Fern) > 10 && strata(0, 0, S::Forb) > 10);
    CHECK(!strata(1, 0, S::Refuse) && strata(0, 1, S::Refuse) > 50);
    {
        MaterialLibrary shared;
        auto plants = GroundPalette::build(shared, seed, GroundBiome::MontaneConifer);
        auto placed = populate_ground(plants, floor(1, 0));
        std::vector<Prototype> prototypes(3);
        std::vector<InstanceGroup> instances;
        append_ground(std::move(plants), std::move(placed), prototypes, instances);
        int nested = 0;
        for (auto& group : instances)
            for (auto& shoot : prototypes.at(group.prototype_index).sub_instances) {
                auto& part = prototypes.at(shoot.prototype_index);
                CHECK(shoot.prototype_index >= 3 && part.name.starts_with("ground_shoot_") && part.sub_instances.empty());
                CHECK(!part.meshes.empty() || !part.curves.empty());
                ++nested;
            }
        CHECK(nested > 10);
    }

    // Only prototypes in use move into the scene, and indices follow them.
    auto population = populate_ground(palette, bare);
    auto total = population.count();
    std::vector<Prototype> prototypes(2);
    std::vector<InstanceGroup> instances;
    append_ground(std::move(palette), std::move(population), prototypes, instances);
    CHECK(prototypes.size() == instances.size() + 2);
    for (size_t i = 0; i < instances.size(); ++i) {
        CHECK(instances[i].prototype_index == i + 2 && !prototypes[i + 2].name.empty());
        total -= instances[i].count();
    }
    CHECK(total == 0);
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
        structure_parameters();
        structure_surfaces();
        structure_assemblies();
        structure_facades();
        roof_clutter();
        ground_prototypes();
        ground_population();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    std::cout << "Sierra core tests passed\n";
}
