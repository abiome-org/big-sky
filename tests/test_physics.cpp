#include "sierra/physics.hpp"
#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"
#include "../src/core/json.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace sierra;
using namespace sierra::physics;

namespace {
void check(bool ok, const char* label) {
    if (!ok) throw std::runtime_error(label);
}
bool require_gpu() {
    const char* v = std::getenv("SIERRA_REQUIRE_GPU");
    return v && (std::string_view(v) == "1" || std::string_view(v) == "true" || std::string_view(v) == "TRUE");
}
bool has_smoke_gpu() {
    static const bool ok = [] {
        if (!ensure_plugin("science")) return false;
        const auto* plug = active_plugin();
        bool avail = plug && plug->smoke_available && plug->smoke_available();
        if (!avail) {
            check(!require_gpu(), "SIERRA_REQUIRE_GPU=1 set, but no Vulkan 1.3 compute device is available");
            std::cout << "Skipping GPU smoke assertions in test_physics (no Vulkan 1.3 compute device)\n";
        }
        return avail;
    }();
    return ok;
}
void near(double actual, double expected, double tolerance, const char* name) {
    std::cout << name << " = " << actual << " (expected " << expected << " ± " << tolerance << ")\n";
    check(std::abs(actual - expected) <= tolerance, name);
}
void air_test() {
    Grid3 g{{0, 0, 0}, 28, 22, 18, 1};
    EulerianFluid3D air(g, {4, 0, 0});
    for (int x = 12; x < 16; ++x)
        for (int y = 7; y < 15; ++y)
            for (int z = 0; z < 10; ++z) air.solid[g.index(x, y, z)] = 1;
    float before = air.divergence_rms();
    air.project(80);
    float after = air.divergence_rms();
    std::cout << "Divergence RMS " << before << " -> " << after << " s^-1\n";
    check(before > .05f && after < before * .5f, "pressure projection");
    EulerianFluid3D warm(g);
    for (int z = 2; z <= 5; ++z)
        for (int y = 8; y <= 12; ++y)
            for (int x = 8; x <= 12; ++x) warm.cells[g.index(x, y, z)].temperature_k = 900;
    for (int j = 0; j < 18; ++j) warm.step(.1f);
    double excess = 0, moment = 0;
    for (int i = 0; i < int(warm.cells.size()); ++i) {
        double heat = warm.cells[i].temperature_k - 293;
        excess += heat;
        moment += g.center(i).z * heat;
    }
    std::cout << "Heat centroid 4 -> " << moment / excess << " m\n";
    check(excess > 0 && moment / excess > 4.4, "buoyant air");
}

void canopy_test() {
    AssetGeometry tree;
    tree.asset_name = "tree";
    tree.bounds = {{-8, -8, 0}, {8, 8, 12}};
    RenderScene grove, empty;
    grove.assets.push_back({&tree, {}, {.instance_id = 9}});
    WorldConfig cfg;
    cfg.wind = {10, 0, 0};
    cfg.threads = 4;
    cfg.region = AABB{{-20, -14, 0}, {20, 14, 24}};
    cfg.air_spacing = 2;
    cfg.surface_spacing = 1;
    cfg.simulate_water = cfg.simulate_structures = false;
    PhysicsWorld woods(grove, cfg), open(empty, cfg);
    auto& a = woods.air();
    auto& g = a.grid;
    int j = g.locate({1, 1, 7});
    float initial = a.canopy_drag[j];
    check(initial > 0 && a.canopy_drag[g.locate({5, 1, 7})] > 0 && a.canopy_drag[g.locate({1, 1, 1})] == 0,
          "volumetric crown chords");
    int i = woods.water().locate({1, 1});
    check(woods.fire().fuels[i + 3].canopy_height > 0 && woods.fire().fuels[i + 3].kg_m2 > .65f,
          "canopy loading away from trunk");
    open.fire().fuels = woods.fire().fuels;
    woods.step(.2f);
    open.step(.2f);
    float sheltered = length(a.velocity({1, 1, 7})), control = length(open.air().velocity({1, 1, 7}));
    check(sheltered < control, "canopy drag slows crown wind");
    for (int k = 0; k < int(woods.fire().fuels.size()); ++k)
        if (woods.fire().fuels[k].canopy_height > 0) woods.fire().ignite(k);
    for (int k = 0; k < 12; ++k) woods.fire().step(60, woods.water(), a, nullptr, false);
    woods.step(.2f);
    check(a.canopy_drag[j] > .14f * initial && a.canopy_drag[j] < .2f * initial, "burnout leaves stem drag");
}

Beam column() {
    TubeGraph graph;
    for (int i = 0; i <= 10; ++i) graph.add_node({{0, 0, .5f * i}, .1f, i - 1});
    Beam beam(graph, {.young_pa = 10e9f, .rupture_pa = 40e6f});
    beam.loads.back() = {500, 0, 0};
    return beam;
}
void structure_test() {
    auto b = column();
    b.solve_static();
    double expected = 500 * 125 / (3 * 10e9 * kPi * .0001 / 4);
    near(b.deformed.nodes.back().pos.x, expected, .00001, "cantilever tip m");
    near(b.stress_pa[1], 500 * 5 * .1 / (kPi * .0001 / 4), 5, "base stress Pa");
    near(length(b.deformed.nodes[0].pos), 0, 0, "root displacement m");
    StructuralSolver s;
    RigidBodySolver r;
    s.beams.push_back(b);
    s.beams[0].loads.back() = {8000, 0, 0};
    s.step(.1f, r);
    check(s.fractures == 1 && r.bodies.size() == 1 && s.beams[0].detached[1] == 0, "MOR failure at peak stress");
    Cable cable;
    cable.a = {0, 0, 20};
    cable.b = {50, 0, 20};
    cable.step(.01f, {});
    float sag = 20 - cable.points[12].z;
    float a = cable.tension_n / (cable.kg_per_m * gravity);
    near(sag, a * (std::cosh(25 / a) - 1), .0001, "catenary sag m");
    cable.ice_m = .01f;
    for (int j = 0; j < 100; ++j) cable.step(.05f, {0, 14, 0});
    check(cable.points[12].z < 20 - sag && cable.points[12].y > .1f, "ice and crosswind load");
    check(cable.support_tension_n > cable.tension_n, "ice raises conductor tension");
    std::cout << "Iced support load " << cable.support_tension_n << " N\n";
    cable.break_n = 100;
    cable.step(.05f, {0, 14, 0});
    check(cable.split > 0 && length(cable.points[0] - cable.a) == 0, "cable rupture");
}

void rigid_test() {
    RigidBodySolver r;
    r.add({.position = {0, 0, 10}});
    r.step(1);
    near(r.bodies[0].position.z, 10 - .5 * gravity, .0001, "free fall m");
    auto ground = geom_ops::make_box({10, 10, .2f}, 0);
    for (auto& p : ground.positions) p.z -= .2f;
    r.build_static(ground);
    r.step(2);
    near(r.bodies[0].position.z, .5, .002, "Embree rest m");
    near(length(r.bodies[0].velocity), 0, .001, "rest speed m/s");
    r.add({.position = {0, 0, 1.7f}});
    r.step(3);
    near(r.bodies[1].position.z, 1.5, .004, "stack height m");
    r.bodies.clear();
    r.add({.position = {0, 0, 2.35f}});
    HydroErosionSolver water({-4, -4}, {4, 4}, 8, 8);
    for (auto& c : water.cells) c.depth = 2;
    r.step(12, nullptr, &water);
    near(r.bodies[0].position.z, 2, .002, "Archimedes equilibrium m");
    auto wall = geom_ops::make_box({.25f, 5, 2}, 0);
    AssetGeometry block;
    block.meshes.push_back(wall);
    PlacedAsset building{&block, Mat4d::translation({2, 0, 2}), {.instance_id = 2}};
    r.build_static(ground, std::span(&building, 1));
    r.bodies[0].velocity = {5, 0, 0};
    r.step(.55f);
    check(r.bodies[0].position.x < 1.32f, "static building impact");
}

void hydro_test() {
    HydroErosionSolver s({0, 0}, {24, 8}, 48, 16);
    for (int i = 0; i < int(s.cells.size()); ++i) {
        s.bed[i] = 1 - .03f * s.point(i).x;
        s.cells[i].depth = 1.4f - s.bed[i];
    }
    s.step(1);
    float residual = 0;
    for (auto& c : s.cells) residual = std::max(residual, length(c.velocity()));
    near(residual, 0, .00001, "lake rest max speed m/s");
    for (auto& c : s.cells) c.depth = .25f;
    auto mud = s;
    mud.rheology.yield_pa = 125;
    s.step(.8f);
    mud.step(.8f);
    auto k = s.locate({10, 4});
    std::cout << "Downslope clear / yield m/s " << s.cells[k].velocity().x << " / " << mud.cells[k].velocity().x
              << "\n";
    check(s.cells[k].velocity().x > .16f && mud.cells[k].velocity().x < .04f, "yield stress");
    for (int i = 0; i < int(s.cells.size()); ++i) {
        auto& c = s.cells[i];
        c.depth = s.point(i).x < 8 ? 1 : 0;
        c.momentum = {};
        c.suspended = .018f * c.depth;
    }
    double initial = s.water_volume(), sediment = s.sediment_volume();
    s.rheology.erodibility = .0005f;
    s.step(2);
    near(s.water_volume(), initial, initial * 1e-5, "closed water volume m3");
    near(s.sediment_volume(), sediment, .00003, "Exner volume m3");
    float erosion = 0, deposition = 0;
    for (auto& c : s.cells) {
        erosion = std::min(erosion, c.bed_change);
        deposition = std::max(deposition, c.bed_change);
        check(c.depth >= 0, "negative water");
    }
    std::cout << "Bed change range " << erosion << " to " << deposition << " m\n";
    check(erosion < -.00001 && deposition > .00001, "erosion and deposition");
    EulerianFluid3D wind({{0, 0, 0}, 24, 8, 6, 1}, {14, 0, 0});
    mud.cells[k].snow = .1f;
    mud.step(.5f, &wind);
    double snow = 0;
    for (auto& c : mud.cells) snow += c.snow;
    near(snow, .1, 1e-6, "snow conservation");
    check(mud.cells[k + 1].snow > 0, "snow drift");
}
void fire_test() {
    auto q = ThermalFireSolver::flux(1100, 300, .9f, 4, 5);
    near(q, 5.670374419e-8 * .9 * (std::pow(1100., 4) - std::pow(300., 4)) * 4 / (kPi * 25), .005, "radiant W/m2");
    near(q / ThermalFireSolver::flux(1100, 300, .9f, 4, 10), 4, .0001, "radiation distance ratio");
    auto brightness = ThermalFireSolver::brightness(800, .8f, 293);
    check(brightness > 293 && brightness < 800, "LWIR reflected component");
    Grid3 grid{{0, 0, 0}, 50, 8, 20, 1};
    EulerianFluid3D air(grid, {4, 0, 0});
    for (auto& c : air.cells) c.velocity.z = 7;
    HydroErosionSolver s({0, 0}, {50, 8}, 50, 8);
    ThermalFireSolver f(s.cells.size());
    f.brands_per_m2_s = 0;
    f.brands.push_back({{2, 4, 1}, {}, 25, 3, 1250});
    for (int i = 0; i < 10; ++i) f.step(.1f, s, air);
    check(f.brands.size() == 1 && f.brands[0].position.z > 4, "ember lofting");
    std::cout << "Ember altitude " << f.brands[0].position.z << " m\n";
    for (auto& c : air.cells) c.velocity.z = 0;
    for (int i = 0; i < 60 && !f.landings; ++i) f.step(.1f, s, air);
    check(f.landings == 1 && f.spot_ignitions == 1, "spot ignition");
    for (int i = 0; i < int(f.fuels.size()); ++i)
        if (f.fuels[i].arrival >= 0) check(s.point(i).x > 8, "downwind ember landing");
    f.structures.resize(2);
    f.structures[0].bounds = {{0, 0, 0}, {5, 5, 6}};
    f.structures[0].fuel.arrival = 0;
    f.structures[1].bounds = {{7, 0, 0}, {12, 5, 6}};
    for (int j = 0; j < 150; ++j) f.step(.1f, s, air);
    check(f.radiant_ignitions == 1, "structure to structure ignition");

    // Compare what grass and a house on opposite sides of a still domain give off.
    EulerianFluid3D still({{0, 0, 0}, 50, 8, 24, 1});
    ThermalFireSolver burn(s.cells.size());
    burn.brands_per_m2_s = 0;
    burn.record_smoke = true;
    int grass = s.locate({10, 4}), house = s.locate({40, 4});
    auto& home = burn.structures.emplace_back();
    home.bounds = {{39, 3, 0}, {41, 5, 5}};
    home.fuel.kg_m2 = Structure::load_kg_m2;
    burn.fuels[house].structure = 0;
    burn.fuels[house].roof_z = 5;
    burn.ignite(grass);
    burn.ignite(house);
    burn.step(.25f, s, still);
    SmokeRelease veg, built;
    for (auto& r : burn.smoke.records.at(0))
        (burn.smoke.min_xy.x + (r.cell % burn.smoke.cols + .5f) * burn.smoke.spacing.x < 25 ? veg : built).add(r);
    check(veg.heat_kw_m2 > 0 && veg.organic_g_m2_s > 5 * veg.black_g_m2_s && built.heat_kw_m2 > 0 &&
              built.black_g_m2_s * veg.organic_g_m2_s > 2 * veg.black_g_m2_s * built.organic_g_m2_s,
          "grass and houses both smoke, and houses sootier");
}
void threading_test() {
    Grid3 g{{-10, -10, 0}, 40, 32, 24, 1};
    EulerianFluid3D serial(g, {2, 1, 0}, 1), parallel(g, {2, 1, 0}, 4);
    for (auto* air : {&serial, &parallel}) {
        for (int j = 0; j < 16; ++j) {
            air->solid[g.index(20, 12, j)] = 1;
            auto& cell = air->cells[g.index(16, j, 6)];
            cell.temperature_k = 1100;
            air->add_combustion(g.index(18, j, 4), 10);
        }
        for (int step = 0; step < 4; ++step) air->step(.1f);
    }
    double difference = 0;
    for (size_t i = 0; i < serial.cells.size(); ++i) {
        auto& a = serial.cells[i];
        auto& b = parallel.cells[i];
        difference += length(a.velocity - b.velocity) + std::abs(a.temperature_k - b.temperature_k);
    }
    near(difference, 0, 1e-5, "cross-thread field difference");
}
void tile_test() {
    CompiledTile tile;
    tile.min_xy = {-6, -6};
    tile.max_xy = {6, 6};
    tile.cols = tile.rows = 2;
    auto& terrain = tile.scene.terrain;
    terrain.positions = {{-6, 6, 1700}, {6, 6, 1700}, {-6, -6, 1700}, {6, -6, 1700}};
    terrain.indices = {0, 2, 1, 1, 2, 3};
    auto& building = *tile.prototypes.emplace_back(std::make_unique<AssetGeometry>());
    building.asset_name = "building";
    building.meshes.push_back(geom_ops::make_box({2, 2, 2}, mat_id(BuiltinMaterial::WeatheredTimber), 7));
    tile.scene.assets.push_back({&building, Mat4d::translation({0, 0, 1702}), {.instance_id = 4}});
    auto& meta = tile.instances.emplace_back();
    meta.instance_id = 4;
    meta.kind = "building";
    WorldConfig config;
    config.region = AABB{{-6, -6, 1699}, {6, 6, 1710}};
    config.wind = {};
    config.surface_spacing = 1;
    config.simulate_smoke = has_smoke_gpu();
    {
        PhysicsWorld world(tile, config);
        auto i = world.water().locate({0, 0});
        int j = world.air().grid.locate({0, 0, 1703});
        check(world.water().solid[i] && world.air().solid[j], "resolved roof footprint");
        check(world.fire().ignite(i), "structure ignition");
        world.fire().structures.at(0).fuel.char_m = .04f;
        world.advance(1.6f, .16f);
        check(!world.water().solid[i] && !world.air().solid[j], "collapsed footprint cleared");
        check(world.rigid().bodies.size() >= 4, "roof and wall debris");
        near(world.time_s(), 1.6, .00001, "keyframe clock s");
        world.sync_to_tile(tile);
        size_t n = tile.prototypes.size();
        world.sync_to_tile(tile);
        check(tile.prototypes.size() == n, "repeated sync geometry count");
    }
    check(tile.event_field && tile.scene.terrain.event_field == tile.event_field, "owned tile field");
    check(!tile.scene.assets.empty() && tile.scene.assets[0].asset->meshes.front().triangle_count() > 0,
          "owned rubble geometry");
}
void coupled_test() {
    AssetGeometry asset;
    asset.skeletons.push_back(column().rest);
    asset.bounds = {{-.1f, -.1f, 0}, {.1f, .1f, 5}};
    RenderScene scene;
    scene.assets.push_back({&asset, {}, {.instance_id = 31}});
    const bool gpu = has_smoke_gpu();
    WorldConfig cfg;
    cfg.region = AABB{{-5, -5, -1}, {5, 5, 9}};
    cfg.wind = {};
    cfg.surface_spacing = 1;
    cfg.wood.rupture_pa = 40e6f;
    cfg.simulate_smoke = gpu;
    cfg.smoke.spacing_m = 4;
    auto replay = [&]() {
        PhysicsWorld world(scene, cfg);
        auto& beam = world.structures().beams.at(0);
        beam.loads.back() = {4500, 0, 0};
        world.step(.1f);
        check(world.structures().fractures == 0, "premature failure");
        int i = world.water().locate({0, 0});
        world.fire().char_rate_m_s = .015f;
        world.fire().ignite(i);
        for (int j = 0; j < 23; ++j) world.step(.1f);
        std::cout << "Char depth " << world.fire().fuels[i].char_m << " m, fractures "
                  << world.structures().fractures << "\n";
        check(world.structures().fractures == 1, "coupled char weakening");
        auto snap = world.snapshot();
        RenderScene copy = scene;
        world.sync_to_scene(copy);
        size_t n = copy.assets.size();
        world.sync_to_scene(copy);
        check(copy.assets.size() == n && copy.assets.front().asset != &asset, "sync idempotent");
        float low = INFINITY, high = -INFINITY;
        for (auto& mesh : copy.assets.front().asset->meshes)
            for (size_t face = 0; face < mesh.face_materials.size(); ++face) {
                if (mesh.face_materials[face] != mat_id(BuiltinMaterial::PonderosaSapwood)) continue;
                for (int k = 0; k < 3; ++k) {
                    Vec3 p = mesh.positions[mesh.indices[3 * face + k]];
                    if (length(p) > .3f || p.z < 0) continue;
                    low = std::min(low, p.z);
                    high = std::max(high, p.z);
                }
            }
        check(high - low > .05f, "Splintered exposed wood on fractured stump");
        if (gpu)
            check(copy.volumes.smoke && copy.volumes.smoke->time_s() == world.time_s() &&
                      copy.volumes.smoke->column({0, 0}).optical_depth > 0, "Active fuel emits smoke");
        return snap;
    };
    auto optical_depths = [](const Snapshot& s) {
        std::vector<float> depths;
        for (auto& c : s.smoke) depths.push_back(c.optical_depth);
        return depths;
    };
    auto a = replay(), b = replay();
    check(optical_depths(a) == optical_depths(b) && a.field.char_temp_k == b.field.char_temp_k &&
              length(a.bodies.at(0).position - b.bodies.at(0).position) == 0,
          "deterministic replay");
    CameraSpec cam;
    cam.position = {0, -10, 0};
    cam.look_at = {0, 0, 0};
    cam.width = cam.height = 1;
    cam.vfov_deg = 90;
    RenderResult frame;
    frame.width = frame.height = 1;
    frame.instance_id = {31};
    frame.depth = {10};
    for (auto& p : b.instances[0].nodes) p.x += 2;
    auto flow = scene_flow(frame, cam, a, b, cam);
    near(flow.pixels[0].x, .1, 1e-6, "optical displacement px");
    near(flow.scene_m[0].x, 2, 1e-6, "scene displacement m");
}

void orbital_flow_test() {
    CameraSpec cam;
    cam.position = {0, 0, 617000};
    cam.look_at = {0, 0, 1700};
    cam.up = {0, 1, 0};
    cam.width = 3;
    cam.height = 1;
    cam.orthographic = true;
    cam.gsd_meters = .25f;
    RenderResult image;
    image.width = 3;
    image.height = 1;
    image.depth_offset_m = 615289.99;
    image.depth = {10, 5, 0};
    image.instance_id = {17, 0, 0};
    Snapshot a, b;
    b.time_s = 2;
    a.instances.emplace_back().id = 17;
    b.instances = a.instances;
    b.instances[0].pose = Mat4::translation({1.25f, -.5f, 8});
    a.field.min_xy = {-.125f, -.125f};
    a.field.max_xy = {.125f, .125f};
    a.field.cols = a.field.rows = 2;
    a.smoke.assign(4, {2, 1706, {.25f, .5f, 1}});
    auto flow = scene_flow(image, cam, a, b, cam);
    check(flow.valid == std::vector<uint8_t>{1, 1, 0}, "orthographic misses");
    near(flow.pixels[0].x, 5, 1e-5, "orbital east px");
    near(flow.pixels[0].y, 2, 1e-5, "orbital south px");
    near(flow.scene_m[0].z, 8, .001, "vertical motion independent of orthographic scale");
    near(flow.pixels[1].x, 2, 1e-5, "orbital smoke drift east px");
    near(flow.pixels[1].y, -4, 1e-5, "orbital smoke drift north px");
    auto next = cam;
    next.position.x = next.look_at.x = .5;
    next.gsd_meters = .5f;
    flow = scene_flow(image, cam, a, b, next);
    near(flow.pixels[0].x, 2, 1e-5, "orbital camera translation and GSD change");
}

void measured_fuels_test() {
    RenderScene scene;
    auto r = std::make_shared<TerrainRaster>();
    r->min_xy = {.5f, .5f};
    r->max_xy = {3.5f, 1.5f};
    r->albedo_rows = r->landcover_rows = 2;
    r->albedo_cols = r->landcover_cols = 4;
    r->landcover = {1, 3, 3, 1, 2, 4, 5, 14};
    r->albedo_rgbnir.assign(8, {.03f, .1f, .08f, .46f});
    r->albedo_rgbnir[0] = {.17f, .1f, .08f, .17f};
    r->albedo_rgbnir[1] = {.14f, .1f, .08f, .30f};
    scene.terrain.terrain_raster = r;
    const bool gpu = has_smoke_gpu();
    WorldConfig c;
    c.region = AABB{{0, 0, 0}, {4, 2, 4}};
    c.surface_spacing = 1;
    c.air_spacing = 1;
    c.wind = {2, 0, 0};
    c.simulate_smoke = gpu;
    c.smoke.spacing_m = 4;
    PhysicsWorld w(scene, c);
    auto& f = w.fire().fuels;
    check(!f[0].kg_m2 && f[1].kg_m2 > f[2].kg_m2 && f[1].moisture < f[2].moisture &&
              f[3].kg_m2 > f[1].kg_m2, "bare, cured, irrigated and woody measured fuels");
    {
        Fuel light = f[2], heavy = f[3];
        light.consumed = heavy.consumed = 1;
        heavy.canopy_height = 10;
        check(w.fire().severity(heavy) > w.fire().severity(light),
              "woody canopy fuel produces higher burn severity than sparse grass");
    }
    for (int i = 4; i < 8; ++i) check(!w.fire().ignite(i), "rock, water and paving stop fire");
    check(w.snapshot().column({2.5f, 1.5f}).optical_depth == 0, "clear air before the fire");
    check(w.fire().ignite(1), "ignite grass");
    w.step(.15f);
    CompiledTile tile;
    w.sync_to_tile(tile, true);
    check(!tile.scene.volumes.smoke && tile.scene.volumes.fire_lights.empty() &&
              tile.event_field->char_temp_k[1] == w.fire().ambient_k && tile.event_field->burn_severity[1] > 0,
          "post-fire observation retains damage and suppresses heat");
    auto cooled = tile.event_field;
    w.sync_to_tile(tile);
    check((!gpu || tile.scene.volumes.smoke) && !tile.scene.volumes.fire_lights.empty() &&
              tile.event_field->char_temp_k[1] > 500 && tile.event_field->ash_cover == cooled->ash_cover &&
              (!gpu || w.snapshot().column({2.5f, 1.5f}).optical_depth > 0), "cooled observation is non-destructive");

    auto crossing = [](float dt, float scale) {
        WorldConfig config;
        config.region = AABB{{0, 0, 0}, {64, 4, 4}};
        config.surface_spacing = 2;
        config.wind = {10, 0, 0};
        config.simulate_air = config.simulate_water = config.simulate_structures = false;
        RenderScene flat;
        PhysicsWorld world(flat, config);
        world.fire().brands_per_m2_s = 0;
        world.fire().spread_scale = scale;
        world.fire().ignite(0);
        world.advance(240, dt);
        float arrival = world.fire().fuels[31].arrival;
        check(arrival > 0 && world.fire().fuels[1].arrival > 0, "positive crossing times");
        return arrival;
    };
    auto time = crossing(1, 4);
    near(crossing(5, 4), time, .001, "multi-cell crossing at 5 s steps");
    near(crossing(5, 2), 2 * time, .001, "inverse spread scaling");
}

void simulation_test() {
    namespace fs = std::filesystem;
    std::string dir = "physics_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    check(fs::create_directory(dir), "scenario workspace");
    auto run = [&](std::string_view scenario, std::string output, std::string flags = "") {
        std::ofstream(dir + "/input.json") << scenario;
        auto command = "cd " + dir + " && ../sierra_sim --tile tile.json --scenario input.json --out " +
                       output + " " + flags;
        return std::system(command.c_str());
    };
    check(save_event_grid_f32(dir + "/dem.f32", std::vector<float>(4, 1700)), "test DEM");
    std::vector<float> albedo;
    for (int i = 0; i < 4; ++i) albedo.insert(albedo.end(), {.11f, .16f, .06f, .38f});
    check(save_event_grid_f32(dir + "/albedo.f32", albedo), "test reflectance");
    std::ofstream(dir + "/tile.json") << R"({
        "seed":816,"tile_id":"grassland","georef":{"datum_elevation_m":1700},
        "bounds_xy":{"x_min":0,"y_min":0,"x_max":512,"y_max":512},
        "terrain":{"rows":2,"cols":2,"dem_f32":"dem.f32","albedo_rgbnir_f32":"albedo.f32","albedo_blend":1},
        "sensor":{"profile":"drone","altitude_m":1800},"atmosphere":{"preset":"legacy"},
        "buildings":[{"instance_id":7,"footprint_xy":[[460,460],[460,492],[492,492],[492,460]],"eave_height_m":5}]
    })";
    check(run(R"({
        "air":false,"water":false,"structures":false,"air_spacing":0.001,"surface_spacing":2,
        "dt":5,"wind_speed_mps":9,"wind_dir_from_deg":90,"brands_per_m2_s":0,
        "fine_fuel_moisture":0.05,"spread_scale":1.5,"severity_scale":0.88,
        "view":"orbital","gsd":8,"sensor_profile":"naip","raw_reflectance":true,
        "spp":2,"bounces":1,"threads":4,"denoise":false,"clouds":0,"cloud_od":0,
        "cloud_base":900,"cloud_depth":600,"cloud_scale":400,"cloud_seed":23,"cirrus":0,
        "frames":[
          {"name":"before","advance":0,"dataset":true,"thermal":true,"atcor":[0.6,1.0]},
          {"name":"survey","advance":0,"views":["orbital","oblique"],"sensor_profile":"satellite",
           "toa":true,"atcor":0.25,"color_profile":"maxar","dataset":true,"flow":true,"thermal":true,"cir":true},
          {"name":"scar","advance":1800,"wind_dir_from_deg":270,"wind_speed_mps":10,"post_fire":true,
           "ignition_lines":[{"points":[[31,0],[31,256],[31,512]],"radius":1}],
           "export_fields":true,"thermal":true,"flow":true}]})", "fire", "--export-fields last") == 0,
          "orbital simulation");
    auto out = fs::path(dir) / "fire";
    auto pixels = [](const fs::path& file, size_t n) {
        std::vector<float> data(n);
        check(fs::file_size(file) == n * sizeof(float) &&
                  std::ifstream(file, std::ios::binary).read(reinterpret_cast<char*>(data.data()), n * sizeof(float)),
              "float32 plane length");
        check(std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); }), "finite plane");
        return data;
    };
    auto png = [](const fs::path& file) {
        std::array<unsigned char, 24> header{};
        std::ifstream stream(file, std::ios::binary);
        stream.read(reinterpret_cast<char*>(header.data()), header.size());
        check(stream && std::equal(header.begin(), header.begin() + 8,
                  std::array<unsigned char, 8>{137,80,78,71,13,10,26,10}.begin()) &&
                  header[19] == 64 && header[23] == 64 && fs::file_size(file) > 60, "64x64 PNG");
    };
    auto sequence = json::read(out / "sequence.json");
    auto& frames = sequence.items("frames");
    check(frames.size() == 3 && frames[0].get("dataset", "") == "before_dataset" &&
              frames[1].object("datasets").get("oblique", "") == "survey_oblique_dataset" &&
              frames[1].get("time_s", -1.f) == 0 && frames[2].get("fields", "") == "scar_fields" &&
              std::holds_alternative<std::nullptr_t>(frames[2].at("dataset").data), "frame directory schema");
    for (auto& frame : frames) {
        auto name = frame.get("name", "");
        for (auto band : {"orbital_rgb", "orbital_cir", "orbital_ndvi", "orbital_thermal"}) {
            auto file = frame.object("images").get(band, "");
            check(file == name + "_" + band + ".png", "orbital channel name");
            png(out / file);
        }
        pixels(out / (name + "_orbital_thermal.f32"), 4096);
        pixels(out / (name + "_orbital_rgb.f32"), 4096 * 3);
        pixels(out / (name + "_orbital_nir.f32"), 4096);
    }
    auto& images = frames[1].object("images");
    for (auto key : {"oblique", "oblique_cir", "oblique_thermal", "orbital_flow"}) png(out / images.get(key, ""));
    auto flow = pixels(out / "survey_orbital_flow.f32", 4096 * 6);
    check(flow[5] == 1 && std::abs(flow[0]) < 1e-4 && std::abs(flow[1]) < 1e-4, "paired orbital flow");
    for (auto folder : {"before_dataset", "survey_orbital_dataset", "survey_oblique_dataset"}) {
        auto d = out / folder;
        png(d / "semantic_mask.png");
        png(d / "instance_mask.png");
        auto card = json::read(d / "dataset_card.json");
        check(fs::exists(d / card.get("image", "")) && fs::exists(d / "annotations_yolo.txt") &&
                  json::read(d / "annotations_coco.json").items("images").size() == 1, "dataset links");
        near(card.get("time_s", -1.f), 0, 0, "synchronized acquisition s");
    }
    auto naip = json::read(out / "before_dataset/manifest.json");
    auto sat = json::read(out / "survey_orbital_dataset/manifest.json");
    check(naip.object("sensor").get("profile", "") == "naip" && naip.object("sensor").get("seed", 0) == 816 &&
              naip.object("sensor").get("atcor_strength", 0.f) >= .6f &&
              naip.object("sensor").get("atcor_strength", 2.f) <= 1.f &&
              naip.object("camera").get("sensor_altitude_m", 0.f) == 6200 &&
              naip.object("atmosphere").get("preset", "") == "rural" &&
              sat.object("sensor").get("profile", "") == "satellite" && !sat.object("sensor").get("dra", true) &&
              sat.object("sensor").get("atcor_strength", 0.f) == .25f &&
              naip.object("sensor").get("color_profile", "") == "natural" &&
              sat.object("sensor").get("color_profile", "") == "maxar" &&
              sat.object("camera").get("sensor_altitude_m", 0.f) == 617000, "sensor profile and altitude");
    check(!json::read(out / "before_dataset/annotations_coco.json").items("annotations").empty() &&
              fs::file_size(out / "before_dataset/annotations_yolo.txt") > 0, "visible building annotations");
    auto telemetry = json::read(out / "telemetry.json");
    check(telemetry.get("air_cells", 0) == 8, "disabled air allocation");
    std::cout << "512 m surface calibration 1800 s in " << telemetry.items("frames")[2].get("simulation_s", 0.)
              << " s\n";
    auto field = out / "scar_fields";
    auto summary = json::read(field / "event_summary.json");
    check(summary.get("rows", 0) == 256 && summary.get("cols", 0) == 256 &&
              summary.get("time_s", 0) == 1800 && summary.object("bounds_xy").get("y_max", 0) == 512,
          "full tile georeferencing");
    auto severity = pixels(field / "burn_severity.f32", 65536);
    auto arrival = pixels(field / "fire_arrival_s.f32", 65536);
    check(severity == pixels(fs::path(dir) / "last/burn_severity.f32", 65536) &&
              arrival[15] == 0 && arrival[0] < 0 && arrival[208] > 0 &&
              severity[208] > .75f && severity[208] <= 1.f,
          "calibrated wind-driven fire, arrival and final-step export");
    // BOA raw reflectance (before) removes additive Rayleigh path haze compared to TOA (survey).
    auto boa_rgb = pixels(out / "before_orbital_rgb.f32", 4096 * 3);
    auto toa_rgb = pixels(out / "survey_orbital_rgb.f32", 4096 * 3);
    double boa_blue = 0, toa_blue = 0;
    for (size_t k = 0; k < 4096; ++k) {
        boa_blue += boa_rgb[3 * k + 2];
        toa_blue += toa_rgb[3 * k + 2];
    }
    check(boa_blue < toa_blue, "BOA raw reflectance removes path haze relative to TOA");
    auto ndvi = [&](std::string name) {
        auto red = pixels(out / (name + "_orbital_rgb.f32"), 4096 * 3);
        auto nir = pixels(out / (name + "_orbital_nir.f32"), 4096);
        double sum = 0;
        for (int y = 8; y < 56; ++y)
            for (int x = 8; x < 56; ++x) {
                int i = y * 64 + x;
                sum += (nir[i] - red[3*i]) / std::max(.0001f, nir[i] + red[3*i]);
            }
        return sum / (48 * 48);
    };
    auto before = ndvi("before"), after = ndvi("scar");
    std::cout << "Measured burn scar NDVI " << before << " -> " << after << '\n';
    check(before > .4 && after < .15 && before - after > .35, "burn scar NIR drop");

    const bool gpu = has_smoke_gpu();
    std::string water_scenario = std::string(
        R"({"region":{"min":[0,0,1699],"max":[16,12,1710]},"render":false,"air_spacing":1,
        "surface_spacing":1,"structures":false,"wind":[0,0,0],"dt":0.1,"export_fields":true,"smoke":)") +
        (gpu ? "true" : "false") + R"(,
        "water_sources":[{"center":[1,11,0],"half":[1,1,1],"depth":0.5,"velocity":[1,2,0],"sediment":0.1}],
        "ignitions":[{"x":11,"y":9,"radius":1.5}],
        "frames":[{"advance":0},{"advance":0.2,"export_fields":"plume"},{"advance":0,"post_fire":true}]})";
    check(run(water_scenario, "water", "--export-fields cooled") == 0, "non-rendering coupled field export");
    out = fs::path(dir) / "water";
    for (auto name : {"burn_severity","fire_arrival_s","fireline_intensity_kw_m","char_temp_k","ash_cover",
                      "water_depth_m","water_vel_x","water_vel_y","water_turbidity","bed_delta_m","wetness",
                      "snow_depth_m","hail_cover","wind_x","wind_y","debris_cover","smoke_aod"})
        pixels(out / "plume" / (std::string(name) + ".f32"), 192);
    auto depth = pixels(out / "frame_0_fields/water_depth_m.f32", 192);
    auto smoke = pixels(out / "plume/smoke_aod.f32", 192);
    auto bed = pixels(out / "plume/bed_delta_m.f32", 192);
    check(depth[0] == .5f && depth[176] == 0 && pixels(out / "frame_0_fields/water_vel_y.f32", 192)[0] == 2 &&
              (!gpu || std::accumulate(smoke.begin(), smoke.begin() + 96, 0.) >
                           std::accumulate(smoke.begin() + 96, smoke.end(), 0.)) &&
              *std::max_element(bed.begin(), bed.end()) > 0, "north-up depth, velocity, smoke and deposition");

    // Native storm & sustained-inflow scenario in sierra_sim.
    check(run(R"({"region":{"min":[0,0,1699],"max":[40,40,1730]},"render":false,
        "air_spacing":4,"surface_spacing":2,"fire":false,"structures":false,"smoke":false,
        "wind_speed_mps":22,"wind_dir_from_deg":270,"open_boundaries":true,"buildings_block_flow":true,
        "storm":{"kind":"hailstorm","gust_factor":1.4,"precip_rate_mm_hr":60,"lightning_intensity":0.8,
                 "hail_fraction":0.5,"enable_windthrow":true,"enable_puddles":true},
        "inflows":[{"center":[4,20],"radius":4,"depth":1.2,"velocity":[1.5,0],"sediment":0.08}],
        "dt":0.25,"export_fields":true,"frames":[{"name":"storm_0","advance":2.0}]})",
        "storm") == 0, "native sierra_sim storm and inflow scenario");
    auto st_fields = fs::path(dir) / "storm/storm_0_fields";
    auto st_depth = pixels(st_fields / "water_depth_m.f32", 400);
    auto st_hail = pixels(st_fields / "hail_cover.f32", 400);
    auto st_wx = pixels(st_fields / "wind_x.f32", 400);
    check(*std::max_element(st_depth.begin(), st_depth.end()) > 0.5f &&
              *std::max_element(st_hail.begin(), st_hail.end()) > 0.f &&
              *std::max_element(st_wx.begin(), st_wx.end()) > 15.f,
          "sierra_sim native storm fields");
    auto cooled = fs::path(dir) / "cooled";
    check(pixels(cooled / "smoke_aod.f32", 192) == std::vector<float>(192) &&
              pixels(cooled / "char_temp_k.f32", 192) == std::vector<float>(192, 293) &&
              pixels(cooled / "bed_delta_m.f32", 192) == bed, "post-fire fields retain erosion");
    check(run(R"({"width":64,"height":64,"air":false,"water":false,"structures":false,"fire":false,
        "spp":1,"bounces":1,"denoise":false,"thermal":true,"cir":true,"eye":[256,100,1800],
        "target":[256,256,1700],"frames":[{"advance":0},{"name":"legacy","advance":0,"flow":"motion"},
        {"name":"corner","advance":0,"view":"street"}]})", "perspective") == 0, "perspective simulation");
    out = fs::path(dir) / "perspective";
    for (auto name : {"legacy", "legacy_cir", "legacy_thermal", "motion", "corner_street",
                      "corner_street_cir", "corner_street_thermal"})
        png(out / (std::string(name) + ".png"));
    auto perspective = json::read(out / "sequence.json");
    auto& legacy = perspective.items("frames")[1].object("images");
    check(legacy.get("beauty", "") == "legacy.png" && legacy.get("flow", "") == "motion.png",
          "legacy beauty and custom flow names");
    for (auto invalid : {R"({"views":[]})", R"({"view":"sky"})", R"({"gsd":0})", R"({"atcor":1.1})",
                         R"({"atcor":[0.9,0.6]})", R"({"atcor":[0.7]})", R"({"atcor":[-0.1,0.8]})",
                         R"({"frames":[{"view":"orbital","sppp":2}]})", R"({"frame":{"dataset":1}})",
                         R"({"ignition_lines":[{"points":[[1,2]],"radius":1}]})", R"({"export_fields":"../"})",
                         R"({"frames":[{"sensor_profile":"unknown"}]})", R"({"color_profile":"unknown"})",
                         R"({"wind_speed_mps":-1})",
                         R"({"fine_fuel_moisture":0.4})", R"({"spread_scale":0})", R"({"severity_scale":-1})",
                         R"({"air_height_m":0})"})
        check(run(invalid, "invalid") != 0, "invalid scenario accepted");
    fs::remove_all(dir);
}
} // namespace
int main(int, char** argv) {
    try {
        std::filesystem::current_path(std::filesystem::canonical(argv[0]).parent_path());
        air_test();
        canopy_test();
        structure_test();
        rigid_test();
        hydro_test();
        fire_test();
        threading_test();
        tile_test();
        coupled_test();
        orbital_flow_test();
        measured_fuels_test();
        simulation_test();
    } catch (const std::exception& e) {
        std::cerr << "Failed: " << e.what() << '\n';
        return 1;
    }
}
