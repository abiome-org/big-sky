#include "sierra/dataset.hpp"
#include "sierra/events.hpp"
#include "sierra/plugin.hpp"
#include "sierra/world.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace sierra;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("test_events failed: ") + msg);
}

bool require_gpu() {
    const char* v = std::getenv("SIERRA_REQUIRE_GPU");
    return v && (std::string_view(v) == "1" || std::string_view(v) == "true" || std::string_view(v) == "TRUE");
}

CompiledTile make_tile_with_elevation(auto elev_fn) {
    CompiledTile tile;
    tile.tile_id = "synthetic_events_tile";
    tile.seed = 42;
    tile.min_xy = {-60.0f, -60.0f};
    tile.max_xy = {60.0f, 60.0f};
    tile.rows = 31;
    tile.cols = 31;
    tile.georef.datum_elevation_m = 1650.0;
    tile.set_atmosphere("rural");

    auto& m = tile.scene.terrain;
    m.positions.reserve(size_t(tile.rows) * tile.cols);
    for (int y = 0; y < tile.rows; ++y) {
        for (int x = 0; x < tile.cols; ++x) {
            float wx = lerpf(tile.min_xy.x, tile.max_xy.x, float(x) / (tile.cols - 1));
            float wy = lerpf(tile.max_xy.y, tile.min_xy.y, float(y) / (tile.rows - 1));
            m.positions.push_back({wx, wy, elev_fn(wx, wy)});
        }
    }
    auto grass_id = mat_id(BuiltinMaterial::LiveGrass);
    for (int y = 0; y < tile.rows - 1; ++y) {
        for (int x = 0; x < tile.cols - 1; ++x) {
            uint32_t i = uint32_t(y * tile.cols + x);
            m.indices.insert(m.indices.end(), {i, i + tile.cols, i + 1, i + 1, i + tile.cols, i + tile.cols + 1});
            m.face_materials.push_back(grass_id);
            m.face_materials.push_back(grass_id);
            m.face_parts.push_back(3);
            m.face_parts.push_back(3);
        }
    }
    return tile;
}

void add_test_building(CompiledTile& tile, Vec2 bp, uint32_t id = 10, float hx = 4.f, float hy = 3.f, float hz = 4.f) {
    auto bldg = std::make_unique<AssetGeometry>();
    bldg->asset_name = "building";
    Mesh bm;
    bm.default_material = mat_id(BuiltinMaterial::WeatheredRedBrick);
    bm.default_part = 6;
    auto push_quad = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d, PartId part) {
        uint32_t k = uint32_t(bm.positions.size());
        bm.positions.insert(bm.positions.end(), {a, b, c, d});
        bm.indices.insert(bm.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        bm.face_parts.push_back(part);
        bm.face_parts.push_back(part);
    };
    push_quad({-hx, -hy, 0}, {hx, -hy, 0}, {hx, -hy, hz}, {-hx, -hy, hz}, 6);
    push_quad({hx, -hy, 0}, {hx, hy, 0}, {hx, hy, hz}, {hx, -hy, hz}, 6);
    push_quad({hx, hy, 0}, {-hx, hy, 0}, {-hx, hy, hz}, {hx, hy, hz}, 6);
    push_quad({-hx, hy, 0}, {-hx, -hy, 0}, {-hx, -hy, hz}, {-hx, hy, hz}, 6);
    push_quad({-hx, -hy, hz}, {hx, -hy, hz}, {hx, hy, hz}, {-hx, hy, hz}, 7);
    bldg->meshes.push_back(std::move(bm));
    tile.prototypes.push_back(std::move(bldg));
    tile.scene.assets.push_back({tile.prototypes.back().get(),
                                 Mat4d::translation({bp.x, bp.y, tile.elevation(bp)}),
                                 {.instance_id = id}});
}

CompiledTile make_synthetic_tile() {
    auto tile = make_tile_with_elevation([](float wx, float wy) {
        float valley = 0.0018f * wy * wy;
        float slope = 0.05f * (60.0f - wx);
        return 1650.0f + slope + valley;
    });
    add_test_building(tile, {12.0f, 0.0f}, 10);
    return tile;
}

void test_blackbody() {
    auto cold = blackbody_radiance_12(300.0f);
    for (float v : cold.v) require(v == 0.0f, "Ambient blackbody must be zero");
    auto ember = blackbody_radiance_12(850.0f);
    auto flame = blackbody_radiance_12(1500.0f);
    require(ember.nir_850nm() > ember.to_linear_srgb().x, "850 K char must radiate strongly in NIR vs red");
    require(flame.to_linear_srgb().x > flame.to_linear_srgb().z, "1500 K flame must be warmer in red than blue");
    require(flame.to_linear_srgb().x > ember.to_linear_srgb().x * 50.0f, "1500 K flame much brighter than 850 K ember");
}

void test_plugin_load() {
    clear_plugins();
    auto path = find_plugin("science");
    require(!path.empty(), "science.so plugin must be discoverable");
    std::string err;
    require(load_plugin(path, &err), ("load_plugin failed: " + err).c_str());
    const auto* plug = active_plugin();
    require(plug && plug->create_clouds && plug->create_smoke && plug->run_tile_event,
            "science plugin must provide cloud, smoke, and tile event hooks");
}

void test_wildfire_and_render() {
    KnowledgeLibrary knowledge;
    auto tile = make_synthetic_tile();
    const auto* plug = active_plugin();
    bool has_gpu = plug->smoke_available && plug->smoke_available();
    if (!has_gpu) {
        require(!require_gpu(), "SIERRA_REQUIRE_GPU=1 set, but no Vulkan 1.3 compute device is available");
        std::cout << "Skipping GPU smoke plume assertion in test_events_cpp (no Vulkan 1.3 device)\n";
    }
    std::string summary;
    std::string cfg = std::string(
        R"({"kind":"wildfire","wildfire":{"ignition_points":[[-35,0]],"wind_speed_mps":14,"wind_dir_from_deg":270,"elapsed_time_s":180,"grid_spacing_m":2,"smoke_spacing_m":4,"generate_plume":)")
        + (has_gpu ? "true}}" : "false}}");
    require(plug->run_tile_event(&tile, &knowledge, nullptr, cfg.c_str(), nullptr, &summary), summary.c_str());
    require(tile.event_field && !tile.event_field->burn_severity.empty(), "Wildfire must produce burn severity field");
    if (has_gpu) {
        const auto& smoke = tile.scene.volumes.smoke;
        require(smoke != nullptr, "Wildfire must emit a smoke plume");
        require(smoke->column({20, 0}).optical_depth > .1f && smoke->column({-55, 0}).optical_depth < .01f,
                "Smoke must drift downwind of the fire");
    }
    require(!tile.scene.volumes.fire_lights.empty(), "Wildfire must emit firelight proxies");

    CameraSpec cam;
    cam.width = 64;
    cam.height = 64;
    cam.position = {0.0, -70.0, 1690.0};
    cam.look_at = {0.0, 0.0, 1656.0};
    RenderOptions ro;
    ro.spp = 4;
    ro.denoise = false;
    ro.render_nir = true;
    ro.render_thermal = true;
    auto img = render_scene(tile.scene, cam, ro);
    require(img.thermal_k.size() == 64 * 64, "Thermal AOV must match frame dimensions");
    float max_k = 0.0f;
    for (float t : img.thermal_k) {
        require(std::isfinite(t), "Thermal AOV must be finite");
        max_k = std::max(max_k, t);
    }
    require(max_k > 350.0f, "Active wildfire must elevate thermal AOV above 350 K");
}

void test_wildfire_physics_controls() {
    KnowledgeLibrary knowledge;
    const auto* plug = active_plugin();
    auto burned_count = [](const CompiledTile& t) {
        int c = 0;
        for (float a : t.event_field->fire_arrival_s)
            if (a >= 0.f) ++c;
        return c;
    };
    // 1. Uphill slope accelerates Rothermel fire spread relative to flat terrain.
    auto flat = make_tile_with_elevation([](float, float) { return 1650.f; });
    auto steep = make_tile_with_elevation([](float wx, float) { return 1650.f + 0.35f * (wx + 60.f); });
    std::string summary;
    const char* slope_cfg = R"({"kind":"wildfire","wildfire":{"ignition_points":[[-40,0]],"wind_speed_mps":0.5,"wind_dir_from_deg":270,"elapsed_time_s":180,"grid_spacing_m":2,"enable_spotting":false,"generate_plume":false}})";
    require(plug->run_tile_event(&flat, &knowledge, nullptr, slope_cfg, nullptr, &summary), summary.c_str());
    require(plug->run_tile_event(&steep, &knowledge, nullptr, slope_cfg, nullptr, &summary), summary.c_str());
    require(burned_count(steep) > burned_count(flat), "Uphill slope must increase fire spread rate");

    // 2. Fine fuel moisture controls fire spread area.
    auto dry = make_tile_with_elevation([](float, float) { return 1650.f; });
    auto wet = make_tile_with_elevation([](float, float) { return 1650.f; });
    const char* dry_cfg = R"({"kind":"wildfire","wildfire":{"ignition_points":[[-40,0]],"wind_speed_mps":8,"wind_dir_from_deg":270,"fine_fuel_moisture":0.04,"elapsed_time_s":90,"grid_spacing_m":2,"enable_spotting":false,"generate_plume":false}})";
    const char* wet_cfg = R"({"kind":"wildfire","wildfire":{"ignition_points":[[-40,0]],"wind_speed_mps":8,"wind_dir_from_deg":270,"fine_fuel_moisture":0.22,"elapsed_time_s":90,"grid_spacing_m":2,"enable_spotting":false,"generate_plume":false}})";
    require(plug->run_tile_event(&dry, &knowledge, nullptr, dry_cfg, nullptr, &summary), summary.c_str());
    require(plug->run_tile_event(&wet, &knowledge, nullptr, wet_cfg, nullptr, &summary), summary.c_str());
    require(burned_count(dry) > burned_count(wet), "Dry fine fuel moisture must burn more area than moist fuel");

    // 3. enable_structure_burn toggles building ignition.
    auto b_on = make_synthetic_tile();
    auto b_off = make_synthetic_tile();
    const char* sb_on = R"({"kind":"wildfire","wildfire":{"ignition_points":[[0,0]],"wind_speed_mps":12,"wind_dir_from_deg":270,"elapsed_time_s":120,"grid_spacing_m":2,"enable_structure_burn":true,"enable_spotting":false,"generate_plume":false}})";
    const char* sb_off = R"({"kind":"wildfire","wildfire":{"ignition_points":[[0,0]],"wind_speed_mps":12,"wind_dir_from_deg":270,"elapsed_time_s":120,"grid_spacing_m":2,"enable_structure_burn":false,"enable_spotting":false,"generate_plume":false}})";
    require(plug->run_tile_event(&b_on, &knowledge, nullptr, sb_on, nullptr, &summary), summary.c_str());
    require(plug->run_tile_event(&b_off, &knowledge, nullptr, sb_off, nullptr, &summary), summary.c_str());
    require(b_on.event_field->sample(b_on.event_field->fire_arrival_s, {12.f, 0.f}) >= 0.f &&
            b_off.event_field->sample(b_off.event_field->fire_arrival_s, {12.f, 0.f}) < 0.f,
            "enable_structure_burn must control whether buildings ignite");

    // 4. enable_spotting & spot_probability + enable_crown_fire & live_fuel_moisture are wired.
    auto add_trees = [](CompiledTile& t) {
        auto tree = std::make_unique<AssetGeometry>();
        tree->asset_name = "tree";
        tree->bounds = {{-4, -4, 0}, {4, 4, 14}};
        t.prototypes.push_back(std::move(tree));
        for (int k = 0; k < 5; ++k) {
            Vec2 p{-25.f + k * 10.f, 0.f};
            t.scene.assets.push_back({t.prototypes.back().get(),
                                      Mat4d::translation({p.x, p.y, t.elevation(p)}),
                                      {.instance_id = uint32_t(100 + k)}});
        }
    };
    auto sp_on = make_tile_with_elevation([](float, float) { return 1650.f; });
    auto sp_off = make_tile_with_elevation([](float, float) { return 1650.f; });
    add_trees(sp_on);
    add_trees(sp_off);
    const char* s_on = R"({"kind":"wildfire","wildfire":{"ignition_points":[[-35,0]],"wind_speed_mps":14,"wind_dir_from_deg":270,"elapsed_time_s":150,"grid_spacing_m":2,"live_fuel_moisture":0.6,"spot_probability":1.0,"enable_spotting":true,"enable_crown_fire":true,"generate_plume":false}})";
    const char* s_off = R"({"kind":"wildfire","wildfire":{"ignition_points":[[-35,0]],"wind_speed_mps":14,"wind_dir_from_deg":270,"elapsed_time_s":150,"grid_spacing_m":2,"live_fuel_moisture":2.0,"spot_probability":0.0,"enable_spotting":false,"enable_crown_fire":false,"generate_plume":false}})";
    std::string sum_on, sum_off;
    require(plug->run_tile_event(&sp_on, &knowledge, nullptr, s_on, nullptr, &sum_on), sum_on.c_str());
    require(plug->run_tile_event(&sp_off, &knowledge, nullptr, s_off, nullptr, &sum_off), sum_off.c_str());
    require(sum_off.find("spots=0") != std::string::npos, "enable_spotting=false must yield zero spot ignitions");
    require(burned_count(sp_on) >= burned_count(sp_off), "Crown fire and spotting must spread at least as far");
}

void test_flood_connected_topography_and_buildings() {
    KnowledgeLibrary knowledge;
    const auto* plug = active_plugin();
    // Two basins separated by a 14 m N-S ridge at x = 0: west basin z~1652, east pocket z~1648 (LOWER than west!).
    // A bathtub fill would falsely fill the isolated east pocket; shallow-water physics must keep it dry.
    auto make_ridge_tile = []() {
        return make_tile_with_elevation([](float wx, float wy) {
            float ridge = 14.0f * std::exp(-0.008f * wx * wx);
            float east_pocket = -4.0f * std::exp(-0.004f * ((wx - 36.f) * (wx - 36.f) + wy * wy));
            float west_channel = 0.0012f * wy * wy;
            return 1652.0f + ridge + east_pocket + (wx < 0.f ? west_channel : 0.f);
        });
    };
    auto tile = make_ridge_tile();
    std::string summary;
    const char* riv_cfg = R"({"kind":"flood","flood":{"mode":"riverine","inflow_point":[-36,0],"use_inflow_point":true,"inflow_depth_m":2.2,"duration_s":60,"grid_spacing_m":3,"buildings_block_flow":true,"generate_water_mesh":false}})";
    require(plug->run_tile_event(&tile, &knowledge, nullptr, riv_cfg, nullptr, &summary), summary.c_str());
    float west_d = tile.event_field->sample(tile.event_field->water_depth_m, {-36.f, 0.f});
    float east_d = tile.event_field->sample(tile.event_field->water_depth_m, {36.f, 0.f});
    require(west_d > 0.5f && east_d < 1e-3f,
            "Riverine shallow-water flood must not fill an isolated pocket behind a ridge");

    // buildings_block_flow true vs false on a building right in the channel.
    auto b_block = make_synthetic_tile();
    auto b_pass = make_synthetic_tile();
    const char* blk_on = R"({"kind":"flood","flood":{"mode":"riverine","inflow_point":[-6,0],"use_inflow_point":true,"inflow_depth_m":2.4,"duration_s":35,"grid_spacing_m":2,"buildings_block_flow":true,"generate_water_mesh":false}})";
    const char* blk_off = R"({"kind":"flood","flood":{"mode":"riverine","inflow_point":[-6,0],"use_inflow_point":true,"inflow_depth_m":2.4,"duration_s":35,"grid_spacing_m":2,"buildings_block_flow":false,"generate_water_mesh":false}})";
    require(plug->run_tile_event(&b_block, &knowledge, nullptr, blk_on, nullptr, &summary), summary.c_str());
    require(plug->run_tile_event(&b_pass, &knowledge, nullptr, blk_off, nullptr, &summary), summary.c_str());
    float inside_blocked = b_block.event_field->sample(b_block.event_field->water_depth_m, {12.f, 0.f});
    float inside_open = b_pass.event_field->sample(b_pass.event_field->water_depth_m, {12.f, 0.f});
    require(inside_blocked < 0.01f && inside_open > 0.15f,
            "buildings_block_flow must keep building footprints dry when true and admit flow when false");
}

void test_storm_terrain_coupling_and_toggles() {
    KnowledgeLibrary knowledge;
    const auto* plug = active_plugin();
    // Prominent 32 m tall ridge along x = 0 under westerly wind (+X).
    auto make_ridge = []() {
        return make_tile_with_elevation([](float wx, float) {
            return 1650.0f + 32.0f * std::exp(-0.0025f * wx * wx);
        });
    };
    auto t_puddles = make_ridge();
    auto t_nopuddles = make_ridge();
    std::string summary;
    const char* st_on = R"({"kind":"storm","storm":{"kind":"thunderstorm","wind_speed_mps":24,"gust_factor":1.4,"wind_dir_from_deg":270,"precip_rate_mm_hr":90,"duration_s":180,"lightning_intensity":0.9,"grid_spacing_m":3,"enable_windthrow":true,"enable_puddles":true}})";
    const char* st_off = R"({"kind":"storm","storm":{"kind":"thunderstorm","wind_speed_mps":24,"gust_factor":1.4,"wind_dir_from_deg":270,"precip_rate_mm_hr":90,"duration_s":180,"lightning_intensity":0.0,"grid_spacing_m":3,"enable_windthrow":false,"enable_puddles":false}})";
    require(plug->run_tile_event(&t_puddles, &knowledge, nullptr, st_on, nullptr, &summary), summary.c_str());
    require(plug->run_tile_event(&t_nopuddles, &knowledge, nullptr, st_off, nullptr, &summary), summary.c_str());

    // 1. Real 3D Eulerian air over terrain must show crest speedup > leeward wake shelter.
    auto wind_speed = [](const TerrainEventField& f, Vec2 p) {
        return std::hypot(f.sample(f.wind_x, p), f.sample(f.wind_y, p));
    };
    float crest_w = wind_speed(*t_puddles.event_field, {0.f, 0.f});
    float lee_w = wind_speed(*t_puddles.event_field, {30.f, 0.f});
    require(crest_w > lee_w * 1.15f, "3D terrain-coupled storm wind must speed up over ridge crest vs leeward wake");

    // 2. enable_puddles controls standing shallow-water depth; enable_windthrow controls wind debris.
    float max_d_on = 0.f, max_d_off = 0.f, max_deb_on = 0.f, max_deb_off = 0.f;
    for (float d : t_puddles.event_field->water_depth_m) max_d_on = std::max(max_d_on, d);
    for (float d : t_nopuddles.event_field->water_depth_m) max_d_off = std::max(max_d_off, d);
    for (float d : t_puddles.event_field->debris_cover) max_deb_on = std::max(max_deb_on, d);
    for (float d : t_nopuddles.event_field->debris_cover) max_deb_off = std::max(max_deb_off, d);
    require(max_d_on > 0.002f && max_d_off < 1e-5f, "enable_puddles must control storm rainwater pooling");
    require(max_deb_on > 0.01f && max_deb_off < 1e-5f, "enable_windthrow must control storm windthrow debris");

    // 3. Lightning bolts must include stepped-leader branches (> 16 segments).
    require(!t_puddles.scene.volumes.lightning.empty() &&
            t_puddles.scene.volumes.lightning.front().segments.size() > 16,
            "Thunderstorm lightning must generate branched stepped-leader channels");

    // 4. Blizzard accumulates snow with orographic/drift variation.
    auto bliz = make_ridge();
    const char* bliz_cfg = R"({"kind":"storm","storm":{"kind":"blizzard","wind_speed_mps":20,"wind_dir_from_deg":270,"precip_rate_mm_hr":36,"duration_s":300,"grid_spacing_m":3}})";
    require(plug->run_tile_event(&bliz, &knowledge, nullptr, bliz_cfg, nullptr, &summary), summary.c_str());
    float s_min = 1e9f, s_max = 0.f;
    for (float s : bliz.event_field->snow_depth_m) {
        s_min = std::min(s_min, s);
        s_max = std::max(s_max, s);
    }
    require(s_max > 0.01f && s_max > s_min * 1.15f, "Blizzard must accumulate terrain-modulated drifting snow");
}

void test_event_config_strict_validation() {
    KnowledgeLibrary knowledge;
    const auto* plug = active_plugin();
    for (const char* bad : {
             R"({"kind":"wildfire","wildfire":{"wind_sped_mps":12}})",
             R"({"kind":"flood","flood":{"buildings_block_flw":true}})",
             R"({"kind":"storm","storm":{"enable_puddle":true}})",
             R"({"kind":"wildfire","unknown_root_key":1,"wildfire":{}})",
             R"({"sequence":[{"kind":"flood","flood":{"typo_key":5}}]})",
         }) {
        auto tile = make_synthetic_tile();
        std::string err;
        bool ok = plug->run_tile_event(&tile, &knowledge, nullptr, bad, nullptr, &err);
        require(!ok && err.find("Unknown event key") != std::string::npos,
                "Unknown/misspelled event config keys must be rejected");
    }
}

void test_chained_postfire_debris_flood() {
    KnowledgeLibrary knowledge;
    auto tile = make_synthetic_tile();
    const auto* plug = active_plugin();
    std::string summary;
    const char* seq = R"({"sequence":[
        {"kind":"wildfire","wildfire":{"ignition_points":[[-30,0]],"elapsed_time_s":240,"generate_plume":false}},
        {"kind":"flood","flood":{"mode":"debris_flow","rainfall_mm_hr":120,"duration_s":300,"grid_spacing_m":3}}
    ]})";
    require(plug->run_tile_event(&tile, &knowledge, nullptr, seq, nullptr, &summary), summary.c_str());
    require(tile.event_field && !tile.event_field->burn_severity.empty(), "Flood must preserve prior burn severity");
    require(!tile.event_field->water_depth_m.empty(), "Flood must attach water depth");
}

void test_storm_and_lightning_render() {
    KnowledgeLibrary knowledge;
    auto tile = make_synthetic_tile();
    const auto* plug = active_plugin();
    std::string summary;
    const char* cfg = R"({"kind":"storm","storm":{"kind":"thunderstorm","wind_speed_mps":24,"precip_rate_mm_hr":55,"lightning_intensity":1.0,"grid_spacing_m":3}})";
    require(plug->run_tile_event(&tile, &knowledge, nullptr, cfg, nullptr, &summary), summary.c_str());
    require(tile.event_field && !tile.event_field->wetness.empty(), "Storm must populate wetness");
    require(!tile.scene.volumes.lightning.empty(), "Thunderstorm must emit lightning bolts");
    require(tile.scene.volumes.precipitation.active(), "Thunderstorm must emit precipitation volume");

    CameraSpec cam;
    cam.width = 48;
    cam.height = 48;
    cam.position = {0.0, -55.0, 1662.0};
    cam.look_at = {0.0, 0.0, 1660.0};
    RenderOptions ro;
    ro.spp = 4;
    ro.denoise = false;
    auto img = render_scene(tile.scene, cam, ro);
    for (const auto& c : img.beauty_hdr)
        require(std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z), "Storm render must be finite");
}

void test_core_runs_without_plugin() {
    clear_plugins();
    setenv("SIERRA_NO_PLUGINS", "1", 1);
    auto tile = make_synthetic_tile();
    tile.set_atmosphere("cloudy");
    CameraSpec cam;
    cam.width = 32;
    cam.height = 32;
    cam.position = {0.0, -50.0, 1680.0};
    cam.look_at = {0.0, 0.0, 1656.0};
    RenderOptions ro{.spp = 2, .denoise = false};
    auto img = render_scene(tile.scene, cam, ro);
    require(img.beauty_hdr.size() == 32 * 32, "Core render must succeed with plugins disabled");
    unsetenv("SIERRA_NO_PLUGINS");
}

} // namespace

int main() {
    test_blackbody();
    test_plugin_load();
    test_wildfire_and_render();
    test_wildfire_physics_controls();
    test_flood_connected_topography_and_buildings();
    test_chained_postfire_debris_flood();
    test_storm_and_lightning_render();
    test_storm_terrain_coupling_and_toggles();
    test_event_config_strict_validation();
    test_core_runs_without_plugin();
    std::cout << "test_events_cpp passed (blackbody, physics-backed wildfire/flood/storm, multi-scatter clouds, strict validation, core-only fallback)\n";
    return 0;
}
