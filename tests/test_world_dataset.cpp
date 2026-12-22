#include "sierra/dataset.hpp"
#include "sierra/geom_ops.hpp"
#include "../src/core/json.hpp"

#include <set>
#include <chrono>
#include <cstring>
#include <iostream>

using namespace sierra;
namespace fs = std::filesystem;
namespace {

void check(bool condition, const char* what) {
    if (!condition) throw std::runtime_error(what);
}

struct Workspace {
    fs::path path = fs::temp_directory_path() /
                    ("sierra-world-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Workspace() {
        if (!fs::create_directory(path)) throw std::runtime_error("Cannot create test directory");
    }
    ~Workspace() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void world(const fs::path& dir) {
    fs::create_directories(dir / "plants");
    fs::create_directories(dir / "materials");
    std::ofstream(dir / "plants/species_index.json") << R"({
        "schema_version":1,"species":[{"species_id":"salix","growth_habit":"shrub",
        "common_name":"Willow \u2013 riparian","architecture":{"crown_profile":"vase_arching",
        "apical_dominance":0.23,"stems_count_mean":4},"allometry":{"height_typical_m":2}}]})";
    std::ofstream(dir / "materials/materials_index.json") << R"({"schema_version":1,"materials":[
        {"name":"sierra_soil","roughness":0.6},
        {"name":"roof","micro_detail":"ShingleRoof","reflectance":[0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.28,0.2]}
    ]})";
    KnowledgeLibrary knowledge(dir);
    auto s = knowledge.find_species("salix");
    check(s && s->common_name == "Willow – riparian" && s->apical_dominance == .23f &&
              !knowledge.find_species("missing"),
          "Open species lookup and UTF-8");
    MaterialLibrary lib;
    knowledge.register_materials(lib);
    knowledge.register_materials(lib);
    check(lib.size() == mat_id(BuiltinMaterial::BuiltinCount) + 1 &&
              lib.get(mat_id(BuiltinMaterial::SierraSoil)).roughness == .6f &&
              lib.get(lib.find_by_name("roof")).reflectance.nir_850nm() == .28f,
          "Named spectral updates");
    std::ofstream dem(dir / "dem.f32", std::ios::binary), albedo(dir / "albedo.f32", std::ios::binary);
    for (int y = 0; y <= 24; ++y)
        for (int x = 0; x <= 32; ++x) {
            float z = 101 - y * .04f;
            Vec4 c = x < 16 ? Vec4{.21f, .13f, .08f, .16f} : Vec4{.04f, .14f, .06f, .48f};
            dem.write(reinterpret_cast<char*>(&z), sizeof z);
            albedo.write(reinterpret_cast<char*>(&c), sizeof c);
        }
    dem.close();
    albedo.close();
    auto file = dir / "tile.json";
    std::ofstream(file) << R"({
      "tile_id":"test","seed":18446744073709551614,"georef":{"origin_lon":-105.277377111},
      "bounds_xy":{"x_min":-16,"x_max":16,"y_min":-12,"y_max":12},
      "terrain":{"rows":25,"cols":33,"dem_f32":"dem.f32","albedo_rgbnir_f32":"albedo.f32","albedo_blend":1},
      "detail_passes":{"micro_detail":false},"atmosphere":{"preset":"legacy"},
      "buildings":[{"instance_id":1001,"footprint_xy":[[-9,-1],[-9,7],[-5,7],[-5,4],[2,4],[2,-1],[-9,-1]],
        "ground_z":100.5,"roof_type":"gable","roof_azimuth_deg":0,"roof_material":"roof","roof_tint":[1.5,1.1,0.9],
        "eave_height_m":3,"ridge_height_m":5,"has_solar_panels":true,"has_chimney":true}],
      "roads":[{"instance_id":5001,"width_m":3,"points_xy":[[-16,-5],[0,-4],[16,-5]],"has_centerline":true}],
      "waterways":[{"instance_id":6001,"width_m":2,"depth_m":0.5,"points_xy":[[12,-12],[12,12]]}],
      "vegetation":[{"instance_id":70000,"x":6,"y":6,"species_id":"salix","height_m":2,"seed":35},
                    {"instance_id":70001,"x":6,"y":0,"species_id":"salix","height_m":3,"seed":35}]
    })";
    auto tile = compile_tile(file, knowledge);
    check(tile.sensor.profile == SensorProfile::Naip, "Default tile sensor");
    check(tile.seed == UINT64_MAX - 1 && tile.georef.origin_lon == -105.277377111, "FP64 georef and integer seed");
    check(std::abs(tile.elevation({0, 12}) - 101) < .001 && std::abs(tile.elevation({0, -12}) - 100.04) < .001,
          "North-to-south DEM rows");
    check(!tile.passes.micro_detail && tile.scene.assets[3].asset == tile.scene.assets[4].asset,
          "Shared morphology");
    check(tile.instances[2].area_m2 == 67 && tile.instances[2].roof_material == "roof",
          "Concave footprint and material");
    auto roof = tile.scene.assets[2].asset->meshes.front().face_materials.front();
    auto& spectrum = tile.scene.materials.get(roof).reflectance;
    check(length(spectrum.to_linear_srgb() - Vec3(.15f, .11f, .09f)) < .0001f && spectrum.nir_850nm() == .28f,
          "Roof tint affects visible reflectance only");
    auto mass = compile_tile(file, knowledge, DetailPass::Massing);
    auto mats = compile_tile(file, knowledge, DetailPass::Materials);
    auto micro = compile_tile(file, knowledge, DetailPass::MicroDetail);
    auto faces = [](const CompiledTile& t) { return t.scene.assets[2].asset->meshes.front().triangle_count(); };
    check(!mass.scene.terrain.terrain_raster && mats.scene.terrain.terrain_raster &&
              mats.scene.terrain.terrain_raster->albedo_rgbnir.size() == mats.scene.terrain.positions.size() &&
              faces(mass) == faces(mats) && faces(tile) > faces(mats) &&
              micro.scene.materials.get(lib.find_by_name("roof")).micro_detail == MicroDetailType::ShingleRoof,
          "Stage overrides");
    CameraSpec cam;
    cam.position = {0, 0, 150};
    cam.look_at = {0, 0, 100};
    cam.up = {0, 1, 0};
    cam.orthographic = true;
    cam.gsd_meters = .2f;
    cam.width = 160;
    cam.height = 120;
    RenderOptions opts{
        .spp = 3, .max_bounces = 1, .denoise = false, .render_nir = true, .measure_visibility = true};
    auto result = render_scene(tile.scene, cam, opts);
    for (int i : {1, 3, 4, 5, 7, 9, 12})
        check(std::count(result.part_id.begin(), result.part_id.end(), i) > 0, "Missing semantic class");
    check(result.instance_id[32 * 160 + 80] == 0 && result.instance_id[53 * 160 + 80] == 1001,
          "Roof must preserve the reentrant corner");
    check(length(result.albedo[5 * 160 + 4] - Vec3{.21f, .13f, .08f}) < .001f &&
              length(result.albedo[5 * 160 + 126] - Vec3{.04f, .14f, .06f}) < .001f,
          "Aerial albedo");
    check(result.nir_850[5 * 160 + 126] > result.nir_850[5 * 160 + 4], "NIR reflectance transfer");
    check(save_beauty_png(dir / "image.png", result.denoised_hdr, result.width, result.height),
          "Cannot save image");
    export_dataset(dir, "image.png", tile, result, cam, opts);
    auto manifest = json::read(dir / "manifest.json"), coco = json::read(dir / "annotations_coco.json");
    auto& mapped = manifest.items("instances").back();
    check(mapped.at("instance_id").number<int>() == 70001 && mapped.at("mask_id").number<int>() <= 65535 &&
              mapped.at("mask_id").number<int>() > 0 && coco.items("annotations").size() == 5,
          "Dataset instance mapping");
    for (auto name : {"instance_mask.png", "semantic_mask.png", "depth.png"}) {
        std::ifstream png(dir / name, std::ios::binary);
        png.seekg(24);
        check(png.get() == 16 && png.get() == 0, "Expected 16-bit grayscale PNG");
    }
    check(!save_mask_u16_png(dir / "overflow.png", {65536}, 1, 1), "Overflow must be rejected");
    fs::resize_file(dir / "dem.f32", 4);
    try {
        compile_tile(file, knowledge);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("Truncated DEM must be rejected");
}

void terrain_and_sensor(const fs::path& dir, const KnowledgeLibrary& knowledge) {
    float z[4]{1100, 1100, 1100, 1100};
    Vec4 albedo[5][9]{};
    albedo[1][2] = {.8f, .4f, .2f, .8f};
    uint8_t cover[3][5]{{1, 14, 4, 2, 5}, {3, 14, 4, 3, 2}, {5, 2, 1, 14, 4}};
    auto write = [&](const char* name, const auto& data) {
        std::ofstream(dir / name, std::ios::binary).write(reinterpret_cast<const char*>(&data), sizeof data);
    };
    write("dem.f32", z);
    write("color.f32", albedo);
    write("land.u8", cover);
    auto file = dir / "terrain.json";
    std::ofstream(file) << R"({
        "georef":{"datum_elevation_m":1100},"sensor":{"profile":"drone","altitude_m":1234},
        "bounds_xy":{"x_min":10,"x_max":12,"y_min":20,"y_max":21},
        "terrain":{"rows":2,"cols":2,"dem_f32":"dem.f32","albedo_blend":1,
            "albedo_rows":5,"albedo_cols":9,"albedo_rgbnir_f32":"color.f32",
            "landcover_rows":3,"landcover_cols":5,"landcover_u8":"land.u8"}})";
    auto t = compile_tile(file, knowledge, DetailPass::Materials);
    check(t.scene.terrain.triangle_count() == 2 && t.sensor.profile == SensorProfile::Drone &&
              t.sensor_altitude_m == 1234, "Independent texture grids and tile sensor");
    CameraSpec c;
    c.width = c.height = 1;
    c.orthographic = true;
    c.up = {0, 1, 0};
    c.gsd_meters = .0001f;
    RenderOptions options{.spp = 4, .max_bounces = 0, .denoise = false, .render_nir = true, .num_threads = 2};
    auto sample = [&](double x, double y, double altitude = 0) {
        c.sensor_altitude_m = altitude;
        c.position = {x, y, altitude ? altitude : 1110};
        c.look_at = {x, y, 1100};
        return render_scene(t.scene, c, options);
    };
    // The sole nonzero texel contributes one quarter at this cell center.
    auto q = sample(10.625, 20.625);
    auto peak = sample(10.5, 20.75), dark = sample(10.375, 20.5);
    check(length(q.albedo[0] - Vec3(.2f, .1f, .05f)) < .001f &&
              length(peak.albedo[0] - albedo[1][2].xyz()) < .001f &&
              peak.nir_850[0] > dark.nir_850[0] + .1f &&
              std::abs(q.nir_850[0] - lerpf(dark.nir_850[0], peak.nir_850[0], .25f)) < .002f,
          "Bilinear RGB and NIR, independent of DEM triangulation");
    auto paving = sample(10.74, 20.625), pool = sample(10.76, 20.625);
    check(paving.part_id[0] == 14 && pool.part_id[0] == 4 && length(pool.beauty_hdr[0]) < .001f &&
              length(paving.beauty_hdr[0]) > .001f && sample(10.1, 20.99).part_id[0] == 1 &&
              sample(10.1, 20.51).part_id[0] == 3 && sample(10.1, 20.01).part_id[0] == 5 &&
              sample(10.49, 20.01).part_id[0] == 2, "Surveyed class interiors and water interface");
    auto& palette = t.scene.terrain.terrain_raster->materials;
    check(t.scene.materials.get(palette[14]).name == "driveway_concrete" &&
              t.scene.materials.get(palette[4]).mat_class == MaterialClass::Water, "Surface class materials");
    const auto naip = sensor_spec(SensorProfile::Naip), sat = sensor_spec(SensorProfile::Satellite),
               drone = t.sensor;
    auto altitude = [&](auto s) { return sensor_altitude_m(s.profile, t.georef.datum_elevation_m); };
    check(altitude(naip) == 5600 && altitude(sat) == 617000 && altitude(drone) == 1220 &&
              naip.mtf_nyquist == .36f && naip.pansharpen_ratio == 1 && naip.snr_ref == 200 &&
              naip.bit_depth == 12 && naip.atcor_strength == .78f && sat.mtf_nyquist == .14f &&
              sat.pansharpen_ratio == 4 && sat.snr_ref == 140 && sat.bit_depth == 11 &&
              sat.atcor_strength == 1.f && drone.mtf_nyquist == .38f && drone.pansharpen_ratio == 1,
          "Optical and radiometric presets");
    auto path = [&](auto s) { return sample(10.5, 20.75, altitude(s)).path_rgb.z; };
    float airborne = path(naip);
    check(path(drone) < airborne && airborne < path(sat), "Altitude-dependent atmospheric column");
    auto survey = sample(10.625, 20.625, altitude(naip));
    check(save_satellite_rgb_png(dir / "survey.png", apply_satellite_sensor(survey, naip)), "Survey composite");
    export_dataset(dir, "survey.png", t, survey, c, options, &naip);
    auto manifest = json::read(dir / "manifest.json");
    check(manifest.items("categories").at(14).get("name", "") == "terrain.concrete" &&
              manifest.items("categories").at(15).get("name", "") == "life.person" &&
              manifest.items("categories").at(16).get("name", "") == "life.animal" &&
              manifest.at("sensor").get("profile", "") == "naip", "Concrete and sensor metadata");

    RenderResult edge;
    edge.width = 64;
    edge.height = 1;
    for (int x = 0; x < edge.width; ++x) {
        edge.denoised_hdr.emplace_back(x < 32 ? .1f : .4f);
        edge.nir_850.push_back(.3f);
    }
    auto spec = naip;
    spec.bit_depth = 0;
    spec.snr_ref = 0;
    auto sharp = apply_satellite_sensor(edge, spec);
    spec.sharpen_strength = 0;
    auto soft = apply_satellite_sensor(edge, spec);
    check(sharp.rgb[31].x < soft.rgb[31].x && sharp.rgb[32].x > soft.rgb[32].x &&
              std::abs(sharp.rgb[0].x - .1f) < 1e-5f && std::abs(sharp.nir_850[32] - .3f) < 1e-5f,
          "Airborne sharpening preserves constant bands");
    const auto& lawn = t.scene.materials.get(palette[3]);
    for (float wet : {0.f, 1.f}) {
        auto mat = evaluate_surface_material(lawn, {10, 21, 1100}, {}, {0,0,1}, {0,0,1}, {1,0,0},
                                             {}, {}, {.moisture = wet});
        check(mat.roughness >= .92f && mat.roughness <= .97f && mat.coat_weight == 0 && mat.ior < 1.2f,
              "Opaque turf stays matte even in saturated soil");
    }
    for (auto& row : cover)
        for (int x = 0; x < 5; ++x) row[x] = x < 2 ? 1 : 3;
    write("land.u8", cover);
    auto verge = compile_tile(file, knowledge, DetailPass::Materials);
    c.position = {10.75,20.5,1110};
    c.look_at = {10.75,20.5,1100};
    c.sensor_altitude_m = 0;
    c.width = c.height = 96;
    c.gsd_meters = .01f;
    auto transition = render_scene(verge.scene, c, options);
    int first = c.width, last = 0;
    for (int y = 0; y < c.height; ++y) {
        auto row = transition.part_id.begin() + y * c.width;
        int edge = int(std::find(row, row + c.width, 3) - row);
        first = std::min(first, edge);
        last = std::max(last, edge);
    }
    check(first > 15 && last < 81 && last - first > 6, "Irregular soil to turf boundary within one raster cell");
    fs::resize_file(dir / "land.u8", sizeof cover - 1);
    try {
        compile_tile(file, knowledge);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("Truncated landcover must be rejected");
}

void sensor_edges() {
    RenderResult raw;
    raw.width = 60;
    raw.height = 1;
    raw.pixel_integrated = true;
    raw.path_rgb = {.01f, .02f, .04f};
    raw.path_nir = .005f;
    raw.rgb_to_reflectance = {.8f, 1.f, 1.2f};
    raw.nir_to_reflectance = .9f;
    // A 600 m transect sampled at 10 m. Include a partial cloud pixel
    // on the swath boundary, deep water and an unresolved hot emitter.
    for (int x = 0; x < raw.width; ++x) {
        Vec3 color = x < 15 ? Vec3(.76f) : Vec3{.016f, .052f, .065f};
        float nir = x < 15 ? .71f : .009f;
        if (x == 0) color = Vec3(.4f);
        if (x == 42) { color = {8, 1, .065f}; nir = 4; }
        raw.denoised_hdr.push_back(color + raw.path_rgb);
        raw.nir_850.push_back(nir + raw.path_nir);
    }
    for (float ratio : {1.f, 4.f}) {
        auto spec = sensor_spec(SensorProfile::Satellite);
        spec.bit_depth = 0;
        spec.snr_ref = 0;
        spec.pansharpen_ratio = ratio;
        auto result = apply_satellite_sensor(raw, spec);
        Vec3 error;
        float nir_error = 0;
        for (int x = 0; x < raw.width; ++x) {
            error += result.rgb[x] - raw.denoised_hdr[x] * raw.rgb_to_reflectance;
            nir_error += result.nir_850[x] - raw.nir_850[x] * raw.nir_to_reflectance;
            if (x > 25) {
                auto water = raw.denoised_hdr[25] * raw.rgb_to_reflectance;
                check(result.rgb[x].x >= water.x - 1e-6f && result.rgb[x].y >= water.y - 1e-6f &&
                      std::abs(result.rgb[x].z - water.z) < 1e-6f &&
                      result.nir_850[x] >= raw.nir_850[25] * raw.nir_to_reflectance - 1e-6f,
                      "No dark halo or false blue signal around a hot pixel");
            }
            if (x > 8 && x < 24)
                check(result.rgb[x].x <= result.rgb[x-1].x + 1e-6f &&
                      result.nir_850[x] <= result.nir_850[x-1] + 1e-6f, "Monotone cloud to water edge");
        }
        check(length(error) < 2e-5f && std::abs(nir_error) < 2e-5f, "Satellite per-band flux conservation");
    }
    // A 12 cm stripe occupies 40% of a native 30 cm pixel.
    raw.denoised_hdr.assign(raw.width, Vec3(.06f));
    raw.denoised_hdr[30] = Vec3(lerpf(.06f, .66f, .4f));
    raw.nir_850.assign(raw.width, .08f);
    raw.rgb_to_reflectance = Vec3(1);
    raw.path_rgb = {};
    auto naip = sensor_spec(SensorProfile::Naip);
    naip.bit_depth = 0;
    naip.snr_ref = 0;
    for (bool measured : {false, true}) {
        if (measured) naip.set_line_spread({.94f,.1f,-.07f,0,0});
        auto stripe = apply_satellite_sensor(raw, naip);
        check(stripe.rgb[30].x > .25f && stripe.rgb[30].x <= .30001f, "Resolve a subpixel paint stripe");
        for (int i = 0; i < raw.width; ++i)
            check(stripe.rgb[i].x >= .05999f && std::abs(stripe.nir_850[i] - .072f) < 1e-6f,
                  "NAIP sharpening respects the local floor and a constant NIR band");
    }
}

void streets_and_crowns(const fs::path& dir, const KnowledgeLibrary& knowledge) {
    float z[4]{};
    std::ofstream(dir / "flat.f32", std::ios::binary).write(reinterpret_cast<const char*>(z), sizeof z);
    auto file = dir / "street.json";
    std::ofstream(file) << R"({
        "bounds_xy":{"x_min":-12,"x_max":12,"y_min":-6,"y_max":6},
        "terrain":{"rows":2,"cols":2,"dem_f32":"flat.f32"},
        "roads":[{"instance_id":1,"points_xy":[[-12,-4],[12,-4]],"road_class":"residential",
                  "width_m":2,"road_tint":[1.3,1.2,1.1],"road_nir_scale":1.5},
                 {"instance_id":2,"points_xy":[[-12,-2],[12,-2]],"road_class":"footway",
                  "width_m":0.5,"material":"driveway_concrete"}],
        "vegetation":[{"instance_id":3,"x":-9,"y":2,"species_id":"acer_rubrum","height_m":10,"crown_radius_m":2.4,"seed":1},
                      {"instance_id":4,"x":-3,"y":2,"species_id":"pinus_ponderosa","height_m":12,"crown_radius_m":2.4},
                      {"instance_id":5,"x":3,"y":2,"species_id":"acer_rubrum","height_m":1.7,"crown_radius_m":1.2,"seed":1},
                      {"instance_id":6,"x":9,"y":2,"species_id":"acer_rubrum","height_m":10,"crown_radius_m":2.4,
                       "seed":1,"tint":[1.2,0.8,0.6]}],
        "poles":[{"instance_id":7,"x":-11,"y":-5,"height_m":11,"cables":3,"arm_azimuth_deg":90},
                 {"instance_id":8,"x":11,"y":-5,"height_m":11,"cables":3,"arm_azimuth_deg":-90}],
        "power_lines":[{"instance_id":9,"poles":[7,8],"sag_m":0.75}]})";
    auto t = compile_tile(file, knowledge);
    auto& a = t.scene.assets;
    check(a[5].asset == a[8].asset && a[5].asset != a[7].asset && t.instances[7].kind == "shrub",
          "Shared tree prototype and distinct short growth form");
    CameraSpec c;
    c.position = {0, 0, 50};
    c.look_at = {};
    c.up = {0, 1, 0};
    c.orthographic = true;
    c.gsd_meters = .05f;
    c.width = 480;
    c.height = 240;
    auto image = render_scene(t.scene, c, {.spp = 1, .max_bounces = 0, .denoise = false});
    Vec3 sum[4]{};
    const int spacing = std::lround(.30f / c.gsd_meters);
    for (int k = 2; k <= 5; ++k) {
        auto& meta = t.instances[k + 3];
        int core = 0, covered = 0, total = 0, lobes = 0;
        float top = 0;
        for (int y = 0; y < c.height; ++y)
            for (int x = 0; x < c.width; ++x) {
                auto i = y * c.width + x;
                float dx = (x + .5f) * c.gsd_meters - (3 + (k - 2) * 6);
                float dy = (y + .5f) * c.gsd_meters - 4;
                bool inner = std::hypot(dx, dy) < .8f * meta.crown_radius_m;
                core += inner;
                if (image.instance_id[i] != meta.instance_id || image.part_id[i] != (k == 4 ? 12u : 11u)) continue;
                ++total;
                sum[k - 2] += image.albedo[i];
                covered += inner;
                // Two returns one aerial pixel apart can see entirely
                // different branches, even well within the drip line.
                int j = i + spacing;
                if (inner && x + spacing < c.width && image.instance_id[j] == meta.instance_id &&
                    image.part_id[j] == 11 && std::abs(image.depth[i] - image.depth[j]) > .15f * meta.height_m)
                    ++lobes;
                top = std::max(top, image.depth.back() - image.depth[i]);
            }
        float area = total * c.gsd_meters * c.gsd_meters;
        if (k != 4) check(lobes > .045f * core, "Depth gaps between neighbouring branch clusters");
        check(covered > .90f * core && area > .72f * meta.area_m2 && area < 1.25f * meta.area_m2,
              "Crown opacity and projected footprint");
        check(top > .92f * meta.height_m && top <= meta.height_m + .01f, "Foliage reaches the measured height");
    }
    auto pixel = [&](float y) { return int((6 - y) / c.gsd_meters) * c.width + c.width / 2; };
    check(image.part_id[pixel(-2)] == 14 && !image.instance_id[pixel(-2.4f)] &&
              image.part_id[pixel(-2.9f)] == 14 && image.part_id[pixel(-4)] == 5 &&
              !image.instance_id[pixel(-2.7f)] && std::abs(image.depth.back() - image.depth[pixel(-4)] - .025f) < .001f,
          "Concrete curb width, pavement offset and shoulder-free footway");
    auto& road = a[0].asset->meshes.front();
    auto& lib = t.scene.materials;
    auto base = lib.get(lib.find_by_name("asphalt_weathered")).reflectance.to_linear_srgb();
    auto observed = lib.get(road.face_materials.front()).reflectance.to_linear_srgb();
    check(length(observed - base * Vec3(1.3f, 1.2f, 1.1f)) < .0001f, "Per-road tint");
    check(std::abs(lib.get(road.face_materials.front()).reflectance.nir_850nm() -
                   1.5f * lib.get(lib.find_by_name("asphalt_weathered")).reflectance.nir_850nm()) < .0001f,
          "An independent NIR measurement changes only the infrared tail");
    check(length(sum[3] / sum[0] - Vec3(1.2f, .8f, .6f)) < .05f, "Independent plant tints");

    // Look horizontally through the crown cores and along the shrub base.
    c.position = {0, -30, 6};
    c.look_at = {0, 0, 6};
    c.up = {0, 0, 1};
    auto side = render_scene(t.scene, c, {.spp = 1, .max_bounces = 0, .denoise = false});
    auto fill = [&](uint32_t id, float x, float radius, float bottom, float top) {
        int hits = 0, samples = 0;
        for (int y = 0; y < c.height; ++y)
            for (int i = 0; i < c.width; ++i) {
                float z = 12 - (y + .5f) * c.gsd_meters;
                if (z < bottom || z > top || std::abs((i + .5f) * c.gsd_meters - 12 - x) > radius) continue;
                ++samples;
                hits += side.instance_id[y * c.width + i] == id;
            }
        return float(hits) / samples;
    };
    check(fill(3, -9, 1.4f, 7, 9) > .85f && fill(4, -3, .9f, 6, 9) > .8f &&
              fill(5, 3, .7f, 0, 1) > .85f, "Side opacity and grounded shrubs");
    check(a[2].asset == a[3].asset, "Shared utility hardware");
    c.position = {0, -10, 10.25};
    c.look_at = {0, -5, 10.25};
    c.width = c.height = 1;
    c.orthographic = false;
    c.vfov_deg = .01f;
    auto span = render_scene(t.scene, c, {.spp = 2, .max_bounces = 0, .denoise = false});
    check(span.instance_id[0] == 9 && span.part_id[0] == 13 && std::abs(span.depth[0] - 4.142f) < .002f,
          "Sag at midspan and conductor order across opposing crossarms");
}

void young_and_leaning_plants(const fs::path& dir, const KnowledgeLibrary& knowledge) {
    float z[4]{};
    std::ofstream(dir / "nursery.f32", std::ios::binary).write(reinterpret_cast<const char*>(z), sizeof z);
    auto compile = [&](const std::string& plants) {
        std::ofstream(dir / "nursery.json") << R"({"bounds_xy":{"x_min":-20,"x_max":20,"y_min":-20,"y_max":20},
            "terrain":{"rows":2,"cols":2,"dem_f32":"nursery.f32"},"vegetation":[)" << plants << "]}";
        return compile_tile(dir / "nursery.json", knowledge);
    };
    auto plant = [](int id, const std::string& species, const std::string& fields) {
        return R"({"instance_id":)" + std::to_string(id) + R"(,"x":0,"y":0,"species_id":")" + species + "\"," + fields + "}";
    };
    auto t = compile(plant(1, "acer_rubrum", R"("height_m":2.2,"crown_radius_m":0.6)") + "," +
                     plant(2, "acer_rubrum", R"("height_m":2.2,"crown_radius_m":0.6,"form":"sapling")") + "," +
                     plant(3, "abies_concolor", R"("height_m":4,"crown_radius_m":0.9,"form":"sapling")") + "," +
                     plant(4, "pinus_ponderosa", R"("height_m":15,"crown_radius_m":2.5,"seed":9)") + "," +
                     plant(5, "pinus_ponderosa", R"("height_m":15,"crown_radius_m":2.5,"seed":9,"lean_deg":12,"lean_azimuth_deg":90)"));
    auto& a = t.scene.assets;
    check(t.instances[0].kind == "shrub" && t.instances[1].kind == "tree" && a[0].asset != a[1].asset,
          "A sapling is a young tree and not a bush");
    for (int i : {1, 2}) {
        // A slim stem under a crown that starts near the ground.
        float girth = 0, foliage = INFINITY;
        const auto& model = *a[i].asset;
        float height = model.bounds.max.z;
        for (auto& node : model.skeletons.front().nodes)
            if (node.pos.z > .05f * height) girth = std::max(girth, node.radius);
        for (auto& group : model.instances)
            for (auto& xf : group.transforms) foliage = std::min(foliage, xf.transform_point({}).z);
        check(girth > 0 && girth < .02f * height && foliage < .45f * height, "Sapling proportions");
    }
    check(a[3].asset == a[4].asset, "Leaning trees share the model of upright ones");
    auto top = [&](int i) { return a[i].world_transform.relative_to({}).transform_point({0, 0, a[i].asset->bounds.max.z}); };
    Vec3 plumb = top(3), bent = top(4);
    check(std::abs(bent.z - plumb.z) < .001f && std::abs(bent.x - plumb.x) < .001f &&
              std::abs(bent.y - plumb.y - 15 * std::tan(deg_to_rad(12.f))) < .01f, "Lean toward its azimuth at the measured height");

    auto rejects = [&](const std::string& species, const std::string& fields) {
        try {
            compile(plant(1, species, fields));
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("Accepted a plant with " + fields);
    };
    rejects("acer_rubrum", R"("height_m":10,"lean_deg":5)");
    rejects("acer_rubrum", R"("height_m":10,"lean_deg":60,"lean_azimuth_deg":0)");
    rejects("acer_rubrum", R"("height_m":10,"form":"sapling")");
    rejects("acer_rubrum", R"("height_m":3,"form":"ancient")");
    rejects("artemisia_tridentata", R"("height_m":1,"form":"sapling")");
}

void streetscape(const fs::path& dir, const KnowledgeLibrary& knowledge) {
    float z[4]{};
    unsigned char cover[4]{3, 3, 3, 3};
    std::ofstream(dir / "grade.f32", std::ios::binary).write(reinterpret_cast<const char*>(z), sizeof z);
    std::ofstream(dir / "lawn.u8", std::ios::binary).write(reinterpret_cast<const char*>(cover), sizeof cover);
    auto file = dir / "avenue.json";
    std::ofstream(file) << R"({
        "bounds_xy":{"x_min":-12,"x_max":12,"y_min":-10,"y_max":10},
        "terrain":{"rows":2,"cols":2,"dem_f32":"grade.f32","landcover_u8":"lawn.u8"},
        "roads":[{"instance_id":1,"road_class":"residential","width_m":7,
                  "points_xy":[[-12,0],[12,0]],"aprons":[[[0,9],[0,3.5]]]}],
        "props":[{"instance_id":2,"plugin":"suburban_vehicle","x":-6,"y":2},
                 {"instance_id":3,"plugin":"suburban_vehicle","x":6,"y":2}]})";
    auto tile = compile_tile(file, knowledge);
    const auto& a = tile.scene.assets;
    check(a.size() == 3 && a[1].asset == a[2].asset && a[2].state.instance_id == 3,
          "Repeated curbside vehicles share geometry and retain individual IDs");
    check(tile.instances[1].kind == "vehicle" && tile.instances[1].height_m > 1, "Vehicle metadata");
    auto mass = compile_tile(file, knowledge, DetailPass::Massing);
    check(mass.scene.assets.size() == 1 && mass.scene.terrain_instances.empty(), "Street detail pass gating");
    CameraSpec c;
    c.position = {0, 0, 30};
    c.look_at = {};
    c.up = {0,1,0};
    c.orthographic = true;
    c.gsd_meters = .04f;
    c.width = 600;
    c.height = 500;
    auto image = render_scene(tile.scene, c, {.spp = 1, .max_bounces = 0, .denoise = false});
    auto sample = [&](float x, float y) { return int((10-y)*25)*600 + int((x+12)*25); };
    check(image.part_id[sample(4,3.66f)] == 14 && image.part_id[sample(4,5.5f)] == 14,
          "Raised curb and sidewalk surfaces");
    check(image.depth[sample(0,3.66f)] > image.depth[sample(4,3.66f)] + .065f, "Driveway cuts the curb");
    check(image.part_id[sample(0,0)] == 5, "Roadway stays clear of ground cover");
    const auto& pavement = tile.scene.materials.get(a[0].asset->meshes.front().face_materials.front());
    float light = luminance(pavement.reflectance.to_linear_srgb());
    check(light >= .048f && light <= .072f, "Unmeasured residential asphalt reflectance");
    for (int id : {2,3})
        check(std::count(image.instance_id.begin(), image.instance_id.end(), id) > 1000,
              "Both vehicle instances are rendered");

    Vec4 pavement_grid[4];
    for (auto& texel : pavement_grid) texel = {.13f,.13f,.13f,.15f};
    std::ofstream(dir / "paving.f32", std::ios::binary).write(
        reinterpret_cast<const char*>(pavement_grid), sizeof pavement_grid);
    std::ofstream(file) << R"({
        "bounds_xy":{"x_min":-12,"x_max":12,"y_min":-10,"y_max":10},
        "terrain":{"rows":2,"cols":2,"dem_f32":"grade.f32","albedo_rgbnir_f32":"paving.f32"},
        "roads":[{"instance_id":1,"road_class":"secondary","width_m":10,
                  "points_xy":[[-12,0],[0,0],[12,0]],"has_centerline":true},
                 {"instance_id":2,"road_class":"residential","width_m":7,
                  "points_xy":[[0,0],[0,10]]}],
        "vegetation":[{"instance_id":3,"x":-8,"y":-4,"height_m":10,"crown_radius_m":2,
                       "species_id":"acer_rubrum"}]})";
    auto junction = compile_tile(file, knowledge);
    const auto& tree = junction.scene.assets.back();
    auto stem = tree.world_transform.relative_to({});
    auto foot = stem.transform_point({});
    auto tip = stem.transform_point({0, 0, tree.asset->bounds.max.z});
    check(tree.state.instance_id == 3 && foot.y < -5.3f && foot.y > -6.48f && tip.y > foot.y,
          "An overhanging tree roots between the curb and walk and leans toward its measured crown");
    auto view = render_scene(junction.scene, c, {.spp = 1, .max_bounces = 0, .denoise = false});
    auto light_at = [&](float x, float y) { return luminance(view.albedo[sample(x,y)]); };
    for (float sign : {-1.f, 1.f}) {
        auto yellow = view.albedo[sample(7, sign*.12f)];
        check(yellow.x > .38f && yellow.y > .22f && yellow.z < .1f && light_at(7, sign*3.45f) > .42f,
              "Paired yellow and white bike-lane stripes retain their own reflectance over measured pavement");
        check(light_at(7, sign*.24f) < .23f && light_at(7, sign*3.65f) < .23f &&
              view.part_id[sample(7, sign*5.16f)] == 14, "Narrow stripes and concrete curbs");
    }
    check(light_at(7,0) < .23f && light_at(0,.12f) < .23f && light_at(0,8) < .23f,
          "Dark centre gap, open junction and unmarked residential road");
    check(light_at(-1.6f,6.5f) > .42f && light_at(1.6f,6.5f) < .23f,
          "Stop bar only on the approach lane");
}

void occlusion() {
    RenderScene scene;
    AssetGeometry base, cover;
    base.meshes.push_back(geom_ops::make_box({2, 2, .1f}, 0, 6));
    cover.meshes.push_back(geom_ops::make_box({1, 2, .1f}, 0, 7));
    scene.assets = {{&base, {}, {.instance_id = 1}},
                    {&cover, Mat4d::translation({-1, 0, 1}), {.instance_id = 2}},
                    {&base, Mat4d::translation({0, 0, -1}), {.instance_id = 3}}};
    CameraSpec cam;
    cam.position = {0, 0, 10};
    cam.look_at = {0, 0, 0};
    cam.up = {0, 1, 0};
    cam.orthographic = true;
    cam.gsd_meters = .25f;
    cam.width = cam.height = 24;
    RenderOptions opts{.spp = 5, .max_bounces = 0, .denoise = false, .measure_visibility = true};
    auto image = render_scene(scene, cam, opts);
    auto a = extract_dataset_annotations(image, {{1}, {2}, {3}});
    check(a.size() == 3 && a[0].bbox == std::array<int, 4>{12, 4, 8, 16} && a[0].visible_pixels == 128 &&
              a[0].occlusion == .5 && a[1].visibility == 1 && a[2].visibility == 0,
          "Exact silhouette visibility");
    for (size_t i = 0; i < image.depth.size(); ++i)
        check((image.instance_id[i] == 0 && !image.part_id[i] && !image.depth[i]) ||
                  (image.instance_id[i] == 1 && image.part_id[i] == 6 && std::abs(image.depth[i] - 2) < 1e-5f) ||
                  (image.instance_id[i] == 2 && image.part_id[i] == 7 && std::abs(image.depth[i] - 1) < 1e-5f),
              "Mismatched first hit");
}

void parametric_props(const fs::path& dir, const KnowledgeLibrary& knowledge) {
    constexpr int side = 81; // half-metre posts on a 15 degree slope with a ripple
    std::ofstream dem(dir / "slope.f32", std::ios::binary);
    auto natural = [](float x, float y) { return 50 + .27f * x + .15f * std::sin(y); };
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            float z = natural(x * .5f - 20, 20 - y * .5f);
            dem.write(reinterpret_cast<char*>(&z), sizeof z);
        }
    dem.close();
    auto file = dir / "props.json";
    auto compile = [&](const std::string& props) {
        std::ofstream(file) << R"({"bounds_xy":{"x_min":-20,"x_max":20,"y_min":-20,"y_max":20},
            "terrain":{"rows":81,"cols":81,"dem_f32":"slope.f32"},"detail_passes":{"micro_detail":false},
            "props":[)" << props << "]}";
        return compile_tile(file, knowledge);
    };
    auto fails = [&](const std::string& props) {
        try {
            compile(props);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    auto tile = compile(R"(
        {"instance_id":1,"plugin":"suburban_vehicle","x":-12,"y":0,"variant":2},
        {"instance_id":2,"plugin":"suburban_vehicle","x":-6,"y":0,"variant":2,"params":{"paint_preset":"slate_blue","style":"pickup"}},
        {"instance_id":3,"plugin":"suburban_vehicle","x":0,"y":0,"variant":2,"params":{"style":"van"}},
        {"instance_id":4,"plugin":"suburban_vehicle","x":6,"y":0,"variant":2,"seed":18446744073709551615,"params":{"style":"van","parking_pad":true}},
        {"instance_id":5,"plugin":"suburban_vehicle","x":12,"y":0,"seed":18446744073709551615,"variant":2,
         "params":{"parking_pad":1,"style":"van"}},
        {"instance_id":6,"plugin":"suburban_vehicle","x":12,"y":8,"variant":2,"env":{"snow_depth":0.6,"wind_damage":0.2}},
        {"instance_id":7,"plugin":"suburban_vehicle","x":0,"y":8,"variant":2,"env":{"weathering":0.55}})");
    const auto& a = tile.scene.assets;
    check(a[0].asset == a[1].asset && a[0].asset == a[6].asset, "Parameters equal to the defaults reuse the default model");
    check(a[3].asset == a[4].asset && a[2].asset != a[3].asset, "Matching parameters and seeds share one model");
    check(a[0].asset != a[2].asset && a[0].asset != a[5].asset && tile.prototypes.size() == 4,
          "Different parameters or environment build separate models");
    check(tile.instances[2].height_m > tile.instances[0].height_m && a[0].state.part_override == 13,
          "Parameters override the vehicle preset");
    for (auto bad : {R"("params":{"style":["van"]})", R"("env":{"snow":1})", R"("env":{"moisture":2})", R"("seed":-1)"})
        check(fails(R"({"instance_id":1,"plugin":"suburban_vehicle","x":0,"y":0,)" + std::string(bad) + "}"),
              "Malformed prop fields are rejected");

    auto placed = compile(R"(
        {"instance_id":1,"plugin":"suburban_vehicle","x":-3,"y":-10,"yaw_deg":30,"z_offset_m":0.1},
        {"instance_id":2,"plugin":"suburban_vehicle","x":-3,"y":-10,"yaw_deg":30,"z_offset_m":0.1,"align_to_slope":false},
        {"instance_id":3,"plugin":"suburban_vehicle","x":4,"y":3,"yaw_deg":30,"z_offset_m":0,"grade_pad":true},
        {"instance_id":4,"plugin":"suburban_vehicle","x":-13,"y":8,"z_offset_m":0,"pad_radius_m":3})");
    auto frame = [&](int i) { return placed.scene.assets[i].world_transform.relative_to({}); };
    float ground = natural(-3, -10);
    check(frame(0).transform_vector({0, 0, 1}).z < .98f, "Props follow the slope by default");
    check(length(frame(1).transform_vector({0, 0, 1}) - Vec3{0, 0, 1}) < 1e-5f &&
              length(frame(1).transform_vector({1, 0, 0}) - Vec3{std::cos(kPi / 6), .5f, 0}) < 1e-5f &&
              std::abs(frame(1).transform_point({}).z - ground - .1f) < .01f,
          "A plumb prop keeps only its yaw and lift");
    auto pad = frame(2);
    auto bounds = placed.scene.assets[2].asset->bounds;
    float level = natural(4, 3);
    check(length(pad.transform_vector({0, 0, 1}) - Vec3{0, 0, 1}) < 1e-4f, "A graded prop stands level");
    for (int i = 0; i <= 20; ++i)
        for (int j = 0; j <= 20; ++j) {
            auto p = pad.transform_point({lerpf(bounds.min.x, bounds.max.x, i / 20.f), lerpf(bounds.min.y, bounds.max.y, j / 20.f), 0});
            check(std::abs(placed.elevation({p.x, p.y}) - level) < .005f, "The pad is flat under the whole footprint");
            float r = 3 * i / 20.f, turn = kTwoPi * j / 20;
            check(std::abs(placed.elevation({-13 + r * std::cos(turn), 8 + r * std::sin(turn)}) - natural(-13, 8)) < .005f,
                  "The pad radius is flat");
        }
    auto& terrain = placed.scene.terrain.positions;
    float steepest = 0;
    for (int y = 0; y + 1 < side; ++y)
        for (int x = 0; x + 1 < side; ++x) {
            auto p = terrain[y * side + x];
            steepest = std::max({steepest, std::abs(terrain[y * side + x + 1].z - p.z), std::abs(terrain[(y + 1) * side + x].z - p.z)});
            if (length(Vec2{p.x + 3, p.y + 10}) < 1.5f) check(std::abs(p.z - natural(p.x, p.y)) < 1e-4f, "Distant ground is untouched");
        }
    check(steepest < .47f, "Pads blend into the slope without a step");

    // The scene draws the ground, so a model brings its own only on request.
    auto grounds = compile(R"(
        {"instance_id":1,"plugin":"weathered_brick_house","x":0,"y":0,"preserve_parts":true},
        {"instance_id":2,"plugin":"weathered_brick_house","x":0,"y":0,"preserve_parts":true,"own_ground":true},
        {"instance_id":3,"plugin":"suburban_vehicle","x":9,"y":9,"z_offset_m":0,"align_to_slope":false},
        {"instance_id":4,"plugin":"suburban_vehicle","x":9,"y":9,"z_offset_m":0,"align_to_slope":false,"seat":{"sink_m":0.2,"collar":0.5}})");
    auto placement = [&](int i) { return grounds.scene.assets[i]; };
    auto faces_of = [](const AssetGeometry& a) {
        size_t n = 0;
        for (auto& m : a.meshes) n += m.triangle_count();
        return n;
    };
    check(placement(0).asset != placement(1).asset && faces_of(*placement(0).asset) < faces_of(*placement(1).asset),
          "Carried ground is stripped unless it is asked for");
    auto z = [&](int i) { return placement(i).world_transform.relative_to({}).transform_point({}).z; };
    check(std::abs(z(2) - z(3) - .2f) < 1e-3f, "A seated prop sinks into its bed");
    auto grove = compile(R"({"instance_id":1,"plugin":"eastern_white_pine","x":0,"y":0,"align_to_slope":false})");
    size_t seedlings = 0;
    for (auto& placed : grove.scene.assets) {
        if (placed.asset->category != "vegetation.companion") continue;
        Vec3 foot = placed.world_transform.relative_to({}).transform_point({});
        ++seedlings;
        check(std::abs(foot.z - grove.elevation({foot.x, foot.y})) < .05f, "Seedlings around a tree stand on the terrain");
    }
    check(seedlings > 5, "The seedlings of a tree are kept");

    auto parts = compile(R"(
        {"instance_id":1,"plugin":"commercial_modular","x":-10,"y":0},
        {"instance_id":2,"plugin":"commercial_modular","x":10,"y":0,"preserve_parts":true},
        {"instance_id":3,"plugin":"commercial_modular","x":0,"y":0,"params":{"width":24,"stories":3,"solar":true},"preserve_parts":true})");
    const auto& r = parts.scene.assets;
    check(r[0].state.part_override == 13 && r[1].state.part_override == 0 && r[0].asset != r[1].asset, "Semantic parts are opt-in");
    check(parts.instances[2].area_m2 > parts.instances[1].area_m2 + 10 &&
              parts.instances[2].height_m > parts.instances[1].height_m + .5f, "Dimensions reach the generator");
    std::vector<int> faces(semantic_classes.size());
    for (auto& m : r[1].asset->meshes)
        for (size_t i = 0; i < m.triangle_count(); ++i) ++faces.at(m.face_parts.empty() ? m.default_part : m.face_parts[i]);
    check(faces[6] > 100 && faces[7] > 100 && faces[8] > 0 && faces[0] == 0, "Preserved parts use the tile classes");

    auto life = compile(R"(
        {"instance_id":1,"plugin":"life_pedestrian_walker","x":-4,"y":0},
        {"instance_id":2,"plugin":"life_village_dog","x":4,"y":0,"preserve_parts":true})");
    check(life.scene.assets.at(0).state.part_override == 15 && life.scene.assets.at(1).state.part_override == 16,
          "People and animals keep their dataset classes with either part policy");
}
void ground_layer(const fs::path& dir, const KnowledgeLibrary& knowledge) {
    constexpr int side = 41;
    std::vector<float> dem(side * side, 100.f), mask(25, 1.f);
    std::vector<uint8_t> cover(side * side, 1);
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side / 2; ++x) cover[y * side + x] = 3;
    auto write = [&](const char* name, const auto& data) {
        std::ofstream(dir / name, std::ios::binary)
            .write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof data[0]);
    };
    write("plain.f32", dem);
    write("plain.u8", cover);
    write("full.f32", mask);
    mask.assign(25, 0.f);
    write("clear.f32", mask);
    mask[7] = NAN;
    write("nan.f32", mask);
    auto file = dir / "ground.json";
    const std::string bounds = R"({"bounds_xy":{"x_min":-20,"x_max":20,"y_min":-20,"y_max":20},)";
    const std::string mapped = R"("terrain":{"rows":41,"cols":41,"dem_f32":"plain.f32","landcover_u8":"plain.u8"})";
    const std::string bare = R"("terrain":{"rows":41,"cols":41,"dem_f32":"plain.f32","default_ground_material":"sierra_soil"})";
    const std::string trees = R"(,"vegetation":[
        {"instance_id":20,"x":9,"y":3,"species_id":"pinus_ponderosa","height_m":12,"crown_radius_m":3},
        {"instance_id":21,"x":9,"y":-3,"species_id":"pinus_ponderosa","height_m":14,"crown_radius_m":3},
        {"instance_id":22,"x":-12,"y":7,"species_id":"acer_rubrum","height_m":10,"crown_radius_m":3}])";
    const std::string site = trees + R"(,
        "roads":[{"instance_id":1,"road_class":"service","material":"gravel_road","width_m":4,"points_xy":[[-20,-10],[20,-10]]},
                 {"instance_id":2,"road_class":"service","material":"sierra_soil","width_m":3,"points_xy":[[14,-10],[14,20]]},
                 {"instance_id":3,"road_class":"service","width_m":3,"points_xy":[[-16,-7],[-16,8]]},
                 {"instance_id":4,"road_class":"path","material":"sierra_soil","width_m":1.4,"points_xy":[[-14,-15],[10,-15]]}],
        "waterways":[{"instance_id":5,"width_m":2,"depth_m":0.6,"points_xy":[[20,12],[-20,12]]}],
        "buildings":[{"instance_id":6,"footprint_xy":[[-8,-4],[4,-4],[4,0],[-2,0],[-2,4],[-8,4]],"ground_z":100}],
        "props":[{"instance_id":7,"plugin":"commercial_modular","x":-4,"y":-17,"scale":0.35}])";
    auto compile = [&](const std::string& body, std::optional<DetailPass> pass = std::nullopt) {
        std::ofstream(file) << bounds << body << "}";
        return compile_tile(file, knowledge, pass);
    };
    struct Laid {
        std::string family;
        Vec3 p, along;
        InstanceState state;
    };
    auto laid = [](const CompiledTile& t) {
        std::vector<Laid> all;
        for (auto& group : t.scene.terrain_instances)
            for (size_t i = 0; i < group.count(); ++i)
                all.push_back({t.scene.terrain_prototypes.at(group.prototype_index).name,
                               group.transforms[i].transform_point({}), group.transforms[i].transform_vector({1, 0, 0}),
                               group.states[i]});
        return all;
    };
    auto count = [&](const CompiledTile& t, std::string_view family) {
        auto all = laid(t);
        return std::count_if(all.begin(), all.end(), [&](auto& a) { return a.family == family; });
    };
    auto biome = [](const CompiledTile& t) {
        for (size_t i = 0; i < t.scene.materials.size(); ++i)
            if (auto& name = t.scene.materials.get(i).name; name.starts_with("ground/"))
                return name.substr(7, name.find('/', 7) - 7);
        return std::string();
    };

    auto t = compile(mapped + site);
    auto all = laid(t);
    check(biome(t) == "montane_conifer", "Conifers decide the biome");
    for (auto family : {"ground_soil_clods", "ground_gravel_carpet", "ground_conifer_duff", "ground_turf_fine",
                        "ground_river_cobble", "ground_riparian_sedge"})
        check(count(t, family) > 0, family);
    int carriageway = 0, culvert = 0, planted = 0;
    AABB unit_box = t.scene.assets.back().asset->bounds;
    for (auto& a : all) {
        float x = a.p.x, y = a.p.y;
        bool inside = x > -8 && x < 4 && y > -4 && y < 4 && (x < -2 || y < 0);
        check(!inside, "Building interiors stay clear");
        check(std::abs(x + 4) > .3f * unit_box.extent().x * .35f || std::abs(y + 17) > .3f * unit_box.extent().y * .35f,
              "Structural props stay clear");
        check(!(std::abs(x + 16) < 1.5f && y > -7 && y < 8), "Paved roads stay clear");
        bool lane = std::abs(y + 10) < 1.9f, crossing = std::abs(x - 14) < 1.6f;
        check(crossing || std::abs(y - 12) > .9f, "Open water stays clear");
        if (a.state.instance_id) {
            check(a.state.part_override == 5 && std::abs(a.p.z - 100.018f) < .001f, "Aggregate rests on the road mesh");
            ++carriageway;
            culvert += a.state.instance_id == 2 && std::abs(y - 12) < 2;
        }
        if (lane && !crossing && a.family == "ground_gravel_carpet") check(a.state.instance_id == 1, "Aggregate belongs to its road");
        if (a.family == "ground_river_cobble") {
            check(std::abs(std::abs(y - 12) - 1) < 2.6f, "Cobbles keep to the banks");
            check(normalize(a.along).x < -.9f, "Cobbles point downstream");
        }
        if (a.family.starts_with("ground_turf")) check(x < 1.5f, "Turf follows the landcover");
        planted += a.family == "ground_conifer_duff" && length(Vec2{x - 9, y - 3}) < 3;
    }
    check(carriageway > 100 && culvert > 5, "Roads carry aggregate, also across a creek");
    check(planted > 5, "Litter gathers below a crown without a canopy raster");

    for (auto pass : {DetailPass::Massing, DetailPass::Materials, DetailPass::ArchitecturalDetail}) {
        auto plain = compile(mapped + site + R"(,"ground":{"biome":"camp_earth"})", pass);
        check(plain.scene.terrain_instances.empty() && plain.scene.terrain_prototypes.empty() && biome(plain).empty(),
              "Ground cover belongs to the micro detail pass");
    }
    auto lane_v = [&](int road) {
        float v = 0;
        for (auto& uv : t.scene.assets[road].asset->meshes.front().uvs) v = std::max(v, uv.y);
        return v;
    };
    check(lane_v(0) == 1 && lane_v(1) == 1 && lane_v(2) == 0 && lane_v(3) == 0,
          "Wheel tracks on unpaved service roads only");

    auto unmapped = compile(bare + site);
    check(count(unmapped, "ground_soil_clods") > 0 && count(unmapped, "ground_river_cobble") > 0 &&
              count(unmapped, "ground_turf_fine") == 0, "Ground without a terrain raster");
    auto with = [&](const std::string& ground) { return compile(mapped + site + ",\"ground\":{" + ground + "}"); };
    check(with(R"("detail_density":0)").scene.terrain_instances.empty(), "Zero density leaves the ground bare");
    check(laid(with(R"("detail_density":0.4)")).size() < .6 * all.size(), "Density scales the cover");
    auto masked = with(R"("biome":"mediterranean_savanna","rows":5,"cols":5,"wear_f32":"clear.f32","gravel_f32":"full.f32",
                          "canopy_f32":"clear.f32","burn_f32":"full.f32")");
    auto listed = [&](const char* name) {
        return std::count(masked.inputs.begin(), masked.inputs.end(), fs::absolute(dir / name));
    };
    check(biome(masked) == "mediterranean_savanna" && listed("clear.f32") == 2 && listed("full.f32") == 2,
          "Named biome and registered masks");
    check(count(masked, "ground_burn_char_debris") > 0 && count(t, "ground_burn_char_debris") == 0 &&
              count(masked, "ground_gravel_carpet") > 1.5 * count(t, "ground_gravel_carpet"), "Masks drive the cover");
    auto open = with(R"("rows":5,"cols":5,"canopy_f32":"clear.f32")");
    check(count(open, "ground_conifer_duff") < count(t, "ground_conifer_duff"), "A canopy raster replaces the inferred one");
    for (auto bad : {R"("biome":"moon")", R"("detail_density":-1)", R"("wear_f32":"full.f32")", R"("rows":5,"cols":1)",
                     R"("rows":5,"cols":5,"burn_f32":"nan.f32")", R"("rows":5,"cols":5,"gravel_f32":"absent.f32")"}) {
        bool rejected = false;
        try {
            with(bad);
        } catch (const std::exception&) {
            rejected = true;
        }
        check(rejected, bad);
    }

    std::string huts = R"(,"buildings":[)";
    for (int i = 0; i < 9; ++i) {
        int x = -15 + 12 * (i % 3), y = -15 + 12 * (i / 3);
        auto at = [](int u, int v) { return "[" + std::to_string(u) + "," + std::to_string(v) + "]"; };
        huts += (i ? "," : "") + (R"({"instance_id":)" + std::to_string(i + 1)) + R"(,"footprint_xy":[)" + at(x, y) + "," +
                at(x + 4, y) + "," + at(x + 4, y + 4) + "," + at(x, y + 4) + "]}";
    }
    huts += "]";
    check(biome(compile(bare + huts)) == "camp_earth", "Dense structures on bare soil");
    check(biome(compile(bare + huts + R"(,"roads":[{"instance_id":50,"points_xy":[[-20,-19],[20,-19]],"width_m":3}])")) ==
              "default", "A paved street is not a camp");
}
void contracts(const fs::path& dir, const KnowledgeLibrary& knowledge) {
    auto write = [&](const char* name, const auto& data) {
        std::ofstream(dir / name, std::ios::binary)
            .write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof data[0]);
    };
    std::vector<float> surface(25, NAN), wrong(24, 0.f);
    std::vector<uint8_t> body(25, 0), stray(25, 9), cover(25, 1), unknown(25, 77);
    for (int i = 10; i < 15; ++i) surface[i] = 100.2f, body[i] = 1;
    write("flat.f32", std::vector<float>(25, 100.f));
    write("half.f32", std::vector<float>(25, .5f));
    write("vast.f32", std::vector<float>(25, 1e9f));
    write("nan.f32", std::vector<float>(100, NAN));
    write("flow.f32", std::vector<Vec2>(25, {.4f, 0}));
    write("color.f32", std::vector<Vec4>(25, Vec4{.2f, .2f, .1f, .3f}));
    write("bright.f32", std::vector<Vec4>(25, Vec4{2, 2, 2, 2}));
    write("surface.f32", surface);
    write("short.f32", wrong);
    write("body.u8", body);
    write("stray.u8", stray);
    write("cover.u8", cover);
    write("unknown.u8", unknown);
    const std::string grid = R"("rows":5,"cols":5,)";
    auto compile = [&](const std::string& blocks) {
        std::ofstream(dir / "contract.json") << R"({"bounds_xy":{"x_min":-20,"y_min":-20,"x_max":20,"y_max":20},
            "terrain":{"rows":5,"cols":5,"dem_f32":"flat.f32"},)"
                                             << (blocks.starts_with("\"ground\"") ? "" : R"("detail_passes":{"micro_detail":false},)") << blocks << "}";
        return compile_tile(dir / "contract.json", knowledge);
    };
    auto rejects = [&](const std::string& blocks, const std::string& field) {
        try {
            compile(blocks);
        } catch (const std::runtime_error& e) {
            if (std::string_view(e.what()).starts_with(field + " ")) return;
            throw std::runtime_error("Expected an error about " + field + ", not: " + e.what());
        }
        throw std::runtime_error("Accepted a malformed " + field);
    };

    auto air = [](const std::string& fields) { return R"("atmosphere":{"preset":"rural",)" + fields + "}"; };
    auto sky = compile(air(R"("aerosol":{"aod_550":0.12},"clouds":{"cumulus":{"coverage":0.35,"base_m":1400,"depth_m":900,
        "scale_m":260,"optical_depth":40},"cirrus":{"optical_depth":0.3,"coverage":0.5},"seed":7},"clouds_in_orbital":true)"));
    const auto& a = sky.scene.sky.atmosphere;
    check(std::abs(a.pbl_aod_550 + a.tropo_aod_550 + a.strato_aod_550 + a.lofted_aod_550 - .12f) < 1e-6f && a.cumulus_coverage == .35f &&
              a.cumulus_altitude_m == 1400 && a.cumulus_thickness_m == 900 && a.cumulus_scale_m == 260 && a.cumulus_od == 40 &&
              a.cirrus_od == .3f && a.cirrus_coverage == .5f && a.cloud_seed == 7 && sky.clouds_in_orbital,
          "Overrides of an atmosphere preset");
    check(!compile(air(R"("sun_elevation_deg":20)")).clouds_in_orbital, "Orbital views leave clouds out by default");
    rejects(air(R"("aerosol":{"aod_550":-1})"), "atmosphere.aerosol.aod_550");
    rejects(air(R"("clouds":{"cumulus":{"coverage":1.5}})"), "atmosphere.clouds.cumulus.coverage");
    rejects(air(R"("clouds":{"cirrus":{"coverage":0.5}})"), "atmosphere.clouds.cirrus.optical_depth");
    rejects(air(R"("clouds":{"stratus":{}})"), "atmosphere.clouds.stratus");
    rejects(air(R"("clouds_in_orbital":1)"), "atmosphere.clouds_in_orbital");
    rejects(R"("atmosphere":{"preset":"legacy","aerosol":{"aod_550":0.1}})", "atmosphere.aerosol");

    auto level = [&](const std::string& half, const std::string& fields) { return R"({"half_extent_m":)" + half + "," + grid + fields + "}"; };
    auto region = [&](const std::string& levels, const std::string& more = "") { return R"("region":{"levels":[)" + levels + "]" + more + "}"; };
    const std::string near = level("40", R"("dem_f32":"flat.f32","albedo_rgbnir_f32":"color.f32","landcover_u8":"cover.u8","tree_density_f32":"half.f32")");
    const std::string structure = R"({"x":30,"y":4,"yaw_deg":12,"size_m":[9,7,4.5],"roof":"gable","albedo_rgbnir":[0.3,0.28,0.25,0.4]})";
    auto land = compile(region(near + "," + level("400", R"("dem_f32":"flat.f32")"),
                               R"(,"tree_mix":[{"plugin":"ponderosa_pine","share":0.6,"height_m":24}],"water_level_m":null,
        "roads":[{"width_m":6,"material":"gravel_road","points_xy":[[20,0],[39,3]]}],"structures":[)" + structure + "]"));
    check(land.region && land.region->levels.size() == 2 && land.region->levels[0].max_xy.x == 40 && !land.region->levels[0].tree_density.empty() &&
              land.region->levels[1].landcover.empty() && !land.region->water_level_m && land.region->tree_mix[0].plugin == "ponderosa_pine" &&
              land.region->roads[0].points.size() == 2 && land.region->structures[0].roof == RegionRoof::Gable,
          "Region block");
    check(land.regional_dem && land.regional_dem->min_xy.x == -40 && land.regional_dem->elevation_m.size() == 25, "Physics reads the finest level");
    const auto& country = land.scene.backdrop;
    auto sheets = std::find_if(country.assets.begin(), country.assets.end(), [](auto& a) { return a.asset->asset_name == "region"; });
    check(sheets != country.assets.end(), "The land around a tile is part of the backdrop");
    auto corners = [](const Mesh& m) {
        std::set<std::array<float, 3>> out;
        for (auto i : m.indices) out.insert({m.positions[i].x, m.positions[i].y, m.positions[i].z});
        return out;
    };
    const auto inner = corners(sheets->asset->meshes.front());
    for (const auto& p : land.scene.terrain.positions)
        if (std::max(std::abs(p.x), std::abs(p.y)) == 20) check(inner.contains({p.x, p.y, p.z}), "The country shares every vertex on the border");
    for (const auto& m : sheets->asset->meshes)
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            Vec3 middle = (m.positions[m.indices[i]] + m.positions[m.indices[i + 1]] + m.positions[m.indices[i + 2]]) / 3.f;
            check(std::max(std::abs(middle.x), std::abs(middle.y)) > 20, "The country leaves the tile free");
        }
    for (const auto& a : country.assets) check(a.state.instance_id == 0, "The backdrop holds no instances");
    for (const auto& g : country.instances)
        for (size_t i = 0; i < g.count(); ++i) {
            check(g.states.empty() || g.states[i].instance_id == 0, "The backdrop holds no instances");
            Vec3 p = g.transforms[i].transform_point({});
            check(std::max(std::abs(p.x), std::abs(p.y)) > 20, "Trees of the country stay out of the tile");
        }

    // The bed of a river keeps its own cover in the tile. It must not run out over the river of the region.
    write("river.u8", std::vector<uint8_t>(101 * 101, 4));
    write("plain.f32", std::vector<float>(101 * 101, 100.f));
    std::ofstream(dir / "river.json") << R"({"bounds_xy":{"x_min":-20,"y_min":-20,"x_max":20,"y_max":20},"detail_passes":{"micro_detail":false},
        "terrain":{"rows":5,"cols":5,"dem_f32":"flat.f32","landcover_u8":"cover.u8"},)"
                                      << region(R"({"half_extent_m":100,"rows":101,"cols":101,"dem_f32":"plain.f32","landcover_u8":"river.u8"})") << "}";
    auto river = compile_tile(dir / "river.json", knowledge);
    size_t painted = 0;
    for (const auto& a : river.scene.backdrop.assets)
        for (const auto& m : a.asset->meshes) {
            if (!m.terrain_raster || m.terrain_raster->landcover.empty()) continue;
            const auto& r = *m.terrain_raster;
            for (int y = 0; y < r.landcover_rows; ++y)
                for (int x = 0; x < r.landcover_cols; ++x) {
                    float px = lerpf(r.min_xy.x, r.max_xy.x, float(x) / (r.landcover_cols - 1));
                    float py = lerpf(r.max_xy.y, r.min_xy.y, float(y) / (r.landcover_rows - 1));
                    if (std::max(std::abs(px), std::abs(py)) < 20.5f) continue;
                    check(r.landcover[size_t(y) * r.landcover_cols + x] == 4, "A river runs on past the border");
                    ++painted;
                }
        }
    check(painted > 100, "The region paints its landcover");
    rejects(region(""), "region.levels");
    rejects(region(level("40", R"("dem_f32":"nan.f32")")), "region.levels[0].dem_f32");
    rejects(region(level("40", R"("dem_f32":"missing.f32")")), "region.levels[0].dem_f32");
    rejects(region(level("10", R"("dem_f32":"flat.f32")")), "region.levels[0].half_extent_m");
    rejects(region(near + "," + near), "region.levels[1].half_extent_m");
    rejects(region(level("40", R"("dem_f32":"flat.f32","albedo_rgbnir_f32":"bright.f32")")), "region.levels[0].albedo_rgbnir_f32");
    rejects(region(level("40", R"("dem_f32":"flat.f32","landcover_u8":"unknown.u8")")), "region.levels[0].landcover_u8");
    rejects(region(level("40", R"("dem_f32":"flat.f32","tree_density_f32":"surface.f32")")), "region.levels[0].tree_density_f32");
    rejects(region(near, R"(,"tree_mix":[{"plugin":"ponderosa_pine","share":0,"height_m":24}])"), "region.tree_mix[0].share");
    rejects(region(near, R"(,"roads":[{"width_m":6,"material":"gravel_road","points_xy":[[0,0],[0,0]]}])"), "region.roads[0].points_xy");
    rejects(region(near, R"(,"structures":[{"x":0,"y":0,"size_m":[9,7],"roof":"gable","albedo_rgbnir":[0.3,0.3,0.3,0.3]}])"), "region.structures[0].size_m");
    rejects(region(near, R"(,"structures":[{"x":0,"y":0,"size_m":[9,7,3],"roof":"dome","albedo_rgbnir":[0.3,0.3,0.3,0.3]}])"), "region.structures[0].roof");

    auto hydro = [&](const std::string& rasters, const std::string& bodies) {
        return R"("hydro":{)" + grid + rasters + R"(,"bodies":[)" + bodies + "]}";
    };
    const std::string wet = R"("surface_f32":"surface.f32","body_u8":"body.u8")", stream = R"({"instance_id":9,"code":1,"kind":"stream","turbidity":0.15})";
    auto water = compile(hydro(wet + R"(,"flow_xy_f32":"flow.f32","foam_f32":"half.f32")", stream));
    check(water.instances.size() == 1 && water.instances[0].instance_id == 9 && water.instances[0].kind == "stream", "Hydro bodies are instances");
    {
        // One row of wet samples on level ground. The sheet has to go under before it reaches the dry rows.
        check(water.scene.assets.size() == 1 && water.scene.assets[0].state.instance_id == 9, "A body of water has one surface");
        const auto& sheet = water.scene.assets[0].asset->meshes.at(0);
        const auto& look = water.scene.materials.get(sheet.default_material);
        check(sheet.default_part == 4 && look.mat_class == MaterialClass::Water && look.reflectance.nir_850nm() < .04f &&
                  look.transmittance.nir_850nm() < .04f, "Hydro water absorbs the near infrared");
        float low = 1e9f, high = -1e9f;
        for (size_t i = 0; i < sheet.positions.size(); ++i) {
            low = std::min(low, sheet.positions[i].z);
            high = std::max(high, sheet.positions[i].z);
            check(std::abs(std::max(0.f, sheet.positions[i].z - 100) - sheet.attrs[i].height_above_ground) < 1e-3f, "Water carries its depth");
            check(std::abs(sheet.uvs[i].x - .4f) < 1e-5f && sheet.tangents[i].x > .999f, "Water carries its flow");
        }
        check(low < 100 && low > 99.97f && std::abs(high - 100.2f) < 1e-3f, "The sheet ends just under the shoreline");
        check(water.instances[0].area_m2 > 500 && water.instances[0].area_m2 < 800, "Area of the wet surface");
        const auto& wetness = water.scene.terrain.terrain_raster->moisture;
        check(wetness[12] > .5f && wetness[2] == 0, "Water soaks its bed and leaves distant ground dry");
    }
    rejects(hydro(wet, ""), "hydro.bodies");
    rejects(hydro(R"("body_u8":"body.u8")", stream), "hydro.surface_f32");
    rejects(hydro(R"("surface_f32":"short.f32","body_u8":"body.u8")", stream), "hydro.surface_f32");
    rejects(hydro(R"("surface_f32":"surface.f32","body_u8":"stray.u8")", stream), "hydro.body_u8");
    rejects(hydro(wet + R"(,"flow_xy_f32":"nan.f32")", stream), "hydro.flow_xy_f32");
    rejects(hydro(wet + R"(,"foam_f32":"flat.f32")", stream), "hydro.foam_f32");
    rejects(hydro(wet, R"({"instance_id":9,"code":1,"kind":"lagoon"})"), "hydro.bodies[0].kind");
    rejects(hydro(wet, R"({"instance_id":9,"code":0,"kind":"pond"})"), "hydro.bodies[0].code");
    rejects(hydro(wet, stream + "," + stream), "hydro.bodies[1].code");
    rejects(hydro(wet, R"({"instance_id":9,"code":1,"kind":"pond","turbidity":2})"), "hydro.bodies[0].turbidity");

    auto road = [](const std::string& fields) {
        return R"("roads":[{"instance_id":12,"road_class":"service","width_m":4,"points_xy":[[-20,0],[20,0]],)" + fields + "}]";
    };
    auto roads = compile(road(R"("material":"gravel_road","surface":"ground","spans":[{"s0":10,"s1":16.5,"kind":"bridge"},{"s0":20,"s1":22,"kind":"ford"}])") +
                         R"(,"junctions":[{"x":20,"y":0,"roads":[12],"polygon_xy":[[17,-3],[20,-3],[20,3],[17,3]]}])");
    check(roads.scene.assets.empty() && roads.instances.size() == 1 && roads.instances[0].area_m2 > 150, "A ground road has no mesh of its own");
    check(compile(road(R"("material":"gravel_road")")).scene.assets.size() == 1, "Roads are draped by default");
    auto built = [](const CompiledTile& t, std::string_view name) {
        Vec3 lo(INFINITY), hi(-INFINITY);
        for (auto& p : t.scene.terrain_prototypes)
            if (p.name == name)
                for (auto& m : p.meshes)
                    for (Vec3 v : m.positions) lo = vmin(lo, v), hi = vmax(hi, v);
        return std::pair{lo, hi};
    };
    auto [low, high] = built(roads, "road_bridge");
    check(low.z < 99.5f && high.z > 100.9f && low.x < -9.9f && high.x > -3.6f && high.y - low.y > 4.3f, "A bridge stands on both banks and carries rails");
    check(built(roads, "road_ford").second.z > 101, "A ford is marked with posts");
    auto met = compile(R"("roads":[{"instance_id":12,"road_class":"service","width_m":4,"material":"asphalt_weathered","points_xy":[[-20,0],[0,0],[20,0]]},
        {"instance_id":13,"road_class":"service","width_m":4,"material":"asphalt_weathered","points_xy":[[0,0],[0,20]]}],
        "junctions":[{"x":0,"y":0,"roads":[12,13],"polygon_xy":[[-5,-2],[0,-2],[5,-2],[5,2],[3,2.6],[2.2,3.5],[2,5],[-2,5],[-2.2,3.5],[-3,2.6],[-5,2]]}])");
    float paved = 0;
    for (auto& asset : met.scene.assets)
        for (auto& m : asset.asset->meshes)
            for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
                Vec3 p = m.positions[m.indices[i]], q = m.positions[m.indices[i + 1]], r = m.positions[m.indices[i + 2]];
                Vec3 middle = (p + q + r) / 3.f;
                if (std::abs(middle.x) < 5 && middle.y < 5) paved += .5f * std::abs(cross(q - p, r - p).z);
            }
    check(std::abs(paved - 55.7f) < .3f, "Roads that meet pave their junction once");
    rejects(road(R"("material":"asphalt_weathered","surface":"ground")"), "roads[0].surface");
    rejects(road(R"("surface":"floating")"), "roads[0].surface");
    rejects(road(R"("spans":[{"s0":5,"s1":4,"kind":"ford"}])"), "roads[0].spans[0].s1");
    rejects(road(R"("spans":[{"s0":5,"s1":41,"kind":"ford"}])"), "roads[0].spans[0].s1");
    rejects(road(R"("spans":[{"s0":5,"s1":9,"kind":"ford"},{"s0":8,"s1":12,"kind":"ford"}])"), "roads[0].spans[1].s0");
    rejects(road(R"("spans":[{"s0":5,"s1":9,"kind":"tunnel"}])"), "roads[0].spans[0].kind");
    rejects(road(R"("material":"gravel_road")") + R"(,"junctions":[{"x":0,"y":0,"roads":[13],"polygon_xy":[[0,0],[1,0],[0,1]]}])", "junctions[0].roads");
    rejects(road(R"("material":"gravel_road")") + R"(,"junctions":[{"x":0,"y":0,"roads":[12],"polygon_xy":[[0,0],[1,0]]}])", "junctions[0].polygon_xy");

    auto linear = [](const std::string& fields) { return R"("linears":[{"instance_id":700,)" + fields + "}]"; };
    const std::string wall = R"("kind":"hesco","points":[[0,0],[12,0],[12,9]])";
    auto lines = compile(linear(wall + R"(,"closed":true,"height_m":1.37,"condition":0.7,"seed":91,"style":{"courses":2,"razor_wire":true,"fill":"sand"},
        "gaps":[{"s0":11,"s1":13,"kind":"gate"},{"s0":30,"s1":35,"kind":"collapsed"}])"));
    check(lines.instances.size() == 1 && lines.instances[0].kind == "hesco", "Linears are instances");
    rejects(linear(R"("kind":"moat","points":[[0,0],[1,0]])"), "linears[0].kind");
    rejects(linear(R"("kind":"hesco","points":[[0,0]])"), "linears[0].points");
    rejects(linear(R"("kind":"hesco","closed":true,"points":[[0,0],[1,0],[1,1],[0,0]])"), "linears[0].points");
    rejects(linear(wall + R"(,"gaps":[{"s0":30,"s1":35,"kind":"gate"}])"), "linears[0].gaps[0].s1");
    rejects(linear(wall + R"(,"condition":2)"), "linears[0].condition");
    rejects(linear(wall + R"(,"height_m":0)"), "linears[0].height_m");
    rejects(linear(wall + R"(,"style":{"courses":[2]})"), "linears[0].style.courses");
    rejects(linear(wall + R"(,"heigth_m":2)"), "linears[0].heigth_m");

    auto overhead = [](const std::string& line, const std::string& pole = "") {
        return R"("poles":[{"instance_id":801,"x":-9,"y":0,"height_m":8,"cables":3)" + pole +
               R"(},{"instance_id":802,"x":9,"y":0,"height_m":8,"cables":3}],"power_lines":[{"instance_id":810,)" + line + "}]";
    };
    const std::string drop = R"("ends":[{"pole":801},{"xyz":[0,9,103]}])";
    auto wires = compile(overhead(R"("kind":"service_drop","cables":2,"sag_m":0.35,)" + drop, R"(,"equipment":["transformer","cable_nest"],"lean_deg":4)"));
    check(wires.instances.size() == 3 && wires.instances[2].kind == "power_line", "Overhead lines are instances");
    check(compile(overhead(R"("poles":[801,802])")).scene.assets.size() == 3, "Poles remain a shorthand for two crossarms");
    compile(overhead(R"("kind":"clothesline","hangs":[{"s":0.3,"item":"shirt","tint":[0.6,0.2,0.2]}],)" + drop));
    rejects(overhead(R"("poles":[801,802],)" + drop), "power_lines[0].ends");
    rejects(overhead(R"("kind":"lv")"), "power_lines[0].ends");
    rejects(overhead(R"("poles":[801,803])"), "power_lines[0].poles");
    rejects(overhead(R"("ends":[{"pole":801}])"), "power_lines[0].ends");
    rejects(overhead(R"("ends":[{"pole":801},{"pole":805}])"), "power_lines[0].ends[1].pole");
    rejects(overhead(R"("ends":[{"pole":801},{"pole":802,"xyz":[0,0,0]}])"), "power_lines[0].ends[1]");
    rejects(overhead(R"("kind":"laser",)" + drop), "power_lines[0].kind");
    rejects(overhead(R"("kind":"lv","hangs":[{"s":0.3,"item":"shirt"}],)" + drop), "power_lines[0].hangs");
    rejects(overhead(R"("kind":"clothesline","hangs":[{"s":30,"item":"shirt"}],)" + drop), "power_lines[0].hangs[0].s");
    rejects(overhead(drop, R"(,"equipment":["antenna"])"), "poles[0].equipment");
    rejects(overhead(drop, R"(,"lean_deg":-3)"), "poles[0].lean_deg");

    auto prop = [](const std::string& fields) { return R"("props":[{"instance_id":5,"plugin":"granite_outcrop","x":0,"y":0,)" + fields + "}]"; };
    check(compile(prop(R"("own_ground":true,"seat":{"sink_m":0.12,"collar":0.6})")).scene.assets.size() == 1, "Props take a seat");
    rejects(prop(R"("own_ground":"yes")"), "props[0].own_ground");
    rejects(prop(R"("seat":{"sink_m":-1})"), "props[0].seat.sink_m");
    rejects(prop(R"("seat":{"collar":3})"), "props[0].seat.collar");
    rejects(prop(R"("seat":{"depth":3})"), "props[0].seat.depth");

    auto ground = [&](const std::string& fields) { return R"("ground":{)" + grid + fields + "}"; };
    const std::string masks = R"("moisture_f32":"half.f32","understory_f32":"half.f32","refuse_f32":"half.f32")";
    auto damp = compile(ground(masks));
    check(damp.scene.terrain.terrain_raster && damp.scene.terrain.terrain_raster->moisture == std::vector<float>(25, .5f), "Moisture reaches the shading raster");
    for (std::string field : {"moisture_f32", "understory_f32", "refuse_f32"}) {
        rejects(ground("\"" + field + R"(":"nan.f32")"), "ground." + field);
        rejects(ground("\"" + field + R"(":3)"), "ground." + field);
    }
}

// Walls, fences, conduits and overhead lines on a slope of one in five.
void connected_lines(const fs::path& dir, const KnowledgeLibrary& knowledge) {
    constexpr int n = 41;
    std::vector<float> dem;
    for (int row = 0; row < n; ++row)
        for (int col = 0; col < n; ++col) dem.push_back(100 + .2f * (row - 20) + .05f * (col - 20));
    std::ofstream(dir / "slope.f32", std::ios::binary).write(reinterpret_cast<const char*>(dem.data()), dem.size() * 4);
    auto compile = [&](const std::string& blocks) {
        std::ofstream(dir / "lines.json") << R"({"bounds_xy":{"x_min":-20,"y_min":-20,"x_max":20,"y_max":20},"terrain":{"rows":41,"cols":41,"dem_f32":"slope.f32"},)" + blocks + "}";
        return compile_tile(dir / "lines.json", knowledge);
    };
    auto points = [](const CompiledTile& tile, uint32_t id) {
        std::vector<Vec3> out;
        for (auto& placed : tile.scene.assets) {
            if (placed.state.instance_id != id) continue;
            auto add = [&](const std::vector<Mesh>& meshes, const std::vector<CurveSet>& curves, const Mat4& xf) {
                for (auto& m : meshes) for (Vec3 p : m.positions) out.push_back(xf.transform_point(p));
                for (auto& c : curves) for (Vec4 p : c.vertices) out.push_back(xf.transform_point(p.xyz()));
            };
            auto world = placed.world_transform.relative_to({});
            add(placed.asset->meshes, placed.asset->curves, world);
            for (auto& group : placed.asset->instances)
                for (auto& xf : group.transforms) add(placed.asset->prototypes[group.prototype_index].meshes, placed.asset->prototypes[group.prototype_index].curves, world * xf);
        }
        return out;
    };
    const Vec2 ring[]{{-8, -6}, {8, -6}, {8, 6}, {-8, 6}};
    const std::string shape = R"("points":[[-8,-6],[8,-6],[8,6],[-8,6]],"closed":true,"condition":0.8,"gaps":[{"s0":6,"s1":10,"kind":"gate"},{"s0":34,"s1":38,"kind":"missing"},{"s0":48,"s1":51,"kind":"collapsed"}])";
    for (const char* kind : {"chain_link", "barbed_wire", "split_rail", "picket", "privacy_wood", "corrugated_sheet", "thorn_brush", "mud_wall", "block_wall", "stone_wall", "gabion",
                             "hesco", "t_wall", "jersey", "sandbag", "guard_rail"}) {
        auto text = R"("linears":[{"instance_id":70,"kind":")" + std::string(kind) + "\"," + shape + "}]";
        auto tile = compile(text);
        auto cloud = points(tile, 70);
        check(!cloud.empty() && tile.instances[0].height_m > .4f, "Every linear kind is built");
        for (Vec2 corner : ring) {
            float ground = tile.elevation(corner), low = INFINITY, near = INFINITY;
            for (Vec3 p : cloud) {
                float away = length(Vec2{p.x, p.y} - corner);
                if (away < .9f) low = std::min(low, p.z - tile.elevation({p.x, p.y}));
                if (p.z > ground + .15f) near = std::min(near, away);
            }
            check(low < -.08f, "Walls and posts are founded in a slope");
            check(near < .2f, "Lines meet in their corners");
        }
        for (Vec3 p : cloud) {
            check(std::isfinite(p.x + p.y + p.z), "Linears are finite");
            bool in_gap = p.y > 5 && p.y < 7 && std::abs(p.x) < 1; // 34 to 38 m along the ring
            check(!in_gap || p.z < tile.elevation({p.x, p.y}) + .3f, "A missing stretch is open");
        }
        auto again = points(compile(text), 70);
        check(again.size() == cloud.size() && std::memcmp(again.data(), cloud.data(), cloud.size() * sizeof(Vec3)) == 0, "Linears are deterministic");
    }
    for (const char* kind : {"pipe", "hose", "ground_cable"}) {
        auto tile = compile(R"("linears":[{"instance_id":70,"kind":")" + std::string(kind) + R"(","points":[[-9,-5],[0,4],[9,0]],"gaps":[{"s0":5,"s1":9,"kind":"gate"}]}])");
        for (Vec3 p : points(tile, 70)) check(std::abs(p.z - tile.elevation({p.x, p.y})) < 1.2f, "Conduits lie on the ground");
    }
    auto drained = compile(R"("linears":[{"instance_id":70,"kind":"drain","points":[[-9,-5],[0,4],[9,0]],"style":{"depth_m":0.5}}])");
    float bed = INFINITY;
    for (Vec3 p : points(drained, 70)) bed = std::min(bed, p.z - drained.elevation({p.x, p.y}));
    check(bed < -.45f && bed > -1.2f, "A drain is cut to its depth");
    size_t opened = 0;
    auto& land = drained.scene.terrain;
    for (size_t i = 0; i < land.indices.size(); i += 3) opened += land.indices[i] == land.indices[i + 1];
    check(opened > 10 && land.indices.size() == 6 * (n - 1) * (n - 1), "The ground is open over a drain");
    auto fails = [&](const std::string& style) {
        try {
            compile(R"("linears":[{"instance_id":70,"kind":"mud_wall",)" + shape + R"(,"style":{)" + style + "}}]");
        } catch (const std::exception&) { return true; }
        return false;
    };
    check(fails(R"("gate":"portcullis")") && fails(R"("render":"gold")"), "Unknown styles are refused");

    const std::string poles = R"("poles":[{"instance_id":1,"x":-9,"y":0,"height_m":9,"cables":3,"arm_azimuth_deg":90,"lean_deg":6,"equipment":["transformer","cutout","meter","dish","loudspeaker","cable_nest"]},
        {"instance_id":2,"x":9,"y":0,"height_m":9,"cables":3,"arm_azimuth_deg":90}],)";
    for (const char* kind : {"hv", "lv", "service_drop", "telecom", "guy", "string_light", "clothesline", "rope"}) {
        auto tile = compile(poles + R"("power_lines":[{"instance_id":3,"kind":")" + kind + R"(","ends":[{"pole":1},{"xyz":[2,8,103]}]}])");
        auto placed = std::find_if(tile.scene.assets.begin(), tile.scene.assets.end(), [](auto& a) { return a.state.instance_id == 3; });
        check(placed != tile.scene.assets.end() && placed->asset->curves.size() == 1, "The solver finds a line's spans in one set of curves");
        auto xf = placed->world_transform.relative_to({});
        float anchor = INFINITY, pole = INFINITY, low = INFINITY;
        for (Vec4 q : placed->asset->curves[0].vertices) {
            Vec3 p = xf.transform_point(q.xyz());
            anchor = std::min(anchor, length(p - Vec3{2, 8, 103}));
            pole = std::min(pole, length(Vec2{p.x + 9, p.y}));
            low = std::min(low, p.z - tile.elevation({p.x, p.y}));
        }
        check(anchor < .15f && pole < 1.3f && low > 1.2f, "Overhead lines land on both ends");
        check(std::any_of(tile.scene.assets.begin(), tile.scene.assets.end(), [](auto& a) { return a.state.instance_id == 1 && a.asset->meshes.size() > 1; }) ||
                  points(tile, 1).size() > 2 * points(tile, 2).size(), "Equipment hangs on its pole");
        Vec3 top = tile.scene.assets[0].world_transform.relative_to({}).transform_point({0, 0, 9});
        check(std::abs(top.y - 9 * std::sin(deg_to_rad(6.f))) < .01f, "A pole leans toward its arm");
    }
}

void backdrop() {
    RenderScene scene;
    AssetGeometry near, far;
    near.meshes.push_back(geom_ops::make_box({1, 1, .1f}, 0, 6));
    far.meshes.push_back(geom_ops::make_box({8, 2, .1f}, 0, 11));
    scene.assets = {{&near, Mat4d::translation({0, 0, 2}), {.instance_id = 4}}};
    CameraSpec cam;
    cam.position = {0, 0, 10};
    cam.look_at = {0, 0, 0};
    cam.up = {0, 1, 0};
    cam.orthographic = true;
    cam.gsd_meters = .25f;
    cam.width = cam.height = 24;
    RenderOptions opts{.spp = 4, .max_bounces = 2, .denoise = false, .measure_visibility = true};
    auto same = [](const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
        return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](Vec3 p, Vec3 q) { return p.x == q.x && p.y == q.y && p.z == q.z; });
    };
    auto alone = render_scene(scene, cam, opts);
    scene.backdrop.prototypes.emplace_back().meshes = far.meshes; // nothing is placed yet
    auto unplaced = render_scene(scene, cam, opts);
    check(scene.backdrop.empty() && same(alone.denoised_hdr, unplaced.denoised_hdr) && alone.depth == unplaced.depth && alone.part_id == unplaced.part_id,
          "An empty backdrop changes nothing");

    // One slab as an asset with an ID that must not surface, and one as an instance of a prototype. The second
    // stands taller than the scene.
    scene.backdrop.assets = {{&far, Mat4d::translation({0, 3.1, 0}), {.instance_id = 99}}};
    scene.backdrop.instances = {{0, {Mat4::translation({0, -3.1f, 5})}, {}}};
    auto framed = render_scene(scene, cam, opts);
    auto distance = [](const RenderResult& r, size_t i) { return r.depth_offset_m + r.depth[i]; };
    size_t low = 0, high = 0;
    for (size_t i = 0; i < framed.part_id.size(); ++i) {
        check(framed.instance_id[i] == alone.instance_id[i], "Only the scene has instance IDs");
        if (alone.instance_id[i]) {
            check(framed.instance_id[i] == 4 && framed.part_id[i] == 6 && std::abs(distance(framed, i) - distance(alone, i)) < 1e-4,
                  "The scene hides what is behind it");
        } else if (framed.part_id[i]) {
            bool top = distance(framed, i) < 7;
            check(framed.part_id[i] == 11 && std::abs(distance(framed, i) - (top ? 4.9 : 9.9)) < 1e-4, "The backdrop keeps its class and depth");
            ++(top ? high : low);
        }
    }
    check(low > 100 && high > 100, "The backdrop is visible, also above the scene");
    check(framed.projected_pixels == alone.projected_pixels && !framed.projected_pixels.contains(99) && !framed.projected_pixels.contains(0) &&
              framed.root_instances == alone.root_instances && framed.child_instances == alone.child_instances,
          "The backdrop stays out of silhouettes and counts");
}
} // namespace

int main() try {
    Workspace dir;
    world(dir.path);
    KnowledgeLibrary catalog(fs::path(__FILE__).parent_path().parent_path() / "knowledge");
    terrain_and_sensor(dir.path, catalog);
    sensor_edges();
    streets_and_crowns(dir.path, catalog);
    young_and_leaning_plants(dir.path, catalog);
    streetscape(dir.path, catalog);
    parametric_props(dir.path, catalog);
    ground_layer(dir.path, catalog);
    occlusion();
    contracts(dir.path, catalog);
    connected_lines(dir.path, catalog);
    backdrop();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
