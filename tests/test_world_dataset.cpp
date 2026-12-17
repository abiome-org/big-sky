#include "sierra/dataset.hpp"
#include "sierra/geom_ops.hpp"
#include "../src/core/json.hpp"

#include <chrono>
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
} // namespace

int main() try {
    Workspace dir;
    world(dir.path);
    KnowledgeLibrary catalog(fs::path(__FILE__).parent_path().parent_path() / "knowledge");
    terrain_and_sensor(dir.path, catalog);
    sensor_edges();
    streets_and_crowns(dir.path, catalog);
    streetscape(dir.path, catalog);
    occlusion();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
