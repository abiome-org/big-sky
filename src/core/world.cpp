#include "world_internal.hpp"

#include "sierra/structure_gen.hpp"

#include <unordered_set>
namespace sierra {
namespace fs = std::filesystem;
namespace tile {
MaterialId Builder::tinted(MaterialId id, const Value& v, const char* key, uint32_t instance,
                           Vec3 fallback, float nir_scale) const {
    Vec3 scale = tint(v, key, fallback);
    if (nir_scale < 0) throw std::runtime_error("NIR scale must be nonnegative");
    if (length_sq(scale - Vec3(1)) == 0 && nir_scale == 1) return id;
    auto& lib = tile.scene.materials;
    auto mat = lib.get(id);
    mat.name += "/" + std::to_string(instance) + "/" + key;
    // Preserve spectral detail lost by an RGB round trip. Only a separate
    // NIR measurement can change the infrared tail.
    mat.reflectance = structgen::tint_spectrum(mat.reflectance, scale);
    for (int i = 0; i < Spectrum12::kBands; ++i)
        if (Spectrum12::kWavelengthsNm[i] > 720)
            mat.reflectance.v[i] = saturate(mat.reflectance.v[i] * nir_scale);
    return lib.register_material(std::move(mat));
}

namespace {
// Fields that the tile gives replace those of the preset. The rest stay.
void read_atmosphere(CompiledTile& t, const Value& root) {
    Fields v(root.object("atmosphere"), "atmosphere",
             {"preset", "sun_elevation_deg", "sun_azimuth_deg", "aerosol", "clouds", "clouds_in_orbital"});
    t.set_atmosphere(v.has("preset") ? v.text("preset") : "alpine");
    auto& air = t.scene.sky.atmosphere;
    t.scene.sky.sun_elevation_deg = v.number_or("sun_elevation_deg", 52.f);
    t.scene.sky.sun_azimuth_deg = v.number_or("sun_azimuth_deg", -55.f);
    t.scene.sky.sun_angular_radius_deg = .267f;
    t.clouds_in_orbital = v.flag("clouds_in_orbital", false);
    for (auto key : {"aerosol", "clouds"})
        if (v.has(key) && air.legacy_turbidity) invalid(v.field(key), "needs a preset other than legacy");
    if (v.has("aerosol")) {
        // The whole column above the site. The mixed layer takes up the difference from the layers above it, which
        // thin out together once the column is clearer than they are.
        float column = v.child("aerosol", {"aod_550"}).number("aod_550", 0, 10);
        float above = air.tropo_aod_550 + air.strato_aod_550 + air.lofted_aod_550;
        air.pbl_aod_550 = std::max(0.f, column - above);
        if (column < above)
            for (float* layer : {&air.tropo_aod_550, &air.strato_aod_550, &air.lofted_aod_550}) *layer *= column / above;
    }
    if (!v.has("clouds")) return;
    auto clouds = v.child("clouds", {"cumulus", "cirrus", "seed"});
    if (clouds.has("cumulus")) {
        auto c = clouds.child("cumulus", {"coverage", "base_m", "depth_m", "scale_m", "optical_depth"});
        air.cumulus_coverage = c.number("coverage", 0, 1);
        air.cumulus_altitude_m = c.positive_or("base_m", air.cumulus_altitude_m);
        air.cumulus_thickness_m = c.positive_or("depth_m", air.cumulus_thickness_m);
        air.cumulus_scale_m = c.positive_or("scale_m", air.cumulus_scale_m);
        air.cumulus_od = c.number_or("optical_depth", air.cumulus_od, 0);
    }
    if (clouds.has("cirrus")) {
        auto c = clouds.child("cirrus", {"optical_depth", "coverage"});
        air.cirrus_od = c.number("optical_depth", 0);
        air.cirrus_coverage = c.number_or("coverage", air.cirrus_coverage, 0, 1);
    }
    air.cloud_seed = clouds.number_or("seed", air.cloud_seed, 0);
}
} // namespace
} // namespace tile

double sensor_altitude_m(SensorProfile profile, double datum_elevation_m) {
    if (profile == SensorProfile::Satellite) return 617000;
    return datum_elevation_m + (profile == SensorProfile::Naip ? 4500 : 120);
}

SatelliteSensorSpec sensor_spec(SensorProfile profile) {
    SatelliteSensorSpec s;
    s.profile = profile;
    if (profile == SensorProfile::Satellite) return s;
    s.pansharpen_ratio = 1;
    s.mtf_nyquist = profile == SensorProfile::Naip ? .36f : .38f;
    s.sharpen_strength = profile == SensorProfile::Naip ? .55f : 0;
    s.snr_ref = 200;
    s.bit_depth = 12;
    s.atcor_strength = profile == SensorProfile::Naip ? .78f : .90f;
    return s;
}

void SatelliteSensorSpec::set_line_spread(std::array<float, 5> taps) {
    float sum = taps[0], response = taps[0];
    for (size_t i = 1; i < taps.size(); ++i) {
        sum += 2 * taps[i];
        response += (i % 2 ? -2 : 2) * taps[i];
    }
    if (profile != SensorProfile::Naip || !(std::abs(sum - 1) < 1e-5f) ||
        !(response >= -1e-5f && response <= .5f * kPi) || !(taps[0] > 0))
        throw std::invalid_argument("Invalid NAIP line spread");
    line_spread = taps;
    sharpen_strength = 0;
    mtf_nyquist = std::max(0.f, response) * (2 * kInvPi);
}

std::string_view sensor_profile_name(SensorProfile profile) {
    switch (profile) {
    case SensorProfile::Naip: return "naip";
    case SensorProfile::Satellite: return "satellite";
    case SensorProfile::Drone: return "drone";
    }
    throw std::invalid_argument("Invalid sensor profile");
}

SensorProfile parse_sensor_profile(std::string_view name) {
    for (auto p : {SensorProfile::Naip, SensorProfile::Satellite, SensorProfile::Drone})
        if (name == sensor_profile_name(p)) return p;
    throw std::invalid_argument("Unknown sensor profile " + std::string(name));
}

std::string_view color_profile_name(ColorProfile profile) {
    switch (profile) {
    case ColorProfile::Natural: return "natural";
    case ColorProfile::Maxar: return "maxar";
    case ColorProfile::MaxarPan: return "maxar-pan";
    }
    throw std::invalid_argument("Invalid color profile");
}

ColorProfile parse_color_profile(std::string_view name) {
    for (auto p : {ColorProfile::Natural, ColorProfile::Maxar, ColorProfile::MaxarPan})
        if (name == color_profile_name(p)) return p;
    throw std::invalid_argument("Unknown color profile " + std::string(name));
}

float CompiledTile::elevation(Vec2 xy) const {
    if (rows < 2 || cols < 2) throw std::logic_error("Uninitialized terrain");
    return tile::on_triangle(*this, tile::grid(*this, xy), [&](size_t i) { return scene.terrain.positions[i].z; });
}

void CompiledTile::set_atmosphere(std::string_view name) {
    AtmospherePreset preset;
    try {
        preset = sierra::atmosphere_preset(name);
    } catch (const std::invalid_argument& e) {
        throw std::runtime_error(e.what());
    }
    atmosphere_preset = name;
    scene.sky.atmosphere = make_atmosphere_preset(preset);
    // DEM vertices are absolute elevations. The mixed layer, fog and cloud
    // heights are relative to the site, while pressure uses altitude ASL.
    scene.sky.atmosphere.site_elevation_m = georef.datum_elevation_m;
    scene.sky.atmosphere.datum_z_m = georef.datum_elevation_m;
}

CompiledTile compile_tile(const fs::path& path, const KnowledgeLibrary& knowledge, std::optional<DetailPass> pass) {
    using namespace tile;
    CompiledTile t;
    auto root = json::read(path);
    t.inputs.push_back(fs::absolute(path));
    t.tile_id = root.get("tile_id", path.stem().string());
    t.seed = root.get("seed", uint64_t(42));
    auto& sensor = root.object("sensor");
    t.sensor = sensor_spec(parse_sensor_profile(sensor.get("profile", "naip")));
    t.sensor.seed = t.seed;
    if (auto altitude = sensor.find("altitude_m")) t.sensor_altitude_m = altitude->number<double>();
    if (auto mtf = sensor.find("mtf_nyquist")) {
        float response = mtf->number<float>();
        if (!(response > 0 && response <= 1)) throw std::runtime_error("Invalid sensor MTF");
        t.sensor.mtf_nyquist = response;
    }
    if (sensor.find("line_spread")) {
        const auto& data = sensor.items("line_spread");
        std::array<float, 5> taps;
        if (data.size() != taps.size() || sensor.find("mtf_nyquist"))
            throw std::runtime_error("Specify five line_spread taps or a single mtf_nyquist");
        for (size_t i = 0; i < taps.size(); ++i) taps[i] = data[i].number<float>();
        t.sensor.set_line_spread(taps);
    }
    auto calibration = [&](const char* key, Vec4& output, auto valid) {
        if (!sensor.find(key)) return;
        const auto& a = sensor.items(key);
        if (a.size() != 4 || t.sensor.profile != SensorProfile::Naip)
            throw std::runtime_error("NAIP display calibration requires four RGB/NIR values");
        auto channel = [&](int i) {
            float x = a[i].number<float>();
            if (!valid(x)) throw std::runtime_error(std::string("Invalid ") + key);
            return x;
        };
        output = {channel(0), channel(1), channel(2), channel(3)};
    };
    calibration("display_black_dn", t.sensor.display_black_dn, [](float x) { return x >= 0 && x < 255; });
    calibration("display_gamma", t.sensor.display_gamma, [](float x) { return x > 0; });
    // The measured black point already includes residual path radiance in
    // the delivered mosaic. Subtract our model's path before encoding it.
    if (sensor.find("display_black_dn")) t.sensor.atcor_strength = 1;
    auto& geo = root.object("georef");
    t.georef = {geo.get("origin_lat", 0.), geo.get("origin_lon", 0.), geo.get("datum_elevation_m", 0.),
                geo.get("crs", "")};
    auto& bounds = root.at("bounds_xy");
    t.min_xy = {bounds.at("x_min").number<float>(), bounds.at("y_min").number<float>()};
    t.max_xy = {bounds.at("x_max").number<float>(), bounds.at("y_max").number<float>()};
    if (t.max_xy.x <= t.min_xy.x || t.max_xy.y <= t.min_xy.y) throw std::runtime_error("Invalid tile bounds");
    auto& flags = root.object("detail_passes");
    if (pass)
        t.passes = {true, *pass >= DetailPass::Materials, *pass >= DetailPass::ArchitecturalDetail,
                    *pass >= DetailPass::MicroDetail};
    else
        t.passes = {flags.get("massing", true), flags.get("materials", true),
                    flags.get("architectural_detail", true), flags.get("micro_detail", true)};
    read_atmosphere(t, root);
    Builder builder{t, knowledge};
    for (auto index : {"plants/species_index.json", "materials/materials_index.json", "sources.json"}) {
        auto source = knowledge.directory() / index;
        if (fs::exists(source)) t.inputs.push_back(fs::absolute(source));
    }
    auto& lib = t.scene.materials;
    knowledge.register_materials(lib);
    auto finish = [&](std::string name, Vec3 rgb, float nir, float roughness, MicroDetailType detail) {
        if (lib.find_by_name(name)) return;
        PhysicalMaterial mat;
        mat.name = name;
        mat.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        mat.roughness = roughness;
        mat.micro_detail = detail;
        mat.bump_scale = 18;
        lib.register_material(mat);
    };
    finish("asphalt_shingle_charcoal", {.071, .065, .061}, .085, .84, MicroDetailType::ShingleRoof);
    finish("tpo_membrane", {.55, .54, .51}, .62, .69, MicroDetailType::MembraneRoof);
    finish("solar_panel", {.012, .023, .046}, .027, .16, MicroDetailType::None);
    finish("anodized_frame", {.042, .046, .049}, .064, .53, MicroDetailType::None);
    finish("road_paint", {.61, .392, .045}, .51, .77, MicroDetailType::None);
    finish("edge_paint", {.66, .65, .61}, .65, .78, MicroDetailType::None);
    finish("glazed_porcelain", {.43, .42, .38}, .47, .18, MicroDetailType::None);
    for (size_t i = 0; i < lib.size(); ++i) builder.materials.emplace(lib.get(i).name, i);
    const auto dir = fs::absolute(path).parent_path();
    read_props(builder, root);
    read_utilities(builder, root);
    read_roads(builder, root);
    read_linears(builder, root);
    terrain(builder, root, dir);
    read_ground(builder, root, dir);
    read_hydro(builder, root, dir);
    read_region(builder, root, dir);
    std::unordered_set<uint32_t> used;
    auto instance = [&](uint32_t id, std::string_view kind) -> InstanceMeta& {
        if (!id || !used.insert(id).second)
            throw std::runtime_error("Zero or duplicate instance_id " + std::to_string(id));
        auto& meta = t.instances.emplace_back();
        meta.instance_id = id;
        meta.kind = kind;
        return meta;
    };
    auto metadata = [&](const Value& v, const char* kind) -> InstanceMeta& {
        return instance(v.at("instance_id").number<uint32_t>(), kind);
    };
    auto position = [&](const InstanceMeta& meta) { return size_t(&meta - t.instances.data()); };
    if (t.passes.massing) {
        std::vector<float> cuts(t.scene.terrain.positions.size());
        if (t.passes.micro_detail) {
            auto span = t.max_xy - t.min_xy;
            builder.cell = std::max(builder.cell, std::max(span.x, span.y) / 1600.f);
            builder.cols = int(std::ceil(span.x / builder.cell));
            builder.rows = int(std::ceil(span.y / builder.cell));
            size_t cells = size_t(builder.rows) * builder.cols;
            builder.paving.assign(cells, kBand);
            builder.near = {std::vector<float>(cells, kBand), std::vector<float>(cells, kBand), std::vector<int>(cells, -1),
                            std::vector<float>(cells, kBand), std::vector<Vec2>(cells, Vec2{1, 0}), std::vector<float>(cells)};
            for (auto& pad : builder.pads)
                reserve(builder, builder.paving, pad.center - Vec2(pad.reach()), pad.center + Vec2(pad.reach()),
                        [&](Vec2 p) { return pad.outside(p); });
        }
        auto roads = t.passes.architectural_detail ? road_network(root) : RoadNetwork{};
        for (auto& r : root.items("roads")) build_road(builder, r, metadata(r, "road"), roads);
        build_junctions(builder);
        for (auto& w : root.items("waterways")) build_waterway(builder, w, metadata(w, "waterway"), cuts);
        for (size_t i = 0; i < cuts.size(); ++i) t.scene.terrain.positions[i].z -= cuts[i];
        for (auto& body : builder.hydro.bodies)
            body.meta = position(instance(body.instance_id, kHydroKinds[size_t(body.kind)]));
        build_hydro(builder);
        for (auto& b : root.items("buildings")) {
            builder.building(b, metadata(b, "building"));
            // The model adds porches and steps to the surveyed outline.
            const auto& placed = t.scene.assets.back();
            ++builder.structures;
            reserve_building(builder, b);
            reserve_model(builder, *placed.asset, placed.world_transform.relative_to({}), 0);
        }
        for (auto& p : root.items("poles")) builder.pole(p, metadata(p, "pole"));
        for (auto& line : root.items("power_lines")) builder.power_line(line, metadata(line, "power_line"));
        for (auto& line : builder.linears)
            line.meta = position(instance(line.instance_id, kLinearKinds[size_t(line.kind)]));
        build_linears(builder);
        for (auto& v : root.items("vegetation")) {
            auto& meta = metadata(v, "vegetation");
            builder.plant(v, meta);
            if (meta.height_m < 3) continue;
            auto species = knowledge.find_species(meta.species_id);
            shade(builder, prop_position(v), meta.crown_radius_m,
                  species ? species->foliage_type == "needleleaf_evergreen" || species->foliage_type == "scaleleaf_evergreen"
                          : conifer_name(meta.species_id));
        }
        if (t.passes.architectural_detail) {
            draft_models(builder, root.items("props"));
            for (auto& prop : root.items("props")) place_prop(builder, prop, metadata(prop, "prop"));
        }
        if (t.passes.micro_detail) lay_ground(builder, root, cuts);
        build_region(builder);
    }
    geom_ops::compute_normals(t.scene.terrain);
    if (!t.passes.micro_detail) {
        for (size_t i = 0; i < lib.size(); ++i) {
            auto mat = lib.get(i);
            mat.micro_detail = MicroDetailType::None;
            lib.set_material(std::move(mat));
        }
    }
    return t;
}
} // namespace sierra
