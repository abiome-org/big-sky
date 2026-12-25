#include "atcor.hpp"
#include "plugin_options.hpp"
#include "sierra/dataset.hpp"
#include "sierra/events.hpp"
#include "sierra/plugin.hpp"
#ifdef SIERRA_HAS_SCULPT
#include "sierra/sculpt.hpp"
#endif
#include "lens.hpp"

#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace {
using namespace sierra;
namespace fs = std::filesystem;
// Decides what compile_tile and the sculpt layers make.
struct Source {
    fs::path tile;
    std::optional<DetailPass> pass;
    std::vector<fs::path> sculpt_layers;
    bool operator==(const Source&) const = default;
};

struct Options {
    Source source;
    cli::PluginOptions plugins;
    fs::path out, lens, event_config, event_export;
    std::string event_kind;
    std::optional<float> event_time;
    std::vector<std::string> views;
    bool explicit_views = false;
    std::optional<float> elevation, azimuth, exposure;
    std::optional<Vec3d> position, target;
    std::string preset;
    int width = 0, height = 0, spp = 16;
    float gsd = 0;
    std::optional<double> altitude;
    std::optional<SensorProfile> profile;
    std::optional<cli::AtcorRange> atcor;
    std::optional<ColorProfile> color_profile;
    std::optional<uint64_t> seed;
    bool dataset = false, denoise = true, gpu_denoise = false, thermal = false;

    bool has_event() const { return !event_config.empty() || !event_kind.empty(); }
};

CameraSpec camera_for(const CompiledTile& t, const Options& opts, std::string_view view) {
    Vec2 size = t.max_xy - t.min_xy, center = (t.max_xy + t.min_xy) * .5f;
    float z = t.elevation(center);
    CameraSpec c;
    float gsd = opts.gsd;
    if (!gsd) {
        gsd = std::max(opts.width ? size.x / opts.width : 0, opts.height ? size.y / opts.height : 0);
        if (!gsd) gsd = .3f;
    }
    auto extent = [&](float metres) {
        double pixels = std::round(double(metres) / gsd);
        if (pixels > INT32_MAX / 4) throw std::runtime_error("Requested GSD exceeds the image size limit");
        return std::max(1, int(pixels));
    };
    c.width = opts.width ? opts.width : extent(size.x);
    c.height = opts.height ? opts.height : extent(size.y);
    c.look_at = {center.x, center.y, z};
    bool calibrated_fov = false;
    if (view != "orbital") {
        c.vfov_deg = 56;
        if (!opts.lens.empty()) calibrated_fov = load_lens_profile(c, opts.lens, opts.width, opts.height);
        if (opts.exposure) c.exposure_ev = opts.exposure;
    }
    if (view == "orbital") {
        double altitude = opts.altitude.value_or(sensor_altitude_m(t.sensor.profile, t.georef.datum_elevation_m));
        if (altitude <= z) throw std::runtime_error("Sensor altitude must exceed ground elevation");
        c.position = {center.x, center.y, altitude};
        c.up = {0, 1, 0};
        c.orthographic = true;
        c.gsd_meters = gsd;
        c.sensor_altitude_m = altitude;
    } else if (view == "oblique") {
        float span = std::min(size.x, size.y);
        c.position = {center.x + .15f * span, center.y - 1.32f * span, z + 1.60f * span};
        if (calibrated_fov) return c;
        // Fit the perspective frustum inside the finite survey footprint.
        // The lowest elevation bounds the longest corner ray to the DEM.
        float floor = z;
        for (auto p : t.scene.terrain.positions) floor = std::min(floor, p.z);
        auto forward = normalize(c.look_at - c.position).to_float();
        auto right = normalize(cross(forward, c.up)), vertical = cross(right, forward);
        float aspect = float(c.width) / c.height * c.pixel_aspect;
        float slope = .44f;
        for (float x : {-aspect, aspect})
            for (float y : {-1.f, 1.f}) {
                Vec3 corner = right * x + vertical * y;
                float lo = 0, hi = slope;
                for (int i = 0; i < 14; ++i) {
                    float mid = (lo + hi) * .5f;
                    Vec3 ray = forward + corner * mid;
                    Vec3 p = c.position.to_float() + ray * ((floor - c.position.z) / ray.z);
                    if (ray.z < 0 && std::abs(p.x - center.x) < .495f * size.x &&
                        std::abs(p.y - center.y) < .495f * size.y)
                        lo = mid;
                    else
                        hi = mid;
                }
                slope = lo;
            }
        c.vfov_deg = rad_to_deg(2 * std::atan(std::max(.05f, slope)));
    } else if (opts.position) {
        c.position = *opts.position;
        c.look_at = *opts.target;
    } else {
        // Prefer an eye point on a road near the middle of the tile.
        Vec2 eye = {center.x, center.y - .22f * size.y};
        float best = INFINITY;
        for (auto& object : t.scene.assets)
            if (object.asset->asset_name == "road") {
                for (auto p : object.asset->meshes.front().positions) {
                    float d = length(Vec2{p.x, p.y} - center);
                    if (d < best) {
                        best = d;
                        eye = {p.x, p.y};
                    }
                }
            }
        c.position = {eye.x, eye.y, t.elevation(eye) + 1.68};
        c.look_at = {eye.x, eye.y + 12, c.position.z + 1.5};
        best = INFINITY;
        for (auto& object : t.scene.assets)
            if (object.asset->asset_name == "building") {
                AABB bounds;
                for (auto p : object.asset->meshes.front().positions) bounds.expand(p);
                Vec3 target = object.world_transform.relative_to({}).transform_point(bounds.center());
                float d = length(Vec2{target.x, target.y} - eye);
                if (d > 4 && d < best) {
                    best = d;
                    c.look_at = Vec3d(target);
                }
            }
    }
    return c;
}

void capture(const CompiledTile& t, const Options& opts, const std::string& view, SceneCache& cache) {
    auto camera = camera_for(t, opts, view);
    bool orbital = view == "orbital";
    RenderOptions ro;
    ro.spp = opts.spp;
    ro.denoise = opts.denoise;
    ro.gpu_denoise = opts.gpu_denoise;
    ro.max_bounces = 4;
    ro.render_nir = orbital;
    ro.render_thermal = opts.thermal;
    ro.seed = t.seed;
    ro.measure_visibility = opts.dataset;
    auto image = render_scene(t.scene, camera, ro, &cache);
    auto rgb = opts.out / (view + "_rgb.png");
    const auto& sensor = t.sensor;
    if (orbital) {
        auto bands = apply_satellite_sensor(image, sensor);
        if (!save_satellite_rgb_png(rgb, bands) || !save_satellite_cir_png(opts.out / "orbital_cir.png", bands) ||
            !save_ndvi_png(opts.out / "orbital_ndvi.png", bands))
            throw std::runtime_error("Cannot save orbital composites");
    } else {
        if (!camera.exposure_ev)
            camera.exposure_ev = metered_exposure(image.denoised_hdr, dot(image.panel_radiance.xyz(), {.2126f, .7152f, .0722f}));
        if (!save_beauty_png(rgb, image.denoised_hdr, image.width, image.height, *camera.exposure_ev))
            throw std::runtime_error("Cannot save " + rgb.string());
    }
    if (opts.thermal && !image.thermal_k.empty()) {
        if (!save_thermal_png(opts.out / (view + "_thermal.png"), image.thermal_k, image.width, image.height))
            throw std::runtime_error("Cannot save thermal output");
    }
    if (opts.dataset) {
        auto dir = opts.views.front() == view ? opts.out : opts.out / view;
        export_dataset(dir, rgb.lexically_relative(dir).string(), t, image, camera, ro,
                       orbital ? &sensor : nullptr);
    }
    std::cout << rgb << " " << image.width << 'x' << image.height << ", " << image.root_instances
              << " placements, BVH " << image.build_ms << " ms, trace " << image.trace_ms << " ms, denoise "
              << image.denoise_ms << " ms\n";
}

void run_plugin_event(CompiledTile& tile, const KnowledgeLibrary& knowledge,
                      const std::string& kind, const fs::path& config_path,
                      std::optional<float> time_override) {
    ensure_plugin("science");
    const auto* plug = active_plugin();
    if (!plug || !plug->run_tile_event)
        throw std::runtime_error("--event requires the science plugin (pass --plugin science.so)");
    std::string config_json;
    if (!config_path.empty()) {
        std::ifstream in(config_path);
        if (!in) throw std::runtime_error("Cannot open " + config_path.string());
        std::ostringstream ss;
        ss << in.rdbuf();
        config_json = ss.str();
    }
    std::string summary;
    const float* t_ptr = time_override ? &*time_override : nullptr;
    if (!plug->run_tile_event(&tile, &knowledge, kind.empty() ? nullptr : kind.c_str(),
                              config_json.empty() ? nullptr : config_json.c_str(), t_ptr, &summary))
        throw std::runtime_error(summary.empty() ? "Science plugin event failed" : summary);
    if (!summary.empty()) std::cout << summary << "\n";
}

void export_event_fields(const fs::path& dir, const CompiledTile& tile) {
    if (!tile.event_field || tile.event_field->empty()) return;
    fs::create_directories(dir);
    const auto& f = *tile.event_field;
    auto dump = [&](const char* name, const std::vector<float>& grid) {
        if (!grid.empty()) save_event_grid_f32(dir / name, grid);
    };
    dump("burn_severity.f32", f.burn_severity);
    dump("fire_arrival_s.f32", f.fire_arrival_s);
    dump("fireline_intensity_kw_m.f32", f.fireline_intensity_kw_m);
    dump("flame_length_m.f32", f.flame_length_m);
    dump("char_temp_k.f32", f.char_temp_k);
    dump("ash_cover.f32", f.ash_cover);
    dump("water_depth_m.f32", f.water_depth_m);
    dump("water_vel_x.f32", f.water_vel_x);
    dump("water_vel_y.f32", f.water_vel_y);
    dump("water_turbidity.f32", f.water_turbidity);
    dump("wetness.f32", f.wetness);
    dump("snow_depth_m.f32", f.snow_depth_m);
    dump("hail_cover.f32", f.hail_cover);
    dump("wind_x.f32", f.wind_x);
    dump("wind_y.f32", f.wind_y);
    dump("debris_cover.f32", f.debris_cover);

    std::ofstream meta(dir / "event_summary.json");
    meta << std::setprecision(9)
         << R"({"rows":)" << f.rows << R"(,"cols":)" << f.cols
         << R"(,"bounds_xy":{"x_min":)" << f.min_xy.x << R"(,"y_min":)" << f.min_xy.y
         << R"(,"x_max":)" << f.max_xy.x << R"(,"y_max":)" << f.max_xy.y << "}}\n";
}
constexpr auto usage =
    "sierra_tile --tile FILE --out DIR [--views orbital,oblique,street] [--dataset] [--no-denoise]\n"
    "  [--pass massing|materials|detail|micro] [--gsd METRES] [--altitude METRES_ASL]\n"
    "  [--sensor-profile naip|satellite|drone] (overrides tile sensor.profile)\n"
    "  [--atcor FRACTION|MIN..MAX] (atmospheric haze and tint removed from orbital displays)\n"
    "  [--color-profile natural|maxar|maxar-pan] (look of orbital displays)\n"
    "  [--seed N] (overrides tile seed for sensor noise and atcor range draws)\n"
    "  [--lens-profile FILE.json] [--exposure EV] (oblique and street views)\n"
    "  [--cam-pos X,Y,Z --cam-look X,Y,Z] (street pose, local XY and elevation ASL)\n"
    "  [--width W --height H --spp N] [--sun-elev DEG --sun-azim DEG]\n"
    "  [--atmo-preset alpine|rural|inversion|smoke|cloudy|fog|marine|legacy|...]\n"
    "  (orbital views leave the tile's own clouds out unless it sets clouds_in_orbital)\n"
    "  [--sculpt FILE.sierra_sculpt.json] (may be repeated)\n"
    "  [--event wildfire|flood|storm] [--event-config FILE.json] [--event-time SEC]\n"
    "  [--event-export DIR] [--thermal]\n"
    "  [--gpu-denoise] (on an NVIDIA GPU, faster but not bit-identical to the CPU)\n"
    "Default view is orbital (north-up) at 0.30 m with the NAIP profile.\n"
    "Explicit dimensions without GSD fit the tile.\n"
    "--next starts another render with options of its own. Renders of the same tile compile it once.\n"
    "The first view's dataset goes in DIR and additional labels in DIR/<view>/.\n";

Options parse_options(std::span<char*> args) {
    Options opts;
    for (size_t i = 0; i < args.size(); ++i) {
        std::string_view arg = args[i];
        auto value = [&]() -> std::string_view {
            if (++i == args.size()) throw std::invalid_argument("Missing value for " + std::string(arg));
            return args[i];
        };
        auto number = [&]<class T>(T& n, bool positive = true) {
            auto s = value();
            auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
            if (ec != std::errc{} || end != s.data() + s.size() || !std::isfinite(n) || (positive && n <= 0))
                throw std::invalid_argument("Invalid value for " + std::string(arg));
        };
        if (arg == "--tile")
            opts.source.tile = value();
        else if (arg == "--lens-profile")
            opts.lens = value();
        else if (arg == "--exposure")
            number(opts.exposure.emplace(), false);
        else if (arg == "--cam-pos")
            opts.position = parse_position(value());
        else if (arg == "--cam-look")
            opts.target = parse_position(value());
        else if (arg == "--out")
            opts.out = value();
        else if (arg == "--width")
            number(opts.width);
        else if (arg == "--height")
            number(opts.height);
        else if (arg == "--spp")
            number(opts.spp);
        else if (arg == "--gsd")
            number(opts.gsd);
        else if (arg == "--altitude")
            number(opts.altitude.emplace());
        else if (arg == "--sensor-profile")
            opts.profile = parse_sensor_profile(value());
        else if (arg == "--atcor")
            opts.atcor = cli::parse_atcor(value());
        else if (arg == "--color-profile")
            opts.color_profile = parse_color_profile(value());
        else if (arg == "--seed")
            number(opts.seed.emplace(), false);
        else if (arg == "--sun-elev")
            number(opts.elevation.emplace(), false);
        else if (arg == "--sun-azim")
            number(opts.azimuth.emplace(), false);
        else if (arg == "--atmo-preset")
            opts.preset = value();
        else if (arg == "--sculpt")
            opts.source.sculpt_layers.emplace_back(value());
        else if (arg == "--event")
            opts.event_kind = value();
        else if (arg == "--event-config")
            opts.event_config = value();
        else if (arg == "--event-export")
            opts.event_export = value();
        else if (arg == "--event-time")
            number(opts.event_time.emplace(), false);
        else if (arg == "--thermal")
            opts.thermal = true;
        else if (arg == "--dataset")
            opts.dataset = true;
        else if (arg == "--no-denoise")
            opts.denoise = false;
        else if (arg == "--gpu-denoise")
            opts.gpu_denoise = true;
        else if (arg == "--pass") {
            auto pass = value();
            if (pass == "massing")
                opts.source.pass = DetailPass::Massing;
            else if (pass == "materials")
                opts.source.pass = DetailPass::Materials;
            else if (pass == "detail")
                opts.source.pass = DetailPass::ArchitecturalDetail;
            else if (pass == "micro")
                opts.source.pass = DetailPass::MicroDetail;
            else
                throw std::invalid_argument("Unknown pass " + std::string(pass));
        } else if (arg == "--views") {
            opts.explicit_views = true;
            auto names = value();
            while (true) {
                auto comma = names.find(',');
                auto view = names.substr(0, comma);
                if (view != "orbital" && view != "oblique" && view != "street")
                    throw std::invalid_argument("Unknown view " + std::string(view));
                opts.views.emplace_back(view);
                if (comma == names.npos) break;
                names.remove_prefix(comma + 1);
            }
        } else if (!opts.plugins.parse(arg,value))
            throw std::invalid_argument("Unknown flag " + std::string(arg));
    }
    if (opts.source.tile.empty() || (opts.out.empty() && opts.event_export.empty()))
        throw std::invalid_argument("Specify --tile FILE and --out DIR (or --event-export DIR)");
    if (opts.views.empty() && opts.event_export.empty()) opts.views.push_back("orbital");
    if ((!opts.lens.empty() || opts.exposure) && !opts.views.empty() &&
        std::all_of(opts.views.begin(), opts.views.end(), [](auto& v) { return v == "orbital"; }))
        throw std::invalid_argument("--lens-profile and --exposure require a perspective view");
    if ((opts.position || opts.target) && (!opts.position || !opts.target ||
        std::find(opts.views.begin(), opts.views.end(), "street") == opts.views.end()))
        throw std::invalid_argument("Use --cam-pos and --cam-look together with a street view");
    return opts;
}

CompiledTile load(const Source& source, const KnowledgeLibrary& knowledge) {
    auto tile = compile_tile(source.tile, knowledge, source.pass);
    if (!source.sculpt_layers.empty()) {
#ifdef SIERRA_HAS_SCULPT
        for (const auto& layer_path : source.sculpt_layers)
            apply_sculpt_layer(tile, SculptLayer::load(layer_path));
#else
        throw std::runtime_error("--sculpt requires building with the sculpt track enabled");
#endif
    }
    return tile;
}

void render_views(CompiledTile& tile, Options opts, const KnowledgeLibrary& knowledge, SceneCache& cache) {
    if (opts.seed) {
        tile.seed = *opts.seed;
        tile.sensor.seed = *opts.seed;
    }
    if (opts.profile && *opts.profile != tile.sensor.profile) {
        tile.sensor = sensor_spec(*opts.profile);
        tile.sensor.seed = tile.seed;
        tile.sensor_altitude_m.reset();
    }
    if (opts.atcor) tile.sensor.atcor_strength = opts.atcor->sample(tile.sensor.seed);
    if (opts.color_profile) tile.sensor.color_profile = *opts.color_profile;
    if (!opts.altitude) opts.altitude = tile.sensor_altitude_m;
    if (!opts.preset.empty()) tile.set_atmosphere(opts.preset);
    opts.plugins.apply(tile.scene.sky.atmosphere);
    if (opts.elevation) tile.scene.sky.sun_elevation_deg = *opts.elevation;
    if (opts.azimuth) tile.scene.sky.sun_azimuth_deg = *opts.azimuth;
    if (opts.has_event()) {
        run_plugin_event(tile, knowledge, opts.event_kind, opts.event_config, opts.event_time);
        cache.clear();
    }
    if (!opts.event_export.empty()) export_event_fields(opts.event_export, tile);
    if (!opts.views.empty()) {
        fs::create_directories(opts.out);
        auto& air = tile.scene.sky.atmosphere;
        const AtmosphereSpec weather = air;
        AtmosphereSpec clear = weather;
        clear.cumulus_coverage = clear.cirrus_od = 0;
        const bool overflown_clouds = tile.clouds_in_orbital || opts.plugins.clouds || !opts.preset.empty();
        for (auto& view : opts.views) {
            air = view == "orbital" && !overflown_clouds ? clear : weather;
            if (air.has_clouds()) {
                ensure_plugin("science");
                if (auto plugin = active_plugin(); !plugin || !plugin->create_clouds)
                    std::cerr << "sierra_tile: no clouds in the " << view << " view without the science plugin\n";
            }
            bool calibrated = view != "orbital" && !opts.lens.empty();
            if (calibrated) tile.inputs.push_back(fs::absolute(opts.lens));
            capture(tile, opts, view, cache);
            if (calibrated) tile.inputs.pop_back();
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    std::span args(argv + 1, argv + argc);
    if (std::ranges::find(args, std::string_view("--help")) != args.end()) {
        std::cout << usage << cli::plugin_usage;
        return 0;
    }
    std::vector<Options> renders;
    for (auto begin = args.begin();; ++begin) {
        auto end = std::find(begin, args.end(), std::string_view("--next"));
        renders.push_back(parse_options({begin, end}));
        if ((begin = end) == args.end()) break;
    }
    KnowledgeLibrary knowledge;
    for (auto next = renders.begin(); next != renders.end();) {
        const auto& source = next->source;
        auto tile = load(source, knowledge);
        const std::tuple original{tile.seed, tile.sensor, tile.sensor_altitude_m, tile.atmosphere_preset, tile.scene.sky};
        SceneCache cache;
        bool reusable = true;
        do {
            std::tie(tile.seed, tile.sensor, tile.sensor_altitude_m, tile.atmosphere_preset, tile.scene.sky) = original;
            render_views(tile, *next, knowledge, cache);
            reusable = !next->has_event(); // An event changes the ground and what stands on it.
        } while (++next != renders.end() && reusable && next->source == source);
    }
} catch (const std::exception& error) {
    std::cerr << "sierra_tile: " << error.what() << '\n';
    return 1;
}
