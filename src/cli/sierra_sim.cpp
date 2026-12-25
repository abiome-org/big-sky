#include "sierra/physics.hpp"
#include "sierra/geom_ops.hpp"
#ifdef SIERRA_HAS_SCULPT
#include "sierra/sculpt.hpp"
#endif
#include "lens.hpp"

#include "atcor.hpp"
#include "sierra/dataset.hpp"
#include "sierra/plugin.hpp"
#include "../core/json.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>
#include <utility>

using namespace sierra;
using namespace sierra::physics;
using json::Value;
namespace fs = std::filesystem;
namespace {
std::string stem(const std::string& s) {
    if (s.empty() || s.find('\0') != s.npos || fs::path(s).filename() != s || s == "." || s == "..")
        throw std::invalid_argument("Expected frame basename");
    return s;
}
using Keys = std::initializer_list<std::string_view>;
void check_keys(const Value& object, std::string_view path, Keys keys, Keys common = {}) {
    for (const auto& [key, value] : object.as<Value::Object>())
        if (std::find(keys.begin(), keys.end(), key) == keys.end() &&
            std::find(common.begin(), common.end(), key) == common.end())
            throw std::invalid_argument("Unknown scenario key " + std::string(path) + key);
}

struct Capture {
    std::vector<std::string> views{"perspective"};
    int width = 0, height = 0;
    float gsd = 0;
    std::optional<double> altitude;
    std::optional<SensorProfile> profile;
    std::optional<bool> toa;
    std::optional<cli::AtcorRange> atcor;
    std::optional<ColorProfile> color_profile;
    bool render = true, thermal = false, cir = false, dataset = false, raw = false, post_fire = false;
    // Empty names request the default basename for this frame.
    std::optional<std::string> fields, flow;

    void read(const Value& v) {
        if (v.find("view") && v.find("views")) throw std::invalid_argument("Choose view or views");
        if (auto view = v.find("view")) views = {view->as<std::string>()};
        if (v.find("views")) {
            views.clear();
            for (auto& item : v.items("views")) {
                auto& name = item.as<std::string>();
                if (std::find(views.begin(), views.end(), name) != views.end())
                    throw std::invalid_argument("Duplicate view " + name);
                views.push_back(name);
            }
            if (views.empty()) throw std::invalid_argument("Empty views");
        }
        for (auto& view : views)
            if (view != "orbital" && view != "oblique" && view != "street" && view != "perspective")
                throw std::invalid_argument("Unknown view " + view);
        width = v.get("width", width);
        height = v.get("height", height);
        gsd = v.get("gsd", gsd);
        if (auto x = v.find("altitude")) altitude = x->number<double>();
        if (auto x = v.find("sensor_profile")) profile = parse_sensor_profile(x->as<std::string>());
        if (auto x = v.find("toa")) toa = x->as<bool>();
        if (auto x = v.find("color_profile")) color_profile = parse_color_profile(x->as<std::string>());
        if (auto x = v.find("atcor")) {
            if (auto arr = std::get_if<Value::Array>(&x->data)) {
                if (arr->size() != 2) throw std::invalid_argument("atcor range must be [min, max]");
                atcor = cli::AtcorRange{(*arr)[0].number<float>(), (*arr)[1].number<float>()};
            } else {
                float val = x->number<float>();
                atcor = cli::AtcorRange{val, val};
            }
        }
        if ((v.find("width") && width <= 0) || (v.find("height") && height <= 0) ||
            (v.find("gsd") && gsd <= 0) || (altitude && *altitude <= 0) ||
            (atcor && (!std::isfinite(atcor->min) || !std::isfinite(atcor->max) ||
                       atcor->min < 0 || atcor->max > 1 || atcor->min > atcor->max)))
            throw std::invalid_argument("Invalid image dimensions, GSD, altitude or atcor");
        render = v.get("render", render);
        thermal = v.get("thermal", thermal);
        cir = v.get("cir", cir);
        dataset = v.get("dataset", dataset);
        raw = v.get("raw_reflectance", raw);
        post_fire = v.get("post_fire", post_fire);
        auto output = [&](const char* key, std::optional<std::string>& dest) {
            if (auto x = v.find(key)) {
                if (auto flag = std::get_if<bool>(&x->data)) {
                    if (*flag) dest.emplace();
                    else dest.reset();
                } else dest = stem(x->as<std::string>());
            }
        };
        output("flow", flow);
        output("export_fields", fields);
    }
};

void validate_scenario(const Value& v) {
    Keys common = {"render", "eye", "target", "vfov", "width", "height", "wind", "wind_speed_mps",
                   "wind_dir_from_deg", "ice_m", "thermal", "cir", "flow", "view", "views", "gsd",
                   "altitude", "sensor_profile", "toa", "atcor", "color_profile", "dataset", "raw_reflectance",
                   "export_fields", "post_fire", "ignition_lines", "ignitions", "ignition_points", "burn_buildings"};
    check_keys(v, "", {"schema_version", "seed", "threads", "region", "air_spacing", "surface_spacing",
                       "air_height_m", "smoke", "smoke_spacing", "mixing_height_m",
                       "air", "water", "fire", "structures", "buildings_block_flow", "open_boundaries",
                       "generate_water_mesh", "young_pa", "rupture_pa", "yield_pa", "consistency",
                       "exponent", "erodibility", "settling_mps", "manning", "rain_mm_hr", "snow_mm_hr",
                       "char_rate_m_s", "brands_per_m2_s", "solar_w_m2", "pressure_iterations", "snow_kg_m2",
                       "break_n", "initial_burn", "water_sources", "inflows", "bodies", "storm",
                       "sun_elevation", "sun_azimuth", "atmosphere", "clouds", "cloud_od", "cloud_base",
                       "cloud_depth", "cloud_scale", "cloud_seed", "cirrus", "fine_fuel_moisture",
                       "live_fuel_moisture", "spot_probability", "enable_spotting", "enable_crown_fire",
                       "enable_structure_burn", "spread_scale", "severity_scale", "spp", "bounces", "denoise", "gpu_denoise",
                       "exposure", "dt", "frames", "frame", "count", "telemetry", "interval"}, common);
    check_keys(v.object("region"), "region.", {"min", "max"});
    check_keys(v.object("storm"), "storm.", {"kind", "gust_factor", "precip_rate_mm_hr", "lightning_intensity",
                                             "hail_fraction", "enable_windthrow", "enable_puddles"});
    auto validate = [&](const Value& item, std::string path) {
        if (!path.empty()) check_keys(item, path, {"name", "advance"}, common);
        Capture{}.read(item);
        if (item.get("wind_speed_mps", 0.f) < 0) throw std::invalid_argument("Negative wind speed");
        item.get("wind_dir_from_deg", 0.f);
        for (auto& line : item.items("ignition_lines")) {
            check_keys(line, path + "ignition_lines.", {"points", "radius"});
            if (line.items("points").size() < 2 || line.at("radius").number<float>() <= 0)
                throw std::invalid_argument("Ignition lines require two or more points and positive radius");
            for (auto& point : line.items("points")) {
                auto& xy = point.as<Value::Array>();
                if (xy.size() != 2) throw std::invalid_argument("Expected [x,y] ignition point");
                for (auto& coord : xy) coord.number<float>();
            }
        }
        size_t idx = 0;
        for (const auto& ignition : item.items("ignitions"))
            check_keys(ignition, path + "ignitions[" + std::to_string(idx++) + "].",
                       {"x", "y", "radius", "char_m"});
        for (const auto& pt : item.items("ignition_points")) {
            auto& xy = pt.as<Value::Array>();
            if (xy.size() != 2) throw std::invalid_argument("Expected [x,y] ignition point");
            for (auto& coord : xy) coord.number<float>();
        }
        for (const auto& id : item.items("burn_buildings")) id.number<uint32_t>();
    };
    validate(v, "");
    validate(v.object("frame"), "frame.");
    size_t i = 0;
    for (auto& frame : v.items("frames")) validate(frame, "frames[" + std::to_string(i++) + "].");
    auto array = [&](std::string_view name, Keys keys) {
        size_t i = 0;
        for (const auto& item : v.items(name))
            check_keys(item, std::string(name) + "[" + std::to_string(i++) + "].", keys);
    };
    array("water_sources", {"center", "velocity", "half", "sediment", "depth"});
    array("inflows", {"center", "radius", "depth", "velocity", "sediment"});
    array("bodies", {"position", "half", "yaw", "pitch", "velocity", "angular_velocity", "mass", "instance_id"});
}

Vec3 vector3(const Value& value) {
    auto& a = value.as<Value::Array>();
    if (a.size() != 3) throw std::invalid_argument("Expected three coordinates");
    return {a[0].number<float>(), a[1].number<float>(), a[2].number<float>()};
}
Vec3 vector3(const Value& obj, std::string_view key, Vec3 fallback) {
    auto v = obj.find(key);
    return v ? vector3(*v) : fallback;
}
Vec3 wind_for(const Value& v, Vec3 wind) {
    wind = vector3(v, "wind", wind);
    if (!v.find("wind_speed_mps") && !v.find("wind_dir_from_deg")) return wind;
    float speed = v.get("wind_speed_mps", length(Vec2{wind.x, wind.y}));
    float angle = v.find("wind_dir_from_deg") ? deg_to_rad(v.at("wind_dir_from_deg").number<float>())
                                               : std::atan2(-wind.x, -wind.y);
    return {-speed * std::sin(angle), -speed * std::cos(angle), wind.z};
}
WorldConfig config(const Value& v) {
    WorldConfig c;
    c.seed = v.get("seed", uint64_t(42));
    c.threads = v.get("threads", 0);
    if (c.threads < 0 || c.threads > 512) throw std::invalid_argument("threads outside 0..512");
    c.wind = wind_for(v, c.wind);
    if (auto r = v.find("region")) c.region = AABB{vector3(r->at("min")), vector3(r->at("max"))};
    c.surface_spacing = v.get("surface_spacing", 0.f);
    c.air_spacing = v.get("air_spacing", 0.f);
    c.air_height_m = v.get("air_height_m", c.air_height_m);
    if (!(c.air_height_m > 0))
        throw std::invalid_argument("Invalid air_height_m");
    c.simulate_smoke = v.get("smoke", true);
    c.smoke.spacing_m = v.get("smoke_spacing", c.smoke.spacing_m);
    c.smoke.mixing_height_m = v.get("mixing_height_m", c.smoke.mixing_height_m);
    c.wood.young_pa = v.get("young_pa", c.wood.young_pa);
    c.wood.rupture_pa = v.get("rupture_pa", c.wood.rupture_pa);
    c.simulate_air = v.get("air", true);
    c.simulate_water = v.get("water", true);
    c.simulate_fire = v.get("fire", true);
    c.simulate_structures = v.get("structures", true);
    c.smoke_from_surface = !c.simulate_air && v.find("smoke") && v.at("smoke").as<bool>();
    c.buildings_block_flow = v.get("buildings_block_flow", true);
    c.generate_water_mesh = v.get("generate_water_mesh", true);
    if (auto s = v.find("storm")) {
        const auto& st = s->as<Value::Object>();
        (void)st;
        c.storm.active = true;
        c.storm.kind = s->get("kind", std::string("thunderstorm"));
        c.storm.gust_factor = s->get("gust_factor", 1.45f);
        c.storm.precip_rate_mm_hr = s->get("precip_rate_mm_hr", 48.f);
        c.storm.lightning_intensity =
            s->get("lightning_intensity", c.storm.kind == "thunderstorm" ? .85f : 0.f);
        c.storm.hail_fraction = s->get("hail_fraction", c.storm.kind == "hailstorm" ? .65f : 0.f);
        c.storm.enable_windthrow = s->get("enable_windthrow", true);
        c.storm.enable_puddles = s->get("enable_puddles", true);
    }
    c.terrain_contacts = !c.surface_only() || !v.items("bodies").empty();
    return c;
}
void ignite_sources(const Value& v, PhysicsWorld& world) {
    auto& water = world.water();
    auto& fire = world.fire();
    for (auto& line : v.items("ignition_lines")) {
        float radius = line.at("radius").number<float>();
        auto& points = line.items("points");
        auto point = [&](size_t k) {
            auto& xy = points[k].as<Value::Array>();
            return Vec2{xy[0].number<float>(), xy[1].number<float>()};
        };
        for (size_t k = 1; k < points.size(); ++k) {
            Vec2 a = point(k - 1), d = point(k) - a;
            float length2 = dot(d, d);
            for (int i = 0; i < int(water.cells.size()); ++i) {
                Vec2 q = water.point(i) - a;
                float t = length2 > 0 ? saturate(dot(q, d) / length2) : 0;
                if (length(q - d * t) <= radius) fire.ignite(i);
            }
        }
    }
    for (auto& ignition : v.items("ignitions")) {
        Vec2 p{ignition.at("x").number<float>(), ignition.at("y").number<float>()};
        float radius = ignition.get("radius", 0.f);
        int id = water.locate(p);
        if (id < 0) throw std::invalid_argument("Ignition outside domain");
        for (int j = 0; j < int(fire.fuels.size()); ++j)
            if (j == id || length(water.point(j) - p) < radius) {
                fire.ignite(j);
                fire.fuels[j].char_m = ignition.get("char_m", 0.f);
            }
    }
    for (auto& pt : v.items("ignition_points")) {
        auto& xy = pt.as<Value::Array>();
        Vec2 p{xy[0].number<float>(), xy[1].number<float>()};
        int id = water.locate(p);
        if (id < 0) throw std::invalid_argument("Ignition outside domain");
        fire.ignite(id);
    }
    for (auto& id : v.items("burn_buildings")) {
        auto it = std::find_if(fire.structures.begin(), fire.structures.end(),
                               [&](auto& s) { return s.instance_id == id.number<uint32_t>(); });
        if (it == fire.structures.end() || it->footprint.empty())
            throw std::invalid_argument("Building outside domain or no resolved roof");
        fire.ignite(it->footprint.front());
    }
}
void initialize(const Value& v, PhysicsWorld& world) {
    auto& water = world.water();
    auto& fire = world.fire();
    auto& r = water.rheology;
    r.yield_pa = v.get("yield_pa", 0.f);
    r.consistency = v.get("consistency", 0.f);
    r.exponent = v.get("exponent", 1.f);
    r.erodibility = v.get("erodibility", r.erodibility);
    r.settling_mps = v.get("settling_mps", r.settling_mps);
    r.manning = v.get("manning", r.manning);
    water.rain_mm_hr = v.get("rain_mm_hr", water.rain_mm_hr);
    water.snow_mm_hr = v.get("snow_mm_hr", water.snow_mm_hr);
    water.open_boundaries = v.get("open_boundaries", water.open_boundaries);
    float moisture = v.get("fine_fuel_moisture", .06f);
    fire.live_fuel_moisture = v.get("live_fuel_moisture", fire.live_fuel_moisture);
    fire.spot_probability = v.get("spot_probability", fire.spot_probability);
    fire.enable_spotting = v.get("enable_spotting", fire.enable_spotting);
    fire.enable_crown_fire = v.get("enable_crown_fire", fire.enable_crown_fire);
    fire.enable_structure_burn = v.get("enable_structure_burn", fire.enable_structure_burn);
    fire.spread_scale = v.get("spread_scale", 1.f);
    fire.severity_scale = v.get("severity_scale", 1.f);
    if (moisture < .01f || moisture > .35f || fire.live_fuel_moisture < .1f || fire.live_fuel_moisture > 3.f ||
        fire.spot_probability < 0.f || fire.spot_probability > 1.f ||
        fire.spread_scale <= 0 || fire.severity_scale <= 0)
        throw std::invalid_argument("Invalid fuel moisture, spot probability, spread scale or severity scale");
    // Preserve the local live-fuel increment inferred from measured reflectance.
    for (auto& f : fire.fuels)
        if (f.structure < 0) f.moisture += moisture - .06f;
    fire.char_rate_m_s = v.get("char_rate_m_s", fire.char_rate_m_s);
    fire.brands_per_m2_s = v.get("brands_per_m2_s", fire.brands_per_m2_s);
    fire.solar_w_m2 = v.get("solar_w_m2", fire.solar_w_m2);
    world.air().pressure_iterations = v.get("pressure_iterations", world.air().pressure_iterations);
    world.structures().snow_kg_m2 = v.get("snow_kg_m2", 0.f);
    for (auto& c : world.structures().cables) c.break_n = v.get("break_n", c.break_n);
    if (auto burn = v.find("initial_burn")) {
        float severity = saturate(burn->number<float>());
        for (auto& f : fire.fuels)
            if (f.kg_m2 > 0 && f.structure < 0) f.consumed = severity;
        water.field.burn_severity.resize(water.cells.size());
        for (size_t i = 0; i < fire.fuels.size(); ++i) water.field.burn_severity[i] = fire.fuels[i].consumed;
    }
    for (auto& p : v.items("water_sources")) {
        auto origin = vector3(p.at("center"));
        auto velocity = vector3(p, "velocity", {});
        auto half = vector3(p, "half", Vec3(INFINITY));
        float sediment = p.get("sediment", 0.f);
        for (int i = 0; i < int(water.cells.size()); ++i) {
            auto xy = water.point(i);
            if (water.solid[i] || std::abs(xy.x - origin.x) > half.x || std::abs(xy.y - origin.y) > half.y)
                continue;
            auto& cell = water.cells[i];
            cell.depth = std::max(0.f, p.get("depth", origin.z - water.ground(i)));
            cell.momentum = Vec2{velocity.x, velocity.y} * cell.depth;
            cell.suspended = sediment * cell.depth;
        }
    }
    for (auto& in : v.items("inflows")) {
        auto& c = in.at("center").as<Value::Array>();
        if (c.size() != 2) throw std::invalid_argument("Expected [x,y] inflow center");
        HydroInflow src;
        src.center = {c[0].number<float>(), c[1].number<float>()};
        src.radius_m = in.get("radius", 8.f);
        src.depth_m = in.get("depth", 1.5f);
        if (auto vel = in.find("velocity")) {
            auto& va = vel->as<Value::Array>();
            if (va.size() != 2) throw std::invalid_argument("Expected [vx,vy] inflow velocity");
            src.velocity = {va[0].number<float>(), va[1].number<float>()};
        }
        src.sediment = in.get("sediment", 0.f);
        water.inflows.push_back(src);
    }
    for (auto& p : v.items("bodies")) {
        RigidBody b;
        b.position = vector3(p.at("position"));
        b.half = vector3(p, "half", b.half);
        b.orientation =
            Mat4::rotation_z(deg_to_rad(p.get("yaw", 0.f))) * Mat4::rotation_y(deg_to_rad(p.get("pitch", 0.f)));
        b.velocity = vector3(p, "velocity", {});
        b.angular_velocity = vector3(p, "angular_velocity", {});
        b.mass = p.get("mass", 540 * 8 * b.half.x * b.half.y * b.half.z);
        b.instance_id = p.get("instance_id", uint32_t(0x80000000u + world.rigid().bodies.size()));
        world.rigid().add(b);
    }
    ignite_sources(v, world);
}
void write_flow(const fs::path& out, const std::string& name, const RenderResult& image, const FlowAOV& flow) {
    std::vector<Vec3> vis(flow.pixels.size());
    std::vector<float> packed;
    packed.reserve(6 * vis.size());
    for (size_t i = 0; i < vis.size(); ++i) {
        auto p = flow.pixels[i];
        auto v = flow.scene_m[i];
        packed.insert(packed.end(), {p.x, p.y, v.x, v.y, v.z, float(flow.valid[i])});
        if (!flow.valid[i]) continue;
        float angle = std::atan2(p.y, p.x);
        float magnitude = std::min(1.f, std::log1p(length(p)) * .22f);
        Vec3 color{std::cos(angle), std::cos(angle - kTwoPi / 3), std::cos(angle + kTwoPi / 3)};
        vis[i] = Vec3(.003f) + pow_v((color + Vec3(1)) * .5f, 2) * magnitude;
    }
    if (!save_beauty_png((out / (name + ".png")).string(), vis, image.width, image.height) ||
        !save_event_grid_f32(out / (name + ".f32"), packed))
        throw std::runtime_error("Cannot write motion output");
}
void telemetry(std::ostream& out, const std::string& name, PhysicsWorld& w, int steps, double seconds,
               const Snapshot& state) {
    auto& f = w.fire();
    auto& s = w.structures();
    int broken = 0, burning = 0, collapsed = 0;
    float max_tension = 0;
    for (auto& c : s.cables) {
        broken += c.split >= 0;
        max_tension = std::max(max_tension, c.support_tension_n);
    }
    for (auto& b : f.structures) {
        burning += b.fuel.arrival >= 0;
        collapsed += b.collapsed;
    }
    float erosion = 0, deposition = 0, speed = 0;
    for (auto& c : w.water().cells) {
        erosion = std::min(erosion, c.bed_change);
        deposition = std::max(deposition, c.bed_change);
        speed = std::max(speed, length(c.velocity()));
    }
    auto vector = [&](Vec3 p) { out << '[' << p.x << ',' << p.y << ',' << p.z << ']'; };
    out << std::setprecision(9) << "{\"frame\":" << json::quote(name) << ",\"time_s\":" << w.time_s()
        << ",\"steps\":" << steps << ",\"simulation_s\":" << seconds
        << ",\"ms_per_step\":" << (steps ? 1000 * seconds / steps : 0)
        << ",\"divergence_rms\":" << w.air().divergence_rms()
        << ",\"burning_buildings\":" << burning
        << ",\"collapsed_buildings\":" << collapsed << ",\"radiant_ignitions\":" << f.radiant_ignitions
        << ",\"airborne_brands\":" << f.brands.size() << ",\"spot_ignitions\":" << f.spot_ignitions
        << ",\"fractures\":" << s.fractures << ",\"broken_cables\":" << broken
        << ",\"max_support_n\":" << max_tension << ",\"rigid_bodies\":" << w.rigid().bodies.size()
        << ",\"water_m3\":" << w.water().water_volume() << ",\"sediment_m3\":" << w.water().sediment_volume()
        << ",\"bed_min_m\":" << erosion << ",\"bed_max_m\":" << deposition << ",\"max_water_mps\":" << speed
        << ",\"motion\":[";
    bool first = true;
    for (auto& m : state.instances)
        if (length_sq(m.angular) + length_sq(m.linear) > 1e-12f) {
            if (!first) out << ',';
            first = false;
            out << "{\"id\":" << m.id << ",\"center\":";
            vector(m.center);
            out << ",\"linear\":";
            vector(m.linear);
            out << ",\"angular\":";
            vector(m.angular);
            out << '}';
        }
    out << "]}" << std::flush;
}
void weather(CompiledTile& tile, const Value& v) {
    if (auto preset = v.find("atmosphere")) tile.set_atmosphere(preset->as<std::string>());
    auto& a = tile.scene.sky.atmosphere;
    if (a.legacy_turbidity && (v.find("clouds") || v.find("cloud_od") || v.find("cloud_base") ||
        v.find("cloud_depth") || v.find("cloud_scale") || v.find("cloud_seed") || v.find("cirrus")))
        tile.set_atmosphere("rural");
    a.cumulus_coverage = v.get("clouds", a.cumulus_coverage);
    a.cumulus_od = v.get("cloud_od", a.cumulus_od);
    a.cumulus_altitude_m = v.get("cloud_base", a.cumulus_altitude_m);
    a.cumulus_thickness_m = v.get("cloud_depth", a.cumulus_thickness_m);
    a.cumulus_scale_m = v.get("cloud_scale", a.cumulus_scale_m);
    a.cloud_seed = v.get("cloud_seed", a.cloud_seed);
    a.cirrus_od = v.get("cirrus", a.cirrus_od);
    if (a.cumulus_coverage < 0 || a.cumulus_coverage > 1 || a.cumulus_od < 0 || a.cirrus_od < 0 ||
        a.cumulus_altitude_m < 0 || a.cumulus_thickness_m < 0 || a.cumulus_scale_m <= 0)
        throw std::invalid_argument("Invalid cloud coverage, optical depth or dimensions");
}

CameraSpec camera_for(const CompiledTile& t, const Capture& opts, std::string_view view,
                      const CameraSpec& perspective, const RigidBodySolver& rigid) {
    if (view == "perspective") return perspective;
    Vec2 size = t.max_xy - t.min_xy, center = (t.max_xy + t.min_xy) * .5f;
    auto elevation = [&](Vec2 p) {
        if (t.rows >= 2 && t.cols >= 2) return t.elevation(p);
        auto hit = rigid.ray({p.x, p.y, 10000}, {0, 0, -1}, 20000, true);
        return hit ? hit->position.z : 0.f;
    };
    float z = elevation(center);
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
    if (view != "orbital") c.vfov_deg = 56;
    if (view == "orbital") {
        double altitude = t.sensor_altitude_m.value_or(sensor_altitude_m(t.sensor.profile, t.georef.datum_elevation_m));
        if (altitude <= z) throw std::runtime_error("Sensor altitude must exceed ground elevation");
        c.position = {center.x, center.y, altitude};
        c.up = {0, 1, 0};
        c.orthographic = true;
        c.gsd_meters = gsd;
        c.sensor_altitude_m = altitude;
    } else if (view == "oblique") {
        float span = std::min(size.x, size.y);
        c.position = {center.x + .15f * span, center.y - 1.32f * span, z + 1.60f * span};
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
    } else {
        // Prefer an eye point on a road near the middle of the tile.
        Vec2 eye = {center.x, center.y - .22f * size.y};
        float best = INFINITY;
        for (auto& object : t.scene.assets)
            if (object.asset->asset_name == "road" && !object.asset->meshes.empty()) {
                for (auto p : object.asset->meshes.front().positions) {
                    float d = length(Vec2{p.x, p.y} - center);
                    if (d < best) {
                        best = d;
                        eye = {p.x, p.y};
                    }
                }
            }
        c.position = {eye.x, eye.y, elevation(eye) + 1.68};
        c.look_at = {eye.x, eye.y + 12, c.position.z + 1.5};
        best = INFINITY;
        for (auto& object : t.scene.assets)
            if (object.asset->asset_name == "building" && !object.asset->meshes.empty()) {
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

void save_grid(const fs::path& file, const std::vector<float>& values) {
    if (!save_event_grid_f32(file, values)) throw std::runtime_error("Cannot write " + file.string());
}

void export_fields(const fs::path& dir, PhysicsWorld& world, const Snapshot& snapshot) {
    fs::create_directories(dir);
    auto& f = snapshot.field;
    auto& water = world.water();
    std::vector<float> grid(f.cell_count());
    auto dump = [&](const char* name, const std::vector<float>& values, float missing = 0) {
        if (values.empty()) std::fill(grid.begin(), grid.end(), missing);
        save_grid(dir / name, values.empty() ? grid : values);
    };
    dump("burn_severity.f32", f.burn_severity);
    dump("fire_arrival_s.f32", f.fire_arrival_s, -1);
    dump("fireline_intensity_kw_m.f32", f.fireline_intensity_kw_m);
    dump("char_temp_k.f32", f.char_temp_k, world.fire().ambient_k);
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
    for (size_t i = 0; i < grid.size(); ++i) grid[i] = water.cells[i].bed_change;
    save_grid(dir / "bed_delta_m.f32", grid);

    for (size_t i = 0; i < grid.size(); ++i) grid[i] = snapshot.column(water.point(i)).optical_depth;
    save_grid(dir / "smoke_aod.f32", grid);
    // Report the outer bounds of the pixels, including the half-cell border.
    Vec2 half = Vec2(water.dx, water.dy) * .5f, lo = f.min_xy - half, hi = f.max_xy + half;
    std::ofstream meta(dir / "event_summary.json");
    meta.exceptions(std::ios::badbit | std::ios::failbit);
    meta << std::setprecision(12) << R"({"rows":)" << f.rows << R"(,"cols":)" << f.cols
         << R"(,"bounds_xy":{"x_min":)" << lo.x << R"(,"y_min":)" << lo.y
         << R"(,"x_max":)" << hi.x << R"(,"y_max":)" << hi.y << R"(},"time_s":)" << world.time_s() << "}\n";
    meta.close();
}

void dataset_card(const fs::path& dir, const std::string& view, const std::string& image,
                  const CompiledTile& tile, const CameraSpec& camera, const RenderOptions& opts, double time) {
    std::ofstream card(dir / "dataset_card.json");
    card.exceptions(std::ios::badbit | std::ios::failbit);
    card << std::setprecision(12) << R"({"schema_version":1,"tile_id":)" << json::quote(tile.tile_id)
         << R"(,"time_s":)" << time << R"(,"views":[)" << json::quote(view)
         << R"(],"presets":[)" << json::quote(tile.atmosphere_preset)
         << R"(],"spp":)" << opts.spp << R"(,"image_count":1,"image":)" << json::quote(image);
    if (camera.orthographic)
        card << R"(,"gsd_m":)" << camera.gsd_meters << R"(,"sensor_profile":)"
             << json::quote(sensor_profile_name(tile.sensor.profile));
    card << R"(,"provenance":"manifest.json","annotations":"annotations_coco.json","yolo":"annotations_yolo.txt")"
         << R"(,"semantic_mask":"semantic_mask.png","instance_mask":"instance_mask.png"})" << '\n';
    card.close();
}

using Files = std::map<std::string, std::string>;
void write_files(std::ostream& stream, const Files& files) {
    stream << '{';
    bool first = true;
    for (auto& [channel, file] : files) {
        if (!first) stream << ',';
        first = false;
        stream << json::quote(channel) << ':' << json::quote(file);
    }
    stream << '}';
}

struct Previous {
    RenderResult image;
    CameraSpec camera;
    std::shared_ptr<const Snapshot> state;
};

struct FrameOutput {
    fs::path out;
    std::string name;
    Files images{}, raw{}, datasets{};

    void capture(const std::string& view, const Capture& settings, const CompiledTile& tile,
                 CameraSpec camera, RenderOptions opts, const std::shared_ptr<const Snapshot>& state,
                 Previous& prior, bool keep_flow) {
        bool orbital = view == "orbital", perspective = view == "perspective";
        std::string prefix = perspective ? "" : view + "_";
        auto base = name + (perspective ? "" : "_" + view);
        opts.render_thermal = settings.thermal;
        opts.render_nir = orbital || settings.cir;
        opts.measure_visibility = settings.dataset;
        auto image = render_scene(tile.scene, camera, opts);
        auto png = [&](const std::string& channel, const std::string& file) {
            images[channel] = file + ".png";
            return (out / images[channel]).string();
        };
        auto grid = [&](const std::string& channel, const std::vector<float>& data) {
            raw[channel] = name + "_" + channel + ".f32";
            save_grid(out / raw[channel], data);
        };
        auto beauty = orbital ? "orbital_rgb" : perspective ? "beauty" : view;
        int width = image.width, height = image.height;
        if (orbital) {
            auto bands = apply_satellite_sensor(image, tile.sensor);
            if (!save_satellite_rgb_png(png(beauty, base + "_rgb"), bands) ||
                !save_satellite_cir_png(png("orbital_cir", base + "_cir"), bands) ||
                !save_ndvi_png(png("orbital_ndvi", base + "_ndvi"), bands))
                throw std::runtime_error("Cannot save orbital composites");
            if (settings.raw) {
                // Export BOA surface reflectance by default (matching L2A products),
                // or unmodified TOA reflectance when the frame explicitly sets toa: true.
                bool export_toa = !tile.sensor.dra;
                Vec3 path = bands.path_reflectance.xyz();
                Vec3 panel = vmax(bands.panel_reflectance.xyz(), Vec3(.05f));
                float nir_path = bands.path_reflectance.w;
                float nir_panel = std::max(bands.panel_reflectance.w, .05f);
                std::vector<float> rgb;
                rgb.reserve(3 * bands.rgb.size());
                std::vector<float> nir;
                nir.reserve(bands.nir_850.size());
                for (size_t k = 0; k < bands.rgb.size(); ++k) {
                    Vec3 p = export_toa ? bands.rgb[k] : vmax((bands.rgb[k] - path) / panel, Vec3(0.f));
                    rgb.insert(rgb.end(), {p.x, p.y, p.z});
                    float n = export_toa ? bands.nir_850[k]
                                         : std::max(0.f, (bands.nir_850[k] - nir_path) / nir_panel);
                    nir.push_back(n);
                }
                grid("orbital_rgb", rgb);
                grid("orbital_nir", nir);
                if (!image.smoke_optical_depth.empty()) grid("orbital_smoke_optical_depth", image.smoke_optical_depth);
            }
        } else {
            if (!camera.exposure_ev) camera.exposure_ev = prior.camera.exposure_ev;
            if (!camera.exposure_ev) camera.exposure_ev = metered_exposure(image.denoised_hdr);
            if (!save_beauty_png(png(beauty, base), image.denoised_hdr, width, height, *camera.exposure_ev))
                throw std::runtime_error("Cannot save RGB");
            if (opts.render_nir && !save_nir_falsecolor_png(png(prefix + "cir", base + "_cir"),
                    image.denoised_hdr, image.nir_850, width, height, *camera.exposure_ev))
                throw std::runtime_error("Cannot save CIR");
        }
        if (opts.render_thermal) {
            if (!save_thermal_png(png(prefix + "thermal", base + "_thermal"), image.thermal_k,
                                  width, height, 280, 1050))
                throw std::runtime_error("Cannot save thermal");
            grid(prefix + "thermal", image.thermal_k);
        }
        if (settings.dataset) {
            auto dir = out / (name + (settings.views.size() == 1 ? "" : "_" + view) + "_dataset");
            datasets[view] = dir.filename().string();
            auto rgb = (out / images.at(beauty)).lexically_relative(dir).string();
            export_dataset(dir, rgb, tile, image, camera, opts, orbital ? &tile.sensor : nullptr);
            dataset_card(dir, view, rgb, tile, camera, opts, state->time_s);
        }
        if (settings.flow && prior.state) {
            auto file = perspective && !settings.flow->empty() ? *settings.flow : base + "_flow";
            auto flow = scene_flow(prior.image, prior.camera, *prior.state, *state, camera);
            write_flow(out, file, prior.image, flow);
            images[prefix + "flow"] = file + ".png";
            raw[prefix + "flow"] = file + ".f32";
        }
        std::cout << view << " " << width << "x" << height << std::setprecision(10)
                  << " build " << image.build_ms << " ms trace " << image.trace_ms
                  << " ms denoise " << image.denoise_ms << " ms" << std::endl;
        prior.camera = camera;
        if (keep_flow) {
            prior.state = state;
            prior.image.width = width;
            prior.image.height = height;
            prior.image.depth_offset_m = image.depth_offset_m;
            prior.image.depth = std::move(image.depth);
            prior.image.part_id = std::move(image.part_id);
            prior.image.instance_id = std::move(image.instance_id);
        }
    }
};

// Returns whether a frame was rendered, which leaves the simulated state in the tile.
bool simulate(CompiledTile& tile, const Value& v, const fs::path& out, std::string_view scenario,
              const fs::path& source, const std::vector<fs::path>& layers, const fs::path& final_fields) {
    WorldConfig c = config(v);
    tile.scene.sky.sun_elevation_deg = v.get("sun_elevation", 31.f);
    tile.scene.sky.sun_azimuth_deg = v.get("sun_azimuth", 137.f);
    weather(tile, v);
    const auto sensor = tile.sensor;
    const auto altitude = tile.sensor_altitude_m;
    Capture defaults;
    defaults.read(v);
    bool keep_flow = defaults.flow || v.object("frame").find("flow");
    for (auto& frame : v.items("frames")) keep_flow |= frame.find("flow") != nullptr;
    PhysicsWorld w(tile, c);
    initialize(v, w);
    auto g = w.air().grid;
    std::cout << "Air " << g.nx << " x " << g.ny << " x " << g.nz << ", surface " << w.water().field.cols << " x "
              << w.water().field.rows << ", beams " << w.structures().beams.size() << ", cables "
              << w.structures().cables.size() << std::endl;
    CameraSpec camera;
    camera.position = Vec3d(vector3(v, "eye", camera.position.to_float()));
    camera.look_at = Vec3d(vector3(v, "target", camera.look_at.to_float()));
    if (auto ev = v.find("exposure")) camera.exposure_ev = ev->number<float>();
    camera.vfov_deg = v.get("vfov", 54.f);
    RenderOptions opts;
    opts.num_threads = c.threads;
    opts.seed = c.seed;
    opts.spp = v.get("spp", 8);
    opts.max_bounces = v.get("bounces", 4);
    opts.denoise = v.get("denoise", true);
    opts.gpu_denoise = v.get("gpu_denoise", false);
    opts.render_aovs = true;
    int frames = v.items("frames").empty() ? v.get("count", 1) : int(v.items("frames").size());
    float dt = v.get("dt", .1f);
    if (!(frames > 0 && dt > 0 && opts.spp > 0))
        throw std::invalid_argument("Invalid frame, step or image dimensions");
    fs::create_directories(out);
    std::string telemetry_file = stem(v.get("telemetry", "telemetry")) + ".json";
    if (telemetry_file == "scenario.json" || telemetry_file == "sequence.json")
        throw std::invalid_argument("Reserved telemetry filename " + telemetry_file);
    std::ostringstream sequence;
    sequence << std::setprecision(9) << R"({"schema_version":1,"source":)"
             << (source.empty() ? "null" : json::quote(fs::canonical(source).string())) << R"(,"layers":[)";
    for (size_t i = 0; i < layers.size(); ++i)
        sequence << (i ? "," : "") << json::quote(fs::canonical(layers[i]).string());
    sequence << R"(],"scenario":"scenario.json","telemetry":)" << json::quote(telemetry_file)
             << R"(,"video":null,"frames":[)";
    std::ofstream report(out / telemetry_file);
    report.exceptions(std::ios::badbit | std::ios::failbit);
    report << "{\"scenario\":" << scenario
           << ",\"threads\":" << (c.threads ? c.threads : std::thread::hardware_concurrency())
           << ",\"seed\":" << c.seed << ",\"air_workers\":" << w.air().worker_count()
           << ",\"air_cells\":" << w.air().cells.size() << ",\"frames\":[\n";
    std::map<std::string, Previous> previous;
    bool rendered = false;
    for (int i = 0; i < frames; ++i) {
        auto& frame = v.items("frames").empty() ? v.object("frame") : v.items("frames")[i];
        std::string name = stem(frame.get("name", "frame_" + std::to_string(i)));
        auto settings = defaults;
        settings.read(frame);
        ignite_sources(frame, w);
        auto wind = wind_for(frame, w.air().wind);
        if (length_sq(wind - w.air().wind) > 0) w.air().set_wind(wind);
        for (auto& cable : w.structures().cables) cable.ice_m = frame.get("ice_m", v.get("ice_m", cable.ice_m));
        double duration = frame.get("advance", v.get("interval", double(dt)));
        auto start = std::chrono::steady_clock::now();
        w.advance(duration, dt);
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        bool final_export = i + 1 == frames && !final_fields.empty();
        bool need_fields = settings.fields || final_export || (settings.render && keep_flow);
        auto snapshot = std::make_shared<Snapshot>(w.snapshot(need_fields, settings.post_fire));
        if (i) report << ",\n";
        telemetry(report, name, w, int(std::ceil(duration / dt - 1e-5f)), seconds, *snapshot);
        std::cout << name << " t=" << w.time_s() << " s wall=" << seconds
                  << " s, fractures=" << w.structures().fractures << " brands=" << w.fire().brands.size()
                  << " radiant=" << w.fire().radiant_ignitions << std::endl;
        fs::path fields;
        if (settings.fields) {
            fields = settings.fields->empty() ? name + "_fields" : *settings.fields;
            if (frames > 1 && !settings.fields->empty() && !frame.find("export_fields")) fields /= name;
            export_fields(out / fields, w, *snapshot);
        }
        if (final_export) {
            auto relative = fs::relative(final_fields, out);
            if (fields != relative) export_fields(final_fields, w, *snapshot);
            if (fields.empty()) fields = relative;
        }
        FrameOutput files{out, name};
        if (settings.render) {
            rendered = true;
            // Resolve every camera against one synchronized state. A frame-local
            // sensor override must never leak into the next acquisition.
            tile.sensor = settings.profile ? sensor_spec(*settings.profile) : sensor;
            tile.sensor.seed = sensor.seed;
            tile.sensor_altitude_m = settings.profile ? std::nullopt : altitude;
            if (settings.altitude) tile.sensor_altitude_m = settings.altitude;
            if (settings.toa) tile.sensor.dra = !*settings.toa;
            if (settings.atcor) tile.sensor.atcor_strength = settings.atcor->sample(sensor.seed, uint64_t(i));
            if (settings.color_profile) tile.sensor.color_profile = *settings.color_profile;
            w.sync_to_tile(tile, settings.post_fire);
            camera.position = Vec3d(vector3(frame, "eye", camera.position.to_float()));
            camera.look_at = Vec3d(vector3(frame, "target", camera.look_at.to_float()));
            camera.vfov_deg = frame.get("vfov", camera.vfov_deg);
            camera.width = settings.width ? settings.width : 768;
            camera.height = settings.height ? settings.height : 432;
            for (auto& view : settings.views) {
                auto pose = camera_for(tile, settings, view, camera, w.rigid());
                if (view != "orbital") pose.exposure_ev = camera.exposure_ev;
                files.capture(view, settings, tile, pose, opts, snapshot, previous[view], keep_flow);
            }
        }
        sequence << (i ? ",\n" : "\n") << R"({"name":)" << json::quote(name) << R"(,"time_s":)" << w.time_s()
                 << R"(,"images":)";
        write_files(sequence, files.images);
        if (!files.raw.empty()) {
            sequence << R"(,"raw":)";
            write_files(sequence, files.raw);
        }
        sequence << R"(,"fields":)" << (fields.empty() ? "null" : json::quote(fields.string()))
                 << R"(,"dataset":)" << (files.datasets.empty() ? "null" :
                                         json::quote(files.datasets.at(settings.views.front())));
        if (files.datasets.size() > 1) {
            sequence << R"(,"datasets":)";
            write_files(sequence, files.datasets);
        }
        sequence << '}';
    }
    report << "\n]}\n";
    report.close();
    sequence << "\n]}\n";
    auto save = [&](const char* name, std::string_view data) {
        std::ofstream file(out / name);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << data;
        file.close();
    };
    save("scenario.json", scenario);
    save("sequence.json", sequence.view());
    return rendered;
}

constexpr auto usage =
    R"(sierra_sim [--tile tile.json | --asset plugin.so] [--layer FILE.json ...] [--plugin FILE.so] --scenario file.json --out directory [--export-fields DIR]
sierra_sim --tile tile.json [--layer FILE.json ...] --bounds
sierra_sim --batch
Use --scenario - to read JSON from stdin. With no tile or asset, a procedural terrain patch is generated.
Coordinates are world metres, Z up. Each frame advances the preceding state in seconds.
Scenario keys include seed, threads, region {min,max}, air_spacing, surface_spacing, wind, air_height_m,
smoke, smoke_spacing (metres, default the finest from 1 that fits the GPU), mixing_height_m,
sun_elevation, sun_azimuth, atmosphere (any Big Sky atmosphere preset),
dt, count, interval, render, telemetry, eye, target, vfov, width, height, spp, cir, thermal, flow, exposure,
burn_buildings [instance IDs], ignitions [{x,y,radius}], water_sources [{center,half,depth,velocity,sediment}],
initial_burn, yield_pa, consistency, exponent, ice_m, snow_kg_m2, bodies [{position,half,mass,velocity,pitch,yaw}].
Use frames [{name,advance,render,eye,target,wind,ice_m,thermal,cir,flow}] for explicit keyframes.
Use view or views (orbital, oblique, street, perspective) globally or per frame. Orbital products
include RGB, CIR and NDVI. Set gsd (default 0.30 m or fit dimensions), altitude (ASL), sensor_profile
(naip, satellite, drone), color_profile (natural, maxar, maxar-pan), toa, atcor (fraction or [min,max] range),
raw_reflectance, dataset and post_fire for each capture. Set gpu_denoise to denoise on an NVIDIA GPU,
which is faster but not bit-identical to the CPU.
Use clouds, cloud_od, cloud_base, cloud_depth, cloud_scale, cloud_seed and cirrus for weather.
Fire accepts wind_speed_mps, wind_dir_from_deg, ignition_lines [{points:[[x,y],...],radius}],
ignition_points [[x,y],...], fine_fuel_moisture, live_fuel_moisture, spot_probability,
enable_spotting, enable_crown_fire, enable_structure_burn, spread_scale and severity_scale.
Hydrology accepts buildings_block_flow, open_boundaries, generate_water_mesh, and inflows [{center,radius,depth,velocity,sediment}].
Storm accepts storm {kind,gust_factor,precip_rate_mm_hr,lightning_intensity,hail_fraction,enable_windthrow,enable_puddles}.
Disable air, water and structures for fast surface sweeps.
export_fields true writes <name>_fields, or use a directory basename. --export-fields writes the last step.
Output includes scenario.json, sequence.json, telemetry and the requested sensor images.
Flow accepts a boolean or a perspective basename and tracks the preceding capture of that view. Raw forward flow is interleaved float32 [dx_px,dy_px,dx_m,dy_m,dz_m,valid].
--bounds prints the bounds of the tile's terrain and runs nothing.
--batch reads runs from stdin until it ends: a line for each, with the options above as a JSON array of strings.
A line on stdout with a NUL byte and the exit status, 0 or 1, follows the output of each run. Consecutive runs
of the same tile and layers compile it once, unless the earlier one rendered a frame or failed.
)";

struct Options {
    fs::path tile, asset, scenario, out, final_fields;
    std::vector<fs::path> layers, plugins;
    bool bounds = false;
};

Options parse_options(const std::vector<std::string>& args) {
    Options opts;
    for (size_t i = 0; i < args.size(); ++i) {
        auto& option = args[i];
        if (option == "--bounds") {
            opts.bounds = true;
            continue;
        }
        if (++i == args.size()) throw std::invalid_argument("Missing value for " + option);
        if (option == "--tile")
            opts.tile = args[i];
        else if (option == "--asset")
            opts.asset = args[i];
        else if (option == "--layer")
            opts.layers.emplace_back(args[i]);
        else if (option == "--scenario")
            opts.scenario = args[i];
        else if (option == "--export-fields")
            opts.final_fields = args[i];
        else if (option == "--out")
            opts.out = args[i];
        else if (option == "--plugin")
            opts.plugins.emplace_back(args[i]);
        else
            throw std::invalid_argument("Unknown option " + option);
    }
    if ((opts.bounds ? opts.tile.empty() : opts.out.empty() || opts.scenario.empty()) ||
        (!opts.asset.empty() && !opts.tile.empty()))
        throw std::invalid_argument("See sierra_sim --help");
    return opts;
}

struct LoadedTile {
    fs::path path;
    std::vector<fs::path> layers;
    CompiledTile tile;
};

void apply_layers(CompiledTile& tile, const Options& opts) {
    if (opts.layers.empty()) return;
#ifdef SIERRA_HAS_SCULPT
    for (const auto& path : opts.layers) {
        auto layer = SculptLayer::load(path);
        if (opts.asset.empty() && (!layer.meshes.empty() || !layer.tubes.empty()))
            throw std::invalid_argument("Mesh and skeleton strokes need --asset");
        apply_sculpt_layer(tile, layer);
    }
#else
    throw std::runtime_error("--layer requires building with the sculpt track enabled");
#endif
}

// Takes the tile from `last` if that holds the same one.
LoadedTile load(const Options& opts, std::optional<LoadedTile>& last) {
    auto loaded = std::exchange(last, std::nullopt);
    if (loaded && loaded->path == opts.tile && loaded->layers == opts.layers) return std::move(*loaded);
    loaded.reset(); // Never hold two tiles.
    LoadedTile fresh{opts.tile, opts.layers, compile_tile(opts.tile)};
    apply_layers(fresh.tile, opts);
    return fresh;
}

// `last` holds the tile of the preceding run when this one may use it.
void run(const Options& opts, std::optional<LoadedTile>& last) {
    if (opts.bounds) {
        last = load(opts, last);
        auto [lo, hi] = geom_ops::compute_mesh_bounds(last->tile.scene.terrain);
        std::cout << "Bounds [" << lo.x << ", " << lo.y << ", " << lo.z << "] to [" << hi.x << ", " << hi.y << ", "
                  << hi.z << "]\n";
        return;
    }
    std::ifstream file;
    if (opts.scenario != "-") {
        file.open(opts.scenario);
        if (!file) throw std::runtime_error("Cannot open " + opts.scenario.string());
    }
    std::istream& input = opts.scenario == "-" ? std::cin : file;
    std::string raw(std::istreambuf_iterator<char>(input), {});
    auto v = json::Parser(raw).parse();
    validate_scenario(v);
    if (v.get("schema_version", 1) != 1) throw std::invalid_argument("Unsupported scenario schema");
    if (!opts.tile.empty()) {
        auto loaded = load(opts, last);
        auto& tile = loaded.tile;
        const auto sky = tile.scene.sky;
        const auto preset = tile.atmosphere_preset;
        if (!simulate(tile, v, opts.out, raw, opts.tile, opts.layers, opts.final_fields)) {
            tile.scene.sky = sky;
            tile.atmosphere_preset = preset;
            last = std::move(loaded);
        }
        return;
    }
    LoadedAssetPlugin plugin;
    CompiledTile tile;
    auto seed = Seed::from_u64(v.get("seed", uint64_t(42)));
    AssetGeometry base;
    if (!opts.asset.empty()) {
        std::string error;
        plugin = LoadedAssetPlugin::load(opts.asset.string(), &error);
        if (!plugin.valid()) throw std::runtime_error(error);
        if (!plugin.generate(seed, {}, {}, base)) throw std::runtime_error("Asset generation failed");
#ifdef SIERRA_HAS_SCULPT
        for (const auto& layer_path : opts.layers)
            apply_sculpt_layer(base, SculptLayer::load(layer_path));
#endif
    }
    GroundObstacle obstacle{&base, {}};
    auto terrain = geom_ops::build_terrain_patch(base.terrain_hint, base.cutouts, base.bounds,
                                                 seed.child("terrain"), &tile.scene.materials, {&obstacle, 1});
    tile.scene.terrain = std::move(terrain.terrain_mesh);
    auto bounds = geom_ops::compute_mesh_bounds(tile.scene.terrain);
    tile.min_xy = {bounds.min.x, bounds.min.y};
    tile.max_xy = {bounds.max.x, bounds.max.y};
    tile.sensor.seed = tile.seed = v.get("seed", uint64_t(42));
    tile.scene.terrain_curves = std::move(terrain.ground_curves);
    tile.scene.terrain_prototypes = std::move(terrain.scatter_prototypes);
    tile.scene.terrain_instances = std::move(terrain.scatter_instances);
    if (!opts.asset.empty()) {
        auto& object = tile.prototypes.emplace_back(std::make_unique<AssetGeometry>(std::move(base)));
        tile.scene.assets.push_back({object.get(), {}, {.instance_id = 1}});
        auto& record = tile.instances.emplace_back();
        record.instance_id = 1;
        record.kind = object->category;
    }
    apply_layers(tile, opts);
    simulate(tile, v, opts.out, raw, opts.asset, opts.layers, opts.final_fields);
}
} // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> args(argv + 1, argv + argc);
    if (std::find(args.begin(), args.end(), "--help") != args.end()) {
        std::cout << usage;
        return 0;
    }
    auto status = [](auto&& task) {
        try {
            task();
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "sierra_sim: " << e.what() << '\n';
            return 1;
        }
    };
    std::optional<LoadedTile> tile;
    if (args != std::vector<std::string>{"--batch"})
        return status([&] {
            auto opts = parse_options(args);
            for (auto& path : opts.plugins) {
                std::string err;
                if (!load_plugin(path, &err))
                    throw std::runtime_error("Cannot load plugin " + path.string() + ": " + err);
            }
            run(opts, tile);
        });
    for (std::string line; std::getline(std::cin, line);) {
        const int result = status([&] {
            const auto request = json::Parser(line).parse();
            std::vector<std::string> options;
            for (auto& option : request.as<Value::Array>()) options.push_back(option.as<std::string>());
            auto opts = parse_options(options);
            // Loaded plugins would stay for the runs that follow.
            if (!opts.plugins.empty() || opts.scenario == "-")
                throw std::invalid_argument("--batch runs take a scenario file and no --plugin");
            run(opts, tile);
        });
        // Captures leave cout with more digits.
        std::cout << '\0' << result << std::setprecision(6) << std::endl;
    }
}
