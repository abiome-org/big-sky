#include "atcor.hpp"
#include "plugin_options.hpp"
#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"
#include "sierra/renderer.hpp"
#include "../render/output.hpp"
#include "lens.hpp"

#include <cctype>
#include <charconv>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>

using namespace sierra;
namespace fs = std::filesystem;

namespace {

constexpr const char* usage = R"(Usage: sierra_render --asset FILE.so [--pos X,Y,Z] [--rot DEG] ... [options]
  --out DIR                     Output directory (default renders)
  --views LIST                  hero,closeup,oblique,nadir or all (default hero)
  --cam-pos X,Y,Z --cam-look X,Y,Z   World-space camera, omit assets for sky only
  --ortho --gsd METERS          Parallel projection, GSD implies ortho (default view nadir)
  --altitude METERS             Sensor elevation above sea level for atmospheric transfer
  --sat-profile                 Also write _sat_rgb, _sat_cir and _ndvi PNGs (enables NIR)
  --vfov DEG --aperture METERS --focus METERS --vignette
  --lens-profile FILE.json      Calibrated perspective lens
  --width W --height H --spp N --bounces N --seed N --threads N
  --sun-elev DEG --sun-azim DEG --turbidity T --exposure EV
                                GoldenCumulus defaults to a 6 degree sun elevation
  --contrast FACTOR             Beauty contrast around 18% grey before AgX (default 1)
  --atmo-preset NAME            LegacyDefault (legacy), AlpineClear (alpine), SierraRural (rural),
                                ValleyInversion (inversion), WildfireSmoke (smoke),
                                MorningValleyFog (fog), MarineHaze (marine),
                                PartlyCloudyCirrus (cloudy), GoldenCumulus (golden),
                                CumulusHumilis (humilis), CumulusMediocris (mediocris),
                                CumulusCongestus (congestus), CumulonimbusIncus (incus),
                                Stratocumulus (sc), Altocumulus (ac), Lenticularis (wave),
                                CirrusUncinus (uncinus), CirrusFibratus (fibratus)
  --site-elev M --datum-z M --ozone DU --pwv G/CM2 --pbl M
  --aod TAU --angstrom ALPHA --ssa FRACTION   Boundary layer at 550 nm
  --smoke-aod TAU --clouds COVERAGE --cirrus TAU --fog EXTINCTION_PER_M
  --atcor FRACTION|MIN..MAX     Atmospheric haze and tint removed from satellite displays
  --color-profile NAME          Look of satellite displays: natural, maxar or maxar-pan
  --toa                         Disable satellite display stretch and correction
  --nir --aovs --no-denoise --no-terrain
  --gpu-denoise                 Denoise on an NVIDIA GPU. Faster, but not bit-identical to the CPU
  --param KEY=VALUE             Repeat for numeric or string plugin parameters
  --env age=V,moisture=V,weathering=V,burn=V,snow=V,wind=V,season=V
Positions and rotations apply to the preceding asset. Parameters and environment
apply to every plugin. Each view writes NAME.png and the requested extra channels.
)";

struct Input {
    std::string path;
    Vec3d pos;
    float degrees = 0;
};

struct Settings {
    std::vector<Input> assets;
    fs::path output = "renders";
    std::vector<std::string> views;
    std::optional<Vec3d> position, target;
    CameraSpec camera;
    RenderOptions options;
    SunSkySpec sky;
    SatelliteSensorSpec sensor;
    AssetParams params;
    EnvState env;
    bool terrain = true, satellite = false;
    float contrast = 1;
};

template<class T>
std::optional<T> parse_number(std::string_view value) {
    T parsed{};
    auto [ptr,err] = std::from_chars(value.data(),value.data()+value.size(),parsed);
    if (err!=std::errc{} || ptr!=value.data()+value.size() || !std::isfinite(parsed)) return {};
    return parsed;
}

template<class T>
T number(std::string_view value) {
    if (auto result = parse_number<T>(value)) return *result;
    throw std::invalid_argument("Invalid number '"+std::string(value)+"'");
}

std::vector<std::string> split(std::string_view text) {
    std::vector<std::string> values;
    for (;;) {
        auto end = text.find(',');
        values.emplace_back(text.substr(0,end));
        if (end == text.npos) return values;
        text.remove_prefix(end+1);
    }
}

std::pair<std::string,std::string> assignment(const std::string& s) {
    auto eq = s.find('=');
    if (!eq || eq==s.npos || eq+1==s.size()) throw std::invalid_argument("Expected KEY=VALUE");
    return {s.substr(0,eq),s.substr(eq+1)};
}

void environment(EnvState& env, const std::string& arg) {
    for (const auto& entry : split(arg)) {
        auto [key,value] = assignment(entry);
        float v = number<float>(value);
        if (v<0 || v>1) throw std::invalid_argument("Environment fields must be in [0,1]");
        if (key=="age") env.age = v;
        else if (key=="moisture") env.moisture = v;
        else if (key=="weathering") env.weathering = v;
        else if (key=="burn") env.burn_severity = v;
        else if (key=="snow") env.snow_load = v;
        else if (key=="wind") env.wind_damage = v;
        else if (key=="season") env.season = v;
        else throw std::invalid_argument("Unknown environment field "+key);
    }
}

Settings parse(int argc, char** argv) {
    Settings s;
    cli::PluginOptions plugins;
    std::optional<AtmospherePreset> profile;
    std::optional<double> datum;
    std::optional<float> vfov, aperture, focus, exposure, sun_elevation;
    std::optional<int> width, height;
    fs::path lens;
    bool vignette = false;
    using Field = float AtmosphereSpec::*;
    std::vector<std::pair<Field,float>> overrides;
    constexpr std::pair<std::string_view,Field> fields[] = {
        {"--aod",&AtmosphereSpec::pbl_aod_550}, {"--angstrom",&AtmosphereSpec::angstrom_alpha},
        {"--ssa",&AtmosphereSpec::ssa_550}, {"--pbl",&AtmosphereSpec::pbl_height_m},
        {"--pwv",&AtmosphereSpec::pwv_g_cm2}, {"--ozone",&AtmosphereSpec::ozone_du},
        {"--site-elev",&AtmosphereSpec::site_elevation_m}, {"--smoke-aod",&AtmosphereSpec::lofted_aod_550},
        {"--fog",&AtmosphereSpec::fog_extinction_550}
    };
    const std::vector<std::string> views{"hero","closeup","oblique","nadir"};
    std::optional<cli::AtcorRange> atcor_range;
    for (int i=1; i<argc; ++i) {
        std::string flag = argv[i];
        auto value = [&]() -> std::string {
            if (++i>=argc) throw std::invalid_argument("Missing value for "+flag);
            return argv[i];
        };
        auto current = [&]() -> Input& {
            if (s.assets.empty()) throw std::invalid_argument(flag+" requires a preceding --asset");
            return s.assets.back();
        };
        if (flag=="--asset") s.assets.push_back({value(),{}});
        else if (flag=="--pos") current().pos = parse_position(value());
        else if (flag=="--rot") current().degrees = number<float>(value());
        else if (flag=="--out") s.output = value();
        else if (flag=="--views") {
            auto list = value();
            s.views = list=="all" ? views : split(list);
            for (const auto& v : s.views)
                if (std::find(views.begin(),views.end(),v)==views.end())
                    throw std::invalid_argument("Unknown view "+v);
        }
        else if (flag=="--cam-pos") s.position = parse_position(value());
        else if (flag=="--cam-look") s.target = parse_position(value());
        else if (flag=="--ortho") s.camera.orthographic = true;
        else if (flag=="--gsd") {
            s.camera.orthographic = true;
            s.camera.gsd_meters = number<float>(value());
        }
        else if (flag=="--altitude") s.camera.sensor_altitude_m = number<double>(value());
        else if (flag=="--sat-profile") s.satellite = s.options.render_nir = true;
        else if (flag=="--vfov") vfov = number<float>(value());
        else if (flag=="--aperture") aperture = number<float>(value());
        else if (flag=="--focus") focus = number<float>(value());
        else if (flag=="--width") width = number<int>(value());
        else if (flag=="--height") height = number<int>(value());
        else if (flag=="--spp") s.options.spp = number<int>(value());
        else if (flag=="--bounces") s.options.max_bounces = number<int>(value());
        else if (flag=="--threads") s.options.num_threads = number<int>(value());
        else if (flag=="--seed") s.options.seed = number<uint64_t>(value());
        else if (flag=="--sun-elev") sun_elevation = number<float>(value());
        else if (flag=="--sun-azim") s.sky.sun_azimuth_deg = number<float>(value());
        else if (flag=="--atmo-preset") profile = atmosphere_preset(value());
        else if (flag=="--datum-z") datum = number<double>(value());
        else if (flag=="--atcor") atcor_range = cli::parse_atcor(value());
        else if (flag=="--color-profile") s.sensor.color_profile = parse_color_profile(value());
        else if (flag=="--toa") s.sensor.dra = false;
        else if (flag=="--turbidity") s.sky.turbidity = number<float>(value());
        else if (flag=="--contrast") {
            s.contrast = number<float>(value());
            if (s.contrast<=0 || s.contrast>3) throw std::invalid_argument("Contrast must be in (0,3]");
        }
        else if (flag=="--exposure") exposure = number<float>(value());
        else if (flag=="--nir") s.options.render_nir = true;
        else if (flag=="--aovs") s.options.render_aovs = true;
        else if (flag=="--no-denoise") s.options.denoise = false;
        else if (flag=="--gpu-denoise") s.options.gpu_denoise = true;
        else if (flag=="--no-terrain") s.terrain = false;
        else if (flag=="--vignette") vignette = true;
        else if (flag=="--lens-profile") lens = value();
        else if (flag=="--param") {
            auto [key,val] = assignment(value());
            s.params.strings[key] = val;
            if (auto scalar = parse_number<float>(val)) s.params.scalars[key] = *scalar;
            else s.params.scalars.erase(key);
        }
        else if (flag=="--env") environment(s.env,value());
        else if (!plugins.parse(flag,value)) {
            auto it = std::find_if(std::begin(fields),std::end(fields),[&](auto pair){ return pair.first==flag; });
            if (it==std::end(fields)) throw std::invalid_argument("Unknown option "+flag);
            overrides.emplace_back(it->second,number<float>(value()));
        }
    }
    if (profile || datum || !overrides.empty() || !plugins.overrides.empty() || !plugins.plugins.empty()) {
        if (profile || datum || !overrides.empty() || !plugins.overrides.empty())
            s.sky.atmosphere = make_atmosphere_preset(profile.value_or(AtmospherePreset::SierraRural));
        if (s.sky.atmosphere.legacy_turbidity && (datum || !overrides.empty() || !plugins.overrides.empty()))
            throw std::invalid_argument("Atmosphere overrides require a physical profile");
        plugins.apply(s.sky.atmosphere);
        if (datum) s.sky.atmosphere.datum_z_m = *datum;
        for (auto [field,v] : overrides) s.sky.atmosphere.*field = v;
    }
    if (sun_elevation) s.sky.sun_elevation_deg = *sun_elevation;
    else if (profile==AtmospherePreset::GoldenCumulus) s.sky.sun_elevation_deg = 6;
    s.sensor.seed = s.options.seed;
    if (atcor_range) s.sensor.atcor_strength = atcor_range->sample(s.sensor.seed);
    if (s.sensor.atcor_strength<0 || s.sensor.atcor_strength>1)
        throw std::invalid_argument("--atcor must be in [0,1]");
    if (s.assets.empty() && !s.position) throw std::invalid_argument("Supply --asset or a custom sky camera");
    if ((!lens.empty() || vignette || aperture || focus) && s.camera.orthographic)
        throw std::invalid_argument("Lens options require a perspective camera");
    if (width) s.camera.width = *width;
    if (height) s.camera.height = *height;
    if (s.camera.width<=0 || s.camera.height<=0)
        throw std::invalid_argument("Image dimensions must be positive");
    if (!lens.empty()) load_lens_profile(s.camera,lens,width.value_or(0),height.value_or(0));
    if (vfov) s.camera.vfov_deg = *vfov;
    if (aperture) s.camera.aperture_radius = *aperture;
    if (focus) s.camera.focus_dist = *focus;
    if (exposure) s.camera.exposure_ev = *exposure;
    if (vignette) s.camera.vignette = true;
    if (s.position || s.target) {
        if (!s.position || !s.target || !s.views.empty())
            throw std::invalid_argument("Use --cam-pos and --cam-look together without --views");
        s.views = {"custom"};
    } else if (s.views.empty()) s.views = {s.camera.orthographic ? "nadir" : "hero"};
    if (s.camera.vfov_deg<=0 || s.camera.vfov_deg>=180 ||
        s.camera.aperture_radius<0 || s.camera.focus_dist<0 || s.options.spp<=0 ||
        s.camera.gsd_meters<0 || s.camera.sensor_altitude_m<0 ||
        s.options.max_bounces<0 || s.options.num_threads<0 || s.sky.turbidity<=0 ||
        std::abs(s.sky.sun_elevation_deg)>90)
        throw std::invalid_argument("Camera, lighting or sampling option out of range");
    return s;
}

void print_stats(const AssetGeometry& asset) {
    auto st = geom_ops::compute_asset_stats(asset);
    std::cout << asset.asset_name << " (" << asset.category << ")\n  "
              << st.unique_vertices << " vertices, " << st.unique_triangles << " triangles, "
              << st.unique_curve_segments << " curve segments, " << st.skeleton_nodes << " skeleton nodes\n  "
              << st.total_instances << " instances, " << st.virtual_triangles << " virtual triangles, "
              << st.virtual_curve_segments << " virtual curve segments, "
              << st.memory_bytes/(1024.*1024.) << " MiB\n";
}

void prepare(AssetGeometry& asset) {
    auto missing = [](const Mesh& m) { return m.attrs.size()!=m.positions.size(); };
    bool bake = std::any_of(asset.meshes.begin(),asset.meshes.end(),missing);
    for (const auto& p : asset.prototypes)
        bake |= std::any_of(p.meshes.begin(),p.meshes.end(),missing);
    if (bake) geom_ops::populate_surface_attrs(asset);
    if (!asset.bounds.valid()) asset.bounds = geom_ops::compute_asset_bounds(asset);
    print_stats(asset);
}

CameraSpec frame(const Settings& s, const std::string& view, const AABB& bounds, const TerrainHint& hint) {
    CameraSpec c = s.camera;
    if (view=="custom") {
        c.look_at = *s.target;
        c.position = *s.position;
        return c;
    }
    if (!bounds.valid()) throw std::runtime_error("Auto-framing needs nonempty asset bounds");
    Vec3 target = bounds.center();
    Vec3 eye{0.42f,1,0.3f};
    if (view=="nadir") {
        eye = {0,0,1};
        c.up = {0,1,0};
    } else if (view=="oblique") eye = {-0.8f,-1,1.12f};
    else if (view=="closeup") eye = {-0.25f,1,0.12f};
    if (s.assets.size()==1 && (view=="hero" || view=="closeup")) {
        float span = bounds.extent().z;
        target.z = clampf(hint.preferred_target_z,target.z-0.15f*span,target.z+0.15f*span);
    }
    eye = normalize(eye);
    Vec3 right = normalize(cross(c.up,eye)), up = cross(eye,right);
    float tan_y = std::tan(deg_to_rad(c.vfov_deg)*0.5f), tan_x = tan_y*c.width/c.height*c.pixel_aspect;
    float dist = 0.05f, nearest = 0;
    for (int i=0; i<8; ++i) {
        Vec3 corner{i&1 ? bounds.max.x : bounds.min.x,i&2 ? bounds.max.y : bounds.min.y,
                    i&4 ? bounds.max.z : bounds.min.z};
        Vec3 d = corner-target;
        float fit = std::max(std::abs(dot(d,right))/tan_x,std::abs(dot(d,up))/tan_y);
        dist = std::max(dist,dot(d,eye)+1.12f*fit);
        nearest = std::max(nearest,dot(d,eye));
    }
    if (view=="closeup") dist = std::max(dist*0.46f,nearest+0.12f*dist);
    if (view=="hero" && s.assets.size()==1)
        dist = clampf(hint.preferred_camera_dist,dist,1.18f*dist);
    c.look_at = s.assets.front().pos+Vec3d(target);
    c.position = c.look_at+Vec3d(eye)*dist;
    return c;
}

void save(const Settings& s, const std::string& view, RenderResult& r, const CameraSpec& camera) {
    int w = r.width, h = r.height;
    float ev = camera.exposure_ev ? *camera.exposure_ev : metered_exposure(r.denoised_hdr);
    auto prefix = (s.output/view).string();
    if (s.satellite) {
        auto image = apply_satellite_sensor(r,s.sensor);
        if (!save_satellite_rgb_png(prefix+"_sat_rgb.png",image) ||
            !save_satellite_cir_png(prefix+"_sat_cir.png",image) ||
            !save_ndvi_png(prefix+"_ndvi.png",image))
            throw std::runtime_error("Could not write satellite outputs for "+prefix);
    }
    float far = camera.orthographic ? std::max(1.f,*std::max_element(r.depth.begin(),r.depth.end()))
                                    : 2.f*float(length(camera.position-camera.look_at));
    std::vector<Vec3> graded;
    if (s.contrast!=1) {
        // The display transform must leave sensor reflectance and AOVs intact.
        float grey = .18f*std::exp2(-ev);
        graded.reserve(r.denoised_hdr.size());
        for (Vec3 v : r.denoised_hdr)
            graded.push_back(pow_v(vmax(v,Vec3(0))/grey,s.contrast)*grey);
    }
    if (!save_beauty_png(prefix+".png",graded.empty() ? r.denoised_hdr : graded,w,h,ev) ||
        (s.options.render_nir && !save_nir_falsecolor_png(prefix+"_nir.png",r.denoised_hdr,r.nir_850,w,h,ev)) ||
        (s.options.render_aovs && (!render::save_albedo_png(prefix+"_albedo.png",r) ||
          !save_normal_png(prefix+"_normal.png",r.normal,w,h) ||
          !save_depth_png(prefix+"_depth.png",r.depth,w,h,far) ||
          !save_part_id_png(prefix+"_part_id.png",r.part_id,w,h))))
        throw std::runtime_error("Could not write outputs for "+prefix);
}

void run(const Settings& s) {
    RenderScene scene;
    scene.sky = s.sky;
    std::vector<AssetGeometry> assets(s.assets.size());
    Seed root = Seed::from_u64(s.options.seed);
    Vec3d origin = s.assets.empty() ? Vec3d{} : s.assets.front().pos;
    AABB bounds;
    std::vector<CutoutVolume> cutouts;
    std::vector<GroundObstacle> obstacles;
    for (size_t i=0; i<s.assets.size(); ++i) {
        const auto& input = s.assets[i];
        auto plugin = LoadedAssetPlugin::load(fs::absolute(input.path).string());
        if (!plugin.valid()) throw std::runtime_error("Cannot load asset plugin "+input.path);
        if (plugin.info().api_version!=kPluginApiVersion)
            throw std::runtime_error("Incompatible plugin API in "+input.path);
        auto& asset = assets[i];
        if (!plugin.generate(root.child("asset",i),s.params,s.env,asset))
            throw std::runtime_error("Generation failed for "+input.path);
        prepare(asset);
        Mat4d world = Mat4d::from_mat4(Mat4::rotation_z(deg_to_rad(input.degrees)));
        world.m[3] = input.pos.x;
        world.m[7] = input.pos.y;
        world.m[11] = input.pos.z;
        InstanceState state{.instance_id=uint32_t(i+1),.weathering=s.env.weathering,
                            .moisture=s.env.moisture,.scorch=s.env.burn_severity,.snow=s.env.snow_load};
        scene.assets.push_back({&asset,world,state});
        Mat4 local = world.relative_to(origin);
        bounds.expand(asset.bounds.transformed(local));
        obstacles.push_back({&asset,local});
        for (auto volume : asset.cutouts) {
            volume.center = local.transform_point(volume.center);
            volume.axis_x = local.transform_vector(volume.axis_x);
            volume.axis_y = local.transform_vector(volume.axis_y);
            volume.target_z += local.m[11];
            cutouts.push_back(volume);
        }
    }
    auto hint = assets.empty() ? TerrainHint{} : assets.front().terrain_hint;
    AssetGeometry ground;
    if (!assets.empty() && s.terrain && hint.enabled) {
        // Keep terrain and its cutouts in the first asset's local metre frame.
        if (bounds.valid()) hint.patch_radius = std::max(hint.patch_radius,
            1.25f*max_component(vmax(abs_v(bounds.min),abs_v(bounds.max))*Vec3{1,1,0}));
        auto patch = geom_ops::build_terrain_patch(hint,cutouts,bounds,root.child("terrain"),
                                                   &ground.custom_materials,obstacles);
        ground.meshes.push_back(std::move(patch.terrain_mesh));
        ground.curves = std::move(patch.ground_curves);
        ground.prototypes = std::move(patch.scatter_prototypes);
        ground.instances = std::move(patch.scatter_instances);
        scene.assets.push_back({&ground,Mat4d::translation(origin),scene.assets.front().state});
    }
    fs::create_directories(s.output);
    for (const auto& view : s.views) {
        auto camera = frame(s,view,bounds,hint);
        auto r = render_scene(scene,camera,s.options);
        save(s,view,r,camera);
        std::cout << (s.output/(view+".png")) << " " << r.width << 'x' << r.height << " at "
                  << s.options.spp << " spp, build " << r.build_ms << " ms, trace " << r.trace_ms
                  << " ms, " << r.total_rays << " rays (" << r.total_rays/(1000*r.trace_ms)
                  << " Mray/s), denoise " << r.denoise_ms << " ms\n";
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc==1 || std::string_view(argv[1])=="--help" || std::string_view(argv[1])=="-h") {
        std::cout << usage << cli::plugin_usage;
        return argc==1 ? 1 : 0;
    }
    run(parse(argc,argv));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "sierra_render: " << e.what() << "\nRun sierra_render --help for usage.\n";
    return 1;
}
