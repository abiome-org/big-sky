#include "sierra/sculpt.hpp"
#include "plugin_options.hpp"
#include "lens.hpp"

#include <iostream>

using namespace sierra;
namespace fs = std::filesystem;
namespace {
constexpr const char* help = R"(Usage: sierra_sculpt (--asset FILE | --tile FILE.json | --terrain SPAN_M) [options]
  --asset FILE           Trusted .so plugin or .glb, .gltf, .obj, .ply mesh
  --tile FILE            Read-only Real2Sim tile, XY local metres and absolute Z
  --terrain SPAN_M       Square, north-up terrain centred on the origin
  --resolution N         Terrain vertices per side (default 257)
  --layer FILE           Replay a .sierra_sculpt.json (may be repeated)
  --seed N               Procedural base and render seed
  --param NAME=VALUE     Numeric asset parameter
  --export FILE          GLB, glTF + BIN, OBJ + MTL or PLY
  --crop X0,Y0,X1,Y1     Clip export to an XY rectangle
  --ascii                Write ASCII PLY
  --no-curves            Omit strand geometry on export
  --no-ground            Omit the inspection ground or tile terrain
  --terrain-only         Export just the editable DEM surface
  --capture-terrain FILE Resample a sculpted terrain mesh at --tile DEM sites
  --save-layer FILE      Write the captured .sierra_sculpt.json
  --binary               Store the captured height/mask arrays as float32
  --render FILE.png      Path-traced inspection view
  --nir FILE.png         Grayscale 850 nm view of the same acquisition
  --cam-pos X,Y,Z --cam-look X,Y,Z --vfov DEG --exposure EV
  --width PX --height PX --spp N --bounces N --threads N --no-denoise
  --sun-elev DEG --sun-azim DEG --aperture M --focus M
  --atmo-preset NAME     Physical atmosphere or volumetric cloud preset
Layers are trusted input. Instance sources may execute native plugins.
Version 1 layers accept arrays of patches, terrain, meshes, tubes and instances.
Use the operation names and field units in sierra/sculpt.hpp.
)";
template <class T> T number(std::string_view text) {
    T v;
    auto end = text.data() + text.size();
    auto [p, ec] = std::from_chars(text.data(), end, v);
    if (ec != std::errc{} || p != end || !std::isfinite(v))
        throw std::invalid_argument("Invalid number " + std::string(text));
    return v;
}
MeshCrop crop(std::string_view s) {
    auto k = s.find(',');
    if (k == s.npos) throw std::invalid_argument("Expected X0,Y0,X1,Y1");
    auto rest = parse_position(s.substr(k + 1)).to_float();
    return {{number<float>(s.substr(0, k)), rest.x}, {rest.y, rest.z}};
}
void ground(CompiledTile& t, float span, int n, const AssetGeometry* a, Seed seed) {
    t.rows = t.cols = n;
    t.min_xy = Vec2(-span * .5f);
    t.max_xy = Vec2(span * .5f);
    auto& m = t.scene.terrain;
    m.default_material = a ? a->terrain_hint.ground_material : mat_id(BuiltinMaterial::SierraGraniteMossy);
    m.default_part = 1;
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            float u = float(x) / (n - 1), v = float(y) / (n - 1);
            Vec3 p{(u - .5f) * span, (.5f - v) * span, 0};
            p.z = a ? geom_ops::sample_terrain_height(p.x, p.y, a->terrain_hint, a->cutouts, seed)
                    : .055f * p.y + .012f * span * fbm(p * (3 / span), 3);
            m.positions.push_back(p);
            m.uvs.emplace_back(u, v);
            if (x + 1 < n && y + 1 < n) {
                uint32_t i = y * n + x, c = n;
                m.indices.insert(m.indices.end(), {i, i + c, i + 1, i + 1, i + c, i + c + 1});
            }
        }
    geom_ops::compute_normals(m);
}
void prepare(const fs::path& path) {
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
}
int run(int argc, char** argv) {
    fs::path asset_path, tile_path, export_path, render_path, nir_path, capture, save_layer;
    bool binary = false;
    std::vector<SculptLayer> layers;
    CameraSpec camera;
    RenderOptions options;
    options.spp = 16;
    MeshExportOptions output;
    AssetParams params;
    float span = 0;
    int n = 257;
    bool eye = false, target = false;
    std::optional<float> elevation, azimuth;
    std::string preset;
    cli::PluginOptions plugins;
    for (int i = 1; i < argc; ++i) {
        std::string_view flag = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("Missing value for " + std::string(flag));
            return argv[i];
        };
        auto real = [&] { return number<float>(value()); };
        auto integer = [&] { return number<int>(value()); };
        if (flag == "--help" || flag == "-h") {
            std::cout << help << cli::plugin_usage;
            return 0;
        } else if (flag == "--asset")
            asset_path = value();
        else if (flag == "--tile")
            tile_path = value();
        else if (flag == "--terrain")
            span = real();
        else if (flag == "--resolution")
            n = integer();
        else if (flag == "--layer")
            layers.push_back(SculptLayer::load(value()));
        else if (flag == "--seed")
            options.seed = number<uint64_t>(value());
        else if (flag == "--param") {
            auto s = value();
            auto k = s.find('=');
            if (!k || k == s.npos) throw std::invalid_argument("Expected NAME=VALUE");
            params.scalars[s.substr(0, k)] = number<float>(s.substr(k + 1));
        } else if (flag == "--export")
            export_path = value();
        else if (flag == "--crop")
            output.crop = crop(value());
        else if (flag == "--ascii")
            output.binary_ply = false;
        else if (flag == "--no-curves")
            output.include_curves = false;
        else if (flag == "--no-ground")
            output.include_terrain = false;
        else if (flag == "--terrain-only") {
            output.include_assets = false;
            output.include_curves = false;
        } else if (flag == "--capture-terrain")
            capture = value();
        else if (flag == "--save-layer")
            save_layer = value();
        else if (flag == "--binary")
            binary = true;
        else if (flag == "--render")
            render_path = value();
        else if (flag == "--nir")
            nir_path = value();
        else if (flag == "--cam-pos") {
            camera.position = parse_position(value());
            eye = true;
        } else if (flag == "--cam-look") {
            camera.look_at = parse_position(value());
            target = true;
        } else if (flag == "--vfov")
            camera.vfov_deg = real();
        else if (flag == "--aperture")
            camera.aperture_radius = real();
        else if (flag == "--focus")
            camera.focus_dist = real();
        else if (flag == "--exposure")
            camera.exposure_ev = real();
        else if (flag == "--width")
            camera.width = integer();
        else if (flag == "--height")
            camera.height = integer();
        else if (flag == "--spp")
            options.spp = integer();
        else if (flag == "--bounces")
            options.max_bounces = integer();
        else if (flag == "--threads")
            options.num_threads = integer();
        else if (flag == "--no-denoise")
            options.denoise = false;
        else if (flag == "--sun-elev")
            elevation = real();
        else if (flag == "--sun-azim")
            azimuth = real();
        else if (flag == "--atmo-preset")
            preset = value();
        else if (!plugins.parse(flag, value))
            throw std::invalid_argument("Unknown option " + std::string(flag));
    }
    if (int(!asset_path.empty()) + int(!tile_path.empty()) + int(span > 0) != 1)
        throw std::invalid_argument("Choose one of --asset, --tile or --terrain");
    if (n < 2 || n > 8192 || eye != target || options.spp < 1 || options.max_bounces < 0 ||
        options.num_threads < 0 || camera.width < 1 || camera.height < 1 || camera.vfov_deg <= 0 ||
        camera.vfov_deg >= 180)
        throw std::invalid_argument("Invalid resolution, sampling or camera options");
    if (capture.empty() != save_layer.empty() || (!capture.empty() && tile_path.empty()) ||
        (binary && capture.empty()))
        throw std::invalid_argument("Capture requires --tile, --capture-terrain and --save-layer");
    CompiledTile tile;
    auto& scene = tile.scene;
    Seed seed = Seed::from_u64(options.seed);
    AssetGeometry asset;
    bool render = !render_path.empty() || !nir_path.empty(), edited_scene = false;
    for (auto& layer : layers) {
        edited_scene |= !layer.terrain.empty() || !layer.patches.empty() || !layer.instances.empty();
        if (asset_path.empty() && (!layer.meshes.empty() || !layer.tubes.empty()))
            throw std::invalid_argument("Mesh and skeleton strokes need --asset");
    }
    geom_ops::GeometryOnlyScope no_shading(!render);
    AABB bounds;
    if (!asset_path.empty()) {
        asset = load_sculpt_asset(asset_path, seed.child("asset", 0), params);
        for (auto& layer : layers)
            apply_sculpt_layer(asset, layer);
        auto stats = geom_ops::compute_asset_stats(asset);
        bounds = asset.bounds;
        std::cout << asset.asset_name << "  " << stats.unique_vertices << " vertices, " << stats.unique_triangles
                  << " triangles, " << stats.skeleton_nodes << " tube nodes, " << stats.total_instances
                  << " instances\n";
        scene.assets.push_back({&asset, {}, {.instance_id = 1}});
        auto& record = tile.instances.emplace_back();
        record.instance_id = 1;
        record.kind = asset.category;
        if (edited_scene)
            ground(tile, 2 * asset.terrain_hint.patch_radius, n, &asset, seed.child("terrain"));
        else if (render && output.include_terrain && asset.terrain_hint.enabled) {
            GroundObstacle obstacle{&asset, {}};
            auto patch = geom_ops::build_terrain_patch(asset.terrain_hint, asset.cutouts, bounds,
                                                       seed.child("terrain"), &scene.materials, {&obstacle, 1});
            scene.terrain = std::move(patch.terrain_mesh);
            scene.terrain_curves = std::move(patch.ground_curves);
            scene.terrain_prototypes = std::move(patch.scatter_prototypes);
            scene.terrain_instances = std::move(patch.scatter_instances);
        }
    } else if (!tile_path.empty())
        tile = compile_tile(tile_path);
    else
        ground(tile, span, n, nullptr, seed);
    if (edited_scene)
        for (auto& layer : layers)
            apply_sculpt_layer(tile, layer);
    if (!capture.empty()) {
        MeshImportOptions import;
        import.bake.compute_ao = import.bake.compute_sky_exposure = import.bake.compute_curvature = false;
        auto patch = capture_terrain_patch(tile, import_mesh(capture, import));
        SculptLayer layer;
        if (patch) layer.patches.push_back(std::move(*patch));
        prepare(save_layer);
        layer.save(save_layer, binary);
        apply_sculpt_layer(tile, layer);
    }
    if (asset_path.empty()) {
        bounds = geom_ops::compute_mesh_bounds(scene.terrain);
        std::cout << tile.cols << " x " << tile.rows << " terrain, " << scene.assets.size() << " placed assets\n";
    }
    std::cout << "Bounds [" << bounds.min.x << ", " << bounds.min.y << ", " << bounds.min.z << "] to ["
              << bounds.max.x << ", " << bounds.max.y << ", " << bounds.max.z << "]\n";
    if (!export_path.empty()) {
        prepare(export_path);
        if (!asset_path.empty() && !edited_scene)
            export_mesh(export_path, asset, output);
        else
            export_mesh(export_path, tile, output);
    }
    if (!render) return 0;
    if (!output.include_terrain) {
        scene.terrain = {};
        scene.terrain_curves.clear();
        scene.terrain_instances.clear();
    }
    if (!eye) {
        auto direction = normalize(asset_path.empty() ? Vec3{.22f, -1, .67f} : Vec3{.42f, -1, .23f});
        float dist = .6f * length(bounds.extent()) / std::sin(deg_to_rad(camera.vfov_deg * .5f));
        camera.look_at = Vec3d(bounds.center());
        camera.position = Vec3d(bounds.center() + direction * dist);
    }
    if (!preset.empty())
        tile.set_atmosphere(preset);
    else if (!plugins.overrides.empty() && scene.sky.atmosphere.legacy_turbidity)
        tile.set_atmosphere("rural");
    if (!plugins.overrides.empty() || !plugins.plugins.empty()) {
        if (!plugins.overrides.empty() && scene.sky.atmosphere.legacy_turbidity)
            throw std::invalid_argument("Cloud overrides require a physical atmosphere preset");
        plugins.apply(scene.sky.atmosphere);
    }
    if (elevation) scene.sky.sun_elevation_deg = *elevation;
    if (azimuth) scene.sky.sun_azimuth_deg = *azimuth;
    options.render_nir = !nir_path.empty();
    auto image = render_scene(scene, camera, options);
    float ev = camera.exposure_ev.value_or(metered_exposure(image.denoised_hdr));
    auto save = [&](const fs::path& path, const std::vector<Vec3>& pixels) {
        prepare(path);
        if (!save_beauty_png(path.string(), pixels, image.width, image.height, ev))
            throw std::runtime_error("Cannot write " + path.string());
    };
    if (!render_path.empty()) save(render_path, image.denoised_hdr);
    if (options.render_nir) {
        std::vector<Vec3> nir;
        for (auto x : image.nir_850)
            nir.emplace_back(x);
        save(nir_path, nir);
    }
    std::cout << image.total_rays << " rays, " << image.trace_ms << " ms, EV " << ev << '\n';
    return 0;
}
} // namespace
int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "sierra_sculpt: " << e.what() << '\n';
        return 1;
    }
}
