#include "world_internal.hpp"

#include "sierra/plugin.hpp"

#include <bit>
#include <dlfcn.h>
#include <mutex>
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
    auto rgb = mat.reflectance.to_linear_srgb();
    auto base = Spectrum12::from_rgb_and_nir(rgb, 0);
    auto target = Spectrum12::from_rgb_and_nir(rgb * scale, 0);
    for (int i = 0; i < Spectrum12::kBands && Spectrum12::kWavelengthsNm[i] <= 720; ++i)
        mat.reflectance.v[i] = saturate(mat.reflectance.v[i] + target.v[i] - base.v[i]);
    for (int i = 0; i < Spectrum12::kBands; ++i)
        if (Spectrum12::kWavelengthsNm[i] > 720)
            mat.reflectance.v[i] = saturate(mat.reflectance.v[i] * nir_scale);
    return lib.register_material(std::move(mat));
}

namespace {

template <class T> std::vector<T> raster(const fs::path& path, size_t count) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 && sizeof(Vec4) == 16);
    if (fs::file_size(path) != count * sizeof(T))
        throw std::runtime_error("Unexpected raster size for " + path.string());
    std::vector<T> data(count);
    if (!std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(data.data()), count * sizeof(T)))
        throw std::runtime_error("Cannot read " + path.string());
    return data;
}

Vec2 grid(const CompiledTile& t, Vec2 p) {
    auto size = t.max_xy - t.min_xy;
    return {clampf((p.x - t.min_xy.x) / size.x, 0, 1) * (t.cols - 1),
            clampf((t.max_xy.y - p.y) / size.y, 0, 1) * (t.rows - 1)};
}

// A bilinear texture integrated across one texel averages an eighth of
// each neighbour into the centre on each axis. Precompensate that loss
// once on measured ground before shading, without adding new extrema.
void reconstruct_ground(TerrainRaster& r) {
    int w = r.albedo_cols, h = r.albedo_rows;
    auto src = r.albedo_rgbnir;
    for (int y = 1; y + 1 < h; ++y)
        for (int x = 1; x + 1 < w; ++x) {
            int i = y*w + x;
            auto restore = [&](float Vec4::*channel) {
                float center = src[i].*channel;
                float lo = center, hi = center, sum = 0;
                for (int j : {i-1, i+1, i-w, i+w}) {
                    float sample = src[j].*channel;
                    lo = std::min(lo, sample);
                    hi = std::max(hi, sample);
                    sum += sample;
                }
                return clampf(center + .125f * (4*center - sum), lo, hi);
            };
            r.albedo_rgbnir[i] = {restore(&Vec4::x), restore(&Vec4::y), restore(&Vec4::z), restore(&Vec4::w)};
        }
}

void terrain(Builder& builder, const Value& v, const fs::path& dir) {
    auto& t = builder.tile;
    auto& m = t.scene.terrain;
    int rows = t.rows = v.at("rows").number<int>();
    int cols = t.cols = v.at("cols").number<int>();
    if (rows < 2 || cols < 2 || size_t(rows) * cols > INT32_MAX / 2) throw std::runtime_error("Invalid DEM grid");
    size_t count = size_t(rows) * cols;
    auto file = [&](const char* field) { return t.inputs.emplace_back(dir / v.at(field).as<std::string>()); };
    auto dem = raster<float>(file("dem_f32"), count);
    auto ground = builder.material(v.get("default_ground_material", "sierra_soil"), B::SierraSoil);
    auto cliff = builder.material(v.get("cliff_rock_material", "sierra_granite"), B::SierraGranite);
    if (t.passes.materials && (v.find("albedo_rgbnir_f32") || v.find("landcover_u8"))) {
        auto texture = std::make_shared<TerrainRaster>();
        auto& r = *texture;
        auto& bounds = v.object("bounds_xy");
        r.min_xy = {bounds.get("x_min", t.min_xy.x), bounds.get("y_min", t.min_xy.y)};
        r.max_xy = {bounds.get("x_max", t.max_xy.x), bounds.get("y_max", t.max_xy.y)};
        if (r.min_xy.x >= r.max_xy.x || r.min_xy.y >= r.max_xy.y)
            throw std::runtime_error("Invalid terrain raster bounds");
        auto pixels = [](int h, int w) {
            if (h < 1 || w < 1 || size_t(h) * w > INT32_MAX)
                throw std::runtime_error("Invalid terrain raster dimensions");
            return size_t(h) * w;
        };
        if (v.find("albedo_rgbnir_f32")) {
            r.albedo_rows = v.get("albedo_rows", rows);
            r.albedo_cols = v.get("albedo_cols", cols);
            r.albedo_rgbnir = raster<Vec4>(file("albedo_rgbnir_f32"), pixels(r.albedo_rows, r.albedo_cols));
            m.albedo_blend = saturate(v.get("albedo_blend", .75f));
            for (auto p : r.albedo_rgbnir)
                for (float c : {p.x, p.y, p.z, p.w})
                    if (!(c >= 0 && c <= 1)) throw std::runtime_error("Invalid RGB/NIR reflectance");
            if (t.passes.micro_detail && t.sensor.profile == SensorProfile::Naip && !t.sensor.line_spread)
                reconstruct_ground(r);
        }
        if (v.find("landcover_u8")) {
            r.landcover_rows = v.get("landcover_rows", r.albedo_rows ? r.albedo_rows : rows);
            r.landcover_cols = v.get("landcover_cols", r.albedo_cols ? r.albedo_cols : cols);
            r.landcover = raster<uint8_t>(file("landcover_u8"), pixels(r.landcover_rows, r.landcover_cols));
            for (auto code : r.landcover)
                if (code > 5 && code != 14) throw std::runtime_error("Unsupported terrain landcover code");
        }
        r.materials[1] = ground;
        r.materials[2] = cliff;
        // The DEM represents the whole turf layer backed by soil. A
        // transmitting leaf here would admit sky light from below ground.
        auto turf = t.scene.materials.get(builder.material("turfgrass", B::LiveGrass));
        turf.mat_class = MaterialClass::OpaqueDielectric;
        turf.transmittance = Spectrum12(0);
        turf.roughness = .95f;
        turf.ior = 1.14f;
        turf.coat_weight = 0;
        turf.name += "/ground";
        r.materials[3] = t.scene.materials.register_material(std::move(turf));
        r.materials[4] = builder.material("shallow_water", B::ShallowWater);
        r.materials[5] = builder.material("asphalt_weathered", B::AsphaltWeathered);
        r.materials[14] = builder.material("driveway_concrete", B::CastConcrete);
        m.terrain_raster = std::move(texture);
    }
    float limit = std::cos(deg_to_rad(v.get("cliff_slope_deg", 34.f)));
    m.positions.reserve(count);
    m.indices.reserve(6 * count);
    m.face_materials.reserve(2 * count);
    m.face_parts.reserve(2 * count);
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            float z = dem[size_t(y) * cols + x];
            if (!std::isfinite(z)) throw std::runtime_error("Non-finite DEM elevation");
            m.positions.push_back({lerpf(t.min_xy.x, t.max_xy.x, float(x) / (cols - 1)),
                                   lerpf(t.max_xy.y, t.min_xy.y, float(y) / (rows - 1)), z});
        }
    auto face = [&](uint32_t i, uint32_t j, uint32_t k) {
        auto& p = m.positions;
        auto normal = normalize(cross(p[j] - p[i], p[k] - p[i]));
        bool rock = normal.z < limit;
        m.indices.insert(m.indices.end(), {i, j, k});
        m.face_materials.push_back(rock ? cliff : ground);
        m.face_parts.push_back(rock ? 2 : 1);
    };
    for (int y = 0; y < rows - 1; ++y)
        for (int x = 0; x < cols - 1; ++x) {
            uint32_t i = y * cols + x;
            face(i, i + cols, i + 1);
            face(i + 1, i + cols, i + cols + 1);
        }
}

// Only SDK modules are executable. Survey JSON may name a generator but
// cannot introduce a path to a library in a project or a working directory.
fs::path asset_module(const std::string& name) {
    if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != name.npos)
        throw std::runtime_error("Expected an asset module name");
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void*>(&compile_tile), &info) || !info.dli_fname)
        throw std::runtime_error("Cannot locate Big Sky SDK");
    auto lib = fs::canonical(info.dli_fname).parent_path();
    auto assets = lib / "sierra" / "assets";
    if (!fs::is_directory(assets)) assets = lib / "assets";
    return assets / (name + ".so");
}

// Generated materials can own typed resources whose destructors live in
// the module. Keep the code mapped for the lifetime of its scene data.
const LoadedAssetPlugin& generator(const fs::path& path, const std::string& name) {
    static std::mutex mutex;
    static std::map<fs::path, LoadedAssetPlugin> modules;
    std::lock_guard lock(mutex);
    if (auto it = modules.find(path); it != modules.end()) return it->second;
    std::string error;
    auto plugin = LoadedAssetPlugin::load(path.string(), &error);
    if (!plugin.valid()) throw std::runtime_error("Cannot load asset " + name + ": " + error);
    if (plugin.info().api_version != kPluginApiVersion || plugin.info().name != name)
        throw std::runtime_error("Asset API or name mismatch for " + name);
    return modules.emplace(path, std::move(plugin)).first->second;
}

Mat4 grade_frame(const CompiledTile& t, Vec2 p, float yaw, float radius, float lift) {
    Vec2 x{std::cos(yaw), std::sin(yaw)}, y = left(x);
    auto grade = [&](Vec2 axis, float span) {
        return (t.elevation(p + axis * span) - t.elevation(p - axis * span)) / (2 * span);
    };
    auto u = normalize(xyz(x, grade(x, radius)));
    auto n = normalize(cross(u, xyz(y, grade(y, radius * .65f))));
    return Mat4::from_basis(u, cross(n, u), n, xyz(p, t.elevation(p) + lift));
}

void place_prop(Builder& builder, const Value& v, InstanceMeta& meta) {
    auto& t = builder.tile;
    const auto name = v.at("plugin").as<std::string>();
    int variant = v.get("variant", 0);
    auto key = std::pair{name, variant};
    auto& model = builder.props[key];
    bool vehicle = name == "suburban_vehicle";
    bool rock = name == "granite_outcrop";
    if (!model) {
        auto path = asset_module(name);
        const auto& plugin = generator(path, name);
        AssetParams params;
        if (vehicle) {
            constexpr std::pair<const char*, const char*> styles[] = {
                {"sedan", "silver"}, {"suv", "white"}, {"pickup", "slate_blue"},
                {"sedan", "crimson"}, {"suv", "charcoal"}, {"van", "white"}};
            const auto& [type, paint] = styles[uint32_t(variant) % std::size(styles)];
            params.strings = {{"style", type}, {"paint_preset", paint}};
            params.scalars = {{"parking_pad", 0}, {"wheel_turn_deg", 0}};
        }
        model = &builder.asset(name);
        if (!plugin.generate(Seed::from_string(name).child(variant), params, {}, *model))
            throw std::runtime_error("Asset generation failed for " + name);
        model->bounds = geom_ops::compute_asset_bounds(*model);
        if (!model->bounds.valid()) throw std::runtime_error("Empty asset " + name);
        if (std::find(t.inputs.begin(), t.inputs.end(), path) == t.inputs.end()) t.inputs.push_back(path);
    }
    float scale = positive(v.get("scale", 1.f), "scale");
    Vec2 p{v.at("x").number<float>(), v.at("y").number<float>()};
    float lift = v.get("z_offset_m", vehicle ? .024f : 0.f);
    auto xf = grade_frame(t, p, deg_to_rad(v.get("yaw_deg", 0.f)), vehicle ? 1.55f : 1.f, lift) * Mat4::scale(scale);
    Vec3 size = model->bounds.extent() * scale;
    meta.area_m2 = size.x * size.y;
    meta.height_m = size.z;
    meta.kind = vehicle ? "vehicle" : name;
    t.scene.assets.push_back({model, Mat4d::from_mat4(xf),
                              {.instance_id = meta.instance_id, .part_override = PartId(rock ? 2 : 13)}});
}

// Each patch has its own bottom-level acceleration structure. A tile stores
// a transform and a spectral adjustment per occupied square, never a copy of
// the blades. Keep prototype and instance vectors in lockstep for this batch.
size_t patch(CompiledTile& t, std::string name) {
    auto& scene = t.scene;
    auto& group = scene.terrain_instances.emplace_back();
    group.prototype_index = scene.terrain_prototypes.size();
    scene.terrain_prototypes.emplace_back().name = std::move(name);
    return scene.terrain_instances.size() - 1;
}

void turf_patch(Builder& b, Seed seed, int cells) {
    bool fine = cells == 1;
    float width = .5f * cells;
    auto& t = b.tile;
    patch(t, "turf");
    auto& curves = t.scene.terrain_prototypes.back().curves;
    curves.resize(2);
    curves[0].material = b.material("turfgrass", B::LiveGrass);
    curves[1].material = mat_id(B::DryGrass);
    curves[0].part = curves[1].part = 3;
    auto& forbs = t.scene.terrain_prototypes.back().meshes.emplace_back();
    Rng rng(seed);
    for (auto center : geom_ops::poisson_disk(seed, Vec2(-.5f), Vec2(.5f), fine ? .083f : (cells == 2 ? .062f : .066f))) {
        // Overlap round tufts with a sparse, shorter fringe. The normalized
        // radius leaves room for blade lean outside the last clump of roots.
        float fringe = smoothstep(.32f, .50f, length(center));
        if (rng.uniform() < fringe) continue;
        float height = rng.range(.033f, .102f) * (1 - .54f * fringe);
        if (rng.chance(fine ? .20f : .09f)) {
            auto c = xyz(center, height * .65f);
            curves[0].add_strand({xyz(center, -.022f), c}, {.0011f, .0006f});
            float turn = rng.uniform() * kTwoPi;
            for (int k = 0; k < 3; ++k) {
                float phi = turn + k * kTwoPi / 3;
                float len = rng.range(.014f, .031f) / width;
                Vec3 d{std::cos(phi) * len, std::sin(phi) * len, rng.range(.001f, .012f)};
                Vec3 side{-.42f * d.y, .42f * d.x, .002f};
                Vec3 mid = c + d * .66f;
                quad(forbs, c, mid - side, c + d, mid + side, curves[0].material, 3);
            }
        }
        for (int k = 0; k < (cells <= 2 ? 11 : 6); ++k) {
            float a = kTwoPi * rng.uniform();
            Vec3 lean{std::cos(a), std::sin(a), 0};
            auto root = xyz(center) + lean * rng.range(0, .039f / width);
            float h = height * rng.range(.66f, 1.2f);
            auto bend = lean * rng.range(.009f, .046f / width) + Vec3{.007f, -.005f, 0};
            float w = rng.range(.00074f, .00162f) / width;
            int dry = rng.chance(.065f);
            float tint_s = rng.range(-.6f, .85f);
            curves[dry].add_strand(
                {root - Vec3{0, 0, cells < 4 ? .018f : .044f}, root + bend * .33f + Vec3{0, 0, .73f * h},
                 root + bend + Vec3{0, 0, h}}, {w, .85f * w, .00013f}, tint_s);
        }
    }
}

void litter_patch(Builder& b, Seed seed) {
    auto& t = b.tile;
    patch(t, "root bed");
    auto& proto = t.scene.terrain_prototypes.back();
    auto& soil = proto.meshes.emplace_back();
    auto duff = b.material("forest_duff", B::PineDuffLitter);
    Rng rng(seed);
    constexpr int n = 24;
    float edge[n];
    for (auto& value : edge) value = rng.range(.66f, 1.09f);
    auto bed = [](float u) { return .095f * (1 - smoothstep(.08f, 1.f, u)) - .035f * u * u; };
    auto point = [&](int k, float r) {
        float a = kTwoPi * k / n;
        return Vec3{r * edge[k % n] * std::cos(a), r * edge[k % n] * std::sin(a), bed(r)};
    };
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < 5; ++i) {
            float l = i * .2f, h = l + .2f;
            quad(soil, point(k, l), point(k, h), point(k + 1, h), point(k + 1, l), duff, 1);
        }
    }
    auto& leaves = proto.meshes.emplace_back();
    proto.curves.reserve(2);
    auto& shoots = proto.curves.emplace_back();
    shoots.material = b.material("turfgrass", B::LiveGrass);
    shoots.part = 3;
    auto& needles = proto.curves.emplace_back();
    needles.material = mat_id(B::DryGrass);
    needles.part = 1;
    for (auto p : geom_ops::poisson_disk(seed, Vec2(-1), Vec2(1), .076f)) {
        float phase = (1 + std::atan2(p.y, p.x) / kTwoPi) * n;
        int i = int(phase);
        float r = length(p) / lerpf(edge[i % n], edge[(i + 1) % n], phase - i);
        if (r < .14f || r > 1.f) continue;
        auto c = xyz(p, bed(r) + .004f);
        float a = kTwoPi * rng.uniform();
        Vec3 u{std::cos(a), std::sin(a), rng.range(-.15f, .15f)};
        Vec3 v{-u.y, u.x, rng.range(.2f, .56f)};
        u *= rng.range(.018f, .052f);
        if (r > .52f && rng.chance(.4f)) {
            for (int j = 0; j < 14; ++j) {
                float a = kTwoPi * rng.uniform();
                auto bend = Vec3{std::cos(a), std::sin(a), 0} * rng.range(.018f, .088f);
                auto rise = Vec3{0,0,rng.range(.038f, .134f)};
                shoots.add_strand({c - Vec3{0,0,.015f}, c + (bend + rise) * .34f + rise * .38f,
                                   c + bend + rise}, {.0024f,.0018f,.0001f}, rng.range(-.7f,.45f));
            }
        }
        if (rng.chance(.47f)) {
            v *= rng.range(.011f, .022f);
            auto mat = rng.chance(.5f) ? needles.material : duff;
            triangle(leaves, c - u, c + u, c + v, mat, 1);
            triangle(leaves, c - u, c + Vec3{v.x, v.y, -v.z} * -.82f, c + u, mat, 1);
        } else {
            for (int j = -1; j <= 1; ++j)
                needles.add_strand({c - u, c + u + v * (.006f * j)}, {.0011f, .00025f}, rng.range(-1, 1));
        }
    }
}

void ground_cover(Builder& b, const Value& root) {
    auto& t = b.tile;
    auto& groups = t.scene.terrain_instances;
    auto& raster = t.scene.terrain.terrain_raster;
    Seed seed = Seed::from_u64(t.seed).child("ground");
    auto space = [&](Vec2 p) {
        if (b.paving.empty()) return INFINITY;
        auto q = (p - t.min_xy) / b.cell - Vec2(.5f);
        int x = int(std::floor(q.x)), y = int(std::floor(q.y));
        auto row = [&](int j) {
            auto d = b.paving.data() + std::clamp(j, 0, b.rows - 1) * b.cols;
            auto at = [&](int i) { return std::min(8.f, d[std::clamp(i, 0, b.cols - 1)]); };
            return lerpf(at(x), at(x + 1), q.x - x);
        };
        return lerpf(row(y), row(y + 1), q.y - y);
    };
    auto pixel = [&](Vec2 p, int rows, int cols) {
        auto span = raster->max_xy - raster->min_xy;
        auto x = std::lround(saturate((p.x - raster->min_xy.x) / span.x) * (cols - 1));
        auto y = std::lround(saturate((raster->max_xy.y - p.y) / span.y) * (rows - 1));
        return y * cols + x;
    };
    auto cover = [&](Vec2 p) {
        if (!raster || raster->landcover.empty()) return 0;
        return int(raster->landcover[pixel(p, raster->landcover_rows, raster->landcover_cols)]);
    };
    size_t beds = groups.size();
    for (auto& plant : root.items("vegetation")) {
        if (plant.get("height_m", 0.f) < 3.f) continue;
        Vec2 p{plant.at("x").number<float>(), plant.at("y").number<float>()};
        if (space(p) < .2f || cover(p) > 3) continue;
        if (beds == groups.size())
            for (int k = 0; k < 4; ++k) litter_patch(b, seed.child("duff", k));
        auto id = plant.at("instance_id").number<uint32_t>();
        Rng rng(seed.child(id));
        float radius = std::min(space(p), clampf(.32f * plant.get("crown_radius_m", 2.f), .44f, 1.16f));
        auto xf = grade_frame(t, p, kTwoPi * rng.uniform(), radius * .65f, 0);
        int bed = rng.range_int(0, 3);
        float ry = radius * rng.range(.68f, 1.2f);
        groups[beds + bed].add(xf * Mat4::scale({radius, ry, 1}));
    }
    if (!raster || raster->landcover.empty()) return;
    // Use smaller patches in the verge where a coarse patch straddles
    // the concrete. In open country a single placement covers 4 m².
    size_t turf = groups.size();
    for (int i = 0; i < 12; ++i) turf_patch(b, seed.child("lawn", i), 1 << (i / 4));
    size_t rock = groups.size();
    for (int i = 0; i < 4; ++i) {
        patch(t, "talus");
        auto& proto = t.scene.terrain_prototypes.back();
        proto.meshes.push_back(geom_ops::make_displaced_rock(seed.child("rock", i), {.63f, .45f, .42f},
            {.subdivisions = 2, .material = raster->materials[2], .part = 2}));
    }
    const auto& leaf = t.scene.materials.get(b.material("turfgrass", B::LiveGrass));
    Vec3 blade = vmax(leaf.reflectance.to_linear_srgb(), Vec3(.015f));
    auto fill = [&](Vec2 p, int cells, size_t cell) {
        Rng rng(seed.child("placement", cell));
        p += rng.disk() * (.24f * b.cell * cells);
        int kind = cover(p);
        if (kind == 2 && cells > 1 && rng.chance(.0175f * cells * cells)) {
            float size = rng.range(.28f, 1.05f);
            auto xf = grade_frame(t, p, kTwoPi * rng.uniform(), .43f, -.08f * size);
            groups[rock + rng.range_int(0, 3)].add(xf * Mat4::scale(size));
        }
        if (kind != 3) {
            // Feather turf into bare soil, with small off-grid clumps. No
            // fringe crosses a surveyed hard surface or the graded strip.
            if (kind != 1 || cells > 2 || rng.chance(.35f)) return;
            Vec2 x{b.cell, 0}, y{0, b.cell};
            if (cover(p+x) != 3 && cover(p-x) != 3 && cover(p+y) != 3 && cover(p-y) != 3) return;
            cells = 1;
        }
        InstanceState state;
        if (!raster->albedo_rgbnir.empty()) {
            auto a = raster->albedo_rgbnir[pixel(p, raster->albedo_rows, raster->albedo_cols)];
            // The sensor sees an unresolved mixture of turf and stems.
            // Match their color to the local prior independently of the
            // catalog spectrum used for the individual blades.
            state.tint_scale = clamp(a.xyz() / blade, .65f, 3.2f);
            state.nir_scale = clampf(a.w / std::max(.08f, leaf.reflectance.nir_850nm()), .3f, 1.17f);
        }
        float gap = space(p);
        if (gap < .085f) return;
        float step = b.cell * cells;
        float diameter = std::min(step * rng.range(1.40f, 1.78f), 1.58f * (gap - .035f));
        // Probe the rim for unmeshed hardscape and thin out at the edge
        // of a lawn. A patch's UV frame follows the terrain, including yaw.
        float yaw = kTwoPi * rng.uniform();
        for (int i = 0; i < 8; ++i) {
            float a = yaw + kTwoPi * i / 8;
            int rim = cover(p + Vec2{std::cos(a), std::sin(a)} * (.5f * diameter));
            if (rim >= 4) diameter *= .68f;
            else if (rim != 3) diameter *= .94f;
        }
        if (kind != 3) diameter *= .62f;
        if (diameter < .075f) return;
        auto xf = grade_frame(t, p, yaw, diameter * .42f, 0) *
                  Mat4::scale({diameter, diameter * rng.range(.82f, 1.f),
                               rng.range(.75f, 1.13f) * std::min(1.f, diameter / step)});
        groups[turf + 4 * std::countr_zero(unsigned(cells)) + rng.range_int(0, 3)].add(xf, state);
    };
    for (int y = 0; y < b.rows; y += 4)
        for (int x = 0; x < b.cols; x += 4) {
            Vec2 p = t.min_xy + Vec2{x + 2.f, y + 2.f} * b.cell;
            if (space(p) > std::max(6.5f, 4 * b.cell) && x + 4 <= b.cols && y + 4 <= b.rows) {
                fill(p, 4, y * b.cols + x);
                continue;
            }
            int stride = space(p) > 4 * b.cell ? 2 : 1;
            for (int j = y; j < std::min(y + 4, b.rows); j += stride)
                for (int i = x; i < std::min(x + 4, b.cols); i += stride) {
                    Vec2 center = t.min_xy + Vec2{i + stride * .5f, j + stride * .5f} * b.cell;
                    if (space(center) <= -.25f * b.cell * stride) continue;
                    if (stride == 2) {
                        Vec2 q = center - Vec2(.5f * b.cell), dx{b.cell, 0}, dy{0, b.cell};
                        int kind = cover(center);
                        if (cover(q) != kind || cover(q+dx) != kind || cover(q+dy) != kind ||
                            cover(q+dx+dy) != kind) {
                            for (int v = 0; v < 2; ++v)
                                for (int u = 0; u < 2; ++u)
                                    fill(q + dx*u + dy*v, 1, (j+v)*b.cols + i+u);
                            continue;
                        }
                    }
                    fill(center, stride, j * b.cols + i);
                }
        }
}

// Subdivide only near bends and along long spans. End tangents are limited by
// the shorter adjacent segment so closely spaced survey points cannot overshoot.
Polygon centerline(const Polygon& p, float width) {
    Polygon path{p.front()};
    auto tangent = [&](size_t i) {
        if (!i) return p[1] - p[0];
        if (i + 1 == p.size()) return p[i] - p[i - 1];
        auto a = p[i] - p[i - 1], b = p[i + 1] - p[i];
        return (unit(a) + unit(b)) * (.5f * std::min(length(a), length(b)));
    };
    for (size_t i = 1; i < p.size(); ++i) {
        auto a = p[i - 1], b = p[i], ta = tangent(i - 1), tb = tangent(i);
        int n = int(std::ceil(length(b - a) / clampf(width * .24f, .4f, 2.f)));
        for (int j = 1; j <= n; ++j) {
            float u = float(j) / n;
            path.push_back(a + (b - a) * (u * u * (3 - 2 * u)) + (ta * (1 - u) - tb * u) * (u * (1 - u)));
        }
    }
    return path;
}

// Split each strip along DEM edges, including the cell diagonal. This keeps
// painted lines and shoulders at a constant offset even on a folded surface.
float drape(const CompiledTile& t, Mesh& m, const Polygon& strip, float offset, MaterialId material, PartId part,
            Vec2 axis_a = {}, Vec2 axis_b = {}, float half_w = 0) {
    double area = 0;
    Vec2 lo(t.cols, t.rows), hi;
    for (auto p : strip) {
        auto g = grid(t, p);
        lo = {std::min(lo.x, g.x), std::min(lo.y, g.y)};
        hi = {std::max(hi.x, g.x), std::max(hi.y, g.y)};
    }
    Vec2 lateral = half_w > 0 ? left(unit(axis_b - axis_a)) : Vec2{};
    auto uv_at = [&](Vec2 q) -> Vec2 {
        if (half_w <= 0) return {0, 0};
        // Keep the sign until after interpolation. A DEM triangle can
        // span both lanes and must still resolve the centre of the road.
        return {dot(q - axis_a, lateral) / half_w, 1.f};
    };
    auto& dem = t.scene.terrain;
    for (int y = int(lo.y); y <= std::min(t.rows - 2, int(hi.y)); ++y)
        for (int x = int(lo.x); x <= std::min(t.cols - 2, int(hi.x)); ++x)
            for (int k = 0; k < 2; ++k) {
                auto indices = &dem.indices[6ull * (y * (t.cols - 1) + x) + 3 * k];
                Polygon p = strip;
                for (int edge = 0; edge < 3 && !p.empty(); ++edge) {
                    Vec3 a = dem.positions[indices[edge]], b = dem.positions[indices[(edge + 1) % 3]];
                    p = clip(p, [&](Vec2 q) { return cross2({b.x - a.x, b.y - a.y}, {q.x - a.x, q.y - a.y}); });
                }
                if (p.size() < 3) continue;
                auto at = [&](Vec2 q) { return xyz(q, t.elevation(q) + offset); };
                for (size_t j = 2; j < p.size(); ++j) {
                    area += .5 * std::abs(cross2(p[j - 1] - p[0], p[j] - p[0]));
                    size_t before = m.positions.size();
                    triangle(m, at(p[0]), at(p[j - 1]), at(p[j]), material, part);
                    if (m.positions.size() > before)
                        m.uvs.insert(m.uvs.end(), {uv_at(p[0]), uv_at(p[j - 1]), uv_at(p[j])});
                }
            }
    return float(area);
}

// Taper the channel bed across the banks rather than dropping an entire
// DEM triangle wherever the water ribbon just clips one corner.
void channel(const CompiledTile& t, Vec2 a, Vec2 b, float half, float depth, std::vector<float>& cuts) {
    auto size = t.max_xy - t.min_xy;
    float spacing = std::max(size.x / (t.cols - 1), size.y / (t.rows - 1));
    float bank = std::max(.42f * half, spacing);
    Vec2 radius(half + bank);
    auto nw = grid(t, Vec2{std::min(a.x, b.x) - radius.x, std::max(a.y, b.y) + radius.y});
    auto se = grid(t, Vec2{std::max(a.x, b.x) + radius.x, std::min(a.y, b.y) - radius.y});
    auto axis = b - a;
    float inv = 1 / std::max(1e-10f, dot(axis, axis));
    for (int y = int(nw.y); y <= int(se.y); ++y)
        for (int x = int(nw.x); x <= int(se.x); ++x) {
            int i = y * t.cols + x;
            Vec3 p = t.scene.terrain.positions[i];
            Vec2 q = Vec2{p.x, p.y} - a;
            float distance = length(q - axis * saturate(dot(q, axis) * inv));
            float taper = 1 - smoothstep(std::max(0.f, half - bank), half + .67f * bank, distance);
            cuts[i] = std::max(cuts[i], depth * taper);
        }
}

// Store a narrow band of signed distance to hard surfaces independently
// of the DEM resolution. Cells near a boundary receive smaller tufts.
void reserve_strip(Builder& b, Vec2 a, Vec2 c, float half) {
    if (b.paving.empty()) return;
    auto corner = b.tile.min_xy;
    float step = b.cell;
    auto nw = (Vec2{std::min(a.x, c.x), std::min(a.y, c.y)} - corner - Vec2(half + 8)) / step;
    auto se = (Vec2{std::max(a.x, c.x), std::max(a.y, c.y)} - corner + Vec2(half + 8)) / step;
    Vec2 d = c - a;
    float inv = 1 / std::max(1e-8f, dot(d, d));
    for (int y = std::max(0, int(nw.y)); y <= std::min(b.rows - 1, int(se.y)); ++y)
        for (int x = std::max(0, int(nw.x)); x <= std::min(b.cols - 1, int(se.x)); ++x) {
            Vec2 delta = corner + Vec2{x + .5f, y + .5f} * step - a;
            float dist = length(delta - d * saturate(dot(delta, d) * inv)) - half;
            auto& space = b.paving[y * b.cols + x];
            space = std::min(space, dist);
        }
}

void furnish(Builder& b, const Value& road) {
    auto& t = b.tile;
    InstanceState state{.instance_id = road.at("instance_id").number<uint32_t>()};
    auto cedar = b.material("cedar_siding", B::WeatheredTimber);
    auto metal = b.material("standing_seam_weathered_zinc", B::GalvanizedSteel);
    auto block = [](Mesh& m, Vec3 p, Vec3 half, MaterialId id) {
        geom_ops::append_mesh(m, geom_ops::make_beveled_box(half, .003f, id, 13), Mat4::translation(p));
    };
    for (bool fence : {false, true}) {
        auto key = fence ? "fences" : "mailboxes";
        for (const auto& entry : road.items(key)) {
            auto line = points(entry.as<Value::Array>(), key);
            Vec2 start = line.front(), end = line.back();
            Vec2 p = fence ? (start + end) * .5f : start;
            if (p.x < t.min_xy.x || p.x >= t.max_xy.x || p.y < t.min_xy.y || p.y >= t.max_xy.y) continue;
            auto [it, fresh] = b.furniture.try_emplace(key);
            if (fresh) {
                it->second = patch(t, key);
                auto& mesh = t.scene.terrain_prototypes.back().meshes.emplace_back();
                if (fence) {
                    for (float x : {-2.25f, -.75f, .75f, 2.25f}) {
                        block(mesh, {x,0,.43f}, {.051f,.051f,.63f}, cedar);
                        block(mesh, {x,0,1.07f}, {.062f,.062f,.014f}, metal);
                    }
                    for (float z : {.19f, .79f}) block(mesh, {0,0,z}, {2.25f,.029f,.052f}, cedar);
                    for (int i = 0; i < 36; ++i) {
                        float x = -2.25f + (i + .5f) * .125f;
                        block(mesh, {x,.047f,.517f}, {.042f,.016f,.444f}, cedar);
                    }
                } else {
                    block(mesh, {0,0,.42f}, {.052f,.052f,.65f}, cedar);
                    block(mesh, {.14f,0,1.03f}, {.31f,.08f,.044f}, cedar);
                    // Paired support loops soften the pressed shell while
                    // keeping the fold at the base and the lip of the door.
                    std::vector<Vec3> cage;
                    std::vector<geom_ops::Quad> faces;
                    constexpr Vec2 section[] = {{-.118f,0}, {.118f,0}, {.118f,.16f}, {.104f,.225f},
                                                 {.05f,.257f}, {-.05f,.257f}, {-.104f,.225f}, {-.118f,.16f}};
                    for (float x : {-.09f,-.075f,.425f,.44f}) {
                        uint32_t n = cage.size();
                        for (auto p : section) cage.push_back({x,p.x,1.074f+p.y});
                        if (n) for (uint32_t i = 0; i < 8; ++i) {
                            uint32_t j = (i + 1) % 8;
                            faces.push_back({n-8+i, n-8+j, n+j, n+i});
                        }
                    }
                    for (uint32_t k : {1, 3, 5}) {
                        faces.push_back({0, k+2, k+1, k});
                        faces.push_back({24, 24+k, 25+k, 26+k});
                    }
                    auto paint = b.material("dark_painted_wood", B::DarkPaintedWood);
                    geom_ops::append_mesh(mesh, geom_ops::catmull_clark(cage, faces, 2, paint, 13));
                    constexpr SweepKnot ends[] = {{{.439f,0,1.075f}}, {{.447f,0,1.075f}}};
                    geom_ops::append_mesh(mesh, geom_ops::sweep_profile(section, ends,
                        {.steps_per_span = 1, .cap_ends = true, .material = paint, .part = 13}));
                    block(mesh, {.453f,0,1.289f}, {.014f,.035f,.012f}, metal);
                    block(mesh, {.19f,-.123f,1.254f}, {.012f,.004f,.117f}, metal);
                    block(mesh, {.237f,-.123f,1.346f}, {.052f,.005f,.032f},
                          b.material("wood_lap_siding_barn_red", B::RustedSteel));
                }
            }
            auto d = unit(end - start);
            float run = length(end - start);
            auto xf = Mat4::from_basis(xyz(d), xyz(left(d)), {0,0,1}, xyz(p, t.elevation(p)));
            if (fence) {
                float low = t.elevation(start), high = t.elevation(end);
                if (std::abs(low - high) > .24f * run) continue;
                xf = Mat4::from_basis(xyz(d * run, high - low) / 4.5f, xyz(left(d)), {0,0,1},
                                      xyz(p, (high + low) * .5f));
            }
            t.scene.terrain_instances[it->second].add(xf, state);
        }
    }
}

// Share a single reflectance grid across draped surfaces. Interpolating
// colours at DEM vertices smears a sub-metre gutter over several texels.
// The ground's landcover labels must not override road and curb materials.
std::shared_ptr<const TerrainRaster> paving_color(const TerrainRaster& source) {
    auto r = std::make_shared<TerrainRaster>();
    r->min_xy = source.min_xy;
    r->max_xy = source.max_xy;
    r->albedo_rows = source.albedo_rows;
    r->albedo_cols = source.albedo_cols;
    r->albedo_rgbnir.reserve(source.albedo_rgbnir.size());
    for (auto a : source.albedo_rgbnir) {
        // Reject residual tree and lawn spectra at the pavement edge.
        float light = luminance(a.xyz());
        float neutral = smoothstep(.12f, .3f, (a.w-a.x)/std::max(.01f, a.w+a.x));
        Vec3 value = lerp(a.xyz(), Vec3(light), neutral);
        r->albedo_rgbnir.emplace_back(clamp(value, .065f, .5f), clampf(lerpf(a.w, light, neutral), .07f, .5f));
    }
    return r;
}

bool marked_road(const Value& road) {
    auto kind = road.get("road_class", "");
    bool arterial = kind == "primary" || kind == "secondary" || kind == "collector" || kind == "tertiary";
    auto surface = road.get("material", "asphalt_weathered");
    return road.get("width_m", 7.f) >= 7 && road.get("has_centerline", arterial) &&
           surface != "gravel_road" && surface != "sierra_soil";
}

struct Approach {
    Vec2 direction;
    float half;
    bool marked;
    uint32_t id;
};
struct RoadNetwork {
    std::map<std::pair<float, float>, std::vector<Approach>> nodes;
    std::shared_ptr<const TerrainRaster> paving;
};

// Only shared survey nodes are junctions. A projected crossing can also
// be a bridge, and a collinear join often just changes the way's tags.
RoadNetwork road_network(const Value& root) {
    RoadNetwork roads;
    for (auto& road : root.items("roads")) {
        float half = road.get("width_m", 7.f) * .5f;
        if (half < 1.5f) continue;
        auto line = points(road, "points_xy");
        auto id = road.at("instance_id").number<uint32_t>();
        bool marked = marked_road(road);
        auto add = [&](Vec2 p, Vec2 q) {
            roads.nodes[{p.x, p.y}].push_back({unit(q - p), half, marked, id});
        };
        for (size_t i = 1; i < line.size(); ++i) {
            add(line[i - 1], line[i]);
            add(line[i], line[i - 1]);
        }
    }
    return roads;
}

struct Junction {
    Vec2 center;
    Vec2 direction;
    float half;
};

void sidewalk(Builder& b, const Value& road, AssetGeometry& asset, const Polygon& path, float half,
              float extension, const std::vector<Junction>& junctions) {
    const auto& t = b.tile;
    auto concrete = b.material("driveway_concrete", B::CastConcrete);
    std::vector<Vec2> aprons;
    Mesh slabs, curb;
    for (auto& entry : road.items("aprons")) {
        auto endpoints = points(entry.as<Value::Array>(), "apron");
        Vec2 start = endpoints.front(), end = endpoints.back();
        Vec2 d = unit(end - start);
        Vec2 across = left(d);
        end += d * .10f;
        aprons.push_back(end);
        reserve_strip(b, start, end, 1.63f);
        // Splay only the curb end. DEM clipping keeps the approach seated.
        auto& drive = asset.meshes.front();
        Vec2 neck = end - d * 1.3f;
        for (float sign : {-1.f, 1.f}) {
            auto edge = [&](Vec2 a, Vec2 b) {
                int n = std::max(1, int(std::ceil(length(b-a) / .25f)));
                auto station = [&](Vec2 q) { return xyz(q, t.elevation(q) + .046f); };
                for (int k = 0; k < n; ++k) {
                    auto u = station(a + (b-a) * (float(k)/n));
                    auto v = station(a + (b-a) * (float(k+1)/n));
                    quad(slabs, u, v, v - Vec3{0,0,.13f}, u - Vec3{0,0,.13f}, concrete, 14);
                }
            };
            edge(start + across * (sign * 1.48f), neck + across * (sign * 1.48f));
            edge(neck + across * (sign * 1.48f), end + across * (sign * 2.06f));
        }
        drape(t, drive, {start + across * 1.48f, start - across * 1.48f,
                         neck - across * 1.48f, neck + across * 1.48f}, .046f, concrete, 14);
        drape(t, drive, {neck + across * 1.48f, neck - across * 1.48f,
                         end - across * 2.06f, end + across * 2.06f}, .046f, concrete, 14);
    }
    auto sidewalk_tag = road.get("sidewalk", "");
    // Section runs from the asphalt gutter across the radius to the earth.
    constexpr Vec2 profile[] = {{-.19f, -.012f}, {-.19f, .006f}, {-.041f, .002f}, {.004f, .016f},
                                {.036f, .05f}, {.092f, .116f}, {.121f, .13f}, {.24f, .13f},
                                {.253f, .118f}, {.253f, -.12f}};
    for (int sign : {-1, 1}) {
        bool walk = sidewalk_tag.empty() || sidewalk_tag == "both" || sidewalk_tag == "yes" ||
                    sidewalk_tag == (sign == 1 ? "left" : "right");
        auto edge = [&](size_t i) {
            auto last = path.size() - 1;
            Vec2 side = left(unit(path[std::min(i + 1, last)] - path[i ? i - 1 : i])) * sign;
            return std::pair{path[i] + side * half, side};
        };
        auto crossing = [&](Vec2 p) {
            for (auto j : junctions) {
                auto d = p - j.center;
                if (dot(d, j.direction) > 0 && length(d) < std::hypot(half + 1.4f, j.half + 1.3f))
                    return true;
            }
            for (auto& item : road.items("crossings")) {
                auto& box = item.as<Value::Array>();
                if (box.size() != 5) throw std::runtime_error("Expected crossing side and bounds");
                if (box[0].number<int>() != sign) continue;
                if (p.x >= box[1].number<float>() - 1.15f && p.x <= box[3].number<float>() + 1.15f &&
                    p.y >= box[2].number<float>() - 1.15f && p.y <= box[4].number<float>() + 1.15f) return true;
            }
            return false;
        };
        auto cut = [&](Vec2 p) {
            float dist = INFINITY;
            for (auto q : aprons) dist = std::min(dist, length(p - q));
            return dist;
        };
        std::vector<SweepKnot> knots;
        auto flush = [&] {
            if (knots.size() >= 2) {
                if (sign == -1) std::reverse(knots.begin(), knots.end());
                auto run = geom_ops::sweep_profile(profile, knots, {.steps_per_span = 2,
                    .closed_profile = false, .material = concrete, .part = 14});
                geom_ops::append_mesh(curb, run);
            }
            knots.clear();
        };
        auto station = [&](Vec2 p) {
            float drop = .065f + .935f * smoothstep(1.95f, 3.15f, cut(p));
            knots.push_back({xyz(p, t.elevation(p) + .027f), {1, drop}});
        };
        float distance = -extension;
        for (size_t i = 1; i < path.size(); ++i) {
            float run = length(path[i] - path[i-1]);
            distance += run;
            auto [a, na] = edge(i - 1);
            auto [c, nc] = edge(i);
            Vec2 mid = (a + c) * .5f;
            if (mid.x < t.min_xy.x || mid.x > t.max_xy.x || mid.y < t.min_xy.y || mid.y > t.max_xy.y ||
                crossing(mid + (na + nc) * .7f) || length(c - a) < .01f || dot(na, nc) < .82f) {
                flush();
                continue;
            }
            if (knots.empty()) station(a);
            station(c);
            bool slab = walk;
            if (sidewalk_tag == "inferred")
                for (const auto& row : road.items("walk_ranges")) {
                    auto& range = row.as<Value::Array>();
                    if (range.size() != 3) throw std::runtime_error("Expected sidewalk side and chainage range");
                    float s = distance - .5f * run;
                    if (range[0].number<int>() == sign && s >= range[1].number<float>() &&
                        s <= range[2].number<float>()) slab = true;
                }
            if (!slab || cut(mid) < 1.55f) continue;
            Vec2 begin = a + na * 1.48f, end = c + nc * 1.48f;
            Vec2 gap = unit(end - begin) * .004f;
            Vec2 corners[]{begin + gap, end - gap, end + nc * 1.24f - gap, begin + na * 1.24f + gap};
            reserve_strip(b, begin + na * .62f, end + nc * .62f, .62f);
            if (sign < 0) std::reverse(std::begin(corners), std::end(corners));
            Vec3 p[4];
            for (int k = 0; k < 4; ++k) p[k] = xyz(corners[k], t.elevation(corners[k]) + .076f);
            quad(slabs, p[0], p[1], p[2], p[3], concrete, 14);
            for (int k = 0; k < 4; ++k) {
                auto u = p[k], v = p[(k + 1) % 4];
                quad(slabs, u - Vec3{0,0,.21f}, v - Vec3{0,0,.21f}, v, u, concrete, 14);
            }
        }
        flush();
    }
    if (!slabs.empty()) asset.meshes.push_back(std::move(slabs));
    if (!curb.empty()) asset.meshes.push_back(std::move(curb));
}

void ribbon(Builder& builder, const Value& v, InstanceMeta& meta, bool water, std::vector<float>& cuts,
            RoadNetwork& roads) {
    auto& t = builder.tile;
    float width = positive(v.get("width_m", water ? 3.f : 7.f), "width_m");
    float depth = water ? positive(v.get("depth_m", .6f), "depth_m") : 0;
    auto line = points(v, "points_xy");
    auto surveyed = line;
    // Survey endpoints on a tile boundary represent continuations. Extend
    // their caps past the clipping plane even when crossing at an angle.
    auto extend = [&](Vec2& p, Vec2 next) {
        if (p.x <= t.min_xy.x || p.x >= t.max_xy.x || p.y <= t.min_xy.y || p.y >= t.max_xy.y)
            p += unit(p - next) * width;
    };
    Vec2 origin = line.front();
    extend(line.front(), line[1]);
    extend(line.back(), line[line.size() - 2]);
    auto path = centerline(line, width);
    auto& asset = builder.asset(meta.kind);
    auto& m = asset.meshes.emplace_back();
    auto road = v.get("road_class", "");
    bool residential = road == "residential";
    bool local = road == "footway" || road == "path" || road == "cycleway" || road == "steps" ||
                 road == "pedestrian" || road == "service" || road == "sidewalk" || road == "driveway";
    auto name = v.get("material", "asphalt_weathered");
    auto surface = water ? builder.material("shallow_water", B::ShallowWater)
                         : builder.material(name, B::AsphaltWeathered);
    if (!water && t.passes.materials) {
        Vec3 gain(1);
        if (name == "asphalt_weathered") {
            const auto& spectrum = t.scene.materials.get(surface).reflectance;
            gain = Vec3{.059f, .058f, .056f} / vmax(spectrum.to_linear_srgb(), Vec3(.01f));
        }
        surface = builder.tinted(surface, v, "road_tint", meta.instance_id, gain, v.get("road_nir_scale", 1.f));
    }
    bool paving = local && (name == "driveway_concrete" || name == "cast_concrete" ||
                            name == "weathered_concrete");
    bool collector = !water && !local && !residential && marked_road(v);
    bool curb = (residential || collector) && width >= 5 && name == "asphalt_weathered" && v.get("curb", "") != "no";
    auto shoulder = residential ? builder.material("driveway_concrete", B::CastConcrete)
                                : builder.material("gravel_road", B::GravelRoad);
    float margin = residential ? .25f : .48f;
    float pavement = local ? .018f : .025f;
    float half = width / 2;
    Mesh paint;
    std::vector<Junction> junctions;
    auto white = builder.material("edge_paint", B::LimeMortar);
    auto yellow = builder.material("road_paint", B::LimeMortar);
    if (t.passes.architectural_detail && (collector || (residential && width >= 5))) {
        for (size_t i = 0; i < surveyed.size(); ++i) {
            Vec2 p = surveyed[i];
            auto node = roads.nodes.find({p.x, p.y});
            if (node == roads.nodes.end()) continue;
            Vec2 segment = surveyed[i ? i - 1 : 1] - p;
            Vec2 toward = unit(segment);
            float stop = 0;
            for (auto arm : node->second) {
                float sine = std::abs(cross2(toward, arm.direction));
                if (arm.id == meta.instance_id || sine < .5f) continue;
                junctions.push_back({p, arm.direction, arm.half / sine});
                if (arm.marked && residential) stop = std::max(stop, arm.half / sine);
            }
            // The approach lane is on the right facing into the junction.
            if (stop > 0 && (i == 0 || i + 1 == surveyed.size()) && length(segment) >= stop + 1.71f) {
                Vec2 a = p + toward * (stop + 1.35f), b = a + toward * .36f;
                Vec2 n = left(toward);
                drape(t, paint, {a + n * .15f, b + n * .15f, b + n * (half - .32f),
                                 a + n * (half - .32f)}, pavement + .003f, white, 5);
            }
        }
    }
    auto side = [&](size_t i) { return left(unit(path[std::min(i + 1, path.size() - 1)] - path[i ? i - 1 : i])); };
    for (size_t i = 1; i < path.size(); ++i) {
        auto strip = [&](float l, float r, float z, MaterialId mat, PartId part, float track_half = 0) {
            auto a = path[i - 1], b = path[i], sa = side(i - 1), sb = side(i);
            return drape(t, m, {a + sa * l, b + sb * l, b + sb * r, a + sa * r}, z, mat, part, a, b, track_half);
        };
        reserve_strip(builder, path[i - 1], path[i], half + (local ? 0.f : margin));
        if (water) {
            channel(t, path[i - 1], path[i], half, depth, cuts);
            meta.area_m2 += strip(-half, half, -std::min(.15f, .25f * depth), surface, 4);
        } else {
            meta.area_m2 += strip(-half, half, pavement, surface, paving ? 14 : 5, local ? 0.f : half);
            if (t.passes.architectural_detail) {
                if (!local && !curb) {
                    strip(-half - margin, -half, pavement, shoulder, residential ? 14 : 5);
                    strip(half, half + margin, pavement, shoulder, residential ? 14 : 5);
                }
                if (!collector) continue;
                auto a = path[i - 1], b = path[i], sa = side(i - 1), sb = side(i);
                auto junction = [&](Junction j) { return length((a + b) * .5f - j.center) < j.half + .6f; };
                if (std::any_of(junctions.begin(), junctions.end(), junction)) continue;
                auto stripe = [&](float offset, float radius, MaterialId mat) {
                    float l = offset - radius, r = offset + radius;
                    drape(t, paint, {a + sa * l, b + sb * l, b + sb * r, a + sa * r}, pavement + .003f, mat, 5);
                };
                for (float sign : {-1.f, 1.f}) {
                    stripe(sign * .115f, .055f, yellow);
                    stripe(sign * (half - (width >= 9.5f ? 1.55f : .37f)), .065f, white);
                }
            }
        }
    }
    if (t.passes.architectural_detail && curb) {
        sidewalk(builder, v, asset, path, half, length(origin - line.front()), junctions);
        furnish(builder, v);
    }
    auto& raster = t.scene.terrain.terrain_raster;
    if (t.passes.architectural_detail && (curb || paving) && raster && !raster->albedo_rgbnir.empty()) {
        if (!roads.paving) roads.paving = paving_color(*raster);
        for (auto& mesh : asset.meshes) {
            mesh.terrain_raster = roads.paving;
            mesh.albedo_blend = collector ? .46f : .84f;
        }
    }
    // Survey pavement samples are a substrate prior, never a paint tint.
    if (!paint.empty()) asset.meshes.push_back(std::move(paint));
    t.scene.assets.push_back({&asset, {}, {.instance_id = meta.instance_id}});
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
    auto g = tile::grid(*this, xy);
    int x = std::min(cols - 2, int(g.x)), y = std::min(rows - 2, int(g.y));
    float u = g.x - x, v = g.y - y;
    auto p = &scene.terrain.positions[size_t(y) * cols + x];
    if (u + v <= 1) return p[0].z + u * (p[1].z - p[0].z) + v * (p[cols].z - p[0].z);
    return p[cols + 1].z + (1 - u) * (p[cols].z - p[cols + 1].z) + (1 - v) * (p[1].z - p[cols + 1].z);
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
    auto& atmo = root.object("atmosphere");
    t.set_atmosphere(atmo.get("preset", "alpine"));
    t.scene.sky.sun_elevation_deg = atmo.get("sun_elevation_deg", 52.f);
    t.scene.sky.sun_azimuth_deg = atmo.get("sun_azimuth_deg", -55.f);
    t.scene.sky.sun_angular_radius_deg = .267f;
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
    terrain(builder, root.at("terrain"), fs::absolute(path).parent_path());
    if (auto v = root.find("regional_dem")) {
        auto& r = t.regional_dem.emplace();
        const auto& b = v->at("bounds_xy");
        r.min_xy = {b.at("x_min").number<float>(), b.at("y_min").number<float>()};
        r.max_xy = {b.at("x_max").number<float>(), b.at("y_max").number<float>()};
        r.cols = v->at("cols").number<int>();
        r.rows = v->at("rows").number<int>();
        if (r.cols < 2 || r.rows < 2 || size_t(r.cols) * r.rows > INT32_MAX / 2 ||
            !(r.max_xy.x > r.min_xy.x && r.max_xy.y > r.min_xy.y))
            throw std::runtime_error("Invalid regional DEM grid");
        auto file = fs::absolute(path).parent_path() / v->at("dem_f32").as<std::string>();
        t.inputs.push_back(file);
        r.elevation_m = raster<float>(file, size_t(r.cols) * r.rows);
        for (float z : r.elevation_m)
            if (!std::isfinite(z)) throw std::runtime_error("Non-finite regional DEM elevation");
    }
    std::unordered_set<uint32_t> used;
    auto metadata = [&](const Value& v, const char* kind) -> InstanceMeta& {
        uint32_t id = v.at("instance_id").number<uint32_t>();
        if (!id || !used.insert(id).second)
            throw std::runtime_error("Zero or duplicate instance_id " + std::to_string(id));
        auto& meta = t.instances.emplace_back();
        meta.instance_id = id;
        meta.kind = kind;
        return meta;
    };
    if (t.passes.massing) {
        std::vector<float> cuts(t.scene.terrain.positions.size());
        if (t.passes.micro_detail && t.scene.terrain.terrain_raster) {
            auto span = t.max_xy - t.min_xy;
            builder.cell = std::max(.5f, std::max(span.x, span.y) / 1600.f);
            builder.cols = int(std::ceil(span.x / builder.cell));
            builder.rows = int(std::ceil(span.y / builder.cell));
            builder.paving.assign(builder.rows * builder.cols, INFINITY);
        }
        auto roads = t.passes.architectural_detail ? road_network(root) : RoadNetwork{};
        for (auto& r : root.items("roads")) ribbon(builder, r, metadata(r, "road"), false, cuts, roads);
        for (auto& w : root.items("waterways")) ribbon(builder, w, metadata(w, "waterway"), true, cuts, roads);
        for (size_t i = 0; i < cuts.size(); ++i) t.scene.terrain.positions[i].z -= cuts[i];
        for (auto& b : root.items("buildings")) builder.building(b, metadata(b, "building"));
        for (auto& p : root.items("poles")) builder.pole(p, metadata(p, "pole"));
        for (auto& line : root.items("power_lines")) builder.power_line(line, metadata(line, "power_line"));
        for (auto& v : root.items("vegetation")) builder.plant(v, metadata(v, "vegetation"));
        if (t.passes.micro_detail) ground_cover(builder, root);
        if (t.passes.architectural_detail)
            for (auto& prop : root.items("props")) place_prop(builder, prop, metadata(prop, "prop"));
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
