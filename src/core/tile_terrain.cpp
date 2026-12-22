#include "world_internal.hpp"

namespace sierra::tile {
namespace {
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
} // namespace

void terrain(Builder& builder, const Value& root, const fs::path& dir) {
    auto& v = root.at("terrain");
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
    if (t.passes.massing && t.passes.architectural_detail) grade_pads(builder, root);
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

// Each patch has its own bottom-level acceleration structure. Keep prototype
// and instance vectors in lockstep for this batch.
size_t patch(CompiledTile& t, std::string name) {
    auto& scene = t.scene;
    auto& group = scene.terrain_instances.emplace_back();
    group.prototype_index = scene.terrain_prototypes.size();
    scene.terrain_prototypes.emplace_back().name = std::move(name);
    return scene.terrain_instances.size() - 1;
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
} // namespace sierra::tile
