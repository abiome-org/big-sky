#include "sierra/sculpt.hpp"

#include <nlohmann/json.hpp>

#include <bit>
#include <fstream>
#include <numeric>
#include <set>
#include <map>

namespace sierra {
namespace fs = std::filesystem;
using Json = nlohmann::json;
namespace {
void check(bool ok, std::string_view reason) {
    if (!ok) throw std::invalid_argument(std::string(reason));
}
size_t patch_size(const HeightPatch& p) {
    check(p.rows > 0 && p.cols > 0 && p.row >= 0 && p.col >= 0 && size_t(p.rows) * p.cols <= INT32_MAX,
          "Invalid patch dimensions");
    return size_t(p.rows) * p.cols;
}
void validate(const HeightPatch& p) {
    auto count = patch_size(p);
    check((!p.heights.empty() || !p.mask.empty()) && (p.heights.empty() || p.heights.size() == count) &&
              (p.mask.empty() || p.mask.size() == count),
          "Invalid height/mask array length");
    for (float h : p.heights)
        check(std::isfinite(h), "Invalid height");
    for (float v : p.mask)
        check(v >= 0 && v <= 1, "Invalid mask");
}
template <class T, size_t N> void enum_read(const Json& j, T& op, const char* const (&names)[N]) {
    auto name = j.get<std::string>();
    auto it = std::find(names, names + N, name);
    check(it != names + N, "Unknown sculpt operation " + name);
    op = T(it - names);
}
} // namespace

static void to_json(Json& j, const Vec2& v) {
    j = {v.x, v.y};
}
static void to_json(Json& j, const Vec3& v) {
    j = {v.x, v.y, v.z};
}
static void from_json(const Json& j, Vec2& v) {
    check(j.size() == 2, "Expected 2D vector");
    v = {j.at(0).get<float>(), j.at(1).get<float>()};
}
static void from_json(const Json& j, Vec3& v) {
    check(j.size() == 3, "Expected 3D vector");
    v = {j.at(0).get<float>(), j.at(1).get<float>(), j.at(2).get<float>()};
}
#define SCULPT_OPERATIONS(Type, ...)                                                                               \
    static constexpr const char* Type##Names[] = {__VA_ARGS__};                                                    \
    static void to_json(Json& j, const Type& op) {                                                                 \
        j = Type##Names[size_t(op)];                                                                               \
    }                                                                                                              \
    static void from_json(const Json& j, Type& op) {                                                               \
        enum_read(j, op, Type##Names);                                                                             \
    }
SCULPT_OPERATIONS(TerrainOp, "Raise", "Lower", "Flatten", "Smooth", "Pinch", "Terrace", "NoiseDisplace",
                  "CarveChannel", "GradePad", "HydraulicErosion", "ThermalErosion", "Paint")
SCULPT_OPERATIONS(MeshOp, "Grab", "Inflate", "Crease", "Flatten", "Smooth", "ClayBuild", "ChiselCrack", "BendTwist")
SCULPT_OPERATIONS(TubeOp, "Pose", "Bend", "Twist", "Radius", "Flare", "Prune", "Graft")
SCULPT_OPERATIONS(InstanceOp, "Add", "Move", "Rotate", "Scale", "Delete", "Replace", "Prune")
#undef SCULPT_OPERATIONS

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(TerrainStroke, op, center, path, radius, strength, hardness, height,
                                                spacing, half_extents, angle_deg, mask, seed, iterations, droplets,
                                                steps, talus_deg, capacity, evaporation, inertia, min_slope_deg,
                                                max_slope_deg, material, landcover, albedo, moisture, wear, snow_m,
                                                burn)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(MeshStroke, op, mesh, center, axis, delta, radius, strength,
                                                hardness, edge_length, width, angle_deg)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(TubeStroke, op, graph, node, delta, axis, angle_deg, falloff_m,
                                                scale, flare, radius, attachment_distance, meshes)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(InstanceEdit, op, id, source, position, axis, angle_deg, scale,
                                                seat, grade, preserve_structure, pad_half_extents, blend_width, radius,
                                                kind)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(HeightPatch, row, col, rows, cols, heights, mask)

void SculptLayer::save(const fs::path& path, bool binary) const {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    Json root = {{"version", 1}, {"seed", seed}};
    auto put = [&]<class T>(const char* key, const std::vector<T>& items) {
        Json defaults = T{};
        for (auto& item : items) {
            Json j = item;
            for (auto& [name, v] : defaults.items())
                if (name != "op" && j.at(name) == v) j.erase(name);
            root[key].push_back(std::move(j));
        }
    };
    put("terrain", terrain);
    put("meshes", meshes);
    put("tubes", tubes);
    put("instances", instances);
    std::ofstream out;
    if (binary && !patches.empty()) {
        auto file = fs::path(path).replace_extension(".f32");
        check(file != path, "Layer path conflicts with binary patch file");
        root["patch_file"] = file.filename().string();
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(file, std::ios::binary);
    }
    for (auto& patch : patches) {
        validate(patch);
        if (binary) {
            root["patches"].push_back({{"row", patch.row},
                                       {"col", patch.col},
                                       {"rows", patch.rows},
                                       {"cols", patch.cols},
                                       {"heights", !patch.heights.empty()},
                                       {"mask", !patch.mask.empty()}});
            for (auto v : {&patch.heights, &patch.mask})
                if (!v->empty()) out.write(reinterpret_cast<const char*>(v->data()), v->size() * sizeof(float));
        } else
            root["patches"].push_back(patch);
    }
    if (out.is_open()) out.close();
    std::ofstream f(path);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f << root.dump(2) << '\n';
    f.close();
}
SculptLayer SculptLayer::load(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot read sculpt layer " + path.string());
    Json root = Json::parse(in);
    check(root.value("version", 1) == 1, "Unsupported sculpt layer version");
    static const std::set<std::string> keys = {"version", "seed",      "terrain",    "meshes",
                                               "tubes",   "instances", "patch_file", "patches"};
    for (auto& [name, v] : root.items())
        check(keys.contains(name), "Unknown layer field " + name);
    if (root.contains("patches")) check(root.at("patches").is_array(), "Expected array of height patches");
    SculptLayer layer;
    layer.seed = root.value("seed", layer.seed);
    auto read = [&]<class T>(const char* key, std::vector<T>& items) {
        if (!root.contains(key)) return;
        auto& array = root.at(key);
        check(array.is_array(), "Expected an array of strokes");
        Json fields = T{};
        for (auto& item : array) {
            item.at("op");
            for (auto& [name, v] : item.items())
                check(fields.contains(name), "Unknown sculpt property " + name);
            items.push_back(item.get<T>());
        }
    };
    read("terrain", layer.terrain);
    read("meshes", layer.meshes);
    read("tubes", layer.tubes);
    read("instances", layer.instances);
    for (auto& e : layer.instances)
        if (!e.source.empty()) e.source = fs::absolute(path.parent_path() / e.source).lexically_normal();
    std::ifstream data;
    uintmax_t remaining = 0;
    if (root.contains("patch_file")) {
        auto file = path.parent_path() / root.at("patch_file").get<std::string>();
        remaining = fs::file_size(file);
        data.exceptions(std::ios::failbit | std::ios::badbit);
        data.open(file, std::ios::binary);
    }
    for (auto& j : root["patches"]) {
        auto& p = layer.patches.emplace_back();
        if (data.is_open()) {
            p.row = j.at("row");
            p.col = j.at("col");
            p.rows = j.at("rows");
            p.cols = j.at("cols");
            auto read_array = [&](std::vector<float>& values) {
                size_t n = patch_size(p);
                check(n * sizeof(float) <= remaining, "Truncated patch");
                remaining -= n * sizeof(float);
                values.resize(n);
                data.read(reinterpret_cast<char*>(values.data()), n * sizeof(float));
            };
            if (j.at("heights").get<bool>()) read_array(p.heights);
            if (j.at("mask").get<bool>()) read_array(p.mask);
        } else
            j.get_to(p);
        validate(p);
    }
    check(!remaining, "Extra data in sculpt patch file");
    return layer;
}

namespace {
float influence(float distance, float radius, float hardness) {
    if (distance >= radius) return 0;
    if (hardness >= 1) return 1;
    return 1 - smoothstep(hardness * radius, radius, distance);
}
Vec2 xy(Vec3 p) {
    return {p.x, p.y};
}
Vec2 nearest(const TerrainStroke& s, Vec2 p) {
    if (s.path.empty()) return s.center;
    Vec2 q = s.path.front();
    float best = dot(q - p, q - p);
    for (size_t i = 1; i < s.path.size(); ++i) {
        auto a = s.path[i - 1], d = s.path[i] - a;
        auto k = a + d * saturate(dot(p - a, d) / std::max(dot(d, d), 1e-12f));
        float dist = dot(k - p, k - p);
        if (dist < best) {
            best = dist;
            q = k;
        }
    }
    return q;
}
struct Grid;
struct Brush {
    const TerrainStroke& s;
    const HeightPatch* mask;
    Vec2 origin, step;
    const Grid& grid;
    float slope(Vec2 p) const;
    float weight(Vec2 p) const {
        Vec2 d = p - nearest(s, p);
        if (s.op == TerrainOp::GradePad && s.half_extents.x > 0 && s.half_extents.y > 0) {
            float a = deg_to_rad(s.angle_deg), c = std::cos(a), r = std::sin(a);
            d = {std::max(0.f, std::abs(d.x * c + d.y * r) - s.half_extents.x),
                 std::max(0.f, std::abs(d.y * c - d.x * r) - s.half_extents.y)};
        }
        float w = influence(length(d), s.radius, s.hardness);
        if (w && (s.min_slope_deg > 0 || s.max_slope_deg < 90)) {
            float angle = slope(p);
            if (angle < s.min_slope_deg || angle > s.max_slope_deg) return 0;
        }
        if (!mask || !w) return w;
        int x = int(std::round((p.x - origin.x) / step.x)) - mask->col;
        int y = int(std::round((p.y - origin.y) / step.y)) - mask->row;
        if (x < 0 || y < 0 || x >= mask->cols || y >= mask->rows) return 0;
        return mask->mask.empty() ? w : w * mask->mask[size_t(y) * mask->cols + x];
    }
};

// Erosion integrates survey elevations in double precision. Sediment
// is debited and credited in pairs, including the last load of each drop.
struct Grid {
    int rows, cols;
    Vec2 origin, step;
    std::vector<double> z;
    Grid(const Mesh& m, int r, int c) : rows(r), cols(c) {
        check(rows >= 2 && cols >= 2 && size_t(rows) * cols == m.positions.size() &&
                  m.positions.size() <= INT32_MAX,
              "Sculpting needs a rectangular DEM grid");
        origin = xy(m.positions.front());
        step = {(m.positions[cols - 1].x - origin.x) / (cols - 1), (m.positions.back().y - origin.y) / (rows - 1)};
        check(step.x != 0 && step.y != 0, "Degenerate terrain grid");
        z.reserve(m.positions.size());
        for (auto p : m.positions)
            z.push_back(p.z);
    }
    int index(int x, int y) const { return std::clamp(y, 0, rows - 1) * cols + std::clamp(x, 0, cols - 1); }
    Vec2 uv(Vec2 p) const { return {(p.x - origin.x) / step.x, (p.y - origin.y) / step.y}; }
    struct Sample {
        std::array<int, 4> ids;
        std::array<float, 4> weights;
        double h;
        Vec2 slope;
    };
    Sample sample(Vec2 grid) const {
        float x = clampf(grid.x, 0, cols - 1), y = clampf(grid.y, 0, rows - 1);
        int i = std::min(int(x), cols - 2), j = std::min(int(y), rows - 2);
        float u = x - i, v = y - j;
        int a = j * cols + i, b = a + 1, c = a + cols, d = c + 1;
        double left = z[a] + v * (z[c] - z[a]), right = z[b] + v * (z[d] - z[b]);
        double dy = z[c] - z[a] + u * ((z[d] - z[b]) - (z[c] - z[a]));
        return {{a, b, c, d},
                {(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v},
                left + u * (right - left),
                {float((right - left) / std::abs(step.x)), float(dy / std::abs(step.y))}};
    }
    void hydraulic(const TerrainStroke& s, const std::vector<float>& w, Seed seed) {
        check(s.steps > 0 && s.droplets > 0 && s.capacity > 0 && s.inertia >= 0 && s.inertia < 1 &&
                  s.evaporation >= 0 && s.evaporation <= 1,
              "Invalid hydraulic parameters");
        std::vector<int> starts;
        for (int i = 0; i < int(w.size()); ++i)
            if (w[i] > 0 && i % cols < cols - 1 && i / cols < rows - 1) starts.push_back(i);
        if (starts.empty()) return;
        float dx = std::abs(step.x), dy = std::abs(step.y), stride = std::min(dx, dy);
        auto coverage = [&](const Sample& p) {
            double total = 0;
            for (int k = 0; k < 4; ++k)
                total += p.weights[k] * w[p.ids[k]];
            return total;
        };
        auto exchange = [&](const Sample& p, double amount) {
            double scale = amount / coverage(p);
            for (int k = 0; k < 4; ++k)
                z[p.ids[k]] += scale * p.weights[k] * w[p.ids[k]];
        };
        for (int n = 0; n < s.droplets; ++n) {
            Rng rng(seed.child("drop", n));
            int a = starts[rng.range_int(0, int(starts.size()) - 1)];
            Vec2 p{a % cols + rng.uniform(), a / cols + rng.uniform()}, dir;
            auto here = sample(p);
            if (coverage(here) < 1e-6 || rng.uniform() > coverage(here)) continue;
            double water = 1, speed = 1, load = 0;
            for (int t = 0; t < s.steps && water > .01; ++t) {
                dir = dir * s.inertia - here.slope * (1 - s.inertia);
                float len = length(dir);
                if (len < 1e-7f) break;
                dir = dir / len;
                auto q = p + dir * Vec2{stride / dx, stride / dy};
                if (q.x < 0 || q.y < 0 || q.x > cols - 1 || q.y > rows - 1) break;
                auto next = sample(q);
                if (coverage(next) < 1e-5) break;
                double drop = here.h - next.h;
                double capacity = std::max(0., drop) * water * speed * s.capacity;
                double amount = drop < 0          ? std::min(load, -drop)
                                : load > capacity ? .32 * (load - capacity)
                                                  : -std::min(drop, .25 * (capacity - load));
                amount *= saturate(s.strength) * std::min(1., coverage(here));
                exchange(here, amount);
                load -= amount;
                speed = std::sqrt(std::max(0., speed * speed + 2 * 9.81 * drop));
                water *= 1 - s.evaporation;
                p = q;
                here = sample(p);
            }
            if (load > 0) {
                // A drop that stops or reaches the mask edge fans out over
                // nearby permeable cells instead of building a one-cell spike.
                auto fan = [&](auto deposit) {
                    for (int y = std::max(0, int(p.y) - 3); y <= std::min(rows - 1, int(p.y) + 3); ++y)
                        for (int x = std::max(0, int(p.x) - 3); x <= std::min(cols - 1, int(p.x) + 3); ++x) {
                            int i = y * cols + x;
                            Vec2 d = p - Vec2(float(x), float(y));
                            float a = std::max(0.f, 1 - dot(d, d) / 9);
                            deposit(i, w[i] * a * a);
                        }
                };
                double total = 0;
                fan([&](int, float w) { total += w; });
                fan([&](int i, float w) { z[i] += load * w / total; });
            }
        }
    }
    void thermal(const TerrainStroke& s, const std::vector<float>& w) {
        check(s.talus_deg >= 0 && s.talus_deg < 90, "Invalid talus angle");
        std::vector<double> changes(z.size());
        double threshold = std::tan(deg_to_rad(s.talus_deg));
        for (int y = 0; y < rows; ++y)
            for (int x = 0; x < cols; ++x) {
                int i = index(x, y);
                if (!w[i]) continue;
                for (auto [dx, dy] : {std::pair{1, 0}, {0, 1}, {1, 1}, {-1, 1}}) {
                    if (x + dx >= cols || x + dx < 0 || y + dy >= rows) continue;
                    int j = index(x + dx, y + dy);
                    double drop = z[i] - z[j],
                           excess = std::abs(drop) - threshold * length(step * Vec2(float(dx), float(dy)));
                    if (excess <= 0) continue;
                    double amount = std::copysign(excess, drop) * std::min(w[i], w[j]) * saturate(s.strength) / 8;
                    changes[i] -= amount;
                    changes[j] += amount;
                }
            }
        for (size_t i = 0; i < z.size(); ++i)
            z[i] += changes[i];
    }
    void apply(const Mesh& m, const Brush& b, Seed seed) {
        auto& s = b.s;
        std::vector<float> weights;
        for (auto p : m.positions)
            weights.push_back(b.weight(xy(p)));
        for (int pass = 0; pass < s.iterations; ++pass) {
            if (s.op == TerrainOp::HydraulicErosion) {
                hydraulic(s, weights, seed.child(pass));
                continue;
            }
            if (s.op == TerrainOp::ThermalErosion) {
                thermal(s, weights);
                continue;
            }
            auto next = z;
            Rng r(seed);
            Vec3 noise_offset{r.range(-100, 100), r.range(-100, 100), r.range(-100, 100)};
            for (int i = 0; i < int(z.size()); ++i) {
                float w = weights[i];
                if (w <= 0) continue;
                auto p = xy(m.positions[i]);
                float alpha = w * saturate(s.strength);
                int x = i % cols, y = i / cols;
                double delta = 0;
                switch (s.op) {
                case TerrainOp::Raise:
                    delta = w * s.strength;
                    break;
                case TerrainOp::Lower:
                    delta = -w * s.strength;
                    break;
                case TerrainOp::CarveChannel:
                    delta = -w * w * s.strength;
                    break;
                case TerrainOp::Flatten:
                case TerrainOp::GradePad:
                    delta = alpha * (s.height - z[i]);
                    break;
                case TerrainOp::Smooth:
                    delta =
                        alpha *
                        ((z[index(x - 1, y)] + z[index(x + 1, y)] + z[index(x, y - 1)] + z[index(x, y + 1)]) * .25 -
                         z[i]);
                    break;
                case TerrainOp::Pinch:
                    delta = sample(uv(p + (p - nearest(s, p)) * alpha)).h - z[i];
                    break;
                case TerrainOp::Terrace:
                    delta = alpha * (s.height + std::round((z[i] - s.height) / s.spacing) * s.spacing - z[i]);
                    break;
                case TerrainOp::NoiseDisplace:
                    delta = s.strength * w * fbm(Vec3{p.x, p.y, 0} / s.spacing + noise_offset, 5);
                    break;
                default:
                    break;
                }
                next[i] += delta;
            }
            z.swap(next);
        }
    }
};

float Brush::slope(Vec2 p) const {
    return rad_to_deg(std::atan(length(grid.sample(grid.uv(p)).slope)));
}

struct Paint {
    Mesh& mesh;
    const Grid& grid;
    std::shared_ptr<TerrainRaster> raster;
    std::shared_ptr<TerrainEventField> events;

    void apply(const Brush& b) {
        auto& s = b.s;
        check(s.landcover >= -1 && s.landcover < 15 && s.material >= -1, "Invalid terrain paint ID");
        auto amount = [&](Vec2 p) { return saturate(s.strength * b.weight(p)); };
        auto lo = vmin(mesh.positions.front(), mesh.positions.back()),
             hi = vmax(mesh.positions.front(), mesh.positions.back());
        auto visit = [&](const auto& field, int rows, int cols, auto fn) {
            for (int y = 0; y < rows; ++y)
                for (int x = 0; x < cols; ++x) {
                    Vec2 p{lerpf(field.min_xy.x, field.max_xy.x, float(x) / std::max(1, cols - 1)),
                           lerpf(field.max_xy.y, field.min_xy.y, float(y) / std::max(1, rows - 1))};
                    float t = amount(p);
                    if (t > 0) fn(size_t(y) * cols + x, t);
                }
        };
        if (mesh.terrain_raster && !raster && (s.material >= 0 || s.landcover >= 0 || s.albedo.x >= 0)) {
            raster = std::make_shared<TerrainRaster>(*mesh.terrain_raster);
            mesh.terrain_raster = raster;
        }
        if (s.material >= 0 || s.landcover >= 0) {
            if (mesh.face_materials.empty())
                mesh.face_materials.resize(mesh.triangle_count(), mesh.default_material);
            if (mesh.face_parts.empty()) mesh.face_parts.resize(mesh.triangle_count(), mesh.default_part);
            for (size_t i = 0; i < mesh.triangle_count(); ++i) {
                auto f = mesh.indices.data() + 3 * i;
                auto p = (mesh.positions[f[0]] + mesh.positions[f[1]] + mesh.positions[f[2]]) / 3;
                if (amount(xy(p)) < .5f) continue;
                if (s.material >= 0) mesh.face_materials[i] = s.material;
                if (s.landcover >= 0) mesh.face_parts[i] = s.landcover;
            }
            // A nonzero raster class takes priority over the face material.
            // Clear just the local classification for explicit overrides.
            if (raster && !raster->landcover.empty())
                visit(*raster, raster->landcover_rows, raster->landcover_cols, [&](size_t i, float t) {
                    if (t >= .5f) raster->landcover[i] = s.material >= 0 ? 0 : s.landcover;
                });
        }
        if (s.albedo.x >= 0) {
            auto tint = [&](Vec4& c, float t) { c = {lerp(c.xyz(), s.albedo, t), c.w}; };
            if (raster && !raster->albedo_rgbnir.empty()) {
                visit(*raster, raster->albedo_rows, raster->albedo_cols,
                      [&](size_t i, float t) { tint(raster->albedo_rgbnir[i], t); });
            } else {
                auto& colors = raster ? raster->albedo_rgbnir : mesh.vertex_albedo;
                if (colors.empty()) {
                    colors.resize(mesh.positions.size());
                    for (size_t i = 0; i < mesh.triangle_count(); ++i) {
                        auto id = mesh.face_materials.empty() ? mesh.default_material : mesh.face_materials[i];
                        auto& r = MaterialLibrary::default_library().get(id).reflectance;
                        for (int k = 0; k < 3; ++k)
                            colors[mesh.indices[i * 3 + k]] = {r.to_linear_srgb(), r.nir_850nm()};
                    }
                    if (raster) {
                        raster->albedo_rows = grid.rows;
                        raster->albedo_cols = grid.cols;
                    }
                }
                for (size_t i = 0; i < colors.size(); ++i)
                    tint(colors[i], amount(xy(mesh.positions[i])));
            }
        }
        if (s.moisture >= 0 || s.wear >= 0) {
            geom_ops::ensure_attrs(mesh);
            for (size_t i = 0; i < mesh.positions.size(); ++i) {
                auto& a = mesh.attrs[i];
                float t = amount(xy(mesh.positions[i]));
                if (s.moisture >= 0) a.moisture = lerpf(a.moisture, saturate(s.moisture), t);
                if (s.wear >= 0) a.wear = lerpf(a.wear, saturate(s.wear), t);
            }
        }
        if (s.burn >= 0 || s.snow_m >= 0) {
            if (!events) {
                events = mesh.event_field ? std::make_shared<TerrainEventField>(*mesh.event_field)
                                          : std::make_shared<TerrainEventField>();
                if (events->empty()) events->reset_grid(grid.rows, grid.cols, xy(lo), xy(hi));
                mesh.event_field = events;
            }
            auto& e = *events;
            if (s.burn >= 0) e.burn_severity.resize(e.cell_count());
            if (s.snow_m >= 0) e.snow_depth_m.resize(e.cell_count());
            visit(e, e.rows, e.cols, [&](size_t i, float t) {
                if (s.burn >= 0) e.burn_severity[i] = lerpf(e.burn_severity[i], saturate(s.burn), t);
                if (s.snow_m >= 0) e.snow_depth_m[i] = lerpf(e.snow_depth_m[i], s.snow_m, t);
            });
        }
    }
};
} // namespace
namespace {
// Rasterize in XY, independent of vertex order or the artist's triangulation.
std::optional<double> elevation_at(Vec2 p, Vec3 a, Vec3 b, Vec3 c) {
    auto cross2 = [](Vec2 x, Vec2 y) { return double(x.x) * y.y - double(x.y) * y.x; };
    auto u = xy(b - a), v = xy(c - a), d = p - xy(a);
    double det = cross2(u, v);
    if (std::abs(det) < 1e-14) return {};
    double s = cross2(d, v) / det, t = cross2(u, d) / det;
    if (s < -.00001 || t < -.00001 || s + t > 1.00001) return {};
    return a.z + s * (b.z - a.z) + t * (c.z - a.z);
}
} // namespace
std::optional<HeightPatch> capture_terrain_patch(const CompiledTile& tile, const AssetGeometry& edited,
                                                 float tolerance) {
    auto& dem = tile.scene.terrain;
    check(tolerance >= 0 && tile.rows > 1 && tile.cols > 1 && dem.positions.size() == size_t(tile.rows) * tile.cols,
          "Invalid reference DEM or tolerance");
    int x0 = tile.cols, y0 = tile.rows, x1 = -1, y1 = -1;
    auto span = tile.max_xy - tile.min_xy;
    check(span.x > 0 && span.y > 0, "Empty DEM footprint");
    auto grid = [&](Vec3 p) {
        return Vec2{saturate((p.x - tile.min_xy.x) / span.x) * (tile.cols - 1),
                    saturate((tile.max_xy.y - p.y) / span.y) * (tile.rows - 1)};
    };
    std::vector<float> displacements(dem.positions.size(), std::numeric_limits<float>::quiet_NaN());
    bool hit = false;
    for (auto& m : edited.meshes)
        for (size_t i = 0; i < m.triangle_count(); ++i) {
            auto f = m.indices.data() + 3 * i;
            auto a = m.positions.at(f[0]), b = m.positions.at(f[1]), c = m.positions.at(f[2]);
            auto lo = grid(vmin(a, vmin(b, c))), hi = grid(vmax(a, vmax(b, c)));
            for (int y = int(hi.y); y <= int(std::ceil(lo.y)); ++y)
                for (int x = int(lo.x); x <= int(std::ceil(hi.x)); ++x) {
                    auto k = size_t(y) * tile.cols + x;
                    auto base = dem.positions[k];
                    auto z = elevation_at(xy(base), a, b, c);
                    if (!z) continue;
                    hit = true;
                    float delta = float(*z) - base.z;
                    auto& old = displacements[k];
                    check(!std::isfinite(old) || std::abs(old - delta) <= std::max(tolerance, .0005f),
                          "Overlapping heights at a DEM sample. Import a terrain-only crop");
                    old = delta;
                    if (std::abs(delta) <= tolerance) continue;
                    x0 = std::min(x, x0);
                    x1 = std::max(x, x1);
                    y0 = std::min(y, y0);
                    y1 = std::max(y, y1);
                }
        }
    check(hit, "Mesh misses all DEM samples");
    if (x1 < x0) return {};
    HeightPatch patch{y0, x0, y1 - y0 + 1, x1 - x0 + 1, {}, {}};
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            float d = displacements[size_t(y) * tile.cols + x];
            bool changed = std::isfinite(d) && std::abs(d) > tolerance;
            patch.heights.push_back(changed ? d : 0);
            patch.mask.push_back(changed ? 1 : 0);
        }
    return patch;
}
void sculpt_terrain(Mesh& m, int rows, int cols, const SculptLayer& layer) {
    if (layer.patches.empty() && layer.terrain.empty()) return;
    Grid grid(m, rows, cols);
    bool changed = false;
    for (auto& p : layer.patches) {
        validate(p);
        check(p.row <= rows - p.rows && p.col <= cols - p.cols, "Patch outside terrain");
        for (size_t i = 0; i < p.heights.size(); ++i)
            grid.z[(p.row + i / p.cols) * cols + p.col + i % p.cols] +=
                p.heights[i] * (p.mask.empty() ? 1 : p.mask[i]);
        changed |= !p.heights.empty();
    }
    Paint paint{m, grid, {}, {}};
    for (auto& s : layer.terrain) {
        check(s.radius > 0 && s.spacing > 0 && s.iterations > 0 && s.hardness >= 0 && s.hardness <= 1 &&
                  s.min_slope_deg >= 0 && s.min_slope_deg <= s.max_slope_deg && s.max_slope_deg <= 90,
              "Invalid terrain brush");
        Brush brush{s, s.mask < 0 ? nullptr : &layer.patches.at(s.mask), grid.origin, grid.step, grid};
        if (s.op != TerrainOp::Paint) {
            grid.apply(m, brush, Seed::from_u64(layer.seed).child("terrain", s.seed));
            changed = true;
        }
        if (s.material >= 0 || s.landcover >= 0 || s.wear >= 0 || s.moisture >= 0 || s.snow_m >= 0 || s.burn >= 0 ||
            s.albedo.x >= 0)
            paint.apply(brush);
    }
    if (changed) {
        for (size_t i = 0; i < grid.z.size(); ++i)
            m.positions[i].z = float(grid.z[i]);
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
    }
}

namespace {
using Edge = uint64_t;
Edge edge(uint32_t a, uint32_t b) {
    return uint64_t(std::min(a, b)) << 32 | std::max(a, b);
}
// A marked edge is shared by both incident faces. Green triangles along the
// brush boundary split just that edge, so refinement cannot open a T-junction.
void refine(Mesh& m, const MeshStroke& s) {
    if (s.edge_length <= 0) return;
    check(s.edge_length >= s.radius / 2048, "Brush target edge length is too small");
    for (int pass = 0; pass < 32; ++pass) {
        std::unordered_map<Edge, uint32_t> midpoints;
        auto midpoint = [&](uint32_t a, uint32_t b) {
            auto [entry, inserted] = midpoints.try_emplace(edge(a, b), m.positions.size());
            if (!inserted) return;
            check(m.positions.size() < UINT32_MAX, "Mesh vertex limit exceeded");
            m.positions.push_back((m.positions[a] + m.positions[b]) * .5f);
            if (!m.uvs.empty()) m.uvs.push_back((m.uvs[a] + m.uvs[b]) * .5f);
            if (!m.vertex_albedo.empty()) {
                auto x = m.vertex_albedo[a], y = m.vertex_albedo[b];
                m.vertex_albedo.emplace_back((x.xyz() + y.xyz()) * .5f, (x.w + y.w) * .5f);
            }
            if (!m.attrs.empty()) {
                auto x = m.attrs[a], y = m.attrs[b];
                m.attrs.push_back({(x.curvature + y.curvature) / 2, (x.ao + y.ao) / 2,
                                   (x.height_above_ground + y.height_above_ground) / 2,
                                   (x.sky_exposure + y.sky_exposure) / 2, (x.drip_factor + y.drip_factor) / 2,
                                   (x.moisture + y.moisture) / 2, (x.color_jitter + y.color_jitter) / 2,
                                   (x.wear + y.wear) / 2});
            }
        };
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            auto v = m.indices.data() + i;
            AABB bounds;
            for (int j = 0; j < 3; ++j)
                bounds.expand(m.positions[v[j]]);
            if (s.op == MeshOp::ChiselCrack) {
                auto axis = normalize(s.axis);
                auto reach = .5f * dot(abs_v(axis), bounds.extent());
                if (std::abs(dot(axis, bounds.center() - s.center)) > reach + 1.4f * s.width) continue;
            }
            auto closest = vmin(vmax(bounds.min, s.center), bounds.max);
            if (length_sq(closest - s.center) > s.radius * s.radius) continue;
            for (int j = 0; j < 3; ++j) {
                auto a = v[j], b = v[(j + 1) % 3];
                if (length_sq(m.positions[a] - m.positions[b]) > s.edge_length * s.edge_length) midpoint(a, b);
            }
        }
        if (midpoints.empty()) return;
        std::vector<uint32_t> indices;
        std::vector<MaterialId> mats;
        std::vector<PartId> parts;
        for (size_t i = 0; i < m.triangle_count(); ++i) {
            auto tri = [&](uint32_t a, uint32_t b, uint32_t c) {
                indices.insert(indices.end(), {a, b, c});
                if (!m.face_materials.empty()) mats.push_back(m.face_materials[i]);
                if (!m.face_parts.empty()) parts.push_back(m.face_parts[i]);
            };
            auto v = m.indices.data() + 3 * i;
            uint32_t mid[3]{};
            int n = 0;
            for (int j = 0; j < 3; ++j)
                if (auto it = midpoints.find(edge(v[j], v[(j + 1) % 3])); it != midpoints.end()) {
                    mid[j] = it->second;
                    ++n;
                }
            if (!n) {
                tri(v[0], v[1], v[2]);
                continue;
            }
            if (n == 3) {
                for (int j = 0; j < 3; ++j)
                    tri(v[j], mid[j], mid[(j + 2) % 3]);
                tri(mid[0], mid[1], mid[2]);
            } else {
                int j = 0;
                while (!mid[j] || mid[(j + 2) % 3])
                    ++j;
                auto a = v[j], b = v[(j + 1) % 3], c = v[(j + 2) % 3], ab = mid[j], bc = mid[(j + 1) % 3];
                tri(a, ab, c);
                if (n == 1)
                    tri(ab, b, c);
                else {
                    tri(ab, b, bc);
                    tri(ab, bc, c);
                }
            }
        }
        m.indices.swap(indices);
        m.face_materials.swap(mats);
        m.face_parts.swap(parts);
    }
    throw std::runtime_error("Subdivision did not converge");
}
void deform(Mesh& m, const MeshStroke& s) {
    check(s.radius > 0 && s.width > 0 && s.hardness >= 0 && s.hardness <= 1 && s.edge_length >= 0 &&
              length_sq(s.axis) > 0,
          "Invalid mesh brush");
    refine(m, s);
    geom_ops::compute_normals(m);
    auto axis = normalize(s.axis);
    std::vector<Vec3> averages;
    std::vector<int> count;
    if (s.op == MeshOp::Smooth) {
        averages.resize(m.positions.size());
        count.resize(m.positions.size());
        for (size_t i = 0; i < m.indices.size(); i += 3)
            for (int j = 0; j < 3; ++j) {
                auto a = m.indices[i + j], b = m.indices[i + (j + 1) % 3];
                averages[a] += m.positions[b];
                averages[b] += m.positions[a];
                ++count[a];
                ++count[b];
            }
    }
    for (size_t i = 0; i < m.positions.size(); ++i) {
        auto& p = m.positions[i];
        auto d = p - s.center;
        float w = influence(length(d), s.radius, s.hardness);
        if (!w) continue;
        auto n = m.normals[i];
        float amount = w * s.strength;
        float plane = dot(d, axis);
        switch (s.op) {
        case MeshOp::Grab:
            p += s.delta * amount;
            break;
        case MeshOp::Inflate:
            p += n * amount;
            break;
        case MeshOp::Crease: {
            auto pull = d - n * dot(n, d);
            p -= pull * amount + n * (amount * s.width * std::exp(-length(pull) / s.width));
            break;
        }
        case MeshOp::Flatten:
            p -= axis * (plane * saturate(amount));
            break;
        case MeshOp::Smooth:
            if (count[i]) p = lerp(p, averages[i] / float(count[i]), saturate(amount));
            break;
        case MeshOp::ClayBuild:
            p += axis * (w * std::max(0.f, s.strength - plane));
            break;
        case MeshOp::ChiselCrack: {
            float q = std::abs(plane) / s.width;
            float groove = std::max(0.f, 1 - q);
            float lip = .09f * std::max(0.f, 1 - std::abs(q - 1) * 3);
            p -= n * (amount * (groove - lip));
            break;
        }
        case MeshOp::BendTwist:
            p = s.center + Mat4::rotation_axis(axis, deg_to_rad(s.angle_deg) * amount).transform_vector(d) +
                s.delta * amount;
            break;
        }
    }
    geom_ops::compute_normals(m);
    geom_ops::compute_tangents(m);
}
} // namespace
void sculpt_mesh(Mesh& m, const MeshStroke& s, const AttrBakeOptions& bake) {
    deform(m, s);
    AssetGeometry a;
    a.meshes.push_back(std::move(m));
    geom_ops::populate_surface_attrs(a, bake);
    m = std::move(a.meshes.front());
}

namespace {
using Nodes = std::vector<TubeGraph::Node>;
// A spray can be rooted anywhere along an internode. Bind in rest space,
// preserving the radial offset and the spray's complete orientation frame.
class BranchIndex {
    struct Range {
        AABB bounds;
        size_t first, last, left = 0, right = 0;
    };
    const Nodes& nodes;
    std::vector<int> ids;
    std::vector<Range> ranges;
    size_t build(size_t begin, size_t end) {
        size_t index = ranges.size();
        Range range{{}, begin, end};
        ranges.emplace_back();
        for (size_t i = begin; i < end; ++i) {
            auto& n = nodes[ids[i]];
            range.bounds.expand(n.pos);
            if (n.parent >= 0) range.bounds.expand(nodes[n.parent].pos);
        }
        if (end - begin > 12) {
            auto e = range.bounds.extent();
            int axis = e.x > e.y ? 0 : 1;
            if (e.z > e[axis]) axis = 2;
            auto mid = (begin + end) / 2;
            std::nth_element(ids.begin() + begin, ids.begin() + mid, ids.begin() + end,
                             [&](int a, int b) { return nodes[a].pos[axis] < nodes[b].pos[axis]; });
            range.left = build(begin, mid);
            range.right = build(mid, end);
        }
        ranges[index] = range;
        return index;
    }

  public:
    explicit BranchIndex(const Nodes& n) : nodes(n), ids(n.size()) {
        std::iota(ids.begin(), ids.end(), 0);
        build(0, ids.size());
    }
    std::pair<int, float> closest(Vec3 p, float distance) const {
        float best = distance * distance, t = 0;
        int id = -1;
        auto visit = [&](auto&& self, size_t k) -> void {
            auto& r = ranges[k];
            if (length_sq(p - vmin(vmax(p, r.bounds.min), r.bounds.max)) > best) return;
            if (r.left) {
                self(self, r.left);
                self(self, r.right);
                return;
            }
            for (size_t i = r.first; i < r.last; ++i) {
                auto& n = nodes[ids[i]];
                Vec3 a = n.parent < 0 ? n.pos : nodes[n.parent].pos, d = n.pos - a;
                float u = length_sq(d) > 0 ? saturate(dot(p - a, d) / length_sq(d)) : 1;
                auto sq = length_sq(p - (a + d * u));
                if (sq < best || (sq == best && ids[i] < id)) {
                    best = sq;
                    id = ids[i];
                    t = u;
                }
            }
        };
        visit(visit, 0);
        return {id, t};
    }
};

void pose(AssetGeometry& a, const TubeStroke& s) {
    auto& nodes = a.skeletons.at(s.graph).nodes;
    auto pivot = nodes.at(s.node);
    check(s.scale > 0 && s.radius > 0 && s.attachment_distance >= 0 && s.falloff_m >= 0, "Invalid tube brush");
    if (s.op == TubeOp::Graft) {
        check(length_sq(s.delta) > 0, "A graft requires a nonzero segment");
        pivot.parent = int(s.node);
        pivot.pos += s.delta;
        pivot.radius = s.radius;
        pivot.flare = 0;
        ++pivot.order;
        nodes.push_back(pivot);
        return;
    }
    if (s.op == TubeOp::Radius) {
        nodes[s.node].radius *= s.scale;
        return;
    }
    if (s.op == TubeOp::Flare) {
        nodes[s.node].flare = s.flare;
        return;
    }
    auto old = nodes;
    std::vector<bool> selected(nodes.size());
    std::vector<float> dist(nodes.size()), angles(nodes.size());
    Vec3 axis = s.axis;
    if (s.op == TubeOp::Twist && pivot.parent >= 0) axis = pivot.pos - nodes[pivot.parent].pos;
    check(length_sq(axis) > 0, "Invalid tube rotation axis");
    std::vector<std::vector<size_t>> children(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i)
        if (nodes[i].parent >= 0) children.at(nodes[i].parent).push_back(i);
    std::vector<size_t> stack{s.node};
    while (!stack.empty()) {
        size_t i = stack.back();
        stack.pop_back();
        check(!selected[i], "Cycle in TubeGraph");
        selected[i] = true;
        auto& n = nodes[i];
        if (s.op == TubeOp::Pose) n.pos += s.delta;
        if (s.op == TubeOp::Bend || s.op == TubeOp::Twist) {
            if (i != s.node) dist[i] = dist[n.parent] + length(old[i].pos - old[n.parent].pos);
            angles[i] = deg_to_rad(s.angle_deg) * (s.falloff_m > 0 ? smoothstep(0, s.falloff_m, dist[i]) : 1.f);
            if (i != s.node)
                n.pos = nodes[n.parent].pos +
                        Mat4::rotation_axis(axis, angles[i]).transform_vector(old[i].pos - old[n.parent].pos);
        }
        for (auto child : children[i])
            stack.push_back(child);
    }
    BranchIndex index(old);
    for (auto& g : a.instances) {
        size_t kept = 0;
        for (size_t i = 0; i < g.count(); ++i) {
            Mat4 xf = g.transforms[i];
            auto [j, t] = index.closest(xf.transform_point({}), s.attachment_distance);
            if (j >= 0 && selected[j]) {
                if (s.op == TubeOp::Prune) continue;
                auto parent = old[j].parent < 0 ? j : old[j].parent;
                auto before = lerp(old[parent].pos, old[j].pos, t),
                     after = lerp(nodes[parent].pos, nodes[j].pos, t);
                float angle = lerpf(angles[parent], angles[j], t);
                xf = Mat4::translation(after) * Mat4::rotation_axis(axis, angle) * Mat4::translation(-before) * xf;
            }
            g.transforms[kept] = xf;
            if (!g.states.empty()) g.states[kept] = g.states.at(i);
            ++kept;
        }
        g.transforms.resize(kept);
        if (!g.states.empty()) g.states.resize(kept);
    }
    if (s.op == TubeOp::Prune) {
        std::vector<int> remap(nodes.size(), -1);
        nodes.clear();
        for (size_t i = 0; i < old.size(); ++i)
            if (!selected[i]) {
                remap[i] = int(nodes.size());
                nodes.push_back(old[i]);
            }
        for (auto& n : nodes)
            if (n.parent >= 0) n.parent = remap[n.parent];
    }
}
void remesh(AssetGeometry& asset, const TubeStroke& s, Seed seed, const TubeMeshOptions& options) {
    auto& graph = asset.skeletons.at(s.graph);
    std::set<size_t> wood(s.meshes.begin(), s.meshes.end());
    if (wood.empty()) {
        std::set<PartId> parts;
        for (auto& n : graph.nodes)
            parts.insert(n.part);
        for (size_t i = 0; i < asset.meshes.size(); ++i) {
            auto& m = asset.meshes[i];
            if (m.face_parts.empty() ? parts.contains(m.default_part)
                                     : std::any_of(m.face_parts.begin(), m.face_parts.end(),
                                                   [&](PartId p) { return parts.contains(p); }))
                wood.insert(i);
        }
    }
    for (auto i : wood)
        check(i < asset.meshes.size(), "Invalid tube mesh index");
    pose(asset, s);
    auto m = geom_ops::mesh_tube_graph(graph, options, seed);
    m.name = graph.name.empty() ? "TubeGraph" : graph.name;
    if (wood.empty())
        asset.meshes.push_back(std::move(m));
    else {
        asset.meshes[*wood.begin()] = std::move(m);
        for (auto i = wood.rbegin(); *i != *wood.begin(); ++i)
            asset.meshes.erase(asset.meshes.begin() + *i);
    }
    asset.bounds = geom_ops::compute_asset_bounds(asset);
}
} // namespace
void sculpt_tubes(AssetGeometry& asset, const TubeStroke& s, Seed seed, const TubeMeshOptions& options) {
    remesh(asset, s, seed, options);
    geom_ops::populate_surface_attrs(asset);
}
void apply_sculpt_layer(AssetGeometry& asset, const SculptLayer& layer, const AttrBakeOptions& bake) {
    TubeMeshOptions tube;
    tube.radial_segments_base = 32;
    tube.subdivisions_per_segment = 1;
    tube.bark_ridge_depth = .065f;
    for (auto& s : layer.tubes)
        remesh(asset, s, Seed::from_u64(layer.seed).child("tube", s.graph), tube);
    for (auto& s : layer.meshes)
        deform(asset.meshes.at(s.mesh), s);
    if (!layer.meshes.empty() || !layer.tubes.empty()) geom_ops::populate_surface_attrs(asset, bake);
    asset.bounds = geom_ops::compute_asset_bounds(asset);
}
AssetGeometry load_sculpt_asset(const fs::path& path, Seed seed, const AssetParams& params, const EnvState& env) {
    if (path.extension() != ".so") return import_mesh(path);
    std::string error;
    auto plugin = LoadedAssetPlugin::load(fs::absolute(path).string(), &error);
    if (!plugin.valid()) throw std::runtime_error("Cannot load plugin: " + error);
    check(plugin.info().api_version == kPluginApiVersion, "Incompatible asset plugin");
    AssetGeometry a;
    check(plugin.generate(seed, params, env, a), "Plugin generation failed");
    a.bounds = geom_ops::compute_asset_bounds(a);
    return a;
}

namespace {
using Kind = CutoutVolume::Kind;
struct WorldCut {
    CutoutVolume volume;
    Mat4 world, local;
};
void apply_cutouts(Mesh& m, std::vector<WorldCut>& cuts) {
    if (cuts.empty() || m.empty()) return;
    std::shared_ptr<TerrainRaster> raster;
    auto mark = [&](size_t i, MaterialId id) {
        if (m.face_materials.empty()) m.face_materials.resize(m.triangle_count(), m.default_material);
        m.face_materials[i] = id;
    };
    auto distance = [](Vec3 p, const CutoutVolume& c) {
        auto q = p - c.center;
        return length(Vec2{std::max(0.f, std::abs(dot(q, c.axis_x)) - c.half_extents.x),
                           std::max(0.f, std::abs(dot(q, c.axis_y)) - c.half_extents.y)});
    };
    for (auto kind : {Kind::EmbankmentBerm, Kind::FlattenPad, Kind::ChannelTrough, Kind::TunnelHole})
        for (auto& cut : cuts) {
            auto& c = cut.volume;
            if (c.kind != kind) continue;
            if (kind != Kind::TunnelHole)
                for (auto& p : m.positions) {
                    auto q = cut.local.transform_point(p);
                    float d = distance(q, c);
                    float w = c.blend_width > 0 ? 1 - smoothstep(0, c.blend_width, d) : float(d <= 0);
                    if (!w) continue;
                    q.z = c.target_z;
                    float target = cut.world.transform_point(q).z;
                    if (kind == Kind::EmbankmentBerm) target = std::max(p.z, target);
                    if (kind == Kind::ChannelTrough) target = std::min(p.z, target);
                    p.z = lerpf(p.z, target, w);
                }
            if (kind != Kind::TunnelHole && !c.surface_material) continue;
            size_t kept = 0;
            for (size_t i = 0; i < m.triangle_count(); ++i) {
                auto f = m.indices.data() + 3 * i;
                auto q = cut.local.transform_point((m.positions[f[0]] + m.positions[f[1]] + m.positions[f[2]]) / 3);
                if (kind == Kind::TunnelHole) {
                    Vec3 d = q - c.center;
                    float along = dot(d, c.axis_x);
                    if (std::abs(along) <= c.half_extents.x && length(d - c.axis_x * along) <= c.radius) continue;
                } else if (distance(q, c) == 0)
                    mark(i, c.surface_material);
                if (kept != i) {
                    std::copy_n(f, 3, m.indices.data() + 3 * kept);
                    if (!m.face_materials.empty()) m.face_materials[kept] = m.face_materials[i];
                    if (!m.face_parts.empty()) m.face_parts[kept] = m.face_parts[i];
                }
                ++kept;
            }
            m.indices.resize(kept * 3);
            if (!m.face_materials.empty()) m.face_materials.resize(kept);
            if (!m.face_parts.empty()) m.face_parts.resize(kept);
            if (c.surface_material && m.terrain_raster && !m.terrain_raster->landcover.empty()) {
                if (!raster) raster = std::make_shared<TerrainRaster>(*m.terrain_raster);
                auto& r = *raster;
                for (int y = 0; y < r.landcover_rows; ++y)
                    for (int x = 0; x < r.landcover_cols; ++x) {
                        Vec3 p{lerpf(r.min_xy.x, r.max_xy.x, float(x) / std::max(r.landcover_cols - 1, 1)),
                               lerpf(r.max_xy.y, r.min_xy.y, float(y) / std::max(r.landcover_rows - 1, 1)),
                               cut.world.m[11]};
                        if (!distance(cut.local.transform_point(p), c))
                            r.landcover[size_t(y) * r.landcover_cols + x] = 0;
                    }
                m.terrain_raster = raster;
            }
        }
    geom_ops::compute_normals(m);
    geom_ops::compute_tangents(m);
}

void edit_scene(RenderScene& scene, std::vector<std::unique_ptr<AssetGeometry>>& owner, const SculptLayer& layer,
                int rows, int cols, std::vector<InstanceMeta>* metadata) {
    auto& m = scene.terrain;
    sculpt_terrain(m, rows, cols, layer);
    if (layer.instances.empty()) return;
    std::optional<Grid> grid;
    auto ground = [&](Vec2 p) {
        if (m.empty()) return 0.f;
        if (!rows && !cols) {
            // RenderScene can also hold an irregular, cut-out terrain patch.
            for (size_t i = 0; i < m.triangle_count(); ++i) {
                auto f = m.indices.data() + 3 * i;
                if (auto z = elevation_at(p, m.positions.at(f[0]), m.positions.at(f[1]), m.positions.at(f[2])))
                    return float(*z);
            }
            throw std::invalid_argument("Instance outside terrain");
        }
        if (!grid) grid.emplace(m, rows, cols);
        Vec2 q = grid->uv(p);
        check(q.x >= 0 && q.y >= 0 && q.x <= cols - 1 && q.y <= rows - 1, "Instance outside terrain");
        auto sample = grid->sample(q);
        auto& f = sample.ids;
        auto& z = grid->z;
        float u = q.x - std::min(int(q.x), cols - 2), v = q.y - std::min(int(q.y), rows - 2);
        // Real2Sim splits each cell along its NE-SW diagonal.
        if (u + v <= 1) return float(z[f[0]] + u * (z[f[1]] - z[f[0]]) + v * (z[f[2]] - z[f[0]]));
        return float(z[f[3]] + (1 - u) * (z[f[2]] - z[f[3]]) + (1 - v) * (z[f[1]] - z[f[3]]));
    };
    auto& placed = scene.assets;
    std::map<uint32_t, InstanceEdit> grading;
    std::map<fs::path, const AssetGeometry*> sources;
    auto meta = [&](uint32_t id) -> InstanceMeta* {
        if (metadata)
            for (auto& record : *metadata)
                if (record.instance_id == id) return &record;
        return nullptr;
    };
    auto erase = [&](const PlacedAsset& p) {
        auto id = p.state.instance_id;
        if (metadata) std::erase_if(*metadata, [&](auto& record) { return record.instance_id == id; });
        grading.erase(id);
    };
    for (auto& e : layer.instances) {
        if (e.op == InstanceOp::Prune) {
            check(e.radius > 0, "Prune requires a positive radius");
            std::erase_if(placed, [&](auto& p) {
                auto info = meta(p.state.instance_id);
                if (!e.kind.empty() && e.kind != (info ? info->kind : p.asset->category)) return false;
                auto pos = p.world_transform.relative_to({}).transform_point({});
                if (length(xy(pos - e.position)) > e.radius) return false;
                erase(p);
                return true;
            });
            continue;
        }
        check(e.id && e.scale > 0 && length_sq(e.axis) > 0, "Invalid instance ID, scale or axis");
        auto it = std::find_if(placed.begin(), placed.end(), [&](auto& p) { return p.state.instance_id == e.id; });
        bool add = e.op == InstanceOp::Add, replace = e.op == InstanceOp::Replace;
        check((it == placed.end()) == add, add ? "Duplicate instance ID" : "Unknown instance ID");
        if (e.op == InstanceOp::Delete) {
            erase(*it);
            placed.erase(it);
            continue;
        }
        PlacedAsset result = add ? PlacedAsset{} : *it;
        result.state.instance_id = e.id;
        auto xf = result.world_transform.relative_to({});
        Vec3 pos = xf.transform_point({});
        xf.m[3] = xf.m[7] = xf.m[11] = 0;
        auto original = xf;
        if (add || replace) {
            check(!e.source.empty(), "Missing instance source");
            auto& source = sources[e.source];
            if (!source) {
                auto seed = Seed::from_u64(layer.seed).child(e.source.filename().string());
                owner.push_back(std::make_unique<AssetGeometry>(load_sculpt_asset(e.source, seed)));
                source = owner.back().get();
            }
            if (replace && e.preserve_structure && it->asset) {
                auto merged = std::make_unique<AssetGeometry>(*it->asset);
                merged->meshes = source->meshes;
                for (auto& proto : merged->prototypes) proto.meshes.clear();
                const MaterialId builtin_n = mat_id(BuiltinMaterial::BuiltinCount);
                if (source->custom_materials.size() > builtin_n) {
                    std::vector<MaterialId> remap(source->custom_materials.size(), 0);
                    for (MaterialId mid = 0; mid < builtin_n; ++mid) remap[mid] = mid;
                    for (MaterialId mid = builtin_n; mid < source->custom_materials.size(); ++mid)
                        remap[mid] = merged->custom_materials.register_material(source->custom_materials.get(mid));
                    auto fix = [&](MaterialId& id) {
                        if (id < remap.size()) id = remap[id];
                    };
                    for (auto& m : merged->meshes) {
                        fix(m.default_material);
                        for (auto& fm : m.face_materials) fix(fm);
                    }
                }
                merged->bounds = geom_ops::compute_asset_bounds(*merged);
                owner.push_back(std::move(merged));
                result.asset = owner.back().get();
            } else {
                result.asset = source;
            }
            result.state.material_override = 0;
            xf = Mat4::rotation_axis(e.axis, deg_to_rad(e.angle_deg)) * Mat4::scale(e.scale);
        }
        if (add || e.op == InstanceOp::Move) pos = e.position;
        if (e.op == InstanceOp::Scale) xf = Mat4::scale(e.scale) * xf;
        if (e.op == InstanceOp::Rotate) xf = Mat4::rotation_axis(e.axis, deg_to_rad(e.angle_deg)) * xf;
        auto bounds = result.asset->bounds;
        if (!bounds.valid()) bounds = geom_ops::compute_asset_bounds(*result.asset);
        if (e.seat && (e.op == InstanceOp::Scale || e.op == InstanceOp::Rotate) &&
            result.asset->category == "mesh" && bounds.valid())
            pos.z += bounds.transformed(original).min.z - bounds.transformed(xf).min.z;
        bounds = bounds.transformed(xf);
        if (e.seat && (add || replace || e.op == InstanceOp::Move)) {
            float base = result.asset->category == "mesh" && bounds.valid() ? bounds.min.z : 0;
            pos.z = ground(xy(pos)) + (replace ? e.position.z : pos.z) - base;
        }
        result.world_transform = Mat4d::from_mat4(Mat4::translation(pos) * xf);
        if (add)
            placed.push_back(result);
        else
            *it = result;
        if (metadata) {
            auto record = meta(e.id);
            if (!record) record = &metadata->emplace_back();
            if (add || replace) {
                *record = {};
                record->instance_id = e.id;
                record->kind = e.kind.empty() ? result.asset->category : e.kind;
            }
            if (bounds.valid()) record->height_m = bounds.extent().z;
        }
        if (e.grade) {
            auto& g = grading[e.id];
            if (add || replace || e.pad_half_extents.x > 0) g = e;
        } else
            grading.erase(e.id);
    }
    std::vector<WorldCut> cuts;
    for (auto& p : placed) {
        auto it = grading.find(p.state.instance_id);
        if (it == grading.end()) continue;
        auto xf = p.world_transform.relative_to({});
        auto inv = xf.inverse_affine();
        for (auto c : p.asset->cutouts)
            cuts.push_back({c, xf, inv});
        auto& e = it->second;
        if (e.pad_half_extents.x > 0 && e.pad_half_extents.y > 0) {
            CutoutVolume c;
            c.half_extents = {e.pad_half_extents.x, e.pad_half_extents.y, 1};
            c.blend_width = e.blend_width;
            if (p.asset->category == "mesh") c.target_z = p.asset->bounds.min.z;
            cuts.push_back({c, xf, inv});
        }
    }
    apply_cutouts(m, cuts);
}
} // namespace

void apply_sculpt_layer(RenderScene& scene, std::vector<std::unique_ptr<AssetGeometry>>& owner,
                        const SculptLayer& layer, int rows, int cols) {
    edit_scene(scene, owner, layer, rows, cols, nullptr);
}
void apply_sculpt_layer(CompiledTile& t, const SculptLayer& layer) {
    edit_scene(t.scene, t.prototypes, layer, t.rows, t.cols, &t.instances);
    t.event_field = t.scene.terrain.event_field;
}
CompiledTile sculpted_tile(const CompiledTile& base, const SculptLayer& layer) {
    CompiledTile t;
    t.tile_id = base.tile_id;
    t.atmosphere_preset = base.atmosphere_preset;
    t.seed = base.seed;
    t.georef = base.georef;
    t.sensor = base.sensor;
    t.sensor_altitude_m = base.sensor_altitude_m;
    t.min_xy = base.min_xy;
    t.max_xy = base.max_xy;
    t.rows = base.rows;
    t.cols = base.cols;
    t.passes = base.passes;
    t.inputs = base.inputs;
    t.instances = base.instances;
    t.event_field = base.event_field;
    t.scene = base.scene;
    // Raw placement pointers must survive destruction of the original tile.
    // Keep all uses of a shared source bound to one copied prototype.
    std::unordered_map<const AssetGeometry*, const AssetGeometry*> copies;
    for (auto& p : t.scene.assets) {
        auto& copy = copies[p.asset];
        if (!copy) {
            t.prototypes.push_back(std::make_unique<AssetGeometry>(*p.asset));
            copy = t.prototypes.back().get();
        }
        p.asset = copy;
    }
    apply_sculpt_layer(t, layer);
    return t;
}
} // namespace sierra
