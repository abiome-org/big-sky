#include "world_internal.hpp"
#include "parallel.hpp"

#include <unordered_set>

namespace sierra::tile {
namespace {
constexpr std::array<std::string_view, 4> kRegionRoofs{"flat", "gable", "hip", "shed"};

RegionLevel read_level(CompiledTile& t, const Fields& v, const fs::path& dir) {
    RegionLevel level;
    float half = v.positive("half_extent_m");
    Vec2 center = (t.min_xy + t.max_xy) * .5f, size = t.max_xy - t.min_xy;
    if (2 * half < std::max(size.x, size.y)) invalid(v.field("half_extent_m"), "must reach the edges of the tile");
    level.half_extent_m = half;
    level.min_xy = center - Vec2(half);
    level.max_xy = center + Vec2(half);
    std::tie(level.rows, level.cols) = v.grid();
    size_t count = size_t(level.rows) * level.cols;
    level.elevation_m = raster<float>(t, v, "dem_f32", dir, count);
    for (float z : level.elevation_m)
        if (!std::isfinite(z)) invalid(v.field("dem_f32"), "must be finite");
    if (v.has("albedo_rgbnir_f32")) {
        level.albedo_rgbnir = raster<Vec4>(t, v, "albedo_rgbnir_f32", dir, count);
        for (auto p : level.albedo_rgbnir)
            for (float c : {p.x, p.y, p.z, p.w})
                if (!(c >= 0 && c <= 1)) invalid(v.field("albedo_rgbnir_f32"), "must lie between 0 and 1");
    }
    if (v.has("landcover_u8")) {
        level.landcover = raster<uint8_t>(t, v, "landcover_u8", dir, count);
        for (auto code : level.landcover)
            if (code > 5 && code != 14) invalid(v.field("landcover_u8"), "holds unsupported code " + std::to_string(code));
    }
    if (v.has("tree_density_f32")) {
        level.tree_density = raster<float>(t, v, "tree_density_f32", dir, count);
        for (float stems : level.tree_density)
            if (!(stems >= 0 && std::isfinite(stems))) invalid(v.field("tree_density_f32"), "must be finite and nonnegative");
    }
    return level;
}

// Clip both road ribbons against the same edge, including their outer corners
// when the centreline crosses obliquely. The fine survey fixes the tangent.
void tie_roads(const CompiledTile& t, const Value& root, std::vector<RegionRoad>& roads) {
    struct Exit { Vec2 p, direction; float width; std::string material; };
    std::vector<Exit> exits;
    auto edge = [&](Vec2 p) {
        return std::min({p.x - t.min_xy.x, t.max_xy.x - p.x, p.y - t.min_xy.y, t.max_xy.y - p.y});
    };
    for (auto& road : root.items("roads")) {
        auto line = points(road, "points_xy");
        if (line.size() < 2) continue;
        auto add = [&](Vec2 p, Vec2 next) {
            if (edge(p) > .05f || edge(next) < 0 || edge(next) <= edge(p)) return;
            Vec2 dir = unit(p - next);
            if (edge(p) < 0) {
                // Near corners the closest side can change along the segment.
                Vec2 d = p - next;
                float u = 1;
                if (p.x < t.min_xy.x) u = std::min(u, (t.min_xy.x - next.x) / d.x);
                if (p.x > t.max_xy.x) u = std::min(u, (t.max_xy.x - next.x) / d.x);
                if (p.y < t.min_xy.y) u = std::min(u, (t.min_xy.y - next.y) / d.y);
                if (p.y > t.max_xy.y) u = std::min(u, (t.max_xy.y - next.y) / d.y);
                p = next + d * u;
            }
            exits.push_back({p, dir, road.get("width_m", 7.f), road.get("material", "asphalt_weathered")});
        };
        add(line.front(), line[1]);
        add(line.back(), line[line.size() - 2]);
    }
    for (auto& road : roads) {
        auto join = [&](bool back) {
            auto& line = road.points;
            Vec2 p = back ? line.back() : line.front(), next = back ? line[line.size() - 2] : line[1];
            if (std::abs(edge(p)) > 2 * road.width_m || edge(next) >= edge(p)) return;
            Vec2 dir = unit(next - p);
            const Exit* match = nullptr;
            float best = 2 * road.width_m;
            for (auto& exit : exits) {
                float d = length(exit.p - p);
                if (d >= best || dot(exit.direction, dir) < .5f) continue;
                best = d;
                match = &exit;
            }
            if (!match) return;
            road.width_m = match->width;
            road.material = match->material;
            p = match->p;
            Vec2 cap = p - match->direction * road.width_m;
            if (back) {
                line.back() = p;
                line.push_back(cap);
            } else {
                line.front() = p;
                line.insert(line.begin(), cap);
            }
        };
        join(false);
        join(true);
    }
}
} // namespace

void read_region(Builder& b, const Value& root, const fs::path& dir) {
    auto& t = b.tile;
    Fields tile(root, "");
    if (tile.has("region")) {
        auto v = tile.child("region", {"levels", "tree_mix", "water_level_m", "roads", "structures"});
        auto& region = t.region.emplace();
        for (auto& item : v.list("levels", {"half_extent_m", "rows", "cols", "dem_f32", "albedo_rgbnir_f32", "landcover_u8",
                                            "tree_density_f32"})) {
            auto level = read_level(t, item, dir);
            if (!region.levels.empty() && level.half_extent_m <= region.levels.back().half_extent_m)
                invalid(item.field("half_extent_m"), "must exceed that of the level before it");
            region.levels.push_back(std::move(level));
        }
        if (region.levels.empty()) invalid(v.field("levels"), "must hold at least one level");
        for (auto& item : v.list("tree_mix", {"plugin", "share", "height_m"}))
            region.tree_mix.push_back({item.name("plugin"), item.positive("share"), item.positive("height_m")});
        if (v.has("water_level_m")) region.water_level_m = v.number("water_level_m");
        for (auto& item : v.list("roads", {"width_m", "material", "points_xy"}))
            region.roads.push_back({item.positive("width_m"), item.name("material"), item.points("points_xy", 2)});
        tie_roads(t, root, region.roads);
        for (auto& item : v.list("structures", {"x", "y", "yaw_deg", "size_m", "roof", "albedo_rgbnir"})) {
            RegionStructure s;
            s.position = {item.number("x"), item.number("y")};
            s.yaw_deg = item.number_or("yaw_deg", 0.f);
            auto size = item.vector<3>("size_m", .01);
            s.size_m = {size[0], size[1], size[2]};
            s.roof = item.choice<RegionRoof>("roof", kRegionRoofs);
            auto albedo = item.vector<4>("albedo_rgbnir", 0, 1);
            s.albedo_rgbnir = {albedo[0], albedo[1], albedo[2], albedo[3]};
            region.structures.push_back(s);
        }
    }
    if (tile.has("regional_dem")) {
        auto v = tile.child("regional_dem");
        auto bounds = v.child("bounds_xy");
        auto& r = t.regional_dem.emplace();
        r.min_xy = {bounds.number("x_min"), bounds.number("y_min")};
        r.max_xy = {bounds.number("x_max"), bounds.number("y_max")};
        if (!(r.max_xy.x > r.min_xy.x && r.max_xy.y > r.min_xy.y)) invalid(bounds.where(), "must span a positive area");
        std::tie(r.rows, r.cols) = v.grid();
        r.elevation_m = raster<float>(t, v, "dem_f32", dir, size_t(r.rows) * r.cols);
        for (float z : r.elevation_m)
            if (!std::isfinite(z)) invalid(v.field("dem_f32"), "must be finite");
    } else if (t.region) {
        const auto& finest = t.region->levels.front();
        t.regional_dem = RegionalDEM{finest.min_xy, finest.max_xy, finest.rows, finest.cols, finest.elevation_m};
    }
}

namespace {
// The country around a tile is a set of nested square sheets of terrain. Each sheet has a hole where the tile or a
// finer sheet lies, and its inner edge reuses the vertices and normals of what fills the hole, so there is no step
// to find. Trees, roads and buildings stand on those sheets.

// Distances from the edge of the tile, in metres
constexpr float kApron = 56;        // sheet that takes over the grain of the tile
constexpr float kCoverReach = 60;   // instanced ground cover thins out over this distance
constexpr float kFullTrees = 90;    // complete tree models
constexpr float kNearTrees = 260;   // simplified trees
constexpr float kLoneTrees = 560;   // coarse trees, one by one. Clumps stand beyond
constexpr float kToneReach = 260;   // over which the colour of the ground at the border gives way to the region's
constexpr float kStandReach = 220;  // over which the stand of the tile turns into that of the region
constexpr float kNearClumps = 1700; // small clumps, then large ones of coarser trees

struct EdgePoint {
    Vec3 p, n;
};
// The outline of a hole, walked counterclockwise from its south-west corner. Neighbouring sides share a corner.
struct Outline {
    Vec2 lo, hi;
    std::array<std::vector<EdgePoint>, 4> sides; // south, east, north, west

    Vec2 nearest(Vec2 p) const { return {clampf(p.x, lo.x, hi.x), clampf(p.y, lo.y, hi.y)}; }
    float distance(Vec2 p) const { return length(p - nearest(p)); }
    bool contains(Vec2 p) const { return p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y; }
    float perimeter() const { return 2 * (hi.x - lo.x + hi.y - lo.y); }
    // Position along the outline of a point on it.
    float chainage(Vec2 p) const {
        float w = hi.x - lo.x, h = hi.y - lo.y, slack = 1e-4f * (w + h);
        if (p.y <= lo.y + slack) return p.x - lo.x;
        if (p.x >= hi.x - slack) return w + p.y - lo.y;
        if (p.y >= hi.y - slack) return w + h + hi.x - p.x;
        return 2 * w + h + hi.y - p.y;
    }
    Vec2 at(float s) const {
        float w = hi.x - lo.x, h = hi.y - lo.y;
        s -= perimeter() * std::floor(s / perimeter());
        if (s <= w) return {lo.x + s, lo.y};
        if ((s -= w) <= h) return {hi.x, lo.y + s};
        if ((s -= h) <= w) return {hi.x - s, hi.y};
        return {lo.x, hi.y - (s - w)};
    }
};

// What a sheet has to add at its inner edge to meet its neighbour, and how that fades with distance. A bump on the
// edge that is shorter than the distance to it no longer counts, so ruts and stones do not smear into ridges.
template <class T> class Correction {
    Outline edge;
    float step = 1, reach = 1;
    std::vector<std::vector<T>> smooth; // widths of 0, 1, 2, 4 ... steps

  public:
    template <class Gap> Correction(const Outline& outline, float spacing, float fade, Gap gap) : edge(outline), reach(fade) {
        int n = std::max(16, int(std::ceil(edge.perimeter() / spacing)));
        step = edge.perimeter() / n;
        auto& raw = smooth.emplace_back();
        for (int i = 0; i < n; ++i) raw.push_back(gap(edge.at(i * step)));
        for (int half = 1; half <= n / 8 && half * step <= 2 * reach; half *= 2) {
            auto line = smooth.back();
            for (int pass = 0; pass < 2; ++pass) {
                auto from = line;
                T sum{};
                for (int k = -half; k <= half; ++k) sum = sum + from[(k + n) % n];
                for (int i = 0; i < n; ++i) {
                    line[i] = sum * (1.f / (2 * half + 1));
                    sum = sum + from[(i + half + 1) % n] + from[(i - half + n) % n] * -1.f;
                }
            }
            smooth.push_back(std::move(line));
        }
    }
    T operator()(Vec2 p) const {
        Vec2 q = edge.nearest(p);
        float d = length(p - q);
        if (d >= reach) return {};
        float s = edge.chainage(q) / step, level = d < .5f * step ? 0 : std::log2(1 + d / step);
        auto along = [&](size_t i) {
            auto& line = smooth[std::min(i, smooth.size() - 1)];
            int n = int(line.size()), k = int(s);
            return line[k % n] * (1 - (s - k)) + line[(k + 1) % n] * (s - k);
        };
        int k = int(level);
        return (along(k) * (1 - (level - k)) + along(k + 1) * (level - k)) * (1 - smoothstep(0, reach, d));
    }
};

struct Sheet {
    Vec2 lo, hi;
    int rows = 0, cols = 0;
    std::vector<float> z;
    std::vector<Vec3> n;
    std::shared_ptr<TerrainRaster> paint;
    const RegionLevel* level = nullptr; // where its trees and landcover come from
    int c0 = 0, c1 = 0, r0 = 0, r1 = 0; // the cells left out around the hole
    Mesh mesh;
    size_t seam = 0; // first index of the triangles between the hole and the cells

    float spacing() const { return (hi.x - lo.x) / (cols - 1); }
    bool contains(Vec2 p) const { return p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y; }
    Vec2 cell(Vec2 p) const { return {(p.x - lo.x) / (hi.x - lo.x) * (cols - 1), (hi.y - p.y) / (hi.y - lo.y) * (rows - 1)}; }
    Vec2 node(int x, int y) const {
        return {x == cols - 1 ? hi.x : lerpf(lo.x, hi.x, float(x) / (cols - 1)), y == rows - 1 ? lo.y : lerpf(hi.y, lo.y, float(y) / (rows - 1))};
    }
    float elevation(Vec2 p) const { return bilinear(z, rows, cols, cell(p)); }
    Vec3 normal(Vec2 p) const { return normalize(bilinear(n, rows, cols, cell(p))); }
};

Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }
Vec4 bounded(Vec4 a) { return {saturate(a.x), saturate(a.y), saturate(a.z), saturate(a.w)}; }

template <class T> T on_raster(const std::vector<T>& data, int rows, int cols, Vec2 lo, Vec2 hi, Vec2 p) {
    return bilinear(data, rows, cols, {(p.x - lo.x) / (hi.x - lo.x) * (cols - 1), (hi.y - p.y) / (hi.y - lo.y) * (rows - 1)});
}
uint8_t nearest_code(const std::vector<uint8_t>& data, int rows, int cols, Vec2 lo, Vec2 hi, Vec2 p) {
    int x = int(std::lround(saturate((p.x - lo.x) / (hi.x - lo.x)) * (cols - 1)));
    int y = int(std::lround(saturate((hi.y - p.y) / (hi.y - lo.y)) * (rows - 1)));
    return data[size_t(y) * cols + x];
}
// The class with the largest share around a point, which rounds off the corners of the cells.
uint8_t smooth_code(const std::vector<uint8_t>& data, int rows, int cols, Vec2 lo, Vec2 hi, Vec2 p) {
    Vec2 g{saturate((p.x - lo.x) / (hi.x - lo.x)) * (cols - 1), saturate((hi.y - p.y) / (hi.y - lo.y)) * (rows - 1)};
    int x = std::min(int(g.x), cols - 2), y = std::min(int(g.y), rows - 2);
    float u = g.x - x, v = g.y - y;
    const uint8_t* c = &data[size_t(y) * cols + x];
    const std::array<uint8_t, 4> codes{c[0], c[1], c[cols], c[cols + 1]};
    const std::array<float, 4> weights{(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v};
    float best = 0;
    uint8_t code = codes[0];
    for (auto candidate : codes) {
        float share = 0;
        for (int i = 0; i < 4; ++i) share += codes[i] == candidate ? weights[i] : 0;
        if (share > best) {
            best = share;
            code = candidate;
        }
    }
    return code;
}
// Catmull-Rom, so that a coarse survey does not show its facets under a finer sheet.
float cubic(const std::vector<float>& data, int rows, int cols, Vec2 g) {
    int x = std::clamp(int(g.x), 0, cols - 2), y = std::clamp(int(g.y), 0, rows - 2);
    auto spline = [](const std::array<float, 4>& p, float t) {
        return p[1] + .5f * t * (p[2] - p[0] + t * (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3] + t * (3 * (p[1] - p[2]) + p[3] - p[0])));
    };
    std::array<float, 4> column;
    for (int j = 0; j < 4; ++j) {
        std::array<float, 4> row;
        for (int i = 0; i < 4; ++i)
            row[i] = data[size_t(std::clamp(y + j - 1, 0, rows - 1)) * cols + std::clamp(x + i - 1, 0, cols - 1)];
        column[j] = spline(row, clampf(g.x - x, 0, 1));
    }
    return spline(column, clampf(g.y - y, 0, 1));
}

bool unpaved(const std::string& material) { return material == "gravel_road" || material == "sierra_soil"; }

// Segments and discs that keep trees away, found through a coarse grid.
class Obstacles {
    static constexpr float kCell = 48;
    struct Segment {
        Vec2 a, b;
        float half;
    };
    std::vector<Segment> segments;
    std::unordered_map<uint64_t, std::vector<uint32_t>> cells;
    static uint64_t key(int x, int y) { return uint64_t(uint32_t(x)) << 32 | uint32_t(y); }

  public:
    void add(Vec2 a, Vec2 b, float half) {
        float margin = half + 12;
        auto cell = [](float v) { return int(std::floor(v / kCell)); };
        for (int y = cell(std::min(a.y, b.y) - margin); y <= cell(std::max(a.y, b.y) + margin); ++y)
            for (int x = cell(std::min(a.x, b.x) - margin); x <= cell(std::max(a.x, b.x) + margin); ++x)
                cells[key(x, y)].push_back(uint32_t(segments.size()));
        segments.push_back({a, b, half});
    }
    // Distance to the nearest one, exact up to 12 m
    float clearance(Vec2 p) const {
        float best = 12;
        auto it = cells.find(key(int(std::floor(p.x / kCell)), int(std::floor(p.y / kCell))));
        if (it == cells.end()) return best;
        for (auto i : it->second) {
            auto& s = segments[i];
            Vec2 d = s.b - s.a, r = p - s.a;
            best = std::min(best, length(r - d * saturate(dot(r, d) / std::max(1e-6f, dot(d, d)))) - s.half);
        }
        return best;
    }
};

class Country {
    Builder& b;
    CompiledTile& t;
    const RegionSpec& region;
    Seed seed;
    Vec2 center;
    std::vector<Vec3> tile_normals;
    std::vector<Sheet> sheets;
    std::array<MaterialId, 15> materials{};
    float blend = .75f;
    std::vector<std::vector<Vec2>> roads; // region.roads as dense centre lines
    Obstacles obstacles;
    Outline border;                // of the tile
    std::vector<float> edge_stems; // trees per hectare in the tile, along its border

  public:
    explicit Country(Builder& builder)
        : b(builder), t(builder.tile), region(*builder.tile.region), seed(Seed::from_u64(builder.tile.seed).child("region")),
          center((builder.tile.min_xy + builder.tile.max_xy) * .5f) {}

    void build() {
        prepare();
        lay_sheets();
        if (sheets.empty()) return;
        mark_roads();
        for (auto& sheet : sheets) paint_roads(sheet);
        t.scene.backdrop.assets.push_back({&land(), {}, {}});
        if (region.water_level_m) water(*region.water_level_m);
        if (t.passes.architectural_detail) settle();
        plant();
        if (t.passes.micro_detail) cover();
    }

  private:
    // Surfaces ---------------------------------------------------------------------

    Outline tile_outline() const {
        Outline out{t.min_xy, t.max_xy, {}};
        auto& p = t.scene.terrain.positions;
        auto add = [&](int side, int x, int y) {
            size_t i = size_t(y) * t.cols + x;
            out.sides[side].push_back({p[i], tile_normals[i]});
        };
        for (int x = 0; x < t.cols; ++x) add(0, x, t.rows - 1);
        for (int y = t.rows; y-- > 0;) add(1, t.cols - 1, y);
        for (int x = t.cols; x-- > 0;) add(2, x, 0);
        for (int y = 0; y < t.rows; ++y) add(3, 0, y);
        return out;
    }
    Outline outline(const Sheet& s) const {
        Outline out{s.lo, s.hi, {}};
        auto add = [&](int side, int x, int y) {
            size_t i = size_t(y) * s.cols + x;
            out.sides[side].push_back({xyz(s.node(x, y), s.z[i]), s.n[i]});
        };
        for (int x = 0; x < s.cols; ++x) add(0, x, s.rows - 1);
        for (int y = s.rows; y-- > 0;) add(1, s.cols - 1, y);
        for (int x = s.cols; x-- > 0;) add(2, x, 0);
        for (int y = 0; y < s.rows; ++y) add(3, 0, y);
        return out;
    }
    bool in_tile(Vec2 p, float margin = 0) const {
        return p.x > t.min_xy.x - margin && p.x < t.max_xy.x + margin && p.y > t.min_xy.y - margin && p.y < t.max_xy.y + margin;
    }
    float beyond_tile(Vec2 p) const {
        return length(p - Vec2{clampf(p.x, t.min_xy.x, t.max_xy.x), clampf(p.y, t.min_xy.y, t.max_xy.y)});
    }
    const Sheet* sheet_at(Vec2 p) const {
        for (auto& s : sheets)
            if (s.contains(p)) return &s;
        return nullptr;
    }
    float elevation(Vec2 p) const {
        if (in_tile(p)) return t.elevation(p);
        auto s = sheet_at(p);
        return s ? s->elevation(p) : t.elevation(p);
    }
    Vec3 normal(Vec2 p) const {
        if (!in_tile(p))
            if (auto s = sheet_at(p)) return s->normal(p);
        return normalize(bilinear(tile_normals, t.rows, t.cols, grid(t, p)));
    }
    // Mean reflectance over a square around a point inside the area already covered
    Vec4 reflectance(Vec2 p, float size) const {
        Vec4 sum;
        const TerrainRaster* r = t.scene.terrain.terrain_raster.get();
        for (float dx : {-.33f, 0.f, .33f})
            for (float dy : {-.33f, 0.f, .33f}) {
                Vec2 q = p + Vec2{dx, dy} * size;
                auto from = r;
                if (!in_tile(q))
                    if (auto s = sheet_at(q)) from = s->paint.get();
                if (from && !from->albedo_rgbnir.empty())
                    sum = sum + on_raster(from->albedo_rgbnir, from->albedo_rows, from->albedo_cols, from->min_xy, from->max_xy, q) * (1.f / 9);
            }
        return sum;
    }
    uint8_t landcover(Vec2 p) const {
        auto r = t.scene.terrain.terrain_raster.get();
        if (!in_tile(p))
            if (auto s = sheet_at(p)) r = s->paint.get();
        return !r || r->landcover.empty() ? 0 : nearest_code(r->landcover, r->landcover_rows, r->landcover_cols, r->min_xy, r->max_xy, p);
    }

    void prepare() {
        auto& terrain = t.scene.terrain;
        // The tile computes the same normals once everything has been built.
        Mesh copy;
        copy.positions = terrain.positions;
        copy.indices = terrain.indices;
        geom_ops::compute_normals(copy);
        tile_normals = std::move(copy.normals);

        MaterialId ground = b.material("sierra_soil", B::SierraSoil), rock = b.material("sierra_granite", B::SierraGranite);
        for (size_t i = 0; i < terrain.face_parts.size(); ++i) (terrain.face_parts[i] == 2 ? rock : ground) = terrain.face_materials[i];
        materials = {ground, ground, rock, ground, ground, b.material("asphalt_weathered", B::AsphaltWeathered)};
        materials[14] = b.material("driveway_concrete", B::CastConcrete);
        if (auto r = terrain.terrain_raster) {
            for (size_t i = 0; i < materials.size(); ++i)
                if (r->materials[i]) materials[i] = r->materials[i];
            if (!r->albedo_rgbnir.empty()) blend = terrain.albedo_blend;
        } else if (t.passes.materials) {
            materials[3] = b.material("turfgrass", B::LiveGrass);
        }
        if (t.passes.materials && !region.roads.empty()) {
            // Match the standard weathered pavement tint used by build_road.
            Value defaults;
            defaults.data = Value::Object{};
            auto id = b.material("asphalt_weathered", B::AsphaltWeathered);
            const auto& spectrum = t.scene.materials.get(id).reflectance;
            Vec3 gain = Vec3{.059f, .058f, .056f} / vmax(spectrum.to_linear_srgb(), Vec3(.01f));
            materials[5] = b.tinted(id, defaults, "road_tint", 0, gain, 1);
        }
        materials[4] = b.material("shallow_water", B::ShallowWater);
        // A regional level describes a single surface. Use the body with the longest
        // wet boundary at that elevation. Inland still water is encoded as Pond.
        auto& h = b.hydro;
        std::array<size_t, 256> edge{};
        auto count = [&](size_t i) {
            if (std::isfinite(h.surface[i]) && (!region.water_level_m || std::abs(h.surface[i] - *region.water_level_m) < .05f))
                ++edge[h.body[i]];
        };
        if (!h.empty() && t.passes.materials) {
            for (int x = 0; x < h.cols; ++x) {
                count(x);
                count(size_t(h.rows - 1) * h.cols + x);
            }
            for (int y = 1; y + 1 < h.rows; ++y) {
                count(size_t(y) * h.cols);
                count(size_t(y + 1) * h.cols - 1);
            }
            size_t best = 0;
            for (auto& body : h.bodies) {
                if ((body.kind != HydroKind::Sea && body.kind != HydroKind::Pond) || edge[body.code] <= best) continue;
                if (auto id = t.scene.materials.find_by_name("hydro/" + std::to_string(body.instance_id))) {
                    materials[4] = id;
                    best = edge[body.code];
                }
            }
        }

        for (auto& road : region.roads) {
            std::vector<Vec2> line;
            for (size_t i = 0; i + 1 < road.points.size(); ++i) {
                Vec2 p0 = road.points[i ? i - 1 : 0], p1 = road.points[i], p2 = road.points[i + 1],
                     p3 = road.points[std::min(i + 2, road.points.size() - 1)];
                float run = length(p2 - p1);
                int n = std::max(1, int(std::ceil(run / 3)));
                // Tangents no longer than the span cannot overshoot between uneven points.
                Vec2 m1 = unit(p2 - p0) * run, m2 = unit(p3 - p1) * run;
                for (int k = 0; k < n; ++k) {
                    float u = float(k) / n, u2 = u * u, u3 = u2 * u;
                    line.push_back(p1 * (2 * u3 - 3 * u2 + 1) + m1 * (u3 - 2 * u2 + u) + p2 * (3 * u2 - 2 * u3) + m2 * (u3 - u2));
                }
            }
            line.push_back(road.points.back());
            // When only the regional survey is present, its clipped end also
            // needs to reach through the border for the whole ribbon width.
            auto extend = [&](Vec2& end, Vec2 next) {
                if (!in_tile(end) && beyond_tile(end) < road.width_m && beyond_tile(next) > beyond_tile(end))
                    end = end - unit(next - end) * (2 * road.width_m);
            };
            extend(line.front(), line[1]);
            extend(line.back(), line[line.size() - 2]);
            roads.push_back(std::move(line));
        }
    }

    // Sheets -----------------------------------------------------------------------

    void lay_sheets() {
        Outline hole = tile_outline();
        // Fine cells right outside the tile: a level of several metres per sample would end its relief at the border.
        auto& first = region.levels.front();
        float coarse = std::max((first.max_xy.x - first.min_xy.x) / (first.cols - 1), (first.max_xy.y - first.min_xy.y) / (first.rows - 1));
        float fine = clampf(2 * (t.max_xy.x - t.min_xy.x) / (t.cols - 1), .5f, 1.f);
        float room = std::min({t.min_xy.x - first.min_xy.x, first.max_xy.x - t.max_xy.x, t.min_xy.y - first.min_xy.y,
                               first.max_xy.y - t.max_xy.y}) - 3 * coarse;
        if (coarse > 1.5f * fine && room > 16) {
            float reach = std::min(kApron, room);
            Sheet apron;
            apron.lo = t.min_xy - Vec2(reach);
            apron.hi = t.max_xy + Vec2(reach);
            fine = std::max(fine, std::max(apron.hi.x - apron.lo.x, apron.hi.y - apron.lo.y) / 1200);
            apron.cols = int(std::ceil((apron.hi.x - apron.lo.x) / fine)) + 1;
            apron.rows = int(std::ceil((apron.hi.y - apron.lo.y) / fine)) + 1;
            apron.level = &first;
            finish(std::move(apron), hole);
        }
        for (auto& level : region.levels) {
            Sheet s;
            s.lo = level.min_xy;
            s.hi = level.max_xy;
            s.rows = level.rows;
            s.cols = level.cols;
            s.level = &level;
            finish(std::move(s), hole);
        }
        // The survey ends, and the land does not. Its mirror image runs on to the horizon behind the haze.
        if (sheets.empty()) return;
        auto& last = region.levels.back();
        for (auto [times, count] : {std::pair{3.f, 361}, std::pair{9.f, 289}}) {
            Sheet s;
            s.lo = center - Vec2(times * last.half_extent_m);
            s.hi = center + Vec2(times * last.half_extent_m);
            s.rows = s.cols = count;
            finish(std::move(s), hole);
        }
    }

    // Reflect a point into the widest level.
    Vec2 mirrored(Vec2 p) const {
        auto& last = region.levels.back();
        auto fold = [&](float v, float lo, float hi) {
            float size = hi - lo, u = (v - lo) / (2 * size);
            u = 2 * (u - std::floor(u));
            return lo + size * (u > 1 ? 2 - u : u);
        };
        return {fold(p.x, last.min_xy.x, last.max_xy.x), fold(p.y, last.min_xy.y, last.max_xy.y)};
    }
    // Share of open water at the border of the widest level next to a point beyond it. A coast faces the open sea
    // and not its own reflection.
    float offshore(Vec2 p) const {
        if (!region.water_level_m) return 0;
        auto& last = region.levels.back();
        Vec2 q{clampf(p.x, last.min_xy.x, last.max_xy.x), clampf(p.y, last.min_xy.y, last.max_xy.y)};
        Vec2 inward = unit(center - q);
        float wet = 0;
        for (int i = -4; i <= 4; ++i) {
            Vec2 r = q + left(inward) * (.06f * last.half_extent_m * i) + inward * (.02f * last.half_extent_m);
            wet += on_raster(last.elevation_m, last.rows, last.cols, last.min_xy, last.max_xy, r) < *region.water_level_m;
        }
        return smoothstep(.35f, .75f, wet / 9);
    }

    void finish(Sheet s, Outline& hole) {
        const float dx = (s.hi.x - s.lo.x) / (s.cols - 1), dy = (s.hi.y - s.lo.y) / (s.rows - 1), cell = std::max(dx, dy);
        // Leave out every cell within half a cell of the hole. Triangles between the two outlines fill the gap.
        s.c0 = int(std::floor((hole.lo.x - s.lo.x) / dx - .5f));
        s.c1 = int(std::ceil((hole.hi.x - s.lo.x) / dx + .5f));
        s.r0 = int(std::floor((s.hi.y - hole.hi.y) / dy - .5f));
        s.r1 = int(std::ceil((s.hi.y - hole.lo.y) / dy + .5f));
        if (s.c0 < 1 || s.r0 < 1 || s.c1 > s.cols - 2 || s.r1 > s.rows - 2) return; // a wider sheet takes over
        const bool apron = sheets.empty() && s.level && (s.rows != s.level->rows || s.cols != s.level->cols);

        auto raw = [&](Vec2 p) {
            if (!s.level) {
                auto& last = region.levels.back();
                Vec2 q = mirrored(p);
                float z = on_raster(last.elevation_m, last.rows, last.cols, last.min_xy, last.max_xy, q);
                float sea = offshore(p);
                return sea > 0 ? lerpf(z, std::min(z, *region.water_level_m - 25), sea) : z;
            }
            auto& l = *s.level;
            Vec2 g{(p.x - l.min_xy.x) / (l.max_xy.x - l.min_xy.x) * (l.cols - 1), (l.max_xy.y - p.y) / (l.max_xy.y - l.min_xy.y) * (l.rows - 1)};
            return cubic(l.elevation_m, l.rows, l.cols, g);
        };
        float extent = .5f * std::min({hole.lo.x - s.lo.x, s.hi.x - hole.hi.x, hole.lo.y - s.lo.y, s.hi.y - hole.hi.y});
        float worst = 0;
        for (auto& side : hole.sides)
            for (auto& e : side) worst = std::max(worst, std::abs(e.p.z - raw({e.p.x, e.p.y})));
        float fade = clampf(std::max(8 * cell, 9 * worst), 2 * cell, std::max(2 * extent, 2 * cell));
        Correction<float> rise(hole, std::min(cell, 1.f + .002f * hole.perimeter()), fade,
                               [&](Vec2 p) { return elevation(p) - raw(p); });
        s.z.resize(size_t(s.rows) * s.cols);
        for (int y = 0; y < s.rows; ++y)
            for (int x = 0; x < s.cols; ++x) {
                Vec2 p = s.node(x, y);
                float& z = s.z[size_t(y) * s.cols + x];
                if (hole.contains(p)) {
                    z = elevation(p);
                    continue;
                }
                z = raw(p) + rise(p);
                // The tile has hummocks that no survey level resolves.
                if (apron) z += .05f * fbm({p.x * .31f, p.y * .31f, 3.7f}, 3) * smoothstep(0, 6, hole.distance(p));
            }
        if (s.level) grade_roads(s, hole);
        s.n.resize(s.z.size());
        for (int y = 0; y < s.rows; ++y)
            for (int x = 0; x < s.cols; ++x) {
                auto at = [&](int i, int j) { return s.z[size_t(std::clamp(j, 0, s.rows - 1)) * s.cols + std::clamp(i, 0, s.cols - 1)]; };
                float wx = (x > 0) + (x < s.cols - 1), wy = (y > 0) + (y < s.rows - 1);
                s.n[size_t(y) * s.cols + x] = normalize(Vec3{(at(x - 1, y) - at(x + 1, y)) / (wx * dx), (at(x, y + 1) - at(x, y - 1)) / (wy * dy), 1});
            }
        paint(s, hole, apron);
        mesh(s, hole);
        hole = outline(s);
        sheets.push_back(std::move(s));
    }

    // Cut and fill a bed that is level across, as in the tile. The border keeps its height.
    void grade_roads(Sheet& s, const Outline& hole) {
        const float cell = s.spacing();
        if (cell > 4) return;
        std::vector<float> best(s.z.size(), INFINITY), target(s.z.size());
        for (size_t r = 0; r < roads.size(); ++r) {
            auto& line = roads[r];
            std::vector<float> height;
            for (Vec2 p : line) height.push_back(s.contains(p) ? s.elevation(p) : NAN);
            std::vector<float> profile(line.size(), NAN);
            for (size_t i = 0; i < line.size(); ++i) {
                float sum = 0, weight = 0;
                for (size_t j = i < 5 ? 0 : i - 5; j < std::min(line.size(), i + 6); ++j)
                    if (std::isfinite(height[j])) {
                        float w = std::exp(-.08f * square(float(i) - float(j)));
                        sum += w * height[j];
                        weight += w;
                    }
                if (std::isfinite(height[i])) profile[i] = sum / weight;
            }
            float half = .5f * region.roads[r].width_m, reach = half + std::max(6.f, 4 * cell);
            for (size_t i = 0; i + 1 < line.size(); ++i) {
                if (!std::isfinite(profile[i]) || !std::isfinite(profile[i + 1])) continue;
                Vec2 a = line[i], d = line[i + 1] - a;
                Vec2 lo{std::min(a.x, a.x + d.x) - reach, std::min(a.y, a.y + d.y) - reach};
                Vec2 hi{std::max(a.x, a.x + d.x) + reach, std::max(a.y, a.y + d.y) + reach};
                Vec2 nw = s.cell({lo.x, hi.y}), se = s.cell({hi.x, lo.y});
                for (int y = std::max(0, int(nw.y)); y <= std::min(s.rows - 1, int(se.y) + 1); ++y)
                    for (int x = std::max(0, int(nw.x)); x <= std::min(s.cols - 1, int(se.x) + 1); ++x) {
                        Vec2 p = s.node(x, y);
                        float u = saturate(dot(p - a, d) / std::max(1e-6f, dot(d, d))), off = length(p - a - d * u) - half;
                        size_t k = size_t(y) * s.cols + x;
                        if (off >= best[k]) continue;
                        best[k] = off;
                        target[k] = lerpf(profile[i], profile[i + 1], u);
                    }
            }
        }
        for (int y = 0; y < s.rows; ++y)
            for (int x = 0; x < s.cols; ++x) {
                size_t k = size_t(y) * s.cols + x;
                if (!std::isfinite(best[k])) continue;
                Vec2 p = s.node(x, y);
                float bank = std::max(2.f, 2.2f * std::abs(target[k] - s.z[k]));
                float w = (1 - smoothstep(.7f * cell, .7f * cell + bank, best[k])) * smoothstep(0, 10, hole.distance(p));
                s.z[k] = lerpf(s.z[k], target[k], w);
            }
    }
    static float square(float x) { return x * x; }

    // Forest seen from so far that no tree is drawn
    static Vec4 canopy_tone(Vec4 ground, float stems) {
        return mix(ground, {.034f, .050f, .021f, .29f}, .85f * (1 - std::exp(-stems / 160)));
    }

    void paint(Sheet& s, const Outline& hole, bool apron) {
        auto r = std::make_shared<TerrainRaster>();
        r->min_xy = s.lo;
        r->max_xy = s.hi;
        r->materials = materials;
        s.paint = r;
        auto& source = s.level ? *s.level : region.levels.back();
        const bool tinted = !source.albedo_rgbnir.empty(), mapped = !source.landcover.empty();
        const float cell = s.spacing();
        const bool known = reflectance(hole.at(0), 0).w > 0;
        if (!t.passes.materials || (!tinted && !mapped && !known)) return;
        Vec4 mean;
        if (!tinted && known) {
            for (int i = 0; i < 256; ++i) mean = mean + reflectance(hole.at(hole.perimeter() * i / 256), cell) * (1.f / 256);
        }
        auto tone = [&](Vec2 p) {
            Vec2 q = s.level ? p : mirrored(p);
            Vec4 a = tinted ? on_raster(source.albedo_rgbnir, source.rows, source.cols, source.min_xy, source.max_xy, q) : mean;
            if (!s.level && !source.tree_density.empty())
                a = canopy_tone(a, on_raster(source.tree_density, source.rows, source.cols, source.min_xy, source.max_xy, q));
            return a;
        };
        if (tinted || known) {
            r->albedo_rows = s.rows;
            r->albedo_cols = s.cols;
            r->albedo_rgbnir.resize(s.z.size());
            std::optional<Correction<Vec4>> shift;
            float room = std::min({hole.lo.x - s.lo.x, s.hi.x - hole.hi.x, hole.lo.y - s.lo.y, s.hi.y - hole.hi.y});
            if (known)
                shift.emplace(hole, std::min(cell, 2.f + .002f * hole.perimeter()), apron ? kToneReach : std::min(room, std::max(24 * cell, kToneReach)),
                              [&](Vec2 p) { return reflectance(p, cell) + tone(p) * -1.f; });
            parallel_for(s.rows, [&](size_t y) {
                for (int x = 0; x < s.cols; ++x) {
                    Vec2 p = s.node(x, y);
                    Vec4 a = known && hole.contains(p) ? reflectance(p, cell) : tone(p);
                    if (shift && !hole.contains(p)) a = a + (*shift)(p);
                    // Soil and growth vary over metres, which a level this coarse has averaged away.
                    if (s.level && !hole.contains(p)) {
                        float grain = (apron ? .10f : .07f) * fbm({p.x * .13f, p.y * .13f, 9.1f}, 3) * smoothstep(0, 12, hole.distance(p));
                        a = a * (1 + grain);
                    }
                    r->albedo_rgbnir[y * s.cols + x] = bounded(a);
                }
            });
        }
        if (!mapped) return;
        const int finer = s.level && !apron ? std::clamp(int(std::ceil(cell / 2.5f)), 1, 4) : 1;
        r->landcover_rows = (s.rows - 1) * finer + 1;
        r->landcover_cols = (s.cols - 1) * finer + 1;
        r->landcover.resize(size_t(r->landcover_rows) * r->landcover_cols);
        const float source_cell = (source.max_xy.x - source.min_xy.x) / (source.cols - 1);
        parallel_for(r->landcover_rows, [&](size_t y) {
            for (int x = 0; x < r->landcover_cols; ++x) {
                Vec2 p{lerpf(s.lo.x, s.hi.x, float(x) / (r->landcover_cols - 1)), lerpf(s.hi.y, s.lo.y, float(y) / (r->landcover_rows - 1))};
                auto& code = r->landcover[y * r->landcover_cols + x];
                if (hole.contains(p)) {
                    code = landcover(p);
                    continue;
                }
                // Boundaries between classes wander instead of following the cells of a coarser grid.
                Vec2 q = p;
                if (s.level) {
                    float wave = 1.6f / source_cell;
                    q += Vec2{fbm({p.x * wave, p.y * wave, 1.3f}, 3), fbm({p.x * wave, p.y * wave, 7.9f}, 3)} * (.7f * source_cell);
                }
                code = smooth_code(source.landcover, source.rows, source.cols, source.min_xy, source.max_xy, s.level ? q : mirrored(p));
                if (float d = hole.distance(p); apron && code != 4 && d < .85f * kApron) {
                    // Patches of what lies just inside the tile reach out among those of the region. The bed of a river
                    // keeps its own cover in the tile, so it must not spread over the river outside.
                    uint8_t inner = landcover(hole.nearest(p) * 2 - p);
                    if ((inner == 1 || inner == 2 || inner == 3) && .5f + .9f * fbm({p.x * .11f, p.y * .11f, 4.4f}, 3) > d / (.85f * kApron)) {
                        code = inner;
                        continue;
                    }
                }
                // A submerged DEM is the bed, never a second water interface.
                if (code == 4 && region.water_level_m && s.elevation(p) <= *region.water_level_m + cell) code = 1;
            }
        });
    }

    void mesh(Sheet& s, const Outline& hole) {
        auto& m = s.mesh;
        m.name = "region";
        for (int y = 0; y < s.rows; ++y)
            for (int x = 0; x < s.cols; ++x) m.positions.push_back(xyz(s.node(x, y), s.z[size_t(y) * s.cols + x]));
        m.normals = s.n;
        const float limit = std::cos(deg_to_rad(34.f));
        auto face = [&](uint32_t i, uint32_t j, uint32_t k) {
            auto& p = m.positions;
            Vec3 up = cross(p[j] - p[i], p[k] - p[i]);
            if (length_sq(up) < 1e-14f) return;
            bool rock = normalize(up).z < limit;
            m.indices.insert(m.indices.end(), {i, j, k});
            m.face_materials.push_back(materials[rock ? 2 : 1]);
            m.face_parts.push_back(rock ? 2 : 1);
        };
        for (int y = 0; y < s.rows - 1; ++y)
            for (int x = 0; x < s.cols - 1; ++x) {
                if (x >= s.c0 && x < s.c1 && y >= s.r0 && y < s.r1) continue;
                uint32_t i = uint32_t(y) * s.cols + x;
                face(i, i + s.cols, i + 1);
                face(i + 1, i + s.cols, i + s.cols + 1);
            }
        s.seam = m.indices.size();
        std::array<std::vector<uint32_t>, 4> outer;
        auto id = [&](int x, int y) { return uint32_t(y) * s.cols + x; };
        for (int x = s.c0; x <= s.c1; ++x) outer[0].push_back(id(x, s.r1));
        for (int y = s.r1; y >= s.r0; --y) outer[1].push_back(id(s.c1, y));
        for (int x = s.c1; x >= s.c0; --x) outer[2].push_back(id(x, s.r0));
        for (int y = s.r0; y <= s.r1; ++y) outer[3].push_back(id(s.c0, y));
        for (int side = 0; side < 4; ++side) {
            uint32_t first = uint32_t(m.positions.size());
            for (auto& e : hole.sides[side]) {
                m.positions.push_back(e.p);
                m.normals.push_back(e.n);
            }
            auto along = [&](uint32_t i) {
                Vec3 p = m.positions[i];
                return side == 0 ? p.x : side == 1 ? p.y : side == 2 ? -p.x : -p.y;
            };
            auto& far = outer[side];
            size_t i = 0, j = 0, n = hole.sides[side].size();
            while (i + 1 < n || j + 1 < far.size()) {
                bool advance = i + 1 >= n || (j + 1 < far.size() && along(far[j + 1]) < along(first + i + 1));
                if (advance) {
                    face(far[j], far[j + 1], first + i);
                    ++j;
                } else {
                    face(far[j], first + i + 1, first + i);
                    ++i;
                }
            }
        }
        if (!s.paint->albedo_rgbnir.empty() || !s.paint->landcover.empty()) {
            m.terrain_raster = s.paint;
            m.albedo_blend = blend;
        }
    }

    AssetGeometry& land() {
        auto& asset = b.asset("region");
        for (auto& s : sheets) asset.meshes.push_back(s.mesh);
        return asset;
    }

    void water(float level) {
        auto& asset = b.asset("region_water");
        // Project the stitched bed onto the free surface. Sharing the bed's
        // triangulation makes optical depth continuous even on the transition strips.
        for (auto& sheet : sheets) {
            const auto& bed = sheet.mesh;
            Mesh m;
            m.default_material = materials[4];
            m.default_part = 4;
            std::vector<uint32_t> index(bed.positions.size(), ~0u);
            for (size_t i = 0; i < bed.indices.size(); i += 3) {
                auto face = bed.indices.data() + i;
                if (bed.positions[face[0]].z >= level && bed.positions[face[1]].z >= level && bed.positions[face[2]].z >= level) continue;
                for (int j = 0; j < 3; ++j) {
                    auto& id = index[face[j]];
                    if (id == ~0u) {
                        Vec3 p = bed.positions[face[j]];
                        id = uint32_t(m.positions.size());
                        m.positions.push_back({p.x, p.y, level});
                        m.attrs.push_back({.height_above_ground = std::max(0.f, level - p.z), .moisture = 1});
                    }
                    m.indices.push_back(id);
                }
            }
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        }
        if (asset.meshes.empty()) return;
        t.scene.backdrop.assets.push_back({&asset, {}, {}});
    }

    // Roads and buildings ------------------------------------------------------------

    MaterialId road_surface(const RegionRoad& road) const {
        return road.material == "asphalt_weathered" ? materials[5] : b.material(road.material, B::AsphaltWeathered);
    }

    void mark_roads() {
        for (size_t r = 0; r < roads.size(); ++r)
            for (size_t i = 1; i < roads[r].size(); ++i) obstacles.add(roads[r][i - 1], roads[r][i], .5f * region.roads[r].width_m);
        for (auto& s : region.structures) obstacles.add(s.position, s.position, .5f * length(Vec2{s.size_m.x, s.size_m.y}));
    }

    // Dirt and gravel are part of the ground. Paving is also a mesh, and its colour below fills the edges.
    void paint_roads(Sheet& s) {
        auto& raster = *s.paint;
        if (raster.albedo_rgbnir.empty() && raster.landcover.empty()) return;
        const float cell = s.spacing();
        std::vector<float> share(s.z.size());
        for (size_t r = 0; r < roads.size() && s.level; ++r) {
            auto& road = region.roads[r];
            const bool dirt = unpaved(road.material);
            const float half = .5f * road.width_m;
            auto& mat = t.scene.materials.get(road_surface(road));
            Vec4 tone{mat.reflectance.to_linear_srgb(), mat.reflectance.nir_850nm()};
            std::fill(share.begin(), share.end(), 0.f);
            std::vector<uint32_t> touched;
            for (size_t i = 1; i < roads[r].size(); ++i) {
                Vec2 a = roads[r][i - 1], d = roads[r][i] - a;
                float reach = half + cell + 1.5f;
                Vec2 nw = s.cell({std::min(a.x, a.x + d.x) - reach, std::max(a.y, a.y + d.y) + reach});
                Vec2 se = s.cell({std::max(a.x, a.x + d.x) + reach, std::min(a.y, a.y + d.y) - reach});
                for (int y = std::max(0, int(nw.y)); y <= std::min(s.rows - 1, int(se.y) + 1); ++y)
                    for (int x = std::max(0, int(nw.x)); x <= std::min(s.cols - 1, int(se.x) + 1); ++x) {
                        Vec2 p = s.node(x, y);
                        if (in_tile(p)) continue;
                        float off = length(p - a - d * saturate(dot(p - a, d) / std::max(1e-6f, dot(d, d))));
                        float ragged = dirt && cell < 2 ? .5f * fbm({p.x * .7f, p.y * .7f, 2.1f}, 3) : 0;
                        // The part of the cell that the road covers
                        float w = saturate((half + ragged - off) / cell + .5f) * std::min(1.f, 2 * half / cell);
                        // Grass and loose stone between the wheel tracks
                        if (dirt && cell < 1.5f && half < 3) w *= 1 - .35f * std::exp(-square(off / .35f));
                        size_t k = size_t(y) * s.cols + x;
                        if (w <= share[k]) continue;
                        if (share[k] == 0) touched.push_back(uint32_t(k));
                        share[k] = w;
                    }
            }
            for (auto k : touched) {
                if (!raster.albedo_rgbnir.empty()) raster.albedo_rgbnir[k] = mix(raster.albedo_rgbnir[k], tone, .9f * share[k]);
                if (raster.landcover.empty() || share[k] <= .5f) continue;
                const int finer = (raster.landcover_cols - 1) / (s.cols - 1), x = int(k % s.cols) * finer, y = int(k / s.cols) * finer;
                for (int j = std::max(0, y - finer / 2); j <= std::min(raster.landcover_rows - 1, y + finer / 2); ++j)
                    for (int i = std::max(0, x - finer / 2); i <= std::min(raster.landcover_cols - 1, x + finer / 2); ++i)
                        raster.landcover[size_t(j) * raster.landcover_cols + i] = dirt ? 1 : 5;
            }
        }
    }

    // Cut a convex polygon along the triangles of the sheets, so that paving lies on a folded surface.
    void drape(Mesh& m, const Polygon& strip, float lift, MaterialId material, Vec2 a, Vec2 axis, float half) {
        Vec2 lo = strip[0], hi = lo;
        for (Vec2 p : strip) {
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y)};
        }
        Vec2 across = left(axis);
        for (size_t k = 0; k < sheets.size(); ++k) {
            auto& s = sheets[k];
            if (hi.x < s.lo.x || lo.x > s.hi.x || hi.y < s.lo.y || lo.y > s.hi.y) continue;
            auto add = [&](uint32_t i, uint32_t j, uint32_t l) {
                Vec3 c[3]{s.mesh.positions[i], s.mesh.positions[j], s.mesh.positions[l]};
                if (std::max({c[0].x, c[1].x, c[2].x}) < lo.x || std::min({c[0].x, c[1].x, c[2].x}) > hi.x ||
                    std::max({c[0].y, c[1].y, c[2].y}) < lo.y || std::min({c[0].y, c[1].y, c[2].y}) > hi.y) return;
                Polygon p = strip;
                for (int e = 0; e < 3 && !p.empty(); ++e) {
                    Vec3 u = c[e], v = c[(e + 1) % 3];
                    p = clip(p, [&](Vec2 q) { return cross2({v.x - u.x, v.y - u.y}, {q.x - u.x, q.y - u.y}); });
                }
                if (p.size() < 3) return;
                Vec3 n = cross(c[1] - c[0], c[2] - c[0]);
                if (n.z < 1e-9f) return;
                auto at = [&](Vec2 q) { return xyz(q, c[0].z - (n.x * (q.x - c[0].x) + n.y * (q.y - c[0].y)) / n.z + lift); };
                for (size_t q = 2; q < p.size(); ++q) {
                    size_t before = m.positions.size();
                    triangle(m, at(p[0]), at(p[q - 1]), at(p[q]), material, 5);
                    if (m.positions.size() > before)
                        for (Vec2 v : {p[0], p[q - 1], p[q]}) m.uvs.push_back({dot(v - a, across) / half, 1});
                }
            };
            Vec2 nw = s.cell({lo.x, hi.y}), se = s.cell({hi.x, lo.y});
            bool by_hole = false;
            for (int y = std::max(0, int(nw.y)); y <= std::min(s.rows - 2, int(se.y)); ++y)
                for (int x = std::max(0, int(nw.x)); x <= std::min(s.cols - 2, int(se.x)); ++x) {
                    if (x >= s.c0 && x < s.c1 && y >= s.r0 && y < s.r1) {
                        by_hole = true;
                        continue;
                    }
                    uint32_t i = uint32_t(y) * s.cols + x;
                    add(i, i + s.cols, i + 1);
                    add(i + 1, i + s.cols, i + s.cols + 1);
                }
            if (by_hole)
                for (size_t i = s.seam; i + 2 < s.mesh.indices.size(); i += 3) add(s.mesh.indices[i], s.mesh.indices[i + 1], s.mesh.indices[i + 2]);
        }
    }

    void settle() {
        Mesh paving;
        for (size_t r = 0; r < roads.size(); ++r) {
            auto& road = region.roads[r];
            if (unpaved(road.material)) continue;
            auto material = road_surface(road);
            auto& line = roads[r];
            auto side = [&](size_t i) { return left(unit(line[std::min(i + 1, line.size() - 1)] - line[i ? i - 1 : i])); };
            float half = .5f * road.width_m;
            for (size_t i = 1; i < line.size(); ++i) {
                Vec2 a = line[i - 1], c = line[i], sa = side(i - 1) * half, sc = side(i) * half;
                if (length(c - a) < 1e-3f) continue;
                drape(paving, {a - sa, c - sc, c + sc, a + sa}, .025f, material, a, unit(c - a), half);
            }
        }
        if (!paving.empty()) {
            auto& asset = b.asset("region_roads");
            asset.meshes.push_back(std::move(paving));
            t.scene.backdrop.assets.push_back({&asset, {}, {}});
        }
        if (region.structures.empty()) return;
        auto& asset = b.asset("region_structures");
        auto wall = b.material("stucco_cream", B::CastConcrete), roof = b.material("asphalt_shingle_charcoal", B::GalvanizedSteel);
        Mesh walls, roofs, openings;
        walls.name = "walls";
        for (size_t i = 0; i < region.structures.size(); ++i) {
            auto& s = region.structures[i];
            if (in_tile(s.position) || !sheet_at(s.position)) continue;
            raise(s, seed.child("structure", i), walls, roofs, openings, wall, roof);
        }
        walls.albedo_blend = roofs.albedo_blend = t.passes.materials ? 1 : 0;
        for (auto m : {&walls, &roofs, &openings})
            if (!m->empty()) asset.meshes.push_back(std::move(*m));
        if (!asset.meshes.empty()) t.scene.backdrop.assets.push_back({&asset, {}, {}});
    }

    // Walls, a roof with eaves, and openings. The given height is that of the ridge.
    void raise(const RegionStructure& s, Seed random, Mesh& walls, Mesh& roofs, Mesh& openings, MaterialId wall, MaterialId roof) {
        Rng rng(random);
        float yaw = deg_to_rad(s.yaw_deg);
        Vec2 x{std::cos(yaw), std::sin(yaw)}, y = left(x);
        float hx = .5f * s.size_m.x, hy = .5f * s.size_m.y, base = INFINITY, low = INFINITY;
        for (float u : {-1.f, 0.f, 1.f})
            for (float v : {-1.f, 0.f, 1.f}) {
                float z = elevation(s.position + x * (u * hx) + y * (v * hy));
                base = u == 0 && v == 0 ? z : base;
                low = std::min(low, z);
            }
        base = std::max(base, low + .15f);
        auto at = [&](float u, float v, float z) { return xyz(s.position + x * u + y * v, base + z); };
        float rise = s.roof == RegionRoof::Flat ? 0 : std::min(.42f * s.size_m.z, (s.roof == RegionRoof::Shed ? .5f : .6f) * std::min(hx, hy));
        float eave = s.size_m.z - rise;
        Vec4 body = s.albedo_rgbnir;
        // Sheet, tile or felt over the colour that the structure has from afar
        static constexpr Vec4 covers[]{{.24f, .25f, .25f, .27f}, {.20f, .085f, .055f, .26f}, {.075f, .072f, .070f, .09f}, {.15f, .105f, .075f, .22f}};
        float draw = rng.uniform(), share = rng.range(.55f, .85f);
        Vec4 top = mix(body, covers[int(draw * 4)], share);
        auto polygon = [](Mesh& m, std::initializer_list<Vec3> points, MaterialId id, PartId part, Vec4 tone) {
            auto p = points.begin();
            for (size_t i = 2; i < points.size(); ++i) {
                size_t before = m.positions.size();
                triangle(m, p[0], p[i - 1], p[i], id, part);
                m.vertex_albedo.insert(m.vertex_albedo.end(), m.positions.size() - before, tone);
            }
        };
        const float foot = low - base - .6f;
        // The ridge runs along the longer side.
        bool turned = hy > hx;
        float l = turned ? hy : hx, w = turned ? hx : hy;
        auto q = [&](float along, float over, float z) { return turned ? at(-over, along, z) : at(along, over, z); };
        for (int k = 0; k < 4; ++k) {
            Vec2 c[]{{-l, -w}, {l, -w}, {l, w}, {-l, w}};
            Vec2 a = c[k], d = c[(k + 1) % 4];
            float za = eave, zd = eave;
            if (s.roof == RegionRoof::Shed) {
                za += a.y > 0 ? rise : 0;
                zd += d.y > 0 ? rise : 0;
            }
            polygon(walls, {q(a.x, a.y, foot), q(d.x, d.y, foot), q(d.x, d.y, zd), q(a.x, a.y, za)}, wall, 6, body);
            // Openings on a regular rhythm, darker than any wall
            Vec2 run = d - a, out = left(unit(run)) * -.03f;
            float span = length(run);
            int bays = std::max(1, int(span / 3.2f)), floors = std::max(1, int(eave / 2.9f));
            int door = k == 0 ? rng.range_int(0, bays - 1) : -1;
            for (int f = 0; f < floors; ++f)
                for (int i = 0; i < bays; ++i) {
                    bool entry = f == 0 && i == door;
                    if (!entry && rng.chance(k % 2 ? .55f : .2f)) continue;
                    float mid = span * (i + .5f) / bays, half = entry ? .48f : .55f;
                    float z0 = f * 2.9f + (entry ? 0 : .95f), z1 = f * 2.9f + 2.1f;
                    if (z1 > eave - .1f) continue;
                    Vec2 u = a + unit(run) * (mid - half) + out, v = a + unit(run) * (mid + half) + out;
                    quad(openings, q(u.x, u.y, z0), q(v.x, v.y, z0), q(v.x, v.y, z1), q(u.x, u.y, z1), b.material("dark_interior", B::DarkInterior), entry ? 6 : 8);
                }
        }
        const float over = .45f, slope = rise / w;
        if (s.roof == RegionRoof::Flat) {
            // A parapet hides most of a flat roof from the ground.
            polygon(roofs, {q(-l, -w, eave - .3f), q(l, -w, eave - .3f), q(l, w, eave - .3f), q(-l, w, eave - .3f)}, roof, 7, top);
        } else if (s.roof == RegionRoof::Shed) {
            float drop = over * rise / (2 * w);
            polygon(roofs, {q(-l - over, -w - over, eave - drop + .05f), q(l + over, -w - over, eave - drop + .05f),
                            q(l + over, w + over, eave + rise + drop + .05f), q(-l - over, w + over, eave + rise + drop + .05f)}, roof, 7, top);
        } else {
            float hip = s.roof == RegionRoof::Hip ? std::min(l, w) : 0, ridge = l - hip + (hip > 0 ? 0 : over), drop = over * slope;
            float e = l + over, f = w + over, z = eave - drop + .05f, h = eave + rise + .05f;
            polygon(roofs, {q(-e, -f, z), q(e, -f, z), q(ridge, 0, h), q(-ridge, 0, h)}, roof, 7, top);
            polygon(roofs, {q(e, f, z), q(-e, f, z), q(-ridge, 0, h), q(ridge, 0, h)}, roof, 7, top);
            if (hip > 0) {
                polygon(roofs, {q(e, -f, z), q(e, f, z), q(ridge, 0, h)}, roof, 7, top);
                polygon(roofs, {q(-e, f, z), q(-e, -f, z), q(-ridge, 0, h)}, roof, 7, top);
            } else {
                polygon(walls, {q(l, -w, eave), q(l, w, eave), q(l, 0, eave + rise)}, wall, 6, body);
                polygon(walls, {q(-l, w, eave), q(-l, -w, eave), q(-l, 0, eave + rise)}, wall, 6, body);
            }
        }
    }

    // Trees --------------------------------------------------------------------------

    struct Species {
        float share = 0, scale = 1, height = 0; // scale brings the model to the height in the mix
        AssetGeometry* model = nullptr;
        std::array<uint32_t, 4> simple{}; // backdrop prototypes, from fine to coarse
    };
    std::vector<Species> stand;

    float edge_of_lone_trees(Vec2 p) const;
    // Stems per hectare. A stand crosses the border as thick as it is in the tile and turns into that of the region.
    float stems(Vec2 p) const {
        float density = 0;
        for (auto& level : region.levels)
            if (p.x >= level.min_xy.x && p.x <= level.max_xy.x && p.y >= level.min_xy.y && p.y <= level.max_xy.y) {
                if (!level.tree_density.empty())
                    density = on_raster(level.tree_density, level.rows, level.cols, level.min_xy, level.max_xy, p);
                break;
            }
        float d = border.distance(p);
        if (d >= kStandReach || edge_stems.empty()) return density;
        float s = border.chainage(border.nearest(p)) / border.perimeter() * edge_stems.size();
        size_t i = size_t(s), n = edge_stems.size();
        return lerpf(lerpf(edge_stems[i % n], edge_stems[(i + 1) % n], s - i), density, smoothstep(0, kStandReach, d));
    }
    void measure_stand() {
        constexpr float reach = 32;
        float mean = 0, sum = 0;
        for (auto& mix : region.tree_mix) {
            mean += mix.share * mix.height_m;
            sum += mix.share;
        }
        std::unordered_set<uint32_t> plants; // of the tile's vegetation list, whose models have no category
        for (auto& meta : t.instances)
            if (!meta.species_id.empty()) plants.insert(meta.instance_id);
        std::vector<Vec2> trees;
        for (auto& a : t.scene.assets) {
            auto& kind = a.asset->category;
            if (!kind.starts_with("vegetation.tree") && !kind.starts_with("vegetation.palm") && !plants.contains(a.state.instance_id)) continue;
            auto xf = a.world_transform.relative_to({});
            if (xf.transform_point({0, 0, a.asset->bounds.max.z}).z - xf.transform_point({}).z < .3f * mean / sum) continue;
            Vec3 p = xf.transform_point({});
            trees.push_back({p.x, p.y});
        }
        border = {t.min_xy, t.max_xy, {}};
        edge_stems.resize(std::max(16, int(border.perimeter() / 10)));
        for (size_t i = 0; i < edge_stems.size(); ++i) {
            Vec2 p = border.at(border.perimeter() * i / edge_stems.size());
            int inside = 0;
            for (int k = 0; k < 256; ++k) inside += border.contains(p + Vec2{std::cos(k * 2.39996323f), std::sin(k * 2.39996323f)} * (reach * std::sqrt((k + .5f) / 256)));
            auto near = std::count_if(trees.begin(), trees.end(), [&](Vec2 q) { return length(q - p) < reach; });
            edge_stems[i] = near / (kPi * reach * reach * std::max(inside, 1) / 256 * 1e-4f);
        }
    }

    void choose_species();
    void simplify(Species& species);
    void plant();
    void clumps(float spacing, float radius, int count, int detail, float from, float to);
    void cover();
};

// Complete models hold millions of needles. Farther out a tree is a random sample of its own leaves, each enlarged
// so that the crown keeps its area, shape and colour (Cook et al. 2007, stochastic simplification of aggregate
// detail). Solid wood keeps its form on a coarser lattice instead.
void Country::simplify(Species& species) {
    struct Detail {
        int leaves;
        float lattice; // 0 for a plain tapered bole
        float shade;   // a large flat leaf hides none of itself and would come out brighter than the many it replaces
    };
    constexpr std::array<Detail, 4> details{{{26000, .07f, .93f}, {4200, .20f, .87f}, {700, 0, .80f}, {130, 0, .80f}}};
    const auto& model = *species.model;
    auto& library = t.scene.materials;
    auto material = [&](MaterialId id) -> const PhysicalMaterial& {
        return id >= mat_id(B::BuiltinCount) && id < model.custom_materials.size() ? model.custom_materials.get(id) : library.get(id);
    };
    std::unordered_map<MaterialId, MaterialId> shared;
    auto global = [&](MaterialId id) {
        if (!t.passes.materials) return mat_id(B::DefaultNeutral);
        auto [it, fresh] = shared.try_emplace(id, id);
        if (fresh && id >= mat_id(B::BuiltinCount) && id < model.custom_materials.size()) {
            auto mat = model.custom_materials.get(id);
            mat.name = "region/" + model.asset_name + "/" + mat.name;
            it->second = library.register_material(std::move(mat));
        }
        return it->second;
    };
    // Leaves this large would glint like mirrors.
    auto matte = [](PhysicalMaterial mat, float shade) {
        for (float& v : mat.reflectance.v) v *= shade;
        for (float& v : mat.transmittance.v) v *= shade;
        mat.roughness = std::max(mat.roughness, .8f);
        mat.roughness_variation = mat.coat_weight = mat.bump_strength = 0;
        mat.micro_detail = MicroDetailType::None;
        return mat;
    };
    // Twigs mostly hide behind the leaves that they carry.
    auto seen = [](PartId part) { return part == 10 ? .3f : 1.f; };
    auto plant = [](PartId part) { return part >= 10 && part <= 12; };

    // Every leaf, needle and twig with the area it shows, and every face of solid wood
    struct Batch {
        const Mesh* mesh = nullptr;
        const CurveSet* curves = nullptr;
        std::vector<uint32_t> items;
        std::vector<float> area; // running sum
    };
    struct Use {
        size_t batch;
        Mat4 xf;
        double end; // running sum over all uses
    };
    struct Solid {
        std::array<Vec3, 3> p;
        MaterialId material;
        PartId part;
    };
    std::vector<Batch> batches;
    std::vector<Use> uses;
    std::vector<Solid> wood;
    std::unordered_map<const void*, size_t> known;
    double total = 0;
    auto use = [&](const void* key, const Mat4& xf, auto fill) {
        auto [it, fresh] = known.try_emplace(key, batches.size());
        if (fresh) fill(batches.emplace_back());
        auto& batch = batches[it->second];
        if (batch.items.empty()) return;
        float scale = length_sq(xf.transform_vector({1, 0, 0}));
        total += double(batch.area.back()) * scale;
        uses.push_back({it->second, xf, total});
    };
    auto visit = [&](auto&& self, const std::vector<Mesh>& meshes, const std::vector<CurveSet>& curves,
                     const std::vector<InstanceGroup>& groups, const Mat4& xf, bool top) -> void {
        for (auto& m : meshes)
            use(&m, xf, [&](Batch& batch) {
                batch.mesh = &m;
                float sum = 0;
                for (size_t f = 0; f < m.triangle_count(); ++f) {
                    PartId part = m.face_parts.empty() ? m.default_part : m.face_parts[f];
                    if (!plant(part)) continue;
                    MaterialId id = m.face_materials.empty() ? m.default_material : m.face_materials[f];
                    Vec3 a = m.positions[m.indices[3 * f]], c = m.positions[m.indices[3 * f + 1]], d = m.positions[m.indices[3 * f + 2]];
                    if (top && material(id).mat_class != MaterialClass::ThinFoliage) {
                        wood.push_back({{a, c, d}, global(id), part});
                        continue;
                    }
                    sum += .5f * length(cross(c - a, d - a)) * seen(part);
                    batch.items.push_back(uint32_t(f));
                    batch.area.push_back(sum);
                }
            });
        for (auto& c : curves)
            use(&c, xf, [&](Batch& batch) {
                batch.curves = &c;
                if (!plant(c.part)) return;
                bool flat = c.type == CurveSet::CurveType::FlatLinear;
                float sum = 0;
                for (size_t i = 0; i < c.indices.size(); ++i) {
                    Vec4 u = c.vertices[c.indices[i] + (flat ? 0 : 1)], v = c.vertices[c.indices[i] + (flat ? 1 : 2)];
                    // A ribbon turns to every ray, and a card shows half of its area on average.
                    sum += kHalfPi * (u.w + v.w) * length(v.xyz() - u.xyz()) * seen(c.part);
                    batch.items.push_back(uint32_t(i));
                    batch.area.push_back(sum);
                }
            });
        for (auto& g : groups) {
            auto& proto = model.prototypes.at(g.prototype_index);
            for (size_t i = 0; i < g.count(); ++i) {
                PartId part = g.states.empty() ? 0 : g.states[i].part_override;
                if (part && !plant(part)) continue;
                self(self, proto.meshes, proto.curves, proto.sub_instances, xf * g.transforms[i], false);
            }
        }
    };
    visit(visit, model.meshes, model.curves, model.instances, Mat4::identity(), true);

    Vec3 size = model.bounds.extent();
    float radius = .25f * (size.x + size.y), height = std::max(.5f, model.bounds.max.z);
    // Past a few layers more leaves only hide each other. Smaller cards then draw a finer outline.
    float area = std::min(float(total), 5 * (kPi * radius * radius + 1.4f * radius * height));

    // The bole at breast height
    Vec3 breast;
    int samples = 0;
    float girth = 0;
    for (auto& w : wood)
        if (w.p[0].z > .06f * height && w.p[0].z < .1f * height) {
            breast += w.p[0];
            ++samples;
        }
    MaterialId bark = wood.empty() ? mat_id(B::PonderosaBarkOuter) : wood[wood.size() / 2].material;
    if (samples) {
        breast = breast / float(samples);
        for (auto& w : wood)
            if (w.p[0].z > .06f * height && w.p[0].z < .1f * height) girth += length(Vec2{w.p[0].x - breast.x, w.p[0].y - breast.y}) / float(samples);
    }
    girth = clampf(girth, .006f * height, .028f * height);

    for (size_t k = 0; k < details.size(); ++k) {
        auto [leaves, lattice, shade] = details[k];
        Prototype proto;
        proto.name = "region_" + model.asset_name + "_" + std::to_string(k);
        if (!wood.empty()) {
            Mesh m;
            m.name = "wood";
            if (lattice > 0) {
                std::map<std::array<int, 3>, uint32_t> nodes;
                std::vector<int> weight;
                auto node = [&](Vec3 p) {
                    std::array<int, 3> cell{int(std::floor(p.x / lattice)), int(std::floor(p.y / lattice)), int(std::floor(p.z / (3 * lattice)))};
                    auto [it, fresh] = nodes.try_emplace(cell, uint32_t(m.positions.size()));
                    if (fresh) {
                        m.positions.emplace_back();
                        weight.push_back(0);
                    }
                    m.positions[it->second] += p;
                    ++weight[it->second];
                    return it->second;
                };
                std::map<std::array<uint32_t, 3>, bool> faces;
                for (auto& w : wood) {
                    std::array<uint32_t, 3> i{node(w.p[0]), node(w.p[1]), node(w.p[2])};
                    if (i[0] == i[1] || i[1] == i[2] || i[2] == i[0]) continue;
                    auto key = i;
                    std::sort(key.begin(), key.end());
                    if (!faces.try_emplace(key, true).second) continue;
                    m.indices.insert(m.indices.end(), i.begin(), i.end());
                    m.face_materials.push_back(w.material);
                    m.face_parts.push_back(w.part);
                }
                for (size_t i = 0; i < m.positions.size(); ++i) m.positions[i] = m.positions[i] / float(weight[i]);
            } else {
                constexpr int sides = 5;
                m.default_material = bark;
                m.default_part = 10;
                for (float h : {-.03f, .35f, .8f})
                    for (int i = 0; i < sides; ++i) {
                        float turn = kTwoPi * i / sides, r = girth * (1.15f - h);
                        m.positions.push_back({breast.x + r * std::cos(turn), breast.y + r * std::sin(turn), h * height});
                    }
                for (uint32_t ring = 0; ring < 2; ++ring)
                    for (uint32_t i = 0; i < sides; ++i) {
                        uint32_t a = ring * sides + i, c = ring * sides + (i + 1) % sides;
                        m.indices.insert(m.indices.end(), {a, c, c + sides, a, c + sides, a + sides});
                    }
            }
            if (!m.indices.empty()) {
                geom_ops::compute_normals(m);
                proto.meshes.push_back(std::move(m));
            }
        }
        if (!uses.empty()) {
            Mesh m;
            m.name = "leaves";
            Rng rng(seed.child(model.asset_name, k));
            // From afar one colour stands for the whole crown. Single leaves of another colour would only sparkle.
            const bool blended = k >= 2 && t.passes.materials;
            PhysicalMaterial mean;
            mean.name = "region/" + model.asset_name + "/crown_" + std::to_string(k);
            mean.mat_class = MaterialClass::ThinFoliage;
            mean.reflectance = mean.transmittance = Spectrum12(0.f);
            mean.roughness = .8f;
            mean.roughness_variation = mean.bump_strength = 0;
            std::unordered_map<MaterialId, MaterialId> own;
            int foliage = 0;
            const float card = area / leaves, side = std::sqrt(card);
            for (int i = 0; i < leaves; ++i) {
                // One draw from every equal share of the area
                double at = total * (i + double(rng.uniform())) / leaves;
                auto u = std::lower_bound(uses.begin(), uses.end(), at, [](const Use& x, double v) { return x.end < v; });
                if (u == uses.end()) --u;
                auto& batch = batches[u->batch];
                float pick = rng.uniform() * batch.area.back();
                size_t j = std::min(batch.items.size() - 1, size_t(std::lower_bound(batch.area.begin(), batch.area.end(), pick) - batch.area.begin()));
                Vec3 p, along;
                MaterialId id;
                PartId part;
                float a = rng.uniform(), c = rng.uniform();
                if (batch.mesh) {
                    auto& mesh = *batch.mesh;
                    uint32_t f = batch.items[j];
                    if (a + c > 1) {
                        a = 1 - a;
                        c = 1 - c;
                    }
                    Vec3 x = mesh.positions[mesh.indices[3 * f]], y = mesh.positions[mesh.indices[3 * f + 1]], z = mesh.positions[mesh.indices[3 * f + 2]];
                    p = x + (y - x) * a + (z - x) * c;
                    along = y - x;
                    id = mesh.face_materials.empty() ? mesh.default_material : mesh.face_materials[f];
                    part = mesh.face_parts.empty() ? mesh.default_part : mesh.face_parts[f];
                } else {
                    auto& set = *batch.curves;
                    uint32_t v = set.indices[batch.items[j]] + (set.type == CurveSet::CurveType::FlatLinear ? 0 : 1);
                    Vec3 x = set.vertices[v].xyz(), y = set.vertices[v + 1].xyz();
                    p = lerp(x, y, a);
                    along = y - x;
                    id = set.material;
                    part = set.part;
                }
                p = u->xf.transform_point(p);
                along = normalize(u->xf.transform_vector(along));
                Vec3 across = normalize(cross(along, rng.unit_sphere()));
                Vec3 face = cross(along, across);
                // Light meets a crown as a rounded mass, so the leaves share part of its curvature.
                Vec3 out = normalize(Vec3{p.x - breast.x, p.y - breast.y, .7f * (p.z - .55f * height)});
                Vec3 n = normalize(face * (dot(face, out) < 0 ? -1.f : 1.f) + out * .45f);
                float length = side * rng.range(1.1f, 1.7f), width = 2 * card / length;
                uint32_t first = uint32_t(m.positions.size());
                m.positions.insert(m.positions.end(), {p - along * (.4f * length) - across * (.5f * width), p - along * (.4f * length) + across * (.5f * width), p + along * (.6f * length)});
                m.normals.insert(m.normals.end(), 3, n);
                m.uvs.insert(m.uvs.end(), 3, Vec2{.5f, .5f});
                m.indices.insert(m.indices.end(), {first, first + 1, first + 2});
                m.face_parts.push_back(part);
                if (blended) {
                    if (part == 10) continue;
                    ++foliage;
                    auto& mat = material(id);
                    for (int b = 0; b < Spectrum12::kBands; ++b) {
                        mean.reflectance.v[b] += mat.reflectance.v[b] * shade;
                        mean.transmittance.v[b] += mat.transmittance.v[b] * shade;
                    }
                } else if (!t.passes.materials) {
                    m.face_materials.push_back(mat_id(B::DefaultNeutral));
                } else {
                    auto [it, fresh] = own.try_emplace(id, id);
                    if (fresh) {
                        auto mat = matte(material(id), shade);
                        mat.name = "region/" + model.asset_name + "/" + mat.name + "_" + std::to_string(k);
                        it->second = library.register_material(std::move(mat));
                    }
                    m.face_materials.push_back(it->second);
                }
            }
            if (blended && foliage) {
                for (float& v : mean.reflectance.v) v /= foliage;
                for (float& v : mean.transmittance.v) v /= foliage;
                m.default_material = library.register_material(std::move(mean));
            } else if (blended) {
                m.default_material = bark;
            }
            proto.meshes.push_back(std::move(m));
        }
        species.simple[k] = uint32_t(t.scene.backdrop.prototypes.size());
        t.scene.backdrop.prototypes.push_back(std::move(proto));
    }
}

void Country::choose_species() {
    float sum = 0;
    for (auto& mix : region.tree_mix) sum += mix.share;
    // The stand in the tile usually holds a species already.
    auto standing = [&](const RegionTreeMix& mix) {
        std::vector<AssetGeometry*> models;
        for (auto& [_, model] : b.props)
            if (model && model->asset_name == mix.plugin && model->parts.size() == semantic_classes.size() && models.size() < 3) models.push_back(model);
        return models;
    };
    auto variant_of = [](const RegionTreeMix& mix, size_t variant) {
        return Value{Value::Object{{"instance_id", {json::Number{"0"}}}, {"plugin", {mix.plugin}}, {"variant", {json::Number{std::to_string(variant)}}}, {"preserve_parts", {true}}}};
    };
    std::vector<Value> missing;
    for (auto& mix : region.tree_mix)
        for (size_t i = standing(mix).size(); i < 2; ++i) missing.push_back(variant_of(mix, i));
    draft_models(b, missing);
    for (auto& mix : region.tree_mix) {
        auto models = standing(mix);
        while (models.size() < 2) models.push_back(&prop_model(b, variant_of(mix, models.size())));
        for (auto model : models) {
            Species s;
            s.share = mix.share / sum / float(models.size());
            s.model = model;
            s.height = mix.height_m;
            s.scale = mix.height_m / std::max(.5f, model->bounds.max.z);
            simplify(s);
            stand.push_back(s);
        }
    }
}

void Country::plant() {
    bool wooded = std::any_of(region.levels.begin(), region.levels.end(), [](auto& level) {
        return std::any_of(level.tree_density.begin(), level.tree_density.end(), [](float x) { return x > 0; });
    });
    if (!wooded || region.tree_mix.empty()) return;
    measure_stand();
    choose_species();
    auto& back = t.scene.backdrop;
    std::vector<InstanceGroup> groups(back.prototypes.size());
    for (size_t i = 0; i < groups.size(); ++i) groups[i].prototype_index = uint32_t(i);
    constexpr float cell = 6;
    Vec2 lo = t.min_xy - Vec2(kLoneTrees), span = t.max_xy + Vec2(kLoneTrees) - lo;
    int cols = int(std::ceil(span.x / cell)), rows = int(std::ceil(span.y / cell));
    Seed base = seed.child("trees");
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            Rng rng(base.child(uint64_t(y) * cols + x));
            Vec2 corner = lo + Vec2(float(x), float(y)) * cell;
            float expected = stems(corner + Vec2(.5f * cell)) * cell * cell * 1e-4f;
            int count = int(expected + rng.uniform());
            for (int i = 0; i < count; ++i) {
                float jx = rng.uniform(), jy = rng.uniform(), pick = rng.uniform(), yaw = kTwoPi * rng.uniform();
                float draw = rng.uniform(), vigour = rng.uniform(), tone = rng.normal(0, .09f), hue = rng.normal(0, .035f);
                Vec2 p = corner + Vec2{jx, jy} * cell;
                float d = beyond_tile(p);
                if (d <= .4f || d > edge_of_lone_trees(p) || !sheet_at(p)) continue;
                uint8_t code = landcover(p);
                if (code == 4 || code == 5 || code == 14 || (code == 2 && draw > .25f)) continue;
                float z = elevation(p);
                if (region.water_level_m && z < *region.water_level_m + .3f) continue;
                size_t k = 0;
                while (k + 1 < stand.size() && (pick -= stand[k].share) > 0) ++k;
                auto& s = stand[k];
                // Under the main canopy stand younger and suppressed trees.
                float size = s.scale * (draw < .3f ? lerpf(.32f, .7f, vigour) : lerpf(.78f, 1.1f, vigour));
                if (obstacles.clearance(p) < .6f + .06f * size * s.model->bounds.max.z) continue;
                InstanceState state;
                state.tint_scale = Vec3{1 + hue, 1, 1 - hue} * (1 + clampf(tone, -.2f, .2f));
                state.nir_scale = 1 + clampf(tone, -.2f, .2f);
                Mat4 frame = Mat4::translation(xyz(p, z - .08f)) * Mat4::rotation_z(yaw) * Mat4::scale(size);
                if (d < kFullTrees) back.assets.push_back({s.model, Mat4d::from_mat4(frame), state});
                else groups[s.simple[d < kNearTrees ? 0 : 1]].add(frame, state);
            }
        }
    for (auto& g : groups)
        if (g.count()) back.instances.push_back(std::move(g));
    clumps(20, 13, 14, 2, 0, kNearClumps);
    clumps(42, 27, 44, 3, kNearClumps, INFINITY);
}

float Country::edge_of_lone_trees(Vec2 p) const {
    return kLoneTrees - 45 + 40 * gradient_noise({p.x * .012f, p.y * .012f, 5.5f});
}

// Groups of `count` trees within `radius`. They lean with the slope while their boles stay upright.
void Country::clumps(float spacing, float radius, int count, int detail, float from, float to) {
    auto& back = t.scene.backdrop;
    constexpr int variants = 7;
    uint32_t first = uint32_t(back.prototypes.size());
    for (int v = 0; v < variants; ++v) {
        Rng rng(seed.child("clump", uint64_t(detail) * variants + v));
        Prototype proto;
        proto.name = "region_clump";
        std::map<uint32_t, InstanceGroup> members;
        for (int i = 0; i < count; ++i) {
            // Spread over the disc by the golden angle, then disturbed
            float r = radius * std::sqrt((i + .5f) / count), turn = 2.39996323f * i + rng.range(-.5f, .5f);
            Vec2 p = Vec2{std::cos(turn), std::sin(turn)} * r + rng.disk() * (.45f * radius / std::sqrt(float(count)) * 2);
            float pick = rng.uniform(), yaw = kTwoPi * rng.uniform(), size = rng.chance(.25f) ? rng.range(.45f, .75f) : rng.range(.78f, 1.12f);
            float tone = 1 + clampf(rng.normal(0, .1f), -.2f, .2f), hue = rng.normal(0, .035f);
            size_t k = 0;
            while (k + 1 < stand.size() && (pick -= stand[k].share) > 0) ++k;
            InstanceState state;
            state.tint_scale = Vec3{1 + hue, 1, 1 - hue} * tone;
            state.nir_scale = tone;
            auto& group = members[stand[k].simple[detail]];
            group.prototype_index = stand[k].simple[detail];
            group.add(Mat4::translation(xyz(p, -.2f)) * Mat4::rotation_z(yaw) * Mat4::scale(stand[k].scale * size), state);
        }
        for (auto& [_, group] : members) proto.sub_instances.push_back(std::move(group));
        back.prototypes.push_back(std::move(proto));
    }
    std::vector<InstanceGroup> groups(variants);
    for (int v = 0; v < variants; ++v) groups[v].prototype_index = first + v;
    auto& last = region.levels.back();
    int n = int(std::ceil(2 * last.half_extent_m / spacing));
    Seed base = seed.child("clumps", detail);
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            Vec2 corner = last.min_xy + Vec2(float(x), float(y)) * spacing;
            Vec2 middle = corner + Vec2(.5f * spacing);
            float d = beyond_tile(middle);
            if (d < std::max(from, kLoneTrees - 110) - spacing || d > to + spacing) continue;
            // A closed canopy hides whatever stands below it.
            float density = std::min(stems(middle), detail == 2 ? 480.f : 330.f);
            if (density <= 0) continue;
            Rng rng(base.child(uint64_t(y) * n + x));
            int groves = int(density * spacing * spacing * 1e-4f / count + rng.uniform());
            for (int i = 0; i < groves; ++i) {
                float jx = rng.uniform(), jy = rng.uniform(), yaw = kTwoPi * rng.uniform(), size = rng.range(.88f, 1.1f);
                uint32_t variant = rng.range_int(0, variants - 1);
                Vec2 p = corner + Vec2{jx, jy} * spacing;
                d = beyond_tile(p);
                if (d < (from > 0 ? from : edge_of_lone_trees(p)) || d >= to || !sheet_at(p)) continue;
                uint8_t code = landcover(p);
                if (code == 4 || code == 5 || code == 14 || obstacles.clearance(p) < std::min(11.f, .55f * radius)) continue;
                float z = elevation(p);
                if (region.water_level_m && z < *region.water_level_m + 1) continue;
                Vec3 up = normal(p);
                Mat4 lean;
                lean.m[8] = clampf(-up.x / up.z, -1.2f, 1.2f);
                lean.m[9] = clampf(-up.y / up.z, -1.2f, 1.2f);
                float tone = 1 + .22f * fbm({p.x * .004f, p.y * .004f, 2.2f}, 3) + .05f * (jx - .5f);
                InstanceState state;
                state.tint_scale = Vec3{tone * (1 + .06f * gradient_noise({p.x * .003f, p.y * .003f, 8.8f})), tone, tone};
                state.nir_scale = tone;
                groups[variant].add(Mat4::translation(xyz(p, z)) * lean * Mat4::rotation_z(yaw) * Mat4::scale(size), state);
            }
        }
    for (auto& g : groups)
        if (g.count()) back.instances.push_back(std::move(g));
}

// The stones, litter and turf of the tile go on past its edge and thin out where they are too small to see.
void Country::cover() {
    if (b.cover.density == 0) return;
    auto& land = b.cover;
    auto fallback = 2 * b.conifers > b.trees ? ground::GroundBiome::MontaneConifer : ground::GroundBiome::Default;
    // The same seed as in the tile, so both sides of the border use the same plants and stones.
    auto palette = ground::GroundPalette::build(t.scene.materials, Seed::from_u64(t.seed).child("ground").child("palette"),
                                                land.biome.value_or(fallback), true);
    if (!t.passes.materials)
        for (auto& proto : palette.prototypes) {
            for (auto& m : proto.meshes) std::fill(m.face_materials.begin(), m.face_materials.end(), mat_id(B::DefaultNeutral));
            for (auto& c : proto.curves) c.material = mat_id(B::DefaultNeutral);
        }
    Vec2 lo = t.min_xy - Vec2(kCoverReach), hi = t.max_xy + Vec2(kCoverReach);
    auto mask = [&](const std::vector<float>& field, Vec2 p, float d) {
        if (field.empty()) return 0.f;
        Vec2 q{(clampf(p.x, t.min_xy.x, t.max_xy.x) - t.min_xy.x) / (t.max_xy.x - t.min_xy.x) * (land.cols - 1),
               (t.max_xy.y - clampf(p.y, t.min_xy.y, t.max_xy.y)) / (t.max_xy.y - t.min_xy.y) * (land.rows - 1)};
        return bilinear(field, land.rows, land.cols, q) * (1 - smoothstep(0, kCoverReach, d));
    };
    auto sample = [&](Vec2 p) {
        ground::GroundSample s;
        float d = beyond_tile(p);
        auto sheet = sheet_at(p);
        if (d <= 0 || !sheet) {
            s.paving_clearance = -100;
            return s;
        }
        s.z = sheet->elevation(p);
        s.normal = sheet->normal(p);
        uint8_t code = landcover(p);
        s.part = code ? code : uint8_t(s.normal.z < std::cos(deg_to_rad(34.f)) ? 2 : 1);
        // Just below zero turns the sampled spot down and still lets the rest of its cell grow.
        uint64_t bits = splitmix64(uint64_t(std::bit_cast<uint32_t>(p.x)) << 32 | std::bit_cast<uint32_t>(p.y));
        if (float(bits >> 40) / 16777216.f > 1 - smoothstep(.15f * kCoverReach, kCoverReach, d)) s.paving_clearance = -.001f;
        s.paving_clearance = std::min(s.paving_clearance, obstacles.clearance(p));
        s.wear = mask(land.wear, p, d);
        s.moisture = mask(land.moisture, p, d);
        s.understory = mask(land.understory, p, d);
        s.gravel = mask(land.gravel, p, d);
        s.burn = mask(land.burn, p, d);
        s.canopy = std::max(mask(land.canopy, p, d), .85f * (1 - std::exp(-stems(p) / 170)));
        if (region.water_level_m) {
            float above = s.z - *region.water_level_m;
            s.water_dist = above * 6;
        }
        if (auto& r = *sheet->paint; !r.albedo_rgbnir.empty()) {
            s.has_albedo_prior = true;
            s.albedo_rgbnir = on_raster(r.albedo_rgbnir, r.albedo_rows, r.albedo_cols, r.min_xy, r.max_xy, p);
        }
        return s;
    };
    Vec2 span = hi - lo, inner = t.max_xy - t.min_xy;
    // Cells as large as in the tile
    size_t budget = size_t(std::min(480'000.0, 160'000.0 * std::max(1.0, double(span.x) * span.y / (double(inner.x) * inner.y))));
    auto population = ground::populate_ground(palette, {.min_xy = lo, .max_xy = hi, .sample = sample, .seed = seed.child("cover"),
                                                        .detail_density = land.density, .max_instances = budget});
    ground::append_ground(std::move(palette), std::move(population), t.scene.backdrop.prototypes, t.scene.backdrop.instances);
}
} // namespace

void build_region(Builder& b) {
    if (b.tile.region) Country(b).build();
}
} // namespace sierra::tile
