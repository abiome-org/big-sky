#pragma once

#include "sierra/world.hpp"
#include "sierra/geom_ops.hpp"
#include "sierra/ground_gen.hpp"
#include "sierra/plugin.hpp"
#include "tile_fields.hpp"

#include <bit>
#include <exception>
#include <span>
#include <tuple>

namespace sierra::tile {
namespace fs = std::filesystem;
using B = BuiltinMaterial;
using json::Value;
using Polygon = std::vector<Vec2>;

inline Vec3 xyz(Vec2 p, float z = 0) {
    return {p.x, p.y, z};
}
inline Vec2 left(Vec2 p) {
    return {-p.y, p.x};
}
inline Vec2 unit(Vec2 p) {
    return p / std::max(1e-7f, length(p));
}
inline float cross2(Vec2 a, Vec2 b) {
    return a.x * b.y - a.y * b.x;
}
inline float positive(float x, const char* field) {
    if (!(x > 0)) throw std::runtime_error(std::string(field) + " must be positive");
    return x;
}

inline Vec3 tint(const Value& v, const char* key, Vec3 fallback = Vec3(1)) {
    if (!v.find(key)) return fallback;
    auto& a = v.items(key);
    if (a.size() != 3) throw std::runtime_error(std::string(key) + " requires RGB multipliers");
    Vec3 scale{a[0].number<float>(), a[1].number<float>(), a[2].number<float>()};
    if (scale.x < 0 || scale.y < 0 || scale.z < 0)
        throw std::runtime_error(std::string(key) + " must be nonnegative");
    return scale;
}

inline Polygon points(const Value::Array& data, std::string_view key) {
    Polygon p;
    for (auto& point : data) {
        auto& pair = point.as<Value::Array>();
        if (pair.size() != 2) throw std::runtime_error("Expected [x, y] point");
        Vec2 v{pair[0].number<float>(), pair[1].number<float>()};
        if (p.empty() || length(v - p.back()) > 1e-4f) p.push_back(v);
    }
    if (p.size() < 2) throw std::runtime_error("Too few points for " + std::string(key));
    return p;
}

inline Polygon points(const Value& object, std::string_view key) {
    return points(object.at(key).as<Value::Array>(), key);
}

// Clip a convex polygon to the nonnegative side of a line or plane.
template <class Point, class Distance> std::vector<Point> clip(const std::vector<Point>& p, Distance distance) {
    std::vector<Point> result;
    if (p.empty()) return result;
    auto a = p.back();
    float da = distance(a);
    for (auto b : p) {
        float db = distance(b);
        if ((da < 0) != (db < 0)) result.push_back(a + (b - a) * (da / (da - db)));
        if (db >= 0) result.push_back(b);
        a = b;
        da = db;
    }
    return result;
}

inline void triangle(Mesh& m, Vec3 a, Vec3 b, Vec3 c, MaterialId material, PartId part) {
    if (length_sq(cross(b - a, c - a)) < 1e-14f) return;
    uint32_t i = m.positions.size();
    m.positions.insert(m.positions.end(), {a, b, c});
    m.indices.insert(m.indices.end(), {i, i + 1, i + 2});
    m.face_materials.push_back(material);
    m.face_parts.push_back(part);
}
inline void quad(Mesh& m, Vec3 a, Vec3 b, Vec3 c, Vec3 d, MaterialId material, PartId part) {
    triangle(m, a, b, c, material, part);
    triangle(m, a, c, d, material, part);
}

// A value per DEM vertex, interpolated over the triangle below a point.
template <class At> float on_triangle(const CompiledTile& t, Vec2 g, At at) {
    int x = std::min(t.cols - 2, int(g.x)), y = std::min(t.rows - 2, int(g.y));
    float u = g.x - x, v = g.y - y;
    size_t i = size_t(y) * t.cols + x;
    float b = at(i + 1), c = at(i + t.cols);
    if (u + v <= 1) {
        float a = at(i);
        return a + u * (b - a) + v * (c - a);
    }
    float d = at(i + t.cols + 1);
    return d + (1 - u) * (c - d) + (1 - v) * (b - d);
}

template <class T> std::vector<T> raster(const fs::path& path, size_t count) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 && sizeof(Vec4) == 16);
    if (fs::file_size(path) != count * sizeof(T))
        throw std::runtime_error("Unexpected raster size for " + path.string());
    std::vector<T> data(count);
    if (!std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(data.data()), count * sizeof(T)))
        throw std::runtime_error("Cannot read " + path.string());
    return data;
}

inline Vec2 grid(const CompiledTile& t, Vec2 p) {
    auto size = t.max_xy - t.min_xy;
    return {clampf((p.x - t.min_xy.x) / size.x, 0, 1) * (t.cols - 1),
            clampf((t.max_xy.y - p.y) / size.y, 0, 1) * (t.rows - 1)};
}

// Bilinear lookup in a grid whose samples lie at integer coordinates.
template <class T> T bilinear(const std::vector<T>& data, int rows, int cols, Vec2 g) {
    g = {clampf(g.x, 0, float(cols - 1)), clampf(g.y, 0, float(rows - 1))};
    int x = int(g.x), y = int(g.y), right = std::min(x + 1, cols - 1);
    auto row = [&](int j) {
        auto d = data.data() + size_t(j) * cols;
        return d[x] * (1 - (g.x - x)) + d[right] * (g.x - x);
    };
    return row(y) * (1 - (g.y - y)) + row(std::min(y + 1, rows - 1)) * (g.y - y);
}

// Contract blocks --------------------------------------------------------------
//
// The read_* functions fill these from tile.json and reject malformed input. Chainages run in metres along the
// horizontal length of the line they belong to, from its first point.

// A raster named by `key`. Its file joins the inputs of the tile.
template <class T> std::vector<T> raster(CompiledTile& t, const Fields& v, std::string_view key, const fs::path& dir, size_t count) {
    auto file = t.inputs.emplace_back(dir / v.text(key));
    try {
        return raster<T>(file, count);
    } catch (const std::exception& e) {
        invalid(v.field(key), std::string("cannot be read: ") + e.what());
    }
}

// Horizontal length of a line, including the way back to its start when it is closed.
inline float run_length(const Polygon& line, bool closed = false) {
    float run = closed ? length(line.front() - line.back()) : 0;
    for (size_t i = 1; i < line.size(); ++i) run += length(line[i] - line[i - 1]);
    return run;
}

// {"s0", "s1", "kind"} entries on a line, in order and apart from each other.
template <class Interval, size_t N>
std::vector<Interval> read_intervals(const Fields& v, std::string_view key, float run,
                                     const std::array<std::string_view, N>& kinds) {
    constexpr float slack = .01f; // for rounding in the file
    std::vector<Interval> out;
    for (auto& item : v.list(key, {"s0", "s1", "kind"})) {
        Interval x;
        x.s0 = item.number("s0", 0);
        x.s1 = item.number("s1", 0);
        x.kind = item.choice<decltype(x.kind)>("kind", kinds);
        if (!(x.s1 > x.s0)) invalid(item.field("s1"), "must lie past s0");
        if (x.s1 > run + slack) invalid(item.field("s1"), "lies past the end of the line at " + std::to_string(run) + " m");
        x.s1 = std::min(x.s1, run);
        if (!out.empty() && x.s0 < out.back().s1 - slack) invalid(item.field("s0"), "lies before the end of the previous entry");
        out.push_back(x);
    }
    return out;
}

enum class HydroKind { Stream, River, Pond, Puddle, Canal, Sea };
inline constexpr std::array<std::string_view, 6> kHydroKinds{"stream", "river", "pond", "puddle", "canal", "sea"};

struct HydroBody {
    uint32_t instance_id = 0;
    uint8_t code = 0; // its value in HydroField::body
    HydroKind kind = HydroKind::Stream;
    float turbidity = .1f; // 0 clear .. 1 opaque
    size_t meta = 0;       // index into CompiledTile::instances
};

// Water as a surface over the DEM. The grid is north-up and edge-inclusive over the tile bounds. Depth is the surface
// minus the ground, so a shoreline is where the two meet.
struct HydroField {
    int rows = 0, cols = 0;
    std::vector<float> surface; // absolute elevation, NaN where dry
    std::vector<Vec2> flow;     // m/s, empty for still water
    std::vector<float> foam;    // 0 .. 1, empty for none
    std::vector<uint8_t> body;  // HydroBody::code of every wet sample
    std::vector<HydroBody> bodies;
    bool empty() const { return surface.empty(); }
};

enum class LinearKind {
    ChainLink, BarbedWire, SplitRail, Picket, PrivacyWood, CorrugatedSheet, ThornBrush, MudWall, BlockWall, StoneWall,
    Gabion, Hesco, TWall, Jersey, Sandbag, GuardRail, Pipe, Hose, GroundCable, Drain
};
inline constexpr std::array<std::string_view, 20> kLinearKinds{
    "chain_link", "barbed_wire", "split_rail", "picket", "privacy_wood", "corrugated_sheet", "thorn_brush",
    "mud_wall", "block_wall", "stone_wall", "gabion", "hesco", "t_wall", "jersey",
    "sandbag", "guard_rail", "pipe", "hose", "ground_cable", "drain"};
enum class GapKind { Gate, Missing, Collapsed };
inline constexpr std::array<std::string_view, 3> kGapKinds{"gate", "missing", "collapsed"};

struct LinearGap {
    float s0 = 0, s1 = 0;
    GapKind kind = GapKind::Gate;
};

struct LinearSpec {
    uint32_t instance_id = 0;
    LinearKind kind = LinearKind::ChainLink;
    Polygon points;    // the first point is not repeated at the end of a closed line
    bool closed = false;
    float height_m = 0; // 0 leaves the height to the kind
    float condition = 1; // 0 derelict .. 1 new
    uint64_t seed = 0;
    AssetParams style;  // numbers, booleans as 0 or 1, and strings, as in the params of a prop
    std::vector<LinearGap> gaps; // in order along the line, without overlaps
    size_t meta = 0;    // index into CompiledTile::instances
};

// Ground roads are shaped by the DEM and coloured by the masks, so no mesh is draped over them.
enum class RoadSurface { Draped, Ground };
inline constexpr std::array<std::string_view, 2> kRoadSurfaces{"draped", "ground"};
enum class SpanKind { Bridge, Culvert, Ford };
inline constexpr std::array<std::string_view, 3> kSpanKinds{"bridge", "culvert", "ford"};

struct RoadSpan {
    float s0 = 0, s1 = 0;
    SpanKind kind = SpanKind::Bridge;
};
struct RoadSpec {
    RoadSurface surface = RoadSurface::Draped;
    std::vector<RoadSpan> spans; // in order along the road, without overlaps
};
// Where roads meet. A single road means a turning head.
struct JunctionSpec {
    Vec2 center;
    std::vector<uint32_t> roads; // instance IDs
    Polygon outline;
};

enum class PoleEquipment { Transformer, Cutout, Meter, Dish, Loudspeaker, CableNest };
inline constexpr std::array<std::string_view, 6> kPoleEquipment{"transformer", "cutout", "meter", "dish", "loudspeaker",
                                                                "cable_nest"};
struct PoleFittings {
    std::vector<PoleEquipment> equipment;
    float lean_deg = 0; // from plumb, toward the arm azimuth
};

enum class LineKind { Hv, Lv, ServiceDrop, Telecom, Guy, StringLight, Clothesline, Rope };
inline constexpr std::array<std::string_view, 8> kLineKinds{"hv",  "lv",           "service_drop", "telecom",
                                                            "guy", "string_light", "clothesline",  "rope"};
struct LineEnd {
    uint32_t pole = 0; // instance ID, or 0 for a line that ends at `point`
    Vec3 point;        // absolute position
};
struct Hang {
    float s = 0; // metres from the first end
    std::string item;
    Vec3 tint{1};
};
struct PowerLine {
    LineKind kind = LineKind::Hv;
    std::array<LineEnd, 2> ends;
    bool crossarms = false; // given as `poles`, so conductors run from crossarm to crossarm
    std::vector<Hang> hangs; // clotheslines only
};

struct PropOptions {
    bool own_ground = false; // keep the ground that the model draws for itself
    float seat_sink_m = 0;   // depth of the bed
    float seat_collar = 0;   // 0 .. 1, soil and litter banked around it
};

// A prop model as built from its module alone, before the tile takes it in.
struct PropDraft {
    fs::path module;
    std::unique_ptr<AssetGeometry> model;
    std::vector<AABB> contact;
    std::vector<std::pair<std::string, std::unique_ptr<AssetGeometry>>> companions; // by their keys in `props`
    std::exception_ptr error;
};

struct Builder {
    struct Pole {
        Vec3 top, arm;
        float height;
        int cables;
        PoleFittings fittings{};
    };
    struct PlantMaterials {
        MaterialId wood{}, leaf{}, dry{}, core{};
    };
    struct Crown {
        AssetGeometry* asset = nullptr;
        float radius = 0;
        PlantMaterials materials;
    };
    struct Conductor {
        Vec3 a, b;
        float sag;
        Vec3 displacement(Vec3 p) const {
            Vec2 axis{b.x - a.x, b.y - a.y};
            float t = saturate(dot(Vec2{p.x - a.x, p.y - a.y}, axis) / std::max(1e-6f, dot(axis, axis)));
            Vec3 q = lerp(a, b, t);
            q.z -= 4 * sag * t * (1 - t);
            return q - p;
        }
    };
    // Level ground under a prop: an oriented rectangle, or a disc when half is zero.
    struct Pad {
        Vec2 center, axis, half;
        float radius, z;
        float outside(Vec2 p) const {
            Vec2 d = p - center, q{std::abs(dot(d, axis)) - half.x, std::abs(dot(d, left(axis))) - half.y};
            return length(Vec2{std::max(0.f, q.x), std::max(0.f, q.y)}) - radius;
        }
        float reach() const { return length(half) + radius; }
    };
    // One road as the ground cover sees it. The verge is the width of its draped shoulder.
    struct Lane {
        uint32_t id;
        float half, verge, lift;
        bool unpaved, stony, tracks;
    };
    // The optional "ground" block. Masks run north-up over the tile bounds, and absent ones are empty.
    struct Ground {
        std::optional<ground::GroundBiome> biome;
        float density = 1;
        int rows = 0, cols = 0;
        std::vector<float> wear, gravel, canopy, burn;
        std::vector<float> moisture, understory, refuse; // wetness, shrub and sapling cover, and rubbish
    };
    // Distances in metres and tree cover, on the same grid as `paving`.
    struct Surroundings {
        std::vector<float> hard;  // to buildings, slabs, structures and paved roads
        std::vector<float> road;  // to the nearest carriageway edge
        std::vector<int> lane;    // index of that road, or -1
        std::vector<float> water; // to the nearest waterline
        std::vector<Vec2> flow;   // direction of that waterway, in survey order
        std::vector<float> canopy;
    };
    CompiledTile& tile;
    const KnowledgeLibrary& knowledge;
    std::unordered_map<std::string, MaterialId> materials;
    std::unordered_map<std::string, AssetGeometry*> pole_models;
    std::map<std::string, AssetGeometry*> props; // by module, seed, parameters, environment and part scheme
    std::map<std::string, PropDraft> drafts{};   // models that no prop has asked for yet, by the same keys
    std::vector<Pad> pads{};
    std::unordered_map<std::string, Crown> crowns;
    std::unordered_map<uint32_t, Pole> poles;
    std::vector<Conductor> conductors;
    std::unordered_map<std::string, size_t> furniture;
    std::vector<float> paving; // distance to every road, walk, pad and channel, where no trunk can stand
    float cell = .25f;
    int rows = 0, cols = 0;
    Ground cover{};
    Surroundings near{};
    std::vector<Lane> lanes{};
    std::map<std::pair<const AssetGeometry*, int>, std::vector<AABB>> footprints{}; // by model and height of grade
    std::unordered_map<const AssetGeometry*, std::vector<AABB>> contacts{}; // where each prop model rests on the ground
    int trees = 0, conifers = 0, structures = 0;
    HydroField hydro{};
    std::vector<LinearSpec> linears{};
    std::vector<JunctionSpec> junctions{};
    // By instance ID, with an entry for every element of the matching array in tile.json.
    std::unordered_map<uint32_t, RoadSpec> road_specs{};
    std::unordered_map<uint32_t, PoleFittings> pole_fittings{};
    std::unordered_map<uint32_t, PowerLine> line_specs{};
    std::unordered_map<uint32_t, PropOptions> prop_options{};

    MaterialId material(const std::string& name, B fallback) const {
        if (!tile.passes.materials) return mat_id(B::DefaultNeutral);
        auto it = materials.find(name);
        return it == materials.end() ? mat_id(fallback) : it->second;
    }
    MaterialId tinted(MaterialId id, const Value& v, const char* key, uint32_t instance,
                      Vec3 fallback = Vec3(1), float nir_scale = 1) const;
    AssetGeometry& asset(const std::string& name) {
        auto& a = *tile.prototypes.emplace_back(std::make_unique<AssetGeometry>());
        a.asset_name = name;
        return a;
    }
    void building(const Value& b, InstanceMeta& meta);
    void plant(const Value& v, InstanceMeta& meta);
    void pole(const Value& v, InstanceMeta& meta);
    void power_line(const Value& v, InstanceMeta& meta);
};

// Ground cover looks no further than this from a feature.
inline constexpr float kBand = 5;

// Visit the ground cells in and around a box. The grid is finer than the DEM.
template <class Visit> void around(const Builder& b, Vec2 lo, Vec2 hi, float band, Visit visit) {
    auto corner = b.tile.min_xy;
    auto sw = (lo - corner - Vec2(band)) / b.cell, ne = (hi - corner + Vec2(band)) / b.cell;
    for (int y = std::max(0, int(sw.y)); y <= std::min(b.rows - 1, int(ne.y)); ++y)
        for (int x = std::max(0, int(sw.x)); x <= std::min(b.cols - 1, int(ne.x)); ++x)
            visit(size_t(y) * b.cols + x, corner + Vec2{x + .5f, y + .5f} * b.cell);
}

template <class Distance>
void reserve(const Builder& b, std::vector<float>& grid, Vec2 lo, Vec2 hi, Distance distance) {
    if (grid.empty()) return;
    around(b, lo, hi, kBand, [&](size_t i, Vec2 p) { grid[i] = std::min(grid[i], distance(p)); });
}

// One segment of a ribbon. Interior ends are round so that bends stay closed,
// and the ends of the whole line are square like the draped mesh.
struct Strip {
    Vec2 a, b;
    float half;
    bool first = false, last = false;

    float distance(Vec2 p) const {
        float run = length(b - a);
        Vec2 axis = unit(b - a), q{dot(p - a, axis), cross2(axis, p - a)};
        float side = std::abs(q.y) - half, past = -INFINITY;
        if (first) past = -q.x;
        if (last) past = std::max(past, q.x - run);
        if (past > 0) return length(Vec2{past, std::max(0.f, side)});
        return std::max(past, length(Vec2{q.x - clampf(q.x, 0, run), q.y}) - half);
    }
    Vec2 lo() const { return Vec2{std::min(a.x, b.x), std::min(a.y, b.y)} - Vec2(half); }
    Vec2 hi() const { return Vec2{std::max(a.x, b.x), std::max(a.y, b.y)} + Vec2(half); }
};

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

// tile_terrain.cpp
void terrain(Builder& builder, const Value& root, const fs::path& dir);
size_t patch(CompiledTile& t, std::string name);
std::shared_ptr<const TerrainRaster> paving_color(const TerrainRaster& source);

// tile_props.cpp
void read_props(Builder& b, const Value& root);
Vec2 prop_position(const Value& v);
// Build the models of these props side by side, ahead of prop_model.
void draft_models(Builder& builder, std::span<const Value> props);
AssetGeometry& prop_model(Builder& builder, const Value& v);
void grade_pads(Builder& builder, const Value& root);
void reserve_model(Builder& b, const AssetGeometry& model, const Mat4& frame, float grade);
void reserve_building(Builder& b, const Value& building);
// Boxes around the parts of a model that meet the ground.
std::vector<AABB> contact_boxes(const AssetGeometry& model);
void shade(Builder& b, Vec2 center, float radius, bool conifer);
bool conifer_name(std::string_view name);
void place_prop(Builder& builder, const Value& v, InstanceMeta& meta);

// tile_roads.cpp
void read_roads(Builder& b, const Value& root);
RoadNetwork road_network(const Value& root);
Polygon centerline(const Polygon& p, float width);
// Extend both ends of a line that leaves the tile, so that its caps lie past the clipping plane.
void extend_ends(const CompiledTile& t, Polygon& line, float width);
float drape(const CompiledTile& t, Mesh& m, const Polygon& strip, float offset, MaterialId material, PartId part,
            Vec2 axis_a = {}, Vec2 axis_b = {}, float half_w = 0);
void reserve_strip(const Builder& b, std::vector<float>& grid, const Strip& strip);
void build_road(Builder& builder, const Value& v, InstanceMeta& meta, RoadNetwork& roads);
void build_junctions(Builder& b);

// tile_water.cpp
void read_hydro(Builder& b, const Value& root, const fs::path& dir);
void build_waterway(Builder& builder, const Value& v, InstanceMeta& meta, std::vector<float>& cuts);
void build_hydro(Builder& b);

// tile_ground.cpp
void read_ground(Builder& b, const Value& root, const fs::path& dir);
void lay_ground(Builder& b, const Value& root, const std::vector<float>& cuts);

// tile_region.cpp
void read_region(Builder& b, const Value& root, const fs::path& dir);
void build_region(Builder& b);

// tile_linears.cpp
void read_linears(Builder& b, const Value& root);
void build_linears(Builder& b);

// utilities.cpp
void read_utilities(Builder& b, const Value& root);
} // namespace sierra::tile
