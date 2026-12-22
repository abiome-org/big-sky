#include "world_internal.hpp"

#include <algorithm>
#include <unordered_map>
#include <utility>

namespace sierra::tile {
namespace {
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
} // namespace

void build_waterway(Builder& builder, const Value& v, InstanceMeta& meta, std::vector<float>& cuts) {
    auto& t = builder.tile;
    auto& near = builder.near;
    float width = positive(v.get("width_m", 3.f), "width_m"), half = width / 2;
    float depth = positive(v.get("depth_m", .6f), "depth_m");
    auto line = points(v, "points_xy");
    extend_ends(t, line, width);
    auto path = centerline(line, width);
    auto& asset = builder.asset(meta.kind);
    auto& m = asset.meshes.emplace_back();
    auto surface = builder.material("shallow_water", B::ShallowWater);
    constexpr float margin = .48f; // no trunk stands this close to the water
    auto side = [&](size_t i) { return left(unit(path[std::min(i + 1, path.size() - 1)] - path[i ? i - 1 : i])); };
    for (size_t i = 1; i < path.size(); ++i) {
        auto a = path[i - 1], b = path[i], sa = side(i - 1), sb = side(i);
        Strip bed{a, b, half, i == 1, i + 1 == path.size()};
        reserve_strip(builder, builder.paving, {a, b, half + margin});
        if (!near.water.empty())
            around(builder, bed.lo(), bed.hi(), kBand, [&](size_t k, Vec2 p) {
                float d = bed.distance(p);
                if (d >= near.water[k]) return;
                near.water[k] = d;
                near.flow[k] = unit(bed.b - bed.a);
            });
        channel(t, a, b, half, depth, cuts);
        meta.area_m2 += drape(t, m, {a - sa * half, b - sb * half, b + sb * half, a + sa * half},
                              -std::min(.15f, .25f * depth), surface, 4);
    }
    t.scene.assets.push_back({&asset, {}, {.instance_id = meta.instance_id}});
}

void read_hydro(Builder& b, const Value& root, const fs::path& dir) {
    Fields tile(root, "");
    if (!tile.has("hydro")) return;
    auto v = tile.child("hydro", {"rows", "cols", "surface_f32", "flow_xy_f32", "foam_f32", "body_u8", "bodies"});
    auto& h = b.hydro;
    std::tie(h.rows, h.cols) = v.grid();
    std::array<bool, 256> known{};
    for (auto& item : v.list("bodies", {"instance_id", "code", "kind", "turbidity"})) {
        HydroBody body{.instance_id = item.instance_id(), .code = uint8_t(item.number<int>("code", 1, 255)),
                       .kind = item.choice<HydroKind>("kind", kHydroKinds)};
        body.turbidity = item.number_or("turbidity", body.turbidity, 0, 1);
        if (std::exchange(known[body.code], true)) invalid(item.field("code"), "repeats " + std::to_string(body.code));
        h.bodies.push_back(body);
    }
    if (h.bodies.empty()) invalid(v.field("bodies"), "must describe at least one body of water");

    size_t count = size_t(h.rows) * h.cols;
    h.surface = raster<float>(b.tile, v, "surface_f32", dir, count);
    h.body = raster<uint8_t>(b.tile, v, "body_u8", dir, count);
    for (size_t i = 0; i < count; ++i) {
        if (std::isinf(h.surface[i])) invalid(v.field("surface_f32"), "must be finite, or NaN where dry");
        if (!std::isnan(h.surface[i]) && !known[h.body[i]])
            invalid(v.field("body_u8"), "holds code " + std::to_string(h.body[i]) + " under water, which no body has");
    }
    if (v.has("flow_xy_f32")) {
        h.flow = raster<Vec2>(b.tile, v, "flow_xy_f32", dir, count);
        for (Vec2 flow : h.flow)
            if (!std::isfinite(flow.x + flow.y)) invalid(v.field("flow_xy_f32"), "must be finite");
    }
    if (v.has("foam_f32")) {
        h.foam = raster<float>(b.tile, v, "foam_f32", dir, count);
        for (float foam : h.foam)
            if (!(foam >= 0 && foam <= 1)) invalid(v.field("foam_f32"), "must lie between 0 and 1");
    }
}

namespace {
// The water surface on the finer of its own grid and the DEM's, continued a few samples under the banks so that the
// sheet and the ground cross where the depth is zero.
struct Sheet {
    int rows = 0, cols = 0;
    std::vector<float> level; // NaN far from water
    std::vector<float> depth; // over the ground, negative under the banks
    std::vector<Vec2> slope, flow;
    std::vector<float> foam;
    std::vector<uint8_t> body;
};

// A piece of shoreline, with what the water does there.
struct Shore {
    Vec2 a, b;
    float level;
    Vec2 flow;
    HydroKind kind;
    float distance(Vec2 p) const {
        Vec2 axis = b - a;
        float along = saturate(dot(p - a, axis) / std::max(1e-10f, dot(axis, axis)));
        return length(p - a - axis * along);
    }
};

Vec2 node(const CompiledTile& t, int rows, int cols, int x, int y) {
    return {lerpf(t.min_xy.x, t.max_xy.x, float(x) / (cols - 1)), lerpf(t.max_xy.y, t.min_xy.y, float(y) / (rows - 1))};
}

float ground_at(const CompiledTile& t, Vec2 p) {
    return on_triangle(t, grid(t, p), [&](size_t i) { return t.scene.terrain.positions[i].z; });
}

// Give every dry sample within a few steps of the water the mean of its known neighbours. A dry sample whose ground
// lies below that level belongs to land that the water does not reach, so there the sheet has to dive under it. The
// first step may stay a hand's depth above the ground, because a mask of whole samples ends short of the true contour.
// Returns the slope of the water, which knows nothing of that dive.
std::vector<Vec2> extend(const CompiledTile& t, HydroField& h) {
    constexpr int kSteps = 4;
    constexpr float kOverrun = .1f, kBuried = .06f;
    std::vector<uint8_t> known(h.surface.size());
    for (size_t i = 0; i < known.size(); ++i) known[i] = !std::isnan(h.surface[i]);
    Vec2 span = t.max_xy - t.min_xy;
    std::vector<Vec2> slope(known.size());
    for (int y = 0; y < h.rows; ++y)
        for (int x = 0; x < h.cols; ++x) {
            size_t i = size_t(y) * h.cols + x;
            if (!known[i]) continue;
            auto along = [&](int at, int last, size_t stride, float step) {
                size_t lo = at > 0 && known[i - stride] ? i - stride : i, hi = at < last && known[i + stride] ? i + stride : i;
                return hi == lo ? 0 : (h.surface[hi] - h.surface[lo]) / (step * float((hi - lo) / stride));
            };
            slope[i] = {along(x, h.cols - 1, 1, span.x / (h.cols - 1)), -along(y, h.rows - 1, h.cols, span.y / (h.rows - 1))};
        }
    struct Sample {
        size_t i;
        float level;
        Vec2 slope, flow;
        uint8_t body;
    };
    for (int step = 0; step < kSteps; ++step) {
        std::vector<Sample> ring;
        for (int y = 0; y < h.rows; ++y)
            for (int x = 0; x < h.cols; ++x) {
                size_t i = size_t(y) * h.cols + x;
                if (known[i]) continue;
                Sample q{.i = i, .level = 0, .slope = {}, .flow = {}, .body = 0};
                float weight = 0, nearest = 0;
                for (int v = std::max(0, y - 1); v <= std::min(h.rows - 1, y + 1); ++v)
                    for (int u = std::max(0, x - 1); u <= std::min(h.cols - 1, x + 1); ++u) {
                        size_t j = size_t(v) * h.cols + u;
                        if (!known[j]) continue;
                        float w = u == x || v == y ? 1 : .5f;
                        weight += w;
                        q.level += w * h.surface[j];
                        q.slope += slope[j] * w;
                        if (!h.flow.empty()) q.flow += h.flow[j] * w;
                        if (w > nearest) nearest = w, q.body = h.body[j];
                    }
                if (weight == 0) continue;
                q.level /= weight;
                q.slope = q.slope / weight;
                q.flow = q.flow / weight;
                float z = ground_at(t, node(t, h.rows, h.cols, x, y));
                if (q.level > z + (step ? 0 : kOverrun)) q.level = z - kBuried;
                ring.push_back(q);
            }
        for (auto& q : ring) {
            known[q.i] = 1;
            h.surface[q.i] = q.level;
            slope[q.i] = q.slope;
            if (!h.flow.empty()) h.flow[q.i] = q.flow;
            h.body[q.i] = q.body;
        }
    }
    return slope;
}

Sheet make_sheet(const CompiledTile& t, const HydroField& h, const std::vector<Vec2>& slope) {
    Sheet s;
    s.rows = std::max(h.rows, t.rows);
    s.cols = std::max(h.cols, t.cols);
    size_t count = size_t(s.rows) * s.cols;
    s.level.resize(count);
    s.depth.resize(count);
    s.slope.resize(count);
    s.flow.resize(count);
    s.foam.resize(count);
    s.body.resize(count);
    for (int y = 0; y < s.rows; ++y)
        for (int x = 0; x < s.cols; ++x) {
            size_t i = size_t(y) * s.cols + x;
            Vec2 g{float(x) * (h.cols - 1) / (s.cols - 1), float(y) * (h.rows - 1) / (s.rows - 1)};
            size_t nearest = size_t(std::lround(g.y)) * h.cols + size_t(std::lround(g.x));
            s.level[i] = s.rows == h.rows && s.cols == h.cols ? h.surface[nearest] : bilinear(h.surface, h.rows, h.cols, g);
            s.body[i] = h.body[nearest];
            if (std::isnan(s.level[i])) continue;
            s.depth[i] = s.level[i] - ground_at(t, node(t, s.rows, s.cols, x, y));
            s.slope[i] = bilinear(slope, h.rows, h.cols, g);
            if (!h.flow.empty()) s.flow[i] = bilinear(h.flow, h.rows, h.cols, g);
            if (!h.foam.empty()) s.foam[i] = bilinear(h.foam, h.rows, h.cols, g);
        }
    return s;
}

// What a metre of each kind of water does to light. Dissolved matter and silt absorb blue the most, and silt returns
// some of the rest. Neither lifts the near infrared, which water itself takes up within a few decimetres.
PhysicalMaterial water_material(const MaterialLibrary& lib, const HydroBody& body) {
    struct Look {
        Vec3 absorption, silt; // per metre in clear water, and the colour of what clouds it
        float ripple;
    };
    auto look = [&]() -> Look {
        switch (body.kind) {
        case HydroKind::Stream: return {{.60f, .27f, .34f}, {.150f, .122f, .078f}, .085f};
        case HydroKind::River: return {{.66f, .33f, .47f}, {.138f, .124f, .076f}, .085f};
        case HydroKind::Pond: return {{.78f, .42f, .74f}, {.082f, .092f, .046f}, .055f};
        case HydroKind::Puddle: return {{.70f, .55f, .75f}, {.168f, .128f, .078f}, .030f};
        case HydroKind::Canal: return {{.74f, .43f, .62f}, {.104f, .108f, .068f}, .060f};
        case HydroKind::Sea: return {{.50f, .115f, .085f}, {.085f, .122f, .108f}, .150f};
        }
        throw std::logic_error("Unknown kind of water");
    }();
    float t = body.turbidity;
    Vec3 absorption = look.absorption + Vec3{.35f, .55f, 1.3f} * t + Vec3{1.6f, 2.4f, 4.8f} * (t * t);
    auto mat = lib.get(mat_id(B::ShallowWater));
    mat.name = "hydro/" + std::to_string(body.instance_id);
    mat.transmittance = Spectrum12::from_rgb_and_nir(
        {std::exp(-absorption.x), std::exp(-absorption.y), std::exp(-absorption.z)}, .0136f);
    mat.micro_detail = MicroDetailType::WaterFlow;
    mat.reflectance = Spectrum12::from_rgb_and_nir(look.silt * lerpf(.4f, 1, smoothstep(0, .45f, t)), body.kind == HydroKind::Sea ? .001f : .030f);
    mat.subsurface = .06f + 14 * t * t;
    mat.bump_strength = look.ripple;
    if (body.kind == HydroKind::Sea) mat.roughness_variation = .025f;
    mat.bump_scale = body.kind == HydroKind::Sea ? 2.6f : 8;
    return mat;
}

struct Corner {
    Vec3 p;
    Vec2 slope, flow;
    float depth, foam;
    Corner operator+(const Corner& o) const { return {p + o.p, slope + o.slope, flow + o.flow, depth + o.depth, foam + o.foam}; }
    Corner operator-(const Corner& o) const { return {p - o.p, slope - o.slope, flow - o.flow, depth - o.depth, foam - o.foam}; }
    Corner operator*(float s) const { return {p * s, slope * s, flow * s, depth * s, foam * s}; }
};

// Mesh the water of one body down to just below the shoreline, and collect that line.
Mesh mesh_body(const CompiledTile& t, const Sheet& s, const HydroBody& body, float& area, std::vector<Shore>& shores) {
    constexpr float kBuried = .02f; // covers the rounding between two grids
    Mesh m;
    std::unordered_map<uint32_t, uint32_t> shared;
    auto corner = [&](int x, int y) -> Corner {
        size_t i = size_t(y) * s.cols + x;
        return {xyz(node(t, s.rows, s.cols, x, y), s.level[i]), s.slope[i], s.flow[i], s.depth[i], s.foam[i]};
    };
    auto vertex = [&](const Corner& c) {
        float speed = length(c.flow);
        m.positions.push_back(c.p);
        m.normals.push_back(normalize(Vec3{-c.slope.x, -c.slope.y, 1}));
        m.tangents.push_back(speed > 1e-4f ? xyz(c.flow / speed) : Vec3{1, 0, 0});
        m.uvs.push_back(c.flow);
        m.attrs.push_back({.height_above_ground = std::max(0.f, c.depth), .moisture = 1, .wear = saturate(c.foam)});
        return uint32_t(m.positions.size() - 1);
    };
    auto face = [&](std::array<std::pair<int, int>, 3> at) {
        std::array<Corner, 3> c;
        int wet = 0, whole = 0;
        for (int k = 0; k < 3; ++k) {
            c[k] = corner(at[k].first, at[k].second);
            if (std::isnan(c[k].p.z)) return;
            wet += c[k].depth > 0;
            whole += c[k].depth >= -kBuried;
        }
        if (!wet) return;
        auto flat_area = [](const std::vector<Corner>& p) {
            float sum = 0;
            for (size_t k = 2; k < p.size(); ++k)
                sum += cross2({p[k - 1].p.x - p[0].p.x, p[k - 1].p.y - p[0].p.y}, {p[k].p.x - p[0].p.x, p[k].p.y - p[0].p.y});
            return .5f * std::abs(sum);
        };
        std::vector<Corner> poly(c.begin(), c.end());
        if (wet < 3) {
            // The two points where the outline changes sign are the shoreline of this triangle.
            std::vector<Corner> ends;
            for (int k = 0; k < 3; ++k) {
                auto &a = c[k], &b = c[(k + 1) % 3];
                if ((a.depth > 0) != (b.depth > 0)) ends.push_back(a + (b - a) * (a.depth / (a.depth - b.depth)));
            }
            auto &a = ends[0], &b = ends[1];
            shores.push_back({{a.p.x, a.p.y}, {b.p.x, b.p.y}, .5f * (a.p.z + b.p.z), (a.flow + b.flow) * .5f, body.kind});
            area += flat_area(clip(poly, [](const Corner& q) { return q.depth; }));
        } else area += flat_area(poly);
        std::vector<uint32_t> index;
        if (whole == 3) {
            for (int k = 0; k < 3; ++k) {
                auto [it, fresh] = shared.try_emplace(uint32_t(at[k].second) * s.cols + at[k].first);
                if (fresh) it->second = vertex(c[k]);
                index.push_back(it->second);
            }
        } else
            for (auto& q : clip(poly, [&](const Corner& q) { return q.depth + kBuried; })) index.push_back(vertex(q));
        for (size_t k = 2; k < index.size(); ++k) {
            Vec3 a = m.positions[index[0]], b = m.positions[index[k - 1]], d = m.positions[index[k]];
            if (length_sq(cross(b - a, d - a)) > 1e-14f) m.indices.insert(m.indices.end(), {index[0], index[k - 1], index[k]});
        }
    };
    for (int y = 0; y + 1 < s.rows; ++y)
        for (int x = 0; x + 1 < s.cols; ++x) {
            // A square goes to the body with the most of its corners, so neighbours meet without a gap or an overlap.
            std::array<uint8_t, 4> code;
            for (int k = 0; k < 4; ++k) code[k] = s.body[size_t(y + k / 2) * s.cols + x + k % 2];
            uint8_t owner = *std::max_element(code.begin(), code.end(), [&](uint8_t a, uint8_t b) {
                auto share = [&](uint8_t c) { return std::pair(c ? std::count(code.begin(), code.end(), c) : 0, c); };
                return share(a) < share(b);
            });
            if (owner != body.code) continue;
            face({{{x, y}, {x, y + 1}, {x + 1, y}}}); // split like the DEM
            face({{{x + 1, y}, {x, y + 1}, {x + 1, y + 1}}});
        }
    return m;
}

// Visit the nodes of a north-up, edge-inclusive grid within `band` of a piece of shoreline.
template <class Visit> void near_shore(const Shore& shore, Vec2 lo, Vec2 hi, int rows, int cols, float band, Visit visit) {
    Vec2 step{(hi.x - lo.x) / (cols - 1), (hi.y - lo.y) / (rows - 1)};
    int x0 = std::max(0, int((std::min(shore.a.x, shore.b.x) - band - lo.x) / step.x));
    int x1 = std::min(cols - 1, int((std::max(shore.a.x, shore.b.x) + band - lo.x) / step.x) + 1);
    int y0 = std::max(0, int((hi.y - std::max(shore.a.y, shore.b.y) - band) / step.y));
    int y1 = std::min(rows - 1, int((hi.y - std::min(shore.a.y, shore.b.y) + band) / step.y) + 1);
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            float d = shore.distance({lo.x + x * step.x, hi.y - y * step.y});
            if (d < band) visit(size_t(y) * cols + x, d);
        }
}

// Water drawn up by the pores of a bank keeps a strip along it wet. The strip narrows where the bank is steep.
void wet_banks(CompiledTile& t, const Sheet& s, const std::vector<Shore>& shores) {
    constexpr float kReach = 2.4f, kSoaked = .6f; // pores full, but without a film that a bed under water cannot show
    auto& shared = t.scene.terrain.terrain_raster;
    auto r = shared ? std::make_shared<TerrainRaster>(*shared) : std::make_shared<TerrainRaster>();
    if (!shared) {
        r->min_xy = t.min_xy;
        r->max_xy = t.max_xy;
    }
    int rows = std::max(s.rows, r->moisture_rows), cols = std::max(s.cols, r->moisture_cols);
    size_t count = size_t(rows) * cols;
    std::vector<float> distance(count, kReach), level(count), reach(count, 1);
    for (auto& shore : shores)
        near_shore(shore, r->min_xy, r->max_xy, rows, cols, kReach, [&](size_t i, float d) {
            if (d >= distance[i]) return;
            distance[i] = d;
            level[i] = shore.level;
            reach[i] = shore.kind == HydroKind::Sea ? 2 : shore.kind == HydroKind::Puddle ? .5f : 1;
        });
    std::vector<float> moisture(count);
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            size_t i = size_t(y) * cols + x;
            float u = float(x) / (cols - 1), v = float(y) / (rows - 1);
            Vec2 p{lerpf(r->min_xy.x, r->max_xy.x, u), lerpf(r->max_xy.y, r->min_xy.y, v)};
            float& wet = moisture[i];
            if (!r->moisture.empty())
                wet = bilinear(r->moisture, r->moisture_rows, r->moisture_cols, {u * (r->moisture_cols - 1), v * (r->moisture_rows - 1)});
            if (p.x < t.min_xy.x || p.x > t.max_xy.x || p.y < t.min_xy.y || p.y > t.max_xy.y) continue;
            Vec2 g = grid(t, p);
            g = {g.x / (t.cols - 1) * (s.cols - 1), g.y / (t.rows - 1) * (s.rows - 1)};
            size_t nearest = size_t(std::lround(g.y)) * s.cols + size_t(std::lround(g.x));
            if (!std::isnan(s.level[nearest]) && bilinear(s.depth, s.rows, s.cols, g) > 0) {
                wet = distance[i] < .1f ? 1 : kSoaked;
                continue;
            }
            if (distance[i] >= kReach) continue;
            float rise = std::max(0.f, ground_at(t, p) - level[i]);
            wet = std::max(wet, (1 - smoothstep(.12f, 1.15f, distance[i] / reach[i])) * (1 - smoothstep(.05f, .42f, rise)));
        }
    r->moisture = std::move(moisture);
    r->moisture_rows = rows;
    r->moisture_cols = cols;
    shared = std::move(r);
}

// Tell the ground cover where the water is, signed and in the same terms as for a waterway.
void reserve_water(Builder& b, const Sheet& s, const std::vector<Shore>& shores) {
    auto& t = b.tile;
    auto& near = b.near;
    constexpr float margin = .48f; // no trunk stands this close to the water
    std::vector<float> distance(near.water.size(), kBand);
    std::vector<Vec2> flow(near.water.size());
    for (auto& shore : shores) {
        // Still water has no direction of its own, so its cobbles follow the bank.
        Vec2 along = unit(length(shore.flow) > .01f ? shore.flow : shore.b - shore.a);
        Vec2 lo{std::min(shore.a.x, shore.b.x), std::min(shore.a.y, shore.b.y)}, hi{std::max(shore.a.x, shore.b.x), std::max(shore.a.y, shore.b.y)};
        around(b, lo, hi, kBand, [&](size_t k, Vec2 p) {
            float d = shore.distance(p);
            if (d >= distance[k]) return;
            distance[k] = d;
            flow[k] = along;
        });
    }
    around(b, t.min_xy, t.max_xy, 0, [&](size_t k, Vec2 p) {
        Vec2 g = grid(t, p);
        g = {g.x / (t.cols - 1) * (s.cols - 1), g.y / (t.rows - 1) * (s.rows - 1)};
        size_t nearest = size_t(std::lround(g.y)) * s.cols + size_t(std::lround(g.x));
        bool wet = s.body[nearest] && bilinear(s.depth, s.rows, s.cols, g) > 0;
        float d = wet ? -distance[k] : distance[k];
        b.paving[k] = std::min(b.paving[k], d - margin);
        if (d >= near.water[k]) return;
        near.water[k] = d;
        if (dot(flow[k], flow[k]) > 0) near.flow[k] = flow[k];
    });
}

// Currents carry off what they can move and leave the rest, so riffles are paved with cobbles while sand and silt
// settle in the pools. The stones share the species of those on the bank.
void lay_bed(Builder& b, const Sheet& s) {
    auto& t = b.tile;
    std::array<const HydroBody*, 256> bodies{};
    bool any = false;
    for (auto& body : b.hydro.bodies)
        if (body.kind == HydroKind::Stream || body.kind == HydroKind::River) bodies[body.code] = &body, any = true;
    if (!any || b.cover.density == 0) return;
    using namespace ground;
    auto seed = Seed::from_u64(t.seed).child("bed");
    auto palette = GroundPalette::build(t.scene.materials, seed.child("palette"),
                                        b.cover.biome.value_or(GroundBiome::RiparianValley), false);
    if (!t.passes.materials)
        for (auto& proto : palette.prototypes)
            for (auto& m : proto.meshes) std::fill(m.face_materials.begin(), m.face_materials.end(), mat_id(B::DefaultNeutral));
    auto& info = palette.info(GroundFamily::RiverCobble);
    auto raster = t.scene.terrain.terrain_raster.get();
    GroundPopulation stones;
    stones.groups.resize(palette.prototypes.size());
    for (size_t i = 0; i < stones.groups.size(); ++i) stones.groups[i].prototype_index = uint32_t(i);

    constexpr float cell = .5f;
    constexpr size_t budget = 60'000;
    Vec2 span = t.max_xy - t.min_xy;
    int cols = int(std::ceil(span.x / cell)), rows = int(std::ceil(span.y / cell));
    struct Bed {
        Vec2 p, flow;
        float cover, shear;
        uint64_t id;
    };
    std::vector<Bed> beds;
    double expected = 0;
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            Vec2 p = t.min_xy + Vec2{x + .5f, y + .5f} * cell;
            if (p.x > t.max_xy.x || p.y > t.max_xy.y) continue;
            Vec2 g{(p.x - t.min_xy.x) / span.x * (s.cols - 1), (t.max_xy.y - p.y) / span.y * (s.rows - 1)};
            size_t i = size_t(std::lround(g.y)) * s.cols + size_t(std::lround(g.x));
            auto body = bodies[s.body[i]];
            if (!body || std::isnan(s.level[i]) || s.depth[i] <= 0) continue;
            // Nobody sees a stone through more than about four optical depths.
            if (s.depth[i] * (.8f + 14 * body->turbidity * body->turbidity) > 4) continue;
            if (raster && !raster->landcover.empty()) {
                float u = (p.x - raster->min_xy.x) / (raster->max_xy.x - raster->min_xy.x);
                float v = (raster->max_xy.y - p.y) / (raster->max_xy.y - raster->min_xy.y);
                int code = raster->landcover[size_t(std::lround(saturate(v) * (raster->landcover_rows - 1))) * raster->landcover_cols +
                                             size_t(std::lround(saturate(u) * (raster->landcover_cols - 1)))];
                if (code > 3) continue; // a lined channel
            }
            // Shear on the bed at a given mean speed falls with the cube root of the depth.
            float speed = length(s.flow[i]);
            float shear = b.hydro.flow.empty() ? .5f : speed / std::pow(std::max(.05f, s.depth[i]), 1.f / 6);
            float patch = gradient_noise({p.x * .37f, p.y * .37f, 4.1f}) + .6f * gradient_noise({p.x * 1.1f, p.y * 1.1f, 8.3f});
            float cover = (.35f + 4.6f * smoothstep(.12f, .85f, shear)) * clampf(1 + 1.5f * patch, .1f, 2);
            beds.push_back({p, unit(s.flow[i]), cover, shear, uint64_t(y) * cols + x});
            expected += cover;
        }
    float footprint = kPi * info.radius * info.radius;
    expected *= cell * cell / footprint;
    float keep = b.cover.density * float(std::min(1., double(budget) / std::max(1., expected * b.cover.density)));
    for (auto& bed : beds) {
        Rng rng(seed.child("cell", bed.id));
        int count = int(keep * bed.cover * cell * cell / footprint + rng.uniform());
        for (int k = 0; k < count; ++k) {
            float dx = rng.uniform() - .5f, dy = rng.uniform() - .5f, turn = rng.range(-.7f, .7f);
            float scale = rng.range(.6f, 1.25f), rise = rng.range(.8f, 1.15f), shade = rng.normal(0, .09f);
            uint32_t variant = uint32_t(rng.range_int(0, int(info.count) - 1));
            Vec2 p = bed.p + Vec2{dx, dy} * cell;
            if (p.x < t.min_xy.x || p.y < t.min_xy.y || p.x > t.max_xy.x || p.y > t.max_xy.y) continue;
            constexpr float e = .3f;
            Vec3 n = normalize(Vec3{ground_at(t, {p.x - e, p.y}) - ground_at(t, {p.x + e, p.y}),
                                    ground_at(t, {p.x, p.y - e}) - ground_at(t, {p.x, p.y + e}), 2 * e});
            float yaw = std::atan2(bed.flow.y, bed.flow.x) + turn;
            Vec3 h{std::cos(yaw), std::sin(yaw), 0};
            Vec3 x = normalize(h - n * dot(h, n));
            InstanceState state;
            // Full pores and a film of algae take the light out of a submerged stone, but it has no wet sheen. Slack
            // water also leaves silt on it.
            float clean = lerpf(.55f, 1, smoothstep(.1f, .7f, bed.shear));
            state.tint_scale = Vec3{.70f, .72f, .60f} * (clean * clampf(1 + shade, .7f, 1.3f));
            state.nir_scale = .75f * clean;
            stones.groups[info.first + variant].add(
                Mat4::from_basis(x * scale, cross(n, x) * scale, n * (scale * rise), xyz(p, ground_at(t, p) - .008f)), state);
        }
    }
    append_ground(std::move(palette), std::move(stones), t.scene.terrain_prototypes, t.scene.terrain_instances);
}
} // namespace

void build_hydro(Builder& b) {
    if (b.hydro.empty()) return;
    auto& t = b.tile;
    // Keep the surveyed wet mask intact. Only the mesh needs a surface under the banks.
    auto sheet = [&] {
        auto extended = b.hydro;
        auto slope = extend(t, extended);
        return make_sheet(t, extended, slope);
    }();
    std::vector<Shore> shores;
    for (auto& body : b.hydro.bodies) {
        auto& meta = t.instances[body.meta];
        auto m = mesh_body(t, sheet, body, meta.area_m2, shores);
        if (m.empty()) continue;
        m.default_part = 4;
        m.default_material = t.passes.materials ? t.scene.materials.register_material(water_material(t.scene.materials, body))
                                                : mat_id(B::DefaultNeutral);
        auto& asset = b.asset(meta.kind);
        asset.meshes.push_back(std::move(m));
        t.scene.assets.push_back({&asset, {}, {.instance_id = meta.instance_id}});
    }
    if (t.passes.materials && !shores.empty()) wet_banks(t, sheet, shores);
    if (b.near.water.empty()) return;
    reserve_water(b, sheet, shores);
    lay_bed(b, sheet);
}
} // namespace sierra::tile
