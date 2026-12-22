#include "world_internal.hpp"

#include <unordered_set>

namespace sierra::tile {
void read_roads(Builder& b, const Value& root) {
    Fields tile(root, "");
    std::unordered_set<uint32_t> known;
    for (auto& road : tile.list("roads")) {
        auto id = road.instance_id();
        known.insert(id);
        auto& spec = b.road_specs[id];
        spec.surface = road.choice_or("surface", kRoadSurfaces, RoadSurface::Draped);
        auto material = road.has("material") ? road.text("material") : "asphalt_weathered";
        if (spec.surface == RoadSurface::Ground && material != "gravel_road" && material != "sierra_soil")
            invalid(road.field("surface"), "can only be \"ground\" for gravel_road and sierra_soil, not " + material);
        if (road.has("spans"))
            spec.spans = read_intervals<RoadSpan>(road, "spans", run_length(road.points("points_xy", 2)), kSpanKinds);
    }
    for (auto& junction : tile.list("junctions", {"x", "y", "roads", "polygon_xy"})) {
        auto& spec = b.junctions.emplace_back();
        spec.center = {junction.number("x"), junction.number("y")};
        spec.roads = junction.ids("roads");
        if (spec.roads.empty()) invalid(junction.field("roads"), "must name at least one road");
        for (auto id : spec.roads)
            if (!known.contains(id)) invalid(junction.field("roads"), "names road " + std::to_string(id) + ", which does not exist");
        spec.outline = junction.points("polygon_xy", 3);
    }
}

namespace {
struct Route {
    Polygon path;
    std::vector<float> s; // chainage of every point along the line the path was made from
};

// Subdivide only near bends and along long spans. End tangents are limited by
// the shorter adjacent segment so closely spaced survey points cannot overshoot.
Route trace(const Polygon& p, float width, float start = 0) {
    Polygon path{p.front()};
    std::vector<float> s{start};
    auto tangent = [&](size_t i) {
        if (!i) return p[1] - p[0];
        if (i + 1 == p.size()) return p[i] - p[i - 1];
        auto a = p[i] - p[i - 1], b = p[i + 1] - p[i];
        return (unit(a) + unit(b)) * (.5f * std::min(length(a), length(b)));
    };
    for (size_t i = 1; i < p.size(); ++i) {
        auto a = p[i - 1], b = p[i], ta = tangent(i - 1), tb = tangent(i);
        float from = s.back(), run = length(b - a);
        int n = int(std::ceil(run / clampf(width * .24f, .4f, 2.f)));
        for (int j = 1; j <= n; ++j) {
            float u = float(j) / n;
            path.push_back(a + (b - a) * (u * u * (3 - 2 * u)) + (ta * (1 - u) - tb * u) * (u * (1 - u)));
            s.push_back(from + u * run);
        }
    }
    return {std::move(path), std::move(s)};
}
} // namespace

Polygon centerline(const Polygon& p, float width) { return trace(p, width).path; }

void extend_ends(const CompiledTile& t, Polygon& line, float width) {
    // Survey endpoints on a tile boundary represent continuations. Extend
    // their caps past the clipping plane even when crossing at an angle.
    auto extend = [&](Vec2& p, Vec2 next) {
        if (p.x <= t.min_xy.x || p.x >= t.max_xy.x || p.y <= t.min_xy.y || p.y >= t.max_xy.y)
            p += unit(p - next) * width;
    };
    extend(line.front(), line[1]);
    extend(line.back(), line[line.size() - 2]);
}

// Split each strip along DEM edges, including the cell diagonal. This keeps
// painted lines and shoulders at a constant offset even on a folded surface.
float drape(const CompiledTile& t, Mesh& m, const Polygon& strip, float offset, MaterialId material, PartId part,
            Vec2 axis_a, Vec2 axis_b, float half_w) {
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
                if (indices[0] == indices[1]) continue; // opened for a culvert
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

void reserve_strip(const Builder& b, std::vector<float>& grid, const Strip& strip) {
    reserve(b, grid, strip.lo(), strip.hi(), [&](Vec2 p) { return strip.distance(p); });
}

namespace {
// Section of a cast curb, from the asphalt gutter across the radius to the earth.
constexpr Vec2 kCurb[] = {{-.19f, -.012f}, {-.19f, .006f}, {-.041f, .002f}, {.004f, .016f}, {.036f, .05f},
                          {.092f, .116f}, {.121f, .13f}, {.24f, .13f}, {.253f, .118f}, {.253f, -.12f}};
constexpr float kWalkNear = 1.48f, kWalkFar = 2.72f; // edges of the sidewalk, from the gutter

using Triangles = std::vector<Polygon>; // three counterclockwise corners each

bool inside(const Polygon& p, Vec2 q) {
    bool in = false;
    for (size_t i = 0, j = p.size() - 1; i < p.size(); j = i++)
        if ((p[i].y > q.y) != (p[j].y > q.y) && q.x < (p[j].x - p[i].x) * (q.y - p[i].y) / (p[j].y - p[i].y) + p[i].x) in = !in;
    return in;
}

// Signed distance to an outline, negative inside.
float outside(const Polygon& p, Vec2 q) {
    float best = INFINITY;
    for (size_t i = 0, j = p.size() - 1; i < p.size(); j = i++) {
        Vec2 axis = p[i] - p[j];
        best = std::min(best, length(q - p[j] - axis * saturate(dot(q - p[j], axis) / std::max(1e-10f, dot(axis, axis)))));
    }
    return inside(p, q) ? -best : best;
}

std::pair<Vec2, Vec2> bounds(const Polygon& p) {
    Vec2 lo = p.front(), hi = lo;
    for (Vec2 q : p) {
        lo = {std::min(lo.x, q.x), std::min(lo.y, q.y)};
        hi = {std::max(hi.x, q.x), std::max(hi.y, q.y)};
    }
    return {lo, hi};
}

Polygon counterclockwise(Polygon p) {
    float area = 0;
    for (size_t i = 0, j = p.size() - 1; i < p.size(); j = i++) area += cross2(p[j], p[i]);
    if (area < 0) std::reverse(p.begin(), p.end());
    return p;
}

// Cut the ears off a simple counterclockwise outline.
Triangles triangulate(Polygon p) {
    Triangles out;
    while (p.size() > 2) {
        size_t n = p.size(), ear = n;
        for (size_t i = 0; i < n && ear == n; ++i) {
            Vec2 a = p[(i + n - 1) % n], b = p[i], c = p[(i + 1) % n];
            if (cross2(b - a, c - b) <= 0) continue;
            bool clear = std::none_of(p.begin(), p.end(), [&](Vec2 q) {
                return cross2(b - a, q - a) > 0 && cross2(c - b, q - b) > 0 && cross2(a - c, q - c) > 0;
            });
            if (clear) ear = i;
        }
        if (ear == n) break; // only slivers are left
        out.push_back({p[(ear + n - 1) % n], p[ear], p[(ear + 1) % n]});
        p.erase(p.begin() + ptrdiff_t(ear));
    }
    return out;
}

// What a convex strip keeps outside of the triangles.
std::vector<Polygon> subtract(const Polygon& strip, const Triangles& holes) {
    std::vector<Polygon> pieces{strip}, next;
    for (auto& hole : holes) {
        next.clear();
        for (auto& piece : pieces) {
            auto rest = piece;
            size_t kept = next.size();
            for (int k = 0; k < 3 && rest.size() > 2; ++k) {
                Vec2 a = hole[k], axis = hole[(k + 1) % 3] - a;
                auto beyond = clip(rest, [&](Vec2 q) { return cross2(q - a, axis); });
                if (beyond.size() > 2) next.push_back(std::move(beyond));
                rest = clip(rest, [&](Vec2 q) { return cross2(axis, q - a); });
            }
            // Cuts along the edges of a triangle that the piece only passes by would double the pieces again and again.
            float shared = 0;
            for (size_t i = 2; i < rest.size(); ++i) shared += cross2(rest[i - 1] - rest[0], rest[i] - rest[0]);
            if (std::abs(shared) < 1e-5f) {
                next.resize(kept);
                next.push_back(piece);
            }
        }
        pieces.swap(next);
    }
    return pieces;
}

// Paving, curbs and railings can only end at a point of the road.
void add_stations(Polygon& line, std::vector<float> stops) {
    std::sort(stops.begin(), stops.end());
    Polygon out{line.front()};
    float s = 0;
    size_t k = 0;
    for (size_t i = 1; i < line.size(); ++i) {
        float run = length(line[i] - line[i - 1]);
        for (; k < stops.size() && stops[k] < s + run + .02f; ++k)
            if (stops[k] > s + .02f && stops[k] < s + run - .02f) out.push_back(line[i - 1] + (line[i] - line[i - 1]) * ((stops[k] - s) / run));
        out.push_back(line[i]);
        s += run;
    }
    line = std::move(out);
}

// Chainages at which a line crosses an outline.
std::vector<float> crossings(const Polygon& line, const Polygon& outline) {
    std::vector<float> out;
    float s = 0;
    for (size_t i = 1; i < line.size(); ++i) {
        Vec2 a = line[i - 1], d = line[i] - a;
        for (size_t k = 0, j = outline.size() - 1; k < outline.size(); j = k++) {
            Vec2 e = outline[k] - outline[j];
            float w = cross2(d, e);
            if (std::abs(w) < 1e-9f) continue;
            float u = cross2(outline[j] - a, e) / w, v = cross2(outline[j] - a, d) / w;
            if (u >= 0 && u <= 1 && v >= 0 && v <= 1) out.push_back(s + u * length(d));
        }
        s += length(d);
    }
    return out;
}

// The point in the middle of the turn that a line takes, or half way along it where it is straight.
size_t bend(const Polygon& line) {
    std::vector<float> turned{0, 0};
    for (size_t i = 2; i < line.size(); ++i)
        turned.push_back(turned.back() + std::abs(cross2(unit(line[i - 1] - line[i - 2]), unit(line[i] - line[i - 1]))));
    if (turned.back() < .2f) return line.size() / 2;
    return size_t(std::lower_bound(turned.begin(), turned.end(), .5f * turned.back()) - turned.begin());
}

// The edges of an outline between the mouths of its roads. A mouth is a single edge between two square corners, and
// every other run has a point between its corners.
std::vector<Polygon> kerb_lines(const Polygon& outline) {
    size_t n = outline.size();
    std::vector<size_t> corners;
    for (size_t i = 0; i < n; ++i) {
        Vec2 a = unit(outline[i] - outline[(i + n - 1) % n]), b = unit(outline[(i + 1) % n] - outline[i]);
        if (cross2(a, b) > .7f) corners.push_back(i);
    }
    std::vector<Polygon> out;
    for (size_t k = 0; k < corners.size(); ++k) {
        size_t from = corners[k], steps = (corners[(k + 1) % corners.size()] + n - from) % n;
        if (!steps) steps = n;
        if (steps < 2) continue;
        auto& run = out.emplace_back();
        for (size_t i = 0; i <= steps; ++i) run.push_back(outline[(from + i) % n]);
    }
    return out;
}

// Points at most `step` apart along a line.
Polygon spaced(const Polygon& line, float step) {
    Polygon out{line.front()};
    for (size_t i = 1; i < line.size(); ++i) {
        int n = std::max(1, int(std::ceil(length(line[i] - line[i - 1]) / step)));
        for (int k = 1; k <= n; ++k) out.push_back(line[i - 1] + (line[i] - line[i - 1]) * (float(k) / n));
    }
    return out;
}
} // namespace

namespace {
// What the road brings to the structures that carry it over water.
struct Deck {
    uint32_t id;
    float half, walk;  // half the carriageway, and the raised walk on either side of it
    bool paved, marked, rough; // sealed, with painted lines, or a bare track
    MaterialId surface;
};

// A bridge, culvert or ford. Chainages run from the start of the span and offsets to the left of it. The DEM holds the
// road up to both ends, the embankment over a culvert and the dip of a ford. Everything built on it is made here.
struct Crossing {
    Builder& b;
    CompiledTile& t;
    Deck road;
    Vec2 origin, along, across;
    float run;
    Rng rng;
    MaterialId concrete, aged, timber, steel, rust, white, dark;
    Mesh made{}, flat{}; // bevelled parts, and single faces
    float z0 = 0, z1 = 0; // road at both ends

    Crossing(Builder& builder, const Deck& deck, Vec2 start, Vec2 end)
        : b(builder), t(builder.tile), road(deck), origin(start), along(unit(end - start)), across(left(along)),
          run(length(end - start)), rng(Seed::from_u64(builder.tile.seed).child("crossing", deck.id).child(uint64_t(std::bit_cast<uint32_t>(start.x)))) {
        concrete = b.material("cast_concrete", B::CastConcrete);
        aged = b.material("weathered_concrete", B::WeatheredConcrete);
        timber = b.material("weathered_timber", B::WeatheredTimber);
        steel = b.material("galvanized_steel", B::GalvanizedSteel);
        rust = b.material("rusted_steel", B::RustedSteel);
        white = b.material("edge_paint", B::LimeMortar);
        dark = b.material("dark_painted_wood", B::DarkPaintedWood);
        auto level = [&](float s) {
            float z = 0;
            for (float y : {-.6f, -.2f, .2f, .6f}) z += .25f * ground(s, y * road.half);
            return z;
        };
        z0 = level(-.4f);
        z1 = level(run + .4f);
    }

    // Elevation of the water at a point, or far below the ground where there is none.
    float water(Vec2 p) const {
        auto& h = b.hydro;
        Vec2 size = t.max_xy - t.min_xy;
        if (h.empty()) return -INFINITY;
        int x = int(std::lround((p.x - t.min_xy.x) / size.x * (h.cols - 1))), y = int(std::lround((t.max_xy.y - p.y) / size.y * (h.rows - 1)));
        if (x < 0 || y < 0 || x >= h.cols || y >= h.rows) return -INFINITY;
        float z = h.surface[size_t(y) * h.cols + x];
        return std::isfinite(z) ? z : -INFINITY;
    }
    // Whether water crosses the line under the deck at a chainage, give or take the foot of a pile.
    bool wet(float s, float edge) const {
        for (float y = -edge; y <= edge; y += .5f)
            for (float d : {-.4f, 0.f, .4f})
                if (water(at(s + d, y)) > ground(s + d, y)) return true;
        return false;
    }

    Vec2 at(float s, float y) const { return origin + along * s + across * y; }
    float ground(float s, float y) const { return t.elevation(at(s, y)); }
    float deck(float s) const { return z0 + (z1 - z0) * s / run; }
    Vec3 on(float s, float y, float lift) const { return xyz(at(s, y), deck(s) + lift); }

    // A bar between two points, square to the plumb.
    void bar(Vec3 p, Vec3 q, float width, float height, MaterialId material, PartId part = 13, float bevel = .008f) {
        Vec3 x = normalize(q - p), y = normalize(cross(std::abs(x.z) > .95f ? xyz(along) : Vec3{0, 0, 1}, x));
        geom_ops::append_mesh(made, geom_ops::make_beveled_box({.5f * length(q - p), .5f * width, .5f * height}, bevel, material, part),
                              Mat4::from_basis(x, y, cross(x, y), (p + q) * .5f), rng.range(-.6f, .6f));
    }
    // A block that follows the grade of the deck. `top` is measured from the deck.
    void block(float s0, float s1, float y0, float y1, float top, float height, MaterialId material, PartId part = 13, float bevel = .012f) {
        float y = .5f * (y0 + y1);
        bar(on(s0, y, top - .5f * height), on(s1, y, top - .5f * height), y1 - y0, height, material, part, bevel);
    }
    // A wall on a line of ground, with its own height at each end. It is founded below the lowest ground along it.
    void wall(Vec2 p, Vec2 q, float top_p, float top_q, float thick, MaterialId material) {
        Vec2 d = unit(q - p), n = left(d) * (.5f * thick);
        float foot = INFINITY;
        for (float u : {0.f, .25f, .5f, .75f, 1.f})
            for (float v : {-1.5f, 0.f, 1.5f}) foot = std::min(foot, t.elevation(p + (q - p) * u + n * v));
        foot -= .45f;
        Vec3 c[8];
        for (int k = 0; k < 4; ++k) {
            bool far = k == 1 || k == 2;
            Vec2 at = (far ? q : p) + (k < 2 ? n * -1.f : n);
            c[k] = xyz(at, std::min(foot, (far ? top_q : top_p) - .1f));
            c[k + 4] = xyz(at, far ? top_q : top_p);
        }
        quad(flat, c[4], c[5], c[6], c[7], material, 13);
        for (int k = 0; k < 4; ++k) quad(flat, c[k], c[(k + 1) % 4], c[(k + 1) % 4 + 4], c[k + 4], material, 13);
        reserve_strip(b, b.near.hard, {p, q, .5f * thick, true, true});
        reserve_strip(b, b.paving, {p, q, .5f * thick, true, true});
    }
    // Quarried stone thrown against a bank.
    void stone(Vec2 p, float radius, float sink = .35f) {
        constexpr int kinds = 4;
        int kind = rng.range_int(0, kinds - 1);
        auto key = "riprap_" + std::to_string(kind);
        auto [it, fresh] = b.furniture.try_emplace(key);
        if (fresh) {
            it->second = patch(t, "road_" + key);
            RockOptions o;
            o.material = b.material("sierra_granite", B::SierraGranite);
            o.part = 2;
            t.scene.terrain_prototypes.back().meshes.push_back(geom_ops::make_displaced_rock(
                Seed::from_u64(t.seed).child("riprap", uint64_t(kind)), {1, .78f, .62f}, o));
        }
        float yaw = rng.range(0, kTwoPi), tilt = rng.range(-.35f, .35f), shade = rng.range(.7f, 1.05f);
        auto frame = Mat4::translation(xyz(p, t.elevation(p) + (.62f - 2 * sink) * .5f * radius)) * Mat4::rotation_z(yaw) *
                     Mat4::rotation_x(tilt) * Mat4::scale(radius);
        t.scene.terrain_instances[it->second].add(frame, {.instance_id = road.id, .tint_scale = Vec3(shade), .nir_scale = shade});
    }
    void riprap(float s0, float s1, float y0, float y1, float each) {
        int n = int(std::abs((s1 - s0) * (y1 - y0)) / each);
        for (int i = 0; i < n; ++i) {
            float s = rng.range(s0, s1), y = rng.range(y0, y1), r = .1f + .2f * std::pow(rng.uniform(), 1.8f);
            stone(at(s, y), r);
        }
    }
    // A post in the ground with a painted head, to mark an edge that a driver cannot see.
    void marker(Vec2 p, float height) {
        float z = t.elevation(p);
        bar(xyz(p, z - .4f), xyz(p, z + height), .09f, .09f, timber);
        bar(xyz(p, z + height - .26f), xyz(p, z + height - .02f), .1f, .1f, white, 13, .003f);
        bar(xyz(p, z + height - .18f), xyz(p, z + height - .1f), .104f, .104f, dark, 13, .002f);
    }
    void finish(const char* name) {
        auto group = patch(t, name);
        auto& meshes = t.scene.terrain_prototypes.back().meshes;
        for (auto* m : {&made, &flat})
            if (!m->empty()) meshes.push_back(std::move(*m));
        t.scene.terrain_instances[group].add(Mat4::identity(), {.instance_id = road.id});
    }

    void railing(float y, float base, bool wood) {
        int bays = std::max(1, int(std::round(run / (wood ? 1.9f : 2.2f))));
        for (int i = 0; i <= bays; ++i) {
            float s = clampf(run * i / bays, .08f, run - .08f);
            Vec3 foot = on(s, y, base - (wood ? .42f : .25f));
            bar(foot, on(s, y, base + 1.06f), wood ? .115f : .07f, wood ? .115f : .07f, wood ? timber : steel);
        }
        for (float z : wood ? std::vector{.52f, .98f} : std::vector{.3f, .64f, 1.06f})
            for (int i = 0; i < bays; ++i) {
                float side = wood ? (y > 0 ? -.082f : .082f) : 0;
                bar(on(run * i / bays - .02f, y + side, base + z), on(run * (i + 1) / bays + .02f, y + side, base + z),
                    wood ? .05f : .055f, wood ? .15f : .055f, wood ? timber : steel);
            }
    }

    void bridge() {
        const bool wood = !road.paved;
        const float margin = wood ? .22f : road.walk > 0 ? road.walk + .3f : .5f, edge = road.half + margin;
        const float slab = wood ? .09f : .24f, girder = clampf(run / (wood ? 15.f : 17.f), .26f, 1.f);
        const float seat = -slab - girder;
        // Beams from bank to bank
        int beams = std::max(2, int(std::round(2 * edge / (wood ? .85f : 2.1f))) + int(wood));
        for (int i = 0; i < beams; ++i) {
            float y = lerpf(-edge + .35f, edge - .35f, float(i) / (beams - 1)), w = wood ? .1f : .2f;
            block(.36f, run - .36f, y - w, y + w, -slab + .004f, girder, wood ? timber : concrete, 13, wood ? .01f : .03f);
        }
        if (wood) {
            int planks = std::max(1, int(run / .215f));
            float pitch = run / planks;
            for (int i = 0; i < planks; ++i) {
                float shift = rng.range(-.035f, .035f), lift = rng.range(-.005f, .003f);
                block(i * pitch + .006f, (i + 1) * pitch - .006f, -edge + shift, edge + shift, lift, .085f, timber, 5, .006f);
            }
            if (road.half > 1.2f)
                for (float track : {-.775f, .775f})
                    for (int board = -1; board <= 1; ++board)
                        for (float s = -.02f; s < run - .05f;) {
                            float next = std::min(run + .02f, s + rng.range(2.6f, 4.2f));
                            float y = track + board * .185f;
                            block(s, next - .008f, y - .088f, y + .088f, .046f, .044f, timber, 5, .005f);
                            s = next;
                        }
            for (float sign : {-1.f, 1.f}) {
                float y = sign * (edge - .1f);
                for (float s = .3f; s < run - .2f; s += 1.6f) block(s - .13f, s + .13f, y - .075f, y + .075f, .115f, .115f, timber);
                block(.02f, run - .02f, y - .08f, y + .08f, .27f, .155f, timber);
                railing(sign * (edge + .03f), 0, true);
            }
        } else {
            // The surface keeps the crown of the road at both ends. The slab lies below its lowest edge.
            auto crown = [&](float s, float y) {
                return lerpf(ground(-.4f, y) - z0, ground(run + .4f, y) - z1, s / run);
            };
            float low = 0;
            for (float y : {-road.half, road.half})
                for (float s : {0.f, run}) low = std::min(low, crown(s, y));
            block(.02f, run - .02f, -edge, edge, low + .004f, slab, concrete, 13, .02f);
            int panels = std::max(1, int(std::ceil(run / 2)));
            auto strip = [&](float y0, float y1, float lift, MaterialId material) {
                for (int i = 0; i < panels; ++i) {
                    float s0 = lerpf(-.03f, run + .03f, float(i) / panels), s1 = lerpf(-.03f, run + .03f, float(i + 1) / panels);
                    int lanes = std::max(1, int(std::ceil((y1 - y0) / 1.2f)));
                    for (int j = 0; j < lanes; ++j) {
                        float a = lerpf(y0, y1, float(j) / lanes), b = lerpf(y0, y1, float(j + 1) / lanes);
                        quad(flat, on(s0, a, lift + crown(s0, a)), on(s1, a, lift + crown(s1, a)), on(s1, b, lift + crown(s1, b)),
                             on(s0, b, lift + crown(s0, b)), material, 5);
                    }
                }
            };
            strip(-road.half, road.half, .025f, road.surface);
            if (road.marked)
                for (float sign : {-1.f, 1.f}) {
                    strip(sign * .115f - .055f, sign * .115f + .055f, .028f, b.material("road_paint", B::LimeMortar));
                    float y = sign * (road.half - (road.half >= 4.75f ? 1.55f : .37f));
                    strip(y - .065f, y + .065f, .028f, white);
                }
            for (float s : {.03f, run - .03f})
                for (int j = 0; j < 8; ++j) {
                    float a = lerpf(-road.half, road.half, j / 8.f), b = lerpf(-road.half, road.half, (j + 1) / 8.f);
                    quad(flat, on(s - .035f, a, .029f + crown(s, a)), on(s + .035f, a, .029f + crown(s, a)),
                         on(s + .035f, b, .029f + crown(s, b)), on(s - .035f, b, .029f + crown(s, b)), dark, 13);
                }
            for (float sign : {-1.f, 1.f}) {
                float in = sign * road.half, out = sign * edge, y0 = std::min(in, out), y1 = std::max(in, out), y = .5f * (y0 + y1);
                if (road.walk > 0) {
                    // Ramps take the walk from the level of the verge up to its height on the deck.
                    float ramp = std::min(1.6f, .3f * run), first = ground(-.4f, y) + .076f - z0, last = ground(run + .4f, y) + .076f - z1;
                    bar(on(0, y, first - .13f), on(ramp, y, .025f), y1 - y0, .26f, concrete, 14, .01f);
                    block(ramp - .01f, run - ramp + .01f, y0, y1, .155f, .26f, concrete, 14, .01f);
                    bar(on(run - ramp, y, .025f), on(run, y, last - .13f), y1 - y0, .26f, concrete, 14, .01f);
                } else {
                    block(.02f, run - .02f, y0, y1, .24f, .34f, concrete, 14, .02f);
                }
                railing(sign * (edge - .14f), road.walk > 0 ? .155f : .24f, false);
            }
        }
        // Abutments stand on the banks, with wings that hold back the sides of the embankment.
        for (bool far : {false, true}) {
            auto s = [&](float d) { return far ? run - d : d; };
            float z = far ? z1 : z0, y = edge + .08f;
            wall(at(s(.5f), -y), at(s(.5f), y), z - slab, z - slab, .6f, aged); // hides the slope of the DEM behind it
            wall(at(s(.8f), -y), at(s(.8f), y), z + seat, z + seat, .62f, aged);
            for (float sign : {-1.f, 1.f}) {
                // As long as the embankment stands over the bank, and no higher than its side
                float reach = .7f, crest = z;
                auto behind = [&](float d) { return std::max(ground(s(-.3f), sign * (y + d)), ground(s(-.8f), sign * (y + d))); };
                while (reach < 9 && behind(reach) - ground(s(1.1f), sign * (y + reach)) > .2f) reach += .2f;
                int bays = std::max(1, int(std::ceil(reach / 1.6f)));
                for (int i = 0; i < bays; ++i) {
                    float from = reach * i / bays, to = reach * (i + 1) / bays, next = std::min(crest, behind(to) + .12f);
                    wall(at(s(.5f), sign * (y + from)), at(s(.5f), sign * (y + to)), crest + .02f, next + .02f, .6f, aged);
                    crest = next;
                }
                float y0 = sign * (road.half - .2f), y1 = sign * (y + .7f * reach);
                riprap(s(.9f), s(2.f), std::min(y0, y1), std::max(y0, y1), .34f);
            }
        }
        if (run > 10) {
            // Bents stand clear of a channel that the beams can reach across.
            std::vector<float> dry;
            for (float s = 1.2f; s < run - 1.2f; s += .2f)
                if (!wet(s, edge)) dry.push_back(s);
            float last = 0;
            while (run - last > 10) {
                float want = last + std::min(9.f, .5f * (run - last)), s = want;
                float near = INFINITY;
                for (float d : dry)
                    if (d > last + 1.5f && std::abs(d - want) < std::min(near, 3.5f)) {
                        near = std::abs(d - want);
                        s = d;
                    }
                bent(s, edge, seat, wood);
                last = s;
            }
        }
        for (float side : {-1.f, 1.f}) reserve_strip(b, b.paving, {at(0, side * .5f * edge), at(run, side * .5f * edge), .5f * edge, true, true});
        finish("road_bridge");
    }

    // Piles or columns under a cap beam.
    void bent(float s, float edge, float seat, bool wood) {
        float cap = wood ? .32f : .7f, w = wood ? .17f : .45f;
        bar(on(s, -edge, seat - .5f * cap), on(s, edge, seat - .5f * cap), 2 * w, cap, wood ? timber : aged, 13, .02f);
        int columns = std::max(2, int(std::round(2 * edge / (wood ? 1.5f : 3.4f))) + int(wood));
        float r = wood ? .15f : .36f;
        std::vector<Vec3> heads, feet;
        for (int i = 0; i < columns; ++i) {
            float y = lerpf(-edge + .45f, edge - .45f, float(i) / (columns - 1)), lean = wood ? .06f * (2.f * i / (columns - 1) - 1) : 0;
            Vec3 head = on(s, y, seat - cap);
            Vec3 foot = xyz(at(s, y + lean * 3), ground(s, y + lean * 3) - .8f);
            heads.push_back(head);
            feet.push_back(foot);
            Vec3 axis = normalize(head - foot), side = normalize(cross(xyz(across), axis));
            geom_ops::append_mesh(made, geom_ops::make_cylinder(r * (wood ? 1.08f : 1), r, length(head - foot), 20, 1, wood ? timber : aged, 13),
                                  Mat4::from_basis(side, cross(axis, side), axis, foot));
            if (!wood) stone(at(s + .6f, y + .5f), .28f);
        }
        if (wood)
            for (float d : {-.2f, .2f}) {
                Vec3 off = xyz(along * d), rise{0, 0, 1.1f};
                bar((d < 0 ? heads.front() : heads.back()) + off - Vec3{0, 0, .1f}, (d < 0 ? feet.back() : feet.front()) + off + rise, .06f, .2f, timber);
            }
    }

    // One end of a culvert: where the embankment stops and the channel begins.
    struct Mouth {
        float side = 1, center = 0;   // chainage of the channel
        float top = 0, toe = 0;       // offsets at which the embankment ends and the bed begins
        float crest = 0, bed = 0;
    };
    std::optional<Mouth> mouth(float side) const {
        Mouth m{.side = side};
        float middle = .5f * run;
        auto scan = [&](float s, float& top, float& toe) {
            float crest = ground(s, side * road.half), low = crest;
            for (float y = road.half; y < road.half + 6; y += .1f) low = std::min(low, ground(s, side * y));
            for (top = road.half; ground(s, side * (top + .05f)) > crest - .22f * (crest - low) && top < road.half + 6;) top += .05f;
            for (toe = top; ground(s, side * toe) > low + .25f * (crest - low) && toe < road.half + 6;) toe += .05f;
            return crest - low;
        };
        if (scan(middle, m.top, m.toe) < .5f) return std::nullopt;
        // A channel that meets the road at an angle leaves it off centre.
        float weight = 0, sum = 0, low = INFINITY;
        for (float s = middle - run; s <= middle + run; s += .1f) low = std::min(low, ground(s, side * (m.toe + .3f)));
        for (float s = middle - run; s <= middle + run; s += .1f) {
            float w = std::max(0.f, low + .3f - ground(s, side * (m.toe + .3f)));
            weight += w;
            sum += w * s;
        }
        m.center = sum / std::max(1e-6f, weight);
        float top = m.top, toe = m.toe;
        for (float d : {-.35f, -.15f, .15f, .35f}) {
            float u, v;
            if (scan(m.center + d * run, u, v) < .5f) continue;
            top = std::min(top, u);
            toe = std::max(toe, v);
        }
        m.top = top;
        m.toe = std::min(toe, top + .75f);
        m.crest = ground(m.center, side * (top - .1f));
        m.bed = ground(m.center, side * (m.toe + .3f));
        return m;
    }

    void culvert() {
        auto right = mouth(-1), left_ = mouth(1);
        if (!right || !left_) return; // no embankment, so nothing to pass water through
        std::array<Mouth, 2> ends{*right, *left_};
        float room = std::min(ends[0].crest - ends[0].bed, ends[1].crest - ends[1].bed);
        const float bore = clampf(room - .3f, .4f, 1.6f), r = .5f * bore;
        const int barrels = std::clamp(int(std::round((run - .5f) / (1.45f * bore))), 1, 3);
        const float pitch = bore + std::max(.32f, .3f * bore);
        std::array<float, 2> face, invert;
        for (int k = 0; k < 2; ++k) {
            face[k] = std::max(ends[k].top + .3f, ends[k].toe - .02f);
            invert[k] = ends[k].bed - .06f * bore;
        }
        auto offset = [&](int i) { return (i - .5f * (barrels - 1)) * pitch; };
        auto material = road.paved ? concrete : steel;
        for (int i = 0; i < barrels; ++i) {
            auto lip = [&](int k, float past) {
                return xyz(at(ends[k].center + offset(i), ends[k].side * (face[k] + past)), invert[k] + r);
            };
            barrel(lip(0, .05f), lip(1, .05f), r, material);
            // Silt, and the water that runs over it
            Vec3 p = lip(0, .1f), q = lip(1, .1f), wide = normalize(cross(Vec3{0, 0, 1}, q - p));
            auto level = [&](float dp, float dq, MaterialId m, PartId part) {
                auto chord = [&](float d) { return std::sqrt(std::max(0.f, r * r - (d - r) * (d - r))) + .01f; };
                Vec3 u = p + Vec3{0, 0, dp - r}, v = q + Vec3{0, 0, dq - r};
                quad(flat, u - wide * chord(dp), v - wide * chord(dq), v + wide * chord(dq), u + wide * chord(dp), m, part);
            };
            level(.09f * bore, .09f * bore, b.material("gravel_road", B::GravelRoad), 1);
            float wet[2] = {water(ends[0], face[0]) - invert[0], water(ends[1], face[1]) - invert[1]};
            if (std::min(wet[0], wet[1]) > .1f * bore)
                level(std::min(wet[0], .8f * bore), std::min(wet[1], .8f * bore), b.material("shallow_water", B::ShallowWater), 4);
        }
        for (int k = 0; k < 2; ++k) {
            auto& m = ends[k];
            float half = std::max(.5f * run + .28f, .5f * barrels * pitch + .15f), back = m.top - .1f;
            float top = std::max(m.crest + .12f, invert[k] + bore + .18f);
            std::vector<float> holes;
            for (int i = 0; i < barrels; ++i) holes.push_back(offset(i));
            open_ground(m, holes, r, face[k], invert[k] + .25f * bore);
            headwall(m, half, back, face[k], top, invert[k], r, holes);
            // Wings splay with the banks and step down with them.
            float drop = m.crest - m.bed, reach = clampf(1.7f * drop, .8f, 4.f);
            for (float sign : {-1.f, 1.f}) {
                Vec2 p = at(m.center + sign * (half - .12f), m.side * (face[k] - .12f));
                Vec2 q = at(m.center + sign * (half + .5f * reach), m.side * (face[k] + reach));
                wall(p, q, top - .02f, m.bed + .28f, .26f, aged);
                riprap(m.center + sign * (half - .45f), m.center + sign * (half + .2f), m.side * (face[k] + .5f),
                       m.side * (face[k] + reach + .8f), .2f);
                marker(at(m.center + sign * (half + .1f), m.side * (back - .1f)), .95f);
            }
            // A slab keeps the outfall from digging under the wall.
            Vec2 sill = at(m.center, m.side * (face[k] - .1f)), lip = at(m.center, m.side * (face[k] + .75f));
            float z = invert[k] + .05f * bore;
            bar(xyz(sill, z - .15f), xyz(lip, z - .17f), 2 * half - .5f, .3f, aged, 13, .02f);
        }
        finish("road_culvert");
    }

    // Elevation of the water in front of a mouth, or far below it where the channel is dry.
    float water(const Mouth& m, float face) const {
        float level = -INFINITY;
        for (float d = .3f; d < 1.6f; d += .2f) level = std::max(level, water(at(m.center, m.side * (face + d))));
        return level;
    }

    void barrel(Vec3 p, Vec3 q, float r, MaterialId material) {
        const bool ribbed = !road.paved;
        Vec3 axis = normalize(q - p), side = normalize(cross(Vec3{0, 0, 1}, axis)), up = cross(axis, side);
        float reach = length(q - p);
        constexpr int around = 48;
        int rings = ribbed ? int(reach / .019f) : std::max(1, int(reach / .3f));
        Mesh m;
        for (int i = 0; i <= rings; ++i) {
            float d = reach * i / rings;
            float joint = std::fmod(d, 2.4f);
            float swell = ribbed ? .012f * std::cos(kTwoPi * d / .076f) : joint < .02f && d > .1f ? .018f : 0;
            for (int j = 0; j <= around; ++j) {
                float a = kTwoPi * j / around;
                m.positions.push_back(p + axis * d + (side * std::cos(a) + up * std::sin(a)) * (r + swell));
                m.uvs.push_back({a * r, d});
            }
        }
        for (int i = 0; i < rings; ++i)
            for (int j = 0; j < around; ++j) {
                uint32_t a = i * (around + 1) + j, c = a + around + 1;
                m.indices.insert(m.indices.end(), {a, a + 1, c + 1, a, c + 1, c});
                // The invert rusts first.
                bool low = std::sin(kTwoPi * (j + .5f) / around) < -.35f + .12f * std::sin(.7f * i * reach / rings + j);
                auto id = ribbed ? (low ? rust : material) : (low ? aged : material);
                m.face_materials.insert(m.face_materials.end(), {id, id});
                m.face_parts.insert(m.face_parts.end(), {13, 13});
            }
        m.double_sided = true;
        geom_ops::append_mesh(made, m);
        // The rim that shows at both ends
        for (bool far : {false, true}) {
            Vec3 c = far ? q : p, out = axis * (far ? .01f : -.01f);
            for (int j = 0; j < around; ++j) {
                auto rim = [&](int k, float radius) {
                    float a = kTwoPi * k / around;
                    return c + out + (side * std::cos(a) + up * std::sin(a)) * radius;
                };
                float thick = ribbed ? .022f : .07f;
                quad(flat, rim(j, r - .012f), rim(j + 1, r - .012f), rim(j + 1, r + thick), rim(j, r + thick), material, 13);
            }
        }
    }

    // The DEM climbs from the bed to the road behind the headwall, across the bores. Take those faces out.
    void open_ground(const Mouth& m, const std::vector<float>& holes, float r, float face, float sill) {
        auto& dem = t.scene.terrain;
        Polygon box;
        for (float u : {-1.f, 1.f})
            for (float v : {m.top - .5f, face + .4f}) box.push_back(at(m.center + u * (.5f * run + .5f), m.side * v));
        auto [lo, hi] = bounds(box);
        auto nw = grid(t, {lo.x, hi.y}), se = grid(t, {hi.x, lo.y});
        for (int y = int(nw.y); y <= std::min(t.rows - 2, int(se.y)); ++y)
            for (int x = int(nw.x); x <= std::min(t.cols - 2, int(se.x)); ++x)
                for (int k = 0; k < 2; ++k) {
                    auto index = &dem.indices[6ull * (y * (t.cols - 1) + x) + 3 * k];
                    float near = INFINITY, high = -INFINITY, low = INFINITY, back = INFINITY;
                    for (int j = 0; j < 3; ++j) {
                        Vec3 p = dem.positions[index[j]];
                        Vec2 q = Vec2{p.x, p.y} - origin;
                        float s = dot(q, along) - m.center, v = m.side * dot(q, across);
                        for (float hole : holes) near = std::min(near, std::abs(s - hole));
                        high = std::max(high, p.z);
                        low = std::min(low, p.z);
                        back = std::min(back, v);
                    }
                    if (near < r + .03f && high > sill && low < sill + 1.2f * r && back > m.top - .45f) index[1] = index[2] = index[0];
                }
    }

    // A wall with a round hole for every barrel, and a coping.
    void headwall(const Mouth& m, float half, float back, float face, float top, float invert, float r, const std::vector<float>& holes) {
        float foot = invert - .5f, z = invert + r;
        auto point = [&](float s, float y, float h) { return xyz(at(m.center + s, m.side * y), h); };
        auto side = [&](Vec3 p, Vec3 q, Vec3 u, Vec3 v) {
            if (m.side > 0) quad(flat, p, q, u, v, aged, 13);
            else quad(flat, v, u, q, p, aged, 13);
        };
        for (size_t i = 0; i < holes.size(); ++i) {
            float c = holes[i];
            float lo = i ? .5f * (holes[i - 1] + c) : -half, hi = i + 1 < holes.size() ? .5f * (holes[i + 1] + c) : half;
            std::vector<float> angles;
            for (int k = 0; k < 48; ++k) angles.push_back(kTwoPi * k / 48);
            for (float x : {lo - c, hi - c})
                for (float h : {foot - z, top - z}) angles.push_back(std::fmod(std::atan2(h, x) + kTwoPi, kTwoPi));
            std::sort(angles.begin(), angles.end());
            for (size_t k = 0; k < angles.size(); ++k) {
                auto spoke = [&](float a, float y, bool rim) {
                    float x = std::cos(a), h = std::sin(a);
                    float reach = std::min((x > 0 ? hi - c : c - lo) / std::max(1e-6f, std::abs(x)),
                                           (h > 0 ? top - z : z - foot) / std::max(1e-6f, std::abs(h)));
                    float d = rim ? r + .015f : reach;
                    return point(c + x * d, y, z + h * d);
                };
                float a = angles[k], e = k + 1 < angles.size() ? angles[k + 1] : angles[0] + kTwoPi;
                if (e - a < 1e-5f) continue;
                side(spoke(a, face, true), spoke(e, face, true), spoke(e, face, false), spoke(a, face, false));
                side(spoke(e, back, true), spoke(a, back, true), spoke(a, back, false), spoke(e, back, false));
                side(spoke(e, face, true), spoke(a, face, true), spoke(a, back, true), spoke(e, back, true));
            }
        }
        for (float s : {-half, half}) side(point(s, back, foot), point(s, face, foot), point(s, face, top), point(s, back, top));
        Vec3 rise{0, 0, .02f};
        float middle = .5f * (back + face);
        bar(point(-half - .05f, middle, top) + rise, point(half + .05f, middle, top) + rise, face - back + .1f, .16f, aged, 13, .02f);
        Vec2 p = at(m.center - half, m.side * middle), q = at(m.center + half, m.side * middle);
        reserve_strip(b, b.near.hard, {p, q, .5f * (face - back), true, true});
        reserve_strip(b, b.paving, {p, q, .5f * (face - back) + .3f, true, true});
    }

    void ford() {
        // A slab cast on the bed, a hand above it, with a toe on the downstream side
        const float edge = road.half + .35f, from = -.8f, to = run + .8f;
        int n = std::max(2, int(std::ceil((to - from) / .4f))), w = std::max(4, int(std::ceil(2 * edge / .4f)));
        auto top = [&](int i, int j) {
            float s = lerpf(from, to, float(i) / n), y = lerpf(-edge, edge, float(j) / w);
            bool lip = i == 0 || i == n; // flush with the track, so that wheels run on and off
            return xyz(at(s, y), ground(s, y) + (lip ? .004f : .05f));
        };
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < w; ++j) quad(flat, top(i, j), top(i + 1, j), top(i + 1, j + 1), top(i, j + 1), aged, 5);
        Vec3 deep{0, 0, .4f};
        for (int i = 0; i < n; ++i) {
            quad(flat, top(i, 0) - deep, top(i + 1, 0) - deep, top(i + 1, 0), top(i, 0), aged, 5);
            quad(flat, top(i + 1, w) - deep, top(i, w) - deep, top(i, w), top(i + 1, w), aged, 5);
        }
        if (road.rough) {
            // Field stones set in the slab
            for (float s = from + .3f; s < to - .2f; s += .27f)
                for (float y = -edge + .2f; y < edge - .1f; y += .27f) {
                    float ds = rng.range(-.05f, .05f), dy = rng.range(-.05f, .05f), r = rng.range(.12f, .165f);
                    stone(at(s + ds, y + dy), r, .47f);
                }
        }
        for (float sign : {-1.f, 1.f}) {
            for (float s = from; s <= to; s += rng.range(.45f, .8f)) {
                float y = sign * (edge + rng.range(.1f, .35f)), r = rng.range(.14f, .3f);
                stone(at(s, y), r);
            }
            int posts = std::max(1, int(std::round((to - from) / 2.6f)));
            for (int i = 0; i <= posts; ++i) marker(at(lerpf(from - .2f, to + .2f, float(i) / posts), sign * (edge + .5f)), 1.15f);
        }
        // Depth board beside the entry, in decimetres
        Vec2 p = at(from + .2f, edge + .72f);
        float z = ground(.5f * run, 0) + .05f;
        bar(xyz(p, t.elevation(p) - .4f), xyz(p, z + 1.75f), .07f, .07f, steel);
        Vec2 front = p - along * .055f;
        bar(xyz(front, z), xyz(front, z + 1.7f), .2f, .02f, white, 13, .002f);
        for (int k = 0; k < 17; ++k) {
            float reach = k % 5 ? .05f : .09f;
            Vec2 q = front - along * .012f + across * (.095f - reach);
            bar(xyz(q - across * reach, z + .1f * k), xyz(q + across * reach, z + .1f * k), .012f, k % 5 ? .025f : .04f, dark, 13, .001f);
        }
        Strip slab{at(from, 0), at(to, 0), edge, true, true};
        reserve_strip(b, b.near.hard, slab);
        reserve_strip(b, b.paving, slab);
        finish("road_ford");
    }
};
} // namespace

namespace {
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

bool marked_road(const Value& road) {
    auto kind = road.get("road_class", "");
    bool arterial = kind == "primary" || kind == "secondary" || kind == "collector" || kind == "tertiary";
    auto surface = road.get("material", "asphalt_weathered");
    return road.get("width_m", 7.f) >= 7 && road.get("has_centerline", arterial) &&
           surface != "gravel_road" && surface != "sierra_soil";
}
} // namespace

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

namespace {
struct Junction {
    Vec2 center;
    Vec2 direction;
    float half;
};

// The part of a junction's kerb line that belongs to one road, from its own mouth on. `side` is +1 on the left of
// the road. `whole` runs reach the next mouth of the same road, and the others stop half way to their neighbour.
struct Kerb {
    Polygon line; // with the paving on its left
    Polygon out;  // unit vectors away from the paving, square to the road at its mouth
    int side;
    int middle; // which end lies half way round a corner: +1 the last point, -1 the first, 0 neither
};

// `open` marks the segments of the path that carry no curb: those inside a junction outline and on a crossing.
void sidewalk(Builder& b, const Value& road, AssetGeometry& asset, const Polygon& path, float half,
              float extension, const std::vector<Junction>& junctions, const std::vector<char>& open,
              const std::vector<Kerb>& kerbs) {
    const auto& t = b.tile;
    auto concrete = b.material("driveway_concrete", B::CastConcrete);
    std::vector<Vec2> aprons;
    Mesh slabs, curb;
    auto pave = [&](const Strip& strip) {
        reserve_strip(b, b.paving, strip);
        reserve_strip(b, b.near.hard, strip);
    };
    for (auto& entry : road.items("aprons")) {
        auto endpoints = points(entry.as<Value::Array>(), "apron");
        Vec2 start = endpoints.front(), end = endpoints.back();
        Vec2 d = unit(end - start);
        Vec2 across = left(d);
        end += d * .10f;
        aprons.push_back(end);
        pave({start, end, 1.63f});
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
                auto run = geom_ops::sweep_profile(kCurb, knots, {.steps_per_span = 2,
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
            if (open[i]) {
                flush();
                continue;
            }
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
            Vec2 begin = a + na * kWalkNear, end = c + nc * kWalkNear;
            Vec2 gap = unit(end - begin) * .004f;
            Vec2 corners[]{begin + gap, end - gap, end + nc * 1.24f - gap, begin + na * 1.24f + gap};
            pave({begin + na * .62f, end + nc * .62f, .62f});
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
        for (auto& kerb : kerbs) {
            if (kerb.side != sign) continue;
            auto& line = kerb.line;
            size_t n = line.size();
            // The curb drops half way round a corner for people on foot.
            float s = 0, total = run_length(line);
            for (size_t i = 0; i < n; ++i) {
                if (i) s += length(line[i] - line[i - 1]);
                float away = !walk || !kerb.middle ? INFINITY : kerb.middle > 0 ? total - s : s;
                knots.push_back({xyz(line[i], t.elevation(line[i]) + .027f), {1, .065f + .935f * smoothstep(.5f, 1.3f, away)}});
            }
            // The outside lies on the left of a sweep. flush() turns the right side of the road around.
            if (sign == 1) std::reverse(knots.begin(), knots.end());
            flush();
            if (!walk) continue;
            Vec2 inner = line[0] + kerb.out[0] * kWalkNear, outer = line[0] + kerb.out[0] * kWalkFar;
            for (size_t i = 1; i < n; ++i) {
                // Inside a tight turn an edge would run backward, so it waits at a point until the turn is over.
                auto next = [&](Vec2 from, float d) {
                    Vec2 to = line[i] + kerb.out[i] * d;
                    return dot(to - from, line[i] - line[i - 1]) > 0 ? to : from;
                };
                Vec2 q[]{inner, outer, next(outer, kWalkFar), next(inner, kWalkNear)};
                outer = q[2];
                inner = q[3];
                if (length(q[2] - q[1]) + length(q[3] - q[0]) < 1e-3f) continue;
                pave({(q[0] + q[1]) * .5f, (q[2] + q[3]) * .5f, .62f});
                Vec3 p[4];
                for (int k = 0; k < 4; ++k) p[k] = xyz(q[k], t.elevation(q[k]) + .076f);
                quad(slabs, p[0], p[1], p[2], p[3], concrete, 14);
                for (int k = 0; k < 4; ++k) {
                    auto u = p[k], v = p[(k + 1) % 4];
                    quad(slabs, u - Vec3{0,0,.21f}, v - Vec3{0,0,.21f}, v, u, concrete, 14);
                }
            }
        }
    }
    if (!slabs.empty()) asset.meshes.push_back(std::move(slabs));
    if (!curb.empty()) asset.meshes.push_back(std::move(curb));
}
} // namespace

namespace {
// The road that paves a junction, or 0 where all of them are ground.
uint32_t paved_lead(const Builder& b, const JunctionSpec& junction) {
    for (auto id : junction.roads)
        if (b.road_specs.at(id).surface == RoadSurface::Draped) return id;
    return 0;
}

// A tile may map a dirt road as road.surface, which the renderer draws as asphalt with a hard outline. Under a ground
// road the class goes back to soil, whose border with the turf wanders.
template <class Distance> void bare_earth(Builder& b, Vec2 lo, Vec2 hi, Distance distance) {
    auto& shared = b.tile.scene.terrain.terrain_raster;
    if (!shared || shared->landcover.empty()) return;
    auto& r = const_cast<TerrainRaster&>(*shared); // made by terrain() for this tile alone
    Vec2 size = r.max_xy - r.min_xy, cell{size.x / (r.landcover_cols - 1), size.y / (r.landcover_rows - 1)};
    float slack = 1.5f * std::max(cell.x, cell.y);
    int x0 = std::max(0, int((lo.x - slack - r.min_xy.x) / cell.x)), x1 = std::min(r.landcover_cols - 1, int((hi.x + slack - r.min_xy.x) / cell.x) + 1);
    int y0 = std::max(0, int((r.max_xy.y - hi.y - slack) / cell.y)), y1 = std::min(r.landcover_rows - 1, int((r.max_xy.y - lo.y + slack) / cell.y) + 1);
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            auto& code = r.landcover[size_t(y) * r.landcover_cols + x];
            if (code == 5 && distance({r.min_xy.x + x * cell.x, r.max_xy.y - y * cell.y}) < slack) code = 1;
        }
}
void bare_earth(Builder& b, const Polygon& line, float half) {
    for (size_t i = 1; i < line.size(); ++i) {
        Strip bed{line[i - 1], line[i], half};
        bare_earth(b, bed.lo(), bed.hi(), [&](Vec2 p) { return bed.distance(p); });
    }
}
} // namespace

void build_road(Builder& builder, const Value& v, InstanceMeta& meta, RoadNetwork& roads) {
    auto& t = builder.tile;
    const auto& spec = builder.road_specs.at(meta.instance_id);
    const bool draped = spec.surface == RoadSurface::Draped;
    float width = positive(v.get("width_m", 7.f), "width_m");
    auto line = points(v, "points_xy");
    auto surveyed = line;
    Vec2 origin = line.front();
    // Junctions with an outline of their own. Paved ones are laid by their first paved road, and the others end there.
    struct Meeting {
        Polygon outline;
        Triangles faces;
        std::vector<float> mouths; // chainages of this road
        bool lead;
    };
    std::vector<Meeting> meetings;
    if (draped)
        for (auto& junction : builder.junctions) {
            if (std::find(junction.roads.begin(), junction.roads.end(), meta.instance_id) == junction.roads.end()) continue;
            auto& m = meetings.emplace_back();
            m.outline = counterclockwise(junction.outline);
            m.faces = triangulate(m.outline);
            m.mouths = crossings(surveyed, m.outline);
            m.lead = paved_lead(builder, junction) == meta.instance_id;
        }
    std::vector<float> stops;
    for (auto& span : spec.spans) stops.insert(stops.end(), {span.s0, span.s1});
    for (auto& m : meetings) stops.insert(stops.end(), m.mouths.begin(), m.mouths.end());
    if (!stops.empty()) add_stations(line, stops);
    extend_ends(t, line, width);
    const auto [path, chainage] = trace(line, width, -length(origin - line.front()));
    auto road = v.get("road_class", "");
    bool residential = road == "residential";
    bool local = road == "footway" || road == "path" || road == "cycleway" || road == "steps" ||
                 road == "pedestrian" || road == "service" || road == "sidewalk" || road == "driveway";
    auto name = v.get("material", "asphalt_weathered");
    bool paving = local && (name == "driveway_concrete" || name == "cast_concrete" ||
                            name == "weathered_concrete");
    bool collector = !local && !residential && marked_road(v);
    bool curb = (residential || collector) && width >= 5 && name == "asphalt_weathered" && v.get("curb", "") != "no";
    float margin = residential ? .25f : .48f;
    float pavement = !draped ? 0 : local ? .018f : .025f; // lift over the DEM
    float half = width / 2;
    bool unpaved = name == "gravel_road" || name == "sierra_soil";
    // Gravel and dirt wide enough for a vehicle carry two wheel tracks whatever the road class.
    bool tracks = !local || (unpaved && width >= 2.3f);
    float verge = draped && !local && !curb && t.passes.architectural_detail ? margin : 0;
    auto& near = builder.near;
    builder.lanes.push_back({meta.instance_id, half, verge, pavement, unpaved, name == "gravel_road", tracks});
    // Bridges and fords are built apart from the road. A culvert runs under it.
    std::vector<char> carried(path.size() + 1), open(path.size() + 1);
    for (size_t i = 1; i < path.size(); ++i) {
        float s = .5f * (chainage[i - 1] + chainage[i]);
        Vec2 middle = (path[i - 1] + path[i]) * .5f;
        for (auto& span : spec.spans) carried[i] |= span.kind != SpanKind::Culvert && s > span.s0 && s < span.s1;
        open[i] = carried[i] || std::any_of(meetings.begin(), meetings.end(), [&](auto& m) { return inside(m.outline, middle); });
    }
    if (!draped) bare_earth(builder, line, half);
    for (size_t i = 1; i < path.size(); ++i) {
        Strip bed{path[i - 1], path[i], half, i == 1 || carried[i - 1], i + 1 == path.size() || carried[i + 1]};
        Strip outer = bed;
        outer.half += local ? 0.f : margin;
        reserve_strip(builder, builder.paving, {outer.a, outer.b, outer.half});
        if (carried[i]) continue;
        if (!unpaved) reserve_strip(builder, near.hard, outer);
        if (!near.road.empty())
            around(builder, bed.lo(), bed.hi(), kBand, [&](size_t k, Vec2 p) {
                float d = bed.distance(p);
                if (d >= near.road[k]) return;
                near.road[k] = d;
                near.lane[k] = int(builder.lanes.size()) - 1;
            });
    }
    auto carry = [&](MaterialId surface, float walk) {
        for (auto& span : spec.spans) {
            auto station = [&](float s) {
                size_t i = size_t(std::lower_bound(chainage.begin(), chainage.end(), s) - chainage.begin());
                i = std::clamp<size_t>(i, 1, path.size() - 1);
                return path[i - 1] + (path[i] - path[i - 1]) * saturate((s - chainage[i - 1]) / std::max(1e-6f, chainage[i] - chainage[i - 1]));
            };
            bool rough = unpaved && (road == "track" || road == "path" || road == "driveway");
            Crossing crossing(builder, {meta.instance_id, half, walk, !unpaved, collector, rough, surface}, station(span.s0), station(span.s1));
            if (span.kind == SpanKind::Bridge) crossing.bridge();
            else if (span.kind == SpanKind::Culvert) crossing.culvert();
            else crossing.ford();
        }
    };
    if (!draped) {
        for (size_t i = 1; i < path.size(); ++i) meta.area_m2 += width * length(path[i] - path[i - 1]);
        carry(builder.material(name, B::GravelRoad), 0);
        return;
    }
    auto& asset = builder.asset(meta.kind);
    auto& m = asset.meshes.emplace_back();
    auto surface = builder.material(name, B::AsphaltWeathered);
    if (t.passes.materials) {
        Vec3 gain(1);
        float nir_scale = v.get("road_nir_scale", 1.f);
        if (name == "asphalt_weathered") {
            const auto& spectrum = t.scene.materials.get(surface).reflectance;
            gain = Vec3{.059f, .058f, .056f} / vmax(spectrum.to_linear_srgb(), Vec3(.01f));
            if (!v.find("road_nir_scale")) nir_scale = dot(gain, {.2126f, .7152f, .0722f});
        }
        surface = builder.tinted(surface, v, "road_tint", meta.instance_id, gain, nir_scale);
    }
    auto shoulder = residential ? builder.material("driveway_concrete", B::CastConcrete)
                                : builder.material("gravel_road", B::GravelRoad);
    Mesh paint;
    std::vector<Junction> junctions;
    auto white = builder.material("edge_paint", B::LimeMortar);
    auto yellow = builder.material("road_paint", B::LimeMortar);
    auto stop_at = [&](float mouth, bool first) {
        // Behind the crossing on foot, on the right of a driver who faces the junction
        float sign = first ? 1.f : -1.f, s = mouth + sign * .9f;
        size_t i = size_t(std::lower_bound(chainage.begin(), chainage.end(), s) - chainage.begin());
        if (i == 0 || i >= path.size()) return;
        Vec2 toward = unit(path[i] - path[i - 1]) * sign, n = left(toward);
        Vec2 at = path[i - 1] + (path[i] - path[i - 1]) * ((s - chainage[i - 1]) / (chainage[i] - chainage[i - 1]));
        auto bar = [&](float from, float to, float inner, float outer) {
            Vec2 a = at + toward * from, b = at + toward * to;
            drape(t, paint, {a + n * inner, b + n * inner, b + n * outer, a + n * outer}, pavement + .003f, white, 5);
        };
        if (curb && v.get("sidewalk", "") != "none")
            for (float edge : {0.f, 2.1f}) bar(edge, edge + .2f, -half + .3f, half - .3f);
        bar(3.4f, 3.8f, .15f, half - .32f);
    };
    if (t.passes.architectural_detail && (collector || (residential && width >= 5))) {
        for (size_t i = 0; i < surveyed.size(); ++i) {
            Vec2 p = surveyed[i];
            auto node = roads.nodes.find({p.x, p.y});
            if (node == roads.nodes.end()) continue;
            auto meeting = std::find_if(meetings.begin(), meetings.end(), [&](auto& m) { return inside(m.outline, p); });
            Vec2 segment = surveyed[i ? i - 1 : 1] - p;
            Vec2 toward = unit(segment);
            float stop = 0;
            for (auto arm : node->second) {
                float sine = std::abs(cross2(toward, arm.direction));
                if (arm.id == meta.instance_id || sine < .5f) continue;
                if (meeting == meetings.end()) junctions.push_back({p, arm.direction, arm.half / sine});
                if (arm.marked && residential) stop = std::max(stop, arm.half / sine);
            }
            if (stop > 0 && meeting != meetings.end()) {
                bool first = i == 0;
                if ((first || i + 1 == surveyed.size()) && !meeting->mouths.empty())
                    stop_at(first ? *std::max_element(meeting->mouths.begin(), meeting->mouths.end())
                                  : *std::min_element(meeting->mouths.begin(), meeting->mouths.end()), first);
                continue;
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
    // Leave a clear apron before an unconnected end. A tile cut or an
    // intermediate survey node is not a road termination.
    auto setback = [&](Vec2 p) {
        auto node = roads.nodes.find({p.x, p.y});
        if (node == roads.nodes.end() || node->second.size() != 1 ||
            std::min({p.x - t.min_xy.x, t.max_xy.x - p.x, p.y - t.min_xy.y, t.max_xy.y - p.y}) <= .05f) return 0.f;
        return std::min(.45f * width, .2f * (chainage.back() - chainage.front()));
    };
    float from = chainage.front() + setback(surveyed.front()), to = chainage.back() - setback(surveyed.back());
    Triangles holes;
    for (auto& meeting : meetings) {
        holes.insert(holes.end(), meeting.faces.begin(), meeting.faces.end());
        if (meeting.lead)
            for (auto& face : meeting.faces) meta.area_m2 += drape(t, m, face, pavement, surface, paving ? 14 : 5);
    }
    for (size_t i = 1; i < path.size(); ++i) {
        auto strip = [&](float l, float r, float z, MaterialId mat, PartId part, float track_half = 0) {
            auto a = path[i - 1], b = path[i], sa = side(i - 1), sb = side(i);
            Polygon band{a + sa * l, b + sb * l, b + sb * r, a + sa * r};
            if (meetings.empty()) return drape(t, m, band, z, mat, part, a, b, track_half);
            float area = 0;
            for (auto& piece : subtract(band, holes)) area += drape(t, m, piece, z, mat, part, a, b, track_half);
            return area;
        };
        if (carried[i]) {
            meta.area_m2 += width * length(path[i] - path[i - 1]);
            continue;
        }
        meta.area_m2 += strip(-half, half, pavement, surface, paving ? 14 : 5, tracks ? half : 0.f);
        if (t.passes.architectural_detail) {
            if (!local && !curb) {
                strip(-half - margin, -half, pavement, shoulder, residential ? 14 : 5);
                strip(half, half + margin, pavement, shoulder, residential ? 14 : 5);
            }
            if (!collector || open[i] || chainage[i] <= from || chainage[i - 1] >= to) continue;
            auto a = path[i - 1], b = path[i], sa = side(i - 1), sb = side(i);
            auto junction = [&](Junction j) { return length((a + b) * .5f - j.center) < j.half + .6f; };
            if (std::any_of(junctions.begin(), junctions.end(), junction)) continue;
            float span = chainage[i] - chainage[i - 1];
            float u = saturate((from - chainage[i - 1]) / span), v = saturate((to - chainage[i - 1]) / span);
            b = a + (b - a) * v;
            a += (path[i] - a) * u;
            sb = sa + (sb - sa) * v;
            sa += (side(i) - sa) * u;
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
    std::vector<Kerb> kerbs;
    for (auto& meeting : meetings) {
        // The mouths of this road are the edges of the outline that its centreline passes through.
        std::vector<std::pair<Vec2, Vec2>> own; // the right and left end of each, seen from inside
        for (size_t k = 0, j = meeting.outline.size() - 1; k < meeting.outline.size(); j = k++)
            if (!crossings(surveyed, {meeting.outline[j], meeting.outline[k], meeting.outline[j]}).empty())
                own.push_back({meeting.outline[j], meeting.outline[k]});
        auto side_of = [&](Vec2 p) {
            size_t near = 1;
            for (size_t i = 1; i < path.size(); ++i)
                if (length((path[i - 1] + path[i]) * .5f - p) < length((path[near - 1] + path[near]) * .5f - p)) near = i;
            return cross2(path[near] - path[near - 1], p - path[near - 1]) > 0 ? 1 : -1;
        };
        // The other end of the mouth that lies before or after a corner of the outline
        auto beside = [&](Vec2 corner, bool before) {
            size_t n = meeting.outline.size(), k = 0;
            while (k + 1 < n && length(meeting.outline[k] - corner) > 1e-4f) ++k;
            return meeting.outline[(k + (before ? n - 1 : 1)) % n];
        };
        // Whether the road of that mouth is paved
        auto kerbed = [&](Vec2 corner, bool before) {
            Vec2 middle = (corner + beside(corner, before)) * .5f;
            uint32_t owner = 0;
            float near = INFINITY;
            for (auto& [xy, arms] : roads.nodes)
                for (auto& arm : arms) {
                    Vec2 d = middle - Vec2{xy.first, xy.second};
                    float ahead = dot(d, arm.direction);
                    if (ahead < 0 || ahead >= near || std::abs(cross2(d, arm.direction)) > .25f) continue;
                    near = ahead;
                    owner = arm.id;
                }
            return !owner || builder.road_specs.at(owner).surface == RoadSurface::Draped;
        };
        for (auto& run : kerb_lines(meeting.outline)) {
            bool from = std::any_of(own.begin(), own.end(), [&](auto& m) { return length(m.second - run.front()) < 1e-4f; });
            bool to = std::any_of(own.begin(), own.end(), [&](auto& m) { return length(m.first - run.back()) < 1e-4f; });
            if (!from && !to) continue;
            auto line = spaced(run, .5f);
            size_t n = line.size(), first = 0, last = n - 1;
            Polygon out;
            for (size_t i = 0; i < n; ++i) out.push_back(left(unit(line[std::min(i + 1, n - 1)] - line[i ? i - 1 : 0])) * -1.f);
            out.front() = unit(run.front() - beside(run.front(), true));
            out.back() = unit(run.back() - beside(run.back(), false));
            // A run from mouth to mouth of this road goes around a turning head, or straight past a side road. Any other
            // is shared with the neighbour at the middle of the bend, unless that is dirt or gravel, which brings no kerb.
            if (from != to && kerbed(from ? run.back() : run.front(), to)) (from ? last : first) = bend(line);
            int middle = from && to ? 0 : from ? 1 : -1;
            auto part = [&](const Polygon& p) { return Polygon(p.begin() + first, p.begin() + last + 1); };
            kerbs.push_back({part(line), part(out), side_of(from ? run.front() : run.back()), middle});
        }
    }
    if (t.passes.architectural_detail && !local && !curb)
        for (auto& kerb : kerbs) {
            auto& edge = kerb.line;
            for (size_t i = 1; i < edge.size(); ++i) {
                auto out = [&](size_t k) { return edge[k] + kerb.out[k] * margin; };
                drape(t, m, {edge[i], edge[i - 1], out(i - 1), out(i)}, pavement, shoulder, residential ? 14 : 5);
            }
        }
    if (t.passes.architectural_detail && curb) {
        sidewalk(builder, v, asset, path, half, length(origin - line.front()), junctions, open, kerbs);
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
    carry(surface, curb && v.get("sidewalk", "") != "none" ? kWalkFar : 0);
}

// Paved outlines keep the ground cover off. On dirt and gravel the ground itself is the apron, so it joins the lanes.
void build_junctions(Builder& b) {
    for (auto& junction : b.junctions) {
        auto [lo, hi] = bounds(junction.outline);
        auto distance = [&](Vec2 p) { return outside(junction.outline, p); };
        reserve(b, b.paving, lo, hi, distance);
        if (paved_lead(b, junction)) {
            reserve(b, b.near.hard, lo, hi, distance);
            continue;
        }
        auto lane = std::find_if(b.lanes.begin(), b.lanes.end(), [&](auto& l) { return l.id == junction.roads.front(); });
        auto apron = *lane;
        apron.tracks = false; // wheels cross it every way
        b.lanes.push_back(apron);
        bare_earth(b, lo, hi, distance);
        if (b.near.road.empty()) continue;
        around(b, lo, hi, kBand, [&](size_t k, Vec2 p) {
            float d = distance(p);
            if (d >= b.near.road[k]) return;
            b.near.road[k] = d;
            b.near.lane[k] = int(b.lanes.size()) - 1;
        });
    }
}
} // namespace sierra::tile
