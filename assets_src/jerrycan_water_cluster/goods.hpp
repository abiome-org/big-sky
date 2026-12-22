#pragma once

// Shared kit for small goods: jerrycans, crates, tyres, sacks and the like. Each asset stays well under 2 MiB, so
// shape comes from a few thousand smooth-shaded triangles and wear comes from skins evaluated per hit.
//
// Axes: Z up, metres, grade at z = 0. +Y faces the user or the street, and -Y the wall a thing leans on.
// UVs are metres along a surface. On lofts v climbs from the foot, and flat caps use plan coordinates offset by kCap.

#include "sierra/structure_gen.hpp"

#include <dlfcn.h>
#include <numeric>

namespace goods {
using namespace sierra;
using structgen::Frame;
using structgen::safe_pow;
using B = BuiltinMaterial;
using D = MicroDetailType;
using M = MaterialId;

constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float kCap = 20;
constexpr float kRaised = 3; // added to v on parts that never touch the ground

inline float sqr(float x) { return x * x; }
inline Mat4 at(Vec3 p) { return Mat4::translation(p); }
inline Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }
inline Mat4 rx(float a) { return Mat4::rotation_x(a); }
inline Mat4 ry(float a) { return Mat4::rotation_y(a); }
inline Mat4 rz(float a) { return Mat4::rotation_z(a); }
// Frame whose Z axis runs from a to b.
inline Mat4 along(Vec3 a, Vec3 b) {
    Basis f = Basis::from_normal(b - a);
    return Mat4::from_basis(f.tangent, f.bitangent, f.normal, a);
}

// --- Skins --------------------------------------------------------------------------------------------------

struct Skin {
    Vec3 rgb{.2f};
    float nir = .2f, rough = .6f, metal = 0;
    Vec2 slope{}; // of the relief, along u and v
};

template <class F> struct Painted final : MaterialTextures {
    F paint;
    explicit Painted(F f) : paint(std::move(f)) {}
    TextureSample sample(const Vec2& uv) const override {
        Skin s = paint(uv);
        TextureSample t;
        t.albedo = clamp(s.rgb, .003f, .9f);
        t.nir = clampf(s.nir, .003f, .9f);
        t.roughness = clampf(s.rough, .05f, 1);
        t.metallic = s.metal;
        t.tangent_normal = normalize(Vec3{-s.slope.x, -s.slope.y, 1});
        t.has_albedo = t.has_nir = t.has_roughness = t.has_metallic = t.has_normal = true;
        return t;
    }
};

inline float noise(Vec2 p, float fu, float fv, float salt) { return gradient_noise({p.x * fu, p.y * fv, salt}); }
inline float cloud(Vec2 p, float f, float salt, int octaves = 4) { return fbm({p.x * f, p.y * f, salt}, octaves); }
inline float bump(float x, float centre, float half) { return 1 - smoothstep(.6f * half, half, std::abs(x - centre)); }

// Single-stroke lettering on a 4 x 6 grid, so a glyph is a handful of distances. Strokes are split by '|'.
inline std::string_view glyph(char c) {
    constexpr std::string_view letters[] = {
        "002640|1232", "00063645443303|3342413000", "4536160501103041", "00062644422000", "46060040|0333", "460600|0333",
        "45361605011030414323", "0006|4046|0343", "2026", "4641301001", "0006|4602|1340", "060040", "0006234640",
        "00064046", "103041453616050110", "00063645443303", "103041453616050110|2240", "00063645443303|2340",
        "453616050413334241301001", "2026|0646", "060110304146", "062046", "0610233046", "0046|0640", "062346|2320", "06460040"};
    constexpr std::string_view digits[] = {
        "103041453616050110", "152620", "05163645440040", "051636454433|23334241301001", "30360242", "460603334241301001",
        "36150301103041423303", "064610", "1304051636454433130201103041423313", "10314345361605041343"};
    if (c >= 'A' && c <= 'Z') return letters[c - 'A'];
    if (c >= '0' && c <= '9') return digits[c - '0'];
    return c == '-' ? "1333" : c == '/' ? "0046" : c == '.' ? "2021" : "";
}
inline float text_width(std::string_view s, float height) { return (s.size() * 5.6f - 1.6f) * height / 6; }
// Coverage of a line of text at p, measured from its lower left corner. `weight` is the stroke width in grid units.
inline float lettering(std::string_view s, Vec2 p, float height, float weight = .9f, float soft = .16f) {
    Vec2 g = p * (6 / height);
    if (g.y < -weight || g.y > 6 + weight) return 0;
    int k = int(std::floor((g.x + .8f) / 5.6f));
    if (k < 0 || k >= int(s.size())) return 0;
    g.x -= 5.6f * k;
    float best = 1e9f;
    auto strokes = glyph(s[k]);
    for (size_t i = 0; i + 3 < strokes.size(); i += 2) {
        if (strokes[i] == '|') ++i;
        if (i + 3 >= strokes.size() || strokes[i + 2] == '|') continue;
        Vec2 a{float(strokes[i] - '0'), float(strokes[i + 1] - '0')}, b{float(strokes[i + 2] - '0'), float(strokes[i + 3] - '0')};
        Vec2 d = b - a, r = g - a;
        best = std::min(best, length(r - d * saturate(dot(r, d) / std::max(1e-6f, dot(d, d)))));
    }
    return 1 - smoothstep(.5f * weight - soft, .5f * weight + soft, best);
}
inline float lettering_centred(std::string_view s, Vec2 p, Vec2 centre, float height, float weight = .9f, float soft = .16f) {
    return lettering(s, p - centre + Vec2{text_width(s, height) / 2, height / 2}, height, weight, soft);
}

// --- Lofts --------------------------------------------------------------------------------------------------

// A horizontal section: half extents, height, corner radius (negative for an ellipse) and centre.
struct Ring {
    float x, y, z, r = -1, cx = 0, cy = 0;
};
inline Ring disc(float radius, float z) { return {radius, radius, z}; }

struct LoftOptions {
    int sides = 24;
    float tint = 0;
    Vec2 uv{};           // offset, which gives twins their own wear
    float crease = .62f; // profile angle in radians above which an edge stays sharp
    std::function<Vec3(Vec3)> warp{};
};

struct SkinVertex {
    Vec3 p;
    Vec2 uv;
};

// A strip of `rows` x `cols` vertices facing dP/dcol x dP/drow. `closed` welds the first and last column.
inline Mesh strip(const std::vector<SkinVertex>& v, int cols, M mat, PartId part, bool closed) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    int rows = int(v.size()) / cols;
    for (auto& s : v) {
        m.positions.push_back(s.p);
        m.uvs.push_back(s.uv);
    }
    auto face = [&](uint32_t a, uint32_t b, uint32_t c) {
        Vec3 p = m.positions[a];
        if (length_sq(cross(m.positions[b] - p, m.positions[c] - p)) > 1e-16f) m.indices.insert(m.indices.end(), {a, b, c});
    };
    for (int j = 0; j + 1 < rows; ++j)
        for (int i = 0; i + 1 < cols; ++i) {
            uint32_t k = j * cols + i, b = k + cols;
            face(k, k + 1, b + 1);
            face(k, b + 1, b);
        }
    // Vertices of collapsed quads belong to no face, so sums are merged before they are normalised.
    m.normals.assign(m.positions.size(), {});
    for (size_t i = 0; i < m.indices.size(); i += 3) {
        uint32_t a = m.indices[i], b = m.indices[i + 1], c = m.indices[i + 2];
        Vec3 n = cross(m.positions[b] - m.positions[a], m.positions[c] - m.positions[a]);
        for (auto k : {a, b, c}) m.normals[k] += n;
    }
    for (int j = 0; j < rows; ++j) {
        auto row = m.normals.begin() + j * cols;
        bool point = true;
        for (int i = 1; i < cols; ++i) point &= length_sq(v[j * cols + i].p - v[j * cols].p) < 1e-10f;
        if (point) std::fill(row, row + cols, std::accumulate(row, row + cols, Vec3{}));
        else if (closed) row[0] = row[cols - 1] = row[0] + row[cols - 1];
    }
    for (auto& n : m.normals) n = length_sq(n) > 1e-22f ? normalize(n) : Z;
    geom_ops::compute_tangents(m);
    geom_ops::ensure_attrs(m);
    return m;
}

inline void loft(Frame f, std::vector<Ring> rings, M mat, const LoftOptions& o = {}) {
    bool boxy = std::any_of(rings.begin(), rings.end(), [](auto& r) { return r.r >= 0; });
    int corner = std::max(1, o.sides / 4), cols = boxy ? 4 * (corner + 1) + 1 : o.sides + 1;
    auto point = [&](const Ring& g, int i) {
        i %= cols - 1;
        Vec2 p;
        if (boxy) {
            int q = i / (corner + 1);
            float r = std::min({g.r < 0 ? 1e9f : g.r, g.x, g.y}), a = kHalfPi * (q + float(i % (corner + 1)) / corner);
            p = Vec2{(q == 0 || q == 3 ? 1 : -1) * (g.x - r), (q < 2 ? 1 : -1) * (g.y - r)} + Vec2{std::cos(a), std::sin(a)} * r;
        } else {
            float a = kTwoPi * i / o.sides;
            p = {g.x * std::cos(a), g.y * std::sin(a)};
        }
        return Vec3{p.x + g.cx, p.y + g.cy, g.z};
    };
    const Ring& widest = *std::max_element(rings.begin(), rings.end(), [](auto& a, auto& b) { return a.x + a.y < b.x + b.y; });
    std::vector<float> girth(cols), climb(rings.size());
    for (int i = 1; i < cols; ++i) girth[i] = girth[i - 1] + length(point(widest, i) - point(widest, i - 1));
    auto run = [&](size_t k) { // step of the profile, outward and up
        float out = rings[k].x - rings[k - 1].x, side = rings[k].y - rings[k - 1].y;
        return Vec2{std::abs(out) > std::abs(side) ? out : side, rings[k].z - rings[k - 1].z};
    };
    for (size_t k = 1; k < rings.size(); ++k) climb[k] = climb[k - 1] + length(run(k));
    auto flat = [&](size_t k) { return std::abs(run(k).y) < .3f * std::abs(run(k).x); };
    // v = 0 where the wall leaves the underside, whatever the size of the cap below it.
    size_t foot = 1;
    while (foot + 1 < rings.size() && flat(foot)) ++foot;
    for (float base = climb[foot - 1]; auto& c : climb) c -= base;
    for (size_t first = 0, last; first + 1 < rings.size(); first = last) {
        for (last = first + 1; last + 1 < rings.size(); ++last) {
            Vec2 a = run(last), b = run(last + 1);
            float turn = std::abs(std::atan2(a.x * b.y - a.y * b.x, dot(a, b)));
            if (turn > o.crease || flat(last) != flat(last + 1)) break;
        }
        bool plan = flat(last);
        std::vector<SkinVertex> v;
        for (size_t k = first; k <= last; ++k)
            for (int i = 0; i < cols; ++i) {
                Vec3 p = point(rings[k], i);
                Vec2 uv = plan ? Vec2{p.x, p.y + kCap} : Vec2{girth[i], climb[k]};
                v.push_back({o.warp ? o.warp(p) : p, uv + o.uv});
            }
        Mesh m = strip(v, cols, mat, f.part, true);
        if (!m.indices.empty()) f.add(m, o.tint);
    }
}
inline void turn(Frame f, std::initializer_list<Vec2> profile, M mat, const LoftOptions& o = {}) {
    std::vector<Ring> rings;
    for (Vec2 p : profile) rings.push_back(disc(p.x, p.y));
    loft(f, std::move(rings), mat, o);
}

// Rounded box standing on z = 0 of the frame.
inline void block(Frame f, Vec3 size, float radius, M mat, LoftOptions o = {}) {
    o.crease = std::max(o.crease, .9f);
    float x = size.x / 2, y = size.y / 2, r = std::min({radius, .49f * size.x, .49f * size.y, .49f * size.z}), e = .3f * r;
    loft(f, {{0, 0, 0, 0}, {x - r, y - r, 0, .3f * r}, {x - e, y - e, e, .8f * r}, {x, y, r, r}, {x, y, size.z - r, r},
             {x - e, y - e, size.z - e, .8f * r}, {x - r, y - r, size.z, .3f * r}, {0, 0, size.z, 0}}, mat, o);
}

// Point grid with metric UVs. `eval(u, v)` runs over the unit square.
template <class F> Mesh sheet(int nx, int ny, M mat, PartId part, Vec2 metres, Vec2 offset, F eval, bool closed = false) {
    std::vector<SkinVertex> v;
    v.reserve(size_t(nx + 1) * (ny + 1));
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            float u = float(i) / nx, w = float(j) / ny;
            v.push_back({eval(u, w), Vec2{u * metres.x, w * metres.y} + offset});
        }
    return strip(v, nx + 1, mat, part, closed);
}

// Straight round bar with UVs in metres. Set `caps` to 0 where both ends are buried in something.
inline void bar(Frame f, Vec3 a, Vec3 b, float radius, M mat, int sides = 10, float tint = 0, float taper = 1, int caps = 1) {
    float len = length(b - a), e = std::min(.25f * radius, .2f * len);
    Vec2 uv{17.3f * a.x + 3.1f * b.y, kRaised + std::abs(11.7f * a.y + 5.9f * b.x)};
    Ring low = disc(radius, e), high = disc(radius * taper, len - e);
    std::vector<Ring> rings = caps ? std::vector<Ring>{disc(0, 0), disc(radius - e, 0), low, high, disc(radius * taper - e, len), disc(0, len)} : std::vector<Ring>{low, high};
    loft(f.local(along(a, b)), rings, mat, {.sides = sides, .tint = tint, .uv = uv, .crease = 1.2f});
}

// Round section along a smooth curve through the points.
inline void tube(Frame f, std::span<const Vec3> path, float radius, M mat, int sides = 8, int steps = 4, float tint = 0) {
    std::vector<Vec2> section;
    for (int i = 0; i < sides; ++i) section.push_back(Vec2{std::cos(kTwoPi * i / sides), std::sin(kTwoPi * i / sides)} * radius);
    std::vector<SweepKnot> knots;
    for (Vec3 p : path) knots.push_back({p});
    auto m = geom_ops::sweep_profile(section, knots, {.steps_per_span = steps, .cap_ends = true, .material = mat, .part = f.part});
    for (auto& uv : m.uvs) uv.y += kRaised;
    f.add(m, tint);
}
inline void tube(Frame f, std::initializer_list<Vec3> path, float radius, M mat, int sides = 8, int steps = 4, float tint = 0) {
    tube(f, std::span(path.begin(), path.size()), radius, mat, sides, steps, tint);
}
// Any closed counterclockwise section along a curve.
inline void sweep(Frame f, std::initializer_list<Vec2> section, std::initializer_list<Vec3> path, M mat, Vec3 up = Z, int steps = 4, float tint = 0) {
    std::vector<SweepKnot> knots;
    for (Vec3 p : path) knots.push_back({p});
    f.add(geom_ops::sweep_profile(std::span(section.begin(), section.size()), knots,
                                  {.up = up, .steps_per_span = steps, .cap_ends = true, .material = mat, .part = f.part}), tint);
}

// Sawn board or batten from a to b. The arrises share normals with the faces, which reads as a worn edge. v runs
// along the grain. `bow` lifts the middle.
inline void board(Frame f, Seed key, Vec3 a, Vec3 b, float width, float thick, M mat, Vec3 up = Z, float bow = 0) {
    Rng r(key);
    Vec2 uv;
    uv.x = r.range(0, 40);
    uv.y = r.range(0, 40);
    float tint = r.range(-.55f, .55f);
    float len = length(b - a), w = width / 2, h = thick / 2, e = std::min(.22f * thick, .004f);
    Vec3 dir = (b - a) / len, side = cross(up, dir);
    side = length_sq(side) < 1e-6f ? normalize(cross(std::abs(dir.x) < .9f ? X : Y, dir)) : normalize(side);
    Vec3 top = cross(dir, side);
    const Vec2 ring[]{{w, -h + e}, {w, h - e}, {w - e, h}, {-w + e, h}, {-w, h - e}, {-w, -h + e}, {-w + e, -h}, {w - e, -h}};
    const Vec2 face[]{{1, 0}, {1, 0}, {0, 1}, {0, 1}, {-1, 0}, {-1, 0}, {0, -1}, {0, -1}};
    const float girth[]{0, thick, thick, thick + width, thick + width, 2 * thick + width, 2 * thick + width, 2 * thick + 2 * width};
    int spans = bow != 0 ? 4 : 1;
    Mesh m;
    m.default_material = mat;
    m.default_part = f.part;
    auto push = [&](Vec2 q, float t, Vec3 n, Vec2 tex) {
        m.positions.push_back(a + dir * (t * len) + side * q.x + top * (q.y + bow * 4 * t * (1 - t)));
        m.normals.push_back(n);
        m.tangents.push_back(std::abs(dot(n, dir)) > .5f ? side : cross(dir, n));
        m.uvs.push_back(tex + uv);
    };
    for (int j = 0; j <= spans; ++j)
        for (int i = 0; i < 8; ++i) push(ring[i], float(j) / spans, side * face[i].x + top * face[i].y, {girth[i], len * j / spans});
    for (int j = 0; j < spans; ++j)
        for (uint32_t i = 0; i < 8; ++i) {
            uint32_t k = 8 * j, n = (i + 1) % 8;
            m.indices.insert(m.indices.end(), {k + i, k + n, k + 8 + n, k + i, k + 8 + n, k + 8 + i});
        }
    for (float end : {0.f, 1.f}) {
        uint32_t base = uint32_t(m.positions.size());
        for (Vec2 q : ring) push(q, end, end > 0 ? dir : -dir, {q.x + kCap, q.y});
        for (uint32_t i = 1; i < 7; ++i)
            m.indices.insert(m.indices.end(), {base, base + i + (end == 0), base + i + (end != 0)});
    }
    // side x top points against dir, so the winding above faces inward until it is flipped.
    if (dot(cross(side, top), dir) < 0)
        for (size_t i = 0; i < m.indices.size(); i += 3) std::swap(m.indices[i + 1], m.indices[i + 2]);
    geom_ops::ensure_attrs(m);
    f.add(m, tint);
}

struct SackShape {
    float length = .82f, width = .5f, height = .2f;
    float slump = .4f; // 0 taut .. 1 half empty
    int around = 24, along = 18;
};
// Filled sack lying along X with its underside near z = 0, sewn flat at both ends.
inline void sack(Frame f, Seed key, const SackShape& s, M mat, float tint = 0) {
    Rng r(key);
    Vec3 n = r.unit_sphere() * 31;
    Vec2 uv{s.length * r.range_int(0, 30), 0}; // whole lengths keep the print in place
    float lean = r.range(-.12f, .12f);
    f.add(sheet(s.along, s.around, mat, f.part, {s.length, 2 * (s.width + s.height)}, uv,
                [&](float u, float w) {
                    float e = 2 * u - 1, th = -kTwoPi * w;
                    float full = safe_pow(1 - safe_pow(std::abs(e), 3.2f), .5f), wide = lerpf(.8f, 1, safe_pow(full, .6f));
                    float c = std::cos(th), q = std::sin(th);
                    float cy = std::copysign(safe_pow(std::abs(c), .72f), c), cz = std::copysign(safe_pow(std::abs(q), .85f), q);
                    Vec3 d{e * 2.1f, cy * 1.4f, cz};
                    float sag = 1 + s.slump * (.55f * gradient_noise(d + n) + .2f * gradient_noise(d * 2.7f + n));
                    // Folds gather towards the seams.
                    float fold = .012f * s.slump * gradient_noise({e * 1.5f, th * 5, n.x}) * smoothstep(.35f, 1, std::abs(e));
                    float z = s.height * (.5f + .5f * cz * full * sag);
                    z = std::max(z, .012f * (1 - full)) + fold;
                    return Vec3{.5f * s.length * e * (1 - .03f * cy * cy), (.5f * s.width * wide * cy) * (.96f + .1f * (sag - 1)) + lean * .06f * e, z};
                }, false), tint);
}

// Tyre lying flat with its foot at z = 0. The skin draws the lugs from v, which runs over the carcass.
inline void tyre(Frame f, float outer, float width, M mat, int sides = 40, Vec2 uv = {}, float tint = 0) {
    float bead = outer * .62f, h = width / 2, shoulder = outer - .02f - .06f * width;
    std::vector<Ring> rings;
    for (Vec2 p : {Vec2{bead + .012f, h - .7f * h}, Vec2{bead, h - .62f * h}, Vec2{bead + .01f, h - .78f * h}, Vec2{lerpf(bead, outer, .35f), h - .99f * h},
                   Vec2{lerpf(bead, outer, .62f), 0}, Vec2{shoulder - .012f, .05f * h}, Vec2{shoulder + .008f, .16f * h}, Vec2{outer, .4f * h},
                   Vec2{outer + .003f, h}, Vec2{outer, 1.6f * h}, Vec2{shoulder + .008f, 1.84f * h}, Vec2{shoulder - .012f, 1.95f * h},
                   Vec2{lerpf(bead, outer, .62f), 2 * h}, Vec2{lerpf(bead, outer, .35f), 1.99f * h}, Vec2{bead + .01f, 1.78f * h},
                   Vec2{bead, 1.62f * h}, Vec2{bead + .012f, 1.7f * h}})
        rings.push_back(disc(p.x, p.y));
    loft(f, rings, mat, {.sides = sides, .tint = tint, .uv = uv, .crease = 1.4f});
    // The carcass is open towards the rim, so its inner wall shows.
    loft(f, {disc(bead + .012f, 1.7f * h), disc(outer - .035f, 1.78f * h), disc(outer - .016f, h), disc(outer - .035f, .22f * h), disc(bead + .012f, .3f * h)},
         mat, {.sides = sides, .tint = tint - .3f, .uv = uv + Vec2{0, 5}, .crease = 2.f});
}
// Distance over the carcass at which the tread starts and ends, for `tyre` of the same size.
inline Vec2 tread_span(float outer, float width) {
    float bead = outer * .62f, h = width / 2, s = outer - .02f - .06f * width, wall = length(Vec2{.012f, .08f * h}) + length(Vec2{.01f, .16f * h});
    wall += length(Vec2{lerpf(bead, outer, .35f) - bead - .01f, .21f * h}) + .27f * (outer - bead) + (s - .012f - lerpf(bead, outer, .62f)) + .02f;
    return {wall, wall + length(Vec2{outer - s - .008f, .24f * h}) * 2 + 1.2f * h};
}

// --- Asset under construction -------------------------------------------------------------------------------

class Kit {
public:
    Kit(AssetGeometry& asset, const char* name, const char* category, Seed s, const EnvState& e)
        : out(asset), seed(s), env(e), wear(saturate(.6f * e.weathering + .4f * e.age)), materials(asset) {
        out = {};
        out.asset_name = name;
        out.category = category;
        out.terrain_hint = {.patch_radius = 9, .slope_deg = 1.5f, .relief_amplitude = .05f, .ground_material = mat_id(B::SierraSoil),
                            .accent_material = mat_id(B::SierraSoil), .accent_radius = 3, .scatter_grass = false, .grass_density = .15f};
        // A viewer may close the module while the skins, whose code lives in it, are still in use.
        static const int anchor = 0;
        if (Dl_info info; dladdr(&anchor, &info) && info.dli_fname) dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE);
    }
    Kit(const Kit&) = delete;
    Kit& operator=(const Kit&) = delete;

    AssetGeometry& out;
    const Seed seed;
    const EnvState env;
    const float wear;
    structgen::MaterialKit materials;

    PartId part(const char* name, const char* semantic) { return out.register_part(name, semantic); }
    Frame group(const char* name, PartId id) {
        Mesh& m = groups_.emplace_back();
        m.name = name;
        return {m, id};
    }
    // A model used several times. `draw(Frame)` builds it once.
    template <class Draw> size_t model(const char* name, PartId id, Draw draw) {
        Prototype p;
        p.name = name;
        draw(Frame{p.meshes.emplace_back(), id});
        out.instances.push_back({out.add_prototype(std::move(p)), {}, {}});
        return out.instances.size() - 1;
    }
    void put(size_t model, const Mat4& xf, Vec3 tint = Vec3(1), M material = 0) {
        InstanceState s;
        s.tint_scale = tint;
        s.material_override = material;
        out.instances[model].add(xf, s);
    }
    CurveSet& strands(const char* name, PartId id, M mat, CurveSet::CurveType type = CurveSet::CurveType::RoundBSpline) {
        CurveSet& c = out.curves.emplace_back();
        c.name = name;
        c.type = type;
        c.material = mat;
        c.part = id;
        return c;
    }

    template <class F> M skin(const std::string& name, B base, Vec3 rgb, float nir, float rough, F paint) {
        M id = materials.finish(base, name, rgb, nir, rough);
        materials.tune(id, [&](PhysicalMaterial& m) {
            m.mat_class = MaterialClass::OpaqueDielectric;
            m.micro_detail = D::None;
            m.transmittance = Spectrum12(0.f);
            m.weathering_tint = {.15f, .115f, .078f};
            m.moisture_darkening = .22f;
            m.metallic = 0;
            m.textures = std::make_shared<Painted<F>>(std::move(paint));
        });
        return id;
    }
    float salt(std::string_view name) const { return 90 * hash_float(uint32_t(seed.child(name).value)); }

    // Polyethylene and other moulded plastic: bleached on top, scuffed, with earth in the lower part.
    M plastic(const std::string& name, Vec3 rgb, float nir, float gloss = .42f, float grime = 1) {
        float s = salt(name), w = wear;
        return skin(name, B::DarkInterior, rgb, nir, gloss, [=](Vec2 p) {
            float fade = saturate(.35f + 1.1f * cloud(p, 3.1f, s)) * w, scuff = smoothstep(.34f, .5f, noise(p, 260, 34, s + 3)) * smoothstep(-.1f, .4f, cloud(p, 6, s + 9));
            float foot = p.y < kCap / 2 ? std::exp(-std::max(0.f, p.y) / .07f) : 0;
            float dirt = grime * saturate((.42f * w + .8f * foot) * (.75f + 1.8f * cloud(p, 9, s + 5)) + .35f * w * cloud(p, 2.3f, s + 7));
            // Dust and bleaching stand out far more on a dark polymer, which holds less of both.
            float hold = lerpf(.35f, 1, smoothstep(.01f, .12f, luminance(rgb)));
            Vec3 c = lerp(rgb, rgb * .85f + Vec3{.07f, .067f, .058f} * hold, .5f * fade);
            c = lerp(c, c * .6f + Vec3{.2f, .19f, .17f} * hold, .5f * scuff * w);
            dirt *= .8f * hold;
            return Skin{lerp(c, {.15f, .106f, .066f}, dirt), lerpf(nir, .21f, dirt), gloss + .3f * fade + .4f * dirt, 0,
                        {.05f * noise(p, 28, 28, s + 2), .05f * noise(p, 28, 28, s + 4)}};
        });
    }
    // Creased polyethylene film. Facets, not bumps, catch the light.
    M film(const std::string& name, Vec3 rgb, float nir, float dirt) {
        float s = salt(name);
        return skin(name, B::DarkInterior, rgb, nir, .38f, [=](Vec2 p) {
            Vec2 a = worley_noise({p.x * 17, p.y * 17, s}), b = worley_noise({p.x * 43, p.y * 29, s + 1});
            float grime = saturate(dirt * (.5f + 1.6f * cloud(p, 7, s + 2))), crease = saturate(1 - 5 * (a.y - a.x));
            Vec3 c = lerp(rgb * (1 + .3f * crease + .15f * noise(p, 30, 30, s + 3)), {.13f, .098f, .064f}, grime);
            return Skin{c, lerpf(nir, .2f, grime), .36f + .5f * grime, 0, {.9f * (a.x - .35f) + .5f * (b.x - .35f), .9f * noise(p, 21, 21, s + 4) + .4f * noise(p, 60, 60, s + 5)}};
        });
    }
    // Paint over mild steel. `rust` runs from 0 to 1. Oxide starts at chips and runs down from them.
    M enamel(const std::string& name, Vec3 rgb, float nir, float rust, float gloss = .38f) {
        float s = salt(name);
        return skin(name, B::DarkPaintedWood, rgb, nir, gloss, [=](Vec2 p) {
            float chips = cloud(p, 13, s) + .5f * noise(p, 75, 75, s + 1), broad = cloud(p, 2.6f, s + 2), run = noise(p, 55, 3.2f, s + 3);
            float bare = smoothstep(.55f, .63f, rust + .8f * chips + .5f * broad);
            float halo = smoothstep(.3f, .7f, rust + .6f * chips + .5f * broad + .35f * run);
            float dust = saturate(.25f + .8f * broad) * .35f;
            Vec3 c = rgb * (1 + .3f * broad) + Vec3(.02f * rust);
            c = lerp(c, {.19f, .085f, .035f}, .55f * halo);
            Vec3 oxide = lerp({.072f, .032f, .019f}, {.2f, .085f, .032f}, smoothstep(-.4f, .5f, noise(p, 40, 40, s + 4) + run));
            c = lerp(lerp(c, oxide, bare), {.17f, .125f, .082f}, dust);
            return Skin{c, lerpf(nir, .17f, std::max(bare, .5f * halo)), lerpf(gloss + .25f * halo, .9f, bare) + .2f * dust, 0,
                        {.1f * bare * noise(p, 120, 120, s + 6), .1f * bare * noise(p, 120, 120, s + 7)}};
        });
    }
    // Bare or zinc-coated steel, from bright through dull to scaled.
    M steel(const std::string& name, float rust, Vec3 rgb = {.31f, .315f, .31f}) {
        float s = salt(name);
        return skin(name, B::GalvanizedSteel, rgb, .3f, .45f, [=](Vec2 p) {
            float broad = cloud(p, 5, s), fine = noise(p, 90, 90, s + 1), run = noise(p, 60, 4, s + 2);
            float k = smoothstep(.25f, .75f, rust + .55f * broad + .25f * fine + .25f * run);
            Vec3 oxide = lerp({.06f, .028f, .018f}, {.215f, .092f, .036f}, saturate(.45f + 1.1f * noise(p, 34, 34, s + 3) + .4f * fine));
            return Skin{lerp(rgb * (1 + .22f * broad + .14f * fine), oxide, k), lerpf(.32f, .18f, k), lerpf(.4f + .15f * broad, .9f, k), .85f * (1 - k),
                        {.09f * k * fine + .03f * broad, .09f * k * noise(p, 95, 95, s + 5)}};
        });
    }
    M timber(const std::string& name, Vec3 rgb, float nir = .32f, float grey = -1) {
        float s = salt(name), w = grey < 0 ? wear : grey;
        rgb = rgb * .74f;
        return skin(name, B::WeatheredTimber, rgb, nir, .82f, [=](Vec2 p) {
            float warp = noise(p, 9, 1.4f, s), grain = noise({p.x + .02f * warp, p.y}, 170, 2.6f, s + 1), fine = noise(p, 520, 9, s + 2);
            Vec2 k = worley_noise({p.x * 8 + .5f * warp, p.y * 1.7f, s + 3});
            float knot = 1 - smoothstep(.05f, .15f, k.x), check = smoothstep(.42f, .55f, noise(p, 210, 1.3f, s + 5)) * w;
            Vec3 c = rgb * (.68f + .62f * grain + .34f * fine + .26f * warp);
            c = lerp(c, Vec3(luminance(rgb) * .66f) * Vec3{1, .94f, .84f} * (1 + .75f * grain + .45f * fine), .7f * w * saturate(.75f + warp));
            c = lerp(c, rgb * Vec3{.32f, .24f, .2f}, std::max(.75f * knot, .8f * check));
            if (p.x > kCap - 2 && p.y < 45 && p.x < kCap + 2) c *= .8f;
            return Skin{c, nir * (1 - .5f * std::max(knot, check)), .82f, 0, {.22f * grain + .2f * fine + .35f * check, 0}};
        });
    }
    // Woven polypropylene, printed on top of a `sack` of the given shape.
    M weave(const std::string& name, Vec3 rgb, float nir, Vec3 ink, std::string label, const SackShape& shape = {}) {
        float sack_length = shape.length, crown = 1.5f * (shape.width + shape.height);
        float s = salt(name), w = wear;
        return skin(name, B::DarkInterior, rgb, nir, .62f, [=](Vec2 p) {
            float tape = 420, du = std::sin(p.x * tape), dv = std::sin(p.y * tape), over = du * dv;
            float dirt = saturate(.32f * w + .8f * cloud(p, 5, s) * w + .25f * cloud(p, 21, s + 2));
            Vec3 c = rgb * (1 + .07f * over);
            float print = 0;
            if (!label.empty()) {
                Vec2 q{p.x - (std::floor(p.x / sack_length) + .5f) * sack_length, p.y - crown};
                print = lettering_centred(label, q, {0, .02f}, .075f, 1.1f);
                for (float y : {-.055f, -.075f, .1f}) print = std::max(print, bump(q.y, y, .006f) * float(std::abs(q.x) < .3f * sack_length));
            }
            print *= .85f - .5f * w * smoothstep(0, .4f, cloud(p, 26, s + 4));
            c = lerp(lerp(c, ink, print), {.16f, .118f, .078f}, .7f * dirt);
            return Skin{c, lerpf(lerpf(nir, .25f, print), .2f, .7f * dirt), .6f + .3f * dirt, 0, {.16f * std::cos(p.x * tape) * dv, .16f * du * std::cos(p.y * tape)}};
        });
    }
    M rubber(const std::string& name, float outer, float width, float dust = .35f) {
        float s = salt(name);
        Vec2 tread = tread_span(outer, width);
        return skin(name, B::DarkInterior, {.026f, .025f, .024f}, .036f, .8f, [=](Vec2 p) {
            float t = (p.y - tread.x) / (tread.y - tread.x), grime = saturate(dust + .9f * cloud(p, 7, s) + .2f * cloud(p, 30, s + 1));
            Skin k{{.026f, .025f, .024f}, .036f, .78f};
            if (t > 0 && t < 1) {
                // Three ribs with staggered sipes.
                float rib = t * 4, cross = p.x / .032f + .5f * std::floor(rib) + .35f * std::sin(rib * 3), wall = std::abs(rib - std::round(rib));
                float groove = std::max(1 - smoothstep(.07f, .13f, wall), (1 - smoothstep(.08f, .16f, std::abs(cross - std::round(cross)))) * float(t < .3f || t > .7f));
                k.rgb = lerp(k.rgb * 1.5f, Vec3{.008f, .0078f, .0075f}, groove);
                k.slope.y = .5f * groove * (rib > std::round(rib) ? 1 : -1);
                grime *= 1 - .5f * groove;
            } else if (t > -.35f && t < 1.35f) {
                float ring = t < 0 ? -t : t - 1;
                k.slope.y = .25f * bump(ring, .12f, .03f) + .2f * bump(ring, .27f, .02f);
                k.rough = .62f;
            }
            k.rgb = lerp(k.rgb, {.13f, .094f, .06f}, .38f * grime);
            k.nir = lerpf(k.nir, .19f, .38f * grime);
            k.rough += .2f * grime;
            return k;
        });
    }
    // Woven or knitted cloth that lets light through. `stripe` alternates along u, or along v when negative.
    M cloth(const std::string& name, Vec3 rgb, Vec3 second = Vec3(-1), float stripe = .04f, float nir = .5f) {
        float s = salt(name), w = wear;
        M id = skin(name, B::DarkInterior, rgb, nir, .9f, [=](Vec2 p) {
            float axis = stripe > 0 ? p.x : p.y, k = second.x < 0 ? 0 : smoothstep(-.12f, .12f, std::sin(kPi * axis / std::abs(stripe)));
            float thread = std::sin(p.x * 1900) * std::sin(p.y * 1900), fade = cloud(p, 2.7f, s);
            Vec3 c = lerp(rgb, second.x < 0 ? rgb : second, k) * (1 + .1f * thread + .22f * fade);
            return Skin{lerp(c, {.17f, .13f, .09f}, saturate(.12f * w + .3f * w * cloud(p, 6, s + 2))), nir, .9f, 0, {.1f * noise(p, 60, 60, s + 1), .1f * noise(p, 60, 60, s + 3)}};
        });
        materials.tune(id, [&](PhysicalMaterial& m) {
            m.mat_class = MaterialClass::ThinFoliage;
            m.transmittance = Spectrum12::from_rgb_and_nir(rgb * .22f, .25f * nir);
            m.coat_weight = 0;
            m.combustibility = .7f;
        });
        return id;
    }
    // Aluminium cookware. Soot climbs from the foot.
    M cookware(const std::string& name, float soot) {
        float s = salt(name);
        return skin(name, B::GalvanizedSteel, {.52f, .52f, .51f}, .6f, .3f, [=](Vec2 p) {
            float k = p.y > kCap / 2 ? .1f : saturate(soot * 1.35f * (1 - smoothstep(.04f, .2f, p.y - .06f * cloud(p, 8, s))) + .25f * soot);
            float scratch = noise(p, 14, 520, s + 1);
            return Skin{lerp(Vec3{.52f, .52f, .51f} * (1 + .1f * scratch), {.018f, .016f, .014f}, k), lerpf(.58f, .03f, k), lerpf(.32f + .1f * scratch, .92f, k), 1 - k,
                        {.02f * noise(p, 25, 25, s + 2), .06f * scratch}};
        });
    }
    M plain(const std::string& name, B base, Vec3 rgb, float nir, float rough) { return materials.finish(base, name, rgb, nir, rough); }
    // Poured or cast concrete with the pits, stains and damp foot of outdoor work.
    M concrete(const std::string& name, Vec3 rgb = {.21f, .197f, .172f}, float damp = 0) {
        float s = salt(name), w = wear;
        return skin(name, B::WeatheredConcrete, rgb, .28f, .9f, [=](Vec2 p) {
            float broad = cloud(p, 2.1f, s), mid = cloud(p, 14, s + 1), grit = noise(p, 210, 210, s + 2), pit = smoothstep(.46f, .6f, noise(p, 135, 135, s + 3));
            float wet = smoothstep(.5f, .8f, damp + .5f * broad + .15f * mid), stain = saturate(.35f * w + .9f * broad + .5f * noise(p, 13, .9f, s + 6));
            float splash = p.y < kCap / 2 && p.y > -1 ? std::exp(-std::max(0.f, p.y) / .11f) : 0;
            Vec3 c = rgb * (1 + .34f * mid + .16f * grit - .4f * pit);
            c = lerp(c, c * Vec3{.66f, .59f, .5f}, stain) * (1 - .5f * wet);
            c = lerp(c, {.14f, .105f, .07f}, .6f * splash * saturate(.7f + mid));
            return Skin{c, .28f * (1 - .5f * wet) * (1 - .3f * stain), lerpf(.92f, .22f, wet), 0, {(.16f * grit + .3f * mid) * (1 - .7f * wet), .16f * noise(p, 190, 190, s + 5) * (1 - .7f * wet)}};
        });
    }
    // Corrugated board with a printed panel.
    M carton(const std::string& name, Vec3 ink, std::string label, Vec3 rgb = {.36f, .235f, .125f}, float height = .05f, float period = .4f) {
        float s = salt(name), w = wear;
        return skin(name, B::DarkInterior, rgb, .5f, .86f, [=](Vec2 p) {
            float flute = std::sin(p.x * 900), stain = saturate(.7f * cloud(p, 6, s) * w), print = 0;
            if (p.y < kCap / 2) print = lettering_centred(label, {std::remainder(p.x, period), p.y}, {0, .12f}, height, 1.2f);
            Vec3 c = lerp(rgb * (1 + .04f * flute + .12f * cloud(p, 14, s + 1)), ink, .85f * print);
            float crease = bump(noise(p, 5, 3, s + 2), 0, .012f);
            return Skin{lerp(c, rgb * .45f, stain) * (1 - .07f * crease), .5f * (1 - .5f * stain), .86f, 0, {.05f * flute + .12f * crease, .3f * noise(p, 7, 7, s + 3)}};
        });
    }
    // Clear thin-walled plastic or glass.
    M clear(const std::string& name, Vec3 through) {
        M id = materials.finish(B::ArchitecturalGlass, name, Vec3(.05f), .06f, .06f);
        materials.tune(id, [&](PhysicalMaterial& m) { m.transmittance = Spectrum12::from_rgb_and_nir(through, .85f); });
        return id;
    }

    bool finish(float mass_kg, float view_distance = 4) {
        for (auto& m : groups_)
            if (!m.empty()) out.meshes.push_back(std::move(m));
        groups_.clear();
        std::erase_if(out.curves, [](const CurveSet& c) { return c.empty(); });
        out.bounds = geom_ops::compute_asset_bounds(out);
        if (!out.bounds.valid()) return false;
        geom_ops::populate_surface_attrs(out, {.ao_samples = 20, .ao_radius = .6f});
        auto fit = [](auto&... v) { (v.shrink_to_fit(), ...); };
        auto trim = [&](auto& meshes, auto& curves, auto& groups) {
            for (auto& m : meshes) fit(m.positions, m.normals, m.tangents, m.uvs, m.attrs, m.indices, m.face_materials, m.face_parts);
            for (auto& c : curves) fit(c.vertices, c.indices, c.vertex_tints, c.vertex_v);
            for (auto& g : groups) fit(g.transforms, g.states);
            fit(meshes, curves, groups);
        };
        trim(out.meshes, out.curves, out.instances);
        for (auto& p : out.prototypes) trim(p.meshes, p.curves, p.sub_instances);
        fit(out.prototypes, out.parts);
        out.estimated_mass_kg = mass_kg;
        out.terrain_hint.preferred_camera_dist = view_distance;
        out.terrain_hint.preferred_target_z = .45f * out.bounds.max.z;
        return true;
    }

private:
    std::deque<Mesh> groups_;
};

// A saturated plastic colour of the household trade: rose, blue, green, turquoise, red, yellow, violet, white.
inline Vec3 household_colour(int k) {
    constexpr Vec3 c[]{{.52f, .065f, .17f}, {.025f, .1f, .38f}, {.03f, .22f, .07f}, {.035f, .28f, .3f}, {.3f, .014f, .012f}, {.55f, .34f, .03f}, {.2f, .05f, .3f}, {.58f, .57f, .53f}};
    return c[uint32_t(k) % std::size(c)];
}
} // namespace goods
