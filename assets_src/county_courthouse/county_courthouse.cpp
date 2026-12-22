#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using M = MaterialId;
using geom_ops::append_mesh;
constexpr Vec3 Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(float x, float y, float z) {
    return Mat4::translation({x, y, z});
}
// Wall frame: local x runs along the wall, y points outward, z up.
Mat4 facing(float x, float y, float quarterTurns) {
    return at(x, y, 0) * Mat4::rotation_z(quarterTurns * kHalfPi);
}
Vec3 around(float a) {
    return {std::cos(a), std::sin(a), 0};
}

struct Frame {
    Mesh& m;
    PartId part;
    Mat4 xf{};
    Frame as(PartId id) const { return {m, id, xf}; }
    Frame local(const Mat4& t) const { return {m, part, xf * t}; }
    Frame offset(float x, float y, float z) const { return local(at(x, y, z)); }

    void box(Vec3 p, Vec3 size, M id, float bevel = 0, float tint = 0) const {
        append_mesh(m, geom_ops::make_beveled_box(size * .5f, bevel, id, part), xf * Mat4::translation(p), tint);
    }
    // Rectangular member between two points. Depth is measured toward local up.
    void bar(Vec3 a, Vec3 b, float width, float depth, M id, float tint = 0) const {
        Vec3 u = normalize(b - a), ref = std::abs(u.z) > .999f ? Y : Z;
        Vec3 v = normalize(cross(ref, u));
        local(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f))
            .box({}, {length(b - a), width, depth}, id, std::min(width, depth) * .08f, tint);
    }
    void rod(Vec3 a, Vec3 b, float r, M id, int n = 12) const {
        Basis f = Basis::from_normal(b - a);
        append_mesh(m, geom_ops::make_cylinder(r, r, length(b - a), n, 1, id, part),
                    xf * Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    // Stacked frusta through (radius, height) stations.
    void turned(std::span<const Vec2> line, M id, int n = 24, float tint = 0) const {
        for (size_t i = 1; i < line.size(); ++i) {
            float h = line[i].y - line[i - 1].y;
            if (h <= 0) continue;
            append_mesh(m, geom_ops::make_cylinder(line[i - 1].x, line[i].x, h, n, 1, id, part, true),
                        xf * at(0, 0, line[i - 1].y), tint);
        }
    }
    void face(std::span<const Vec3> p, M id, float tint = 0) const {
        Mesh f;
        f.default_material = id;
        f.default_part = part;
        f.positions.assign(p.begin(), p.end());
        for (uint32_t i = 2; i < p.size(); ++i) f.indices.insert(f.indices.end(), {0, i - 1, i});
        append_mesh(m, f, xf, tint);
    }
    void face(std::initializer_list<Vec3> p, M id, float tint = 0) const {
        face(std::span<const Vec3>(p.begin(), p.size()), id, tint);
    }
    // One interface per pane. ThinGlass already covers both air boundaries.
    void pane(float w, float h, M id) const {
        face({{-w / 2, 0, 0}, {-w / 2, 0, h}, {w / 2, 0, h}, {w / 2, 0, 0}}, id);
    }
    // Convex (x, z) outline given thickness from y0 to y1.
    void extrude(std::vector<Vec2> q, float y0, float y1, M id, float tint = 0) const {
        orient(q);
        std::vector<Vec3> front, back;
        for (Vec2 p : q) back.push_back({p.x, y0, p.y});
        for (size_t i = q.size(); i--;) front.push_back({q[i].x, y1, q[i].y});
        face(back, id, tint);
        face(front, id, tint);
        for (size_t i = 0; i < q.size(); ++i) {
            Vec2 a = q[i], b = q[(i + 1) % q.size()];
            face({{a.x, y0, a.y}, {a.x, y1, a.y}, {b.x, y1, b.y}, {b.x, y0, b.y}}, id, tint);
        }
    }
    // Moulding with a closed (projection, height) section run along x. Miters
    // lengthen the run with projection, so returns meet at outside corners.
    void mould(std::vector<Vec2> q, float u0, float u1, float miter, M id, float tint = 0) const {
        orient(q);
        for (size_t i = 0; i < q.size(); ++i) {
            Vec2 a = q[i], b = q[(i + 1) % q.size()];
            face({{u0 - miter * a.x, a.x, a.y}, {u0 - miter * b.x, b.x, b.y},
                  {u1 + miter * b.x, b.x, b.y}, {u1 + miter * a.x, a.x, a.y}}, id, tint);
        }
    }

  private:
    static void orient(std::vector<Vec2>& q) {
        float twice = 0;
        for (size_t i = 0; i < q.size(); ++i) {
            Vec2 a = q[i], b = q[(i + 1) % q.size()];
            twice += a.x * b.y - a.y * b.x;
        }
        if (twice < 0) std::reverse(q.begin(), q.end());
    }
};

// Regular patch. Point receives u, v in [0, 1] and may edit the vertex attributes.
template <class Point> Mesh patch(int nx, int ny, M id, PartId part, Point point) {
    Mesh m;
    m.default_part = part;
    m.default_material = id;
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            float u = float(i) / nx, v = float(j) / ny;
            SurfaceAttrs a;
            m.positions.push_back(point(u, v, a));
            m.attrs.push_back(a);
            m.uvs.push_back({u, v});
            if (i == nx || j == ny) continue;
            uint32_t k = j * (nx + 1) + i, b = k + nx + 1;
            m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
        }
    geom_ops::compute_tangents(m);
    return m;
}

// An opening is a rectangle with an optional two-centred head. A rise of half
// the width gives a semicircle, anything taller a pointed lancet.
struct Opening {
    float u, w, z, h, rise = 0;
    float lintel = 0; // Height above the head that the facing leaves to a lintel
    float half(float at, bool facing) const {
        // A course centred exactly on an edge stays solid, whatever the compiler's rounding.
        constexpr float tie = 1e-4f;
        if (at < z + tie || at > z + h + rise + (facing ? lintel : 0) - tie) return -1;
        float up = at - z - h;
        if (up <= 0 || rise == 0) return w / 2;
        float r = (rise * rise + w * w / 4) / w;
        return std::sqrt(std::max(0.f, r * r - up * up)) - (r - w / 2);
    }
};

struct Wall {
    float lo, hi, z0, z1;
    std::vector<Opening> holes{};
    float peak = 0; // Gable height above z1

    // Solid spans of a course centred on z. Arched heads clear the whole course.
    std::vector<Vec2> runs(float z, bool facing, float course = 0) const {
        float in = z > z1 && peak > 0 ? (hi - lo) / 2 * saturate((z - z1) / peak) : 0;
        std::vector<Vec2> out{{lo + in, hi - in}};
        for (auto& o : holes) {
            float r = o.half(z, facing);
            if (o.rise > 0) r = std::max({r, o.half(z - course / 2, facing), o.half(z + course / 2, facing)});
            if (r <= 0) continue;
            for (size_t i = out.size(); i--;) {
                Vec2 s = out[i];
                if (o.u + r <= s.x || o.u - r >= s.y) continue;
                out.erase(out.begin() + i);
                if (o.u + r < s.y) out.insert(out.begin() + i, Vec2{o.u + r, s.y});
                if (o.u - r > s.x) out.insert(out.begin() + i, Vec2{s.x, o.u - r});
            }
        }
        return out;
    }
};

struct Rect {
    Vec2 lo, hi;
    float inset(Vec2 p) const { return std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y}); }
};

struct Kit {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    Kit(AssetGeometry& out, Seed seed, const EnvState& env, const AssetParams& params)
        : out(out), seed(seed), env(env), params(params) {
        out.meshes.reserve(meshLimit);
    }
    // Frames hold references into the mesh list, so it must never reallocate.
    static constexpr size_t meshLimit = 128;

    float aged = saturate(env.weathering * (.7f + .5f * env.age));
    Vec3 phase = Rng(seed.child("mottle")).unit_sphere() * 31;

    PartId footing = out.register_part("Footings and plinth", "building.foundation");
    PartId walls = out.register_part("Exterior walls", "building.wall");
    PartId trim = out.register_part("Window frames and trim", "building.window_frame");
    PartId panes = out.register_part("Glazing", "building.glass");
    PartId inside = out.register_part("Rooms and furnishings", "building.interior");
    PartId doors = out.register_part("Doors and hardware", "building.door");
    PartId roof = out.register_part("Roof covering and flashing", "building.roof");
    PartId paving = out.register_part("Walks and paving", "ground.paving");
    PartId grass = out.register_part("Lawn", "vegetation.grass");
    PartId shrubs = out.register_part("Foundation planting", "vegetation.shrub");

    // Run on one mesh each, after ambient occlusion has been baked.
    std::vector<std::pair<size_t, std::function<void(Vec3, SurfaceAttrs&)>>> retouch;

    M concrete = mat_id(B::WeatheredConcrete), cast = mat_id(B::CastConcrete), zinc = mat_id(B::GalvanizedSteel);
    M dark = mat_id(B::DarkInterior), clear = mat_id(B::ArchitecturalGlass);

    M finish(B from, const char* name, Vec3 rgb, float nir, float rough) {
        auto m = out.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.weathering_tint = {.105f, .092f, .073f};
        return out.custom_materials.register_material(m);
    }
    Vec3 tone(const char* key, Vec3 c) const {
        std::string k = key;
        return clamp({params.get_float(k + "_r", c.x), params.get_float(k + "_g", c.y),
                      params.get_float(k + "_b", c.z)}, 0, .8f);
    }
    M tinted(const char* name, Vec3 pass, float nir, float ior) {
        auto m = out.custom_materials.get(clear);
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(pass, nir);
        m.ior = ior;
        return out.custom_materials.register_material(m);
    }

    Frame group(const char* name, PartId part, const Mat4& xf = {}) {
        if (out.meshes.size() == meshLimit) throw std::length_error("Mesh groups exceed their reserved storage");
        auto& m = out.meshes.emplace_back();
        m.name = name;
        return {m, part, xf};
    }
    size_t repeat(Prototype p) {
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        out.instances.push_back(std::move(g));
        return out.instances.size() - 1;
    }

    // Solid wall behind the facing. Rows with the same openings merge into one lift.
    void backing(Frame f, const Wall& w, float y0, float y1, M id, float step = .075f) const {
        int rows = std::max(1, int(std::round((w.z1 + w.peak - w.z0) / step + 1e-3f)));
        float rise = (w.z1 + w.peak - w.z0) / rows;
        std::vector<Vec2> open;
        float start = w.z0;
        auto same = [](const std::vector<Vec2>& a, const std::vector<Vec2>& b) {
            return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](Vec2 p, Vec2 q) {
                return std::abs(p.x - q.x) + std::abs(p.y - q.y) < 1e-4f;
            });
        };
        for (int j = 0; j <= rows; ++j) {
            float z = w.z0 + j * rise;
            auto next = j < rows ? w.runs(z + rise / 2, false, rise) : std::vector<Vec2>{};
            if (j < rows && j && same(open, next)) continue;
            for (Vec2 s : open)
                if (s.y - s.x > .004f)
                    f.box({(s.x + s.y) / 2, (y0 + y1) / 2, (start + z) / 2}, {s.y - s.x, y1 - y0, z - start}, id);
            open = std::move(next);
            start = z;
        }
    }

    // Poured slab with a finely sampled top, so stains can follow use. The
    // stain callback returns 0 clean to 1 soiled at a point.
    void pavement(const char* name, Rect r, float top, float thick, M id, std::function<float(Vec3)> stain) {
        auto f = group(name, paving);
        Vec2 s = r.hi - r.lo;
        f.box({(r.lo.x + r.hi.x) / 2, (r.lo.y + r.hi.y) / 2, top - thick / 2 - .004f}, {s.x, s.y, thick}, id, .02f);
        append_mesh(f.m, patch(int(s.x * 8), int(s.y * 8), id, paving, [&](float u, float v, SurfaceAttrs&) {
            return Vec3{r.lo.x + .01f + u * (s.x - .02f), r.lo.y + .01f + v * (s.y - .02f), top};
        }));
        retouch.push_back({out.meshes.size() - 1, [=, this](Vec3 p, SurfaceAttrs& a) {
            float soil = stain(p) * (.4f + .6f * aged), fuzz = fbm(phase + p * 1.1f, 4);
            a.color_jitter = clampf(.55f * fuzz - 1.1f * soil, -1, 1);
            a.wear = saturate(.12f * aged + .75f * soil);
            a.ao = std::min(a.ao, 1 - .5f * soil);
        }});
    }

    // Individually laid units, drawn from a few worn castings.
    struct Units {
        size_t set;
        Vec3 size;
        float joint;
    };
    static constexpr int castings = 6;
    Units units(const char* name, Vec3 size, float joint, M id, float chip) {
        size_t set = out.instances.size();
        for (int i = 0; i < castings; ++i) {
            Prototype p;
            p.name = name;
            auto m = geom_ops::make_beveled_box({size.x / 2, size.y / 2, size.z / 2}, chip * 1.6f, id, walls);
            Vec3 origin = Rng(seed.child(name, i)).unit_sphere() * 17;
            for (auto& v : m.positions) {
                Vec3 q = v * 31 + origin;
                v += Vec3{gradient_noise(q), gradient_noise(q + Y), gradient_noise(q + Z)} * (chip * (.4f + .8f * aged));
            }
            p.meshes.push_back(std::move(m));
            repeat(std::move(p));
        }
        return {set, size, joint};
    }
    // Stretcher bond. Courses share one module across the wall, so units line
    // up over openings. The outer face of each unit sits at y = proud.
    void lay(Frame f, Seed key, const Wall& w, const Units& u, float proud = 0, float variety = .24f) {
        float pitch = u.size.z + u.joint, module = u.size.x + u.joint;
        int rows = std::max(1, int(std::round((w.z1 + w.peak - w.z0) / pitch + 1e-3f)));
        float rise = (w.z1 + w.peak - w.z0) / rows;
        for (int j = 0; j < rows; ++j) {
            float z = w.z0 + (j + .5f) * rise;
            for (Vec2 s : w.runs(z, true, rise)) {
                float shift = (j & 1) * .5f * module;
                for (int i = int(std::floor((s.x - shift) / module)); i * module + shift < s.y; ++i) {
                    float a = std::max(s.x, i * module + shift), b = std::min(s.y, (i + 1) * module + shift);
                    if (b - a < .03f) continue;
                    Rng rng(key.child("course", j).child(uint64_t(i + 4096)));
                    float x = (a + b) / 2, push = rng.range(-.002f, .002f), tilt = rng.range(-.008f, .008f);
                    Vec3 point = f.xf.transform_point({x, 0, z});
                    float broad = gradient_noise(phase + point * Vec3{.9f, .9f, .5f});
                    float wash = gradient_noise(phase + point * Vec3{5, 5, .45f});
                    float grime = aged * (.55f * std::exp(-3.2f * point.z) + .35f * std::max(0.f, wash));
                    float t = (1 + rng.range(-variety, variety) + .13f * broad) * (1 - .38f * grime);
                    float warm = rng.range(-.4f, .4f) * variety, cool = rng.range(-.5f, .5f) * variety;
                    InstanceState st;
                    st.tint_scale = {t, t * (1 + warm), t * (1 + warm + cool)};
                    st.nir_scale = t;
                    st.weathering = .5f * grime;
                    st.moisture = .4f * grime * env.moisture;
                    int casting = rng.range_int(0, castings - 1);
                    out.instances[u.set + casting].add(
                        f.xf * at(x, proud - u.size.y / 2 + push, z) * Mat4::rotation_y(tilt) *
                            Mat4::scale({(b - a - u.joint) / u.size.x, 1, (rise - u.joint) / u.size.z}), st);
                }
            }
        }
    }

    // Raised capitals on a four by six stroke grid, read from outside the wall.
    void lettering(Frame f, std::string_view text, float height, float depth, M id) const {
        static constexpr std::pair<char, const char*> strokes[] = {
            {'A', "0004264440 0242"}, {'B', "00063645443303 3342413000"}, {'C', "4536160501103041"},
            {'D', "00062644422000"}, {'E', "46060040 0333"}, {'F', "000646 0333"}, {'H', "0006 4046 0343"},
            {'I', "2026"}, {'L', "060040"}, {'M', "0006234640"}, {'N', "00064046"}, {'O', "100105163645413010"},
            {'P', "00063645443303"}, {'R', "00063645443303 2340"}, {'S', "453616050413334241301001"},
            {'T', "0646 2620"}, {'U', "060110304146"}, {'Y', "062346 2320"}, {'1', "152620"},
            {'2', "05163645440040"}, {'0', "100105163645413010"}};
        float unit = height / 6, advance = 5.7f * unit, pen = (text.size() * advance - 1.7f * unit) / 2;
        for (char c : text) {
            for (auto& [key, line] : strokes) {
                if (key != c) continue;
                for (const char* s = line; *s && s[1] && s[2]; s += 2) {
                    if (s[2] == ' ') {
                        ++s;
                        continue;
                    }
                    Vec3 a{pen - (s[0] - '0') * unit, depth / 2, (s[1] - '0') * unit};
                    Vec3 b{pen - (s[2] - '0') * unit, depth / 2, (s[3] - '0') * unit};
                    Vec3 lap = normalize(b - a) * (.32f * unit);
                    f.bar(a - lap, b + lap, depth, .9f * unit, id);
                }
            }
            pen -= advance;
        }
    }

    // Points along an arched head from the right springing (0) over the crown
    // (1) to the left springing (2), offset outward by grow.
    static Vec2 archPoint(const Opening& o, float t, float grow) {
        float r = (o.rise * o.rise + o.w * o.w / 4) / o.w, center = o.w / 2 - r;
        float crown = std::acos(clampf(-center / (r + grow), -1, 1)), a = crown * (t < 1 ? t : 2 - t);
        float x = center + (r + grow) * std::cos(a);
        return {o.u + (t < 1 ? x : -x), o.z + o.h + (r + grow) * std::sin(a)};
    }
    // Arch ring between two offsets, cut into n voussoirs a side.
    void ring(Frame f, const Opening& o, float g0, float g1, float y0, float y1, M id, int n, float variety = 0) const {
        for (int i = 0; i < 2 * n; ++i) {
            float a = float(i) / n, b = float(i + 1) / n, tint = variety * (value_noise({i * 1.7f, o.u, o.z}) - .5f);
            f.extrude({archPoint(o, a, g0), archPoint(o, a, g1), archPoint(o, b, g1), archPoint(o, b, g0)}, y0, y1, id, tint);
        }
    }
    void legs(Frame f, const Opening& o, float g0, float g1, float y0, float y1, M id) const {
        for (float s : {-1.f, 1.f})
            f.box({o.u + s * (o.w / 2 + (g0 + g1) / 2), (y0 + y1) / 2, o.z + o.h / 2}, {std::abs(g1 - g0), y1 - y0, o.h}, id, .004f);
    }
    std::vector<Vec3> lightOutline(const Opening& o, float y) const {
        std::vector<Vec3> p{{o.u - o.w / 2, y, o.z}};
        for (int i = 24; i >= 0; --i) {
            Vec2 q = archPoint(o, i / 12.f, 0);
            p.push_back({q.x, y, q.y});
        }
        p.push_back({o.u + o.w / 2, y, o.z});
        return p;
    }

    // Standing-seam slope on a wall frame. The eave lies at y = eave and the
    // sheet climbs inward over run. A hip of one trims each end at 45 degrees in plan.
    void seamed(Frame f, float half, float eave, float z, float run, float rise, float hip, M sheet, float spacing, float rib) {
        int nx = std::max(2, int(half * 5)), ny = std::max(2, int(run * 5));
        append_mesh(f.m, patch(nx, ny, sheet, f.part, [&](float u, float v, SurfaceAttrs&) {
            float d = v * run;
            return Vec3{(1 - 2 * u) * (half - hip * d), eave - d, z + rise * v};
        }), f.xf);
        int n = int(half / spacing);
        for (int i = -n; i <= n; ++i) {
            float x = i * spacing, d = hip > 0 ? std::min(run, (half - std::abs(x)) / hip) : run;
            if (d < .15f) continue;
            float tint = .5f * (value_noise({i * 2.3f, half, z}) - .5f), lift = rib / 2;
            f.bar({x, eave + .01f, z + lift}, {x, eave - d, z + rise * d / run + lift}, .022f, rib, sheet, tint);
            // Transverse locks, staggered between neighbouring pans.
            for (float s = (i & 1) ? 1.6f : 2.9f; s < d - .3f; s += 2.7f)
                f.box({x + spacing / 2, eave - s, z + rise * s / run + .005f}, {spacing - .03f, .03f, .008f}, sheet, 0, tint - .25f);
        }
    }

    // Growing-season colour, straw in autumn and winter.
    Vec3 seasonal(Vec3 green, Vec3 dormant) const {
        float off = std::max(1 - smoothstep(.06f, .22f, env.season), smoothstep(.74f, .95f, env.season));
        return lerp(green, dormant, saturate(.85f * off + env.burn_severity));
    }
    void grade(Rect r, float blend) {
        out.terrain_hint.relief_amplitude = 0;
        out.terrain_hint.slope_deg = .5f;
        CutoutVolume pad;
        pad.center = {(r.lo.x + r.hi.x) / 2, (r.lo.y + r.hi.y) / 2, 0};
        pad.half_extents = {(r.hi.x - r.lo.x) / 2, (r.hi.y - r.lo.y) / 2, 1};
        pad.blend_width = blend;
        out.cutouts.push_back(pad);
    }
    float ground(Vec2 p) const { return geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed); }

    void lawn(Rect yard, float density, std::span<const Rect> clear) {
        M thatch = finish(B::SierraSoil, "mown_turf", seasonal({.066f, .092f, .034f}, {.12f, .104f, .05f}), .41f, .95f);
        auto blend = out.custom_materials.get(thatch);
        blend.micro_detail = D::FoliageNeedle;
        blend.name = "mown_turf_sod";
        thatch = out.custom_materials.register_material(blend);
        // Fade the sown lawn into the rough ground around it.
        Vec4 sown(out.custom_materials.get(thatch).reflectance.to_linear_srgb(), .41f);
        auto& rough = out.custom_materials.get(mat_id(B::MossLichen)).reflectance;
        Vec4 wild(rough.to_linear_srgb(), rough.nir_850nm());
        Mesh sod;
        sod.name = "Sod";
        sod.default_material = thatch;
        sod.default_part = grass;
        int nx = int((yard.hi.x - yard.lo.x) / .3f), ny = int((yard.hi.y - yard.lo.y) / .3f);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec2 p{yard.lo.x + .3f * i, yard.lo.y + .3f * j};
                Vec3 q{p.x, p.y, 0};
                float ragged = yard.inset(p) + .8f * gradient_noise(q * .9f) + .9f * gradient_noise(q * .31f);
                q.z = ground(p) + lerpf(-.05f, .014f, smoothstep(.2f, 1.1f, ragged));
                sod.positions.push_back(q);
                float blend = smoothstep(.2f, 2.6f, ragged);
                sod.vertex_albedo.push_back(wild * (1 - blend) + sown * blend);
                if (i == nx || j == ny) continue;
                uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                sod.indices.insert(sod.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::compute_normals(sod);
        out.meshes.push_back(std::move(sod));

        auto blade = out.custom_materials.get(mat_id(B::LiveGrass));
        blade.name = "mown_blade";
        blade.reflectance = Spectrum12::from_rgb_and_nir(seasonal({.052f, .095f, .026f}, {.16f, .13f, .06f}), .46f);
        M live = out.custom_materials.register_material(blade);
        size_t first = out.instances.size();
        float straw = .04f + .5f * env.burn_severity + .3f * smoothstep(.7f, .95f, env.season);
        for (int k = 0; k < 3; ++k) {
            Prototype p;
            p.name = "Mown turf";
            p.curves.resize(2);
            for (int i = 0; i < 2; ++i) {
                p.curves[i].part = grass;
                p.curves[i].material = i ? mat_id(B::DryGrass) : live;
            }
            for (int i = 0; i < 90; ++i) {
                Rng rng(seed.child("turf", k).child(i));
                Vec2 d = rng.disk() * .22f;
                float h = rng.range(.034f, .072f), bow = rng.range(.2f, .8f), w = rng.range(.0015f, .003f);
                float tint = rng.range(-.8f, .7f);
                bool dry = rng.chance(straw);
                Vec3 root{d.x, d.y, -.012f}, lean = around(i * 2.39996f) * (h * bow);
                p.curves[dry].add_strand({root, root + Z * (h * .6f) + lean * .25f, root + Z * h + lean},
                                         {w, w * .8f, .0002f}, tint);
            }
            repeat(std::move(p));
        }
        Vec2 s = yard.hi - yard.lo;
        for (int i = 0; i < int(s.x * s.y * density); ++i) {
            Rng rng(seed.child("sod", i));
            float x = rng.range(yard.lo.x, yard.hi.x), y = rng.range(yard.lo.y, yard.hi.y);
            float keep = rng.uniform(), yaw = rng.range(0, kTwoPi), size = rng.range(.85f, 1.25f), tone = rng.range(.8f, 1.15f);
            float broad = gradient_noise(Vec3{x, y, 0} * .7f);
            if (keep > smoothstep(.2f, 1.7f, yard.inset({x, y}) + .7f * broad)) continue;
            if (std::any_of(clear.begin(), clear.end(), [&](const Rect& r) { return r.inset({x, y}) > -.12f; })) continue;
            InstanceState st;
            st.tint_scale = Vec3{.85f + .1f * broad, 1.05f, .85f} * tone;
            out.instances[first + i % 3].add(at(x, y, ground({x, y})) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
    }

    // Leafy shoots carry both clipped shrubs and street trees.
    size_t shoots(const char* name, Vec3 rgb, float leafLength, int leaves, float stem) {
        auto m = out.custom_materials.get(mat_id(B::LiveGrass));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, .47f);
        m.transmittance = Spectrum12::from_rgb_and_nir({rgb.x * .75f, rgb.y * .85f, rgb.z * .4f}, .34f);
        m.coat_weight = .24f;
        m.roughness = .48f;
        m.bump_scale = 60;
        M leaf = out.custom_materials.register_material(m);
        size_t first = out.instances.size();
        for (int k = 0; k < 3; ++k) {
            Prototype p;
            p.name = name;
            auto& mesh = p.meshes.emplace_back();
            mesh.default_material = leaf;
            mesh.default_part = shrubs;
            Seed key = seed.child(name, k);
            for (int i = 0; i < leaves; ++i) {
                Rng rng(key.child("leaf", i));
                float t = (i + .6f) / leaves, yaw = i * 2.39996f + rng.range(-.4f, .4f), rise = rng.range(.1f, .8f) + .5f * t;
                float size = leafLength * rng.range(.7f, 1.2f), cup = rng.range(.04f, .14f), tint = rng.range(-.7f, .5f);
                Vec3 outward = normalize(around(yaw) + Z * rise), side = normalize(cross(Z, outward)), up = cross(outward, side);
                Vec3 root = Z * (t * stem), mid = root + outward * (size * .5f) + up * (size * .06f);
                uint32_t v = mesh.positions.size();
                float half = .27f * size;
                for (Vec3 q : {root, mid - side * half + up * (cup * size), mid, mid + side * half + up * (cup * size),
                               root + outward * size - Z * (.15f * size)})
                    mesh.positions.push_back(q);
                for (float w : {0.f, .5f, .5f, .5f, 1.f}) mesh.uvs.push_back({.5f, w});
                SurfaceAttrs a;
                a.color_jitter = tint;
                mesh.attrs.resize(v + 5, a);
                mesh.indices.insert(mesh.indices.end(), {v, v + 2, v + 1, v + 1, v + 2, v + 4, v, v + 3, v + 2, v + 2, v + 3, v + 4});
            }
            repeat(std::move(p));
        }
        return first;
    }
    void shrub(Seed key, size_t shoot, Vec3 base, Vec3 radii, int count) {
        for (int i = 0; i < count; ++i) {
            Rng rng(key.child("shoot", i));
            Vec3 d = rng.unit_sphere();
            d.z = std::abs(d.z) * 1.15f - .15f;
            float depth = std::cbrt(rng.range(.3f, 1.f)), yaw = rng.range(0, kTwoPi), size = rng.range(.75f, 1.25f);
            float lump = 1 + .16f * gradient_noise(d * 2.6f + base), tone = rng.range(.75f, 1.2f);
            Vec3 p = base + Vec3{d.x * radii.x, d.y * radii.y, radii.z * (.22f + .78f * d.z)} * (depth * lump);
            p.z = std::max(p.z, base.z + .02f);
            Basis f = Basis::from_normal(normalize(d + Z * .55f));
            InstanceState st;
            st.tint_scale = Vec3(tone * lerpf(.5f, 1, depth));
            out.instances[shoot + i % 3].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) *
                                                 Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
    }
    // Mulched bed with raked bark on top.
    size_t chips = 0;
    void barkChips() {
        chips = out.instances.size();
        M bark = finish(B::WeatheredTimber, "shredded_bark", {.075f, .043f, .025f}, .17f, .92f);
        for (int k = 0; k < 3; ++k) {
            Prototype p;
            p.name = "Bark mulch";
            Frame f{p.meshes.emplace_back(), shrubs};
            for (int i = 0; i < 40; ++i) {
                Rng rng(seed.child("bark", k).child(i));
                Vec2 d = rng.disk() * .24f;
                float l = rng.range(.03f, .09f), w = rng.range(.008f, .022f), yaw = rng.range(0, kTwoPi);
                float tip = rng.range(-.35f, .35f), z = rng.range(.002f, .024f), tint = rng.range(-1, .6f);
                f.local(at(d.x, d.y, z) * Mat4::rotation_z(yaw) * Mat4::rotation_y(tip)).box({}, {l, w, .006f}, bark, 0, tint);
            }
            repeat(std::move(p));
        }
    }
    void bed(Frame f, Rect r) {
        if (!chips) barkChips();
        Vec2 s = r.hi - r.lo;
        f.as(shrubs).box({(r.lo.x + r.hi.x) / 2, (r.lo.y + r.hi.y) / 2, -.03f}, {s.x, s.y, .13f}, mat_id(B::DampSoil), .03f);
        for (int i = 0; i < int(s.x * s.y * 17); ++i) {
            Rng rng(seed.child("mulch", uint64_t(int(r.lo.x * 31) + 9000) * 977 + uint64_t(int(r.lo.y * 31) + 9000)).child(i));
            float x = rng.range(r.lo.x + .1f, r.hi.x - .1f), y = rng.range(r.lo.y + .1f, r.hi.y - .1f);
            float yaw = rng.range(0, kTwoPi);
            out.instances[chips + i % 3].add(at(x, y, .034f) * Mat4::rotation_z(yaw));
        }
    }

    void complete(float target, float eye, double mass) {
        geom_ops::populate_surface_attrs(out);
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                for (auto& a : m.attrs) {
                    a.height_above_ground = 2;
                    a.drip_factor *= .25f;
                }
        for (auto& m : out.meshes) {
            for (size_t i = 0; i < m.positions.size(); ++i) {
                auto& a = m.attrs[i];
                float splash = 1 - smoothstep(0, .7f, a.height_above_ground);
                a.drip_factor *= .3f + .7f * aged;
                a.moisture = env.moisture * (.05f + .35f * splash + .2f * a.drip_factor);
                a.wear = aged * (.08f + .32f * splash + .3f * a.drip_factor + .25f * (1 - a.ao));
            }
            // Foot and tyre traffic keeps paving clear of the growth found at a wall base.
            for (size_t i = 0; i < m.indices.size(); ++i)
                if (!m.face_parts.empty() && m.face_parts[i / 3] == paving) {
                    auto& a = m.attrs[m.indices[i]];
                    a.height_above_ground = .6f;
                    a.wear = .22f * aged;
                    a.moisture = .1f * env.moisture;
                }
        }
        for (auto& [index, paint] : retouch) {
            auto& m = out.meshes[index];
            for (size_t i = 0; i < m.positions.size(); ++i) paint(m.positions[i], m.attrs[i]);
        }
        for (auto shrink = [](auto&... v) { (v.shrink_to_fit(), ...); }; auto& m : out.meshes)
            shrink(m.positions, m.normals, m.uvs, m.tangents, m.attrs, m.indices, m.face_materials, m.face_parts);
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        std::erase_if(out.instances, [](const InstanceGroup& g) { return !g.count(); });
        auto& hint = out.terrain_hint;
        hint.ground_material = hint.accent_material = mat_id(B::MossLichen);
        hint.accent_radius = 16;
        hint.patch_radius = 48;
        hint.preferred_target_z = target;
        hint.preferred_camera_dist = eye;
        out.estimated_mass_kg = mass;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

// Neoclassical courthouse, 24 x 16 m, with a hexastyle Ionic portico toward +Y.
struct Courthouse : Kit {
    using Kit::Kit;
    static constexpr float x = 12, y = 8, main = 1.5f, plate = 9.1f, eave = 10.35f;
    static constexpr float porchX = 7.1f, porchY = 12, columnH = 7.15f, columnR = .46f, spacing = 2.56f;
    static constexpr float over = .62f, roofRise = 3.7f;

    PartId columns = out.register_part("Portico columns", "building.column");
    PartId cornice = out.register_part("Entablature and cornice", "building.cornice");
    PartId steps = out.register_part("Stone steps", "building.stairs");
    PartId cupola = out.register_part("Clock cupola", "building.tower");
    PartId clock = out.register_part("Clock faces", "building.clock");
    PartId sign = out.register_part("Raised lettering", "building.sign");
    PartId lamps = out.register_part("Standard lamps", "street.lamp");

    M lime = finish(B::LimeMortar, "indiana_limestone", tone("stone", {.46f, .405f, .315f}), .5f, .84f);
    M ashlarFace = finish(B::LimeMortar, "limestone_ashlar", tone("stone", {.43f, .378f, .292f}), .47f, .86f);
    M joint = finish(B::LimeMortar, "ashlar_joint", {.2f, .175f, .135f}, .24f, .93f);
    M granite = finish(B::LimeMortar, "bush_hammered_granite", {.25f, .24f, .225f}, .28f, .85f);
    M patina = verdigris();
    M lead = finish(B::StandingSeamSteel, "aged_copper_flashing", {.12f, .175f, .15f}, .22f, .6f);
    M sash = finish(B::DarkInterior, "bronze_green_sash", {.035f, .05f, .042f}, .09f, .45f);
    M oak = finish(B::DarkPaintedWood, "oiled_oak", {.12f, .058f, .026f}, .3f, .5f);
    M brass = finish(B::GalvanizedSteel, "aged_brass", {.46f, .29f, .09f}, .5f, .32f);
    M ivory = finish(B::DarkInterior, "opal_glass", {.62f, .6f, .53f}, .6f, .3f);
    M white = finish(B::DarkInterior, "cupola_white_lead", {.58f, .565f, .51f}, .6f, .6f);
    M gilt = finish(B::GalvanizedSteel, "gold_leaf", {.68f, .42f, .1f}, .75f, .25f);
    M plaster = finish(B::DarkInterior, "courtroom_plaster", {.42f, .37f, .27f}, .48f, .9f);
    M drape = finish(B::DarkInterior, "green_drape", {.05f, .085f, .055f}, .3f, .95f);
    M glass = tinted("old_plate_glass", {.68f, .73f, .7f}, .6f, 1.54f);

    M verdigris() {
        auto m = out.custom_materials.get(mat_id(B::StandingSeamSteel));
        m.name = "copper_verdigris";
        // Brochantite: broad green peak near 520 nm, strong absorption through the red and near infrared.
        m.reflectance = Spectrum12({.155f, .2f, .25f, .285f, .265f, .22f, .18f, .16f, .15f, .145f, .155f, .185f});
        m.roughness = .72f;
        m.metallic = .05f;
        m.weathering_tint = {.07f, .052f, .035f};
        return out.custom_materials.register_material(m);
    }

    Units ashlar = units("Limestone ashlar", {.9f, .16f, .44f}, .008f, ashlarFace, .003f);
    Units rustic = units("Rusticated base stone", {1.1f, .22f, .46f}, .03f, ashlarFace, .014f);

    std::vector<Vec2> crown() const {
        // Bed mould, corona with a drip, and cyma gutter.
        return {{-.2f, 9.75f}, {.12f, 9.75f}, {.16f, 9.86f}, {.24f, 9.93f}, {.26f, 10.02f}, {.54f, 10.05f}, {.55f, 10.19f},
                {.59f, 10.22f}, {.67f, 10.34f}, {.67f, 10.39f}, {-.2f, 10.42f}};
    }
    void entablature(Frame f, float half, float miter, float inner) {
        auto g = f.as(cornice);
        g.mould({{inner, plate - .02f}, {.05f, plate - .02f}, {.05f, plate + .13f}, {.08f, plate + .14f}, {.08f, plate + .28f},
                 {.12f, plate + .3f}, {.12f, plate + .34f}, {.04f, plate + .35f}, {.04f, 9.76f}, {inner, 9.76f}}, -half, half, miter, lime);
        g.mould(crown(), -half, half, miter, lime);
        int n = int(2 * half / .21f);
        for (int i = 0; i < n; ++i) g.box({(i + .5f) * 2 * half / n - half, .2f, 9.97f}, {.115f, .17f, .12f}, lime, 0, .12f * ((i * 7) % 3 - 1));
    }

    void archedWindow(Frame a, Seed key, const Opening& o, bool deep = true) {
        float r = o.w / 2;
        auto f = a.as(trim);
        ring(f, o, .02f, .3f, -.18f, .045f, lime, 7, .5f);
        ring(f, o, .3f, .36f, -.1f, .085f, lime, 7);
        legs(f, o, .02f, .24f, -.18f, .035f, lime);
        // Keystone and imposts.
        float top = o.z + o.h + o.rise;
        f.extrude({{o.u - .1f, top - .02f}, {o.u + .1f, top - .02f}, {o.u + .16f, top + .46f}, {o.u - .16f, top + .46f}}, -.1f, .13f, lime, .2f);
        for (float s : {-1.f, 1.f}) f.box({o.u + s * (r + .15f), .02f, o.z + o.h}, {.36f, .16f, .13f}, lime, .012f);
        f.mould({{.12f, o.z - .16f}, {.12f, o.z - .05f}, {-.24f, o.z + .02f}, {-.24f, o.z - .16f}}, o.u - r - .3f, o.u + r + .3f, 0, lime);
        for (float s : {-1.f, 1.f}) f.box({o.u + s * (r + .12f), .03f, o.z - .28f}, {.16f, .16f, .26f}, lime, .02f);
        // Timber sashes with a radial fan over the springing.
        float back = deep ? -.2f : -.15f;
        ring(f, o, -.09f, .02f, back - .05f, back + .05f, sash, 10);
        legs(f, o, -.09f, .02f, back - .05f, back + .05f, sash);
        for (float z : {o.z + .05f, o.z + o.h * .5f, o.z + o.h}) f.box({o.u, back + .005f, z}, {o.w - .1f, .1f, .085f}, sash, .004f);
        for (float s : {-1.f, 1.f}) f.box({o.u + s * o.w / 6, back, o.z + o.h / 2}, {.032f, .05f, o.h}, sash, .003f);
        for (int k = 1; k < 6; ++k) f.box({o.u, back, o.z + o.h * k / 6}, {o.w - .1f, .05f, .032f}, sash, .003f);
        for (int k = 1; k < 5; ++k) {
            float t = kPi * k / 5;
            Vec3 c{o.u, back, o.z + o.h}, d{std::cos(t), 0, std::sin(t)};
            f.bar(c + d * (.35f * r), c + d * (r - .04f), .04f, .03f, sash);
        }
        for (int k = 0; k < 10; ++k) {
            float t = kPi * k / 10, u = kPi * (k + 1) / 10;
            Vec3 c{o.u, back, o.z + o.h};
            f.bar(c + Vec3{std::cos(t), 0, std::sin(t)} * (.35f * r), c + Vec3{std::cos(u), 0, std::sin(u)} * (.35f * r), .04f, .03f, sash);
        }
        auto p = lightOutline(o, back - .01f);
        f.as(panes).face(p, glass);
        drapes(a, key, o, back - .35f);
    }
    void drapes(Frame a, Seed key, const Opening& o, float depth) {
        Rng rng(key.child("drape"));
        float draw = rng.range(.12f, .3f) * o.w, full = o.h + o.rise;
        for (float s : {-1.f, 1.f})
            append_mesh(a.m, patch(24, 1, drape, inside, [&](float u, float v, SurfaceAttrs&) {
                return Vec3{o.u + s * (o.w * .52f - u * draw), depth + .05f * std::sin(u * 26), o.z + full * (1.02f - v)};
            }), a.xf);
    }
    void atticWindow(Frame a, Seed key, float u, float z, float w, float h) {
        auto f = a.as(trim).offset(u, 0, z);
        // Architrave surround and a bracketed sill.
        for (float s : {-1.f, 1.f}) f.box({s * (w / 2 + .1f), -.05f, h / 2}, {.2f, .22f, h}, lime, .012f);
        f.box({0, -.05f, h + .11f}, {w + .4f, .22f, .22f}, lime, .012f);
        f.mould({{.1f, h + .22f}, {.13f, h + .3f}, {-.05f, h + .33f}, {-.05f, h + .22f}}, -w / 2 - .24f, w / 2 + .24f, 0, lime);
        f.mould({{.1f, -.13f}, {.1f, -.04f}, {-.2f, .02f}, {-.2f, -.13f}}, -w / 2 - .24f, w / 2 + .24f, 0, lime);
        auto g = f.offset(0, -.17f, 0);
        for (float s : {-1.f, 1.f}) {
            g.box({s * (w / 2 - .035f), 0, h / 2}, {.08f, .1f, h}, sash, .004f);
            g.box({0, 0, h / 2 + s * (h / 2 - .04f)}, {w, .1f, .08f}, sash, .004f);
            g.box({s * w / 6, 0, h / 2}, {.03f, .05f, h}, sash, .003f);
        }
        g.box({0, .01f, h / 2}, {w, .1f, .07f}, sash, .004f);
        for (float t : {.25f, .75f}) g.box({0, 0, h * t}, {w, .05f, .03f}, sash, .003f);
        g.as(panes).offset(0, -.01f, 0).pane(w - .05f, h, glass);
        Rng rng(key);
        float drop = rng.range(.15f, .6f) * h;
        if (rng.chance(.7f)) g.as(inside).box({0, -.16f, h - drop / 2}, {w - .06f, .008f, drop}, plaster, 0, rng.range(-.4f, .2f));
    }

    void elevation(int side) {
        bool end = side & 1, frontal = side == 0;
        float half = end ? y : x;
        auto f = group("Ashlar elevation", walls, facing(side == 1 ? x : side == 3 ? -x : 0, side == 0 ? y : side == 2 ? -y : 0, -float(side)));
        Seed key = seed.child("elevation", side);
        std::vector<float> bays = end ? std::vector<float>{-4.6f, 0, 4.6f} : frontal ? std::vector<float>{-9.6f, -5.1f, 5.1f, 9.6f}
                                                                                   : std::vector<float>{-9.6f, -5.7f, -1.9f, 1.9f, 5.7f, 9.6f};
        std::vector<Opening> open, cellar;
        for (float u : bays) {
            open.push_back({u, 1.35f, 2.65f, 2.55f, .675f, .02f});
            open.push_back({u, 1.3f, 7.05f, 1.35f, 0, 0});
            if (!frontal || std::abs(u) > 7) cellar.push_back({u, 1.3f, .52f, .6f, 0, 0});
        }
        if (frontal) {
            open.push_back({0, 2.3f, main, 3.0f, 1.15f, .02f});
            open.push_back({0, 1.3f, 7.05f, 1.35f, 0, 0});
        }
        Wall upper{-half, half, main, plate, open}, lower{-half, half, .05f, main - .14f, cellar};
        float inset = end ? .165f : 0;
        Wall upperCore{-half + .16f, half - .16f, main, plate, open}, lowerCore{-half + .16f, half - .16f, .05f, main, cellar};
        backing(f, upperCore, -.5f, -.156f, joint);
        backing(f, lowerCore, -.5f, -.1f, joint);
        upper.lo += inset;
        upper.hi -= inset;
        lower.lo += inset;
        lower.hi -= inset;
        lay(f, key.child("ashlar"), upper, ashlar, 0, .07f);
        lay(f, key.child("rustic"), lower, rustic, .07f, .1f);
        // Water table, string course and quoin pilasters.
        for (Vec2 s : lower.runs(main - .16f, true))
            f.as(cornice).mould({{.08f, main - .14f}, {.17f, main - .1f}, {.17f, main}, {0, main + .1f}, {-.16f, main + .1f}, {-.16f, main - .14f}},
                                end ? s.x - inset : s.x, end ? s.y + inset : s.y, 1, lime);
        std::vector<Vec2> belt = upper.runs(6.35f, true);
        for (Vec2 s : belt) f.as(cornice).mould({{.05f, 6.3f}, {.09f, 6.42f}, {.12f, 6.5f}, {0, 6.56f}, {-.16f, 6.56f}, {-.16f, 6.3f}},
                                               s.x - inset, s.y + inset, 1, lime);
        for (float s : {-1.f, 1.f}) {
            f.as(columns).box({s * (half - .42f), .045f, (main + plate) / 2}, {.78f, .11f, plate - main - .22f}, lime, .012f);
            f.as(columns).box({s * (half - .42f), .07f, main + .22f}, {.88f, .17f, .26f}, lime, .02f);
            f.as(columns).box({s * (half - .42f), .07f, plate - .16f}, {.9f, .18f, .24f}, lime, .03f);
        }
        for (size_t i = 0; i < bays.size(); ++i) {
            archedWindow(f, key.child("tall", i), {bays[i], 1.35f, 2.65f, 2.55f, .675f});
            atticWindow(f, key.child("attic", i), bays[i], 7.05f, 1.3f, 1.35f);
            f.as(trim).box({bays[i], .01f, 6.02f + .02f}, {1.5f, .05f, .36f}, lime, .02f);
        }
        for (auto& o : cellar) {
            auto g = f.as(trim).offset(o.u, -.1f, o.z);
            g.as(panes).pane(o.w, o.h, glass);
            for (int k = -4; k <= 4; ++k) g.rod({k * .14f, .06f, 0}, {k * .14f, .06f, o.h}, .011f, sash, 8);
            for (float s : {-1.f, 1.f}) g.box({s * (o.w / 2 - .03f), 0, o.h / 2}, {.06f, .08f, o.h}, sash, .004f);
        }
        if (frontal) {
            atticWindow(f, key.child("attic", 9), 0, 7.05f, 1.3f, 1.35f);
            doorway(f, {0, 2.3f, main, 3.0f, 1.15f});
            for (float s : {-1.f, 1.f}) lantern(f.offset(s * 1.95f, 0, 3.75f));
        }
        // The portico ceiling meets the front wall, so only the wings carry the full cornice there.
        entablature(f, half, 1, -.4f);
        if (!frontal)
            for (float s : {-1.f, 1.f}) downpipe(f.offset(s * (half - 1.15f), 0, 0));
    }
    void downpipe(Frame f) const {
        f.as(roof).box({0, .17f, 9.45f}, {.34f, .26f, .32f}, lead, .02f);
        f.as(roof).rod({0, .14f, .25f}, {0, .14f, 9.35f}, .06f, lead, 14);
        for (float z = 1.9f; z < 9; z += 1.8f) f.as(roof).box({0, .1f, z}, {.2f, .16f, .05f}, lead, .008f);
        f.as(roof).bar({0, .14f, .3f}, {0, .38f, .1f}, .12f, .12f, lead);
    }

    void doorway(Frame f, const Opening& o) {
        ring(f.as(trim), o, .02f, .36f, -.2f, .07f, lime, 9, .4f);
        legs(f.as(trim), o, .02f, .36f, -.2f, .07f, lime);
        ring(f.as(doors), o, -.1f, .02f, -.32f, -.2f, sash, 12);
        legs(f.as(doors), o, -.1f, .02f, -.32f, -.2f, sash);
        auto g = f.as(doors).offset(o.u, -.26f, o.z);
        g.box({0, 0, 2.95f}, {o.w - .1f, .16f, .16f}, sash, .01f);
        for (float s : {-1.f, 1.f}) {
            auto leaf = g.offset(s * .54f, 0, 0);
            leaf.box({0, -.01f, 1.44f}, {1.05f, .06f, 2.84f}, oak, .006f);
            for (int k = 0; k < 4; ++k) {
                float z = .34f + k * .7f;
                for (float e : {-1.f, 1.f}) {
                    leaf.box({e * .24f, .03f, z}, {.36f, .02f, .5f}, oak, .008f, -.3f);
                    leaf.box({e * .24f, .042f, z}, {.27f, .025f, .4f}, oak, .012f, .1f);
                }
            }
            leaf.box({0, .025f, .1f}, {.96f, .012f, .2f}, brass, .003f);
            leaf.rod({-s * .4f, .1f, 1}, {-s * .4f, .1f, 1.5f}, .018f, brass);
            for (float z : {1.03f, 1.47f}) leaf.rod({-s * .4f, .02f, z}, {-s * .4f, .1f, z}, .014f, brass);
        }
        for (int k = 1; k < 6; ++k) {
            float t = kPi * k / 6;
            Vec3 c{0, 0, 3.02f}, d{std::cos(t), 0, std::sin(t)};
            g.bar(c + d * .3f, c + d * 1.06f, .05f, .035f, sash);
        }
        g.local(at(0, -.02f, 3.02f) * Mat4::rotation_x(-kHalfPi)).rod({}, {0, 0, .05f}, .3f, sash, 32);
        std::vector<Vec3> fan;
        for (int i = 0; i <= 24; ++i) fan.push_back({1.12f * std::cos(kPi * i / 24), -.01f, 3 + 1.12f * std::sin(kPi * i / 24)});
        std::reverse(fan.begin(), fan.end());
        g.as(panes).face(fan, glass);
    }
    void lantern(Frame f) const {
        f.as(lamps).box({0, .04f, .1f}, {.16f, .1f, .5f}, sash, .03f);
        f.as(lamps).rod({0, .06f, .25f}, {0, .32f, .32f}, .02f, sash);
        auto g = f.as(lamps).offset(0, .33f, -.28f);
        g.turned(std::array<Vec2, 4>{{{.03f, -.08f}, {.09f, 0}, {.14f, .5f}, {.15f, .52f}}}, ivory, 8);
        g.turned(std::array<Vec2, 4>{{{.18f, .52f}, {.17f, .56f}, {.06f, .68f}, {.02f, .76f}}}, sash, 8);
        for (int i = 0; i < 8; ++i) {
            Vec3 d = around(kTwoPi * i / 8);
            g.rod(d * .092f, d * .143f + Z * .5f, .008f, sash, 6);
        }
    }

    // Twenty flutes, entasis above the lower third, attic base and a scrolled cap.
    size_t column() {
        Prototype p;
        p.name = "Ionic column";
        Frame f{p.meshes.emplace_back(), columns};
        f.box({0, 0, .11f}, {1.24f, 1.24f, .22f}, lime, .015f);
        f.turned(std::array<Vec2, 9>{{{.6f, .22f}, {.63f, .28f}, {.6f, .35f}, {.53f, .37f}, {.51f, .42f}, {.53f, .46f}, {.56f, .5f}, {.53f, .55f}, {.475f, .58f}}}, lime, 48);
        constexpr float from = .58f, to = columnH - .62f;
        auto shaft = patch(200, 14, lime, columns, [&](float u, float v, SurfaceAttrs& a) {
            float swell = columnR * (1 - .15f * std::pow(v, 1.8f));
            float cycle = u * 20 - std::floor(u * 20), hollow = std::sqrt(std::max(0.f, 1 - std::pow(2.22f * (cycle - .5f), 2.f)));
            float fade = smoothstep(0, .02f, v) * (1 - smoothstep(.98f, 1, v));
            float r = swell - .036f * hollow * fade;
            a.color_jitter = .25f * gradient_noise(Vec3{u * 6, v * 2, 4}) - .3f * hollow * fade;
            Vec3 d = around(u * kTwoPi);
            return Vec3{d.x * r, d.y * r, lerpf(from, to, v)};
        });
        append_mesh(f.m, shaft, f.xf);
        f.turned(std::array<Vec2, 6>{{{.39f, to}, {.42f, to + .03f}, {.42f, to + .07f}, {.4f, to + .1f}, {.52f, to + .24f}, {.52f, to + .27f}}}, lime, 40);
        for (float s : {-1.f, 1.f})
            for (float e : {-1.f, 1.f}) {
                auto scroll = f.local(at(s * .47f, e * .39f, to + .2f) * Mat4::rotation_x(-e * kHalfPi));
                for (int k = 0; k < 3; ++k) scroll.turned(std::array<Vec2, 2>{{{.2f - .065f * k, 0}, {.185f - .065f * k, .05f + .028f * k}}}, lime, 28, -.35f * (k % 2));
            }
        for (float s : {-1.f, 1.f}) f.local(at(s * .47f, -.4f, to + .2f) * Mat4::rotation_x(-kHalfPi)).rod({}, {0, 0, .8f}, .165f, lime, 24);
        f.box({0, 0, to + .37f}, {1.24f, .92f, .14f}, lime, .02f);
        f.box({0, 0, to + .53f}, {1.12f, 1.06f, .18f}, lime, .035f);
        return repeat(std::move(p));
    }

    void portico() {
        size_t shaft = column();
        for (int i = 0; i < 6; ++i) {
            Rng rng(seed.child("column", i));
            float turn = rng.range(-.02f, .02f), t = rng.range(.94f, 1.05f);
            InstanceState st;
            st.tint_scale = Vec3(t);
            out.instances[shaft].add(at((i - 2.5f) * spacing, porchY - .68f, main) * Mat4::rotation_z(turn), st);
        }
        auto f = group("Portico floor and ceiling", steps);
        float mid = (y + porchY) / 2;
        f.box({0, mid, .55f}, {2 * porchX, porchY - y, 1.86f}, granite, .02f);
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j < 3; ++j) f.box({(i - 4) * 1.56f, y + .72f + j * 1.3f, main - .02f}, {1.55f, 1.29f, .06f}, granite, .006f, .5f * (value_noise({i * 1.3f, j * 2.1f, 1}) - .5f));
        f.as(cornice).box({0, mid - .2f, plate - .02f}, {2 * porchX - .9f, porchY - y - .6f, .06f}, white);
        for (int i = 0; i < 6; ++i) f.as(cornice).box({(i - 2.5f) * spacing, mid - .3f, plate - .1f}, {.55f, porchY - y - .8f, .2f}, white, .02f);
        // Pilasters answer the end columns on the wall.
        for (float s : {-1.f, 1.f}) {
            f.as(columns).box({s * 2.5f * spacing, y + .1f, (main + plate) / 2}, {.82f, .24f, plate - main}, lime, .012f);
            f.as(columns).box({s * 2.5f * spacing, y + .13f, plate - .2f}, {1.05f, .34f, .32f}, lime, .03f);
            f.as(columns).box({s * 2.5f * spacing, y + .13f, main + .2f}, {1, .32f, .34f}, lime, .03f);
        }

        // Entablature on three sides of the porch.
        constexpr float half = 2.5f * spacing + .5f, faceY = porchY - .2f;
        auto front = group("Portico entablature", cornice, facing(0, faceY, 0));
        entablature(front, half, 1, -.9f);
        lettering(front.as(sign).offset(0, .04f, plate + .39f), "COUNTY COURTHOUSE", .24f, .035f, sash);
        for (float s : {-1.f, 1.f}) {
            float run = (faceY - y) / 2;
            auto side = group("Portico return", cornice, facing(s * half, y + run, -s));
            entablature(side, run, 0, -.9f);
        }
        // Pediment: recessed tympanum with raking cornices and a seal in relief.
        constexpr float rise = 2.35f, base = 10.4f;
        front.extrude({{-half - .6f, base - .02f}, {half + .6f, base - .02f}, {0, base + rise + .24f}}, -.6f, -.08f, ashlarFace);
        for (float s : {-1.f, 1.f}) {
            Vec3 a{s * (half + .72f), 0, base}, b{0, 0, base + rise + .27f};
            Vec3 along = normalize(b - a), up{along.z * s, 0, -along.x * s};
            float l = length(b - a);
            for (auto [depth, thick, lift] : {std::array{.55f, .17f, .09f}, std::array{.67f, .12f, .23f}, std::array{.24f, .1f, -.05f}}) {
                Vec3 o = up * lift + Y * (depth / 2 - .3f);
                front.bar(a + o - along * .02f, b + o + along * .03f, depth + .6f, thick, lime);
            }
            int n = int(l / .21f);
            for (int i = 3; i < n - 1; ++i) front.bar(a + along * ((i + .3f) * l / n) + Vec3{0, .1f, 0} - up * .05f, a + along * ((i + .85f) * l / n) + Vec3{0, .1f, 0} - up * .05f, .2f, .1f, lime);
        }
        auto seal = front.as(sign).local(at(0, -.08f, base + .92f) * Mat4::rotation_x(-kHalfPi));
        seal.turned(std::array<Vec2, 3>{{{.68f, 0}, {.68f, .07f}, {.6f, .12f}}}, lime, 48);
        seal.turned(std::array<Vec2, 2>{{{.5f, .1f}, {.48f, .15f}}}, lime, 48, -.6f);
        auto scales = front.as(sign).offset(0, .07f, base + .92f);
        scales.box({0, 0, 0}, {.04f, .05f, .7f}, lime, .01f, .3f);
        scales.box({0, 0, .24f}, {.6f, .05f, .04f}, lime, .01f, .3f);
        for (float s : {-1.f, 1.f}) {
            scales.extrude({{s * .27f - .11f, -.04f}, {s * .27f + .11f, -.04f}, {s * .27f, -.12f}}, -.03f, .03f, lime, .3f);
            scales.bar({s * .27f - .1f, 0, -.04f}, {s * .27f, 0, .23f}, .02f, .02f, lime);
            scales.bar({s * .27f + .1f, 0, -.04f}, {s * .27f, 0, .23f}, .02f, .02f, lime);
// Laurel sprays fill the angles, their leaves shrinking toward the tips.
            for (int k = 0; k < 11; ++k) {
                float u = .95f + k * .33f, size = .2f - .009f * k, droop = base + .5f - .012f * k * k * .22f;
                front.as(sign).box({s * (u + .16f), -.04f, droop}, {.35f, .1f, .035f}, lime, .01f, .2f);
                for (float e : {-1.f, 1.f}) {
                    auto leaf = front.as(sign).local(at(s * u, 0, droop) * Mat4::rotation_y(s > 0 ? -e * .75f : kPi + e * .75f));
                    leaf.extrude({{0, 0}, {.5f * size, .3f * size}, {1.1f * size, .33f * size}, {1.9f * size, 0}, {1.1f * size, -.33f * size}, {.5f * size, -.3f * size}},
                                 -.1f, .03f, lime, .25f);
                }
            }
        }
        // Porch roof runs back into the main slope.
        constexpr float depth = 9.2f;
        for (float s : {-1.f, 1.f}) {
            auto slope = group("Portico roof", roof, facing(0, faceY + .56f - depth / 2, -s));
            seamed(slope, depth / 2, half + .74f, base + .1f, half + .74f, rise + .32f, 0, patina, .5f, .035f);
            slope.rod({-depth / 2, 0, base + rise + .45f}, {depth / 2, 0, base + rise + .45f}, .06f, patina, 12);
        }

        // Broad flight between cheek blocks.
        auto flight = group("Entrance steps", steps);
        constexpr int risers = 10;
        for (int i = 0; i < risers; ++i) {
            float z = main - (i + 1) * main / risers, from = porchY + i * .33f;
            for (int k = 0; k < 7; ++k) {
                float w = 11.4f / 7, tint = .6f * (value_noise({i * 1.9f, k * 1.7f, 6}) - .5f);
                flight.box({(k - 3) * w, from + .2f, z + main / risers / 2 - .2f}, {w - .004f, .42f, main / risers + .4f}, granite, .012f, tint);
            }
        }
        for (float s : {-1.f, 1.f}) {
            flight.box({s * 6.4f, porchY + 1.0f, .55f}, {1.3f, 2.1f, 1.9f}, ashlarFace, .02f);
            flight.box({s * 6.4f, porchY + 1.0f, main + .05f}, {1.44f, 2.24f, .16f}, lime, .03f);
            flight.box({s * 6.4f, porchY + 2.7f, .16f}, {1.3f, 1.4f, 1.12f}, ashlarFace, .02f);
            flight.box({s * 6.4f, porchY + 2.75f, .76f}, {1.44f, 1.45f, .14f}, lime, .03f);
            standardLamp(flight.as(lamps).offset(s * 6.4f, porchY + 1.0f, main + .12f));
            // Bronze handrails either side of the centre.
            float r = s * 1.9f;
            flight.as(lamps).bar({r, porchY + .1f, main + .9f}, {r, porchY + 3.35f, .95f}, .05f, .05f, brass);
            for (int k = 0; k < 4; ++k) {
                float t = k / 3.f, py = porchY + .2f + 3.05f * t;
                flight.as(lamps).rod({r, py, main * (1 - t) - .1f}, {r, py, main * (1 - t) + .92f}, .022f, sash);
            }
        }
    }
    void standardLamp(Frame f) const {
        f.turned(std::array<Vec2, 10>{{{.24f, 0}, {.24f, .1f}, {.16f, .16f}, {.1f, .4f}, {.12f, .46f}, {.06f, .52f}, {.045f, 1.9f}, {.08f, 1.96f}, {.05f, 2.02f}, {.1f, 2.1f}}}, sash, 20);
        std::vector<Vec2> globe;
        for (int i = 0; i <= 12; ++i) globe.push_back({std::max(.05f, .23f * std::sin(kPi * i / 12)), 2.32f - .23f * std::cos(kPi * i / 12)});
        f.turned(globe, ivory, 28);
        f.turned(std::array<Vec2, 3>{{{.08f, 2.54f}, {.05f, 2.6f}, {.01f, 2.72f}}}, sash, 16);
    }

    void mainRoof() {
        constexpr float run = y + over, z = eave + .02f;
        for (int side = 0; side < 4; ++side) {
            float half = (side & 1 ? y : x) + over, offset = side & 1 ? x : y;
            auto f = group("Verdigris hip slope", roof, facing(side == 1 ? offset : side == 3 ? -offset : 0, side == 0 ? offset : side == 2 ? -offset : 0, -float(side)));
            seamed(f, half, over, z, run, roofRise, 1, patina, .55f, .04f);
            // Each hip roll belongs to one slope.
            f.bar({half, over, z + .04f}, {half - run, over - run, z + roofRise + .05f}, .1f, .08f, patina, -.2f);
            size_t index = out.meshes.size() - 1;
            retouch.push_back({index, [=, this](Vec3 p, SurfaceAttrs& a) {
                float cloud = fbm(phase + p * .7f, 4), streak = gradient_noise(phase + p * Vec3{3.1f, 3.1f, .35f});
                float brown = smoothstep(.05f, .5f, cloud + .6f * streak + .25f * (p.z - z) / roofRise);
                a.color_jitter = clampf(a.color_jitter + .7f * cloud + .4f * streak, -1, 1);
                a.wear = saturate(aged * (.25f + 1.1f * brown));
                a.ao = std::min(a.ao, 1 - .55f * brown * aged);
            }});
        }
        auto f = group("Ridge and chimneys", roof);
        float ridge = x - y;
        f.rod({-ridge, 0, z + roofRise + .03f}, {ridge, 0, z + roofRise + .03f}, .075f, patina, 12);
        for (float s : {-1.f, 1.f}) {
            auto c = f.offset(s * 8.2f, -2.4f, 0);
            c.box({0, 0, 13.1f}, {1.3f, .8f, 3.1f}, ashlarFace, .02f);
            c.box({0, 0, 14.55f}, {1.5f, 1, .16f}, lime, .03f);
            c.box({0, 0, 14.72f}, {1.4f, .9f, .18f}, lime, .03f);
            for (float t : {-.33f, .33f}) c.offset(t, 0, 0).turned(std::array<Vec2, 3>{{{.17f, 14.8f}, {.14f, 15.2f}, {.16f, 15.24f}}}, mat_id(B::WeatheredRedBrick), 16);
        }
    }

    void clockTower() {
        constexpr float z0 = 12.6f, z1 = 14.9f, z2 = 17.3f, z3 = 19.9f;
        constexpr float a = 2.1f, b = 1.75f, c = 1.5f;
        for (int k = 0; k < 4; ++k) {
            Vec3 d = around(kHalfPi - k * kHalfPi);
            auto stage = [&](float h) { return facing(d.x * h, d.y * h, -float(k)); };
            auto f = group("Cupola base", cupola, stage(a));
            f.extrude({{-a, z0}, {a, z0}, {a, z1}, {-a, z1}}, -.12f, 0, white);
            for (float s : {-1.f, 1.f}) f.box({s * (a - .22f), .03f, (z0 + z1) / 2}, {.4f, .08f, z1 - z0}, white, .008f);
            f.box({0, .015f, 14.1f}, {2 * a - 1.3f, .04f, .9f}, white, .012f, .2f);
            f.box({0, .03f, 14.1f}, {2 * a - 1.6f, .04f, .62f}, white, .012f, -.2f);
            f.as(cornice).mould({{-.5f, z1 - .12f}, {.05f, z1 - .12f}, {.12f, z1}, {.3f, z1 + .05f}, {.34f, z1 + .16f}, {-.5f, z1 + .24f}}, -a, a, 1, white);

            auto g = group("Clock stage", cupola, stage(b));
            g.extrude({{-b, z1}, {b, z1}, {b, z2}, {-b, z2}}, -.12f, 0, white);
            for (float s : {-1.f, 1.f}) {
                g.box({s * (b - .2f), .04f, (z1 + z2) / 2 + .1f}, {.36f, .1f, z2 - z1 - .2f}, white, .008f);
                g.box({s * (b - .2f), .06f, z2 - .12f}, {.42f, .14f, .14f}, white, .02f);
            }
            g.as(cornice).mould({{-.5f, z2 - .1f}, {.05f, z2 - .1f}, {.12f, z2}, {.28f, z2 + .05f}, {.32f, z2 + .15f}, {-.5f, z2 + .22f}}, -b, b, 1, white);
            dial(g.as(clock).offset(0, 0, (z1 + z2) / 2 + .1f));

            // Louvred belfry between corner piers.
            auto h = group("Louvred belfry", cupola, stage(c));
            Opening arch{0, 1.5f, z2 + .55f, 1.05f, .75f};
            Wall w{-c, c, z2 + .1f, z3, {arch}};
            backing(h, w, -.14f, 0, white, .03f);
            ring(h, arch, -.02f, .13f, -.08f, .05f, white, 10);
            legs(h, arch, -.02f, .13f, -.08f, .05f, white);
            h.box({0, .03f, arch.z - .05f}, {1.86f, .16f, .1f}, white, .012f);
            for (float z = arch.z + .06f; z < arch.z + arch.h + arch.rise - .08f; z += .115f) {
                float r = arch.half(z, false);
                if (r > .08f) h.offset(0, -.07f, z).local(Mat4::rotation_x(-.7f)).box({}, {2 * r, .14f, .014f}, sash);
            }
            h.box({0, -.2f, z2 + 1.35f}, {1.55f, .02f, 1.8f}, dark);
            h.as(cornice).mould({{-.5f, z3 - .1f}, {.05f, z3 - .1f}, {.1f, z3}, {.27f, z3 + .05f}, {.31f, z3 + .15f}, {-.5f, z3 + .22f}}, -c, c, 1, white);
        }
        // Skirt flashing over the ridge, then a ribbed dome with lantern finial.
        auto f = group("Cupola dome", roof);
        f.box({0, 0, 13.35f}, {2 * a + .5f, 2 * a + .5f, .14f}, patina, .03f);
        for (float q : {z1 + .27f, z2 + .25f, z3 + .22f}) f.box({0, 0, q - .03f}, {2 * a - .1f - (q - z1) * .22f, 2 * a - .1f - (q - z1) * .22f, .07f}, patina, .02f);
        auto dome = patch(64, 18, patina, roof, [&](float u, float v, SurfaceAttrs& t) {
            float phi = v * kHalfPi * .94f, seg = u * 16 - std::floor(u * 16);
            float r = 1.62f * std::cos(phi) * (1 + .012f * std::sin(seg * kPi));
            t.color_jitter = .5f * fbm(Vec3{u * 9, v * 2, 2}, 3);
            Vec3 e = around(u * kTwoPi);
            return Vec3{e.x * r, e.y * r, z3 + .22f + 1.75f * std::sin(phi)};
        });
        append_mesh(f.m, dome, f.xf);
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 10; ++j) {
                auto pt = [&](float v) {
                    float phi = v * kHalfPi * .94f;
                    return around(i * kTwoPi / 16) * (1.64f * std::cos(phi)) + Z * (z3 + .23f + 1.77f * std::sin(phi));
                };
                f.rod(pt(j / 10.f), pt((j + 1) / 10.f), .026f, patina, 8);
            }
        f.offset(0, 0, z3 + 1.9f).turned(std::array<Vec2, 8>{{{.34f, 0}, {.36f, .1f}, {.22f, .16f}, {.2f, .5f}, {.3f, .56f}, {.24f, .66f}, {.08f, .9f}, {.05f, 1}}}, patina, 20);
        f.offset(0, 0, z3 + 2.88f).turned(std::array<Vec2, 7>{{{.05f, 0}, {.12f, .06f}, {.15f, .15f}, {.12f, .24f}, {.04f, .3f}, {.025f, .9f}, {.004f, 1.25f}}}, gilt, 20);
    }
    void dial(Frame f) const {
        auto disc = f.local(Mat4::rotation_x(-kHalfPi));
        disc.turned(std::array<Vec2, 3>{{{.98f, 0}, {.98f, .07f}, {.9f, .1f}}}, white, 56);
        disc.turned(std::array<Vec2, 2>{{{.84f, .05f}, {.84f, .105f}}}, ivory, 56);
        for (int i = 0; i < 60; ++i) {
            bool hour = i % 5 == 0;
            Vec3 d{std::sin(i * kTwoPi / 60), 0, std::cos(i * kTwoPi / 60)};
            f.bar(d * (hour ? .58f : .74f) + Y * .11f, d * .79f + Y * .11f, hour ? .012f : .01f, hour ? .06f : .014f, sash);
        }
        auto hand = [&](float turn, float reach, float wide) {
            Vec3 d{-std::sin(turn), 0, std::cos(turn)};
            f.bar(d * -.16f + Y * .125f, d * reach + Y * .125f, .012f, wide, sash);
        };
        hand(kTwoPi * (10 + 9 / 60.f) / 12, .48f, .06f);
        hand(kTwoPi * 9 / 60.f, .72f, .04f);
        disc.rod({}, {0, 0, .14f}, .05f, sash, 16);
    }

    void rooms() {
        auto f = group("Court floors and partitions", inside);
        f.box({0, 0, main - .15f}, {23, 15, .28f}, oak);
        f.box({0, 0, 6.6f}, {23, 15, .3f}, plaster);
        f.box({0, 0, 9.05f}, {23, 15, .1f}, plaster);
        for (float s : {-1.f, 1.f}) {
            f.box({0, s * 2.2f, 5.2f}, {22.9f, .2f, 7.4f}, plaster);
            f.box({s * 3.4f, 0, 5.2f}, {.2f, 14.9f, 7.4f}, plaster);
            for (int k = 0; k < 4; ++k) f.box({s * (5 + k * 1.7f), 4.8f, main + .5f}, {1.1f, 3.2f, .9f}, oak, .03f, .2f * (k % 2));
        }
    }

    void site() {
        Rect yard{{-15, -11}, {15, 19.4f}};
        grade(yard, 5);
        auto soil = [=, this](Vec3 p) { return .55f * smoothstep(.05f, .5f, gradient_noise(phase + p * .9f)) + .2f * smoothstep(.3f, .5f, gradient_noise(phase + p * 5)); };
        Rect plaza{{-7.8f, porchY + 3.2f}, {7.8f, 18.8f}}, west{{-15, 17}, {-7.8f, 18.8f}}, east{{7.8f, 17}, {15, 18.8f}};
        pavement("Forecourt", plaza, .04f, .3f, cast, soil);
        pavement("West walk", west, .04f, .3f, cast, soil);
        pavement("East walk", east, .04f, .3f, cast, soil);
        // Granite border and splash strip round the base.
        auto f = group("Granite borders", paving);
        for (float s : {-1.f, 1.f}) f.box({s * 7.9f, 16.9f, 0}, {.22f, 3.7f, .16f}, granite, .02f);
        for (int side = 1; side < 4; ++side) {
            float half = (side & 1 ? y : x), o = side & 1 ? x : y;
            auto g = f.local(facing(side == 1 ? o : side == 3 ? -o : 0, side == 2 ? -o : 0, -float(side)));
            int n = int(2 * half / 1.2f);
            for (int i = 0; i < n; ++i) g.box({(i + .5f) * 2 * half / n - half, .3f, .01f}, {2 * half / n - .01f, .5f, .1f}, granite, .01f, .6f * (value_noise({i * 1.7f, half, 3}) - .5f));
        }
        size_t yew = shoots("yew_needles", {.024f, .043f, .017f}, .042f, 26, .15f);
        std::vector<Rect> beds{{{-12, y + .05f}, {-7.3f, y + 1.6f}}, {{7.3f, y + .05f}, {12, y + 1.6f}}};
        for (auto& r : beds) bed(group("Planting bed", shrubs), r);
        for (int i = 0; i < 10; ++i) {
            Rng rng(seed.child("yew", i));
            float s = i < 5 ? -1 : 1, r = rng.range(.42f, .52f), h = i % 5 == 4 ? 1.7f : rng.range(.7f, .85f);
            shrub(seed.child("shrub", i), yew, {s * (7.85f + (i % 5) * .93f), y + .85f, .02f}, {r, r, h}, int(190 * (1 - .8f * env.burn_severity)));
        }
        std::vector<Rect> clearings{{{-x - .5f, -y - .5f}, {x + .5f, y}}, {{-porchX, y}, {porchX, porchY + 3.4f}}, plaza, west, east, beds[0], beds[1]};
        lawn(yard, 12, clearings);
    }

    void build() {
        auto f = group("Footings", footing);
        f.box({0, 0, -.35f}, {2 * x + .1f, 2 * y + .1f, .9f}, concrete);
        for (int i = 0; i < 4; ++i) elevation(i);
        rooms();
        portico();
        mainRoof();
        clockTower();
        site();
        complete(8.4f, 38, 3900000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "county_courthouse";
    out.category = "building.civic";
    Courthouse(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("county_courthouse", "building.civic",
                    "Neoclassical limestone courthouse with a six-column Ionic portico, verdigris hipped roof and clock cupola",
                    generate)
