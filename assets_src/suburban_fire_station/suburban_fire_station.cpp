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

    // Box the paved area into slabs. Joints fall on the 2.222 m control-joint
    // module that cast concrete is shaded with.
    void slabs(Frame f, Rect r, float top, float thick, M id, float module = 2.2222f) {
        auto cuts = [&](float lo, float hi) {
            std::vector<float> c{lo};
            for (float v = std::ceil(lo / module) * module; v < hi - .3f; v += module)
                if (v > lo + .3f) c.push_back(v);
            c.push_back(hi);
            return c;
        };
        auto us = cuts(r.lo.x, r.hi.x), vs = cuts(r.lo.y, r.hi.y);
        for (size_t j = 1; j < vs.size(); ++j)
            for (size_t i = 1; i < us.size(); ++i) {
                Rng rng(seed.child("slab", uint64_t(int(us[i] * 97) + 40000) * 7919 + int(vs[j] * 89)));
                float tint = rng.range(-.35f, .3f), sag = rng.range(-.004f, .003f);
                f.box({(us[i] + us[i - 1]) / 2, (vs[j] + vs[j - 1]) / 2, top - thick / 2 + sag},
                      {us[i] - us[i - 1] - .012f, vs[j] - vs[j - 1] - .012f, thick}, id, .009f, tint);
            }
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
    // Upright course over a flat opening or along a belt.
    void soldiers(Frame f, Seed key, float u0, float u1, float z, const Units& u, float proud = 0) {
        int n = std::max(1, int(std::round((u1 - u0) / (u.size.z + u.joint))));
        float step = (u1 - u0) / n;
        for (int i = 0; i < n; ++i) {
            Rng rng(key.child("soldier", i));
            float t = rng.range(.78f, 1.16f), warm = rng.range(.93f, 1.08f);
            InstanceState st;
            st.tint_scale = {t, t * warm, t * warm};
            st.nir_scale = t;
            int casting = rng.range_int(0, castings - 1);
            out.instances[u.set + casting].add(
                f.xf * at(u0 + (i + .5f) * step, proud - u.size.y / 2, z + u.size.x / 2 + u.joint / 2) *
                    Mat4::rotation_y(kHalfPi) * Mat4::scale({1, 1, (step - u.joint) / u.size.z}), st);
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

    // Metal window set back in its opening. Rails are heights as fractions of h.
    void window(Frame a, Seed key, float w, float h, int lights, std::initializer_list<float> rails, M frame, M glass,
                float blinds, float setback = .11f) {
        auto f = a.as(trim).offset(0, -setback, 0);
        constexpr float stile = .055f;
        for (float s : {-1.f, 1.f}) {
            f.box({s * (w - stile) / 2, 0, h / 2}, {stile, .11f, h}, frame, .003f);
            f.box({0, 0, h / 2 + s * (h - stile) / 2}, {w - stile, .11f, stile}, frame, .003f);
        }
        float pitch = (w - stile) / lights;
        for (int i = 1; i < lights; ++i)
            f.box({(i - .5f * lights) * pitch, .004f, h / 2}, {stile, .11f, h - stile}, frame, .003f);
        for (float r : rails) f.box({0, .002f, r * h}, {w - stile, .1f, .048f}, frame, .003f);
        for (int i = 0; i < lights; ++i) {
            Rng rng(key.child("light", i));
            float lean = rng.range(-.004f, .004f), drop = rng.range(.12f, .8f), tint = rng.range(-.5f, .2f);
            auto bay = f.offset((i + .5f - .5f * lights) * pitch, 0, .02f);
            bay.as(panes).local(Mat4::rotation_x(lean)).pane(pitch, h - .04f, glass);
            if (!rng.chance(blinds)) continue;
            // Slatted blind drawn part way, with its bottom rail.
            for (float z = h - .06f; z > h * (1 - drop); z -= .052f)
                bay.as(inside).offset(0, -.13f, z).local(Mat4::rotation_x(.7f)).box(
                    {}, {pitch - .07f, .046f, .003f}, shade, 0, tint);
            bay.as(inside).box({0, -.13f, h * (1 - drop) - .02f}, {pitch - .07f, .03f, .025f}, shade, 0, tint);
        }
    }
    M shade = finish(B::DarkInterior, "window_shade", {.46f, .43f, .36f}, .52f, .8f);

    // Fully adhered single-ply sheet with welded laps, silt rings and falls to the edge.
    void deck(Rect r, float z, M ply, const char* name) {
        auto f = group(name, roof, at(0, 0, z));
        Vec2 s = r.hi - r.lo;
        f.box({(r.lo.x + r.hi.x) / 2, (r.lo.y + r.hi.y) / 2, -.12f}, {s.x, s.y, .2f}, dark);
        Seed key = seed.child(name);
        struct Low { Vec2 p, radius; };
        std::vector<Low> lows(size_t(3 + s.x * s.y / 28));
        for (size_t i = 0; i < lows.size(); ++i) {
            Rng rng(key.child("low", i));
            float x = rng.range(r.lo.x, r.hi.x), y = rng.range(r.lo.y, r.hi.y);
            float a = rng.range(.4f, 1.5f), b = rng.range(.3f, .9f);
            lows[i] = {{x, y}, {a, b}};
        }
        int nx = int(s.x * 7), ny = int(s.y * 7);
        append_mesh(f.m, patch(nx, ny, ply, roof, [&](float u, float v, SurfaceAttrs&) {
            return Vec3{r.lo.x + u * s.x, r.lo.y + v * s.y, .006f * fbm(phase + Vec3{u * s.x, v * s.y, 0} * 1.3f, 3)};
        }), f.xf);
        retouch.push_back({out.meshes.size() - 1, [=, this](Vec3 p, SurfaceAttrs& a) {
            if (a.sky_exposure < .02f) return;
            float dirt = 0, fuzz = fbm(phase + p * 1.9f, 4);
            for (auto& l : lows) {
                float d = std::hypot((p.x - l.p.x) / l.radius.x, (p.y - l.p.y) / l.radius.y) + .4f * fuzz;
                dirt = std::max(dirt, .3f * (1 - smoothstep(.7f, 1.05f, d)) +
                                          .5f * (1 - smoothstep(.02f, .14f, std::abs(d - 1))));
            }
            float edge = std::exp(-2.2f * std::max(0.f, r.inset({p.x, p.y})));
            float roll = value_noise({std::floor(p.x / 1.9f), 3, 7}) - .5f;
            a.wear = aged * saturate(1.4f * dirt + .6f * edge + .4f * fuzz);
            a.moisture = .5f * a.wear;
            a.ao = std::min(a.ao, 1 - .7f * a.wear);
            a.color_jitter = clampf(.5f * roll + .5f * fuzz - a.wear, -1, 1);
        }});
        for (float x = r.lo.x + 1.9f; x < r.hi.x - .2f; x += 1.9f)
            f.box({x, (r.lo.y + r.hi.y) / 2, .006f}, {.07f, s.y, .009f}, ply, 0, -.2f);
    }

    // Upstand lining and folded metal coping along one wall. y = 0 is the wall face.
    void coping(Frame f, float u0, float u1, float deckZ, float top, M ply, M metal, float thick = .3f, float miter = 1) {
        f.as(roof).box({(u0 + u1) / 2, -thick - .01f, (deckZ + top) / 2}, {u1 - u0 - 2 * thick, .024f, top - deckZ}, ply, 0, -.2f);
        int n = std::max(1, int(std::round((u1 - u0) / 2.4f)));
        for (int i = 0; i < n; ++i) {
            float a = lerpf(u0, u1, float(i) / n), b = lerpf(u0, u1, float(i + 1) / n);
            float tint = .3f * (value_noise({a * 3, top, 5}) - .5f);
            std::vector<Vec2> cap{{.035f, top - .1f}, {.035f, top + .03f}, {-thick - .035f, top + .012f},
                                  {-thick - .035f, top - .08f}};
            for (size_t k = 0; k < 4; ++k) {
                Vec2 p = cap[k], q = cap[(k + 1) % 4];
                float ma = i == 0 ? miter : 0, mb = i == n - 1 ? miter : 0;
                f.as(roof).face({{a + .003f - ma * p.x, p.x, p.y}, {b - .003f + mb * p.x, p.x, p.y},
                                 {b - .003f + mb * q.x, q.x, q.y}, {a + .003f - ma * q.x, q.x, q.y}}, metal, tint);
            }
            if (i) f.as(roof).box({a, -thick / 2, top + .023f}, {.06f, thick + .08f, .012f}, metal, 0, tint - .2f);
        }
    }

    size_t airHandler = 0, exhaust = 0;
    PartId plant = out.register_part("Rooftop equipment", "building.hvac");
    M cabinet = finish(B::StandingSeamSteel, "equipment_enamel", {.44f, .425f, .375f}, .5f, .5f);
    M curb = finish(B::DarkInterior, "curb_flashing", {.33f, .33f, .315f}, .36f, .7f);
    void equipment() {
        Prototype p;
        p.name = "Packaged rooftop unit";
        Frame a{p.meshes.emplace_back(), plant};
        a.box({0, 0, .13f}, {2.5f, 1.5f, .28f}, curb, .012f);
        a.box({0, 0, .31f}, {2.66f, 1.64f, .09f}, zinc, .006f);
        a.box({0, 0, .86f}, {2.6f, 1.56f, 1.02f}, cabinet, .012f);
        a.box({0, 0, 1.4f}, {2.7f, 1.66f, .07f}, cabinet, .01f, .15f);
        for (float s : {-1.f, 1.f}) {
            auto side = a.local(Mat4::rotation_z(s < 0 ? kPi : 0)).offset(0, .785f, .86f);
            side.box({-s * .62f, 0, 0}, {1.2f, .02f, .86f}, dark);
            for (int i = 0; i < 17; ++i)
                side.offset(-s * .62f, .016f, -.4f + i * .05f).local(Mat4::rotation_x(-.6f)).box({}, {1.2f, .045f, .004f}, zinc);
            for (int k = 0; k < 2; ++k) {
                side.box({s * (.32f + .6f * k), .012f, 0}, {.56f, .024f, .9f}, cabinet, .006f, .1f * k);
                side.box({s * (.12f + .6f * k), .036f, 0}, {.03f, .03f, .15f}, dark, .005f);
            }
        }
        // Condenser fans under wire guards.
        for (float x : {-.86f, .02f}) {
            auto fan = a.offset(x, 0, 1.435f);
            append_mesh(fan.m, geom_ops::make_hollow_cylinder(.37f, .4f, .1f, 40, 1, cabinet, plant), fan.xf);
            fan.rod({0, 0, .003f}, {0, 0, .012f}, .37f, dark, 32);
            fan.rod({0, 0, .012f}, {0, 0, .075f}, .08f, zinc, 16);
            for (int i = 0; i < 4; ++i)
                fan.local(Mat4::rotation_z(i * kHalfPi) * at(.2f, 0, .045f) * Mat4::rotation_x(.45f)).box(
                    {}, {.29f, .17f, .006f}, zinc);
            for (int i = 1; i <= 6; ++i)
                append_mesh(fan.m, geom_ops::make_hollow_cylinder(.06f * i, .06f * i + .006f, .006f, 32, 1, zinc, plant),
                            fan.xf * at(0, 0, .1f));
            for (int i = 0; i < 4; ++i)
                fan.local(Mat4::rotation_z(i * kPi / 4)).rod({-.39f, 0, .098f}, {.39f, 0, .098f}, .005f, zinc, 6);
        }
        a.box({.96f, 0, 1.52f}, {.6f, 1.3f, .2f}, cabinet, .012f, -.1f);
        a.box({1.31f, .3f, .7f}, {.1f, .3f, .4f}, zinc, .008f);
        a.rod({1.34f, .3f, .5f}, {1.34f, .3f, -.02f}, .022f, dark);
        // Gas train on rubber blocks.
        a.rod({1.33f, -.45f, .55f}, {1.6f, -.45f, .55f}, .025f, zinc);
        a.rod({1.6f, -.45f, .57f}, {1.6f, -.45f, .1f}, .025f, zinc);
        a.rod({1.6f, -.45f, .12f}, {3.3f, -.45f, .12f}, .025f, zinc);
        for (float x : {1.9f, 3.1f}) a.box({x, -.45f, .045f}, {.12f, .25f, .11f}, dark, .01f);
        airHandler = repeat(std::move(p));

        Prototype e;
        e.name = "Spun aluminium exhaust fan";
        Frame b{e.meshes.emplace_back(), plant};
        b.box({0, 0, .13f}, {.72f, .72f, .28f}, curb, .012f);
        b.box({0, 0, .285f}, {.8f, .8f, .04f}, zinc, .004f);
        b.turned(std::array<Vec2, 9>{{{.26f, .3f}, {.27f, .42f}, {.42f, .43f}, {.43f, .52f}, {.4f, .6f}, {.31f, .68f},
                                     {.18f, .73f}, {.1f, .75f}, {.06f, .8f}}}, zinc, 32);
        exhaust = repeat(std::move(e));
    }
    void vent(Frame f, float h) const {
        f.turned(std::array<Vec2, 3>{{{.2f, -.01f}, {.09f, .1f}, {.075f, .22f}}}, curb, 18);
        f.rod({0, 0, .1f}, {0, 0, h}, .055f, zinc, 16);
        f.rod({0, 0, h}, {0, 0, h + .012f}, .043f, dark, 16);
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

// Two-bay volunteer-era station, 22 x 15 m, apparatus doors facing +Y.
struct Station : Kit {
    using Kit::Kit;
    static constexpr float back = -7.5f, front = 7.5f, west = -11, party = 1.8f, east = 11;
    static constexpr float wingFront = 6.3f, hallDeck = 6.35f, hallTop = 7.1f, wingDeck = 3.95f, wingTop = 4.55f;
    static constexpr float slab = .08f, base = 1.2f, towerX = 3.3f, towerY = 6.4f, towerHalf = 1.5f;
    static constexpr float doorW = 4.3f, doorH = 4.35f, bayX = 3.f;
    float towerTop = clampf(params.get_float("tower_height", 12.4f), 9, 18);
    Vec3 paint = tone("door", {.36f, .021f, .016f});

    PartId tower = out.register_part("Hose drying tower", "building.tower");
    PartId engine = out.register_part("Apparatus", "vehicle.fire_engine");
    PartId flagpole = out.register_part("Flagpole", "street.flagpole");
    PartId sign = out.register_part("Raised lettering", "building.sign");
    PartId yard = out.register_part("Generator and services", "building.utility");
    PartId marking = out.register_part("Pavement markings", "ground.marking");

    M red = finish(B::StandingSeamSteel, "engine_red_enamel", paint, .42f, .38f);
    M clay = finish(B::WeatheredRedBrick, "station_red_brick", tone("brick", {.2f, .062f, .038f}), .25f, .84f);
    M mortar = finish(B::LimeMortar, "grey_mortar", {.25f, .225f, .19f}, .28f, .92f);
    M block = finish(B::LimeMortar, "split_face_block", {.29f, .265f, .222f}, .31f, .93f);
    M stone = finish(B::LimeMortar, "cast_stone", {.41f, .38f, .32f}, .43f, .82f);
    M ply = finish(B::DarkInterior, "tpo_membrane", {.55f, .55f, .53f}, .56f, .62f);
    M metal = finish(B::StandingSeamSteel, "bronze_coping", {.085f, .072f, .06f}, .12f, .45f);
    M alloy = finish(B::GalvanizedSteel, "clear_anodized", {.42f, .425f, .42f}, .42f, .4f);
    M white = finish(B::DarkInterior, "white_enamel", {.6f, .6f, .57f}, .62f, .5f);
    M chrome = finish(B::GalvanizedSteel, "chrome_plate", {.6f, .6f, .6f}, .6f, .18f);
    M yellow = finish(B::DarkInterior, "safety_yellow", {.62f, .36f, .02f}, .6f, .5f);
    M rubber = finish(B::DarkInterior, "tyre_rubber", {.028f, .027f, .026f}, .035f, .85f);
    M navy = finish(B::DarkInterior, "flag_blue", {.022f, .03f, .095f}, .3f, .8f);
    M scarlet = finish(B::DarkInterior, "flag_red", {.4f, .022f, .03f}, .5f, .8f);
    M glass = tinted("low_e_glass", {.52f, .62f, .6f}, .3f, 1.62f);

    Units brick = units("Modular face brick", {.194f, .09f, .057f}, .01f, clay, .0022f);
    Units cmu = units("Split-face block", {.39f, .12f, .19f}, .01f, block, .006f);

    // Block base, cast-stone water table and brick above, over one backup wall.
    void masonry(Frame f, const char* tag, Wall w, bool faced = true) {
        Seed key = seed.child(tag);
        // Stop short of the ends, where the return wall's facing covers the corner.
        Wall core = w;
        core.lo += .09f;
        core.hi -= .09f;
        backing(f.as(walls), core, -.3f, -.0885f, mortar, .067f);
        float brickFrom = w.z0;
        if (faced && w.z0 < .5f) {
            Wall low{w.lo, w.hi, w.z0, base, w.holes};
            lay(f, key.child("block"), low, cmu, .02f, .1f);
            constexpr float lip = .055f;
            std::vector<Vec2> table{{lip, base}, {lip, base + .05f}, {0, base + .1f}, {-.1f, base + .1f}, {-.1f, base}};
            for (Vec2 s : low.runs(base + .04f, true)) {
                // Carried past the wall ends so the stones close at the corners.
                if (s.x == w.lo) s.x -= lip;
                if (s.y == w.hi) s.y += lip;
                f.as(trim).mould(table, s.x, s.y, 0, stone);
                std::vector<Vec3> left, right;
                for (Vec2 q : table) {
                    left.insert(left.begin(), Vec3{s.x, q.x, q.y});
                    right.push_back({s.y, q.x, q.y});
                }
                f.as(trim).face(left, stone);
                f.as(trim).face(right, stone);
            }
            brickFrom = base + .1f;
        }
        Wall high{w.lo, w.hi, brickFrom, w.z1, w.holes};
        lay(f, key.child("brick"), high, brick);
    }
    void belt(Frame f, float u0, float u1, float z, float h, float proud = .03f) {
        int n = std::max(1, int(std::round((u1 - u0) / 1.2f)));
        for (int i = 0; i < n; ++i) {
            float tint = .5f * (value_noise({i * 1.7f, z, u0}) - .5f), step = (u1 - u0) / n;
            f.as(trim).box({u0 + (i + .5f) * step, proud - .1f, z + h / 2}, {step - .006f, .2f, h}, stone, .006f, tint);
        }
    }

    void overhead(Frame a, Seed key, float w, float h) {
        auto f = a.as(doors).offset(0, -.2f, 0);
        for (float s : {-1.f, 1.f}) f.box({s * (w / 2 - .05f), .1f, h / 2}, {.1f, .24f, h}, red, .006f);
        f.box({0, .1f, h - .06f}, {w - .2f, .24f, .12f}, red, .006f);
        int rows = 7, lights = 4;
        float rise = (h - .12f) / rows, cell = (w - .28f) / lights;
        for (int j = 0; j < rows; ++j) {
            Rng rng(key.child("section", j));
            float lean = rng.range(-.004f, .004f), tint = rng.range(-.2f, .2f);
            auto r = f.offset(0, lean, j * rise + .01f);
            bool lit = j >= 2 && j <= 5;
            if (!lit) {
                r.box({0, -.02f, rise / 2}, {w - .2f, .05f, rise - .008f}, red, .005f, tint);
                for (int i = 0; i < lights; ++i) {
                    float u = (i + .5f - lights / 2.f) * cell;
                    r.box({u, .008f, rise / 2}, {cell - .16f, .014f, rise - .2f}, red, .006f, tint - .15f);
                }
                continue;
            }
            for (float z : {.035f, rise - .035f}) r.box({0, 0, z}, {w - .2f, .055f, .062f}, red, .004f, tint);
            for (int i = 0; i <= lights; ++i)
                r.box({(i - lights / 2.f) * cell, 0, rise / 2}, {.075f, .055f, rise - .01f}, red, .004f, tint);
            for (int i = 0; i < lights; ++i)
                r.as(panes).offset((i + .5f - lights / 2.f) * cell, 0, .05f).local(Mat4::rotation_x(lean)).pane(cell - .06f, rise - .1f, clear);
        }
        f.box({0, 0, .012f}, {w - .2f, .06f, .035f}, rubber, .008f);
        for (float s : {-1.f, 1.f}) {
            f.box({s * .5f, .03f, .33f}, {.18f, .03f, .04f}, alloy, .008f);
            f.box({s * (w / 2 - .19f), -.06f, h / 2}, {.05f, .05f, h - .2f}, zinc);
        }
    }

    void pumper(Frame f, bool ambulance) {
        M body = ambulance ? white : red, stripe = ambulance ? red : white;
        float l = ambulance ? 6.2f : 8.8f, top = ambulance ? 2.7f : 3.05f;
        f.box({0, -.6f, .78f}, {2.44f, 1.2f, .75f}, body, .06f);
        f.box({0, -1.05f, 1.72f}, {2.42f, 1.9f, 1.5f}, body, .12f);
        f.box({0, -.12f, 1.78f}, {2.1f, .08f, .86f}, dark, .03f);
        f.box({0, -l / 2 - 1, (top + .55f) / 2}, {2.46f, l - 2.1f, top - .55f}, ambulance ? white : red, .05f);
        for (float s : {-1.f, 1.f}) {
            f.box({s * 1.225f, -l / 2 - 1.2f, 1.45f}, {.03f, l - 2.9f, 1.3f}, ambulance ? white : alloy, .008f);
            f.box({s * 1.235f, -l / 2, .98f}, {.02f, l - .5f, .16f}, stripe, .004f);
            for (float y : {-1.35f, -l + 1.5f}) {
                f.rod({s * .92f, y, .5f}, {s * 1.24f, y, .5f}, .5f, rubber, 32);
                f.rod({s * 1.22f, y, .5f}, {s * 1.25f, y, .5f}, .28f, chrome, 24);
            }
            f.box({s * .86f, .03f, .92f}, {.44f, .06f, .2f}, chrome, .02f);
            f.rod({s * .97f, .05f, .92f}, {s * .97f, .075f, .92f}, .08f, white, 16);
            f.box({s * 1.38f, -.2f, 1.85f}, {.2f, .1f, .42f}, dark, .03f);
            f.box({s * .62f, -.75f, 2.58f}, {.95f, .3f, .17f}, s < 0 ? red : navy, .04f);
        }
        f.box({0, .12f, .5f}, {2.5f, .5f, .26f}, chrome, .04f);
        f.box({0, .02f, .98f}, {1.05f, .06f, .5f}, chrome, .015f);
        for (int i = -4; i <= 4; ++i) f.box({i * .11f, .055f, .98f}, {.05f, .02f, .42f}, dark);
        f.box({0, .03f, 1.32f}, {2.3f, .05f, .13f}, stripe, .01f);
        if (!ambulance)
            for (int i = 0; i < 3; ++i) f.box({(i - 1) * .4f, -5.5f, top + .06f + .05f * i}, {.34f, 5.4f, .09f}, alloy, .01f);
    }

    void hall() {
        float mid = (west + party) / 2, half = (party - west) / 2;
        Seed key = seed.child("hall");
        auto f = group("Apparatus bay front", walls, facing(mid, front, 0));
        std::vector<Opening> open;
        for (float s : {-1.f, 1.f}) open.push_back({s * bayX, doorW, slab, doorH, 0, .3f});
        masonry(f, "hall front", {-half, half, slab, hallTop, open});
        for (float s : {-1.f, 1.f}) {
            overhead(f.offset(s * bayX, 0, slab), key.child("door", s > 0), doorW, doorH);
            f.as(trim).box({s * bayX, -.12f, slab + doorH + .15f}, {doorW + .5f, .3f, .3f}, stone, .012f);
            // Jamb guards and gooseneck lights.
            for (float t : {-1.f, 1.f}) {
                float u = s * bayX + t * (doorW / 2 + .01f);
                f.as(doors).box({u + t * .05f, .03f, .62f}, {.13f, .07f, 1.08f}, yellow, .012f);
            }
            auto lamp = f.as(trim).offset(s * bayX, 0, 5.28f);
            lamp.rod({0, 0, 0}, {0, .05f, 0}, .07f, metal, 16);
            lamp.rod({0, .04f, 0}, {0, .42f, .16f}, .018f, metal);
            lamp.rod({0, .42f, .16f}, {0, .58f, .02f}, .018f, metal);
            lamp.offset(0, .6f, -.16f).turned(std::array<Vec2, 4>{{{.2f, 0}, {.17f, .06f}, {.07f, .13f}, {.04f, .2f}}}, red, 24);
        }
        belt(f, -half, half, 5.72f, .2f);
        soldiers(f, key.child("soldiers"), -half, half, 5.92f, brick, .012f);
        lettering(f.as(sign).offset(0, .005f, 4.98f), "FIRE STATION 2", .36f, .05f, white);
        coping(f, -half, half, hallDeck, hallTop, ply, metal);

        auto rear = group("Apparatus bay rear", walls, facing(mid, back, 2));
        std::vector<Opening> rearOpen{{-bayX, doorW, slab, doorH, 0, .3f}, {1.1f, 1.02f, slab, 2.15f, 0, .2f},
                                      {3.6f, 2.6f, 3.4f, 1.1f, 0, .2f}};
        masonry(rear, "hall rear", {-half, half, slab, hallTop, rearOpen});
        overhead(rear.offset(-bayX, 0, slab), key.child("rear door"), doorW, doorH);
        manDoor(rear.offset(1.1f, 0, slab));
        window(rear.offset(3.6f, 0, 3.4f), key.child("rear window"), 2.6f, 1.1f, 3, {}, alloy, glass, 0);
        for (auto& o : rearOpen) sills(rear, o);
        belt(rear, -half, half, 5.72f, .2f);
        coping(rear, -half, half, hallDeck, hallTop, ply, metal);
        for (float u : {-half + .5f, half - .5f}) leader(rear.offset(u, 0, 0), hallDeck);

        auto side = group("Apparatus bay side", walls, facing(west, 0, 1));
        std::vector<Opening> high;
        for (int i = -1; i <= 1; ++i) high.push_back({i * 4.2f, 2.4f, 3.4f, 1.2f, 0, .2f});
        masonry(side, "hall side", {back + .102f, front - .102f, slab, hallTop, high});
        for (auto& o : high) {
            window(side.offset(o.u, 0, o.z), key.child("side", int(o.u) + 9), o.w, o.h, 3, {}, alloy, glass, 0);
            sills(side, o);
        }
        belt(side, back + .1f, front - .1f, 5.72f, .2f);
        coping(side, back, front, hallDeck, hallTop, ply, metal);
        for (float u : {-2.1f, 2.1f}) leader(side.offset(u, 0, 0), hallDeck);

        auto divide = group("Party wall above wing", walls, facing(party, 0, -1));
        masonry(divide, "party", {back + .102f, front - .102f, wingDeck - .2f, hallTop, {}});
        coping(divide, back, front, hallDeck, hallTop, ply, metal);
        divide.as(roof).box({0, .012f, wingDeck + .15f}, {front - back, .03f, .32f}, zinc, .003f);
        deck({{west + .3f, back + .3f}, {party - .3f, front - .3f}}, hallDeck, ply, "Hall roof");

        auto room = group("Apparatus floor", inside);
        room.box({mid, 0, slab / 2 - .2f}, {2 * half - .5f, front - back - .5f, .4f + slab}, cast, 0, -.3f);
        room.box({mid, 0, hallDeck - .45f}, {2 * half - .6f, front - back - .6f, .06f}, zinc);
        for (float y = back + 1; y < front; y += 1.5f)
            room.box({mid, y, hallDeck - .72f}, {2 * half - .6f, .1f, .5f}, zinc);
        for (float s : {-1.f, 1.f})
            for (float y : {-5.f, -1.f, 3.f}) room.box({mid + s * bayX, y, 5.2f}, {.3f, 2.4f, .1f}, white, .01f);
        room.box({party - .36f, 0, 2.9f}, {.1f, 14.2f, 5.7f}, white);
        room.box({west + .36f, 0, 1.5f}, {.08f, 14.2f, 2.9f}, white);
        // Turnout gear racks along the inner wall.
        for (int i = 0; i < 12; ++i) {
            room.box({party - .7f, -5.5f + i * .75f, 1.1f}, {.5f, .5f, 1.3f}, i % 3 ? yellow : dark, .06f, .3f * (i % 2));
            room.box({party - .7f, -5.5f + i * .75f + .36f, 1.05f}, {.62f, .03f, 2.05f}, zinc);
        }
        pumper(group("Pumper", engine, at(mid + bayX, front - 1.5f, slab)), false);
        pumper(group("Ambulance", engine, at(mid - bayX, front - 1.9f, slab)), true);
    }
    void sills(Frame f, const Opening& o) {
        if (o.z > .5f) f.as(trim).mould({{.07f, o.z - .09f}, {.07f, o.z - .03f}, {-.14f, o.z + .02f}, {-.14f, o.z - .09f}},
                                        o.u - o.w / 2 - .06f, o.u + o.w / 2 + .06f, 0, stone);
        if (o.lintel < .25f) soldiers(f, seed.child("lintel", int(o.u * 50 + 4000)), o.u - o.w / 2, o.u + o.w / 2, o.z + o.h, brick, .004f);
    }
    void leader(Frame f, float top) const {
        f.as(roof).box({0, .1f, top - .05f}, {.32f, .2f, .26f}, metal, .012f);
        f.as(roof).box({0, .075f, top / 2 + .06f}, {.11f, .09f, top - .4f}, metal, .008f);
        for (float z = .8f; z < top - .5f; z += 1.6f) f.as(roof).box({0, .06f, z}, {.17f, .09f, .04f}, metal, .004f);
        f.as(roof).offset(0, .15f, .2f).local(Mat4::rotation_x(1)).box({}, {.11f, .1f, .28f}, metal, .008f);
        f.as(paving).box({0, .46f, .02f}, {.32f, .7f, .1f}, cast, .02f);
    }
    void manDoor(Frame a) const {
        auto f = a.as(doors).offset(0, -.1f, 0);
        for (float s : {-1.f, 1.f}) f.box({s * .485f, 0, 1.075f}, {.06f, .16f, 2.15f}, metal, .004f);
        f.box({0, 0, 2.12f}, {1.02f, .16f, .06f}, metal, .004f);
        f.box({0, -.02f, 1.05f}, {.91f, .05f, 2.08f}, red, .005f);
        f.box({0, .008f, .16f}, {.82f, .008f, .24f}, alloy, .002f);
        f.rod({.36f, .01f, 1.02f}, {.36f, .07f, 1.02f}, .026f, chrome);
        f.rod({.22f, .07f, 1.02f}, {.37f, .07f, 1.02f}, .014f, chrome);
        for (float z : {.25f, 1.05f, 1.85f}) f.rod({-.46f, .012f, z}, {-.46f, .012f, z + .11f}, .012f, alloy);
        a.as(trim).box({0, .07f, 2.5f}, {.24f, .14f, .16f}, metal, .02f);
        a.as(paving).box({0, .65f, -.04f}, {1.5f, 1.3f, .2f}, cast, .01f);
    }

    void wing() {
        float mid = (party + east) / 2;
        Seed key = seed.child("wing");
        auto f = group("Quarters front", walls, facing(mid, wingFront, 0));
        float half = (east - party) / 2;
        std::vector<Opening> open{{-.3f, 2.3f, slab, 2.75f, 0, .2f}, {2.7f, 2.2f, 1.3f, 1.6f, 0, .2f}};
        masonry(f, "wing front", {-half, half, slab, wingTop, open});
        entrance(f.offset(-.3f, 0, slab), 2.3f, 2.75f);
        window(f.offset(2.7f, 0, 1.3f), key.child("day"), 2.2f, 1.6f, 2, {.3f}, alloy, glass, .6f);
        for (auto& o : open) sills(f, o);
        belt(f, -half, half, 3.62f, .16f);
        coping(f, -half, half, wingDeck, wingTop, ply, metal);
        f.as(sign).box({1.08f, .012f, 2.2f}, {.42f, .03f, .3f}, metal, .006f);
        lettering(f.as(sign).offset(1.08f, .025f, 2.1f), "210", .17f, .012f, white);

        auto side = group("Quarters side", walls, facing(east, (back + wingFront) / 2, -1));
        float run = (wingFront - back) / 2;
        std::vector<Opening> bunks;
        for (int i = 0; i < 5; ++i) bunks.push_back({(i - 2) * 2.55f, 1.5f, 1.3f, 1.6f, 0, .2f});
        masonry(side, "wing side", {-run + .102f, run - .102f, slab, wingTop, bunks});
        for (int i = 0; i < 5; ++i) {
            window(side.offset(bunks[i].u, 0, 1.3f), key.child("bunk", i), 1.5f, 1.6f, 2, {.3f}, alloy, glass, .75f);
            sills(side, bunks[i]);
        }
        belt(side, -run + .1f, run - .1f, 3.62f, .16f);
        coping(side, -run, run, wingDeck, wingTop, ply, metal);

        auto rear = group("Quarters rear", walls, facing(mid, back, 2));
        std::vector<Opening> service{{-2.6f, 1.02f, slab, 2.15f, 0, .2f}, {.2f, 1.8f, 1.7f, 1.2f, 0, .2f}, {2.9f, 1.8f, 1.7f, 1.2f, 0, .2f}};
        masonry(rear, "wing rear", {-half, half, slab, wingTop, service});
        manDoor(rear.offset(-2.6f, 0, slab));
        for (int i = 1; i < 3; ++i) window(rear.offset(service[i].u, 0, 1.7f), key.child("kitchen", i), 1.8f, 1.2f, 2, {}, alloy, glass, .5f);
        for (auto& o : service) sills(rear, o);
        belt(rear, -half, half, 3.62f, .16f);
        coping(rear, -half, half, wingDeck, wingTop, ply, metal);
        for (float u : {-half + .45f, half - .7f}) leader(rear.offset(u, 0, 0), wingDeck);
        deck({{party, back + .3f}, {east - .3f, wingFront - .3f}}, wingDeck, ply, "Wing roof");

        auto room = group("Quarters rooms", inside);
        M wallboard = finish(B::DarkInterior, "painted_wallboard", {.44f, .4f, .32f}, .5f, .9f);
        M floor = finish(B::DarkInterior, "vinyl_floor", {.16f, .13f, .1f}, .22f, .6f);
        room.box({mid, (back + wingFront) / 2, slab / 2 - .2f}, {2 * half - .5f, 2 * run - .5f, .4f + slab}, floor);
        room.box({mid, (back + wingFront) / 2, 3.1f}, {2 * half - .6f, 2 * run - .6f, .05f}, white);
        room.box({east - 4.2f, back + run, 1.6f}, {.12f, 2 * run - .8f, 3}, wallboard);
        for (int i = 0; i < 6; ++i) room.box({east - 2.2f, back + .32f + i * 2.55f, 1.6f}, {3.8f, .12f, 3}, wallboard);
        for (int i = 0; i < 5; ++i) {
            room.box({east - 1.5f, back + 1.4f + i * 2.55f, .45f}, {2, .95f, .5f}, i % 2 ? navy : wallboard, .05f);
            room.box({east - 3.6f, back + 1.1f + i * 2.55f, 1.1f}, {.6f, .9f, 2}, zinc, .01f);
        }
    }

    void entrance(Frame a, float w, float h) {
        auto f = a.as(doors).offset(0, -.14f, 0);
        float leaf = 1.0f, hinge = -w / 2 + .06f;
        for (float u : {-w / 2 + .03f, hinge + leaf + .06f, w / 2 - .03f}) f.box({u, 0, h / 2}, {.06f, .12f, h}, alloy, .004f);
        for (float z : {2.2f, h - .03f}) f.box({0, 0, z}, {w - .12f, .12f, .07f}, alloy, .004f);
        f.box({hinge + leaf + .09f + .53f, 0, .1f}, {1.06f, .12f, .2f}, alloy, .004f);
        f.as(panes).offset(hinge + leaf + .09f + .53f, 0, .18f).pane(1.04f, 2, clear);
        f.as(panes).offset(0, 0, 2.23f).pane(w - .1f, h - 2.28f, clear);
        auto d = f.offset(hinge + leaf / 2 + .02f, 0, 0);
        for (float s : {-1.f, 1.f}) d.box({s * (leaf / 2 - .05f), 0, 1.08f}, {.09f, .05f, 2.14f}, red, .004f);
        for (float z : {.12f, 2.1f}) d.box({0, 0, z}, {leaf - .18f, .05f, z < 1 ? .22f : .1f}, red, .004f);
        d.as(panes).offset(0, 0, .2f).pane(leaf - .16f, 1.88f, clear);
        d.rod({.38f, .06f, .85f}, {.38f, .06f, 1.35f}, .014f, chrome);
        for (float z : {.88f, 1.32f}) d.rod({.38f, 0, z}, {.38f, .06f, z}, .01f, chrome);
        // Flat steel canopy hung from the wall.
        auto c = a.as(trim).offset(0, 0, h + .22f);
        c.box({0, .75f, .07f}, {w + 1, 1.5f, .1f}, white, .006f);
        c.box({0, 1.5f, .08f}, {w + 1.04f, .06f, .24f}, red, .006f);
        for (float s : {-1.f, 1.f}) {
            c.box({s * (w / 2 + .5f), .75f, .08f}, {.06f, 1.5f, .24f}, red, .006f);
            c.rod({s * (w / 2 + .3f), .02f, .72f}, {s * (w / 2 + .3f), 1.3f, .14f}, .014f, metal);
            c.box({s * (w / 2 + .3f), .02f, .72f}, {.13f, .04f, .13f}, metal, .006f);
        }
    }

    void hoseTower() {
        for (int k = 0; k < 4; ++k) {
            Vec3 d = around(kHalfPi - k * kHalfPi);
            auto f = group("Hose tower", tower, facing(towerX + d.x * towerHalf, towerY + d.y * towerHalf, float(-k)));
            float half = towerHalf - (k & 1 ? .102f : 0), from = k == 0 || k == 1 ? slab : k == 2 ? wingDeck - .2f : hallDeck - .3f;
            std::vector<Opening> open{{0, 1.5f, towerTop - 2.5f, 1.5f, 0, .2f}};
            if (k < 2) open.push_back({0, .62f, 5.2f, 3.6f, 0, .2f});
            masonry(f, k == 0 ? "tower n" : k == 1 ? "tower e" : k == 2 ? "tower s" : "tower w", {-half, half, from, towerTop, open});
            // Below the hall roof only the strip standing proud of the bay front shows.
            if (k == 3) masonry(f, "tower return", {front - towerY - .002f, half, slab, from, {}});
            for (auto& o : open) {
                sills(f, o);
                if (o.w < 1) {
                    window(f.offset(o.u, 0, o.z), seed.child("tower light", k), o.w, o.h, 1, {.33f, .66f}, alloy, glass, 0);
                    continue;
                }
                auto g = f.offset(o.u, -.1f, o.z);
                for (float s : {-1.f, 1.f}) g.box({s * (o.w / 2 - .03f), 0, o.h / 2}, {.06f, .12f, o.h}, red, .004f);
                for (float s : {.03f, o.h - .03f}) g.box({0, 0, s}, {o.w, .12f, .06f}, red, .004f);
                for (float z = .1f; z < o.h - .06f; z += .105f)
                    g.offset(0, .01f, z).local(Mat4::rotation_x(-.7f)).box({}, {o.w - .1f, .13f, .008f}, red);
                g.box({0, -.12f, o.h / 2}, {o.w, .02f, o.h}, dark);
            }
            belt(f, -half, half, towerTop - 2.86f, .16f);
            belt(f, -half, half, towerTop - .34f, .34f, .05f);
            // Low metal cap with a deep fascia.
            float e = towerHalf + .32f, z = towerTop;
            auto cap = f.as(roof).offset(0, -towerHalf, 0);
            cap.face({{e, e, z + .2f}, {-e, e, z + .2f}, {0, 0, z + .95f}}, metal);
            cap.face({{e, e, z}, {-e, e, z}, {-e, e, z + .2f}, {e, e, z + .2f}}, metal);
            cap.face({{-e, e, z}, {e, e, z}, {0, 0, z}}, white, -.4f);
            for (int i = -3; i <= 3; ++i) {
                float u = i * .45f, rise = .75f * (e - std::abs(u)) / e;
                cap.bar({u, e, z + .215f}, {u, std::abs(u), z + .215f + rise}, .03f, .035f, metal);
            }
            cap.bar({e, e, z + .22f}, {0, 0, z + .97f}, .08f, .04f, metal);
        }
        auto a = group("Tower mast", tower, at(towerX, towerY, towerTop + .9f));
        a.rod({0, 0, 0}, {0, 0, .5f}, .05f, zinc);
        a.rod({0, 0, .45f}, {0, 0, 2.5f}, .016f, zinc, 8);
        for (float z : {.9f, 1.3f, 1.7f}) a.rod({-.3f, 0, z}, {.3f, 0, z}, .008f, zinc, 6);
        for (float s : {-1.f, 1.f})
            a.offset(0, 0, .3f).local(Mat4::rotation_x(s * kHalfPi)).turned(
                std::array<Vec2, 4>{{{.03f, .05f}, {.045f, .16f}, {.08f, .24f}, {.13f, .29f}}}, cabinet, 24);
    }

    void rooftop() {
        equipment();
        out.instances[airHandler].add(at(-5.2f, -1.6f, hallDeck));
        out.instances[airHandler].add(at(7.2f, -2.4f, wingDeck) * Mat4::rotation_z(kHalfPi) * Mat4::scale(.86f));
        for (Vec2 p : {Vec2{-8.6f, 3.4f}, Vec2{-1.2f, 3.4f}}) out.instances[exhaust].add(at(p.x, p.y, hallDeck) * Mat4::scale(1.3f));
        out.instances[exhaust].add(at(4.4f, -5.4f, wingDeck));
        auto f = group("Roof penetrations", plant);
        vent(f.offset(-9.6f, -5.2f, hallDeck), .55f);
        vent(f.offset(9.2f, -5.6f, wingDeck), .5f);
        vent(f.offset(8.8f, 3.2f, wingDeck), .5f);
        vent(f.offset(3.1f, .6f, wingDeck), .6f);
        // Hatch and walkway pads to the equipment.
        f.box({-.2f, -5.6f, hallDeck + .16f}, {1.1f, 1, .34f}, curb, .012f);
        f.box({-.2f, -5.6f, hallDeck + .36f}, {1.2f, 1.1f, .09f}, zinc, .015f);
        for (int i = 0; i < 6; ++i) f.box({-1.2f - .76f * i, -4.2f, hallDeck + .015f}, {.72f, .76f, .03f}, curb, .008f, -.7f);
        for (int i = 0; i < 5; ++i) f.box({3.2f + .76f * i, -4.2f, wingDeck + .015f}, {.72f, .76f, .03f}, curb, .008f, -.7f);
        auto ladder = f.local(at(party, -4.2f, wingDeck) * Mat4::rotation_z(-kHalfPi));
        for (float u : {-.23f, .23f}) ladder.rod({u, .18f, .05f}, {u, .18f, hallTop - wingDeck + 1}, .022f, zinc);
        for (float z = .3f; z < hallTop - wingDeck; z += .3f) ladder.rod({-.23f, .18f, z}, {.23f, .18f, z}, .014f, zinc, 8);
        for (float z : {.6f, 2.2f}) for (float u : {-.23f, .23f}) ladder.rod({u, 0, z}, {u, .18f, z}, .012f, zinc, 8);
    }

    void standard(Vec3 p) {
        auto f = group("Flagpole", flagpole, Mat4::translation(p));
        f.turned(std::array<Vec2, 4>{{{.8f, -.3f}, {.8f, .12f}, {.74f, .16f}, {.2f, .17f}}}, cast, 40);
        f.turned(std::array<Vec2, 5>{{{.15f, .15f}, {.13f, .24f}, {.075f, .26f}, {.065f, 4}, {.035f, 9}}}, alloy, 20);
        f.turned(std::array<Vec2, 5>{{{.03f, 9}, {.09f, 9.06f}, {.1f, 9.12f}, {.07f, 9.19f}, {.01f, 9.22f}}}, yellow, 20);
        f.rod({.07f, 0, 1.3f}, {.045f, 0, 8.9f}, .004f, white, 6);
        // Thirteen stripes and a canton, rippling downwind.
        float limp = .22f + .2f * env.moisture;
        auto cloth = patch(38, 26, white, flagpole, [&](float u, float v, SurfaceAttrs& a) {
            float x = 2.4f * u, wave = .13f * std::sin(5.2f * u - 1.1f * v + 1) * smoothstep(0, .4f, u);
            a.color_jitter = .2f * gradient_noise({x * 3, v * 4, 1});
            return Vec3{.06f + x * .97f, wave + .05f * u * std::sin(9 * u + 3 * v), 8.75f - 1.27f * (1 - v) - limp * x * u * .5f};
        });
        cloth.face_materials.resize(cloth.triangle_count());
        for (int j = 0; j < 26; ++j)
            for (int i = 0; i < 38; ++i) {
                bool canton = i < 15 && j >= 12;
                M c = canton ? navy : (j / 2) % 2 ? white : scarlet;
                cloth.face_materials[2 * (j * 38 + i)] = cloth.face_materials[2 * (j * 38 + i) + 1] = c;
            }
        cloth.double_sided = true;
        append_mesh(f.m, cloth, f.xf * Mat4::rotation_z(.35f));
        auto stars = f.local(Mat4::rotation_z(.35f));
        for (int j = 0; j < 9; ++j)
            for (int i = 0; i < (j % 2 ? 5 : 6); ++i) {
                float u = (.06f + .067f * (i * 2 + j % 2) * .5f), v = .52f + .05f * j;
                float x = 2.4f * u, wave = .13f * std::sin(5.2f * u - 1.1f * v + 1) * smoothstep(0, .4f, u);
                Vec3 q{.06f + x * .97f, wave + .05f * u * std::sin(9 * u + 3 * v), 8.75f - 1.27f * (1 - v) - limp * x * u * .5f};
                stars.box(q, {.034f, .012f, .034f}, white);
            }
    }

    void site() {
        Rect lot{{-14.2f, -11.4f}, {14.2f, 17.6f}};
        grade(lot, 5);
        auto f = group("Apparatus apron and walks", paving);
        Rect apron{{west - .4f, front}, {party + .3f, 16.6f}}, rearPad{{west - .4f, -11}, {-2.4f, back}};
        // Tyres darken two lanes from each door, with drips where engines idle.
        auto lanes = [=, this](Vec3 p) {
            float soil = .1f * smoothstep(.05f, .5f, gradient_noise(phase + p * .8f));
            for (float s : {-1.f, 1.f}) {
                float x = std::abs(p.x - (west + party) / 2 - s * bayX);
                float track = std::exp(-std::pow((x - .98f) / .22f, 2.f));
                float drip = std::exp(-std::pow(x / .35f, 2.f)) * smoothstep(.0f, .3f, gradient_noise(phase + p * 2.3f));
                soil += (.42f * track + .6f * drip) * (.7f + .5f * gradient_noise(phase + p * Vec3{1.5f, .3f, 1}));
            }
            return saturate(soil);
        };
        pavement("Apparatus apron", apron, .05f, .3f, cast, lanes);
        pavement("Return drive", rearPad, .05f, .3f, cast, lanes);
        float walkX = (party + east) / 2 - .3f;
        Rect walk{{walkX - .9f, wingFront}, {walkX + .9f, 16.6f}}, link{{party + .3f, 9.4f}, {walkX - .9f, 10.9f}};
        slabs(f, walk, .055f, .25f, concrete, 1.5f);
        slabs(f, link, .055f, .25f, concrete, 1.5f);
        // Mown edge and rolled kerb at the street end.
        for (int i = 0; i < 12; ++i) f.box({west - .4f + (i + .5f) * 1.09f, 16.72f, -.02f}, {1.08f, .22f, .2f}, concrete, .03f, .25f * ((i % 3) - 1));
        // Trench drain across both doors.
        f.box({(west + party) / 2, front + .42f, .035f}, {11.6f, .28f, .05f}, dark);
        for (int i = 0; i < 194; ++i) f.box({west + .6f + i * .06f, front + .42f, .054f}, {.028f, .26f, .014f}, zinc);
        for (float s : {-1.f, 1.f}) f.box({(west + party) / 2, front + .42f + s * .14f, .054f}, {11.64f, .025f, .016f}, zinc);
        // Lane lines and the keep-clear box in worn paint.
        float mid = (west + party) / 2;
        auto line = [&](Vec2 a, Vec2 b, float w, M id) {
            float l = length(b - a);
            int n = int(l / .11f);
            Vec2 d = (b - a) * (1.f / l);
            for (int i = 0; i < n; ++i) {
                Rng rng(seed.child("paint", uint64_t((a.x + 40) * 64) * 4096 + uint64_t((a.y + 40) * 64)).child(i));
                bool lost = rng.chance(.16f * aged);
                float tint = rng.range(-.9f, .3f), wide = w * rng.range(.88f, 1.03f);
                Vec2 p = a + d * ((i + .5f) * l / n);
                if (!lost) f.as(marking).local(at(p.x, p.y, .052f) * Mat4::rotation_z(std::atan2(d.y, d.x))).box({}, {l / n, wide, .006f}, id, 0, tint);
            }
        };
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f}) {
                float x = mid + s * bayX + t * (doorW / 2 + .1f);
                line({x, front + .8f}, {x, 14.6f}, .11f, yellow);
            }
        line({mid - bayX - doorW / 2 - .1f, 14.6f}, {mid + bayX + doorW / 2 + .1f, 14.6f}, .3f, scarlet);
        // Bollards beside the doors.
        for (float x : {west + .55f, mid, party - .5f}) {
            auto b = f.as(yard).offset(x, front + .95f, 0);
            b.turned(std::array<Vec2, 4>{{{.085f, -.3f}, {.085f, 1.05f}, {.07f, 1.1f}, {.03f, 1.12f}}}, yellow, 20);
            b.turned(std::array<Vec2, 2>{{{.087f, .72f}, {.087f, .82f}}}, white, 20);
        }
        hydrant(f.as(yard).offset(party + 1.1f, 15.3f, 0));
        standard({9.3f, 11.4f, 0});
        services();

        std::vector<Rect> beds{{{6.9f, wingFront}, {east + 1.1f, wingFront + 1.2f}}, {{east, back + .4f}, {east + 1.1f, wingFront}}};
        size_t box = shoots("boxwood_leaf", seasonal({.034f, .062f, .02f}, {.045f, .055f, .026f}), .05f, 22, .13f);
        for (auto& r : beds) bed(f, r);
        for (int i = 0; i < 13; ++i) {
            Rng rng(seed.child("shrub", i));
            float r = rng.range(.36f, .47f), h = rng.range(.62f, .82f), jog = rng.range(-.08f, .08f);
            Vec3 p = i < 4 ? Vec3{7.5f + i * 1.05f, wingFront + .62f + jog, .02f} : Vec3{east + .56f + jog, 5.2f - (i - 4) * 1.42f, .02f};
            shrub(seed.child("boxwood", i), box, p, {r, r, h}, int(150 * (1 - .8f * env.burn_severity)));
        }
        std::vector<Rect> clearings{{{west, back}, {east, front}}, apron, rearPad, walk, link, beds[0], beds[1],
                                    {{8.4f, 10.5f}, {10.2f, 12.3f}}, {{4.4f, -10.6f}, {8.4f, back}}};
        lawn(lot, 13, clearings);
    }
    void hydrant(Frame f) const {
        f.turned(std::array<Vec2, 8>{{{.16f, -.1f}, {.16f, .05f}, {.11f, .07f}, {.11f, .52f}, {.15f, .54f}, {.15f, .58f}, {.1f, .7f}, {.03f, .78f}}}, red, 24);
        f.rod({0, 0, .76f}, {0, 0, .83f}, .028f, red, 5);
        for (float s : {-1.f, 1.f}) f.rod({0, 0, .42f}, {s * .19f, 0, .42f}, .052f, alloy, 16);
        f.rod({0, 0, .4f}, {0, .2f, .4f}, .075f, alloy, 16);
    }
    void services() {
        auto f = group("Standby generator and meters", yard);
        f.as(paving).box({6.4f, -9.4f, -.02f}, {3.4f, 1.9f, .28f}, cast, .02f);
        f.box({6.4f, -9.4f, .95f}, {2.7f, 1.15f, 1.6f}, cabinet, .02f);
        f.box({6.4f, -9.4f, 1.79f}, {2.8f, 1.25f, .08f}, cabinet, .015f, -.2f);
        for (float s : {-1.f, 1.f})
            for (int k = -1; k <= 1; ++k)
                for (int i = 0; i < 12; ++i)
                    f.offset(6.4f + k * .85f, -9.4f + s * .585f, .5f + i * .075f).local(Mat4::rotation_x(s * -.5f)).box({}, {.7f, .05f, .008f}, dark);
        f.rod({7.3f, -9.4f, 1.8f}, {7.3f, -9.4f, 2.25f}, .06f, zinc, 16);
        // Gas meter set and electrical cabinet on the rear wall.
        auto wall = f.local(facing(4.9f, back, 2));
        wall.box({-3.4f, .14f, 1.35f}, {.7f, .28f, 1.2f}, cabinet, .015f);
        wall.box({-4.2f, .1f, 1.4f}, {.36f, .2f, .5f}, zinc, .01f);
        wall.rod({-3.4f, .12f, 1.9f}, {-3.4f, .12f, 3.4f}, .045f, zinc);
        wall.offset(1.55f, .32f, .85f).turned(std::array<Vec2, 3>{{{.14f, 0}, {.17f, .12f}, {.12f, .3f}}}, cabinet, 20);
        wall.rod({1.35f, .32f, -.1f}, {1.35f, .32f, .95f}, .03f, zinc);
        wall.rod({1.75f, .32f, .95f}, {1.75f, .32f, 1.4f}, .03f, zinc);
        wall.rod({1.75f, .32f, 1.4f}, {1.75f, -.1f, 1.4f}, .03f, zinc);
    }

    void build() {
        auto f = group("Footings", footing);
        f.box({(west + party) / 2, 0, -.36f}, {party - west + .06f, front - back + .06f, .9f}, concrete);
        f.box({(party + east) / 2, (back + wingFront) / 2, -.36f}, {east - party + .06f, wingFront - back + .06f, .9f}, concrete);
        f.box({towerX, towerY, -.36f}, {2 * towerHalf + .08f, 2 * towerHalf + .08f, .9f}, concrete);
        hall();
        wing();
        hoseTower();
        rooftop();
        site();
        complete(3.4f, 30, 620000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "suburban_fire_station";
    out.category = "building.civic";
    Station(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("suburban_fire_station", "building.civic",
                    "Two-bay municipal fire station with glazed apparatus doors, hose tower, crew quarters and concrete apron",
                    generate)
