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

    // Street tree: tapered leader, scaffold limbs and shoots over the crown shell.
    void tree(Seed key, size_t shoot, Vec3 base, float height, float spread, float held) {
        M bark = mat_id(B::PonderosaBarkFissure);
        auto wood = group("Tree limbs", shrubs, Mat4::translation(base));
        auto& twig = out.curves.emplace_back();
        twig.type = CurveSet::CurveType::RoundBSpline;
        twig.material = bark;
        twig.part = shrubs;
        float girth = height * .016f;
        wood.turned(std::array<Vec2, 5>{{{girth * 1.7f, -.2f}, {girth * 1.15f, .15f}, {girth, height * .3f},
                                        {girth * .55f, height * .62f}, {.012f, height * .93f}}}, bark, 14);
        int limbs = 15;
        for (int i = 0; i < limbs; ++i) {
            Rng rng(key.child("limb", i));
            float t = (i + .5f) / limbs, z = height * lerpf(.28f, .86f, t), yaw = i * 2.39996f + rng.range(-.3f, .3f);
            float reach = spread * std::sqrt(std::max(.12f, 1 - std::pow(std::abs(2 * t - .75f), 2.f))) * rng.range(.8f, 1.1f);
            float lift = rng.range(.35f, .75f) * reach;
            Vec3 a = base + Z * z, dir = around(yaw), bend = around(yaw + kHalfPi) * (reach * rng.range(-.15f, .15f));
            auto limb = [&](float s) { return a + dir * (reach * s) + Z * (lift * std::sqrt(s)) + bend * (s * s); };
            float r = girth * lerpf(.5f, .2f, t);
            twig.add_strand({a, limb(.3f), limb(.65f), limb(1)}, {r, r * .7f, r * .4f, .005f});
            for (int j = 0; j < 7; ++j) {
                Rng side(key.child("branch", i * 16 + j));
                float s = side.range(.3f, 1), l = reach * side.range(.25f, .5f), turn = yaw + side.range(-1.4f, 1.4f);
                float up = side.range(-.1f, .6f);
                Vec3 root = limb(s), tip = root + around(turn) * l + Z * (up * l);
                twig.add_strand({root, lerp(root, tip, .5f) + Z * (.07f * l), tip}, {r * .3f, r * .2f, .003f});
                for (int k = 0; k < int(26 * held); ++k) {
                    Rng leaf(key.child("shoot", (i * 16 + j) * 64 + k));
                    float along = leaf.range(.15f, 1.1f), yawing = leaf.range(0, kTwoPi), size = leaf.range(.75f, 1.3f);
                    Vec3 d = leaf.unit_sphere(), p = lerp(root, tip, along) + d * (leaf.range(.05f, .34f) * l);
                    Basis f = Basis::from_normal(normalize(d + Z * .6f));
                    InstanceState st;
                    st.tint_scale = Vec3(leaf.range(.75f, 1.2f));
                    out.instances[shoot + k % 3].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) *
                                                         Mat4::rotation_z(yawing) * Mat4::scale(size), st);
                }
            }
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

// Single-loaded classroom wing, 34 x 13 m. The lobby stands at the west end
// and three classrooms face +Y under roof monitors.
struct School : Kit {
    using Kit::Kit;
    static constexpr float west = -17, east = 17, split = -7.4f, back = -6.5f, front = 6.5f, slab = .15f;
    static constexpr float deckZ = 3.85f, top = 4.45f, lobbyDeck = 4.85f, lobbyTop = 5.45f;
    static constexpr float sill = .95f, glazed = 1.95f, module = (east - split) / 3, ribbon = 6.7f;

    PartId canopy = out.register_part("Covered walk", "building.canopy");
    PartId monitor = out.register_part("Clerestory monitors", "building.skylight");
    PartId sign = out.register_part("Raised lettering", "building.sign");
    PartId furniture = out.register_part("Site furniture", "street.furniture");
    PartId marking = out.register_part("Pavement markings", "ground.marking");
    PartId lane = out.register_part("Drop-off lane", "ground.asphalt");

    M tan = finish(B::WeatheredRedBrick, "warm_tan_brick", tone("brick", {.36f, .235f, .135f}), .43f, .85f);
    M umber = finish(B::WeatheredRedBrick, "umber_base_brick", {.15f, .078f, .046f}, .22f, .84f);
    M mortar = finish(B::LimeMortar, "buff_mortar", {.31f, .265f, .205f}, .35f, .92f);
    M stone = finish(B::LimeMortar, "cast_stone", {.44f, .4f, .33f}, .45f, .82f);
    M alloy = finish(B::GalvanizedSteel, "clear_anodized", {.42f, .425f, .42f}, .42f, .4f);
    M panel = finish(B::DarkInterior, "enamel_spandrel", tone("accent", {.035f, .115f, .175f}), .3f, .42f);
    M steel = finish(B::DarkInterior, "canopy_enamel", tone("accent", {.035f, .115f, .175f}), .3f, .42f);
    M white = finish(B::DarkInterior, "white_enamel", {.58f, .575f, .54f}, .6f, .55f);
    M ply = finish(B::DarkInterior, "tpo_membrane", {.52f, .52f, .5f}, .54f, .64f);
    M asphalt = mat_id(B::AsphaltWeathered);
    M yellow = finish(B::DarkInterior, "traffic_yellow", {.56f, .33f, .025f}, .56f, .7f);
    M glass = tinted("low_e_glass", {.56f, .66f, .63f}, .32f, 1.6f);
    M plaster = finish(B::DarkInterior, "classroom_wall", {.5f, .46f, .36f}, .55f, .9f);
    M lino = finish(B::DarkInterior, "classroom_floor", {.23f, .19f, .13f}, .3f, .5f);
    M beech = finish(B::WeatheredTimber, "desk_laminate", {.4f, .27f, .14f}, .5f, .5f);
    std::array<M, 4> paper{finish(B::DarkInterior, "craft_red", {.42f, .05f, .035f}, .5f, .9f),
                           finish(B::DarkInterior, "craft_yellow", {.6f, .4f, .04f}, .6f, .9f),
                           finish(B::DarkInterior, "craft_green", {.07f, .24f, .07f}, .45f, .9f),
                           finish(B::DarkInterior, "craft_blue", {.04f, .14f, .38f}, .4f, .9f)};

    Units brick = units("Tan face brick", {.194f, .09f, .057f}, .01f, tan, .002f);
    Units plinth = units("Umber face brick", {.194f, .09f, .057f}, .01f, umber, .002f);

    void masonry(Frame f, const char* tag, Wall w) {
        Seed key = seed.child(tag);
        // Stop short of the ends, where the return wall's facing covers the corner.
        Wall core = w;
        core.lo += .09f;
        core.hi -= .09f;
        backing(f.as(walls), core, -.3f, -.0885f, mortar, .067f);
        float z = w.z0;
        if (z < .5f) {
            lay(f, key.child("plinth"), {w.lo, w.hi, z, z + .67f, w.holes}, plinth, .012f, .2f);
            z += .67f;
        }
        lay(f, key.child("field"), {w.lo, w.hi, z, w.z1, w.holes}, brick, 0, .17f);
        // Two proud umber courses tie the window heads together.
        if (w.z0 < .5f)
            lay(f, key.child("band"), {w.lo, w.hi, 3.2f, 3.334f, w.holes}, plinth, .014f, .2f);
    }
    void sillBlock(Frame f, float u, float w, float z) const {
        f.as(trim).mould({{.065f, z - .1f}, {.065f, z - .035f}, {-.15f, z + .012f}, {-.15f, z - .1f}}, u - w / 2 - .03f, u + w / 2 + .03f, 0, stone);
    }

    // Continuous aluminium ribbon: enamel panels low, hoppers over them, fixed lights above.
    void classroomWindow(Frame a, Seed key, float w, float h) {
        auto f = a.as(trim).offset(0, -.1f, 0);
        int n = int(std::round(w / 1.12f));
        float pitch = (w - .06f) / n;
        for (int i = 0; i <= n; ++i) f.box({(i - .5f * n) * pitch, i % 2 ? 0 : .012f, h / 2}, {.06f, .13f, h}, alloy, .004f);
        for (float z : {.03f, .46f, .92f, h - .03f}) f.box({0, -.004f, z}, {w, .11f, .06f}, alloy, .004f);
        for (int i = 0; i < n; ++i) {
            Rng rng(key.child("light", i));
            float lean = rng.range(-.004f, .004f), drop = rng.range(.15f, .75f), tint = rng.range(-.25f, .25f);
            bool blind = rng.chance(.45f), ajar = rng.chance(.15f);
            auto bay = f.offset((i + .5f - .5f * n) * pitch, 0, 0);
            bay.box({0, -.005f, .245f}, {pitch - .06f, .03f, .38f}, panel, .003f, tint);
            // Hopper sash, some tilted in for air.
            auto hopper = bay.offset(0, .005f, .5f).local(Mat4::rotation_x(ajar ? .28f : lean));
            for (float s : {-1.f, 1.f}) {
                hopper.box({s * (pitch / 2 - .05f), 0, .19f}, {.036f, .05f, .38f}, alloy, .003f);
                hopper.box({0, 0, .19f + s * .175f}, {pitch - .13f, .05f, .036f}, alloy, .003f);
            }
            hopper.as(panes).pane(pitch - .12f, .37f, glass);
            bay.as(panes).offset(0, 0, .94f).local(Mat4::rotation_x(lean)).pane(pitch - .05f, h - .98f, glass);
            if (blind)
                for (float z = h - .07f; z > .95f + (h - 1) * (1 - drop); z -= .052f)
                    bay.as(inside).offset(0, -.13f, z).local(Mat4::rotation_x(.7f)).box({}, {pitch - .08f, .046f, .003f}, shade, 0, tint);
            // Children's paper cut-outs taped to the lower lights.
            for (int k = 0; k < 3; ++k) {
                Rng art(key.child("art", i * 8 + k));
                if (!art.chance(.34f)) continue;
                float x = art.range(-.36f, .36f), z = art.range(1.08f, 1.45f), spin = art.range(-.4f, .4f), s = art.range(.1f, .19f);
                int hue = art.range_int(0, 3);
                bay.as(inside).offset(x, -.02f, z).local(Mat4::rotation_y(spin)).box({}, {s, .002f, s * 1.2f}, paper[hue]);
            }
        }
    }

    void exitDoor(Frame a, bool glazedLeaf) const {
        auto f = a.as(doors).offset(0, -.1f, 0);
        for (float s : {-1.f, 1.f}) f.box({s * .5f, 0, 1.1f}, {.06f, .15f, 2.2f}, alloy, .004f);
        f.box({0, 0, 2.17f}, {1.06f, .15f, .06f}, alloy, .004f);
        if (glazedLeaf) {
            for (float s : {-1.f, 1.f}) f.box({s * .42f, 0, 1.07f}, {.1f, .05f, 2.12f}, steel, .004f);
            f.box({0, 0, .17f}, {.76f, .05f, .3f}, steel, .004f);
            f.box({0, 0, 2.07f}, {.76f, .05f, .12f}, steel, .004f);
            f.as(panes).offset(0, 0, .3f).pane(.76f, 1.74f, clear);
        } else {
            f.box({0, -.01f, 1.07f}, {.93f, .05f, 2.13f}, steel, .004f);
            f.as(panes).offset(.24f, .018f, 1.3f).pane(.14f, .6f, clear);
        }
        f.rod({-.38f, .06f, .9f}, {-.38f, .06f, 1.3f}, .013f, alloy);
        for (float z : {.92f, 1.28f}) f.rod({-.38f, 0, z}, {-.38f, .06f, z}, .009f, alloy);
        a.as(paving).box({0, .7f, -.09f}, {1.6f, 1.4f, .2f}, cast, .01f);
    }

    void classrooms() {
        float mid = (split + east) / 2, half = (east - split) / 2;
        Seed key = seed.child("classrooms");
        for (int face = 0; face < 2; ++face) {
            bool rear = face;
            auto f = group(rear ? "Classroom rear elevation" : "Classroom front elevation", walls, facing(mid, rear ? back : front, rear ? 2.f : 0.f));
            std::vector<Opening> open;
            for (int i = 0; i < 3; ++i) {
                float u = (i - 1) * module;
                if (rear) {
                    open.push_back({u + 1, 4.5f, sill, glazed, 0, .0f});
                    open.push_back({u - 3, 1.06f, slab, 2.2f, 0, 0});
                } else
                    open.push_back({u, ribbon, sill, glazed, 0, 0});
            }
            masonry(f, rear ? "class rear" : "class front", {-half, half, slab, top, open});
            for (size_t i = 0; i < open.size(); ++i) {
                auto& o = open[i];
                auto a = f.offset(o.u, 0, o.z);
                if (o.w < 2)
                    exitDoor(a, false);
                else {
                    classroomWindow(a, key.child("ribbon", face * 8 + i), o.w, o.h);
                    sillBlock(f, o.u, o.w, o.z);
                }
                soldiers(f, key.child("head", face * 8 + i), o.u - o.w / 2, o.u + o.w / 2, o.z + o.h, brick, .006f);
            }
            // Shallow piers carry the classroom rhythm to the coping.
            if (!rear)
                for (int i = 0; i <= 3; ++i) {
                    float u = clampf((i - 1.5f) * module, -half + .3f, half - .3f);
                    lay(f, key.child("pier", i), {u - .3f, u + .3f, slab, top - .3f, {}}, plinth, .1f, .18f);
                    f.as(trim).mould({{.13f, top - .3f}, {.13f, top - .24f}, {0, top - .16f}, {0, top - .3f}}, u - .33f, u + .33f, 0, stone);
                }
            coping(f, -half, half, deckZ, top, ply, alloy);
            for (int i = 0; rear && i < 4; ++i) leader(f.offset(clampf((i - 1.5f) * module, -half + .4f, half - .4f), 0, 0), deckZ);
        }
        auto end = group("East gable end", walls, facing(east, 0, -1));
        std::vector<Opening> open{{-4.1f, 1.06f, slab, 2.2f, 0, 0}};
        masonry(end, "east", {back + .102f, front - .102f, slab, top, open});
        exitDoor(end.offset(-4.1f, 0, slab), false);
        soldiers(end, key.child("exit"), -4.63f, -3.57f, 2.35f, brick, .006f);
        coping(end, back, front, deckZ, top, ply, alloy);
        // Glazed tile mural in the accent colours.
        for (int j = 0; j < 7; ++j)
            for (int i = 0; i < 14; ++i) {
                Rng rng(key.child("mural", j * 16 + i));
                float x = .2f + i * .3f, wave = 1.5f + 1.1f * std::sin(i * .45f) + .35f * j;
                int hue = int(wave * 1.4f) % 4;
                float tint = rng.range(-.5f, .4f);
                end.as(sign).box({x, .012f, 1.05f + j * .3f}, {.285f, .024f, .285f}, paper[hue], .004f, tint);
            }
        deck({{split + .02f, back + .3f}, {east - .3f, front - .3f}}, deckZ, ply, "Classroom roof");

        auto room = group("Classroom interiors", inside);
        room.box({mid, 0, slab / 2 - .2f}, {2 * half - .5f, 12.5f, .4f + slab}, lino);
        room.box({mid, 0, 3.05f}, {2 * half - .5f, 12.4f, .05f}, white);
        room.box({mid, -1.2f, 1.6f}, {2 * half - .6f, .12f, 2.9f}, plaster);
        Prototype set;
        set.name = "Pupil desk and chair";
        Frame d{set.meshes.emplace_back(), inside};
        d.box({0, 0, .64f}, {.62f, .46f, .03f}, beech, .008f);
        d.box({0, .02f, .57f}, {.54f, .36f, .09f}, zinc, .008f);
        for (float s : {-1.f, 1.f}) {
            for (float t : {-1.f, 1.f}) d.rod({s * .27f, t * .19f, 0}, {s * .25f, t * .17f, .6f}, .013f, alloy, 8);
            d.rod({s * .17f, -.55f, 0}, {s * .15f, -.5f, .74f}, .011f, alloy, 8);
        }
        d.box({0, -.4f, .38f}, {.38f, .36f, .025f}, panel, .01f);
        d.box({0, -.56f, .66f}, {.38f, .025f, .2f}, panel, .01f);
        size_t desks = repeat(std::move(set));
        for (int i = 0; i < 3; ++i) {
            float c = mid + (i - 1) * module;
            if (i) room.box({c - module / 2, 0, 1.6f}, {.14f, 12.3f, 2.9f}, plaster);
            room.box({c - 1, -1.1f, 1.55f}, {3.6f, .04f, 1.25f}, white, .01f);
            room.box({c + 2.5f, -1.08f, 1.6f}, {1.6f, .05f, 1.2f}, paper[(i * 2 + 1) % 4], .01f, -.3f);
            room.box({c - module / 2 + .4f, 3.4f, .55f}, {.42f, 4.4f, .85f}, beech, .01f);
            for (int k = 0; k < 9; ++k) room.box({c - module / 2 + .42f, 1.5f + k * .47f, 1.1f}, {.3f, .34f, .24f}, paper[(k * 3 + i) % 4], .02f);
            for (int k = 0; k < 6; ++k) room.box({c - 2.5f + (k % 3) * 2.5f, 1.2f + (k / 3) * 2.8f, 3.01f}, {1.2f, .3f, .04f}, white, 0, .6f);
            for (int j = 0; j < 4; ++j)
                for (int k = 0; k < 5; ++k) {
                    Rng rng(key.child("desk", i * 32 + j * 5 + k));
                    float x = c - 2.2f + k * 1.15f + rng.range(-.08f, .08f), y = .9f + j * 1.25f + rng.range(-.07f, .07f);
                    out.instances[desks].add(at(x, y, slab) * Mat4::rotation_z(kPi + rng.range(-.12f, .12f)));
                }
        }
    }

    void leader(Frame f, float eave) const {
        f.as(roof).box({0, .1f, eave - .04f}, {.3f, .2f, .24f}, alloy, .012f);
        f.as(roof).box({0, .07f, eave / 2 + .04f}, {.1f, .08f, eave - .36f}, alloy, .008f);
        for (float z = .7f; z < eave - .4f; z += 1.5f) f.as(roof).box({0, .055f, z}, {.16f, .085f, .035f}, alloy, .004f);
        f.as(paving).box({0, .42f, .015f}, {.3f, .66f, .1f}, cast, .02f);
    }

    void lobby() {
        float mid = (west + split) / 2, half = (split - west) / 2;
        Seed key = seed.child("lobby");
        auto f = group("Lobby front elevation", walls, facing(mid, front, 0));
        std::vector<Opening> open{{.4f, 5.2f, slab, 2.8f, 0, 0}};
        masonry(f, "lobby front", {-half, half, slab, lobbyTop, open});
        auto g = f.offset(.4f, -.12f, slab).as(doors);
        for (int i = 0; i <= 5; ++i) g.box({(i - 2.5f) * 1.03f, 0, 1.4f}, {.065f, .14f, 2.8f}, alloy, .004f);
        for (float z : {2.24f, 2.77f}) g.box({0, 0, z}, {5.2f, .14f, .065f}, alloy, .004f);
        for (int i = 0; i < 5; ++i) {
            auto bay = g.offset((i - 2) * 1.03f, 0, 0);
            bay.as(panes).offset(0, 0, 2.27f).pane(.97f, .47f, glass);
            bool leaf = i > 0 && i < 4;
            if (!leaf) {
                bay.box({0, 0, .12f}, {.97f, .13f, .22f}, alloy, .004f);
                bay.as(panes).offset(0, 0, .22f).pane(.97f, 2, glass);
                continue;
            }
            for (float s : {-1.f, 1.f}) bay.box({s * .44f, .01f, 1.1f}, {.08f, .05f, 2.18f}, steel, .004f);
            for (float z : {.12f, 2.15f}) bay.box({0, .01f, z}, {.8f, .05f, z < 1 ? .22f : .09f}, steel, .004f);
            bay.as(panes).offset(0, .01f, .2f).pane(.82f, 1.92f, clear);
            bay.rod({.34f, .07f, .85f}, {.34f, .07f, 1.35f}, .014f, alloy);
            bay.box({0, -.05f, 1.02f}, {.76f, .04f, .06f}, alloy, .008f);
        }
        soldiers(f, key.child("head"), -2.2f, 3, slab + 2.8f, brick, .006f);
        lettering(f.as(sign).offset(0, .006f, 4.08f), "ELEMENTARY", .5f, .06f, white);
        coping(f, -half, half, lobbyDeck, lobbyTop, ply, alloy);

        auto side = group("Lobby west elevation", walls, facing(west, 0, 1));
        std::vector<Opening> slots;
        for (int i = 0; i < 4; ++i) slots.push_back({-3.9f + i * 2.6f, 1.1f, sill, 2.3f, 0, 0});
        masonry(side, "lobby west", {back + .102f, front - .102f, slab, lobbyTop, slots});
        for (int i = 0; i < 4; ++i) {
            window(side.offset(slots[i].u, 0, sill), key.child("office", i), 1.1f, 2.3f, 1, {.32f}, alloy, glass, .6f);
            sillBlock(side, slots[i].u, 1.1f, sill);
            soldiers(side, key.child("office head", i), slots[i].u - .55f, slots[i].u + .55f, sill + 2.3f, brick, .006f);
        }
        coping(side, back, front, lobbyDeck, lobbyTop, ply, alloy);

        auto rear = group("Lobby rear elevation", walls, facing(mid, back, 2));
        std::vector<Opening> service{{-1.8f, 1.06f, slab, 2.2f, 0, 0}, {1.7f, 2.4f, 1.6f, 1.2f, 0, 0}};
        masonry(rear, "lobby rear", {-half, half, slab, lobbyTop, service});
        exitDoor(rear.offset(-1.8f, 0, slab), false);
        window(rear.offset(1.7f, 0, 1.6f), key.child("staff"), 2.4f, 1.2f, 2, {}, alloy, glass, .5f);
        sillBlock(rear, 1.7f, 2.4f, 1.6f);
        for (auto& o : service) soldiers(rear, key.child("service", int(o.u * 9 + 90)), o.u - o.w / 2, o.u + o.w / 2, o.z + o.h, brick, .006f);
        coping(rear, -half, half, lobbyDeck, lobbyTop, ply, alloy);
        leader(rear.offset(half - .5f, 0, 0), lobbyDeck);

        auto step = group("Lobby return above classrooms", walls, facing(split, 0, -1));
        masonry(step, "return", {back + .102f, front - .102f, deckZ - .2f, lobbyTop, {}});
        coping(step, back, front, lobbyDeck, lobbyTop, ply, alloy);
        deck({{west + .3f, back + .3f}, {split - .3f, front - .3f}}, lobbyDeck, ply, "Lobby roof");

        auto room = group("Lobby interior", inside);
        room.box({mid, 0, slab / 2 - .2f}, {2 * half - .5f, 12.5f, .4f + slab}, lino, 0, -.2f);
        room.box({mid, 0, 3.6f}, {2 * half - .5f, 12.4f, .05f}, white);
        room.box({mid, .5f, 1.9f}, {2 * half - .6f, .12f, 3.4f}, plaster);
        room.box({mid + 1, 3.2f, .7f}, {3, .7f, 1.1f}, beech, .02f);
        room.box({mid - 1.6f, .6f, 1.9f}, {3.4f, .06f, 1.4f}, paper[3], .01f);
        for (int i = 0; i < 8; ++i) room.box({mid - 2.9f + i * .4f, .64f, 1.9f + .3f * (i % 2)}, {.28f, .02f, .36f}, i % 2 ? white : paper[i % 3]);
    }

    // Folded-plate monitors bring sky light onto the inner wall of each classroom.
    void monitors() {
        for (int i = 0; i < 3; ++i) {
            float c = (split + east) / 2 + (i - 1) * module;
            auto f = group("Clerestory monitor", monitor, at(c, 1.7f, deckZ));
            constexpr float w = 5.4f, d = 2.1f, low = .55f, high = 1.5f;
            f.box({0, 0, .1f}, {w + .16f, d + .16f, .28f}, curb, .012f);
            // Side cheeks follow the roof pitch.
            for (float s : {-1.f, 1.f}) {
                auto cheek = f.local(at(s * w / 2, 0, 0) * Mat4::rotation_z(-kHalfPi));
                cheek.extrude({{-d / 2, .2f}, {d / 2, .2f}, {d / 2, low}, {-d / 2, high}}, -.05f, .05f, cabinet);
            }
            f.box({0, -d / 2 + .03f, (low + .2f) / 2}, {w, .06f, low - .2f}, cabinet, .005f);
            f.box({0, d / 2 - .04f, .3f}, {w, .08f, .22f}, alloy, .005f);
            f.box({0, d / 2 - .04f, high - .05f}, {w, .08f, .1f}, alloy, .005f);
            for (int k = 0; k <= 5; ++k) f.box({(k - 2.5f) * (w - .06f) / 5, d / 2 - .035f, .9f}, {.06f, .09f, 1.1f}, alloy, .004f);
            for (int k = 0; k < 5; ++k) f.as(panes).offset((k - 2) * (w - .06f) / 5, d / 2 - .04f, .4f).pane(w / 5 - .06f, 1.05f, glass);
            f.as(inside).box({0, -.3f, .75f}, {w - .2f, .02f, .8f}, white);
            float over = .32f, slope = (high - low) / d;
            Vec3 a{0, -d / 2 - over, low - over * slope + .05f}, b{0, d / 2 + over, high + over * slope + .05f};
            f.as(roof).bar(a, b, w + .4f, .07f, cabinet);
            for (int k = -6; k <= 6; ++k)
                f.as(roof).bar(a + Vec3{k * .47f, 0, .05f}, b + Vec3{k * .47f, 0, .05f}, .025f, .04f, cabinet, .1f);
        }
    }

    void rooftop() {
        equipment();
        for (int i = 0; i < 3; ++i) {
            float c = (split + east) / 2 + (i - 1) * module;
            out.instances[airHandler].add(at(c + (i - 1) * .2f, -3.1f, deckZ) * Mat4::scale(.9f));
            out.instances[exhaust].add(at(c + 2.9f, 4.7f, deckZ) * Mat4::scale(.8f));
        }
        out.instances[airHandler].add(at(-12.6f, -1.2f, lobbyDeck));
        out.instances[exhaust].add(at(-15, 3.6f, lobbyDeck));
        auto f = group("Roof penetrations", plant);
        for (Vec2 p : {Vec2{-5.6f, -4.9f}, Vec2{3.9f, -5.1f}, Vec2{12.4f, -5}, Vec2{15.8f, 4.9f}}) vent(f.offset(p.x, p.y, deckZ), .5f);
        vent(f.offset(-9.4f, -4.6f, lobbyDeck), .6f);
        for (int i = 0; i < 30; ++i) f.box({-6.6f + .74f * i, -.55f, deckZ + .016f}, {.7f, .7f, .03f}, curb, .008f, -.6f - .02f * (i % 5));
        // Conduit run on strut blocks feeding each unit.
        f.rod({-7, -1.15f, deckZ + .13f}, {15.4f, -1.15f, deckZ + .13f}, .024f, zinc);
        for (int i = 0; i < 12; ++i) f.box({-6.6f + 1.95f * i, -1.15f, deckZ + .05f}, {.12f, .26f, .11f}, dark, .01f);
        f.box({-16, -4.8f, lobbyDeck + .2f}, {1, .95f, .4f}, curb, .012f);
        f.box({-16, -4.8f, lobbyDeck + .43f}, {1.1f, 1.05f, .09f}, zinc, .015f);
    }

    // Steel-framed walk: one leg along the lobby, a second out to the drop-off kerb.
    void coveredWalk(Rect r, bool along) {
        auto f = group("Covered walk", canopy);
        constexpr float soffit = 2.72f;
        Vec2 s = r.hi - r.lo, c = (r.lo + r.hi) * .5f;
        f.box({c.x, c.y, soffit + .1f}, {s.x - .1f, s.y - .1f, .06f}, white, .004f);
        f.as(roof).box({c.x, c.y, soffit + .2f}, {s.x - .12f, s.y - .12f, .1f}, ply, .01f);
        for (float e : {-1.f, 1.f}) {
            f.box({c.x + e * (s.x / 2 - .04f), c.y, soffit + .13f}, {.08f, s.y, .3f}, steel, .008f);
            f.box({c.x, c.y + e * (s.y / 2 - .04f), soffit + .13f}, {s.x - .16f, .08f, .3f}, steel, .008f);
            f.box({c.x + e * (s.x / 2 - .02f), c.y, soffit + .295f}, {.09f, s.y + .02f, .03f}, alloy, .004f);
            f.box({c.x, c.y + e * (s.y / 2 - .02f), soffit + .295f}, {s.x, .09f, .03f}, alloy, .004f);
        }
        float run = along ? s.x : s.y;
        int bays = std::max(1, int(std::round(run / 3.3f)));
        for (int i = 0; i <= bays; ++i) {
            float t = lerpf(-run / 2 + .4f, run / 2 - .4f, float(i) / bays);
            for (float e : {-1.f, 1.f}) {
                // The wall side of the lobby leg hangs from a ledger.
                if (along && e < 0) continue;
                float x = along ? c.x + t : c.x + e * (s.x / 2 - .3f), y = along ? r.hi.y - .3f : c.y + t;
                f.rod({x, y, -.2f}, {x, y, soffit + .05f}, .07f, steel, 24);
                f.box({x, y, .1f}, {.3f, .3f, .02f}, zinc, .004f);
                for (float b : {-1.f, 1.f}) for (float d : {-1.f, 1.f}) f.rod({x + b * .11f, y + d * .11f, .1f}, {x + b * .11f, y + d * .11f, .135f}, .012f, zinc, 6);
                f.box({x, y, soffit + .01f}, {.2f, .2f, .03f}, steel, .004f);
            }
            Vec3 a = along ? Vec3{c.x + t, r.lo.y, soffit + .05f} : Vec3{r.lo.x + .1f, c.y + t, soffit + .05f};
            Vec3 b = along ? Vec3{c.x + t, r.hi.y - .1f, soffit + .05f} : Vec3{r.hi.x - .1f, c.y + t, soffit + .05f};
            f.bar(a, b, .09f, .1f, steel);
            if (i == bays) continue;
            float half = run / bays / 2;
            Vec3 lamp = along ? Vec3{c.x + t + half, c.y, soffit + .06f} : Vec3{c.x, c.y + t + half, soffit + .06f};
            f.box(lamp, along ? Vec3{1.1f, .14f, .05f} : Vec3{.14f, 1.1f, .05f}, white, .01f, .7f);
        }
    }

    void site() {
        Rect yard{{west - 2.6f, back - 3.4f}, {east + 2.8f, 14.8f}};
        grade({yard.lo, {yard.hi.x, 19}}, 5);
        float spur = (west + split) / 2 + .4f;
        Rect porch{{west - .3f, front}, {split + .6f, 9.6f}}, leg{{spur - 1.6f, 9.6f}, {spur + 1.6f, 14.6f}};
        Rect kerb{{west - 2.6f, 14.6f}, {east + 2.8f, 16.4f}}, bus{{west - 2.6f, 16.6f}, {east + 2.8f, 20.6f}};
        Rect path{{split + .6f, 8}, {east + 1.6f, 9.6f}};
        auto gum = [=, this](Vec3 p) {
            float spots = smoothstep(.42f, .6f, gradient_noise(phase + p * 6.5f));
            return saturate(.5f * spots + .3f * smoothstep(0, .5f, gradient_noise(phase + p * .6f)));
        };
        pavement("Entry walk", porch, .15f, .35f, cast, gum);
        pavement("Covered leg", leg, .15f, .35f, cast, gum);
        pavement("Kerbside walk", kerb, .15f, .35f, cast, gum);
        pavement("Garden path", path, .06f, .25f, concrete, gum);
        pavement("Bus lane", bus, .035f, .3f, asphalt, [=, this](Vec3 p) {
            float track = std::exp(-std::pow((std::abs(p.y - 18.6f) - .95f) / .3f, 2.f));
            float oil = std::exp(-std::pow((p.y - 18.6f) / .4f, 2.f)) * smoothstep(0, .35f, gradient_noise(phase + p * 1.7f));
            return saturate(.35f * track + .8f * oil + .5f * std::exp(-3 * (p.y - 16.6f)));
        });
        auto f = group("Kerb and lane markings", marking);
        int stones = int((bus.hi.x - bus.lo.x) / 1.8f);
        for (int i = 0; i < stones; ++i) {
            float x = bus.lo.x + (i + .5f) * (bus.hi.x - bus.lo.x) / stones, tint = .5f * (value_noise({i * 1.3f, 2, 2}) - .5f);
            bool loading = std::abs(x - spur) < 6;
            f.as(paving).box({x, 16.5f, 0}, {1.79f, .2f, .32f}, concrete, .02f, tint);
            if (loading) f.box({x, 16.5f, .158f}, {1.77f, .19f, .012f}, yellow, .004f, tint - .2f);
        }
        for (int i = 0; i < 9; ++i) f.box({bus.lo.x + 2 + i * 4.2f, 20.3f, .039f}, {2.2f, .1f, .006f}, white, 0, -.6f - .3f * (i % 2));
        // Stretched along the direction of travel for the driver's shallow view.
        lettering(f.local(Mat4::from_basis(Y, Z, {2.1f, 0, 0}, {spur - .9f, 18.6f, .036f})), "BUS", .95f, .006f, white);

        coveredWalk({{west + .2f, front}, {split + .2f, 9.4f}}, true);
        coveredWalk({{spur - 1.5f, 9.42f}, {spur + 1.5f, 14.4f}}, false);
        furnishings(spur);

        std::vector<Rect> beds;
        for (int i = 0; i < 3; ++i) {
            float c = (split + east) / 2 + (i - 1) * module;
            beds.push_back({{c - 3.4f, front + .02f}, {c + 3.4f, front + 1.1f}});
        }
        size_t holly = shoots("inkberry_leaf", seasonal({.036f, .06f, .024f}, {.045f, .05f, .028f}), .055f, 20, .15f);
        for (size_t i = 0; i < beds.size(); ++i) {
            bed(group("Planting bed", shrubs), beds[i]);
            for (int k = 0; k < 6; ++k) {
                Rng rng(seed.child("holly", i * 8 + k));
                float r = rng.range(.38f, .52f), h = rng.range(.55f, .78f), x = beds[i].lo.x + .6f + k * 1.12f + rng.range(-.12f, .12f);
                shrub(seed.child("inkberry", i * 8 + k), holly, {x, front + .58f, .02f}, {r, r * .9f, h}, int(150 * (1 - .8f * env.burn_severity)));
            }
        }
        float held = smoothstep(.1f, .24f, env.season) * (1 - smoothstep(.8f, .94f, env.season)) * (1 - env.burn_severity) * (1 - .4f * env.wind_damage);
        float turn = smoothstep(.62f, .76f, env.season);
        size_t maple = shoots("maple_leaf", lerp({.045f, .08f, .025f}, {.3f, .1f, .025f}, turn), .11f, 14, .2f);
        tree(seed.child("maple", 0), maple, {13.8f, 12.1f, 0}, 5.4f, 1.7f, held);
        tree(seed.child("maple", 1), maple, {-1.2f, 12.3f, 0}, 4.7f, 1.4f, held);
        std::vector<Rect> clearings{{{west, back}, {east, front}}, porch, leg, path, kerb, beds[0], beds[1], beds[2]};
        lawn(yard, 11, clearings);
    }

    void furnishings(float spur) {
        auto f = group("Cycle racks and benches", furniture);
        for (int i = 0; i < 5; ++i) {
            auto hoop = f.offset(split + 2.1f + i * .8f, 10.4f, 0);
            hoopRim(hoop);
        }
        for (float x : {west + 1.2f, split - .9f}) {
            auto b = f.offset(x, front + .55f, .1f);
            for (int k = 0; k < 4; ++k) b.box({0, -.16f + k * .11f, .44f}, {1.5f, .09f, .035f}, beech, .008f, .2f * (k % 2));
            for (float s : {-.6f, .6f}) b.box({s, 0, .21f}, {.05f, .4f, .42f}, steel, .008f);
        }
        auto bin = f.offset(spur + 1.95f, 13.6f, .02f);
        bin.turned(std::array<Vec2, 5>{{{.24f, 0}, {.26f, .05f}, {.28f, .8f}, {.3f, .82f}, {.2f, .92f}}}, steel, 24);
        // School-zone post by the kerb.
        auto post = f.offset(spur - 4.4f, 15.9f, 0);
        post.box({0, 0, 1.2f}, {.05f, .05f, 2.6f}, zinc, .004f);
        post.box({0, .03f, 2.25f}, {.3f, .006f, .46f}, white, .002f);
        lettering(post.as(sign).offset(0, .034f, 2.28f), "BUS", .09f, .004f, paper[0]);
    }
    void hoopRim(Frame f) const {
        std::vector<SweepKnot> path;
        for (Vec3 p : {Vec3{0, -.3f, -.2f}, Vec3{0, -.3f, .6f}, Vec3{0, -.2f, .82f}, Vec3{0, 0, .89f}, Vec3{0, .2f, .82f}, Vec3{0, .3f, .6f}, Vec3{0, .3f, -.2f}})
            path.push_back({p});
        std::vector<Vec2> section;
        for (int i = 0; i < 12; ++i) section.push_back({.025f * std::cos(i * kTwoPi / 12), .025f * std::sin(i * kTwoPi / 12)});
        SweepOptions o;
        o.up = {1, 0, 0};
        o.material = zinc;
        o.part = f.part;
        append_mesh(f.m, geom_ops::sweep_profile(section, path, o), f.xf);
    }

    void build() {
        auto f = group("Footings", footing);
        f.box({0, 0, -.3f}, {east - west + .05f, front - back + .05f, .9f}, concrete);
        lobby();
        classrooms();
        rooftop();
        monitors();
        site();
        complete(2.4f, 38, 760000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "elementary_school_wing";
    out.category = "building.civic";
    School(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("elementary_school_wing", "building.civic",
                    "Single-storey tan brick classroom wing with aluminium ribbon windows, roof monitors and covered walk",
                    generate)
