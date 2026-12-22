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
    static float archTop(const Opening& o, float x, float grow) {
        float r = (o.rise * o.rise + o.w * o.w / 4) / o.w, d = std::abs(x) + r - o.w / 2;
        return o.z + o.h + std::sqrt(std::max(0.f, (r + grow) * (r + grow) - d * d));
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

// Clapboard country church, 11 x 19 m. The tower and vestibule face +Y.
struct Church : Kit {
    using Kit::Kit;
    static constexpr float x = 5.5f, back = -9.5f, front = 6.2f, floorZ = .9f, plate = 5.3f, pitch = 1.4f;
    static constexpr float eaveOut = .42f, verge = .34f, ridge = plate + x * pitch;
    static constexpr float towerHalf = 1.85f, towerY = 7.65f, towerTop = 12.6f, belfryHalf = 1.55f, belfryTop = 16.1f;
    float spireTop = belfryTop + .55f + clampf(params.get_float("spire_height", 8.4f), 5, 14);

    PartId belfry = out.register_part("Belfry and louvres", "building.tower");
    PartId steps = out.register_part("Entry steps", "building.stairs");
    PartId stained = out.register_part("Stained glass", "building.glass");
    PartId sign = out.register_part("Parish sign", "street.sign");
    PartId graves = out.register_part("Headstones", "site.headstone");
    PartId wall = out.register_part("Brick plinth", "building.foundation");

    M paint = siding();
    M trimPaint = finish(B::DarkInterior, "white_trim_enamel", {.6f, .59f, .545f}, .62f, .55f);
    M clay = finish(B::WeatheredRedBrick, "plinth_brick", {.2f, .068f, .042f}, .25f, .85f);
    M mortar = finish(B::LimeMortar, "lime_pointing", {.3f, .262f, .205f}, .33f, .92f);
    M slate = slateStone();
    M lead = finish(B::StandingSeamSteel, "lead_flashing", {.17f, .175f, .18f}, .2f, .6f);
    M oak = finish(B::DarkPaintedWood, "church_door_red", tone("door", {.2f, .02f, .014f}), .3f, .48f);
    M iron = finish(B::DarkInterior, "wrought_iron", {.022f, .021f, .02f}, .03f, .5f);
    M gilt = finish(B::GalvanizedSteel, "gold_leaf", {.68f, .42f, .1f}, .75f, .25f);
    M stone = finish(B::LimeMortar, "bluestone_tread", {.2f, .205f, .2f}, .23f, .84f);
    M marble = finish(B::LimeMortar, "weathered_marble", {.4f, .39f, .355f}, .44f, .85f);
    M grey = finish(B::LimeMortar, "slate_headstone", {.13f, .13f, .128f}, .15f, .8f);
    M louvre = finish(B::DarkInterior, "louvre_green", {.032f, .058f, .044f}, .12f, .55f);
    M pew = finish(B::DarkPaintedWood, "pew_oak", {.17f, .085f, .036f}, .34f, .5f);
    M plaster = finish(B::DarkInterior, "nave_plaster", {.5f, .45f, .34f}, .54f, .9f);
    std::array<M, 5> glassHues{tinted("glass_amber", {.62f, .36f, .06f}, .6f, 1.54f), tinted("glass_ruby", {.4f, .03f, .025f}, .6f, 1.54f),
                               tinted("glass_cobalt", {.03f, .1f, .42f}, .55f, 1.54f), tinted("glass_emerald", {.05f, .3f, .12f}, .55f, 1.54f),
                               tinted("glass_opal", {.58f, .58f, .48f}, .6f, 1.54f)};

    M siding() {
        auto m = out.custom_materials.get(mat_id(B::DarkPaintedWood));
        m.name = "white_clapboard_paint";
        m.reflectance = Spectrum12::from_rgb_and_nir(tone("siding", {.58f, .57f, .525f}), .61f);
        m.micro_detail = D::StuccoTrowel;
        m.bump_scale = 30;
        m.bump_strength = .03f;
        m.roughness = .62f;
        m.weathering_tint = {.17f, .155f, .12f};
        return out.custom_materials.register_material(m);
    }
    M slateStone() {
        auto m = out.custom_materials.get(mat_id(B::SierraGranite));
        m.name = "roofing_slate";
        m.reflectance = Spectrum12::from_rgb_and_nir(tone("roof", {.095f, .102f, .11f}), .118f);
        m.micro_detail = D::LimeMortar;
        m.bump_scale = 60;
        // Riven faces scatter the low sun that a flat dielectric slope would mirror.
        m.roughness = .94f;
        m.ior = 1.32f;
        m.weathering_tint = {.075f, .082f, .055f};
        return out.custom_materials.register_material(m);
    }

    Units brick = units("Plinth brick", {.2f, .09f, .06f}, .01f, clay, .0025f);
    size_t board = clapboard();
    size_t slates = slateSet();

    // One metre of bevelled siding: butt 14 mm, feathered top, tilted by its lap.
    size_t clapboard() {
        size_t first = out.instances.size();
        for (int k = 0; k < 3; ++k) {
            Prototype p;
            p.name = "Clapboard";
            Frame f{p.meshes.emplace_back(), walls};
            f.mould({{.002f, .148f}, {.02f, 0}, {.004f, 0}, {-.002f, .148f}}, -.5f, .5f, 0, paint, .1f * (k - 1));
            for (float s : {-.5f, .5f}) f.face({{s, .004f, 0}, {s, .02f, 0}, {s, .002f, .148f}, {s, -.002f, .148f}}, paint);
            repeat(std::move(p));
        }
        return first;
    }
    void clapboards(Frame f, Seed key, const Wall& w, float exposure = .125f) {
        int rows = int(std::round((w.z1 + w.peak - w.z0) / exposure + 1e-3f));
        float rise = (w.z1 + w.peak - w.z0) / rows;
        for (int j = 0; j < rows; ++j) {
            float z = w.z0 + j * rise;
            for (Vec2 s : w.runs(z + rise / 2, true, rise)) {
                Rng rng(key.child("board", j).child(uint64_t((s.x + 20) * 50)));
                // Butt joints fall at random stud lines.
                for (float a = s.x; a < s.y - .02f;) {
                    float stock = rng.range(1.8f, 4.6f), b = s.y - a < stock + .5f ? s.y : a + stock;
                    float t = rng.range(.9f, 1.05f), slip = rng.range(-.0012f, .0012f), tilt = rng.range(-.0006f, .0006f);
                    float damp = std::exp(-1.5f * (z - w.z0)) * aged;
                    InstanceState st;
                    st.tint_scale = Vec3{t, t * (1 - .01f * damp), t * (1 - .05f * damp)} * (1 - .12f * damp);
                    st.weathering = aged * rng.range(.05f, .4f) + .25f * damp;
                    int cut = rng.range_int(0, 2);
                    out.instances[board + cut].add(f.xf * at((a + b) / 2, 0, z + slip) * Mat4::rotation_y(tilt) *
                                                       Mat4::scale({b - a - .002f, 1, rise / exposure}), st);
                    a = b;
                }
            }
        }
    }

    size_t slateSet() {
        size_t first = out.instances.size();
        for (int k = 0; k < 6; ++k) {
            Prototype p;
            p.name = "Slate";
            auto m = geom_ops::make_beveled_box({.5f, .23f, .004f}, .0022f, slate, roof);
            Rng rng(seed.child("riven", k));
            float skew = rng.range(-.006f, .006f), nick = rng.range(0, .012f);
            for (auto& v : m.positions) {
                Vec3 q = v * Vec3{5, 9, 60} + Vec3(k * 7.3f);
                v.z += .0035f * gradient_noise(q);
                if (v.y < 0) v.y += skew * v.x * 2 + (v.x > .4f ? nick : 0) + .004f * gradient_noise(q * 3);
            }
            p.meshes.push_back(std::move(m));
            repeat(std::move(p));
        }
        return first;
    }
    // Double-lap slating. Width gives the half span of the slope at a distance up
    // from the eave, in a frame with y upslope and z along the normal.
    template <class Width> void slating(Frame f, Seed key, float run, float exposure, float module, Width width) {
        int rows = int(run / exposure);
        for (int j = 0; j <= rows; ++j) {
            float y0 = j * exposure, half = width(std::min(run, y0 + exposure / 2));
            if (half < .04f) continue;
            float shift = (j & 1) * module / 2;
            for (int i = int(std::floor((-half - shift) / module)); i * module + shift < half; ++i) {
                float a = std::max(-half, i * module + shift), b = std::min(half, (i + 1) * module + shift);
                if (b - a < .035f) continue;
                Rng rng(key.child("row", j).child(uint64_t(i + 512)));
                if (rng.chance(.012f * aged + .12f * env.wind_damage)) continue;
                // Uneven bedding breaks up the sun's reflection in the slope.
                float cant = rng.normal(0, .009f), roll = rng.normal(0, .009f);
                float slip = rng.range(-.007f, .007f), twist = rng.range(-.012f, .012f), lift = rng.range(0, .004f);
                float t = rng.range(.72f, 1.3f), hue = rng.uniform(), warm = rng.range(-.05f, .05f);
                Vec3 c = hue < .12f ? Vec3{1.18f, .96f, .98f} : hue < .26f ? Vec3{.92f, 1.08f, .94f} : Vec3{1 + warm, 1, 1 - warm};
                InstanceState st;
                st.tint_scale = c * t;
                st.nir_scale = t;
                st.weathering = aged * rng.range(0, .7f);
                float len = std::min(.46f, run + .03f - y0);
                int pattern = rng.range_int(0, 5);
                out.instances[slates + pattern].add(f.xf * at((a + b) / 2, y0 + len / 2 + slip, .02f + lift) * Mat4::rotation_z(twist) *
                                                      Mat4::rotation_x(clampf(cant, -.06f, .06f) - .034f) * Mat4::rotation_y(clampf(roll, -.06f, .06f)) * Mat4::scale({b - a - .004f, len / .46f, 1}), st);
            }
        }
    }

    void walling(Frame f, const char* tag, const Wall& w, float plinthFrom) {
        Seed key = seed.child(tag);
        if (plinthFrom < floorZ) {
            Wall low{w.lo, w.hi, plinthFrom, floorZ, {}};
            f.as(wall).box({(w.lo + w.hi) / 2, -.16f, (plinthFrom + floorZ) / 2}, {w.hi - w.lo - .2f, .16f, floorZ - plinthFrom}, mortar);
            lay(f, key.child("plinth"), low, brick, .035f);
            f.as(trim).mould({{.06f, floorZ - .02f}, {.09f, floorZ}, {.09f, floorZ + .03f}, {.03f, floorZ + .1f}, {.03f, floorZ + .24f}, {-.05f, floorZ + .24f}, {-.05f, floorZ - .02f}},
                             w.lo, w.hi, 1, trimPaint);
        }
        Wall upper = w;
        upper.z0 = plinthFrom < floorZ ? floorZ + .22f : w.z0;
        backing(f.as(walls), upper, -.18f, -.001f, trimPaint, .0625f);
        clapboards(f, key.child("siding"), upper);
    }
    void corner(Frame f, float u, float z0, float z1) const {
        f.as(trim).box({u, .012f, (z0 + z1) / 2}, {.17f, .05f, z1 - z0}, trimPaint, .005f);
    }

    // Lancet with a hood mould, simple Y tracery and leaded coloured lights.
    void lancet(Frame a, Seed key, const Opening& o, bool coloured = true) {
        auto f = a.as(trim);
        ring(f, o, -.03f, .13f, -.1f, .05f, trimPaint, 9);
        ring(f, o, .13f, .18f, -.02f, .085f, trimPaint, 9);
        legs(f, o, -.03f, .13f, -.1f, .05f, trimPaint);
        f.mould({{.13f, o.z - .09f}, {.13f, o.z - .04f}, {-.1f, o.z + .015f}, {-.1f, o.z - .09f}}, o.u - o.w / 2 - .19f, o.u + o.w / 2 + .19f, 0, trimPaint);
        ring(f, o, -.075f, -.02f, -.13f, -.06f, trimPaint, 9);
        legs(f, o, -.075f, -.02f, -.13f, -.06f, trimPaint);
        float back = -.1f, spring = o.z + o.h;
        if (o.w > .8f) {
            f.box({o.u, back, o.z + o.h / 2}, {.05f, .07f, o.h}, trimPaint, .004f);
            for (float s : {-1.f, 1.f})
                for (int k = 0; k < 6; ++k) {
                    auto curve = [&](float t) { return Vec3{o.u + s * o.w * .36f * (1 - std::cos(t * 1.25f)) / .685f, back, spring + o.rise * .62f * std::sin(t * 1.25f) / .95f}; };
                    f.bar(curve(k / 6.f), curve((k + 1) / 6.f), .06f, .045f, trimPaint);
                }
        }
        f.box({o.u, back, o.z + .02f}, {o.w, .09f, .07f}, trimPaint, .004f);
        f.box({o.u, back, spring - .02f}, {o.w - .06f, .06f, .05f}, trimPaint, .004f);
        // Quarry panes: a border of colour round pale lights.
        int nx = std::max(2, int(std::round(o.w / .17f))), nz = int((o.h + o.rise) / .24f);
        float dx = o.w / nx, dz = (o.h + o.rise) / nz;
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nx; ++i) {
                float u0 = -o.w / 2 + i * dx, z0 = o.z + j * dz, r = o.half(z0 + .02f, false), top = o.half(z0 + dz * .98f, false);
                if (r <= .02f) continue;
                top = std::max(top, 0.f);
                float a0 = clampf(u0, -r, r), a1 = clampf(u0 + dx, -r, r), b0 = clampf(u0, -top, top), b1 = clampf(u0 + dx, -top, top);
                if (a1 - a0 < .01f) continue;
                Rng rng(key.child("quarry", j * 16 + i));
                bool border = i == 0 || i == nx - 1 || j == 0 || z0 > spring;
                float lean = rng.range(-.004f, .004f);
                int pick = coloured ? (border ? rng.range_int(0, 3) : rng.chance(.16f) ? rng.range_int(0, 3) : 4) : 4;
                if (b1 - b0 < .01f)
                    f.as(stained).face({{o.u + a1, back, z0}, {o.u + a0, back, z0}, {o.u + (b0 + b1) / 2, back + lean, z0 + dz}}, glassHues[pick]);
                else
                    f.as(stained).face({{o.u + a1, back, z0}, {o.u + a0, back, z0}, {o.u + b0, back + lean, z0 + dz}, {o.u + b1, back + lean, z0 + dz}}, glassHues[pick]);
            }
        for (int j = 1; j < nz; ++j) {
            float z = o.z + j * dz, r = o.half(z, false);
            if (r > .06f) f.as(stained).box({o.u, back + .004f, z}, {2 * r - .06f, .012f, .009f}, iron);
        }
        for (int i = 1; i < nx; ++i) {
            float u = -o.w / 2 + i * dx, top = archTop(o, u, 0);
            f.as(stained).box({o.u + u, back + .004f, (o.z + top) / 2}, {.009f, .012f, top - o.z}, iron);
        }
    }

    void nave() {
        float mid = (back + front) / 2, run = (front - back) / 2;
        for (float s : {-1.f, 1.f}) {
            auto f = group("Nave side", walls, facing(s * x, mid, -s));
            std::vector<Opening> open;
            for (int i = 0; i < 4; ++i) open.push_back({(i - 1.5f) * 3.65f, 1.15f, 2, 1.75f, 1.0f, 0});
            walling(f, s > 0 ? "nave e" : "nave w", {-run, run, floorZ, plate, open}, .02f);
            for (int i = 0; i < 4; ++i) lancet(f, seed.child("nave light", i + (s > 0 ? 8 : 0)), open[i]);
            for (float e : {-1.f, 1.f}) corner(f, e * (run - .085f), floorZ + .2f, plate - .2f);
            f.as(trim).box({0, .015f, plate - .16f}, {2 * run, .06f, .34f}, trimPaint, .006f);
            // Boxed eave, crown and half-round gutter with a leader at each end.
            f.as(trim).box({0, eaveOut / 2, plate - .1f - .06f}, {2 * run + 2 * verge, eaveOut, .035f}, trimPaint, .004f);
            f.as(trim).mould({{eaveOut - .02f, plate - .2f}, {eaveOut + .01f, plate - .2f}, {eaveOut + .05f, plate - .06f}, {eaveOut + .05f, plate - .02f}, {eaveOut - .02f, plate - .02f}},
                             -run - verge, run + verge, 0, trimPaint);
            std::vector<Vec2> half;
            for (int k = 0; k <= 8; ++k) half.push_back({eaveOut + .12f - .075f * std::cos(kPi * k / 8), plate - .04f - .075f * std::sin(kPi * k / 8)});
            for (int k = 8; k >= 0; --k) half.push_back({eaveOut + .12f - .068f * std::cos(kPi * k / 8), plate - .034f - .068f * std::sin(kPi * k / 8)});
            f.as(roof).mould(half, -run - verge, run + verge, 0, lead);
            for (float e : {-1.f, 1.f}) {
                float u = e * (run - .32f);
                f.as(roof).rod({u, eaveOut + .1f, plate - .1f}, {u, .08f, plate - .55f}, .038f, lead, 12);
                f.as(roof).rod({u, .08f, plate - .55f}, {u, .08f, .25f}, .038f, lead, 12);
                f.as(roof).rod({u, .08f, .27f}, {u, .36f, .1f}, .038f, lead, 12);
                for (float z : {1.4f, 3.1f, 4.5f}) f.as(roof).box({u, .06f, z}, {.12f, .1f, .03f}, lead, .004f);
            }
            // Slates run on boards, with exposed rafter ends beneath the soffit line.
            float angle = std::atan(pitch), eaveY = eaveOut + .06f, length = (x + eaveY) / std::cos(angle);
            auto slope = f.local(at(0, eaveY, plate - eaveY * pitch + .5f * pitch) * Mat4::from_basis({-1, 0, 0}, normalize(Vec3{0, -1, pitch}), normalize(Vec3{0, pitch, 1}), {}));
            slope.as(roof).box({0, length / 2, -.05f}, {2 * (run + verge), length, .08f}, dark);
            slating(slope, seed.child("slates", s > 0), length, .185f, .27f, [&](float) { return run + verge + .03f; });
            slope.as(roof).box({0, length - .04f, .035f}, {2 * (run + verge) + .06f, .17f, .012f}, lead, .003f);
            for (float e : {-1.f, 1.f}) slope.as(trim).box({e * (run + verge - .02f), length / 2, -.12f}, {.05f, length, .24f}, trimPaint, .006f);
        }
        float top = plate + .5f * pitch;
        auto cap = group("Nave ridge", roof);
        cap.rod({0, back - verge - .03f, top + x * pitch + .05f}, {0, front + verge + .03f, top + x * pitch + .05f}, .05f, lead, 12);
        for (int e = 0; e < 2; ++e) {
            bool rear = e;
            auto f = group(rear ? "Rear gable" : "Front gable", walls, facing(0, rear ? back : front, rear ? 2.f : 0.f));
            std::vector<Opening> open;
            if (rear) open = {{0, 1.9f, 3, 1.7f, 1.65f, 0}, {-3.6f, 1.02f, floorZ, 2.1f, 0, 0}};
            else open = {{-3.6f, .8f, 2.2f, 1.5f, .69f, 0}, {3.6f, .8f, 2.2f, 1.5f, .69f, 0}};
            walling(f, rear ? "gable s" : "gable n", {-x, x, floorZ, plate, open, x * pitch + .5f * pitch}, .02f);
            for (size_t i = 0; i < open.size(); ++i)
                if (open[i].rise > 0) lancet(f, seed.child("gable light", i + 4 * e), open[i]);
            for (float s : {-1.f, 1.f}) {
                corner(f, s * (x - .085f), floorZ + .2f, plate + .1f);
                float reach = x + eaveOut;
                Vec3 a{s * reach, .02f, top - .16f - eaveOut * pitch}, b{0, .02f, top + x * pitch - .16f};
                f.as(trim).bar(a, b, .05f, .27f, trimPaint);
                f.as(trim).bar(a + Vec3{0, verge / 2, .1f}, b + Vec3{0, verge / 2, .1f}, verge, .03f, trimPaint);
                f.as(trim).box({s * (reach - .22f), verge / 2, plate - .1f}, {.62f, verge + .04f, .24f}, trimPaint, .01f);
            }
            if (!rear) continue;
            Opening vent{0, .7f, plate + 3.8f, .35f, .6f};
            ring(f.as(trim), vent, -.02f, .1f, -.05f, .06f, trimPaint, 7);
            legs(f.as(trim), vent, -.02f, .1f, -.05f, .06f, trimPaint);
            for (float z = vent.z + .05f; z < vent.z + .85f; z += .09f)
                if (float r = vent.half(z, false); r > .04f) f.as(belfry).offset(0, .02f, z).local(Mat4::rotation_x(-.7f)).box({}, {2 * r, .07f, .012f}, louvre);
            // Vestry door and its stoop.
            auto d = f.as(doors).offset(-3.6f, -.04f, floorZ);
            for (float s : {-1.f, 1.f}) d.box({s * .5f, .04f, 1.05f}, {.13f, .13f, 2.2f}, trimPaint, .006f);
            d.box({0, .04f, 2.14f}, {1.3f, .13f, .16f}, trimPaint, .006f);
            d.box({0, 0, 1.04f}, {.92f, .05f, 2.06f}, oak, .005f);
            for (float z : {.55f, 1.5f}) for (float s : {-1.f, 1.f}) d.box({s * .21f, .02f, z}, {.3f, .03f, z < 1 ? .7f : .85f}, oak, .012f, .15f);
            d.rod({.37f, 0, 1}, {.37f, .08f, 1}, .03f, gilt);
            for (int k = 0; k < 4; ++k) f.as(steps).box({-3.6f, .5f + .15f * k, floorZ - .11f - k * .21f}, {1.7f, 1 + .3f * k, .22f}, stone, .012f);
        }
        auto room = group("Nave interior", inside);
        room.box({0, mid, floorZ - .06f}, {10.6f, 2 * run - .5f, .1f}, pew);
        for (int j = 0; j < 9; ++j)
            for (float s : {-1.f, 1.f}) {
                float y = 4.2f - j * 1.05f;
                room.box({s * 2.6f, y, floorZ + .43f}, {3.6f, .42f, .05f}, pew, .01f);
                room.box({s * 2.6f, y + .22f, floorZ + .62f}, {3.6f, .05f, .8f}, pew, .01f);
            }
        room.box({0, -7.6f, floorZ + .22f}, {6, 3, .45f}, pew);
        room.box({0, -7.6f, floorZ + .95f}, {2, .8f, 1}, trimPaint, .02f);
        for (float s : {-1.f, 1.f}) room.bar({s * 5.3f, mid, plate + .3f}, {0, mid, ridge + .1f}, 2 * run - .6f, .05f, plaster);
    }

    void tower() {
        for (int k = 0; k < 4; ++k) {
            Vec3 d = around(kHalfPi - k * kHalfPi);
            auto f = group("Tower stage", walls, facing(d.x * towerHalf, towerY + d.y * towerHalf, -float(k)));
            bool rear = k == 2;
            std::vector<Opening> open;
            if (k == 0) open = {{0, 1.9f, floorZ, 2.35f, 1.45f, 0}, {0, 1.0f, 7.2f, 1.7f, .87f, 0}};
            else if (!rear) open = {{0, .75f, 2.2f, 1.6f, .65f, 0}, {0, .75f, 8.9f, 1.3f, .65f, 0}};
            walling(f, k == 0 ? "tower n" : k == 1 ? "tower e" : k == 2 ? "tower s" : "tower w",
                    {-towerHalf, towerHalf, rear ? plate : floorZ, towerTop, open}, rear ? plate : .02f);
            for (size_t i = 0; i < open.size(); ++i)
                if (k || i) lancet(f, seed.child("tower light", k * 4 + i), open[i]);
            for (float s : {-1.f, 1.f}) corner(f, s * (towerHalf - .085f), rear ? plate : floorZ + .2f, towerTop - .1f);
            if (!rear) f.as(trim).mould({{.03f, 5.3f}, {.09f, 5.42f}, {.09f, 5.48f}, {.02f, 5.56f}, {-.04f, 5.56f}, {-.04f, 5.3f}}, -towerHalf, towerHalf, 1, trimPaint);
            cornice(f, towerHalf, towerTop);
            skirt(f, towerHalf, belfryHalf, towerTop + .3f, .55f);

            // Belfry: paired corner posts, pointed louvred openings and a second cornice.
            auto g = group("Belfry stage", belfry, facing(d.x * belfryHalf, towerY + d.y * belfryHalf, -float(k)));
            float base = towerTop + .5f;
            Opening arch{0, 1.5f, base + .75f, 1.15f, 1.12f};
            Wall w{-belfryHalf, belfryHalf, base, belfryTop, {arch}};
            backing(g, w, -.14f, 0, trimPaint, .03f);
            clapboards(g, seed.child("belfry", k), w);
            ring(g, arch, -.02f, .14f, -.12f, .06f, trimPaint, 10);
            legs(g, arch, -.02f, .14f, -.12f, .06f, trimPaint);
            g.box({0, .04f, arch.z - .05f}, {1.9f, .2f, .1f}, trimPaint, .01f);
            for (float s : {-1.f, 1.f}) g.box({s * (belfryHalf - .13f), .02f, (base + belfryTop) / 2}, {.26f, .07f, belfryTop - base}, trimPaint, .008f);
            for (float z = arch.z + .06f; z < arch.z + arch.h + arch.rise - .06f; z += .125f)
                if (float r = arch.half(z, false); r > .06f) g.offset(0, -.07f, z).local(Mat4::rotation_x(-.72f)).box({}, {2 * r, .15f, .014f}, louvre);
            g.box({0, 0, arch.z + 1.1f}, {.05f, .1f, 2.2f}, trimPaint, .004f);
            g.box({0, -.22f, arch.z + 1.05f}, {1.5f, .02f, 2.2f}, dark);
            cornice(g, belfryHalf, belfryTop);
        }
        spire();
    }
    void cornice(Frame f, float half, float z) const {
        f.as(trim).mould({{-.2f, z - .32f}, {.04f, z - .32f}, {.04f, z - .04f}, {.1f, z}, {.14f, z + .06f}, {.3f, z + .08f}, {.31f, z + .17f}, {.38f, z + .26f}, {.38f, z + .3f}, {-.2f, z + .34f}},
                         -half, half, 1, trimPaint);
        int n = int(2 * half / .33f);
        for (int i = 0; i < n; ++i) f.as(trim).box({(i + .5f) * 2 * half / n - half, .17f, z + .02f}, {.1f, .22f, .1f}, trimPaint, .008f);
    }
    // Slated weathering between a wide stage and the narrower one above.
    void skirt(Frame f, float lower, float upper, float z, float rise) {
        float eave = .38f, run = lower - upper + eave, slope = std::hypot(run, rise);
        auto s = f.local(at(0, eave, z) * Mat4::from_basis({-1, 0, 0}, normalize(Vec3{0, -run, rise}), normalize(Vec3{0, rise, run}), {}));
        slating(s, seed.child("skirt", uint64_t(z * 100)), slope, .17f, .24f, [&](float y) { return lower + eave - y * run / slope; });
        f.as(roof).face({{lower + eave, eave, z - .01f}, {-lower - eave, eave, z - .01f}, {-upper, eave - run, z + rise}, {upper, eave - run, z + rise}}, dark);
        f.as(roof).bar({lower + eave, eave, z + .03f}, {upper, eave - run, z + rise + .04f}, .15f, .04f, lead);
    }

    void spire() {
        float z = belfryTop + .33f, r = belfryHalf + .12f, rise = spireTop - z, half = r * std::tan(kPi / 8);
        // Broaches turn the square cornice into the octagon.
        for (int k = 0; k < 4; ++k) {
            auto f = group("Spire broach", roof, at(0, towerY, z) * Mat4::rotation_z(k * kHalfPi));
            float e = belfryHalf + .36f;
            f.face({{e, half + .02f, 0}, {e, e, 0}, {half + .02f, e, 0}, {half * .9f, r * .9f + .02f, .9f}, {r * .9f + .02f, half * .9f, .9f}}, slate, -.2f);
            f.face({{half + .02f, e, 0}, {-half - .02f, e, 0}, {-half, r, .16f}, {half, r, .16f}}, lead);
        }
        for (int k = 0; k < 8; ++k) {
            float slope = std::hypot(rise, r);
            auto f = group("Spire face", roof, at(0, towerY, z) * Mat4::rotation_z(k * kPi / 4) * at(0, r, 0) *
                                                   Mat4::from_basis({-1, 0, 0}, normalize(Vec3{0, -r, rise}), normalize(Vec3{0, rise, r}), {}));
            f.face({{-half, 0, -.012f}, {half, 0, -.012f}, {0, slope, -.012f}}, dark);
            slating(f, seed.child("spire", k), slope - .25f, .17f, .21f, [&](float y) { return half * (1 - y / slope); });
            f.rod({half, 0, .012f}, {0, slope, .012f}, .028f, lead, 8);
        }
        auto f = group("Spire finial", belfry, at(0, towerY, spireTop - .4f));
        f.turned(std::array<Vec2, 9>{{{.13f, 0}, {.09f, .3f}, {.05f, .42f}, {.1f, .48f}, {.15f, .58f}, {.15f, .66f}, {.1f, .76f}, {.03f, .82f}, {.022f, 1.05f}}}, gilt, 20);
        f.box({0, 0, 1.6f}, {.07f, .05f, 1.2f}, gilt, .01f);
        f.box({0, 0, 1.75f}, {.7f, .05f, .07f}, gilt, .01f);
        for (Vec3 p : {Vec3{0, 0, 2.2f}, Vec3{-.35f, 0, 1.75f}, Vec3{.35f, 0, 1.75f}}) f.box(p, {.11f, .06f, .11f}, gilt, .02f);
        // Lightning conductor down the rear face.
        auto c = group("Lightning conductor", belfry, at(0, towerY, 0));
        c.rod({.07f, -.12f, spireTop - .5f}, {.3f, -r * 1.04f, z + .1f}, .007f, lead, 6);
    }

    void entrance() {
        auto f = group("Entrance", doors, facing(0, towerY + towerHalf, 0));
        Opening o{0, 1.9f, floorZ, 2.35f, 1.45f};
        ring(f.as(trim), o, -.02f, .2f, -.16f, .06f, trimPaint, 11);
        ring(f.as(trim), o, .2f, .27f, -.02f, .11f, trimPaint, 11);
        legs(f.as(trim), o, -.02f, .2f, -.16f, .06f, trimPaint);
        for (float s : {-1.f, 1.f}) {
            f.as(trim).box({s * (o.w / 2 + .1f), .05f, floorZ + .15f}, {.27f, .15f, .3f}, trimPaint, .012f);
            f.as(trim).box({s * (o.w / 2 + .13f), .06f, floorZ + 2.35f}, {.33f, .16f, .1f}, trimPaint, .02f);
        }
        f.box({0, -.1f, floorZ + 2.37f}, {1.9f, .12f, .12f}, trimPaint, .006f);
        // Glazed tympanum over a pair of plank doors on strap hinges.
        Opening light{0, 1.86f, floorZ + 2.4f, .02f, 1.4f};
        f.as(stained).face(lightOutline(light, -.12f), glassHues[0]);
        for (int k = 1; k < 5; ++k) {
            float u = -.95f + k * .38f, top = archTop(o, u, -.02f);
            f.box({u, -.1f, (floorZ + 2.4f + top) / 2}, {.04f, .05f, top - floorZ - 2.4f}, trimPaint, .003f);
        }
        f.box({0, -.1f, floorZ + 3.0f}, {1.7f, .05f, .04f}, trimPaint, .003f);
        for (float s : {-1.f, 1.f}) {
            auto d = f.offset(s * .47f, -.12f, floorZ);
            for (int k = -2; k <= 2; ++k) d.box({k * .184f, 0, 1.16f}, {.18f, .055f, 2.28f}, oak, .006f, .22f * (value_noise({k * 1.7f, s * 3, 1}) - .5f));
            for (float z : {.35f, 1.15f, 1.95f}) {
                d.box({s * .1f, .034f, z}, {.68f, .012f, .06f}, iron, .003f);
                d.local(at(-s * .26f, .034f, z) * Mat4::rotation_y(kPi / 4)).box({}, {.1f, .012f, .1f}, iron, .003f);
                for (int k = 0; k < 4; ++k) d.rod({s * (.38f - k * .17f), .03f, z}, {s * (.38f - k * .17f), .05f, z}, .012f, iron, 8);
            }
            d.box({0, .034f, .12f}, {.9f, .01f, .2f}, iron, .002f);
            append_mesh(f.m, geom_ops::make_hollow_cylinder(.05f, .068f, .016f, 24, 1, iron, doors), d.xf * at(-s * .36f, .06f, 1.05f) * Mat4::rotation_x(-kHalfPi));
        }
        for (float s : {-1.f, 1.f}) {
            auto lamp = f.as(trim).offset(s * 1.48f, 0, 3.05f);
            lamp.rod({0, 0, 0}, {0, .2f, .06f}, .014f, iron);
            lamp.offset(0, .22f, -.24f).turned(std::array<Vec2, 3>{{{.05f, 0}, {.085f, .22f}, {.09f, .24f}}}, glassHues[4], 6);
            lamp.offset(0, .22f, 0).turned(std::array<Vec2, 3>{{{.11f, 0}, {.09f, .04f}, {.015f, .13f}}}, iron, 6);
        }
        // Bluestone steps with iron rails.
        constexpr int risers = 5;
        for (int i = 0; i < risers; ++i) {
            float w = 3.1f + .5f * i, depth = 1.25f + .32f * i;
            f.as(steps).box({0, depth / 2, floorZ - (i + .5f) * floorZ / risers - .015f}, {w, depth, floorZ / risers + .03f}, stone, .014f, .2f * (value_noise({i * 1.9f, 1, 1}) - .5f));
        }
        for (float s : {-1.f, 1.f}) {
            Vec3 a{s * 1.4f, 1.0f, floorZ}, b{s * 1.4f, 2.45f, .05f};
            f.as(steps).rod(a, a + Z * .95f, .018f, iron);
            f.as(steps).rod(b, b + Z * .95f, .018f, iron);
            f.as(steps).rod({s * 1.4f, .05f, floorZ + .95f}, a + Z * .95f, .02f, iron);
            for (float h : {.95f, .5f}) f.as(steps).rod(a + Z * h, b + Z * h, h > .6f ? .02f : .012f, iron);
            for (int k = 1; k < 8; ++k) f.as(steps).rod(lerp(a, b, k / 8.f), lerp(a, b, k / 8.f) + Z * .95f, .008f, iron, 8);
        }
    }

    void site() {
        Rect yard{{-9.6f, -12.4f}, {9.8f, 15.8f}};
        grade(yard, 4);
        Rect walk{{-1.1f, towerY + towerHalf + 2.3f}, {1.1f, 15.8f}};
        auto moss = [=, this](Vec3 p) { return .5f * smoothstep(-.1f, .4f, gradient_noise(phase + p * 1.3f)); };
        pavement("Church walk", walk, .035f, .22f, concrete, moss);
        // Painted parish board on two posts.
        auto s = group("Parish board", sign, at(-5.2f, 13.2f, 0) * Mat4::rotation_z(-.25f));
        for (float e : {-1.f, 1.f}) {
            s.box({e * 1.15f, 0, .85f}, {.12f, .12f, 2.1f}, trimPaint, .01f);
            s.offset(e * 1.15f, 0, 1.9f).turned(std::array<Vec2, 4>{{{.09f, 0}, {.09f, .04f}, {.07f, .1f}, {.01f, .18f}}}, trimPaint, 16);
        }
        s.box({0, 0, 1.2f}, {2.2f, .06f, 1.05f}, louvre, .01f);
        for (float z : {.66f, 1.74f}) s.box({0, 0, z}, {2.24f, .1f, .07f}, trimPaint, .008f);
        lettering(s.offset(0, .03f, 1.36f), "COMMUNITY", .2f, .012f, trimPaint);
        lettering(s.offset(0, .03f, .92f), "CHURCH", .28f, .012f, trimPaint);
        // A few old markers lean in the side yard.
        auto g = group("Headstones", graves);
        for (int i = 0; i < 9; ++i) {
            Rng rng(seed.child("stone", i));
            float gx = 7.4f + 1.35f * (i % 2) + rng.range(-.15f, .15f), gy = -8.6f + (i / 2) * 2.3f + rng.range(-.25f, .25f);
            float w = rng.range(.44f, .62f), h = rng.range(.6f, 1.05f), lean = rng.range(-.09f, .09f), roll = rng.range(-.05f, .05f), yaw = rng.range(-.1f, .1f);
            M m = rng.chance(.55f) ? marble : grey;
            auto t = g.local(at(gx, gy, -.2f) * Mat4::rotation_z(-kHalfPi + yaw) * Mat4::rotation_x(lean) * Mat4::rotation_y(roll));
            std::vector<Vec2> shape{{-w / 2, 0}, {w / 2, 0}, {w / 2, h}};
            for (int k = 1; k < 10; ++k) shape.push_back({w / 2 * std::cos(kPi * k / 10), h + .2f * std::sin(kPi * k / 10)});
            shape.push_back({-w / 2, h});
            t.extrude(shape, -.045f, .045f, m);
            t.box({0, 0, .2f}, {w + .16f, .26f, .16f}, m, .02f);
            for (int k = 0; k < 4; ++k) t.box({0, .046f, h - .02f - k * .085f}, {w * rng.range(.35f, .7f), .004f, .022f}, grey, 0, -.8f);
        }
        std::vector<Rect> beds{{{-x + .1f, front + .1f}, {-towerHalf - .1f, front + 1.15f}}, {{towerHalf + .1f, front + .1f}, {x - .1f, front + 1.15f}}};
        size_t yew = shoots("yew_needles", {.024f, .043f, .017f}, .042f, 26, .15f);
        for (auto& b : beds) bed(group("Planting bed", shrubs), b);
        for (int i = 0; i < 6; ++i) {
            Rng rng(seed.child("yew", i));
            float r = rng.range(.4f, .52f), h = rng.range(.65f, .95f), u = 2.55f + (i % 3) * 1.12f;
            shrub(seed.child("shrub", i), yew, {i < 3 ? -u : u, front + .62f, .02f}, {r, r * .9f, h}, int(180 * (1 - .8f * env.burn_severity)));
        }
        float held = smoothstep(.1f, .24f, env.season) * (1 - smoothstep(.8f, .94f, env.season)) * (1 - env.burn_severity) * (1 - .4f * env.wind_damage);
        size_t maple = shoots("maple_leaf", lerp({.042f, .075f, .024f}, {.3f, .1f, .025f}, smoothstep(.62f, .76f, env.season)), .11f, 14, .2f);
        tree(seed.child("maple", 1), maple, {-7.9f, -5.6f, 0}, 7.2f, 2.0f, held);
        std::vector<Rect> clearings{{{-x - .1f, back - .1f}, {x + .1f, front}}, {{-2.6f, front}, {2.6f, walk.lo.y + .3f}}, walk, beds[0], beds[1]};
        lawn(yard, 15, clearings);
    }

    void build() {
        auto f = group("Footings", footing);
        f.box({0, (back + front) / 2, -.35f}, {2 * x - .1f, front - back - .1f, .9f}, concrete);
        f.box({0, towerY, -.35f}, {2 * towerHalf - .1f, 2 * towerHalf - .1f, .9f}, concrete);
        nave();
        tower();
        entrance();
        site();
        complete(9.5f, 34, 210000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "community_church_steeple";
    out.category = "building.civic";
    Church(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("community_church_steeple", "building.civic",
                    "White clapboard country church with slate roof, lancet windows, belfry and octagonal spire",
                    generate)
