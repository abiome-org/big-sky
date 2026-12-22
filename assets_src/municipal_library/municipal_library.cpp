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

// Two-storey branch library, 24 x 16 m. A brick stack wing stands west of the
// glazed double-height reading room, and one mono-pitch roof covers both.
struct Library : Kit {
    using Kit::Kit;
    static constexpr float x = 12, y = 8, split = -2.6f, glassY = 7.4f, glassX = 11.4f, returnY = -1;
    static constexpr float floorZ = .45f, upper = 4.55f, brickTop = 6.2f, fall = .075f, deckT = .42f;
    static constexpr float overFront = 2.4f, overSide = 1.5f, overRear = .9f, bay = 1.35f;
    static float roofZ(float py) { return 8 + fall * py; }
    static float soffit(float py) { return roofZ(py) - deckT; }

    PartId ceiling = out.register_part("Cedar soffit", "building.soffit");
    PartId frame = out.register_part("Roof columns and beams", "building.column");
    PartId books = out.register_part("Shelving and books", "building.interior");
    PartId sign = out.register_part("Raised lettering", "building.sign");
    PartId steps = out.register_part("Plaza steps", "building.stairs");
    PartId furniture = out.register_part("Plaza furniture", "street.furniture");
    PartId plant = out.register_part("Rooftop equipment", "building.hvac");
    PartId skylight = out.register_part("Skylights", "building.skylight");

    M clay = finish(B::WeatheredRedBrick, "iron_spot_brick", tone("brick", {.155f, .078f, .052f}), .22f, .8f);
    M mortar = finish(B::LimeMortar, "dark_mortar", {.16f, .14f, .12f}, .2f, .92f);
    M zincRoof = finish(B::StandingSeamSteel, "preweathered_zinc", tone("roof", {.215f, .225f, .23f}), .24f, .56f);
    M cedar = wood("oiled_cedar", {.31f, .155f, .067f});
    M glulam = wood("glulam_fir", {.37f, .225f, .11f});
    M bronze = finish(B::GalvanizedSteel, "dark_anodized", {.062f, .056f, .05f}, .085f, .42f);
    M fascia = finish(B::StandingSeamSteel, "charcoal_fascia", {.052f, .054f, .057f}, .075f, .5f);
    M stone = finish(B::LimeMortar, "honed_limestone", {.4f, .37f, .305f}, .43f, .8f);
    M granite = finish(B::LimeMortar, "flamed_granite", {.26f, .25f, .235f}, .29f, .86f);
    M white = finish(B::DarkInterior, "white_paint", {.6f, .59f, .555f}, .62f, .6f);
    M carpet = finish(B::DarkInterior, "loop_carpet", {.12f, .105f, .09f}, .24f, .97f);
    M steel = finish(B::GalvanizedSteel, "brushed_stainless", {.48f, .48f, .465f}, .48f, .33f);
    M vision = tinted("low_iron_glass", {.82f, .87f, .85f}, .6f, 1.42f);
    M railing = tinted("balustrade_glass", {.8f, .86f, .84f}, .6f, 1.48f);
    std::array<M, 6> spines{finish(B::DarkInterior, "cloth_oxblood", {.16f, .03f, .025f}, .35f, .8f),
                            finish(B::DarkInterior, "cloth_navy", {.03f, .05f, .12f}, .3f, .8f),
                            finish(B::DarkInterior, "cloth_green", {.045f, .1f, .055f}, .35f, .8f),
                            finish(B::DarkInterior, "cloth_cream", {.46f, .4f, .28f}, .5f, .85f),
                            finish(B::DarkInterior, "cloth_ochre", {.38f, .2f, .04f}, .5f, .8f),
                            finish(B::DarkInterior, "cloth_grey", {.17f, .17f, .165f}, .3f, .8f)};

    M wood(const char* name, Vec3 rgb) {
        auto m = out.custom_materials.get(mat_id(B::WeatheredTimber));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(tone(name, rgb), .52f);
        m.roughness = .58f;
        m.weathering_tint = {.16f, .13f, .1f};
        return out.custom_materials.register_material(m);
    }

    Units brick = units("Roman brick", {.29f, .09f, .043f}, .01f, clay, .0018f);

    void masonry(Frame f, const char* tag, const Wall& w) {
        Seed key = seed.child(tag);
        Wall core = w;
        core.lo += .09f;
        core.hi -= .09f;
        backing(f.as(walls), core, -.32f, -.0885f, mortar, .053f);
        lay(f, key, w, brick, 0, .3f);
        for (auto& o : w.holes) {
            if (o.z < 1) continue;
            f.as(trim).mould({{.05f, o.z - .07f}, {.05f, o.z - .02f}, {-.13f, o.z + .012f}, {-.13f, o.z - .07f}}, o.u - o.w / 2 - .02f, o.u + o.w / 2 + .02f, 0, stone);
        }
        // Thin stone course closes the top of the wall under the clerestory.
        int n = std::max(1, int((w.hi - w.lo) / 1.2f));
        for (int i = 0; i < n; ++i) {
            float step = (w.hi - w.lo) / n, tint = .5f * (value_noise({i * 1.7f, w.hi, 4}) - .5f);
            f.as(trim).box({w.lo + (i + .5f) * step, -.14f, w.z1 + .05f}, {step - .005f, .36f, .1f}, stone, .006f, tint);
        }
    }

    // Glazed strip between the masonry and the soffit. slope is the soffit rise along local x.
    void clerestory(Frame f, float lo, float hi, float zAt0, float slope) {
        auto g = f.as(trim).offset(0, -.16f, 0);
        int n = std::max(1, int(std::round((hi - lo) / 1.5f)));
        float step = (hi - lo) / n, z0 = brickTop + .1f;
        auto top = [&](float u) { return zAt0 + slope * u - .02f; };
        for (int i = 0; i <= n; ++i) {
            float u = lo + i * step;
            g.box({u, 0, (z0 + top(u)) / 2}, {.055f, .13f, top(u) - z0}, bronze, .003f);
            if (i == n) break;
            float v = u + step;
            g.as(panes).face({{v, 0, z0}, {u, 0, z0}, {u, 0, top(u)}, {v, 0, top(v)}}, vision);
        }
        g.box({(lo + hi) / 2, 0, z0 + .03f}, {hi - lo, .13f, .06f}, bronze, .003f);
        g.bar({lo, 0, top(lo) - .03f}, {hi, 0, top(hi) - .03f}, .13f, .06f, bronze);
    }

    void stackWing() {
        float mid = (split - x) / 2, half = (split + x) / 2;
        auto f = group("Stack wing front", walls, facing(mid, y, 0));
        std::vector<Opening> slots;
        for (int i = 0; i < 4; ++i) slots.push_back({-2.9f + i * .98f, .52f, 1.1f, 3.3f, 0, 0});
        masonry(f, "front", {-half, half, .1f, brickTop, slots});
        for (int i = 0; i < 4; ++i) window(f.offset(slots[i].u, 0, 1.1f), seed.child("slot", i), .52f, 3.3f, 1, {.5f}, bronze, vision, .25f);
        lettering(f.as(sign).offset(0, .005f, 5.08f), "PUBLIC LIBRARY", .44f, .06f, white);
        clerestory(f, -half, half, soffit(y), 0);

        auto side = group("Stack wing west", walls, facing(-x, 0, 1));
        std::vector<Opening> wide;
        for (int i = 0; i < 3; ++i)
            for (float z : {1.35f, 4.75f}) wide.push_back({(i - 1) * 4.8f, 3.1f, z, z < 2 ? 1.75f : 1.05f, 0, 0});
        masonry(side, "west", {-y + .102f, y - .102f, .1f, brickTop, wide});
        for (size_t i = 0; i < wide.size(); ++i)
            window(side.offset(wide[i].u, 0, wide[i].z), seed.child("west light", i), wide[i].w, wide[i].h, 3, {}, bronze, vision, .4f);
        clerestory(side, -y, y, soffit(0), fall);

        auto rear = group("Rear elevation", walls, facing(0, -y, 2));
        std::vector<Opening> back;
        for (int i = 0; i < 5; ++i) {
            float u = -9.3f + i * 4.65f;
            if (i == 3)
                back.push_back({u, 1.9f, .45f, 2.2f, 0, 0});
            else
                back.push_back({u, 3, 1.35f, 1.75f, 0, 0});
            back.push_back({u, 3, 4.75f, 1.05f, 0, 0});
        }
        masonry(rear, "rear", {-x, x, .1f, brickTop, back});
        for (size_t i = 0; i < back.size(); ++i) {
            auto& o = back[i];
            if (o.w > 2) {
                window(rear.offset(o.u, 0, o.z), seed.child("rear light", i), o.w, o.h, 3, {}, bronze, vision, .5f);
                continue;
            }
            auto d = rear.as(doors).offset(o.u, -.1f, o.z);
            for (float s : {-1.f, 1.f}) {
                d.box({s * .93f, 0, 1.1f}, {.05f, .14f, 2.2f}, bronze, .004f);
                d.box({s * .455f, 0, 1.08f}, {.89f, .05f, 2.14f}, fascia, .005f);
                d.box({s * .455f, .03f, .18f}, {.8f, .008f, .28f}, steel, .002f);
                d.rod({s * .1f, .07f, .9f}, {s * .1f, .07f, 1.25f}, .013f, steel);
            }
            d.box({0, 0, 2.175f}, {1.9f, .14f, .05f}, bronze, .004f);
            rear.as(paving).box({o.u, 1, .2f}, {2.8f, 2, .48f}, cast, .015f);
            for (int k = 0; k < 2; ++k) rear.as(paving).box({o.u, 2.15f + .3f * k, .22f - .15f * k}, {2.8f, .3f, .18f}, cast, .012f);
            rear.as(trim).box({o.u, .09f, 2.95f}, {.3f, .18f, .16f}, bronze, .02f);
        }
        clerestory(rear, -x, x, soffit(-y), 0);

        auto east = group("Rear block east", walls, facing(x, (returnY - y) / 2, -1));
        float run = (returnY + y) / 2;
        std::vector<Opening> pair{{-.1f, 3.4f, 1.35f, 1.75f, 0, 0}, {-.1f, 3.4f, 4.75f, 1.05f, 0, 0}};
        masonry(east, "east", {-run, run - .102f, .1f, brickTop, pair});
        for (size_t i = 0; i < 2; ++i) window(east.offset(-.1f, 0, pair[i].z), seed.child("east light", i), 3.4f, pair[i].h, 3, {}, bronze, vision, .4f);
        clerestory(east, -run, run, soffit((returnY - y) / 2), -fall);
        // Short returns where brick meets curtain wall.
        auto a = group("Return at reading room", walls, facing(split, y - .9f, -1));
        masonry(a, "return front", {-.798f, .8f, .1f, brickTop, {}});
        auto b = group("Return at rear block", walls, facing(x - .5f, returnY, 0));
        masonry(b, "return east", {-.5f, .398f, .1f, brickTop, {}});
        auto g = group("Rear gutter", roof, facing(0, -y, 2));
        g.mould({{overRear + .02f, roofZ(-y - overRear) - .2f}, {overRear + .16f, roofZ(-y - overRear) - .2f}, {overRear + .17f, roofZ(-y - overRear) - .05f},
                 {overRear + .15f, roofZ(-y - overRear) - .05f}, {overRear + .14f, roofZ(-y - overRear) - .18f}, {overRear + .02f, roofZ(-y - overRear) - .18f}},
                -x - overSide, x + overSide, 0, fascia);
        for (float s : {-1.f, 1.f}) {
            float u = s * (x - .4f), top = soffit(-y - overRear);
            g.rod({u, overRear + .08f, top + .16f}, {u, .09f, top - .5f}, .05f, fascia, 14);
            g.rod({u, .09f, top - .5f}, {u, .09f, .15f}, .05f, fascia, 14);
            for (float z = 1; z < top - .7f; z += 1.8f) g.box({u, .06f, z}, {.15f, .11f, .035f}, fascia, .004f);
        }
    }

    // Stick-framed curtain wall. Local z of the head follows the soffit when the wall runs up the fall.
    void curtain(Frame f, float lo, float hi, float headAt0, float slope, float skipLo, float skipHi) {
        auto g = f.as(trim);
        int n = int(std::round((hi - lo) / bay));
        float step = (hi - lo) / n;
        const std::array<float, 4> rails{floorZ + .12f, 2.95f, upper - .02f, 6.25f};
        auto head = [&](float u) { return headAt0 + slope * u; };
        for (int i = 0; i <= n; ++i) {
            float u = lo + i * step;
            bool door = u > skipLo + .1f && u < skipHi - .1f;
            float from = door ? 2.95f : floorZ;
            g.box({u, -.1f, (from + head(u)) / 2}, {.065f, .2f, head(u) - from}, bronze, .004f);
            g.box({u, .02f, (from + head(u)) / 2}, {.05f, .05f, head(u) - from}, bronze, .006f);
            if (i == n) break;
            float mid = u + step / 2;
            bool opened = mid > skipLo && mid < skipHi;
            for (size_t k = 0; k <= rails.size(); ++k) {
                float z0 = k ? rails[k - 1] : floorZ, z1 = k < rails.size() ? rails[k] : head(mid);
                if (opened && k < 2) continue;
                if (k < rails.size() && !(opened && k == 0)) g.box({mid, -.06f, z1}, {step - .06f, .13f, .06f}, bronze, .004f);
                if (!k) {
                    g.box({mid, -.04f, floorZ + .06f}, {step - .06f, .08f, .12f}, bronze, .003f);
                    continue;
                }
                Rng rng(seed.child("lite", uint64_t(i * 8 + k) + uint64_t(std::abs(slope) * 1e5f)));
                float bow = rng.range(-.004f, .004f);
                float a = k < rails.size() ? z1 : head(u), b = k < rails.size() ? z1 : head(u + step);
                g.as(panes).face({{u + step, -.02f, z0}, {u, -.02f, z0}, {u, -.02f + bow, a}, {u + step, -.02f + bow, b}}, vision);
            }
        }
        g.bar({lo, -.08f, head(lo) - .04f}, {hi, -.08f, head(hi) - .04f}, .18f, .08f, bronze);
    }

    void readingRoom() {
        auto f = group("Reading room front glazing", trim, facing(0, glassY, 0));
        constexpr float doorLo = split + .1f, doorHi = doorLo + 2 * bay;
        float hi = glassX;
        curtain(f, split + .1f, hi, soffit(glassY), 0, doorLo, doorHi);
        auto side = group("Reading room side glazing", trim, facing(glassX, (returnY + glassY) / 2, -1));
        float run = (glassY - returnY) / 2;
        curtain(side, -run, run, soffit((returnY + glassY) / 2), -fall, 99, 99);

        // Cedar-lined portal around a glazed pair of doors.
        float c = (doorLo + doorHi) / 2, w = doorHi - doorLo;
        auto p = f.as(doors).offset(c, 0, floorZ);
        for (float s : {-1.f, 1.f}) {
            p.box({s * (w / 2 + .07f), .45f, 1.3f}, {.16f, 1.5f, 2.6f}, fascia, .008f);
            for (int k = 0; k < 9; ++k) p.box({s * (w / 2 - .02f), -.2f + k * .155f, 1.24f}, {.03f, .148f, 2.46f}, cedar, .004f, .4f * (value_noise({k * 1.7f, s * 5, 3}) - .5f));
        }
        p.box({0, .45f, 2.56f}, {w + .3f, 1.5f, .16f}, fascia, .008f);
        for (int k = 0; k < 9; ++k) p.box({0, -.2f + k * .155f, 2.465f}, {w - .08f, .148f, .025f}, cedar, .004f, .4f * (value_noise({k * 1.7f, 9, 3}) - .5f));
        for (float u : {-1.24f, -.93f, .93f, 1.24f}) p.box({u, -.12f, 1.23f}, {.05f, .12f, 2.46f}, bronze, .003f);
        p.box({0, -.12f, 2.42f}, {w, .12f, .07f}, bronze, .003f);
        for (float s : {-1.f, 1.f}) {
            p.as(panes).offset(s * 1.085f, -.12f, .02f).pane(.27f, 2.36f, vision);
            auto d = p.offset(s * .465f, -.12f, 0);
            for (float e : {-1.f, 1.f}) d.box({e * .425f, 0, 1.19f}, {.055f, .045f, 2.34f}, bronze, .003f);
            for (float z : {.09f, 2.33f}) d.box({0, 0, z}, {.8f, .045f, z < 1 ? .15f : .07f}, bronze, .003f);
            d.as(panes).offset(0, 0, .16f).pane(.8f, 2.14f, vision);
            d.rod({-s * .34f, .07f, .75f}, {-s * .34f, .07f, 1.65f}, .016f, steel);
            for (float z : {.85f, 1.55f}) d.rod({-s * .34f, 0, z}, {-s * .34f, .07f, z}, .011f, steel);
        }
    }

    void roofing() {
        float eave = overRear, run = 2 * y + overRear + overFront, half = x + overSide;
        auto f = group("Standing-seam roof", roof, facing(0, -y, 2));
        seamed(f, half, eave, roofZ(-y - eave), run, fall * run, 0, zincRoof, .45f, .045f);
        retouch.push_back({out.meshes.size() - 1, [=, this](Vec3 p, SurfaceAttrs& a) {
            float cloud = fbm(phase + p * .6f, 4), wash = gradient_noise(phase + p * Vec3{4.4f, .32f, 1});
            float pan = value_noise({std::floor(p.x / .45f), 2, 9}) - .5f;
            a.color_jitter = clampf(.6f * pan + .5f * cloud + .35f * wash, -1, 1);
            a.wear = aged * saturate(.15f + .7f * cloud + .5f * wash);
            a.ao = std::min(a.ao, 1 - .4f * a.wear);
        }});
        // Deck edge: charcoal fascia all round with a thin drip.
        auto e = group("Fascia", roof);
        float yf = y + overFront, yb = -y - overRear, zf = roofZ(yf), zb = roofZ(yb);
        e.box({0, yf + .02f, zf - .2f}, {2 * half + .1f, .06f, .44f}, fascia, .006f);
        e.box({0, yf + .035f, zf + .03f}, {2 * half + .14f, .1f, .05f}, fascia, .006f);
        e.box({0, yb - .01f, zb - .2f}, {2 * half + .1f, .05f, .4f}, fascia, .006f);
        for (float s : {-1.f, 1.f}) {
            e.bar({s * (half + .02f), yb, zb - .2f}, {s * (half + .02f), yf, zf - .2f}, .06f, .44f, fascia);
            e.bar({s * (half + .03f), yb, zb + .03f}, {s * (half + .03f), yf, zf + .03f}, .09f, .05f, fascia);
        }
        for (float py : {yb + 1.6f}) for (float h : {.06f, .13f}) e.rod({-half + .3f, py, roofZ(py) + h + .04f}, {half - .3f, py, roofZ(py) + h + .04f}, .014f, steel, 8);
        // Tongue-and-groove cedar runs unbroken from the overhang to the reading room ceiling.
        auto c = group("Cedar boarding", ceiling);
        int boards = int(2 * half / .148f);
        for (int i = 0; i < boards; ++i) {
            Rng rng(seed.child("board", i));
            float u = -half + (i + .5f) * 2 * half / boards;
            for (float from = yb; from < yf - .1f;) {
                float stock = rng.range(3.2f, 5.4f), to = yf - from < stock + 1 ? yf : from + stock, tint = rng.range(-.75f, .65f);
                c.bar({u, from, soffit(from) + .012f}, {u, to - .003f, soffit(to) + .012f}, 2 * half / boards - .005f, .024f, cedar, tint);
                from = to;
            }
        }
        auto g = group("Glulam beams and steel columns", frame);
        for (int i = 0; i < 6; ++i) {
            float u = -x + .3f + i * (2 * x - .6f) / 5;
            g.bar({u, yb + .3f, soffit(yb + .3f) - .16f}, {u, yf - .5f, soffit(yf - .5f) - .16f}, .16f, .32f, glulam, .2f * (value_noise({i * 1.9f, 3, 3}) - .5f));
            if (u < split - 1) continue;
            float py = y + 1.75f, top = soffit(py) - .32f;
            g.rod({u, py, floorZ - .1f}, {u, py, top - .12f}, .085f, bronze, 28);
            g.rod({u, py, floorZ}, {u, py, floorZ + .03f}, .17f, steel, 28);
            g.box({u, py, top - .06f}, {.02f, .26f, .3f}, bronze, .004f);
            for (float s : {-1.f, 1.f}) g.box({u + s * .1f, py, top + .1f}, {.012f, .3f, .3f}, bronze, .003f);
        }
        rooftop();
    }

    void rooftop() {
        // Work in the plane of the deck: local y points up the fall.
        auto f = group("Roof services", plant, at(0, 0, roofZ(0)) * Mat4::rotation_x(std::atan(fall)));
        for (int i = 0; i < 4; ++i) {
            auto s = f.as(skylight).offset(-.5f + i * 3.1f, 1.6f, 0);
            s.box({0, 0, .1f}, {1.3f, 2.5f, .24f}, fascia, .01f);
            s.box({0, 0, .235f}, {1.36f, 2.56f, .05f}, bronze, .01f);
            s.box({0, 0, .262f}, {1.2f, 2.4f, .006f}, vision);
            s.box({0, 0, .268f}, {.04f, 2.4f, .02f}, bronze);
            s.box({0, 0, .15f}, {1.18f, 2.38f, .02f}, white, 0, -.4f);
        }
        // Louvred enclosure round two heat pumps.
        auto w = f.offset(-7.2f, -3.2f, 0);
        w.box({0, 0, .09f}, {5.2f, 3.2f, .16f}, zinc, .01f);
        for (float s : {-1.f, 1.f}) {
            for (int k = 0; k < 9; ++k) {
                w.offset(0, s * 1.75f, .3f + k * .14f).local(Mat4::rotation_x(s * -.5f)).box({}, {5.6f, .02f, .13f}, fascia);
                w.offset(s * 2.8f, 0, .3f + k * .14f).local(Mat4::rotation_y(s * .5f)).box({}, {.02f, 3.5f, .13f}, fascia);
            }
            for (float u : {-2.8f, -.93f, .93f, 2.8f}) w.box({u, s * 1.75f, .75f}, {.07f, .07f, 1.5f}, bronze, .005f);
            auto h = w.offset(s * 1.25f, 0, .17f);
            h.box({0, 0, .45f}, {1.7f, 1.5f, .8f}, white, .02f, -.5f);
            h.box({0, 0, .45f}, {1.72f, 1.3f, .55f}, fascia);
            for (float u : {-.42f, .42f}) {
                append_mesh(h.m, geom_ops::make_hollow_cylinder(.34f, .37f, .1f, 32, 1, white, plant), h.xf * at(u, 0, .84f));
                h.rod({u, 0, .85f}, {u, 0, .86f}, .34f, dark, 28);
                for (int k = 0; k < 5; ++k) h.local(at(u, 0, .89f) * Mat4::rotation_z(k * kTwoPi / 5) * at(.18f, 0, 0) * Mat4::rotation_x(.4f)).box({}, {.27f, .15f, .006f}, zinc);
                h.rod({u, 0, .86f}, {u, 0, .92f}, .07f, zinc, 16);
                for (int k = 1; k < 6; ++k) append_mesh(h.m, geom_ops::make_hollow_cylinder(.062f * k, .062f * k + .006f, .006f, 28, 1, zinc, plant), h.xf * at(u, 0, .94f));
            }
        }
        for (Vec2 p : {Vec2{-10.6f, 2.5f}, Vec2{-4.4f, 3.6f}, Vec2{9.4f, -4.6f}, Vec2{4.2f, -5.2f}}) {
            auto v = f.offset(p.x, p.y, 0);
            v.turned(std::array<Vec2, 3>{{{.17f, -.02f}, {.08f, .1f}, {.07f, .2f}}}, zinc, 18);
            v.rod({0, 0, .1f}, {0, 0, .55f}, .055f, zinc, 16);
            v.turned(std::array<Vec2, 2>{{{.11f, .55f}, {.02f, .66f}}}, zinc, 16);
        }
    }

    size_t bookcase() {
        Prototype p;
        p.name = "Loaded bookcase";
        Frame f{p.meshes.emplace_back(), books};
        for (float s : {-1.f, 1.f}) f.box({s * .485f, 0, 1.05f}, {.03f, .56f, 2.1f}, glulam, .004f);
        f.box({0, 0, 1.05f}, {.94f, .02f, 2.06f}, glulam);
        f.box({0, 0, 2.1f}, {1.0f, .58f, .03f}, glulam, .004f);
        for (int j = 0; j < 6; ++j) {
            float z = .1f + j * .335f;
            f.box({0, 0, z}, {.94f, .54f, .022f}, glulam);
            for (float s : {-1.f, 1.f}) {
                Rng rng(seed.child("shelf", j * 2 + (s > 0)));
                for (float u = -.46f; u < .42f;) {
                    float w = rng.range(.022f, .058f), h = rng.range(.19f, .29f), d = rng.range(.15f, .21f), tint = rng.range(-.8f, .8f);
                    int hue = rng.range_int(0, 5);
                    if (rng.chance(.045f)) u += rng.range(.05f, .16f);
                    if (u + w > .47f) break;
                    f.box({u + w / 2, s * (.255f - d / 2), z + .011f + h / 2}, {w - .002f, d, h}, spines[hue], 0, tint);
                    u += w;
                }
            }
        }
        return repeat(std::move(p));
    }
    size_t chair() {
        Prototype p;
        p.name = "Reading chair";
        Frame f{p.meshes.emplace_back(), inside};
        f.box({0, 0, .45f}, {.44f, .43f, .04f}, glulam, .015f);
        f.local(at(0, -.21f, .72f) * Mat4::rotation_x(.14f)).box({}, {.43f, .03f, .3f}, glulam, .012f);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f}) f.rod({s * .2f, t * .19f, 0}, {s * .18f, t * .18f, t < 0 ? .72f : .44f}, .014f, bronze, 8);
        return repeat(std::move(p));
    }

    void interior() {
        auto f = group("Floors, balcony and stair", inside);
        f.box({0, -.15f, floorZ - .16f}, {2 * x - .6f, 2 * y - .9f, .3f}, carpet);
        f.box({(split + glassX) / 2, 5.4f, floorZ + .004f}, {glassX - split - .2f, 3.8f, .012f}, stone);
        constexpr float edge = 2.9f;
        f.box({0, (edge - y + .3f) / 2, upper - .15f}, {2 * x - .7f, edge + y - .3f, .34f}, white, .01f);
        f.box({0, (edge - y + .3f) / 2, upper + .03f}, {2 * x - .7f, edge + y - .4f, .02f}, carpet);
        f.box({split - 4.7f, 5.4f, upper - .15f}, {8.7f, 4.7f, .34f}, white, .01f);
        f.box({split - .3f, 0, 3.3f}, {.14f, 2 * y - 1, 5.8f}, cedar, 0, -.2f);
        f.box({0, -7.0f, 3.5f}, {2 * x - 1, .1f, 6}, white, 0, -.25f);
        // Glass balustrade with a steel rail along the balcony.
        for (int i = 0; i < 9; ++i) f.as(panes).offset(split + .9f + i * 1.5f, edge + .02f, upper + .06f).pane(1.44f, .95f, railing);
        f.rod({split + .1f, edge + .02f, upper + 1.08f}, {glassX - .4f, edge + .02f, upper + 1.08f}, .025f, steel);
        for (int i = 0; i < 4; ++i) {
            float u = split + 1.6f + i * 3.8f;
            f.rod({u, edge - .5f, floorZ}, {u, edge - .5f, soffit(edge) - .1f}, .16f, white, 28);
        }
        // Open stair up to the balcony.
        for (int i = 0; i < 22; ++i) {
            float t = (i + .5f) / 22;
            f.box({split + 1.2f + 5.6f * t, edge + .85f, floorZ + (upper - floorZ) * t}, {.32f, 1.3f, .05f}, glulam, .008f);
        }
        for (float e : {.18f, 1.52f}) f.bar({split + 1, edge + e, floorZ - .1f}, {split + 6.9f, edge + e, upper}, .05f, .28f, white);

        size_t stack = bookcase(), seat = chair();
        for (int level = 0; level < 2; ++level) {
            float z = level ? upper + .04f : floorZ;
            // Ranges run parallel to the glass, so the spines face the plaza.
            for (int k = 0; k < 4; ++k)
                for (int row = 0; row < 12; ++row) {
                    if (row == 4 || row == 8) continue;
                    Rng rng(seed.child("case", level * 64 + row * 4 + k));
                    float t = rng.range(.85f, 1.1f);
                    InstanceState st;
                    st.tint_scale = Vec3(t);
                    out.instances[stack].add(at(split + .9f + row * 1.05f, (level ? 1.9f : -.4f) - k * 1.35f, z) * Mat4::rotation_z(rng.chance(.5f) ? 0 : kPi), st);
                }
            for (int row = 0; row < 4; ++row)
                for (int k = 0; k < 10; ++k) out.instances[stack].add(at(-10.4f + row * 1.9f, 5.9f - k * 1.05f, z) * Mat4::rotation_z(k ? kHalfPi : 0));
        }
        // Ranges close enough to the glazing for low sun to reach the spines.
        for (int i = 0; i < 8; ++i) {
            bool display = i > 5;
            Rng rng(seed.child("window range", i));
            InstanceState st;
            st.tint_scale = Vec3(rng.range(.9f, 1.15f));
            Vec3 p = display ? Vec3{1.5f + (i - 6) * 1.02f, 5.7f, floorZ} : Vec3{5.1f + i * 1.02f, 3.75f, floorZ};
            out.instances[stack].add(at(p.x, p.y, p.z) * Mat4::rotation_z(i % 2 ? kPi : 0), st);
        }
        for (int i = 0; i < 3; ++i) {
            float u = 5.2f + i * 2.35f, v = 5.4f;
            f.box({u, v, floorZ + .74f}, {1.7f, .95f, .045f}, glulam, .012f);
            for (float s : {-1.f, 1.f}) {
                f.box({u + s * .72f, v, floorZ + .36f}, {.05f, .8f, .72f}, bronze, .006f);
                for (float t : {-.42f, .42f}) {
                    Rng rng(seed.child("seat", i * 4 + (s > 0) * 2 + (t > 0)));
                    float yaw = (s > 0 ? kPi : 0) + rng.range(-.3f, .3f);
                    out.instances[seat].add(at(u + t, v - s * .72f, floorZ) * Mat4::rotation_z(yaw));
                }
            }
            for (int k = 0; k < 4; ++k) f.as(books).box({u - .5f + k * .33f, v + .12f * ((k * 5) % 3 - 1), floorZ + .785f}, {.2f, .27f, .04f}, spines[(i + k * 2) % 6], .004f);
            // Drum pendants hang on long flex from the ridge beams.
            float top = soffit(v), low = 4.0f + .35f * (i % 2);
            f.rod({u, v, low + .3f}, {u, v, top}, .006f, dark, 6);
            append_mesh(f.m, geom_ops::make_hollow_cylinder(.34f, .36f, .34f, 32, 1, white, inside), f.xf * at(u, v, low));
        }
        f.box({.4f, .9f, floorZ + .55f}, {2.6f, .8f, 1.1f}, cedar, .02f);
        f.box({.4f, .9f, floorZ + 1.12f}, {2.8f, .95f, .05f}, stone, .01f);
    }

    void site() {
        Rect yard{{-15.4f, -11.6f}, {15.4f, 16.8f}};
        grade(yard, 5);
        Rect terrace{{-5.2f, y - .7f}, {x + .6f, 12}}, plaza{{-5.2f, 12.9f}, {x + .6f, 16.6f}}, landing{{-12.6f, 12.9f}, {-5.2f, 14.6f}};
        auto scuff = [=, this](Vec3 p) {
            float gum = smoothstep(.44f, .6f, gradient_noise(phase + p * 6.1f)), damp = smoothstep(.05f, .5f, gradient_noise(phase + p * .7f));
            return saturate(.4f * gum + .3f * damp);
        };
        pavement("Entry terrace", terrace, floorZ, .75f, cast, scuff);
        pavement("Lower plaza", plaza, .045f, .3f, cast, scuff);
        pavement("Ramp landing", landing, .045f, .3f, cast, scuff);
        auto f = group("Plaza steps", steps);
        constexpr int risers = 3;
        float w = terrace.hi.x - terrace.lo.x;
        for (int i = 0; i < risers; ++i)
            for (int k = 0; k < 11; ++k) {
                float z = floorZ - i * floorZ / risers, tint = .6f * (value_noise({i * 2.3f, k * 1.7f, 8}) - .5f);
                f.box({terrace.lo.x + (k + .5f) * w / 11, 12.17f + i * .34f, z - .17f + .003f}, {w / 11 - .005f, .37f, .34f}, granite, .012f, tint);
                f.box({terrace.lo.x + (k + .5f) * w / 11, 12.31f + i * .34f, z + .005f}, {w / 11 - .03f, .045f, .004f}, dark);
            }
        // Ramp along the stack wing, with kerbs and a stainless rail.
        auto r = group("Access ramp", steps);
        Vec3 a{terrace.lo.x, 10.9f, floorZ - .1f}, b{-12.4f, 10.9f, -.06f};
        r.bar(a, b, 1.7f, .2f, cast);
        r.box({-12.5f, 12, -.06f}, {1.7f, 3.9f, .2f}, cast, .012f);
        for (float s : {-1.f, 1.f}) {
            r.bar(a + Vec3{0, s * .9f, .1f}, b + Vec3{0, s * .9f, .1f}, .16f, .5f, granite);
            for (float h : {1.05f, .72f}) r.as(furniture).rod(a + Vec3{0, s * .9f, h}, b + Vec3{0, s * .9f, h}, .021f, steel);
            for (int k = 0; k <= 5; ++k) {
                Vec3 q = lerp(a, b, k / 5.f) + Vec3{k == 5 ? .06f : k ? 0 : -.06f, s * .9f, .2f};
                r.as(furniture).rod(q, q + Z * .85f, .019f, steel);
            }
        }
        for (float u : {-1.6f, 5.6f}) {
            float px = u < 0 ? -.9f : u;
            for (float h : {.92f, .6f}) f.as(furniture).bar({px, 11.95f, floorZ + h}, {px, 13.05f, .05f + h}, .04f, .04f, steel);
            for (float t : {0.f, 1.f}) f.as(furniture).rod({px, 12 + t, lerpf(floorZ, 0, t)}, {px, 12 + t, lerpf(floorZ, 0, t) + .92f}, .02f, steel);
        }
        furnishings(plaza);

        std::vector<Rect> beds{{{-x, y + .05f}, {-5.4f, y + 1.5f}}, {{x + .05f, -7.5f}, {x + 1.3f, 6.8f}}};
        for (auto& q : beds) bed(group("Planting bed", shrubs), q);
        size_t sedge = grasses(), laurel = shoots("cherry_laurel", {.034f, .066f, .022f}, .075f, 18, .17f);
        for (int i = 0; i < 26; ++i) {
            Rng rng(seed.child("sedge", i));
            float u = -x + .4f + (i / 2) * .5f + rng.range(-.1f, .1f), v = y + .45f + (i % 2) * .6f + rng.range(-.1f, .1f), s = rng.range(.75f, 1.2f), yaw = rng.range(0, kTwoPi);
            out.instances[sedge + i % 3].add(at(u, v, .03f) * Mat4::rotation_z(yaw) * Mat4::scale(s * (1 - .7f * env.burn_severity)));
        }
        for (int i = 0; i < 11; ++i) {
            Rng rng(seed.child("laurel", i));
            float q = rng.range(.42f, .55f), h = rng.range(.7f, .95f);
            shrub(seed.child("hedge", i), laurel, {x + .7f, -6.9f + i * 1.3f, .02f}, {q, q, h}, int(150 * (1 - .8f * env.burn_severity)));
        }
        float held = smoothstep(.1f, .24f, env.season) * (1 - smoothstep(.8f, .94f, env.season)) * (1 - env.burn_severity) * (1 - .4f * env.wind_damage);
        size_t locust = shoots("honeylocust_leaf", lerp({.06f, .1f, .028f}, {.42f, .28f, .03f}, smoothstep(.62f, .76f, env.season)), .075f, 20, .22f);
        tree(seed.child("locust", 0), locust, {-10.6f, 15.6f, 0}, 5.4f, 1.6f, held);
        tree(seed.child("locust", 1), locust, {10.9f, 14.8f, .04f}, 5.2f, 1.5f, held);
        // Iron grate round the plaza tree.
        auto g = group("Tree grate", furniture, at(10.9f, 14.8f, .046f));
        for (int k = 2; k < 9; ++k) append_mesh(g.m, geom_ops::make_hollow_cylinder(.08f * k, .08f * k + .045f, .012f, 40, 1, fascia, furniture), g.xf);
        std::vector<Rect> clearings{{{-x - .1f, -y - .1f}, {x + .1f, y}}, terrace, plaza, landing, {{-5.3f, 12}, {x + .6f, 13}},
                                    {{-13.4f, 9.9f}, {-5.2f, 14}}, {{-7, -10.8f}, {-2.8f, -y}}, beds[0], beds[1]};
        lawn(yard, 12, clearings);
    }
    size_t grasses() {
        size_t first = out.instances.size();
        for (int k = 0; k < 3; ++k) {
            Prototype p;
            p.name = "Fountain sedge";
            p.curves.resize(2);
            p.curves[0].material = mat_id(B::LiveGrass);
            p.curves[1].material = mat_id(B::DryGrass);
            for (auto& c : p.curves) c.part = shrubs;
            float straw = .22f + .5f * std::max(smoothstep(.7f, .95f, env.season), 1 - smoothstep(.05f, .2f, env.season));
            for (int j = 0; j < 260; ++j) {
                Rng rng(seed.child("sedge blade", k).child(j));
                Vec2 d = rng.disk();
                float h = rng.range(.4f, .8f), w = rng.range(.0022f, .005f), tint = rng.range(-1, 1);
                bool dry = rng.chance(straw);
                Vec3 root{.1f * d.x, .1f * d.y, -.02f}, bow{d.x * .5f, d.y * .5f, 0};
                p.curves[dry].add_strand({root, root + Z * (h * .5f) + bow * .14f, root + Z * (h * .85f) + bow * .45f, root + Z * (h * .8f) + bow},
                                         {w, w, w * .7f, .0002f}, tint);
            }
            repeat(std::move(p));
        }
        return first;
    }
    void furnishings(Rect plaza) {
        auto f = group("Benches, racks and book return", furniture);
        for (float u : {1.4f, 6.8f}) {
            for (float s : {-1.f, 1.f}) f.box({u + s * .85f, 15.6f, .24f}, {.3f, .5f, .4f}, granite, .02f);
            for (int k = 0; k < 5; ++k) f.box({u, 15.4f + k * .1f, .47f}, {2.3f, .085f, .05f}, cedar, .01f, .3f * ((k * 7) % 3 - 1));
        }
        for (int i = 0; i < 4; ++i) {
            float u = plaza.lo.x + .8f + i * .7f;
            for (float s : {-1.f, 1.f}) f.rod({u, 15.4f + s * .28f, -.1f}, {u, 15.4f + s * .28f, .85f}, .024f, steel, 14);
            f.rod({u, 15.12f, .85f}, {u, 15.68f, .85f}, .024f, steel, 14);
        }
        auto drop = f.offset(-4.2f, y + .75f, floorZ);
        drop.box({0, 0, .65f}, {.75f, .7f, 1.3f}, spines[1], .03f);
        drop.box({0, .36f, .98f}, {.5f, .04f, .14f}, steel, .012f);
        drop.box({0, .355f, .5f}, {.6f, .02f, .55f}, spines[1], .01f, -.4f);
        f.offset(7.9f, y + 3.3f, floorZ).turned(std::array<Vec2, 4>{{{.23f, 0}, {.25f, .04f}, {.25f, .82f}, {.17f, .9f}}}, fascia, 24);
    }

    void build() {
        auto f = group("Footings", footing);
        f.box({0, 0, -.35f}, {2 * x + .05f, 2 * y + .05f, 1}, concrete);
        stackWing();
        readingRoom();
        interior();
        roofing();
        site();
        complete(4.2f, 38, 1100000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "municipal_library";
    out.category = "building.civic";
    Library(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("municipal_library", "building.civic",
                    "Two-storey civic library with glazed double-height reading room, cedar soffits and standing-seam roof",
                    generate)
