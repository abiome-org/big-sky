#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
using Kind = CutoutVolume::Kind;
using geom_ops::append_mesh;

constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1, 1};

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
Mat4 at(Vec3 p) { return Mat4::translation(p); }

struct Bolt {
    Mat4 xf;
    PartId part;
};

// Shop floor for one mesh. Members are placed in the local frame, so an
// assembly can be drawn upright and then tilted or mirrored as a whole.
struct Fab {
    Mesh& mesh;
    PartId part;
    std::vector<Bolt>& bolts;
    Mat4 frame{};

    Fab local(const Mat4& xf) const { return {mesh, part, bolts, frame * xf}; }
    Fab as(PartId id) const { return {mesh, id, bolts, frame}; }
    Fab facing(Vec3 p, Vec3 dir) const {
        auto f = Basis::from_normal(normalize(dir));
        return local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p));
    }
    // X runs from a to b, Z stays as close to `up` as the member allows.
    Fab along(Vec3 a, Vec3 b, Vec3 up = Z) const {
        Vec3 u = normalize(b - a);
        if (std::abs(dot(u, normalize(up))) > .999f) up = std::abs(u.x) < .9f ? X : Y;
        Vec3 v = normalize(cross(up, u));
        return local(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f));
    }
    void add(const Mesh& m, const Mat4& xf = {}, float tint = 0) const { append_mesh(mesh, m, frame * xf, tint); }
    void box(Vec3 p, Vec3 size, Mat mat, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), at(p), tint);
    }
    void beam(Vec3 a, Vec3 b, float w, float h, Mat mat, Vec3 up = Z, float bevel = 0, float tint = 0) const {
        along(a, b, up).box({}, {length(b - a), w, h}, mat, bevel, tint);
    }
    // Rolled L section with its heel on the line from a to b.
    void angle(Vec3 a, Vec3 b, float leg, Mat mat, Vec3 up = Z, float hand = 1) const {
        auto s = along(a, b, up);
        float run = length(b - a), t = std::max(.005f, leg * .1f);
        s.box({0, 0, -leg * .5f}, {run, t, leg}, mat);
        s.box({0, hand * leg * .5f, -t * .5f}, {run, leg, t}, mat);
    }
    void drum(float r0, float r1, float lo, float hi, Mat mat, int n = 24) const {
        add(geom_ops::make_cylinder(r0, r1, hi - lo, n, 1, mat, part), at({0, 0, lo}));
    }
    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 10) const {
        facing(a, b - a).drum(r, r, 0, length(b - a), mat, n);
    }
    // Revolve (radius, height) stations about Z, counterclockwise from the
    // bottom. Facets blend unless the profile turns sharply.
    void lathe(const std::vector<Vec2>& p, Mat mat, int n = 32) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        std::vector<Vec2> facet(p.size() - 1);
        for (size_t j = 0; j + 1 < p.size(); ++j) {
            Vec2 d = p[j + 1] - p[j];
            float l = std::max(1e-7f, length(d));
            facet[j] = {d.y / l, -d.x / l};
        }
        float run = 0;
        for (size_t j = 0; j + 1 < p.size(); ++j) {
            float step = length(p[j + 1] - p[j]);
            for (size_t e : {size_t(0), size_t(1)}) {
                Vec2 q = p[j + e], normal = facet[j];
                size_t other = e ? j + 1 : j - 1;
                if (other < facet.size() && dot(facet[other], normal) > .72f) normal = normal + facet[other];
                for (int i = 0; i <= n; ++i) {
                    Vec3 d = radial(i == n ? 0 : kTwoPi * i / n);
                    m.positions.push_back(d * q.x + Z * q.y);
                    m.normals.push_back(normalize(d * normal.x + Z * normal.y));
                    m.uvs.push_back({float(i) / n, run + e * step});
                }
            }
            run += step;
            uint32_t base = m.positions.size() - 2 * (n + 1);
            for (int i = 0; i < n; ++i) {
                uint32_t a = base + i, b = a + 1, d = a + n + 1, c = d + 1;
                if (p[j].x > 0) m.indices.insert(m.indices.end(), {a, b, c});
                if (p[j + 1].x > 0) m.indices.insert(m.indices.end(), {a, c, d});
            }
        }
        geom_ops::compute_tangents(m);
        add(m);
    }
    // Rings along a polyline whose stations are already smooth.
    void hose(const std::vector<Vec3>& path, float r, Mat mat, int n = 12) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        bool closed = length(path.front() - path.back()) < 1e-5f;
        Vec3 u;
        float run = 0;
        for (size_t j = 0; j < path.size(); ++j) {
            Vec3 d = normalize(path[std::min(j + 1, path.size() - 1)] - path[j ? j - 1 : 0]);
            if (closed && (j == 0 || j + 1 == path.size())) d = normalize(path[1] - path[path.size() - 2]);
            u = j ? normalize(u - d * dot(u, d)) : Basis::from_normal(d).tangent;
            Vec3 v = cross(d, u);
            if (j) run += length(path[j] - path[j - 1]);
            for (int i = 0; i <= n; ++i) {
                Vec3 q = radial(i == n ? 0 : kTwoPi * i / n);
                Vec3 normal = u * q.x + v * q.y;
                m.positions.push_back(path[j] + normal * r);
                m.normals.push_back(normal);
                m.uvs.push_back({float(i) / n, run});
                if (!j || i == n) continue;
                uint32_t c = m.positions.size() - 1, a = c - n - 1;
                m.indices.insert(m.indices.end(), {a, a + 1, c + 1, a, c + 1, c});
            }
        }
        geom_ops::compute_tangents(m);
        add(m);
        if (closed) return;
        facing(path.front(), path.front() - path[1]).drum(r, r * .92f, -.001f, .002f, mat, n);
        facing(path.back(), path.back() - path[path.size() - 2]).drum(r, r * .92f, -.001f, .002f, mat, n);
    }
    void torus(float major, float minor, Mat mat, int n = 40, int k = 8) const {
        std::vector<Vec3> path;
        for (int i = 0; i <= n; ++i) path.push_back(radial(i == n ? 0 : kTwoPi * i / n) * major);
        hose(path, minor, mat, k);
    }
    // Straight runs joined by circular bends of the given center radius.
    void pipe(const std::vector<Vec3>& p, float r, Mat mat, float bend = 0, int n = 16) const {
        if (bend <= 0) bend = r * 2.6f;
        std::vector<Vec3> path{p.front()};
        for (size_t i = 1; i + 1 < p.size(); ++i) {
            Vec3 a = normalize(p[i] - p[i - 1]), b = normalize(p[i + 1] - p[i]);
            float turn = std::acos(clampf(dot(a, b), -1, 1));
            if (turn < .01f) continue;
            float room = .49f * std::min(length(p[i] - p[i - 1]), length(p[i + 1] - p[i]));
            float cut = std::min(bend * std::tan(turn * .5f), room);
            float radius = cut / std::tan(turn * .5f);
            Vec3 inward = normalize(b - a * dot(a, b)), axis = normalize(cross(a, b));
            Vec3 hub = p[i] - a * cut + inward * radius;
            int steps = std::max(3, int(std::ceil(turn / .2f)));
            for (int k = 0; k <= steps; ++k)
                path.push_back(hub + Mat4::rotation_axis(axis, turn * k / steps).transform_vector(-inward * radius));
        }
        path.push_back(p.back());
        hose(path, r, mat, n);
    }
    void bolt(Vec3 p, Vec3 normal, float size = 1) const {
        auto f = Basis::from_normal(normalize(normal));
        bolts.push_back({frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::scale(size), part});
    }
};

// A finished ground surface sampled in the asset frame: height, reflectance
// and wetness. Fading to the surrounding soil hides the edge of the mesh.
struct Soil {
    float z;
    Vec4 rgbnir;
    float moisture = 0;
};

Vec4 blend(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }

// The mesh dips under the graded pad only after its color has reached the
// surrounding soil, so the line where the two surfaces cross is invisible.
Soil feather(Vec4 around, Soil s, float inside) {
    return {lerpf(-.014f, std::max(s.z, .004f), smoothstep(0, .5f, inside)),
            blend(around, s.rgbnir, smoothstep(.4f, 1, inside)), s.moisture * smoothstep(.4f, 1, inside)};
}

struct Site {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    Vec3 offset;
    float wear;
    std::vector<Bolt> bolts{};

    Site(AssetGeometry& asset, Seed root, const EnvState& state)
        : out(asset), seed(root), env(state), offset(Rng(root.child("exposure")).unit_sphere() * 29),
          wear(.45f * state.age + .55f * state.weathering) {}

    float noise(Vec3 p, float scale, int octaves = 3) const { return fbm(offset + p * scale, octaves); }

    Mat finish(const char* name, B base, Vec3 rgb, float nir, float roughness, float metallic = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = roughness;
        m.metallic = metallic;
        m.coat_weight = coat;
        m.coat_roughness = roughness * .6f;
        if (metallic < .3f) m.anisotropy = 0;
        if (base == B::DefaultNeutral) {
            m.roughness_variation = .08f;
            m.moisture_darkening = .12f;
            m.weathering_tint = rgb * .45f + Vec3{.05f, .038f, .024f};
        }
        return out.custom_materials.register_material(m);
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.instances.size();
        uint32_t proto = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = proto;
        return id;
    }

    Mesh mesh(const char* name, PartId part, Mat mat) const {
        Mesh m;
        m.name = name;
        m.default_part = part;
        m.default_material = mat;
        return m;
    }

    // Dust, rain streaks and splash-back vary per member and per metre.
    void weather(Mesh& m, float amount, float splash = .3f, float tone = .5f) const {
        geom_ops::ensure_attrs(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            auto& a = m.attrs[i];
            float n = noise(p, 2.3f), mud = smoothstep(splash, 0, p.z + .3f * splash * noise(p, 9, 2));
            a.color_jitter = clampf(a.color_jitter + tone * n, -1, 1);
            a.wear = saturate(wear * (amount + .6f * n) + mud * .75f);
            a.moisture = .3f * env.moisture * mud;
        }
    }

    void fasteners(Mat steel, Mat rust) {
        Prototype p;
        p.name = "Hex bolt and washer";
        Mesh m = mesh("Bolt", 0, steel);
        std::vector<Bolt> none;
        Fab f{m, 0, none};
        f.drum(.017f, .017f, 0, .0025f, steel, 14);
        f.drum(.0125f, .0125f, .0025f, .013f, steel, 6);
        f.drum(.007f, .006f, .013f, .022f, steel, 8);
        p.meshes.push_back(std::move(m));
        auto id = prototype(std::move(p));
        for (auto& b : bolts) {
            InstanceState st;
            st.part_override = b.part;
            float n = value_noise(offset + Vec3{b.xf.m[3], b.xf.m[7], b.xf.m[11]} * 13);
            if (n < wear * .62f) st.material_override = rust;
            st.tint_scale = Vec3(.72f + .4f * n);
            out.instances[id].add(b.xf, st);
        }
    }

    void grade(Vec3 center, Vec2 half, float level, float blend, Kind kind = Kind::FlattenPad, Mat surface = 0,
               Vec3 axis = X) {
        CutoutVolume c;
        c.kind = kind;
        c.center = center;
        c.axis_x = axis;
        c.axis_y = cross(Z, axis);
        c.half_extents = {half.x, half.y, 1};
        c.target_z = level;
        c.blend_width = blend;
        c.surface_material = surface;
        out.cutouts.push_back(c);
    }

    template <class F>
    void ground(const char* name, PartId part, Mat mat, Vec2 lo, Vec2 hi, int nx, int ny, F sample) {
        Mesh m = mesh(name, part, mat);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float x = lerpf(lo.x, hi.x, float(i) / nx), y = lerpf(lo.y, hi.y, float(j) / ny);
                Soil s = sample(x, y);
                m.positions.push_back({x, y, s.z});
                m.uvs.push_back({x, y});
                m.vertex_albedo.push_back(s.rgbnir);
                SurfaceAttrs a;
                a.moisture = saturate(s.moisture);
                a.color_jitter = .7f * gradient_noise(offset + Vec3{x, y, 0} * 2.37f);
                m.attrs.push_back(a);
                if (i == nx || j == ny) continue;
                uint32_t a0 = j * (nx + 1) + i, b = a0 + 1, d = a0 + nx + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a0, b, c, a0, c, d});
            }
        geom_ops::compute_tangents(m);
        out.meshes.push_back(std::move(m));
    }

    // Angular clasts, unit radius. Returns the first of `count` groups.
    uint32_t stones(const char* name, PartId part, Mat mat, int count, int subdivisions) {
        uint32_t first = out.instances.size();
        for (int i = 0; i < count; ++i) {
            Seed s = seed.child(name, i);
            RockOptions o;
            o.part = part;
            o.material = mat;
            o.subdivisions = subdivisions;
            o.fracture_strength = .4f;
            Prototype p;
            p.name = name;
            p.meshes.push_back(geom_ops::make_displaced_rock(s, Vec3(1), o));
            prototype(std::move(p));
        }
        return first;
    }

    void stone(uint32_t first, int count, Rng& rng, Vec3 p, float size, Vec3 tint = Vec3(1), float wet = 0) {
        float yaw = rng.uniform() * kTwoPi, tilt = rng.range(-.35f, .35f);
        float sy = size * rng.range(.55f, 1.f), sz = size * rng.range(.4f, .8f);
        InstanceState st;
        st.tint_scale = tint * rng.range(.6f, 1.15f);
        st.moisture = wet;
        out.instances[first + rng.range_int(0, count - 1)].add(
            at(p) * Mat4::rotation_z(yaw) * Mat4::rotation_y(tilt) * Mat4::scale({size, sy, sz}), st);
    }

    // Bunchgrass tufts about 30 cm tall at unit scale.
    uint32_t tussocks(PartId part, int count, float straw, int blades = 80) {
        uint32_t first = out.instances.size();
        for (int i = 0; i < count; ++i) {
            Seed tuft = seed.child("tussock", i);
            CurveSet live, dry;
            live.name = "Blades";
            dry.name = "Cured blades";
            live.material = mat_id(B::LiveGrass);
            dry.material = mat_id(B::DryGrass);
            live.part = dry.part = part;
            for (int j = 0; j < blades; ++j) {
                Rng r(tuft.child("blade", j));
                Vec2 v = r.disk();
                Vec3 lean{v.x, v.y, 0};
                float h = r.range(.14f, .36f), w = r.range(.0011f, .0026f), edge = length(v);
                float droop = edge * edge * r.range(.4f, .95f);
                auto point = [&](float t) {
                    return lean * (.075f + h * (.2f + .7f * t) * t) + Z * (h * (t - droop * t * t * t)) +
                           X * (.03f * t * t);
                };
                auto& set = r.chance(straw) ? dry : live;
                float tint = r.range(-1, 1);
                set.add_strand({point(0), point(.35f), point(.7f), point(1)}, {w, w, w * .7f, .0001f}, tint);
            }
            for (int j = 0; j < 5; ++j) {
                Rng r(tuft.child("culm", j));
                float azimuth = r.uniform() * kTwoPi, reach = r.range(.03f, .13f);
                Vec3 dir = radial(azimuth) * reach;
                Vec3 tip = dir + Z * r.range(.32f, .5f);
                dry.add_strand({dir * .2f, tip * .55f, tip, tip * 1.09f, tip * 1.17f},
                               {.001f, .0009f, .0007f, .0034f, .0002f}, .2f);
            }
            Prototype p;
            p.name = "Bunchgrass";
            p.curves.push_back(std::move(live));
            p.curves.push_back(std::move(dry));
            prototype(std::move(p));
        }
        return first;
    }

    void tuft(uint32_t first, int count, Rng& rng, Vec3 p, float size, Vec3 tint = Vec3(1)) {
        float yaw = rng.uniform() * kTwoPi, tall = size * (1 - .6f * env.snow_load) * (1 - .8f * env.burn_severity);
        InstanceState st;
        st.tint_scale = tint * rng.range(.62f, 1.08f);
        out.instances[first + rng.range_int(0, count - 1)].add(
            at(p - Z * .02f * size) * Mat4::rotation_z(yaw) * Mat4::scale({size, size, tall}), st);
    }
};

// Single-stroke capitals on a 4 x 6 grid, listed as pen-down polylines.
struct Glyph {
    char letter;
    std::vector<std::vector<Vec2>> strokes;
};

const std::vector<Glyph>& alphabet() {
    static const std::vector<Glyph> glyphs{
        {'A', {{{0, 0}, {2, 6}, {4, 0}}, {{.8f, 2.2f}, {3.2f, 2.2f}}}},
        {'D', {{{0, 0}, {0, 6}, {2.4f, 6}, {4, 4.4f}, {4, 1.6f}, {2.4f, 0}, {0, 0}}}},
        {'E', {{{4, 0}, {0, 0}, {0, 6}, {4, 6}}, {{0, 3.1f}, {3, 3.1f}}}},
        {'I', {{{2, 0}, {2, 6}}}},
        {'L', {{{0, 6}, {0, 0}, {3.8f, 0}}}},
        {'M', {{{0, 0}, {0, 6}, {2, 2.6f}, {4, 6}, {4, 0}}}},
        {'N', {{{0, 0}, {0, 6}, {4, 0}, {4, 6}}}},
        {'O', {{{1.3f, 0}, {0, 1.4f}, {0, 4.6f}, {1.3f, 6}, {2.7f, 6}, {4, 4.6f}, {4, 1.4f}, {2.7f, 0}, {1.3f, 0}}}},
        {'R', {{{0, 0}, {0, 6}, {2.8f, 6}, {4, 5}, {4, 3.9f}, {2.8f, 3}, {0, 3}}, {{2.2f, 3}, {4, 0}}}},
        {'S', {{{0, .9f}, {1.1f, 0}, {2.9f, 0}, {4, 1.1f}, {4, 2.2f}, {2.9f, 3}, {1.1f, 3.2f}, {0, 4}, {0, 5}, {1.1f, 6}, {2.9f, 6}, {4, 5.1f}}}},
        {'W', {{{0, 6}, {1, 0}, {2, 4}, {3, 0}, {4, 6}}}}};
    return glyphs;
}

// Distance from p to a line of text, in units of the cap height.
float lettering(Vec2 p, const std::string& text) {
    float best = 1e6f, cursor = 0;
    for (char c : text) {
        for (auto& g : alphabet()) {
            if (g.letter != c) continue;
            for (auto& s : g.strokes)
                for (size_t i = 0; i + 1 < s.size(); ++i) {
                    Vec2 a = s[i] / 6 + Vec2{cursor, 0}, b = s[i + 1] / 6 + Vec2{cursor, 0};
                    float t = saturate(dot(p - a, b - a) / dot(b - a, b - a));
                    best = std::min(best, length(p - a - (b - a) * t));
                }
        }
        cursor += c == ' ' ? .5f : .92f;
    }
    return best;
}

float textWidth(const std::string& text) {
    float w = 0;
    for (char c : text) w += c == ' ' ? .5f : .92f;
    return w - .25f;
}

// Direct-stroke water-pumping windmill on a four-post angle-iron tower.
struct Windpump {
    Site site;
    AssetGeometry& out;
    float total, wheel, hub, cap, foot, neck, yaw;
    int blades;
    Mat zinc, sheet, angle, rust, wood, rodWood, iron, vanePaint, concrete, white, water;
    PartId legs, brace, deck, rotor, head, vane, pump, trough, piers, pool, apron, stone, grass;

    Windpump(AssetGeometry& asset, Seed seed, const AssetParams& params, const EnvState& env)
        : site(asset, seed, env), out(asset) {
        total = clampf(params.get_float("height", 11), 7, 16);
        wheel = .5f * clampf(params.get_float("rotor_diameter", 2.8f), 1.8f, 4.3f);
        blades = int(clampf(params.get_float("blades", 18), 12, 24));
        yaw = deg_to_rad(params.get_float("wind_azimuth_deg", 122));
        hub = total - wheel;
        cap = hub - .42f;
        foot = 1.18f * total / 11;
        neck = .13f;

        legs = out.register_part("Angle-iron corner posts", "windmill.tower");
        brace = out.register_part("Girts, X-braces and ladder", "windmill.bracing");
        deck = out.register_part("Service platform", "windmill.platform");
        rotor = out.register_part("Multi-blade wheel", "windmill.rotor");
        head = out.register_part("Gearbox and mast", "windmill.gearbox");
        vane = out.register_part("Tail vane", "windmill.vane");
        pump = out.register_part("Pump rod, standard and wellhead", "windmill.pump");
        trough = out.register_part("Stock trough", "structure.trough");
        piers = out.register_part("Concrete piers and well slab", "structure.foundation");
        pool = out.register_part("Trough water", "water.tank");
        apron = out.register_part("Trampled apron", "terrain.soil");
        stone = out.register_part("Gravel", "terrain.rock");
        grass = out.register_part("Range grasses", "vegetation.grass");

        float w = site.wear;
        zinc = site.finish("mill_galvanized", B::GalvanizedSteel, lerp({.46f, .475f, .48f}, {.31f, .305f, .29f}, w),
                           .34f, .42f + .18f * w, .6f);
        sheet = site.finish("mill_blade_sheet", B::GalvanizedSteel, lerp({.52f, .535f, .54f}, {.4f, .4f, .385f}, w),
                            .4f, .4f + .14f * w, .58f);
        angle = site.finish("mill_angle_iron", B::GalvanizedSteel, lerp({.38f, .39f, .39f}, {.235f, .215f, .19f}, w),
                            .28f, .52f + .16f * w, .46f);
        rust = mat_id(B::RustedSteel);
        wood = mat_id(B::WeatheredTimber);
        rodWood = site.finish("mill_pump_rod", B::WeatheredTimber, lerp({.21f, .07f, .035f}, {.2f, .135f, .09f}, w), .3f, .78f);
        iron = site.finish("mill_cast_iron", B::RustedSteel, lerp({.05f, .075f, .055f}, {.105f, .055f, .032f}, w), .13f, .7f, .15f);
        vanePaint = site.finish("mill_vane_sheet", B::GalvanizedSteel, {.5f, .5f, .48f}, .45f, .5f, .3f);
        white = site.finish("mill_vane_tip", B::DefaultNeutral, {.5f, .49f, .45f}, .55f, .5f);
        // Arid piers stay dusty; the cast-concrete shader would grow moss here.
        auto cement = out.custom_materials.get(mat_id(B::WeatheredConcrete));
        cement.name = "mill_dry_concrete";
        cement.micro_detail = MicroDetailType::LimeMortar;
        cement.bump_scale = 60;
        concrete = out.custom_materials.register_material(cement);
        auto pond = out.custom_materials.get(mat_id(B::ShallowWater));
        pond.name = "mill_trough_water";
        pond.reflectance = Spectrum12::from_rgb_and_nir({.022f, .034f, .013f}, .012f);
        pond.transmittance = Spectrum12::from_rgb_and_nir({.32f, .42f, .2f}, .03f);
        water = out.custom_materials.register_material(pond);
        if (env.snow_load > .35f && env.season < .2f) water = white;
    }

    Vec3 post(int k, float z) const {
        float t = z / cap, r = lerpf(foot, neck, t);
        return {k & 1 ? r : -r, k & 2 ? r : -r, z};
    }

    void tower(Mesh& m) {
        Fab f{m, legs, site.bolts};
        constexpr int loop[] = {0, 1, 3, 2, 0};
        std::vector<float> level{.12f};
        // Panels shorten toward the top, as the posts converge.
        for (int i = 1; i <= 6; ++i) level.push_back(cap * (1 - std::pow(1 - i / 6.6f, 1.12f)));
        for (int k = 0; k < 4; ++k) {
            Vec3 outward{k & 1 ? 1.f : -1.f, k & 2 ? 1.f : -1.f, 0};
            constexpr float splice[] = {-.35f, .345f, .68f, 1.f};
            for (int j = 0; j < 3; ++j) {
                Vec3 a = post(k, j ? splice[j] * cap : -.35f), b = post(k, splice[j + 1] * cap);
                Vec3 u = normalize(b - a), side = Vec3{0, outward.y, 0}, flat = Vec3{outward.x, 0, 0};
                // Heel faces out with one leg of the angle along each tower face.
                float leg = .07f - .006f * j, t = .007f;
                f.along(a - side * (leg * .5f), b - side * (leg * .5f), flat).box({}, {length(b - a), leg, t}, angle, .002f);
                f.along(a - flat * (leg * .5f), b - flat * (leg * .5f), side).box({}, {length(b - a), leg, t}, angle, .002f);
                if (!j) continue;
                for (float d : {-.09f, -.03f, .03f, .09f}) {
                    f.bolt(a + u * d + flat * .004f - side * .035f, flat, .8f);
                    f.bolt(a + u * d + side * .004f - flat * .035f, side, .8f);
                }
            }
        }
        auto g = f.as(brace);
        for (size_t i = 0; i < level.size(); ++i)
            for (int s = 0; s < 4; ++s) {
                int a = loop[s], b = loop[s + 1];
                Vec3 p = post(a, level[i]), q = post(b, level[i]), normal = normalize(cross(q - p, Z));
                if (i) g.angle(p, q, .046f, angle, Z, dot(cross(Z, normalize(q - p)), normal) > 0 ? -1.f : 1.f);
                for (Vec3 e : {p, q}) g.bolt(lerp(e, (p + q) * .5f, .06f) + normal * .006f, normal, .75f);
                if (i + 1 == level.size()) continue;
                Vec3 r = post(b, level[i + 1]), t = post(a, level[i + 1]);
                // Twisted rod braces cross without touching.
                g.rod(p + normal * .008f, r + normal * .008f, .0062f, angle, 8);
                g.rod(q - normal * .008f, t - normal * .008f, .0062f, angle, 8);
                Vec3 mid = (p + q + r + t) * .25f;
                if (i < 4) g.rod(mid - normal * .012f, mid + normal * .012f, .016f, rust, 8);
            }
        // Ladder rungs climb the face to the right of the pump.
        float top = level.back() - .1f;
        auto rail = [&](float s, float z) {
            Vec3 c = lerp(post(2, z), post(3, z), .5f);
            return Vec3{c.x + s * std::min(.17f, .8f * std::abs(post(3, z).x)), c.y + .035f, z};
        };
        for (float s : sides) g.beam(rail(s, .25f), rail(s, top), .03f, .008f, angle, X);
        for (float z = .4f; z < top; z += .32f) g.rod(rail(-1, z), rail(1, z), .009f, angle, 8);
    }

    void platform(Mesh& m) {
        float z = cap - 1.05f, r = .54f;
        Fab f{m, deck, site.bolts};
        for (float s : sides) {
            f.beam({-r, s * .3f, z - .04f}, {r, s * .3f, z - .04f}, .05f, .07f, wood, Z, .004f);
        }
        for (int i = 0; i < 8; ++i) {
            Rng rng(site.seed.child("plank", i));
            float x = -r + .068f + i * (2 * r - .136f) / 7;
            if (std::abs(x) < .1f) continue;
            if (rng.chance(.35f * site.env.wind_damage)) continue;
            float slip = rng.range(-.02f, .02f), skew = rng.range(-.02f, .02f), tint = rng.range(-.7f, .5f);
            f.local(at({x, slip, z + .014f}) * Mat4::rotation_z(skew)).box({}, {.128f, 2 * r, .028f}, wood, .004f, tint);
        }
    }

    // Local Z of `turret` points upwind, along the wheel shaft.
    void machinery(Mesh& m) {
        Fab f{m, head, site.bolts};
        f.rod({0, 0, cap - 1.6f}, {0, 0, hub - .2f}, .038f, angle, 20);
        f.local(at({0, 0, cap})).lathe({{.0f, -.12f}, {.12f, -.12f}, {.21f, -.02f}, {.215f, .02f}, {.1f, .06f}, {.055f, .13f}, {0, .13f}}, iron, 28);
        Vec3 wind = radial(yaw), side = cross(Z, wind);
        auto turret = f.local(Mat4::from_basis(side, Z, wind, {0, 0, hub}));
        // Oil bath gearcase under a rolled steel helmet.
        turret.box({0, -.13f, -.03f}, {.26f, .2f, .46f}, iron, .045f);
        turret.box({0, -.03f, -.03f}, {.3f, .024f, .5f}, iron, .01f);
        for (float s : sides)
            for (int i = 0; i < 4; ++i) turret.bolt({s * .136f, -.018f, -.21f + .12f * i}, Y, .7f);
        Mesh helmet = site.mesh("Helmet", head, sheet);
        constexpr int nu = 20, nv = 14;
        for (int j = 0; j <= nv; ++j)
            for (int i = 0; i <= nu; ++i) {
                float a = kPi * i / nu, v = 2.f * j / nv - 1;
                float shrink = std::sqrt(std::max(0.f, 1 - std::pow(std::abs(v), 5.f)));
                helmet.positions.push_back({-std::cos(a) * .152f * (.6f + .4f * shrink), -.022f + .31f * std::pow(std::max(0.f, std::sin(a)), .75f) * shrink,
                                            -.03f + .26f * v});
                if (i == nu || j == nv) continue;
                uint32_t q = j * (nu + 1) + i;
                helmet.indices.insert(helmet.indices.end(), {q, q + nu + 2, q + 1, q, q + nu + 1, q + nu + 2});
            }
        helmet.double_sided = true;
        geom_ops::compute_tangents(helmet);
        geom_ops::ensure_attrs(helmet);
        turret.add(helmet);
        turret.rod({0, -.06f, .1f}, {0, -.06f, .52f}, .026f, angle, 18);
        turret.facing({0, -.06f, .2f}, Z).lathe({{.0f, 0}, {.075f, 0}, {.06f, .09f}, {.04f, .11f}, {0, .11f}}, iron, 24);
        wheelAssembly(turret.as(rotor).local(at({0, -.06f, .4f}) * Mat4::rotation_z(.13f)));
        tail(turret.as(vane).local(at({0, -.02f, -.26f})));
    }

    void wheelAssembly(Fab w) {
        // Spider: paired hub plates with six spoke pairs carrying two rings.
        w.lathe({{.0f, -.13f}, {.045f, -.13f}, {.05f, -.09f}, {.1f, -.085f}, {.1f, -.065f}, {.052f, -.06f}, {.05f, .06f},
                 {.1f, .065f}, {.1f, .085f}, {.052f, .09f}, {.04f, .12f}, {.0f, .125f}}, iron, 28);
        float inner = .44f * wheel, outer = .82f * wheel;
        auto ring = [&](float r, float z, float width) {
            Mesh band = geom_ops::make_hollow_cylinder(r - .0025f, r + .0025f, width, 72, 1, zinc, rotor);
            w.add(band, at({0, 0, z - width * .5f}));
        };
        ring(inner, 0, .034f);
        ring(outer, -.012f, .034f);
        for (int i = 0; i < 6; ++i) {
            Vec3 d = radial(kTwoPi * i / 6);
            for (float s : sides) w.rod(d * .07f + Z * (s * .075f), d * (outer + .02f) + Z * (-.012f + s * .012f), .0085f, zinc, 10);
            w.rod(d * inner - Z * .034f, d * inner + Z * .034f, .011f, zinc, 8);
        }
        for (int i = 0; i < blades; ++i) {
            Rng r(site.seed.child("blade", i));
            float a = kTwoPi * (i + .5f) / blades + r.range(-.008f, .008f);
            float bent = r.chance(.06f + .5f * site.env.wind_damage) ? r.range(-.22f, .2f) : r.range(-.02f, .02f);
            if (site.env.wind_damage > .3f && r.chance(.25f * site.env.wind_damage)) continue;
            blade(w.local(Mat4::rotation_z(a)), bent, r.range(-.5f, .5f));
            // Riveted clips hold each sail to both rings.
            for (float rr : {inner, outer}) {
                auto clip = w.local(Mat4::rotation_z(a));
                float v = (rr - .3f * wheel) / (.7f * wheel);
                float pitch = lerpf(.72f, .46f, v) + bent * v, lift = .17f * lerpf(root(), tip(), v);
                Vec3 normal{0, -std::sin(pitch), std::cos(pitch)}, sail = X * rr + normal * lift;
                clip.beam({rr, 0, -.01f}, sail - normal * .002f, .03f, .004f, zinc, X);
                for (float d : {-.022f, .022f}) clip.bolt(sail + X * d - normal * .0005f, normal, .42f);
            }
        }
    }

    float root() const { return kTwoPi * .3f * wheel / blades * 1.05f; }
    float tip() const { return kTwoPi * wheel / blades * .82f; }

    // Cambered sheet sail, wider and flatter at the tip than at the root.
    void blade(Fab w, float bent, float tint) {
        constexpr int nr = 14, nc = 10;
        float r0 = .3f * wheel, chord0 = root(), chord1 = tip();
        Mesh sail = site.mesh("Sail", rotor, sheet);
        for (int layer : {0, 1})
            for (int j = 0; j <= nr; ++j)
                for (int i = 0; i <= nc; ++i) {
                    float v = float(j) / nr, u = float(i) / nc - .5f, r = lerpf(r0, wheel, v);
                    float chord = lerpf(chord0, chord1, v), pitch = lerpf(.72f, .46f, v) + bent * v;
                    // Trailing corners are clipped round where the sheet was sheared.
                    float corner = smoothstep(.93f, 1, v) * square(2 * u) * .035f;
                    float camber = chord * .17f * (1 - square(2 * u));
                    float y = u * chord, z = camber + layer * -.0012f;
                    Vec3 p{r - corner, y * std::cos(pitch) - z * std::sin(pitch), y * std::sin(pitch) + z * std::cos(pitch)};
                    sail.positions.push_back(p);
                    sail.uvs.push_back({u, v});
                    SurfaceAttrs s;
                    s.color_jitter = tint;
                    sail.attrs.push_back(s);
                    if (i == nc || j == nr) continue;
                    uint32_t q = layer * (nr + 1) * (nc + 1) + j * (nc + 1) + i, b = q + 1, d = q + nc + 1, c = d + 1;
                    if (layer) sail.indices.insert(sail.indices.end(), {q, c, b, q, d, c});
                    else sail.indices.insert(sail.indices.end(), {q, b, c, q, c, d});
                }
        geom_ops::compute_tangents(sail);
        w.add(sail);
    }

    // The vane rides downwind. Faded brand lettering reads from both sides.
    void tail(Fab t) {
        float reach = 1.02f * wheel, len = 1.36f * wheel, back = reach + len;
        t.rod({0, .04f, .1f}, {0, .04f, -back + .12f}, .013f, zinc, 12);
        t.rod({0, -.2f, .1f}, {0, -.06f, -back + .5f}, .011f, zinc, 12);
        for (float z : {-.35f, -.8f}) t.rod({0, .04f, z * wheel}, {0, -.16f, (z - .22f) * wheel}, .008f, zinc, 8);
        for (float z : {-reach - .1f, -reach - .55f * len, -back + .12f})
            t.beam({.006f, -.3f, z}, {.006f, .42f, z}, .028f, .004f, zinc, X);
        const std::string title = "SIERRA", under = "WIND MILL";
        for (float s : sides) {
            Mesh plate = site.mesh("Vane sheet", vane, vanePaint);
            int nx = int(len / .0105f), ny = int(.86f / .0105f);
            for (int j = 0; j <= ny; ++j)
                for (int i = 0; i <= nx; ++i) {
                    float u = float(i) / nx, v = 2.f * j / ny - 1;
                    // Fishtail outline: narrow at the boom, notched trailing edge.
                    float half = lerpf(.2f, .43f, smoothstep(0, .8f, u));
                    float z = -reach - len * u + .2f * len * smoothstep(.75f, 1, u) * (1 - std::abs(v)) * u;
                    float bead = .0018f * std::sin(kTwoPi * 3 * v);
                    Vec3 p{s * .0011f + bead, .06f + v * half, z};
                    plate.positions.push_back(p);
                    plate.uvs.push_back({u, v});
                    // The two faces read left to right from their own side.
                    float along = (-reach - z) / len, x = (s > 0 ? along : 1 - along) * len;
                    float h1 = .2f, h2 = .1f, w1 = textWidth(title) * h1, w2 = textWidth(under) * h2;
                    float mid = (s > 0 ? .53f : .47f) * len;
                    Vec2 a{(x - mid + w1 * .5f) / h1, (p.y - .085f) / h1};
                    Vec2 b{(x - mid + w2 * .5f) / h2, (p.y + .22f) / h2};
                    float ink = std::max(smoothstep(.098f, .06f, lettering(a, title)), smoothstep(.105f, .05f, lettering(b, under)));
                    float flake = site.noise({p.z, p.y * 1.4f, s}, 7, 4) + .5f * site.noise({p.z * 6, p.y, s}, 14, 2);
                    ink *= 1 - .5f * smoothstep(.62f - .7f * site.wear, .9f - .55f * site.wear, .5f + flake);
                    float streak = site.noise({p.z * 11, p.y * .7f, s * 3}, 1.6f);
                    float oxide = site.wear * smoothstep(.18f, .5f, streak + .4f * smoothstep(-.1f, -.4f, p.y));
                    Vec4 metal{.45f, .45f, .43f, .42f}, paint{.2f, .031f, .022f, .3f}, tan{.2f, .1f, .05f, .2f};
                    Vec4 c = blend(blend(metal * (1 + .3f * flake), paint, .86f * ink), tan, .55f * oxide);
                    plate.vertex_albedo.push_back(c);
                    if (i == nx || j == ny) continue;
                    uint32_t q = j * (nx + 1) + i, e = q + 1, d = q + nx + 1, g = d + 1;
                    if (s > 0) plate.indices.insert(plate.indices.end(), {q, e, g, q, g, d});
                    else plate.indices.insert(plate.indices.end(), {q, g, e, q, d, g});
                }
            geom_ops::compute_tangents(plate);
            Mesh placed;
            placed.default_part = vane;
            placed.default_material = vanePaint;
            append_mesh(placed, plate, t.frame);
            out.meshes.push_back(std::move(placed));
        }
    }

    static float square(float x) { return x * x; }

    void wellhead(Mesh& m) {
        Fab f{m, pump, site.bolts};
        // The reciprocating red rod runs down the tower axis to the stuffing box.
        for (float z = 1.62f; z < cap - 1.2f; z += 2.4f) {
            float top = std::min(z + 2.4f, cap - 1.18f);
            f.box({0, 0, (z + top) * .5f}, {.042f, .042f, top - z}, rodWood, .004f);
            f.box({.024f, 0, z + .02f}, {.005f, .034f, .42f}, angle, .001f);
            f.box({-.024f, 0, z + .02f}, {.005f, .034f, .42f}, angle, .001f);
            for (float d : {-.14f, -.05f, .08f, .17f}) f.bolt({.0265f, 0, z + d}, X, .6f);
        }
        f.rod({0, 0, cap - 1.25f}, {0, 0, cap - .5f}, .011f, angle, 10);
        f.rod({0, 0, .9f}, {0, 0, 1.68f}, .0115f, zinc, 12);
        for (float z : {3.2f, 5.6f}) {
            Vec3 a = lerp(post(0, z), post(1, z), .5f), b = lerp(post(2, z), post(3, z), .5f);
            f.beam({a.x - .03f, a.y, z}, {b.x - .03f, b.y, z}, .04f, .05f, wood, Z, .003f);
        }
        f.lathe({{0, .0f}, {.17f, .0f}, {.17f, .035f}, {.1f, .05f}, {.078f, .09f}, {.075f, .38f}, {.09f, .4f}, {.105f, .44f},
                 {.105f, .7f}, {.09f, .74f}, {.12f, .75f}, {.12f, .785f}, {.06f, .8f}, {.045f, .88f}, {.03f, .9f}, {0, .9f}}, iron, 32);
        for (int i = 0; i < 6; ++i) {
            Vec3 d = radial(kTwoPi * i / 6);
            f.bolt(d * .145f + Z * .035f, Z, 1.1f);
            f.bolt(d * .104f + Z * .785f, Z, .8f);
        }
        // Lever handle for calm days, with its fulcrum strap.
        f.beam({-.02f, -.12f, .8f}, {-.02f, -.12f, 1.22f}, .03f, .02f, iron, X);
        f.beam({-.02f, -.05f, 1.2f}, {-.02f, -.9f, 1.0f}, .026f, .04f, iron, Z, .008f);
        f.rod({-.05f, -.12f, 1.2f}, {.05f, -.12f, 1.2f}, .012f, iron, 10);
        // Delivery pipe drops into the trough past the pier.
        f.pipe({{.08f, 0, .58f}, {.62f, .06f, .58f}, {1.42f, 1.55f, .62f}, {1.42f, 1.95f, .62f}, {1.42f, 1.95f, .5f}}, .027f, zinc, .09f, 16);
        f.facing({.36f, .03f, .58f}, X).drum(.043f, .043f, -.03f, .03f, iron, 8);
        f.beam({1.18f, 1.1f, .02f}, {1.18f, 1.1f, .6f}, .035f, .035f, angle, X);
    }

    void stockTrough(Mesh& m) {
        Fab f{m, trough, site.bolts};
        auto t = f.local(at({1.55f, 2.25f, 0}) * Mat4::rotation_z(.09f));
        constexpr float half = .95f, r = .43f, h = .58f, level = .47f;
        // Oblong sheet tank with rolled lip and swaged stiffening beads.
        auto outline = [&](float u, float rr) {
            float straight = 2 * (half - r), arc = kPi * r, total = 2 * (straight + arc), s = u * total;
            if (s < straight) return Vec3{-straight * .5f + s, -rr, 0};
            s -= straight;
            if (s < arc) return Vec3{straight * .5f, 0, 0} + radial(-kHalfPi + s / r) * rr;
            s -= arc;
            if (s < straight) return Vec3{straight * .5f - s, rr, 0};
            return Vec3{-straight * .5f, 0, 0} + radial(kHalfPi + (s - straight) / r) * rr;
        };
        auto swage = [&](float z) {
            float b = 0;
            for (float c : {.14f, .29f, .44f}) b += .009f * std::exp(-square((z - c) / .014f));
            return b;
        };
        constexpr int nu = 160, nz = 60;
        for (int inside : {0, 1}) {
            Mesh wall = site.mesh("Tank wall", trough, sheet);
            for (int j = 0; j <= nz; ++j)
                for (int i = 0; i <= nu; ++i) {
                    float z = .0f + h * j / nz, u = i == nu ? 0.f : float(i) / nu;
                    Vec3 p = outline(u, r + swage(z) - .003f * inside);
                    p.z = z - .01f;
                    wall.positions.push_back(p);
                    wall.uvs.push_back({float(i) / nu, z});
                    if (i == nu || j == nz) continue;
                    uint32_t q = j * (nu + 1) + i, b = q + 1, d = q + nu + 1, c = d + 1;
                    if (inside) wall.indices.insert(wall.indices.end(), {q, c, b, q, d, c});
                    else wall.indices.insert(wall.indices.end(), {q, b, c, q, c, d});
                }
            geom_ops::compute_tangents(wall);
            geom_ops::ensure_attrs(wall);
            for (auto& a : wall.attrs) a.wear = inside ? .5f : .1f;
            t.add(wall);
        }
        std::vector<Vec3> rim;
        for (int i = 0; i <= 96; ++i) rim.push_back(outline(i == 96 ? 0 : i / 96.f, r + .008f) + Z * (h - .008f));
        t.hose(rim, .013f, sheet, 10);
        auto disc = [&](const char* name, float z, Mat mat, PartId part, float rr, float ripple) {
            Mesh d = site.mesh(name, part, mat);
            constexpr int rings = 26;
            for (int j = 0; j <= rings; ++j)
                for (int i = 0; i <= nu; ++i) {
                    Vec3 p = outline(i == nu ? 0.f : float(i) / nu, rr) * (float(j) / rings);
                    p.z = z + ripple * site.noise({p.x, p.y, 0}, 11, 2);
                    d.positions.push_back(p);
                    if (i == nu || j == rings) continue;
                    uint32_t q = j * (nu + 1) + i, b = q + 1, e = q + nu + 1, c = e + 1;
                    d.indices.insert(d.indices.end(), {q, e, c, q, c, b});
                }
            geom_ops::compute_tangents(d);
            geom_ops::ensure_attrs(d);
            return d;
        };
        t.add(disc("Tank floor", .02f, mat_id(B::ConcreteDampAlgae), trough, r, .01f));
        Mesh pondMesh;
        pondMesh.name = "Trough water";
        pondMesh.default_material = water;
        pondMesh.default_part = pool;
        append_mesh(pondMesh, disc("Trough water", level, water, pool, r - .0025f, .0035f), t.frame);
        out.meshes.push_back(std::move(pondMesh));
        // Railroad-tie cradle and a rub rail that keeps cattle off the sheet.
        for (float x : {-.62f, .62f}) t.box({x, 0, -.06f}, {.2f, 1.12f, .13f}, wood, .012f, -.4f);
        for (float s : sides) {
            for (float x : {-.98f, .98f}) t.box({x, s * .56f, .18f}, {.1f, .1f, 1.02f}, wood, .012f, s * .3f);
            t.box({0, s * .505f, .6f}, {2.16f, .038f, .14f}, wood, .006f, s * .4f);
            for (float x : {-.98f, .98f}) t.bolt({x, s * .484f, .6f}, Y * -s, 1.1f);
        }
    }

    void foundations() {
        Mesh m = site.mesh("Piers and well slab", piers, concrete);
        Fab f{m, piers, site.bolts};
        for (int k = 0; k < 4; ++k) {
            Vec3 p = post(k, 0);
            f.local(at({p.x, p.y, -.36f}) * Mat4::rotation_z(.03f * k)).box({}, {.46f, .46f, 1.0f}, concrete, .022f, .2f * k - .3f);
        }
        f.box({0, 0, -.19f}, {1.05f, 1.05f, .4f}, concrete, .02f);
        site.weather(m, .3f, .12f);
        out.meshes.push_back(std::move(m));
    }

    Soil yard(float x, float y) const {
        Vec3 p{x, y, 0};
        float n = site.noise(p, .7f), fine = site.noise(p, 6), cells = worley_noise(site.offset + p * 5.2f).x;
        float r = length(Vec2{x - .7f, y - .9f});
        float inside = smoothstep(7.6f, 3.4f, r + 2.6f * n);
        float tread = length(Vec2{x - 1.55f, (y - 2.25f) * 1.3f});
        float mud = smoothstep(2.5f, 1.05f, tread + .8f * n) * (.45f + .75f * site.env.moisture);
        float hoof = smoothstep(.34f, .12f, cells) * smoothstep(3.4f, 1.3f, tread + n);
        float gravel = smoothstep(2.4f, 1.3f, length(Vec2{x, y}) + 1.1f * n) * (1 - mud);
        Vec4 soil{.094f, .064f, .038f, .149f}, bare{.158f, .118f, .08f, .22f}, wet{.042f, .029f, .018f, .073f}, rock{.2f, .177f, .147f, .235f};
        Vec4 c = blend(blend(bare * (1 + .3f * fine), rock * (1 + .2f * fine), .7f * gravel), wet, saturate(mud * (1.05f + n)));
        float z = .02f + .022f * fine + .02f * n - .032f * hoof - .012f * mud;
        return feather(soil, {z, c * (1 - .35f * hoof), .55f * mud}, inside);
    }

    void surroundings() {
        auto& h = out.terrain_hint;
        h.patch_radius = 30;
        h.slope_deg = 0;
        h.relief_amplitude = .05f;
        h.scatter_grass = false;
        h.accent_radius = 0;
        h.accent_material = h.ground_material = mat_id(B::SierraSoil);
        h.preferred_target_z = total * .66f;
        h.preferred_camera_dist = total * 1.6f;
        site.grade({.7f, .9f, 0}, {7, 7}, 0, 9);
        site.ground("Trampled yard", apron, mat_id(B::SierraSoil), {-7, -6.8f}, {8.4f, 8.6f}, 230, 230,
                    [&](float x, float y) { return yard(x, y); });
        auto rock = site.stones("Yard gravel", stone, mat_id(B::SierraGranite), 8, 1);
        for (int i = 0; i < 5200; ++i) {
            Rng r(site.seed.child("pebble", i));
            Vec2 d = r.disk() * (i < 2600 ? 2.6f : 9);
            float t = r.uniform(), size = .008f + .034f * t * t * t;
            Vec3 p{d.x + .3f, d.y + .4f, 0};
            if (std::max(std::abs(p.x), std::abs(p.y)) < .55f) continue;
            p.z = std::max(0.f, yard(p.x, p.y).z);
            site.stone(rock, 8, r, p, size, {1, .94f, .84f});
        }
        constexpr int kinds = 12;
        auto tufts = site.tussocks(grass, kinds, .78f - .45f * site.env.moisture);
        for (int i = 0; i < 36000; ++i) {
            Rng r(site.seed.child("range", i));
            float reach = 52 * std::pow(r.uniform(), .85f), a = r.uniform() * kTwoPi;
            Vec3 p{.7f + reach * std::cos(a), .9f + reach * std::sin(a), 0};
            float n = site.noise(p, .55f), bare = smoothstep(3.0f, 6.6f, reach + 1.6f * n);
            float chance = bare * (.62f + 1.1f * n) + .014f;
            if (std::abs(p.x) < foot + .4f && std::abs(p.y) < foot + .4f) {
                bool pier = std::abs(std::abs(p.x) - foot) < .27f && std::abs(std::abs(p.y) - foot) < .27f;
                bool slab = std::max(std::abs(p.x), std::abs(p.y)) < .56f;
                chance = pier || slab ? 0 : .16f;
            }
            if (length(Vec2{p.x - 1.55f, p.y - 2.25f}) < 1.35f) chance = 0;
            if (!r.chance(chance)) continue;
            float size = r.range(.45f, 1.25f) * (.8f + .8f * n) * (1 + .018f * reach) * lerpf(.6f, 1, bare);
            if (size < .2f) continue;
            p.z = reach < 6 ? std::max(0.f, yard(p.x, p.y).z) : 0;
            site.tuft(tufts, kinds, r, p, size, {.8f, .8f, .74f});
        }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "agricultural_windpump_mill";
    out.category = "structure.agricultural";
    Windpump w(out, seed, params, env);
    Mesh steel = w.site.mesh("Tower, wheel and pump", w.legs, w.angle);
    w.tower(steel);
    w.platform(steel);
    w.machinery(steel);
    w.wellhead(steel);
    w.stockTrough(steel);
    w.site.weather(steel, .3f, .35f);
    out.meshes.push_back(std::move(steel));
    w.foundations();
    w.site.fasteners(w.angle, w.rust);
    out.bounds = geom_ops::compute_asset_bounds(out);
    w.surroundings();
    geom_ops::populate_surface_attrs(out);
    out.estimated_mass_kg = 640.0 * w.total / 11 + 2900;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("agricultural_windpump_mill", "structure.agricultural",
                    "Ranch windpump with a galvanized lattice tower, multi-blade wheel, tail vane, wellhead and stock trough",
                    generate)
