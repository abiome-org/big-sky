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

// Numerals and letters for the molded capacity mark, on a 4 x 6 grid.
const std::vector<std::vector<Vec2>>& glyph(char c) {
    static const std::vector<std::vector<Vec2>> five{{{3.8f, 6}, {.4f, 6}, {.2f, 3.4f}, {2.6f, 3.6f}, {4, 2.4f}, {3.8f, .8f}, {2.4f, 0}, {.8f, 0}, {0, .9f}}};
    static const std::vector<std::vector<Vec2>> zero{{{1.3f, 0}, {0, 1.5f}, {0, 4.5f}, {1.3f, 6}, {2.7f, 6}, {4, 4.5f}, {4, 1.5f}, {2.7f, 0}, {1.3f, 0}}};
    static const std::vector<std::vector<Vec2>> gee{{{3.9f, 5}, {2.7f, 6}, {1.3f, 6}, {0, 4.5f}, {0, 1.5f}, {1.3f, 0}, {2.8f, 0}, {4, 1}, {4, 2.8f}, {2.3f, 2.8f}}};
    static const std::vector<std::vector<Vec2>> ay{{{0, 0}, {2, 6}, {4, 0}}, {{.8f, 2.2f}, {3.2f, 2.2f}}};
    static const std::vector<std::vector<Vec2>> ell{{{0, 6}, {0, 0}, {3.8f, 0}}};
    static const std::vector<std::vector<Vec2>> none;
    return c == '5' ? five : c == '0' ? zero : c == 'G' ? gee : c == 'A' ? ay : c == 'L' ? ell : none;
}

// Distance to a line of text whose cap height is one unit.
float lettering(Vec2 p, const std::string& text) {
    float best = 1e6f, cursor = 0;
    for (char c : text) {
        for (auto& s : glyph(c))
            for (size_t i = 0; i + 1 < s.size(); ++i) {
                Vec2 a = s[i] / 6 + Vec2{cursor, 0}, b = s[i + 1] / 6 + Vec2{cursor, 0};
                float t = saturate(dot(p - a, b - a) / dot(b - a, b - a));
                best = std::min(best, length(p - a - (b - a) * t));
            }
        cursor += c == ' ' ? .5f : .92f;
    }
    return best;
}

// Two rotationally molded 5000 US gal tanks on a timber-edged gravel pad.
// Plumbing faces +Y, and the rain main rises behind the tanks.
struct Cisterns {
    Site site;
    AssetGeometry& out;
    float radius, height, spacing, pad, fill;
    Vec2 lo, hi;
    Mat green, charcoal, lidBlack, pvc, pvcOld, brass, lever, steel, dark, clear, dye, red, timber, rust, screen, decal, gravelMat, block;
    PartId shells, lids, manifold, valves, gaugePart, inlet, border, gravel, soil, grass, leaves;

    Cisterns(AssetGeometry& asset, Seed seed, const AssetParams& params, const EnvState& env)
        : site(asset, seed, env), out(asset) {
        radius = .5f * clampf(params.get_float("diameter", 3), 1.6f, 4);
        height = clampf(params.get_float("height", 2.8f), 1.8f, 4);
        spacing = radius + clampf(params.get_float("gap", .34f), .15f, 1.2f) * .5f;
        fill = clampf(params.get_float("fill", .35f + .55f * env.moisture), .05f, .95f);
        pad = .115f;
        lo = {-spacing - radius - .42f, -radius - .52f};
        hi = {spacing + radius + .42f, radius + .92f};

        shells = out.register_part("Ribbed polyethylene shells", "structure.tank");
        lids = out.register_part("Leaf strainer lids", "structure.tank_lid");
        manifold = out.register_part("Schedule 40 PVC manifold", "utility.pipe");
        valves = out.register_part("Brass ball valves and fittings", "utility.valve");
        gaugePart = out.register_part("Sight tube level gauges", "utility.gauge");
        inlet = out.register_part("Rain main and overflows", "utility.downpipe");
        border = out.register_part("Timber border", "structure.retaining");
        gravel = out.register_part("Crushed gravel pad", "terrain.gravel");
        soil = out.register_part("Worn yard", "terrain.soil");
        grass = out.register_part("Yard grass", "vegetation.grass");
        leaves = out.register_part("Leaf litter", "vegetation.litter");

        float w = site.wear;
        auto poly = [&](const char* name, Vec3 rgb, float nir) {
            auto id = site.finish(name, B::DefaultNeutral, rgb, nir, .4f + .14f * w, 0, .05f);
            auto m = out.custom_materials.get(id);
            // Rotomolded skin has a faint orange-peel texture.
            m.micro_detail = MicroDetailType::StuccoTrowel;
            m.bump_strength = .02f;
            m.bump_scale = 60;
            m.weathering_tint = {.14f, .118f, .086f};
            m.density_kg_m3 = 945;
            return out.custom_materials.set_material(m);
        };
        green = poly("cistern_poly_green", {.019f, .058f, .032f}, .3f);
        charcoal = poly("cistern_poly_charcoal", {.034f, .036f, .038f}, .05f);
        lidBlack = site.finish("cistern_lid", B::DefaultNeutral, {.021f, .021f, .022f}, .035f, .5f);
        pvc = site.finish("cistern_pvc", B::DefaultNeutral, lerp({.62f, .62f, .6f}, {.5f, .485f, .43f}, w), .62f, .36f, 0, .08f);
        pvcOld = site.finish("cistern_pvc_drain", B::DefaultNeutral, lerp({.56f, .56f, .54f}, {.43f, .41f, .36f}, w), .56f, .48f);
        brass = site.finish("cistern_brass", B::GalvanizedSteel, lerp({.52f, .34f, .12f}, {.3f, .19f, .08f}, w), .5f, .34f, .85f);
        lever = site.finish("cistern_valve_lever", B::DefaultNeutral, {.4f, .035f, .02f}, .45f, .42f, 0, .15f);
        steel = site.finish("cistern_zinc", B::GalvanizedSteel, {.38f, .39f, .39f}, .3f, .46f, .6f);
        dark = mat_id(B::DarkInterior);
        rust = mat_id(B::RustedSteel);
        red = site.finish("cistern_float", B::DefaultNeutral, {.5f, .03f, .02f}, .5f, .4f);
        dye = site.finish("cistern_gauge_water", B::DefaultNeutral, {.045f, .15f, .23f}, .05f, .12f, 0, .5f);
        clear = site.finish("cistern_sight_tube", B::DefaultNeutral, {.38f, .41f, .4f}, .45f, .14f, 0, .6f);
        timber = site.finish("cistern_treated_timber", B::WeatheredTimber, lerp({.17f, .15f, .075f}, {.165f, .135f, .1f}, w), .3f, .82f);
        screen = site.finish("cistern_strainer_mesh", B::GalvanizedSteel, {.42f, .43f, .43f}, .4f, .36f, .8f);
        decal = site.finish("cistern_gauge_scale", B::DefaultNeutral, {.6f, .6f, .57f}, .62f, .4f);
        gravelMat = mat_id(B::GravelRoad);
        auto cement = out.custom_materials.get(mat_id(B::WeatheredConcrete));
        cement.name = "cistern_dry_block";
        cement.micro_detail = MicroDetailType::LimeMortar;
        cement.bump_scale = 60;
        block = out.custom_materials.register_material(cement);
    }

    static float square(float x) { return x * x; }
    Vec3 base(int k) const { return {k ? spacing : -spacing, 0, pad}; }
    float shoulder() const { return height * .775f; }

    // Radius and height along the mold line, v from the floor to the neck.
    Vec2 mold(float v, float angle) const {
        float top = shoulder(), neck = .3f, crown = height - .115f;
        if (v < .66f) {
            float t = v / .66f, z = top * t;
            // Eight broad hoops separated by narrower recessed bands.
            float cycle = z / (top / 8.35f), f = cycle - std::floor(cycle);
            float groove = smoothstep(.62f, .7f, f) * smoothstep(1.0f, .92f, f);
            float foot = .06f * square(smoothstep(.07f, 0, z)), bulge = .012f * std::sin(kPi * t);
            return {radius - .021f - foot - .027f * groove + bulge, z};
        }
        float t = (v - .66f) / .34f, a = t * kHalfPi;
        // The shoulder turns quickly into a shallow cone with radial ribs.
        float round = smoothstep(0, .3f, t);
        float r = lerpf(radius - .021f, neck, std::pow(std::sin(a), 1.75f));
        float z = lerpf(top, crown, .35f * std::sin(a) + .65f * lerpf(std::sin(a), t, .6f));
        float rib = std::pow(std::max(0.f, std::cos(angle * 6)), 10.f);
        return {r, z + .03f * rib * round * smoothstep(1, .86f, t)};
    }

    void shell(int k) {
        Mat mat = k ? charcoal : green;
        Vec4 fresh = k ? Vec4{.034f, .036f, .038f, .05f} : Vec4{.019f, .058f, .032f, .3f};
        Vec4 chalk = k ? Vec4{.058f, .06f, .063f, .075f} : Vec4{.032f, .078f, .046f, .32f};
        Mesh m = site.mesh(k ? "Charcoal tank" : "Green tank", shells, mat);
        constexpr int nu = 160, nv = 176;
        Vec3 o = base(k);
        for (int j = 0; j <= nv; ++j)
            for (int i = 0; i <= nu; ++i) {
                float a = i == nu ? 0 : kTwoPi * i / nu, v = float(j) / nv;
                Vec2 q = mold(v, a);
                // Warm plastic creeps outward slightly between the hoops.
                q.x += .007f * site.noise(radial(a) * 1.3f + Z * (q.y * .5f + k * 9), 1, 2);
                Vec3 p = o + radial(a) * q.x + Z * q.y;
                m.positions.push_back(p);
                m.uvs.push_back({a * radius, q.y});
                float z = q.y / height, n = site.noise(p, 1.5f, 4), fine = site.noise(p, 8);
                float streak = site.noise(radial(a) * 13 + Z * (.35f * q.y + k * 5), 1, 4);
                float sun = smoothstep(.35f, 1, z) * (.65f + .35f * std::cos(a - 2.5f));
                Vec4 c = blend(fresh, chalk, saturate(site.wear * (.25f + .85f * sun + .5f * n)));
                float dust = site.wear * smoothstep(.0f, .45f, streak) * smoothstep(1.02f, .6f, z) * .28f;
                dust += .3f * site.wear * smoothstep(.76f, .9f, z) * smoothstep(-.1f, .4f, n + .4f * fine);
                float splash = smoothstep(.42f, .02f, q.y + .22f * n + .08f * fine);
                c = blend(c, {.15f, .125f, .09f, .2f}, saturate(.42f * dust));
                c = blend(c, {.12f, .092f, .062f, .17f}, .72f * splash);
                m.vertex_albedo.push_back(c);
                if (i == nu || j == nv) continue;
                uint32_t e = j * (nu + 1) + i, b = e + 1, d = e + nu + 1, f = d + 1;
                m.indices.insert(m.indices.end(), {e, b, f, e, f, d});
            }
        geom_ops::compute_tangents(m);
        // Weld the seam normals; the first and last columns coincide.
        for (int j = 0; j <= nv; ++j) {
            auto &a = m.normals[j * (nu + 1)], &b = m.normals[j * (nu + 1) + nu];
            a = b = normalize(a + b);
        }
        out.meshes.push_back(std::move(m));
        plaque(k, mat, fresh, chalk);
    }

    void plaque(int k, Mat mat, Vec4 fresh, Vec4 chalk) {
        // Capacity mark stands proud of a smooth molded panel.
        const std::string text = "5000 GAL";
        Mesh m = site.mesh("Capacity mark", shells, mat);
        constexpr int nx = 210, ny = 46;
        constexpr float wide = 1.36f, tall = .29f, cap = .155f;
        float middle = kHalfPi + (k ? -.12f : .12f), z0 = shoulder() * .655f;
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float x = (float(i) / nx - .5f) * wide, y = (float(j) / ny - .5f) * tall;
                float edge = std::min(.5f * wide - std::abs(x), .5f * tall - std::abs(y));
                float line = (lettering({(x + .56f) / cap, (y + cap * .5f) / cap}, text)) * cap;
                float raised = smoothstep(.0155f, .0105f, line), rise = smoothstep(0, .022f, edge);
                // Seen from +Y the text runs toward -X, the direction of rising angle.
                float a = middle + x / radius, r = radius - .05f + .046f * rise + .0055f * raised;
                Vec3 p = base(k) + radial(a) * r + Z * (z0 + y);
                m.positions.push_back(p);
                m.uvs.push_back({x, y});
                float n = site.noise(p, 2);
                m.vertex_albedo.push_back(blend(fresh, chalk, saturate(site.wear * (.35f + .5f * n) + .5f * raised)));
                if (i == nx || j == ny) continue;
                uint32_t e = j * (nx + 1) + i, b = e + 1, d = e + nx + 1, f = d + 1;
                m.indices.insert(m.indices.end(), {e, b, f, e, f, d});
            }
        geom_ops::compute_tangents(m);
        out.meshes.push_back(std::move(m));
    }

    void lid(Mesh& m, int k) {
        Fab f{m, lids, site.bolts};
        auto t = f.local(at(base(k) + Z * (height - .13f)));
        t.lathe({{.33f, -.02f}, {.335f, .03f}, {.3f, .038f}, {.285f, .04f}, {.285f, .1f}, {.31f, .102f}, {.315f, .128f}, {.3f, .134f}, {.262f, .134f}, {.255f, .12f}, {.255f, .02f}}, lidBlack, 72);
        t.drum(.256f, .256f, .012f, .02f, dark, 48);
        for (int i = 0; i < 8; ++i) t.bolt(radial(kTwoPi * i / 8 + .2f) * .288f + Z * .134f, Z, .75f);
        for (int i = 0; i < 24; ++i) {
            // Finger grips molded around the collar.
            auto g = t.local(Mat4::rotation_z(kTwoPi * i / 24));
            g.box({.3f, 0, .072f}, {.026f, .016f, .056f}, lidBlack, .003f);
        }
        CurveSet wires;
        wires.name = "Strainer mesh";
        wires.type = CurveSet::CurveType::RoundBSpline;
        wires.material = screen;
        wires.part = lids;
        Vec3 o = base(k) + Z * (height - .02f);
        for (int axis : {0, 1})
            for (int i = -18; i <= 18; ++i) {
                float d = i * .0138f, half = std::sqrt(std::max(0.f, square(.258f) - d * d));
                if (half < .02f) continue;
                std::vector<Vec3> path;
                for (int j = 0; j <= 6; ++j) {
                    float s = lerpf(-half, half, j / 6.f), sag = -.035f * (1 - (s * s + d * d) / square(.258f));
                    path.push_back(o + (axis ? Vec3{s, d, sag} : Vec3{d, s, sag + .0012f}));
                }
                wires.add_strand(path, std::vector<float>(path.size(), .0013f));
            }
        out.curves.push_back(std::move(wires));
        // Four molded lugs take hold-down cables in high wind.
        auto lugs = f.as(shells);
        for (int i = 0; i < 4; ++i) {
            Vec3 d = radial(kTwoPi * (i + .5f) / 4), c = base(k) + d * (radius - .12f) + Z * (shoulder() + .085f);
            auto g = lugs.facing(c, cross(Z, d));
            g.lathe({{.024f, -.03f}, {.055f, -.03f}, {.06f, -.02f}, {.06f, .02f}, {.055f, .03f}, {.024f, .03f}, {.024f, -.03f}}, k ? charcoal : green, 24);
        }
    }

    // Socket fitting: a short enlarged hub where a pipe meets a body.
    void hub(Fab f, Vec3 p, Vec3 dir, float r, Mat mat, float len = .045f) const {
        f.facing(p, dir).lathe({{r, 0}, {r * 1.22f, .001f}, {r * 1.24f, .006f}, {r * 1.24f, len - .004f}, {r * 1.2f, len}, {r, len}}, mat, 24);
    }

    void ballValve(Fab f, Vec3 p, Vec3 axis, Vec3 up, float r, float open) const {
        Vec3 u = normalize(axis), n = normalize(up), v = cross(n, u);
        auto b = f.as(valves).local(Mat4::from_basis(u, v, n, p));
        for (float s : sides) {
            b.facing(X * (s * r * 1.15f), X * s).drum(r * 1.32f, r * 1.32f, 0, r * .95f, brass, 6);
            b.facing(X * (s * r * 2.05f), X * s).drum(r * 1.12f, r * 1.08f, 0, r * .3f, brass, 20);
        }
        std::vector<Vec2> ball;
        for (int i = 0; i <= 16; ++i) {
            float a = kPi * i / 16 - kHalfPi;
            ball.push_back({std::max(0.f, r * 1.5f * std::cos(a)), r * 1.5f * std::sin(a)});
        }
        b.lathe(ball, brass, 24);
        b.drum(r * .55f, r * .5f, r * 1.2f, r * 2.1f, brass, 16);
        b.drum(r * .36f, r * .36f, r * 2.1f, r * 2.5f, steel, 6);
        auto h = b.local(at({0, 0, r * 2.2f}) * Mat4::rotation_z(open));
        h.box({r * 1.4f, 0, 0}, {r * 3.6f, r * .72f, .0035f}, steel, .001f);
        h.box({r * 3.6f, 0, r * .16f}, {r * 3.0f, r * .86f, r * .5f}, lever, r * .16f);
    }

    void plumbing(Mesh& m) {
        Fab f{m, manifold, site.bolts};
        constexpr float r = .0302f; // 2 in schedule 40
        float z = pad + .2f, face = radius + .43f;
        for (int k : {0, 1}) {
            float s = k ? 1.f : -1.f;
            Vec3 o = base(k);
            float ax = s * -.42f, wall = std::sqrt(square(radius - .03f) - ax * ax);
            Vec3 port{o.x + ax, wall, z};
            auto b = f.as(valves);
            b.facing(port - Y * .02f, Y).lathe({{0, 0}, {.085f, 0}, {.085f, .026f}, {.062f, .032f}, {.056f, .036f}, {.056f, .07f}, {0, .07f}}, lidBlack, 8);
            f.rod(port, {port.x, face, z}, r, pvc, 24);
            hub(f, port + Y * .05f, Y, r, pvc);
            ballValve(f, {port.x, lerpf(wall, face, .54f), z}, Y, Z, r, k ? 0.f : .12f);
            // Glued elbow into the header that joins both tanks.
            f.pipe({{port.x, face - .09f, z}, {port.x, face, z}, {port.x - s * .09f, face, z}}, r * 1.24f, pvc, .055f, 24);
            f.rod({port.x - s * .06f, face, z}, {s * .06f, face, z}, r, pvc, 24);
            hub(f, {s * .055f, face, z}, X * s, r, pvc);
            f.box({port.x - s * .32f, face, pad + .075f}, {.09f, .12f, .17f}, block, .008f);
        }
        // Center tee feeds a raised draw-off with union, valve and cam lock.
        f.rod({-.06f, face, z}, {.06f, face, z}, r * 1.24f, pvc, 24);
        f.rod({0, face, z}, {0, face, z + .46f}, r, pvc, 24);
        hub(f, {0, face, z + .03f}, Z, r, pvc);
        f.facing({0, face, z + .17f}, Z).lathe({{r, -.045f}, {.045f, -.045f}, {.045f, -.02f}, {.056f, -.018f}, {.056f, .02f}, {.045f, .022f}, {.045f, .045f}, {r, .045f}}, pvc, 10);
        f.pipe({{0, face, z + .38f}, {0, face, z + .47f}, {0, face + .09f, z + .47f}}, r * 1.24f, pvc, .055f, 24);
        f.rod({0, face + .06f, z + .47f}, {0, face + .36f, z + .47f}, r, pvc, 24);
        ballValve(f, {0, face + .2f, z + .47f}, Y, Z, r, kHalfPi);
        auto v = f.as(valves);
        v.facing({0, face + .33f, z + .47f}, Y).lathe({{0, 0}, {.047f, 0}, {.047f, .03f}, {.038f, .036f}, {.041f, .06f}, {.041f, .085f}, {.03f, .09f}, {0, .09f}}, brass, 28);
        for (float s : sides) v.beam({s * .05f, face + .34f, z + .47f}, {s * .062f, face + .43f, z + .47f}, .01f, .016f, brass);
        // Pressure gauge and hose bib tapped off the riser.
        v.rod({0, face, z + .3f}, {.1f, face, z + .3f}, .0085f, brass, 10);
        auto dial = v.facing({.1f, face + .012f, z + .335f}, Y);
        dial.lathe({{0, -.022f}, {.034f, -.022f}, {.036f, -.016f}, {.036f, .012f}, {.033f, .014f}, {.031f, .008f}, {0, .008f}}, steel, 28);
        dial.drum(.0308f, .0308f, .0079f, .0084f, decal, 28);
        dial.box({.006f, .008f, .0092f}, {.0022f, .026f, .001f}, lidBlack);
        v.rod({.1f, face, z + .3f}, {.1f, face, z + .31f}, .01f, brass, 10);
        v.pipe({{-.02f, face, z + .3f}, {-.12f, face, z + .3f}, {-.16f, face + .02f, z + .225f}}, .0125f, brass, .03f, 12);
        v.rod({-.09f, face, z + .3f}, {-.09f, face, z + .35f}, .007f, brass, 10);
        v.local(at({-.09f, face, z + .355f})).torus(.024f, .005f, lever, 20, 6);
        f.box({0, face + .02f, pad + .07f}, {.2f, .16f, .16f}, block, .008f);
    }

    void sightTube(Mesh& m, int k) {
        Fab f{m, gaugePart, site.bolts};
        float s = k ? 1.f : -1.f, a = kHalfPi - s * .62f, r = radius + .055f, z0 = .16f, z1 = shoulder() - .06f;
        Vec3 o = base(k), d = radial(a), t = cross(Z, d);
        auto p = [&](float z, float out0 = 0) { return o + d * (r + out0) + Z * z; };
        for (float z : {z0, z1}) {
            f.facing(p(z, -.1f), d).lathe({{0, 0}, {.034f, 0}, {.034f, .018f}, {.021f, .024f}, {.021f, .05f}, {0, .05f}}, lidBlack, 8);
            f.rod(p(z, -.06f), p(z), .0105f, brass, 12);
            f.rod(p(z - .02f), p(z + .02f), .0165f, brass, 6);
        }
        f.rod(p(z1), p(z1 + .13f), .009f, clear, 12);
        float level = lerpf(z0 + .06f, z1 - .05f, fill);
        f.rod(p(z0 + .02f), p(level), .0092f, dye, 14);
        f.rod(p(level), p(z1), .0092f, clear, 14);
        f.rod(p(level - .012f), p(level + .014f), .0125f, red, 14);
        // Gallon scale taped beside the tube, bridging the hoops.
        float run = z1 - z0 - .06f;
        auto strip = f.local(Mat4::from_basis(t, Z, d, o + d * (radius + .001f) + Z * ((z0 + z1) * .5f) + t * .072f));
        strip.box({0, 0, 0}, {.07f, run, .003f}, decal, .001f);
        for (int i = 0; i <= 50; ++i) {
            bool major = i % 10 == 0, half = i % 5 == 0;
            float w = major ? .045f : half ? .03f : .017f;
            strip.box({-.033f + w * .5f, (i / 50.f - .5f) * (run - .04f), .002f}, {w, major ? .008f : .0042f, .0012f}, major ? red : lidBlack);
        }
        for (float z : {.62f, 1.12f, 1.6f}) {
            if (z > z1 - .1f) continue;
            f.facing(p(z), Z).lathe({{.0095f, -.012f}, {.0135f, -.012f}, {.0135f, .012f}, {.0095f, .012f}}, lidBlack, 14);
            f.rod(p(z, -.075f), p(z, -.008f), .006f, lidBlack, 8);
        }
    }

    void rainMain(Mesh& m) {
        Fab f{m, inlet, site.bolts};
        constexpr float r = .057f; // 4 in drain pipe
        float top = pad + height + .3f, back = -radius - .16f;
        Vec3 foot{0, back, 0};
        // The buried main rises between the tanks and tees to both strainers.
        f.rod(foot - Z * .5f, foot + Z * (top - .02f), r, pvcOld, 28);
        for (float z : {.42f, 1.75f, top - .16f}) f.facing(foot + Z * z, Z).lathe({{r, -.05f}, {r * 1.13f, -.05f}, {r * 1.13f, .05f}, {r, .05f}}, pvcOld, 28);
        f.rod({-.1f, back, top}, {.1f, back, top}, r * 1.13f, pvcOld, 28);
        for (int k : {0, 1}) {
            float s = k ? 1.f : -1.f;
            Vec3 o = base(k);
            f.pipe({{s * .06f, back, top}, {o.x, back, top}, {o.x, .0f, top}, {o.x, .0f, pad + height + .075f}}, r, pvcOld, .13f, 28);
            for (Vec3 e : {Vec3{o.x, back, top}, Vec3{o.x, 0, top}}) {
                Vec3 u = e.y < -.1f ? Vec3{-s, 0, 0} : Vec3{0, -1, 0}, v = e.y < -.1f ? Y : -Z;
                f.pipe({e + u * .17f, e, e + v * .17f}, r * 1.12f, pvcOld, .13f, 28);
            }
            // Overflow leaves below the shoulder and runs down to a splash block.
            float a = k ? -.42f : kPi + .42f, z = shoulder() - .1f;
            Vec3 d = radial(a), w = o + d * (radius - .05f) + Z * z;
            f.facing(w, d).lathe({{0, 0}, {.09f, 0}, {.09f, .03f}, {.06f, .036f}, {0, .036f}}, lidBlack, 10);
            float q = .0445f;
            f.pipe({w, w + d * .17f, o + d * (radius + .12f) + Z * .16f, o + d * (radius + .3f) + Z * .12f}, q, pvcOld, .08f, 24);
            for (float h : {.7f, 1.45f}) f.local(at(o + d * (radius + .12f) + Z * h)).lathe({{q, -.012f}, {q + .004f, -.012f}, {q + .004f, .012f}, {q, .012f}}, steel, 24);
            f.local(at(o + d * (radius + .43f) - Z * .01f) * Mat4::rotation_z(a)).box({}, {.34f, .24f, .06f}, block, .012f);
        }
        // Strut post straps the riser and the crossover arms.
        f.box({0, back - .085f, top * .5f - .3f}, {.042f, .042f, top + .5f}, steel, .003f);
        f.box({0, back - .062f, top - .2f}, {1.5f, .02f, .042f}, steel, .002f);
        for (float z : {.62f, 1.4f, 2.3f}) f.facing(foot + Z * z, Z).lathe({{r, -.016f}, {r + .005f, -.016f}, {r + .005f, .016f}, {r, .016f}}, steel, 28);
        for (float s : sides) f.beam({s * .7f, back - .06f, top - .2f}, {s * .7f, back - .06f, top + .06f}, .03f, .006f, steel, Y);
    }

    void timbers() {
        Mesh m = site.mesh("Timber border", border, timber);
        Fab f{m, border, site.bolts};
        constexpr float t = .14f;
        auto course = [&](Vec3 a, Vec3 b, int row) {
            float run = length(b - a);
            int pieces = std::max(1, int(std::round(run / 2.44f)));
            Vec3 u = (b - a) / run;
            for (int i = 0; i < pieces; ++i) {
                Rng r(site.seed.child("timber", int(a.x * 31 + a.y * 17) * 100 + row * 10 + i + 100000));
                float s0 = run * i / pieces + (row && i ? .5f : 0), s1 = run * (i + 1) / pieces + (row && i + 1 < pieces ? .5f : 0);
                float yaw = r.range(-.004f, .004f), tint = r.range(-.7f, .7f), dz = r.range(-.006f, .006f);
                Vec3 c = a + u * ((s0 + s1) * .5f) + Z * dz;
                float heading = std::atan2(u.y, u.x) + yaw;
                f.local(at(c) * Mat4::rotation_z(heading)).box({}, {s1 - s0 - .005f, t, t - .003f}, timber, .009f, tint);
                if (!row) continue;
                for (float e : {s0 + .16f, s1 - .16f}) {
                    Vec3 pin = a + u * e + Z * (dz + t * .5f - .003f);
                    f.rod(pin - Z * .05f, pin + Z * .004f, .0085f, rust, 10);
                }
            }
        };
        for (int row : {0, 1}) {
            float z = -.055f + row * t, in = row ? t : 0;
            course({lo.x + in, lo.y + t * .5f, z}, {hi.x - in, lo.y + t * .5f, z}, row);
            course({lo.x + in, hi.y - t * .5f, z}, {hi.x - in, hi.y - t * .5f, z}, row);
            course({lo.x + t * .5f, lo.y + t - in, z}, {lo.x + t * .5f, hi.y - t + in, z}, row);
            course({hi.x - t * .5f, lo.y + t - in, z}, {hi.x - t * .5f, hi.y - t + in, z}, row);
        }
        // End checks run along the grain on the exposed faces.
        for (int i = 0; i < 90; ++i) {
            Rng r(site.seed.child("check", i));
            bool front = r.chance(.5f);
            float x = r.range(lo.x + .3f, hi.x - .3f), len = r.range(.12f, .55f), y = (front ? hi.y - t * .5f : lo.y + t * .5f) + r.range(-.04f, .04f);
            f.box({x, y, .1545f}, {len, r.range(.0015f, .004f), .0015f}, dark);
        }
        site.weather(m, .35f, .1f, .8f);
        out.meshes.push_back(std::move(m));
    }

    float bedding(float x, float y) const {
        // Gravel is raked level but heaps slightly against the tank walls.
        float ring = std::min(length(Vec2{x - spacing, y}), length(Vec2{x + spacing, y})) - radius;
        return pad + .016f * site.noise({x, y, 0}, 2.4f) + .014f * smoothstep(.2f, 0, std::max(0.f, ring));
    }

    Soil yard(float x, float y) const {
        Vec3 p{x, y, 0};
        float n = site.noise(p, .6f), fine = site.noise(p, 7);
        float dx = std::max({lo.x - x, x - hi.x, 0.f}), dy = std::max({lo.y - y, y - hi.y, 0.f}), d = std::hypot(dx, dy);
        float inside = smoothstep(3.6f, 1.2f, d + 1.5f * n);
        float path = smoothstep(.85f, .35f, std::abs(x - .25f * std::sin(y)) + .35f * n) * (y > hi.y ? 1.f : 0.f);
        float wet = 0;
        for (int k : {0, 1}) {
            float a = k ? -.42f : kPi + .42f;
            Vec3 q = base(k) + radial(a) * (radius + .95f);
            wet = std::max(wet, smoothstep(1.1f, .2f, length(Vec2{x - q.x, y - q.y}) + .7f * n));
        }
        wet = std::max(wet, .6f * smoothstep(.7f, .1f, length(Vec2{x, y - hi.y - .1f}) + .4f * n));
        Vec4 around{.094f, .064f, .038f, .149f}, bare{.142f, .106f, .071f, .2f}, damp{.042f, .03f, .019f, .075f};
        Vec4 c = blend(around * (1 + .3f * fine), bare * (1 + .35f * fine), saturate(.35f + .8f * path + n));
        c = blend(c, damp, saturate(wet * (.5f + 1.2f * site.env.moisture)));
        // Soil drifts partway up the outside of the lower timber.
        float z = .02f + .02f * n + .012f * fine + .035f * smoothstep(.3f, 0, d) - .02f * path;
        return feather(around, {z, c, .5f * wet}, inside);
    }

    void surroundings() {
        auto& h = out.terrain_hint;
        h.patch_radius = 28;
        h.slope_deg = 0;
        h.relief_amplitude = .05f;
        h.scatter_grass = false;
        h.accent_radius = 0;
        h.accent_material = h.ground_material = mat_id(B::SierraSoil);
        h.preferred_target_z = height * .55f;
        h.preferred_camera_dist = 11.5f;
        site.grade({0, .2f, 0}, {hi.x + 3.8f, hi.y + 3.8f}, 0, 7);
        site.ground("Worn yard", soil, mat_id(B::SierraSoil), {lo.x - 3.8f, lo.y - 3.8f}, {hi.x + 3.8f, hi.y + 3.8f}, 220, 170,
                    [&](float x, float y) {
                        Soil s = yard(x, y);
                        if (x > lo.x + .07f && x < hi.x - .07f && y > lo.y + .07f && y < hi.y - .07f) s.z = -.1f;
                        return s;
                    });
        site.ground("Pad bedding", gravel, gravelMat, {lo.x + .1f, lo.y + .1f}, {hi.x - .1f, hi.y - .1f}, 170, 100, [&](float x, float y) {
            float n = site.noise({x, y, 0}, 1.3f), fine = site.noise({x, y, 1}, 12);
            Vec4 c = blend({.135f, .122f, .103f, .175f}, {.085f, .073f, .058f, .125f}, saturate(.4f + n));
            return Soil{bedding(x, y) - .012f, c * (1 + .5f * fine), .15f * site.env.moisture};
        });
        auto rock = site.stones("Crushed gravel", gravel, mat_id(B::SierraGranite), 10, 1);
        auto blocked = [&](float x, float y, float margin) {
            return std::min(length(Vec2{x - spacing, y}), length(Vec2{x + spacing, y})) < radius - .05f + margin;
        };
        for (int i = 0; i < 21000; ++i) {
            Rng r(site.seed.child("gravel", i));
            float x = r.range(lo.x + .15f, hi.x - .15f), y = r.range(lo.y + .15f, hi.y - .15f), t = r.uniform();
            float size = .011f + .015f * t * t;
            if (blocked(x, y, -.5f * size)) continue;
            Vec3 tint = r.chance(.24f) ? Vec3{.86f, .78f, .68f} : Vec3{.8f, .8f, .78f};
            site.stone(rock, 10, r, {x, y, bedding(x, y) - .004f}, size, tint);
        }
        for (int i = 0; i < 2600; ++i) {
            // A little of the pad always migrates over the border.
            Rng r(site.seed.child("strays", i));
            float x = r.range(lo.x - 1.8f, hi.x + 1.8f), y = r.range(lo.y - 1.8f, hi.y + 1.8f), t = r.uniform();
            if (x > lo.x && x < hi.x && y > lo.y && y < hi.y) continue;
            float d = std::hypot(std::max({lo.x - x, x - hi.x, 0.f}), std::max({lo.y - y, y - hi.y, 0.f}));
            if (!r.chance(std::exp(-1.7f * d))) continue;
            site.stone(rock, 10, r, {x, y, std::max(0.f, yard(x, y).z)}, .008f + .016f * t * t);
        }
        constexpr int kinds = 12;
        auto tufts = site.tussocks(grass, kinds, .5f - .38f * site.env.moisture + .3f * std::abs(site.env.season - .4f));
        for (int i = 0; i < 40000; ++i) {
            Rng r(site.seed.child("grass", i));
            float reach = 46 * std::pow(r.uniform(), .8f), a = r.uniform() * kTwoPi, x = reach * std::cos(a), y = .2f + reach * std::sin(a);
            float d = std::hypot(std::max({lo.x - x, x - hi.x, 0.f}), std::max({lo.y - y, y - hi.y, 0.f}));
            if (d < .035f) continue;
            float n = site.noise({x, y, 0}, .55f);
            float path = smoothstep(.85f, .35f, std::abs(x - .25f * std::sin(y)) + .35f * n) * (y > hi.y ? 1.f : 0.f);
            float chance = (.5f + 1.0f * n) * smoothstep(.1f, 1.9f, d + .9f * n) + .55f * smoothstep(.28f, .05f, d);
            if (!r.chance(chance * (1 - .92f * path * smoothstep(9, 4, y)))) continue;
            float size = r.range(.4f, 1.15f) * (.8f + .65f * n) * (1 + .013f * reach) * lerpf(.6f, 1, smoothstep(.3f, 2, d));
            if (size < .15f) continue;
            float z = std::max(0.f, yard(x, y).z);
            site.tuft(tufts, kinds, r, {x, y, z}, size, {.78f, .86f, .66f});
        }
        litter();
    }

    void litter() {
        Mesh m = site.mesh("Dry leaves", leaves, site.finish("cistern_leaf", B::DryGrass, {.2f, .105f, .036f}, .36f, .8f));
        m.double_sided = true;
        auto leaf = [&](Rng& r, Vec3 p, float size) {
            Vec3 v = radial(r.uniform() * kTwoPi) * size, u = cross(Z, v) * r.range(.28f, .5f);
            float curl = r.range(.05f, .4f) * size, tint = r.range(-1, 1);
            for (float s : sides) {
                uint32_t k = m.positions.size();
                m.positions.insert(m.positions.end(), {p, p + v * .4f + u * s + Z * curl, p + v * .78f + u * (.6f * s) + Z * (.7f * curl), p + v + Z * (.2f * curl)});
                m.indices.insert(m.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
                SurfaceAttrs a;
                a.color_jitter = tint;
                m.attrs.insert(m.attrs.end(), 4, a);
            }
        };
        for (int k : {0, 1})
            for (int i = 0; i < 26; ++i) {
                // The strainers hold the leaves they were fitted to catch.
                Rng r(site.seed.child("strained", k * 100 + i));
                Vec2 d = r.disk() * .22f;
                if (length(d) < .07f) continue;
                leaf(r, base(k) + Vec3{d.x, d.y, height - .017f - .035f * (1 - dot(d, d) / square(.258f))}, r.range(.03f, .06f));
            }
        float fall = .35f + .65f * smoothstep(.6f, .78f, site.env.season);
        for (int i = 0; i < int(620 * fall); ++i) {
            Rng r(site.seed.child("fallen", i));
            float x = r.range(lo.x - 2.5f, hi.x + 2.5f), y = r.range(lo.y - 2.5f, hi.y + 2.5f);
            bool on = x > lo.x + .15f && x < hi.x - .15f && y > lo.y + .15f && y < hi.y - .15f;
            float ring = std::min(length(Vec2{x - spacing, y}), length(Vec2{x + spacing, y}));
            if (ring < radius + .02f || (on && r.chance(.45f))) continue;
            if (!on && x > lo.x && x < hi.x && y > lo.y && y < hi.y) continue;
            leaf(r, {x, y, on ? bedding(x, y) + .014f : std::max(0.f, yard(x, y).z) + .006f}, r.range(.03f, .065f));
        }
        geom_ops::compute_tangents(m);
        out.meshes.push_back(std::move(m));
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "poly_rainwater_cistern";
    out.category = "structure.agricultural";
    Cisterns c(out, seed, params, env);
    Mesh fittings = c.site.mesh("Lids, manifold and gauges", c.manifold, c.pvc);
    for (int k : {0, 1}) {
        c.shell(k);
        c.lid(fittings, k);
        c.sightTube(fittings, k);
    }
    c.plumbing(fittings);
    c.rainMain(fittings);
    c.site.weather(fittings, .3f, .25f);
    out.meshes.push_back(std::move(fittings));
    c.timbers();
    c.site.fasteners(c.steel, c.rust);
    // Frame the pad and tanks, leaving the yard out of the bounds.
    out.bounds = geom_ops::compute_asset_bounds(out);
    out.bounds.min.z = std::max(out.bounds.min.z, -.15f);
    c.surroundings();
    geom_ops::populate_surface_attrs(out);
    float volume = 2 * kPi * c.radius * c.radius * c.shoulder() * c.fill;
    out.estimated_mass_kg = 1000.0 * volume + 1000 + 1750 * (c.hi.x - c.lo.x) * (c.hi.y - c.lo.y) * c.pad;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("poly_rainwater_cistern", "structure.agricultural",
                    "Pair of ribbed polyethylene rainwater cisterns with PVC manifold, brass valves and sight tubes on a gravel pad",
                    generate)
