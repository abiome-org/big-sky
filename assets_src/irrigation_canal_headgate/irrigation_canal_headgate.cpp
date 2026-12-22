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

// Twin slide-gate check structure in a concrete-lined trapezoidal canal.
// Water runs toward +X. Z = 0 is the bank, with the canal cut below it.
struct Headgate {
    Site site;
    AssetGeometry& out;
    float length, depth, bed, slope, topHalf, throat, bay, pier, wallTop, upper, lower, open[2];
    static constexpr float wallHalf = .19f, deckFrom = .25f, deckWide = .92f;
    Mat cast, damp, zinc, grating, gatePaint, rust, screw, wheelPaint, white, silty, runoff, foam, silt;
    PartId lining, walls, gates, hoists, bridge, stream, armor, bank, grass, gauge;

    Headgate(AssetGeometry& asset, Seed seed, const AssetParams& params, const EnvState& env)
        : site(asset, seed, env), out(asset) {
        length = clampf(params.get_float("length", 10), 7, 18);
        depth = clampf(params.get_float("depth", 1.5f), 1.1f, 2.2f);
        bed = 1.0f;
        slope = 1.35f;
        topHalf = bed + slope * depth;
        bay = clampf(params.get_float("gate_width", 1.15f), .8f, 1.6f);
        pier = .3f;
        throat = bay + pier * .5f;
        wallTop = .34f;
        upper = -.36f - .12f * (1 - env.moisture);
        lower = upper - .5f * depth * .8f;
        open[0] = clampf(params.get_float("gate_opening", .30f), 0, .8f);
        open[1] = open[0] * .62f;

        lining = out.register_part("Trapezoidal canal lining", "canal.lining");
        walls = out.register_part("Headwall, piers and wingwalls", "canal.headwall");
        gates = out.register_part("Sluice gate leaves and guides", "canal.gate");
        hoists = out.register_part("Rising stems and handwheels", "canal.hoist");
        bridge = out.register_part("Grated footbridge", "canal.footbridge");
        stream = out.register_part("Canal water", "water.canal");
        armor = out.register_part("Riprap", "terrain.rock");
        bank = out.register_part("Backfill and berm road", "terrain.embankment");
        grass = out.register_part("Bank grasses", "vegetation.grass");
        gauge = out.register_part("Staff gauge", "canal.instrument");

        float w = site.wear;
        auto concrete = out.custom_materials.get(mat_id(B::WeatheredConcrete));
        concrete.name = "headgate_cast_concrete";
        concrete.micro_detail = MicroDetailType::LimeMortar;
        concrete.bump_scale = 48;
        concrete.bump_strength = .2f;
        concrete.weathering_tint = {.1f, .083f, .058f};
        cast = out.custom_materials.register_material(concrete);
        damp = mat_id(B::ConcreteDampAlgae);
        zinc = site.finish("headgate_galvanized", B::GalvanizedSteel, lerp({.47f, .485f, .49f}, {.34f, .34f, .33f}, w), .36f,
                           .44f + .15f * w, .6f);
        grating = site.finish("headgate_grating", B::GalvanizedSteel, lerp({.4f, .41f, .415f}, {.27f, .265f, .25f}, w), .3f,
                              .52f, .5f);
        gatePaint = site.finish("headgate_leaf_paint", B::DefaultNeutral, lerp({.05f, .115f, .12f}, {.085f, .115f, .11f}, w), .19f,
                                .5f, 0, .1f);
        rust = mat_id(B::RustedSteel);
        screw = site.finish("headgate_greased_stem", B::GalvanizedSteel, {.2f, .18f, .15f}, .2f, .34f, .7f);
        wheelPaint = site.finish("headgate_handwheel", B::DefaultNeutral, lerp({.36f, .034f, .02f}, {.25f, .06f, .036f}, w), .42f,
                                 .46f, 0, .12f);
        white = site.finish("headgate_gauge_enamel", B::DefaultNeutral, {.62f, .62f, .59f}, .66f, .35f, 0, .2f);
        foam = site.finish("headgate_foam", B::DefaultNeutral, {.36f, .37f, .33f}, .3f, .9f);
        silt = site.finish("headgate_suspended_silt", B::DefaultNeutral, {.11f, .095f, .055f}, .1f, .95f);
        auto pond = out.custom_materials.get(mat_id(B::ShallowWater));
        pond.name = "headgate_silty_water";
        pond.reflectance = Spectrum12::from_rgb_and_nir({.052f, .055f, .032f}, .02f);
        pond.transmittance = Spectrum12::from_rgb_and_nir({.5f, .56f, .36f}, .04f);
        silty = out.custom_materials.register_material(pond);
        pond.name = "headgate_fast_water";
        pond.roughness = .085f;
        runoff = out.custom_materials.register_material(pond);
        if (env.snow_load > .5f && env.season < .15f) silty = white;
    }

    static float square(float x) { return x * x; }
    float gateY(int i) const { return (i ? 1 : -1) * .5f * (bay + pier); }

    // Side slope height of the finished lining at a distance from midstream.
    float invert(float y) const { return std::min(.0f, -depth + std::max(0.f, std::abs(y) - bed) / slope); }

    void stain(Mesh& m) {
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        m.vertex_albedo.clear();
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], n = m.normals[i];
            float level = p.x < 0 ? upper : lower, above = p.z - level;
            float blotch = site.noise(p, 1.1f, 4), fine = site.noise(p, 9);
            float run = site.noise(p * Vec3{1, 1, .1f}, 8);
            float lift = std::abs(std::remainder(p.z + .02f, .4f));
            float seam = std::abs(n.z) < .3f ? smoothstep(.009f, .002f, lift) : 0;
            // Seasonal high-water marks leave a silt band and a dark algal one.
            float algae = smoothstep(.2f, .0f, above + .12f * blotch + .05f * fine);
            float silt = smoothstep(.6f, .15f, above + .25f * blotch) * (1 - algae);
            float drip = smoothstep(.05f, .5f, run) * (1 - std::abs(n.z)) * smoothstep(-.9f, .1f, p.z);
            Vec4 c{.225f, .209f, .178f, .25f};
            c = c * (1 + .3f * blotch + .14f * fine);
            c = blend(c, {.15f, .125f, .086f, .19f}, .55f * silt);
            c = blend(c, {.082f, .078f, .066f, .12f}, site.wear * .7f * drip);
            c = blend(c, {.043f, .05f, .026f, .13f}, .85f * algae);
            m.vertex_albedo.push_back(c * (1 - .3f * seam));
            auto& a = m.attrs[i];
            a.moisture = .75f * smoothstep(.13f, -.02f, above + .06f * blotch);
            a.wear = .25f * site.wear;
        }
        geom_ops::compute_tangents(m);
    }

    template <class F> void sheet(Mesh& m, int nx, int ny, F point, bool flip = false) {
        uint32_t base = m.positions.size();
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float u = float(i) / nx, v = float(j) / ny;
                m.positions.push_back(point(u, v));
                m.uvs.push_back({u, v});
                if (i == nx || j == ny) continue;
                uint32_t a = base + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                if (flip) std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
    }

    // Slip-formed panels with tooled joints. The lip turns down into the bank.
    void canalLining() {
        Mesh m = site.mesh("Canal lining", lining, cast);
        std::vector<Vec2> section;
        auto line = [&](Vec2 a, Vec2 b, int n) {
            for (int i = 0; i < n; ++i) section.push_back(a + (b - a) * (float(i) / n));
        };
        float lip = .3f;
        line({-topHalf - lip, -.42f}, {-topHalf - lip, .045f}, 5);
        line({-topHalf - lip, .045f}, {-topHalf, .045f}, 5);
        line({-topHalf, .045f}, {-bed, -depth}, 44);
        line({-bed, -depth}, {bed, -depth}, 24);
        line({bed, -depth}, {topHalf, .045f}, 44);
        line({topHalf, .045f}, {topHalf + lip, .045f}, 5);
        line({topHalf + lip, .045f}, {topHalf + lip, -.42f}, 5);
        section.push_back({topHalf + lip, -.42f});
        int panels = int(std::round(length / 2.5f));
        for (int k = 0; k < panels; ++k) {
            Rng r(site.seed.child("panel", k));
            float x0 = -length * .5f + length * k / panels, x1 = x0 + length / panels, settle = r.range(-.007f, .004f);
            sheet(m, 46, int(section.size()) - 1, [&](float u, float v) {
                Vec2 q = section[std::lround(v * (section.size() - 1))];
                float edge = std::min(u, 1 - u) * (x1 - x0);
                float tool = .011f * smoothstep(.02f, .0f, edge);
                Vec3 p{lerpf(x0, x1, u), q.x, q.y + settle - tool};
                // One long shrinkage crack wanders across each slope.
                float crack = std::abs(p.y - 2.1f - .2f * site.noise({p.x, float(k), 2}, 1.6f, 4)) ;
                p.z -= .006f * smoothstep(.02f, .0f, crack) + .004f * site.noise(p, 2.2f);
                return p;
            }, true);
        }
        // Cutoff toes close the two ends below the earth section.
        for (float s : sides)
            sheet(m, 1, int(section.size()) - 1, [&](float u, float v) {
                Vec2 q = section[std::lround(v * (section.size() - 1))];
                return Vec3{s * length * .5f, q.x, q.y - .55f * u};
            }, s > 0);
        stain(m);
        out.meshes.push_back(std::move(m));
    }

    // Vertical slab between two plan points with independent end heights.
    void slab(Mesh& m, Vec3 a, Vec3 b, float thick, float floor, float za, float zb) {
        Vec3 d = normalize(Vec3{b.x - a.x, b.y - a.y, 0}), n = cross(Z, d) * (thick * .5f);
        float run = std::hypot(b.x - a.x, b.y - a.y);
        int nx = std::max(2, int(run / .06f)), nz = 34;
        auto point = [&](float u, float v, float s) {
            Vec3 p = lerp(a, b, u) + n * s;
            p.z = lerpf(floor, lerpf(za, zb, u), v);
            return p;
        };
        sheet(m, nx, nz, [&](float u, float v) { return point(u, v, -1); });
        sheet(m, nx, nz, [&](float u, float v) { return point(u, v, 1); }, true);
        sheet(m, nx, 3, [&](float u, float v) { return point(u, 1, 2 * v - 1); });
        for (float e : {0.f, 1.f})
            sheet(m, 4, nz, [&](float u, float v) { return point(e, v, 2 * u - 1); }, e == 0);
    }

    void headwall() {
        Mesh m = site.mesh("Headwall and wingwalls", walls, cast);
        float floor = -depth - .5f, reach = topHalf + .42f, sill = -depth + .02f, lintel = -depth + 1.02f;
        auto block = [&](Vec3 lo, Vec3 hi) {
            slab(m, {lo.x, (lo.y + hi.y) * .5f, 0}, {hi.x, (lo.y + hi.y) * .5f, 0}, hi.y - lo.y, lo.z, hi.z, hi.z);
        };
        // Cross wall in three lifts around the two gate openings.
        for (float s : sides) {
            float a = throat, b = reach;
            slab(m, {0, s * a, 0}, {0, s * b, 0}, 2 * wallHalf, floor, wallTop, wallTop);
        }
        slab(m, {0, -throat, 0}, {0, throat, 0}, 2 * wallHalf, lintel, wallTop, wallTop);
        slab(m, {0, -throat, 0}, {0, throat, 0}, 2 * wallHalf, floor, sill, sill);
        // Center pier with a cutwater nose toward the current.
        block({-.95f, -pier * .5f, floor}, {1.25f, pier * .5f, wallTop - .16f});
        sheet(m, 12, 34, [&](float u, float v) {
            float a = lerpf(kHalfPi, 3 * kHalfPi, u);
            return Vec3{-.95f + .3f * std::cos(a), pier * .5f * std::sin(a), lerpf(floor, wallTop - .16f, v)};
        });
        sheet(m, 12, 3, [&](float u, float v) {
            float a = lerpf(kHalfPi, 3 * kHalfPi, u);
            return Vec3{-.95f + .3f * v * std::cos(a), pier * .5f * v * std::sin(a), wallTop - .16f};
        }, true);
        // Abutments carry the banks, then flare at 40 degrees to the lining.
        for (float s : sides)
            for (float e : sides) {
                Vec3 a{e * wallHalf * .5f, s * (throat + .13f), 0}, b{e * 1.38f, s * (throat + .13f), 0};
                Vec3 c{e * 3.05f, s * (topHalf + .16f), 0};
                slab(m, a, b, .26f, floor, wallTop - .16f, wallTop - .16f);
                slab(m, b, c, .24f, floor, wallTop - .16f, .1f);
            }
        stain(m);
        out.meshes.push_back(std::move(m));

        Mesh caps = site.mesh("Chamfered coping", walls, cast);
        Fab f{caps, walls, site.bolts};
        for (float s : sides) {
            f.box({0, s * (throat + reach) * .5f, wallTop + .035f}, {2 * wallHalf + .07f, reach - throat + .02f, .085f}, cast, .016f, s * .2f);
            for (float e : sides) {
                float z = wallTop - .16f + .03f;
                f.box({e * .79f, s * (throat + .13f), z}, {1.2f, .32f, .07f}, cast, .013f, -.1f);
                Vec3 b{e * 1.38f, s * (throat + .13f), z}, c{e * 3.07f, s * (topHalf + .17f), .13f};
                f.beam(b, c, .3f, .07f, cast, Z, .013f, .1f * e);
            }
        }
        f.box({0, 0, wallTop + .035f}, {2 * wallHalf + .07f, 2 * throat - .02f, .085f}, cast, .016f);
        site.weather(caps, .35f, 0);
        out.meshes.push_back(std::move(caps));
    }

    void gateAssembly(Mesh& m) {
        Fab f{m, gates, site.bolts};
        float face = -wallHalf - .035f, height = 1.14f, yoke = wallTop + 1.28f;
        for (int i = 0; i < 2; ++i) {
            float y = gateY(i), lift = open[i], z0 = -depth + .02f + lift, half = bay * .5f + .055f;
            // Skin plate on channel stiffeners, sliding on the upstream face.
            f.box({face - .008f, y, z0 + height * .5f}, {.01f, 2 * half, height}, gatePaint, .002f);
            for (float t : {.045f, .3f, .55f, .8f, .955f}) {
                f.box({face - .038f, y, z0 + height * t}, {.05f, 2 * half - .05f, .008f}, gatePaint, .001f);
                f.box({face - .062f, y, z0 + height * t - .018f}, {.007f, 2 * half - .05f, .04f}, gatePaint, .001f);
            }
            for (float t : {-1.f, 0.f, 1.f})
                f.box({face - .038f, y + t * (half - .03f), z0 + height * .5f}, {.05f, .009f, height}, gatePaint, .001f);
            f.box({face - .02f, y, z0 - .012f}, {.022f, 2 * half, .034f}, rust, .003f);
            for (float s : sides) {
                float gy = y + s * (half + .012f);
                f.beam({face - .012f, gy, -depth}, {face - .012f, gy, yoke}, .09f, .012f, zinc, Y);
                f.beam({face - .075f, gy - s * .034f, -depth}, {face - .075f, gy - s * .034f, yoke - .02f}, .012f, .07f, zinc, Y);
                f.beam({face - .042f, gy + s * .006f, -depth}, {face - .042f, gy + s * .006f, yoke}, .066f, .012f, zinc, Y);
                for (float z = -depth + .2f; z < wallTop; z += .27f) f.bolt({face - .019f, gy + s * .025f, z}, -X, .95f);
            }
            // Yoke: back-to-back channels carry the hoist nut.
            for (float d : {-.075f, .035f}) f.beam({face + d, y - half - .06f, yoke + .055f}, {face + d, y + half + .06f, yoke + .055f}, .012f, .11f, zinc);
            for (float d : {-.095f, .055f})
                for (float z : {.006f, .104f}) f.beam({face + d, y - half - .06f, yoke + z}, {face + d, y + half + .06f, yoke + z}, .046f, .009f, zinc);
            for (float s : sides)
                for (float d : {.03f, .08f}) f.bolt({face - .083f, y + s * (half + .01f), yoke + d}, -X, 1.1f);

            auto h = f.as(hoists).local(at({face - .02f, y, yoke + .11f}));
            h.box({0, 0, .008f}, {.21f, .22f, .016f}, zinc, .003f);
            h.lathe({{.0f, .016f}, {.078f, .016f}, {.078f, .032f}, {.055f, .05f}, {.05f, .19f}, {.062f, .2f}, {.062f, .225f}, {.04f, .24f}, {0, .24f}}, wheelPaint, 28);
            for (int k = 0; k < 4; ++k) h.bolt(radial(kHalfPi * k + kPi * .25f) * .098f + Z * .016f, Z, .8f);
            float bottom = z0 + height * .8f - (yoke + .11f), top = .33f + lift + .42f;
            h.rod({0, 0, bottom}, {0, 0, top}, .0175f, screw, 16);
            // Acme thread, one closely spaced helix per visible length.
            std::vector<Vec3> helix;
            for (float a = 0, z = -.45f; z < top - .02f; a += .5f, z += .5f * .011f / kTwoPi)
                helix.push_back(radial(a) * .0175f + Z * z);
            if (helix.size() > 2) {
                CurveSet thread;
                thread.name = "Stem thread";
                thread.type = CurveSet::CurveType::RoundBSpline;
                thread.material = screw;
                thread.part = hoists;
                for (auto& p : helix) p = h.frame.transform_point(p);
                thread.add_strand(helix, std::vector<float>(helix.size(), .0027f));
                out.curves.push_back(std::move(thread));
            }
            h.rod({0, 0, top}, {0, 0, top + .03f}, .026f, rust, 8);
            h.box({0, 0, bottom + .02f}, {.09f, .05f, .12f}, zinc, .004f);
            handwheel(h.local(at({0, 0, .285f}) * Mat4::rotation_z(.35f + 1.2f * i)), .285f);
        }
        // Enamel staff gauge on the upstream abutment.
        auto g = f.as(gauge);
        Vec3 s0{-.62f, throat - .006f, -.42f};
        g.box(s0 + Y * -.001f, {.09f, .008f, 1.0f}, white, .001f);
        for (int k = 0; k < 20; ++k) {
            float w = k % 5 ? .026f : .055f;
            g.box(s0 + Vec3{-.045f + w * .5f, -.0062f, -.47f + .049f * k}, {w, .002f, .011f}, k % 10 ? screw : wheelPaint);
        }
    }

    void handwheel(Fab w, float r) {
        w.torus(r, .0165f, wheelPaint, 48, 10);
        w.lathe({{0, -.05f}, {.042f, -.05f}, {.05f, -.035f}, {.05f, .03f}, {.038f, .045f}, {0, .045f}}, wheelPaint, 24);
        for (int i = 0; i < 5; ++i) {
            // Cast spokes dish slightly between hub and rim.
            Vec3 d = radial(kTwoPi * i / 5);
            w.hose({d * .035f - Z * .02f, d * (.4f * r) - Z * .022f, d * (.75f * r) - Z * .008f, d * r}, .0115f, wheelPaint, 8);
        }
        Vec3 grip = radial(.4f) * r;
        w.rod(grip, grip + Z * .1f, .012f, screw, 10);
    }

    // Bar grating on channel stringers, with pipe handrails on both sides.
    void footbridge(Mesh& m) {
        Fab f{m, bridge, site.bolts};
        float x0 = deckFrom, x1 = x0 + deckWide, half = topHalf + .38f, z = wallTop + .13f;
        for (float x : {x0 + .02f, x1 - .02f}) {
            float in = x < x0 + .1f ? 1.f : -1.f;
            f.box({x, 0, z - .09f}, {.009f, 2 * half, .17f}, zinc, .001f);
            for (float d : {-.17f, -.008f}) f.box({x + in * .03f, 0, z + d}, {.06f, 2 * half, .01f}, zinc, .001f);
        }
        for (int i = 0; i <= 6; ++i) f.angle({x0, lerpf(-half + .1f, half - .1f, i / 6.f), z - .03f}, {x1, lerpf(-half + .1f, half - .1f, i / 6.f), z - .03f}, .05f, zinc);
        int bars = int(2 * half / .034f);
        Mesh grid = site.mesh("Bar grating", bridge, grating);
        for (int i = 0; i <= bars; ++i) {
            float y = -half + 2 * half * i / bars;
            append_mesh(grid, geom_ops::make_box({deckWide * .5f - .012f, .0024f, .016f}, grating, bridge), at({(x0 + x1) * .5f, y, z + .015f}));
        }
        for (int i = 0; i < 9; ++i) {
            float x = lerpf(x0 + .05f, x1 - .05f, i / 8.f);
            append_mesh(grid, geom_ops::make_box({.003f, half, .003f}, grating, bridge), at({x, 0, z + .029f}));
        }
        for (float x : {x0 + .012f, x1 - .012f})
            append_mesh(grid, geom_ops::make_box({.003f, half, .019f}, grating, bridge), at({x, 0, z + .014f}));
        f.add(grid);
        constexpr int posts = 6;
        for (float x : {x0 + .02f, x1 - .02f}) {
            float outward = x < x0 + .1f ? -1.f : 1.f;
            float px = x + outward * .032f;
            for (int i = 0; i < posts; ++i) {
                float y = lerpf(-half + .12f, half - .12f, i / (posts - 1.f));
                f.rod({px, y, z - .16f}, {px, y, z + 1.06f}, .0212f, zinc, 16);
                f.box({px - outward * .004f, y, z - .09f}, {.05f, .1f, .14f}, zinc, .003f);
                for (float d : {-.05f, .04f}) f.bolt({px + outward * .021f, y, z - .09f + d}, X * outward, .8f);
            }
            float a = -half + .12f, b = half - .12f;
            // Continuous rail returns down to the mid rail at each end.
            f.pipe({{px, a, z + .55f}, {px, a - .22f, z + .55f}, {px, a - .22f, z + 1.07f}, {px, b + .22f, z + 1.07f}, {px, b + .22f, z + .55f}, {px, a, z + .55f}}, .0212f, zinc, .09f, 16);
            f.box({px - outward * .03f, 0, z + .075f}, {.005f, 2 * half, .1f}, zinc, .001f);
        }
        for (float s : sides) {
            f.box({(x0 + x1) * .5f, s * (half + .14f), z - .17f}, {deckWide + .3f, .34f, .3f}, cast, .015f);
            f.box({(x0 + x1) * .5f, s * (half + .44f), z - .3f}, {deckWide + .1f, .34f, .22f}, cast, .015f);
        }
    }

    void water() {
        // Extra rows near the gates resolve standing waves and foam.
        auto pool = [&](bool down) {
            Mesh m = site.mesh(down ? "Tailwater" : "Headwater", stream, down ? runoff : silty);
            float level = down ? lower : upper, half = bed + slope * (level + depth) + .12f;
            int nx = down ? 330 : 200, ny = down ? 190 : 60;
            sheet(m, nx, ny, [&](float u, float v) {
                float x = 58 * u * u * u + 4.0f * u, y = (2 * v - 1) * half * (1 + .32f * smoothstep(4.5f, 8, x));
                Vec3 p{down ? x : -x, y, 0};
                float n = gradient_noise(site.offset + p * Vec3{2.2f, 5, 1}) + .5f * gradient_noise(site.offset + p * 9);
                float z = level + (down ? .008f : .0035f) * n;
                if (down) {
                    float jump = std::exp(-square((x - 1.55f) / .6f)), fade = std::exp(-x * .28f);
                    float jet = 0;
                    for (int i : {0, 1}) jet = std::max(jet, std::exp(-square((y - gateY(i)) / (.5f * bay))) * (open[i] > .02f ? 1.f : 0.f));
                    z += .055f * jump * jet * (1 + 1.3f * site.noise(p, 3.4f)) - .13f * jet * smoothstep(1.2f, .1f, x);
                    z += .02f * fade * std::sin(8.5f * x + 2.2f * site.noise(p, 1.3f) + 1.3f * std::abs(y)) * (.4f + jet);
                    z += .014f * fade * site.noise(p, 11);
                } else
                    z -= .03f * std::exp(-x * 2.2f);
                return Vec3{p.x, p.y, z};
            }, !down);
            geom_ops::compute_tangents(m);
            geom_ops::ensure_attrs(m);
            if (down) {
                for (size_t t = 0; t < m.indices.size(); t += 3) {
                    Vec3 p = (m.positions[m.indices[t]] + m.positions[m.indices[t + 1]] + m.positions[m.indices[t + 2]]) / 3;
                    float jet = 0;
                    for (int i : {0, 1}) jet = std::max(jet, std::exp(-square((p.y - gateY(i)) / (.62f * bay))) * smoothstep(0, .2f, open[i]));
                    Vec3 q{p.x, p.y, 0};
                    float lace = std::abs(site.noise(q * Vec3{.55f, 1.25f, 1}, 4.2f, 4)), cell = worley_noise(site.offset + q * Vec3{7, 11, 1}).x;
                    float cover = jet * smoothstep(.35f, 1.15f, p.x) * std::exp(-std::max(0.f, p.x - 1.7f) * .62f);
                    bool white = cover > .22f + 2.3f * lace + .42f * smoothstep(.1f, .45f, cell);
                    // Flecks strung along the current mark the slower margins.
                    white |= p.x > 1.5f && p.x < 14 && site.noise(q * Vec3{.35f, 1.6f, 1}, 3.2f, 4) > .47f + .02f * p.x && cell < .3f;
                    m.face_materials.push_back(white ? foam : runoff);
                }
            }
            out.meshes.push_back(std::move(m));

            // Suspended silt scatters light back from the upper water column,
            // so the bed only shows through at the shallow margins.
            Mesh haze = site.mesh("Suspended silt", stream, silt);
            sheet(haze, 150, 36, [&](float u, float v) {
                float x = 58 * u * u * u + 4.0f * u, y = (2 * v - 1) * half * (1 + .32f * smoothstep(4.5f, 8, x));
                Vec3 p{down ? x : -x, y, 0};
                float plume = site.noise(p * Vec3{.5f, 1.4f, 1}, 1.1f, 4);
                haze.vertex_albedo.push_back(blend({.082f, .073f, .04f, .07f}, {.15f, .128f, .078f, .13f}, saturate(.45f + 1.3f * plume)));
                return Vec3{p.x, p.y, level - (down ? .2f : .3f) + .03f * plume};
            }, !down);
            geom_ops::compute_tangents(haze);
            geom_ops::ensure_attrs(haze);
            out.meshes.push_back(std::move(haze));
        };
        pool(false);
        pool(true);
    }

    // Gravel service berms, backfill behind the walls and wet earth margins.
    Soil berm(float x, float y) const {
        Vec3 p{x, y, 0};
        float ay = std::abs(y), n = site.noise(p, .6f), fine = site.noise(p, 7);
        float edge = std::min(7.8f - std::abs(x), 7.6f - ay), inside = smoothstep(0, 2.6f, edge + 1.5f * n);
        float road = smoothstep(.1f, .7f, ay - topHalf - .5f + .3f * n) * smoothstep(3.6f, 2.3f, ay - topHalf + .7f * n);
        float rut = std::min(std::abs(ay - topHalf - .95f), std::abs(ay - topHalf - 2.35f)) + .07f * n;
        float track = smoothstep(.3f, .1f, rut) * road;
        Vec4 soil{.094f, .064f, .038f, .149f}, gravel{.178f, .15f, .115f, .215f}, fill{.13f, .1f, .07f, .19f};
        Vec4 c = blend(fill * (1 + .4f * fine), gravel * (1 + .25f * fine), .8f * road);
        c = c * (1 + .14f * track);
        float z = .012f + .014f * fine + .022f * n - .022f * track;
        // Behind the wingwalls the surface follows the wall crest down.
        return feather(soil, {z, c, .22f * site.env.moisture}, inside);
    }

    void earthworks() {
        auto& h = out.terrain_hint;
        h.patch_radius = 42;
        h.slope_deg = 0;
        h.relief_amplitude = .04f;
        h.scatter_grass = false;
        h.accent_radius = 0;
        h.accent_material = h.ground_material = mat_id(B::SierraSoil);
        h.preferred_target_z = -.1f;
        h.preferred_camera_dist = length * 1.45f;
        site.grade({}, {60, 9}, 0, 8);
        // A smoothstep bank bulges above a straight one near the crest, so
        // the excavation is wider than the lining and hidden by its lip.
        site.grade({}, {62, bed + .27f}, -depth - .12f, slope * depth + .02f, Kind::ChannelTrough, mat_id(B::DampSoil));
        for (float s : sides) {
            // The two banks are separate meshes that stop at the lining lip.
            float lo = topHalf + .27f, hi = 7.8f;
            site.ground("Service berm", bank, mat_id(B::SierraSoil), {-8, s > 0 ? lo : -hi}, {8, s > 0 ? hi : -lo}, 200, 70,
                        [&](float x, float y) { return berm(x, y); });
            // Backfill between the throat, the wingwalls and the banks.
            Mesh fill = site.mesh("Wingwall backfill", bank, mat_id(B::GravelRoad));
            for (float e : sides)
                sheet(fill, 40, 26, [&](float u, float v) {
                    float x = lerpf(.1f, 3.0f, u);
                    float wall = throat + .16f + std::max(0.f, x - 1.38f) / 1.67f * (topHalf - throat + .03f);
                    float y = lerpf(wall, topHalf + .5f, v);
                    Vec3 p{e * x, s * y, 0};
                    p.z = lerpf(.12f, .02f, smoothstep(1.2f, 3.0f, x)) * (1 - .8f * v) + .02f * site.noise(p, 4);
                    return p;
                }, s * e < 0);
            geom_ops::compute_tangents(fill);
            geom_ops::ensure_attrs(fill);
            out.meshes.push_back(std::move(fill));
        }
    }

    float earth(float x, float y) const {
        if (std::abs(y) > topHalf + .27f && std::abs(x) < 7.9f) return std::max(0.f, berm(x, y).z);
        return geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, site.seed);
    }

    // True where a structure or the lined prism already occupies the plan.
    bool built(float x, float y, float margin) const {
        float ax = std::abs(x), ay = std::abs(y);
        if (ax < length * .5f + margin && ay < topHalf + .3f + margin) return true;
        return x > deckFrom - .3f - margin && x < deckFrom + deckWide + .3f + margin && ay < topHalf + 1.1f + margin;
    }

    void dressing() {
        auto quarry = out.custom_materials.get(mat_id(B::SierraGranite));
        quarry.name = "headgate_quarry_rock";
        quarry.micro_detail = MicroDetailType::LimeMortar;
        quarry.reflectance = Spectrum12::from_rgb_and_nir({.2f, .18f, .152f}, .25f);
        auto rock = site.stones("Angular riprap", armor, out.custom_materials.register_material(quarry), 12, 2);
        auto chips = site.stones("Berm gravel", armor, mat_id(B::GravelRoad), 6, 1);
        for (int i = 0; i < 2600; ++i) {
            Rng r(site.seed.child("riprap", i));
            float e = r.chance(.68f) ? 1.f : -1.f, t = r.uniform();
            float x = e * (length * .5f + .1f + 3.4f * t), y = r.range(-topHalf - .5f, topHalf + .5f);
            float size = r.range(.07f, .24f) * (1 - .45f * t);
            if (!r.chance(1.05f - .85f * t)) continue;
            float z = earth(x, y);
            float level = e > 0 ? lower : upper;
            if (z < level - .22f) continue;
            float shade = r.range(.72f, 1.02f) * (z < level + .08f ? .5f : 1);
            site.stone(rock, 12, r, {x, y, z + size * .12f}, size, Vec3{1, .97f, .9f} * shade);
        }
        for (int i = 0; i < 620; ++i) {
            // Loose armor fills the pockets behind each wingwall.
            Rng r(site.seed.child("pocket", i));
            float s = r.chance(.5f) ? 1.f : -1.f, e = r.chance(.5f) ? 1.f : -1.f, u = r.uniform(), v = r.uniform();
            float x = lerpf(1.55f, 2.85f, u), wall = throat + .36f + std::max(0.f, x - 1.38f) / 1.67f * (topHalf - throat);
            float size = r.range(.035f, .12f), y = lerpf(wall, topHalf + .3f, v);
            if (y < wall) continue;
            site.stone(rock, 12, r, {e * x, s * y, .07f}, size, Vec3{.95f, .92f, .85f});
        }
        for (int i = 0; i < 7600; ++i) {
            Rng r(site.seed.child("gravel", i));
            float x = r.range(-7.4f, 7.4f), s = r.chance(.5f) ? 1.f : -1.f, y = s * (topHalf + r.range(.32f, 3.7f)), t = r.uniform();
            if (built(x, y, .02f)) continue;
            site.stone(chips, 6, r, {x, y, earth(x, y)}, .008f + .028f * t * t * t);
        }
        constexpr int kinds = 12;
        auto tufts = site.tussocks(grass, kinds, .62f - .4f * site.env.moisture);
        for (int i = 0; i < 34000; ++i) {
            Rng r(site.seed.child("grass", i));
            float reach = 40 * std::pow(r.uniform(), .8f), a = r.uniform() * kTwoPi;
            float x = reach * std::cos(a), y = reach * std::sin(a), ay = std::abs(y);
            if (built(x, y, .03f)) continue;
            float z = earth(x, y), level = x > 0 ? lower : upper;
            if (z < level + .03f && ay < topHalf + .3f) continue;
            float n = site.noise({x, y, 0}, .6f);
            float road = smoothstep(.15f, .6f, ay - topHalf - .4f + .3f * n) * smoothstep(3.6f, 2.6f, ay - topHalf + .7f * n);
            float fringe = smoothstep(.9f, .1f, z - level) * (ay < topHalf + .3f ? 1.f : 0.f);
            float lip = std::exp(-square((ay - topHalf - .42f) / .17f));
            float chance = (.62f + .9f * n) * (1 - .93f * road) + .5f * fringe + .5f * lip;
            if (std::abs(x) < length * .5f + 2.6f && ay < topHalf + .3f) chance *= .25f;
            if (!r.chance(chance)) continue;
            float size = r.range(.45f, 1.2f) * (.85f + .6f * n + .35f * fringe) * (1 + .014f * reach) * (1 - .35f * road);
            Vec3 tint = lerp(Vec3{.85f, .84f, .72f}, Vec3{.72f, .88f, .6f}, fringe);
            site.tuft(tufts, kinds, r, {x, y, z}, std::max(.25f, size), tint);
        }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "irrigation_canal_headgate";
    out.category = "structure.agricultural";
    Headgate g(out, seed, params, env);
    g.canalLining();
    g.headwall();
    Mesh steel = g.site.mesh("Gates, hoists and footbridge", g.gates, g.zinc);
    g.gateAssembly(steel);
    g.footbridge(steel);
    g.site.weather(steel, .28f, 0);
    out.meshes.push_back(std::move(steel));
    g.site.fasteners(g.zinc, g.rust);
    // Frame the structure alone; the canal reach and banks continue past it.
    out.bounds = geom_ops::compute_asset_bounds(out);
    g.water();
    g.earthworks();
    g.dressing();
    geom_ops::populate_surface_attrs(out);
    out.estimated_mass_kg = 5200.0 * g.length + 21000;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("irrigation_canal_headgate", "structure.agricultural",
                    "Concrete irrigation canal headgate with twin slide gates, handwheel hoists and a grated footbridge",
                    generate)
