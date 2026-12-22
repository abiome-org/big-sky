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

constexpr float rowPitch = .762f; // 30 in corn rows
constexpr float tireRadius = .632f;
constexpr float rutDepth = .052f;

// One pivot point, one 48 m truss and its drive tower. X runs along the
// span, and the tower rolls along Y on a circle about the pivot point.
struct Pivot {
    Site site;
    AssetGeometry& out;
    float span, half, deck, rise, crop, track;
    int bays;
    bool center, planted;
    Mat zinc, dull, rust, rubber, poly, black, enamel, castIron, motor, brass, teal, concrete, corn;
    PartId main, truss, tower, drive, wheels, drops, control, base, soil, plants;

    Pivot(AssetGeometry& asset, Seed seed, const AssetParams& params, const EnvState& env)
        : site(asset, seed, env), out(asset) {
        span = clampf(params.get_float("span_m", 48), 30, 60);
        deck = clampf(params.get_float("pipe_height", 3.95f), 3.2f, 5.2f);
        center = params.get_float("pivot_point", 1) >= .5f;
        half = span * .5f;
        rise = .0155f * span;
        bays = int(std::round(span / 6));
        track = span + .33f;
        // Knee-high corn in early summer, stubble once the field is cut.
        float grown = smoothstep(.2f, .62f, env.season);
        crop = params.get_float("crop_height", lerpf(.16f, .62f, grown));
        planted = env.season > .16f && env.season < .9f && crop > .05f;

        main = out.register_part("Arched water main", "irrigation.pipeline");
        truss = out.register_part("Truss rods and V-struts", "irrigation.truss");
        tower = out.register_part("A-frame drive tower", "irrigation.tower");
        drive = out.register_part("Center drive and gearboxes", "irrigation.drivetrain");
        wheels = out.register_part("Drive wheels", "irrigation.wheel");
        drops = out.register_part("Drop hoses and sprinklers", "irrigation.sprinkler");
        control = out.register_part("Control panel and span cable", "irrigation.electrical");
        base = out.register_part("Pivot point and pad", "irrigation.pivot");
        soil = out.register_part("Irrigated soil and wheel track", "terrain.cropland");
        plants = out.register_part("Row corn", "vegetation.crop");

        float w = site.wear;
        zinc = site.finish("pivot_galvanized", B::GalvanizedSteel, lerp({.47f, .49f, .5f}, {.33f, .335f, .325f}, w),
                           .36f, .42f + .16f * w, .62f);
        dull = site.finish("pivot_angle_iron", B::GalvanizedSteel, lerp({.4f, .415f, .42f}, {.27f, .27f, .26f}, w), .3f,
                           .5f + .14f * w, .5f);
        rust = mat_id(B::RustedSteel);
        rubber = site.finish("pivot_tire", B::DefaultNeutral, {.029f, .027f, .025f}, .038f, .84f);
        poly = site.finish("pivot_drop_hose", B::DefaultNeutral, {.022f, .023f, .025f}, .034f, .46f);
        black = site.finish("pivot_cable_jacket", B::DefaultNeutral, {.018f, .018f, .02f}, .03f, .6f);
        enamel = site.finish("pivot_panel_enamel", B::DefaultNeutral, {.55f, .56f, .54f}, .6f, .38f, 0, .15f);
        castIron = site.finish("pivot_gear_housing", B::DefaultNeutral, {.115f, .125f, .13f}, .17f, .56f, .1f);
        motor = site.finish("pivot_motor_blue", B::DefaultNeutral, {.045f, .105f, .2f}, .24f, .47f, 0, .1f);
        brass = site.finish("pivot_weight", B::GalvanizedSteel, {.21f, .2f, .18f}, .26f, .55f, .5f);
        teal = site.finish("pivot_nozzle", B::DefaultNeutral, {.03f, .19f, .2f}, .4f, .4f);
        concrete = mat_id(B::WeatheredConcrete);

        auto leaf = out.custom_materials.get(mat_id(B::LiveGrass));
        float cured = smoothstep(.66f, .84f, env.season);
        leaf.name = "pivot_corn_leaf";
        leaf.reflectance =
            Spectrum12::from_rgb_and_nir(lerp({.042f, .092f, .022f}, {.31f, .22f, .09f}, cured), lerpf(.5f, .42f, cured));
        leaf.transmittance = Spectrum12::from_rgb_and_nir(lerp({.035f, .1f, .012f}, {.13f, .09f, .03f}, cured), .33f);
        leaf.coat_weight = .1f;
        leaf.roughness = .54f;
        corn = out.custom_materials.register_material(leaf);
        auto dusty = out.custom_materials.get(rubber);
        dusty.weathering_tint = {.17f, .125f, .085f};
        rubber = out.custom_materials.set_material(dusty);
    }

    float crown(float x) const {
        float t = clampf(x / half, -1, 1);
        return deck + rise * (1 - t * t);
    }
    Vec3 pipeAt(float x) const { return {x, 0, crown(x)}; }
    float trackX(float y) const { return -half + std::sqrt(std::max(0.f, track * track - y * y)); }

    void pipeline(Mesh& m) {
        Fab f{m, main, site.bolts};
        std::vector<Vec3> path;
        float tail = half + 1.15f;
        for (int i = 0; i <= 98; ++i) path.push_back(pipeAt(lerpf(center ? -half + .5f : -half, tail, i / 98.f)));
        f.hose(path, .084f, zinc, 28);
        for (int i = 0; i <= bays; ++i) {
            float x = -half + span * i / bays;
            if (center && i == 0) x += .5f;
            float dx = .01f;
            Vec3 dir = normalize(pipeAt(x + dx) - pipeAt(x - dx));
            if (std::abs(x) > half - .01f) dir = X;
            for (float s : sides) {
                f.facing(pipeAt(x) + dir * (s * .009f), dir).drum(.143f, .143f, -.0065f, .0065f, zinc, 28);
                f.facing(pipeAt(x) + dir * (s * .028f), dir * s).drum(.103f, .087f, -.012f, .02f, zinc, 24);
            }
            auto ring = f.facing(pipeAt(x), dir);
            for (int k = 0; k < 8; ++k) {
                Vec3 q = radial(kTwoPi * (k + .5f) / 8) * .122f;
                ring.bolt(q + Z * .0155f, Z, .75f);
                ring.bolt(q - Z * .0155f, -Z, .75f);
            }
        }
        // Blind flange, sand trap and end gun beyond the last tower.
        Vec3 end = pipeAt(tail);
        f.facing(end, X).drum(.143f, .143f, -.012f, .012f, zinc, 28);
        f.rod(end - X * .3f, end + Vec3{-.3f, 0, -.42f}, .045f, zinc, 16);
        f.rod(end + Vec3{-.3f, 0, -.42f}, end + Vec3{-.3f, 0, -.47f}, .056f, castIron, 8);
        Vec3 gun = end + Vec3{-.42f, 0, .08f};
        f.rod(gun, gun + Z * .3f, .032f, zinc, 16);
        f.rod(gun + Z * .3f, gun + Z * .4f, .05f, castIron, 16);
        Vec3 aim = normalize(Vec3{.8f, .32f, .42f});
        f.facing(gun + Z * .36f, aim).drum(.036f, .021f, 0, .66f, motor, 18);
        f.facing(gun + Z * .36f + aim * .66f, aim).drum(.029f, .024f, 0, .07f, castIron, 14);
        f.rod(gun + Z * .47f, gun + Z * .47f + normalize(Vec3{.8f, .32f, .1f}) * .5f, .009f, castIron, 8);
        f.beam(gun + Vec3{.36f, .15f, .5f}, gun + Vec3{.42f, .17f, .7f}, .07f, .008f, castIron);
    }

    // Each bottom node hangs from the two nearest flanges. Tension in the
    // lower rods pulls the string of pipe into its arch.
    void trussing(Mesh& m) {
        Fab f{m, truss, site.bolts};
        auto flange = [&](int i) { return pipeAt(-half + span * i / bays); };
        for (float s : sides) {
            std::vector<Vec3> chain{pipeAt(-half + (center ? .56f : .05f)) + Vec3{0, s * .1f, -.07f}};
            for (int i = 0; i < bays; ++i) {
                float x = -half + span * (i + .5f) / bays;
                bool outer = i == 0 || i + 1 == bays;
                Vec3 node = pipeAt(x) + Vec3{0, s * (outer ? .62f : .74f), outer ? -.95f : -1.18f};
                chain.push_back(node);
                for (int k : {i, i + 1}) {
                    Vec3 lug = flange(k) + Vec3{k == i ? .07f : -.07f, s * .055f, -.07f};
                    if (center && k == 0) lug = pipeAt(-half + .6f) + Vec3{0, s * .055f, -.07f};
                    f.angle(node, lug, .05f, dull, Vec3{0, s, .6f}, k == i ? 1.f : -1.f);
                    f.box(lug + Z * .012f, {.12f, .01f, .09f}, zinc, .002f);
                    f.bolt(lug + Vec3{0, s * .006f, 0}, Y * s, .8f);
                }
                // Forged socket where the rod heads seat against the strut plate.
                f.box(node, {.17f, .014f, .11f}, zinc, .003f);
                f.rod(node - X * .075f, node + X * .075f, .024f, zinc, 12);
                f.bolt(node + Vec3{.045f, s * .007f, .03f}, Y * s);
                f.bolt(node + Vec3{-.045f, s * .007f, .03f}, Y * s);
                if (s > 0) {
                    Vec3 other = node - Y * (2 * node.y);
                    f.angle(node + Z * .02f, other + Z * .02f, .05f, dull, Z);
                }
            }
            chain.push_back(pipeAt(half - .05f) + Vec3{0, s * .1f, -.07f});
            for (size_t i = 0; i + 1 < chain.size(); ++i) f.rod(chain[i], chain[i + 1], .0115f, zinc, 10);
            for (Vec3 lug : {chain.front(), chain.back()}) f.box(lug, {.14f, .012f, .1f}, zinc, .002f);
        }
    }

    void sprinklers(Mesh& m) {
        Prototype p;
        p.name = "Regulator, nozzle and weight";
        Mesh head = site.mesh("Sprinkler", drops, black);
        std::vector<Bolt> none;
        Fab h{head, drops, none};
        h.drum(.0145f, .0145f, .27f, .34f, brass, 12);
        h.lathe({{.0001f, .115f}, {.014f, .115f}, {.021f, .13f}, {.0235f, .16f}, {.0235f, .2f}, {.017f, .225f},
                 {.0165f, .27f}, {.0001f, .27f}}, black, 18);
        h.drum(.019f, .019f, .085f, .115f, teal, 6);
        for (int i = 0; i < 3; ++i) {
            Vec3 d = radial(kTwoPi * i / 3);
            h.rod(d * .017f + Z * .09f, d * .027f + Z * .03f, .0035f, black, 6);
            h.rod(d * .027f + Z * .03f, d * .008f, .0035f, black, 6);
        }
        h.lathe({{.0001f, .026f}, {.021f, .03f}, {.034f, .043f}, {.031f, .047f}, {.0001f, .04f}}, teal, 20);
        p.meshes.push_back(std::move(head));
        auto id = site.prototype(std::move(p));

        Fab f{m, drops, site.bolts};
        CurveSet hoses;
        hoses.name = "Polyethylene drops";
        hoses.type = CurveSet::CurveType::RoundBSpline;
        hoses.material = poly;
        hoses.part = drops;
        int count = int((span - 1.6f) / 2.03f);
        for (int i = 0; i < count; ++i) {
            Rng r(site.seed.child("drop", i));
            float x = -half + 1.3f + (span - 2.f) * (i + .5f) / count, s = i % 2 ? 1.f : -1.f;
            Vec3 a = pipeAt(x);
            // Outlets sit on top of the main so grit settles past them.
            Vec3 b = a + Vec3{0, s * .2f, -.1f};
            f.pipe({a + Z * .06f, a + Z * .2f, a + Vec3{0, s * .2f, .2f}, b}, .0125f, zinc, .08f, 10);
            f.rod(a + Z * .075f, a + Z * .115f, .023f, zinc, 8);
            f.rod(b, b - Z * .06f, .0165f, black, 10);
            float sway = r.range(-.05f, .05f) * (1 + 4 * site.env.wind_damage);
            float lean = r.range(-.04f, .06f) * (1 + 4 * site.env.wind_damage);
            float low = 1.12f + r.range(-.05f, .05f);
            Vec3 tip{x + sway, b.y + lean, low + .32f};
            std::vector<Vec3> path{b - Z * .04f, b - Z * .28f};
            for (int k = 1; k < 5; ++k) {
                float t = k / 5.f;
                Vec3 q = lerp(b - Z * .28f, tip + Z * .15f, t);
                q.x += .03f * std::sin(kPi * t) * r.range(-1, 1);
                path.push_back(q);
            }
            path.push_back(tip + Z * .12f);
            path.push_back(tip);
            hoses.add_strand(path, std::vector<float>(path.size(), .0125f), r.range(-.5f, .5f));
            InstanceState st;
            st.part_override = drops;
            out.instances[id].add(at(tip - Z * .32f) * Mat4::rotation_z(x), st);
        }
        out.curves.push_back(std::move(hoses));
    }

    void tire() {
        Prototype p;
        p.name = "14.9-24 lug tire on galvanized rim";
        Mesh m = site.mesh("Drive wheel", wheels, rubber);
        std::vector<Bolt> none;
        Fab f{m, wheels, none};
        f.lathe({{.308f, -.15f}, {.33f, -.172f}, {.4f, -.19f}, {.48f, -.191f}, {.545f, -.18f}, {.576f, -.158f},
                 {.589f, -.1f}, {.592f, 0}, {.589f, .1f}, {.576f, .158f}, {.545f, .18f}, {.48f, .191f},
                 {.4f, .19f}, {.33f, .172f}, {.308f, .15f}}, rubber, 72);
        // Bars start at the centerline and wrap over the shoulder at 45 degrees.
        constexpr int lugs = 20, steps = 7;
        Mesh bar = site.mesh("Lugs", wheels, rubber);
        auto face = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
            uint32_t k = bar.positions.size();
            bar.positions.insert(bar.positions.end(), {a, b, c, d});
            bar.indices.insert(bar.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        };
        for (int i = 0; i < 2 * lugs; ++i) {
            float s = i % 2 ? 1.f : -1.f, start = kTwoPi * (i * .5f) / lugs;
            auto section = [&](int k, int corner) {
                float t = float(k) / steps, over = smoothstep(.72f, 1, t);
                float z = s * std::min(-.012f + .232f * t, .186f + .012f * over);
                float top = lerpf(tireRadius - .014f * t * t, .515f, over * over);
                float r = corner == 0 || corner == 3 ? std::min(.575f, top - .008f) : top;
                float width = lerpf(.019f, .029f, t) * (corner == 0 || corner == 3 ? 1.35f : 1);
                float a = start + .285f * t + (corner < 2 ? -1 : 1) * width / .6f;
                float zz = corner == 0 || corner == 3 ? z - s * .02f * over : z;
                return radial(a) * r + Z * zz;
            };
            for (int k = 0; k < steps; ++k)
                for (int c = 0; c < 3; ++c) {
                    Vec3 a = section(k, c), b = section(k, c + 1), d = section(k + 1, c), e = section(k + 1, c + 1);
                    if (s > 0) face(a, b, e, d);
                    else face(a, d, e, b);
                }
            for (int k : {0, steps}) {
                Vec3 q[] = {section(k, 0), section(k, 1), section(k, 2), section(k, 3)};
                if ((k == 0) == (s > 0)) face(q[3], q[2], q[1], q[0]);
                else face(q[0], q[1], q[2], q[3]);
            }
        }
        geom_ops::compute_tangents(bar);
        geom_ops::ensure_attrs(bar);
        f.add(bar);
        f.lathe({{.312f, -.168f}, {.322f, -.158f}, {.3f, -.14f}, {.268f, -.09f}, {.268f, .07f}, {.3f, .135f},
                 {.322f, .158f}, {.312f, .168f}, {.29f, .15f}, {.255f, .075f}, {.235f, .045f}, {.12f, .02f},
                 {.0001f, .02f}}, zinc, 48);
        f.lathe({{.0001f, .008f}, {.12f, .008f}, {.23f, .03f}, {.25f, .02f}, {.25f, -.09f}, {.29f, -.15f},
                 {.312f, -.168f}}, dull, 48);
        f.drum(.062f, .055f, .02f, .05f, castIron, 20);
        for (int i = 0; i < 8; ++i) {
            Vec3 d = radial(kTwoPi * i / 8) * .096f;
            f.rod(d + Z * .018f, d + Z * .042f, .0125f, dull, 6);
        }
        f.rod(Vec3{.27f, 0, .06f}, Vec3{.275f, 0, .13f}, .008f, black, 6);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            // Caked mud packs between the lugs and dries on the sidewall.
            Vec3 q = m.positions[i];
            float r = std::hypot(q.x, q.y);
            float cake = 1.5f * smoothstep(.61f, .57f, r) * smoothstep(.31f, .36f, r);
            m.attrs[i].wear = r > .33f ? saturate(.4f + cake * (.8f + site.noise(q, 6))) : .35f * site.wear;
            m.attrs[i].color_jitter = clampf(site.noise(q, 9), -1, 1);
        }
        p.meshes.push_back(std::move(m));
        auto id = site.prototype(std::move(p));
        for (float s : sides) {
            float y = s * 2.05f;
            Rng r(site.seed.child("tire", s > 0));
            Mat4 roll = Mat4::rotation_y(kHalfPi) * Mat4::rotation_z(r.uniform() * kTwoPi);
            out.instances[id].add(at({trackX(y), y, tireRadius - rutDepth - .016f}) * roll);
        }
    }

    void driveTower(Mesh& m) {
        Fab f{m, tower, site.bolts};
        float xt = half, axle = tireRadius - rutDepth - .016f, beam = axle + .2f;
        f.beam({xt, -2.2f, beam}, {xt, 2.2f, beam}, .1f, .15f, zinc, Z, .012f);
        for (float s : sides) {
            f.box({xt, s * 2.2f, beam}, {.13f, .012f, .18f}, dull, .003f);
            f.box({xt, s * 2.05f, beam - .085f}, {.24f, .24f, .014f}, zinc, .003f);
        }
        auto head = [&](float sx, float s) { return Vec3{xt + sx * .72f, s * .1f, crown(xt) - .1f}; };
        auto foot = [&](float sx, float s) { return Vec3{xt + sx * .06f, s * 1.86f, beam + .06f}; };
        for (float sx : sides) {
            for (float s : sides) {
                Vec3 a = foot(sx, s), b = head(sx, s);
                f.angle(a, b, .078f, zinc, Vec3{0, s, .5f}, -sx * s);
                f.bolt(a + Vec3{sx * .009f, 0, .1f}, X * sx);
                f.bolt(a + Vec3{sx * .009f, -s * .06f, .17f}, X * sx);
                // Saddle strap around the main.
                f.box(b + Z * .03f, {.16f, .014f, .16f}, zinc, .003f);
            }
            for (float t : {.36f, .7f}) {
                f.angle(lerp(foot(sx, -1), head(sx, -1), t), lerp(foot(sx, 1), head(sx, 1), t), .056f, dull, Z, sx);
                for (float s : sides) f.bolt(lerp(foot(sx, s), head(sx, s), t) + X * (sx * .01f), X * sx, .9f);
            }
            f.facing(pipeAt(xt + sx * .72f), X).lathe({{.084f, -.03f}, {.096f, -.03f}, {.096f, .03f}, {.084f, .03f}}, zinc, 28);
        }
        for (float s : sides) {
            float t0 = .36f, t1 = .7f;
            f.angle(lerp(foot(-1, s), head(-1, s), t0), lerp(foot(1, s), head(1, s), t0), .05f, dull);
            f.angle(lerp(foot(-1, s), head(-1, s), t1), lerp(foot(1, s), head(1, s), t1), .05f, dull);
            f.rod(lerp(foot(-1, s), head(-1, s), t0), lerp(foot(1, s), head(1, s), t1), .01f, dull, 8);
            f.rod(lerp(foot(1, s), head(1, s), t0), lerp(foot(-1, s), head(-1, s), t1), .01f, dull, 8);
        }
        // Knee braces carry the side load of the span into the base beam.
        for (float s : sides)
            f.rod(lerp(foot(-1, s), head(-1, s), .12f), pipeAt(xt - 2.95f) + Vec3{0, s * .6f, -.93f}, .013f, zinc, 10);

        auto g = f.as(drive);
        for (float s : sides) {
            float y = s * 2.05f;
            auto box = g.local(at({xt, y, axle}));
            box.facing({}, X).lathe({{.0001f, -.1f}, {.085f, -.1f}, {.1f, -.085f}, {.138f, -.06f}, {.142f, -.045f},
                                     {.142f, .045f}, {.138f, .06f}, {.09f, .085f}, {.068f, .11f}, {.05f, .24f},
                                     {.0001f, .24f}}, castIron, 30);
            for (int k = 0; k < 8; ++k) {
                Vec3 q = radial(kTwoPi * k / 8) * .128f;
                box.bolt({-.055f, q.x, q.y}, -X, .7f);
            }
            box.box({0, 0, .09f}, {.12f, .17f, .06f}, castIron, .01f);
            box.rod({0, -s * .2f, -.055f}, {0, s * .13f, -.055f}, .047f, castIron, 18);
            box.rod({0, -s * .2f, -.055f}, {0, -s * .3f, -.055f}, .03f, dull, 12);
            box.rod({.03f, 0, .12f}, {.03f, 0, .15f}, .02f, black, 12);
            float shaft = axle - .055f;
            g.beam({xt, s * .33f, shaft}, {xt, s * 1.78f, shaft}, .042f, .042f, zinc);
            for (float u : {.4f, 1.7f}) {
                g.rod({xt, s * u, shaft}, {xt, s * (u + .06f), shaft}, .052f, black, 14);
                for (int k = 0; k < 2; ++k)
                    g.box({xt, s * (u + .03f + (k ? .05f : -.05f)), shaft}, {.1f, .012f, .05f}, dull, .003f);
            }
        }
        // Center gearmotor hung from the beam, finned frame outboard.
        Vec3 c{xt, 0, axle - .055f};
        g.box(c + Z * .05f, {.17f, .3f, .22f}, motor, .025f);
        g.rod(c - Y * .33f, c + Y * .33f, .035f, dull, 14);
        g.box(c + Z * .18f, {.14f, .2f, .05f}, dull, .004f);
        auto can = g.facing(c + Vec3{.08f, 0, .05f}, X);
        can.lathe({{.0001f, 0}, {.095f, 0}, {.095f, .03f}, {.08f, .035f}, {.08f, .27f}, {.09f, .275f}, {.09f, .33f},
                   {.07f, .35f}, {.0001f, .35f}}, motor, 30);
        for (int k = 0; k < 22; ++k) {
            Vec3 d = radial(kTwoPi * k / 22);
            can.beam(d * .086f + Z * .045f, d * .086f + Z * .265f, .004f, .018f, motor, d);
        }
        g.box(c + Vec3{.24f, 0, .17f}, {.12f, .1f, .07f}, motor, .008f);

        // Tower box with its alignment rods, fed by the cable along the main.
        auto e = f.as(control);
        Vec3 box = pipeAt(xt - .34f) + Z * .3f;
        e.box(box, {.34f, .26f, .32f}, enamel, .012f);
        e.box(box + Vec3{0, .134f, 0}, {.3f, .008f, .28f}, enamel, .004f, .15f);
        e.box(box + Vec3{0, 0, .168f}, {.38f, .3f, .012f}, enamel, .003f);
        e.box(box - Z * .18f, {.1f, .05f, .08f}, dull, .003f);
        e.rod(box + Vec3{.17f, .05f, -.1f}, box + Vec3{.72f, .1f, -.2f}, .006f, dull, 6);
        CurveSet wire;
        wire.name = "Control cable";
        wire.type = CurveSet::CurveType::RoundBSpline;
        wire.material = black;
        wire.part = control;
        std::vector<Vec3> run;
        for (int i = 0; i <= 64; ++i) {
            float x = lerpf(-half + .7f, xt - .5f, i / 64.f);
            run.push_back(pipeAt(x) + Vec3{0, .02f + .012f * std::sin(x * 2.1f), .097f});
        }
        run.push_back(box - Vec3{.17f, 0, .08f});
        wire.add_strand(run, std::vector<float>(run.size(), .0125f));
        Vec3 leg0 = head(-1, 1), leg1 = foot(-1, 1);
        std::vector<Vec3> lead{box + Vec3{0, .08f, -.16f}, box + Vec3{.02f, .12f, -.32f}};
        for (float t : {.1f, .35f, .6f, .85f, 1.f}) lead.push_back(lerp(leg0, leg1, t) + Vec3{.03f, -.03f, 0});
        lead.push_back({xt + .02f, 1.2f, beam + .092f});
        lead.push_back({xt + .02f, .3f, beam + .092f});
        lead.push_back(c + Vec3{.24f, .03f, .2f});
        wire.add_strand(lead, std::vector<float>(lead.size(), .0095f));
        out.curves.push_back(std::move(wire));
        for (int i = 0; i < int(span / 1.5f); ++i) {
            float x = -half + 1 + 1.5f * i;
            if (x > xt - .6f) break;
            e.facing(pipeAt(x), X).lathe({{.085f, -.006f}, {.0885f, -.006f}, {.0885f, .006f}, {.085f, .006f}}, black, 20);
        }
    }

    void pivotPoint(Mesh& m) {
        Fab f{m, base, site.bolts};
        float x0 = -half, top = deck - .55f;
        Mesh pad = geom_ops::make_beveled_box({1.65f, 1.65f, .33f}, .02f, concrete, base);
        Mesh slab = site.mesh("Pivot pad", base, concrete);
        append_mesh(slab, pad, at({x0, 0, -.2f}));
        site.weather(slab, .15f, .05f);
        out.meshes.push_back(std::move(slab));
        auto corner = [&](int k, float t) {
            Vec3 d{k & 1 ? 1.f : -1.f, k & 2 ? 1.f : -1.f, 0};
            Vec3 a = Vec3{x0, 0, .13f} + d * 1.18f, b = Vec3{x0, 0, top} + d * .21f;
            return lerp(a, b, t);
        };
        for (int k = 0; k < 4; ++k) {
            Vec3 d{k & 1 ? 1.f : -1.f, k & 2 ? 1.f : -1.f, 0};
            f.angle(corner(k, 0), corner(k, 1), .1f, zinc, d, 1);
            f.box(corner(k, 0) + Z * .008f, {.26f, .26f, .016f}, zinc, .003f);
            for (float s : sides) f.bolt(corner(k, 0) + Vec3{s * .09f, -s * .09f, .016f}, Z, 1.5f);
        }
        constexpr int loop[] = {0, 1, 3, 2, 0};
        for (int k = 0; k < 4; ++k) {
            int a = loop[k], b = loop[k + 1];
            for (float t : {.02f, .4f, .72f}) f.angle(corner(a, t), corner(b, t), .06f, dull);
            f.angle(corner(a, .03f), corner(b, .4f), .05f, dull);
            f.angle(corner(b, .41f), corner(a, .72f), .05f, dull);
        }
        f.box({x0, 0, top}, {.56f, .56f, .02f}, zinc, .004f);
        f.pipe({{x0, 0, -.55f}, {x0, 0, deck}, {x0 + .5f, 0, crown(-half + .5f)}}, .1f, zinc, .3f, 28);
        auto ring = f.local(at({x0, 0, top}));
        ring.lathe({{.1f, .0f}, {.19f, 0}, {.19f, .05f}, {.155f, .07f}, {.155f, .2f}, {.18f, .21f}, {.18f, .25f},
                    {.1f, .27f}}, castIron, 36);
        for (int k = 0; k < 8; ++k) ring.bolt(radial(kTwoPi * k / 8) * .168f + Z * .25f, Z, .9f);
        // Collector ring keeps the span circuits turning with the machine.
        ring.rod({0, 0, .3f}, {0, 0, .98f}, .03f, zinc, 14);
        ring.lathe({{.0001f, .92f}, {.125f, .92f}, {.125f, 1.17f}, {.09f, 1.22f}, {.0001f, 1.235f}}, enamel, 28);
        f.rod({x0 + .02f, .11f, .5f}, {x0 + .02f, .14f, .5f}, .055f, enamel, 24);

        auto e = f.as(control);
        Vec3 panel{x0, 1.12f, 1.62f};
        for (float s : sides) e.angle({x0 + s * .24f, .96f, 1.1f}, {x0 + s * .24f, .96f, 2.2f}, .045f, dull);
        e.box(panel, {.66f, .24f, .92f}, enamel, .014f);
        e.box(panel + Y * .125f, {.6f, .014f, .86f}, enamel, .005f, .2f);
        e.box(panel + Vec3{0, .02f, .475f}, {.74f, .33f, .014f}, enamel, .003f);
        e.box(panel + Vec3{.02f, .134f, .18f}, {.36f, .006f, .24f}, motor, .002f);
        e.box(panel + Vec3{.24f, .14f, -.05f}, {.03f, .03f, .13f}, black, .005f);
        for (int k = 0; k < 4; ++k)
            e.rod(panel + Vec3{-.17f + .1f * k, .13f, -.16f}, panel + Vec3{-.17f + .1f * k, .15f, -.16f}, .019f,
                  k == 3 ? rust : black, 14);
        e.box({x0 + .55f, 1.05f, 1.5f}, {.24f, .17f, .42f}, enamel, .01f);
        e.pipe({panel + Vec3{.1f, 0, -.45f}, {x0 + .1f, 1.12f, .3f}, {x0 + .1f, 1.12f, -.3f}}, .024f, dull, .1f, 12);
        e.pipe({panel + Vec3{-.15f, 0, -.45f}, {x0 - .15f, 1.12f, .95f}, {x0 - .15f, .18f, .95f},
                {x0 - .15f, .18f, deck + .1f}, {x0, .1f, deck + .33f}}, .016f, dull, .1f, 10);
    }

    // The bed crowns under each row; the last pass leaves one side damp.
    Soil tilth(float x, float y) const {
        Vec3 p{x, y, 0};
        float ridge = .5f + .5f * std::cos(kTwoPi * x / rowPitch);
        float n = site.noise(p, .55f), clod = site.noise(p, 5.5f);
        float edge = std::min({x + half + 7, half + 8 - x, 31 - std::abs(y)});
        float inside = smoothstep(0, 5, edge + 2.2f * n);
        float wet = smoothstep(1.2f, -1.5f, y + 1.1f * n) * smoothstep(-13, -5, y + 3 * n);
        wet = saturate(wet * (.7f + .7f * n) + .3f * site.env.moisture);
        float yard = center ? smoothstep(3.7f, 2.1f, length(Vec2{x + half, y * .9f}) + .8f * n) : 0;
        float d = std::abs(length(Vec2{x + half, y}) - track);
        Vec4 dry{.094f, .064f, .038f, .149f}, bed{.062f, .043f, .027f, .102f}, damp{.034f, .024f, .015f, .06f};
        Vec4 gravel{.19f, .168f, .14f, .222f};
        Vec4 c = blend(blend(bed * (.92f + .2f * ridge + .35f * clod), damp, .85f * wet), gravel, .8f * yard);
        float z = .012f + (.036f * ridge + .026f * clod) * (1 - yard) * smoothstep(.45f, .95f, d) + .012f * yard;
        z -= (rutDepth + .07f) * smoothstep(.75f, .4f, d);
        if (d < .8f) return {lerpf(-.03f, z, inside), blend(dry, c, inside), .45f * wet * inside};
        return feather(dry, {z, c, .45f * wet}, inside);
    }

    void field() {
        auto& h = out.terrain_hint;
        h.patch_radius = 34;
        h.slope_deg = 0;
        h.relief_amplitude = .03f;
        h.scatter_grass = false;
        h.accent_radius = 0;
        h.accent_material = h.ground_material = mat_id(B::SierraSoil);
        h.preferred_target_z = 1.6f;
        h.preferred_camera_dist = span * 1.05f;
        site.grade({}, {90, 80}, 0, 12);
        // Terrain drops beneath the wheel track, which follows the arc.
        constexpr int links = 16;
        float sweep = std::min(1.1f, 34 / track);
        for (int i = 0; i < links; ++i) {
            float a = lerpf(-sweep, sweep, (i + .5f) / links);
            Vec3 dir = radial(a + kHalfPi), p = radial(a) * track - X * half;
            site.grade(p, {track * sweep / links + .1f, .27f}, -rutDepth - .06f, .2f, Kind::ChannelTrough, 0, dir);
        }
        site.ground("Irrigated seedbed", soil, mat_id(B::SierraSoil), {-half - 7.62f, -32}, {half + 8.f, 32},
                    int((span + 15.62f) / (rowPitch / 4)), 184, [&](float x, float y) { return tilth(x, y); });

        Mesh m = site.mesh("Wheel track", soil, mat_id(B::SierraSoil));
        constexpr int nx = 34;
        int ny = int(2 * track * sweep / .05f);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float a = lerpf(-sweep, sweep, float(j) / ny), d = lerpf(-.92f, .92f, float(i) / nx);
                Vec3 p = radial(a) * (track + d) - X * half;
                float n = site.noise(p, 4), e = std::abs(d + .03f * n), arc = a * track;
                float floor = smoothstep(.31f, .2f, e);
                float lug = std::sin(kTwoPi * (arc / .198f + std::abs(d) * 1.9f + (d > 0 ? .5f : 0)));
                float berm = std::exp(-square((e - .36f) / .1f));
                float z = -rutDepth * floor + .045f * berm * (1 + n) + .009f * lug * floor + .016f * n +
                          .02f * smoothstep(.92f, .4f, e) - .05f * smoothstep(.72f, .92f, e);
                float ends = smoothstep(sweep, sweep * .9f, std::abs(a));
                z = lerpf(-.09f, z, ends);
                float wet = saturate(floor * (.45f + .5f * site.env.moisture + n) + .5f * smoothstep(1, -2, p.y) * (1 + n));
                Vec4 tone = blend({.112f, .081f, .052f, .17f}, {.043f, .03f, .019f, .075f}, .8f * wet);
                m.positions.push_back({p.x, p.y, z});
                m.uvs.push_back({d, arc});
                m.vertex_albedo.push_back(tone * (1 + .35f * n + .12f * lug * floor));
                SurfaceAttrs s;
                s.moisture = .6f * wet;
                m.attrs.push_back(s);
                if (i == nx || j == ny) continue;
                uint32_t q = j * (nx + 1) + i, b = q + 1, e0 = q + nx + 1, c = e0 + 1;
                m.indices.insert(m.indices.end(), {q, b, c, q, c, e0});
            }
        geom_ops::compute_tangents(m);
        out.meshes.push_back(std::move(m));

        auto clods = site.stones("Soil clod", soil, mat_id(B::SierraSoil), 6, 1);
        for (int i = 0; i < 5200; ++i) {
            Rng r(site.seed.child("clod", i));
            float x = r.range(-half - 5, half + 6), y = r.range(-12, 12), t = r.uniform();
            Soil s = tilth(x, y);
            if (std::abs(length(Vec2{x + half, y}) - track) < .85f) continue;
            site.stone(clods, 6, r, {x, y, s.z}, .012f + .035f * t * t * t, Vec3(1.1f), s.moisture);
        }
        if (!center) return;
        auto rock = site.stones("Pad gravel", base, mat_id(B::GravelRoad), 6, 1);
        for (int i = 0; i < 2600; ++i) {
            Rng r(site.seed.child("gravel", i));
            Vec2 d = r.disk() * 3.3f;
            float t = r.uniform();
            if (std::max(std::abs(d.x), std::abs(d.y)) < 1.68f) continue;
            Soil s = tilth(d.x - half, d.y);
            site.stone(rock, 6, r, {d.x - half, d.y, s.z}, .012f + .026f * t * t);
        }
    }

    static float square(float x) { return x * x; }

    // Row segments instance eight young plants each, thinned along the
    // wheel track, the pivot pad and the irregular margins of the field.
    void rows() {
        if (!planted) return;
        constexpr int variants = 10, stand = 8;
        constexpr float pitch = 1.36f;
        uint32_t first = out.instances.size();
        for (int v = 0; v < variants; ++v) {
            Mesh m = site.mesh("Young corn", plants, corn);
            m.double_sided = true;
            for (int k = 0; k < stand; ++k) {
                Rng r(site.seed.child("plant", v * stand + k));
                if (r.chance(.09f)) continue;
                float x0 = r.range(-.03f, .03f), y0 = pitch * ((k + .5f) / stand - .5f) + r.range(-.03f, .03f);
                float tall = r.range(.72f, 1.12f), plane = r.range(-.7f, .7f);
                if (r.chance(.2f)) plane += kHalfPi;
                Vec3 root{x0, y0, -.03f}, lean{r.range(-.05f, .05f), r.range(-.05f, .05f), 0};
                auto stalk = [&](float t) { return root + (Z + lean) * (.5f * tall * t); };
                append_mesh(m, geom_ops::make_cylinder(.013f, .006f, .42f * tall, 6, 1, corn, plants), at(root));
                int leaves = r.range_int(7, 9);
                for (int i = 0; i < leaves; ++i) {
                    float t = (i + .8f) / (leaves + 1), azimuth = plane + (i % 2 ? kPi : 0) + r.range(-.35f, .35f);
                    Vec3 dir = radial(azimuth), side = cross(Z, dir), a = stalk(t);
                    float len = tall * lerpf(.33f, .62f, std::sin(kPi * std::min(1.f, t + .12f))) * r.range(.85f, 1.1f);
                    float lift = r.range(.6f, .95f) + .5f * t, droop = r.range(.75f, 1.2f) * (1.3f - .5f * t);
                    float width = .026f * tall * r.range(.85f, 1.15f), tint = r.range(-.6f, .6f);
                    Mesh leaf = site.mesh("Leaf", plants, corn);
                    constexpr int n = 6;
                    for (int j = 0; j <= n; ++j) {
                        float s = float(j) / n, w = width * std::sin(kPi * std::pow(.12f + .88f * s, .62f)) + .0006f;
                        Vec3 mid = a + dir * (len * s * (1 - .16f * s * s)) + Z * (len * (lift * s - droop * s * s));
                        float wave = .3f * std::sin(9 * s + i + v);
                        for (int q : {-1, 0, 1}) {
                            leaf.positions.push_back(mid + side * (w * q) + Z * (std::abs(q) * w * (.45f + wave * q)));
                            leaf.uvs.push_back({.5f + .5f * q, s});
                            SurfaceAttrs at;
                            at.color_jitter = tint;
                            leaf.attrs.push_back(at);
                        }
                        if (!j) continue;
                        uint32_t b = 3 * j;
                        for (uint32_t q : {0u, 1u})
                            leaf.indices.insert(leaf.indices.end(), {b + q - 3, b + q - 2, b + q + 1, b + q - 3, b + q + 1, b + q});
                    }
                    geom_ops::compute_tangents(leaf);
                    append_mesh(m, leaf);
                }
            }
            Prototype p;
            p.name = "Corn row segment";
            p.meshes.push_back(std::move(m));
            site.prototype(std::move(p));
        }
        float scale = crop / .62f;
        for (int i = -104; i <= 104; ++i)
            for (int j = -58; j <= 58; ++j) {
                Rng r(site.seed.child("row", (i + 104) * 1000 + j + 58));
                float x = i * rowPitch, y = (j + r.range(-.04f, .04f)) * pitch;
                int id = r.range_int(0, variants - 1);
                float d = std::abs(length(Vec2{x + half, y}) - track), n = site.noise({x, y, 3}, .13f);
                if (d < .5f || (center && std::max(std::abs(x + half), std::abs(y)) < 3.f + .5f * n)) continue;
                float edge = std::min(80 - std::abs(x), 79 - std::abs(y));
                if (edge < 6 * r.uniform() || r.chance(.003f + .7f * site.env.burn_severity)) continue;
                float size = scale * (1 + .34f * n) * r.range(.88f, 1.08f) * lerpf(.72f, 1, smoothstep(.5f, 1.6f, d));
                float tone = r.range(.82f, 1.1f);
                InstanceState st;
                st.tint_scale = Vec3{.84f - .2f * n, .88f, .8f} * tone;
                float ridge = std::max(std::abs(y) < 30 ? tilth(x, y).z : 0, 0.f);
                Mat4 turn = r.chance(.5f) ? Mat4::rotation_z(kPi) : Mat4{};
                float height = size * (1 - .5f * site.env.snow_load);
                out.instances[first + id].add(at({x, y, ridge}) * turn * Mat4::scale({size, 1, height}), st);
            }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "center_pivot_irrigation_span";
    out.category = "structure.agricultural";
    Pivot p(out, seed, params, env);
    Mesh steel = p.site.mesh("Galvanized span and tower", p.truss, p.zinc);
    p.pipeline(steel);
    p.trussing(steel);
    p.sprinklers(steel);
    p.tire();
    p.driveTower(steel);
    if (p.center) p.pivotPoint(steel);
    p.site.weather(steel, .22f, .9f);
    out.meshes.push_back(std::move(steel));
    p.site.fasteners(p.dull, p.rust);
    // Frame the machine independently of the surrounding field.
    out.bounds = geom_ops::compute_asset_bounds(out);
    p.field();
    p.rows();
    geom_ops::populate_surface_attrs(out);
    out.estimated_mass_kg = 60.0 * p.span + (p.center ? 14500 : 1100);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("center_pivot_irrigation_span", "structure.agricultural",
                    "Galvanized center-pivot irrigation span with truss rods, sprinkler drops and a wheeled drive tower",
                    generate)
