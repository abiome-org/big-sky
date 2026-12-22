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

// Solar-pumped ranch stock tank: X points from the tank to the panel.
struct StockTank {
    Site site;
    AssetGeometry& out;
    float radius, height, level, corrugation, tilt, facing;
    Mat sheet, zinc, dull, rust, guard, cell, frame, glassEdge, pipe, conduit, floatRed, tire, water, sludge, timber, white, iron, scum;
    PartId wall, floorPart, pool, box, supply, panel, post, electric, ramp, apron, stone, grass, lick;

    StockTank(AssetGeometry& asset, Seed seed, const AssetParams& params, const EnvState& env)
        : site(asset, seed, env), out(asset) {
        radius = .5f * clampf(params.get_float("diameter", 3.6f), 1.8f, 9);
        height = clampf(params.get_float("height", .64f), .45f, 1.1f);
        level = height * clampf(params.get_float("fill", .83f), .2f, .95f);
        tilt = deg_to_rad(params.get_float("panel_tilt_deg", 40));
        facing = deg_to_rad(params.get_float("panel_azimuth_deg", 112));
        corrugation = .0068f;

        wall = out.register_part("Corrugated tank wall", "structure.tank");
        floorPart = out.register_part("Tank floor and sediment", "structure.tank_floor");
        pool = out.register_part("Stock water", "water.tank");
        box = out.register_part("Float valve guard box", "structure.valve_guard");
        supply = out.register_part("Supply riser and float valve", "utility.pipe");
        panel = out.register_part("Solar pump module", "energy.solar_panel");
        post = out.register_part("Panel post and racking", "structure.post");
        electric = out.register_part("Pump controller and conduit", "utility.electrical");
        ramp = out.register_part("Wildlife escape ramp", "structure.ramp");
        apron = out.register_part("Trampled mud and gravel apron", "terrain.soil");
        stone = out.register_part("Crushed gravel", "terrain.rock");
        grass = out.register_part("Range grasses", "vegetation.grass");
        lick = out.register_part("Mineral block and tire feeder", "structure.feeder");

        float w = site.wear;
        sheet = site.finish("tank_corrugated_sheet", B::GalvanizedSteel, lerp({.5f, .515f, .52f}, {.35f, .35f, .335f}, w), .38f,
                            .4f + .16f * w, .6f);
        zinc = site.finish("tank_galvanized", B::GalvanizedSteel, {.41f, .42f, .42f}, .33f, .46f, .58f);
        dull = site.finish("tank_racking", B::GalvanizedSteel, lerp({.4f, .41f, .41f}, {.27f, .265f, .25f}, w), .3f, .55f, .5f);
        rust = mat_id(B::RustedSteel);
        guard = site.finish("tank_guard_plate", B::GalvanizedSteel, lerp({.3f, .28f, .25f}, {.2f, .15f, .115f}, w), .24f, .66f, .35f);
        cell = site.finish("solar_panel", B::DefaultNeutral, {.0075f, .012f, .03f}, .05f, .1f, 0, .5f);
        frame = site.finish("tank_panel_frame", B::GalvanizedSteel, {.55f, .56f, .57f}, .55f, .36f, .7f);
        glassEdge = site.finish("tank_busbar", B::GalvanizedSteel, {.3f, .31f, .33f}, .36f, .4f, .6f);
        pipe = site.finish("tank_poly_pipe", B::DefaultNeutral, {.021f, .021f, .022f}, .032f, .5f);
        conduit = site.finish("tank_pvc_conduit", B::DefaultNeutral, {.27f, .275f, .28f}, .4f, .5f);
        floatRed = site.finish("tank_float", B::DefaultNeutral, {.42f, .06f, .025f}, .55f, .4f, 0, .1f);
        tire = site.finish("tank_tire_feeder", B::DefaultNeutral, {.036f, .034f, .031f}, .045f, .88f);
        timber = mat_id(B::WeatheredTimber);
        white = site.finish("tank_controller_shell", B::DefaultNeutral, {.52f, .53f, .52f}, .58f, .42f);
        iron = site.finish("tank_mineral_block", B::DefaultNeutral, {.29f, .105f, .055f}, .36f, .93f);
        scum = site.finish("tank_algae_mat", B::MossLichen, {.075f, .115f, .024f}, .34f, .8f);
        sludge = site.finish("tank_sediment", B::ConcreteDampAlgae, {.062f, .072f, .03f}, .13f, .85f);
        auto pond = out.custom_materials.get(mat_id(B::ShallowWater));
        pond.name = "tank_algae_water";
        pond.reflectance = Spectrum12::from_rgb_and_nir({.034f, .044f, .02f}, .016f);
        pond.transmittance = Spectrum12::from_rgb_and_nir({.33f, .4f, .21f}, .03f);
        pond.roughness = .035f;
        water = out.custom_materials.register_material(pond);
        if (env.snow_load > .35f && env.season < .2f) water = white;
    }

    static float square(float x) { return x * x; }
    float dent(float a) const {
        // Cattle lean on the rim; the shell carries a few shallow buckles.
        float d = 0;
        for (int i = 0; i < 5; ++i) {
            Rng r(site.seed.child("dent", i));
            float center = r.uniform() * kTwoPi, width = r.range(.07f, .16f), depth = r.range(.006f, .024f);
            d += depth * std::exp(-square(std::remainder(a - center, kTwoPi) / width));
        }
        return d * site.wear;
    }

    void shell(Mesh& m) {
        Fab f{m, wall, site.bolts};
        constexpr int nu = 240, nz = 72;
        for (int inside : {0, 1}) {
            Mesh s = site.mesh("Tank wall", wall, sheet);
            for (int j = 0; j <= nz; ++j)
                for (int i = 0; i <= nu; ++i) {
                    float v = float(j) / nz, z = lerpf(-.06f, height, v), a = i == nu ? 0 : kTwoPi * i / nu;
                    float wave = std::sin(kTwoPi * z / .068f) * smoothstep(0, .03f, height - z);
                    float r = radius + corrugation * wave - .0016f * inside - dent(a) * smoothstep(.1f, .7f, v);
                    s.positions.push_back(radial(a) * r + Z * z);
                    s.uvs.push_back({kTwoPi * radius * i / nu, z});
                    // Hard-water scale and an algal ring mark the inner waterline.
                    float n = site.noise(radial(a) * 5 + Z * z, 1.6f), streak = site.noise(radial(a) * 22 + Z * (.6f * z), 1);
                    Vec4 c{.44f, .45f, .45f, .36f};
                    c = c * (1 + .22f * n - .07f * wave);
                    float panelTone = hash_float(uint32_t(i * 6 / nu) + 11) - .5f;
                    c = c * (1 + .17f * panelTone);
                    if (inside) {
                        float ring = smoothstep(.1f, 0, std::abs(z - level + .02f * n) - .012f);
                        c = blend(c, {.34f, .32f, .26f, .38f}, .7f * ring);
                        c = blend(c, {.05f, .068f, .022f, .16f}, .85f * smoothstep(.015f, -.05f, z - level + .02f * n));
                    } else {
                        float mud = smoothstep(.24f, .02f, z + .16f * n + .05f * streak);
                        float bleed = site.wear * smoothstep(.12f, .5f, streak) * smoothstep(height, height * .45f, z + .1f * n);
                        c = blend(c, {.19f, .1f, .052f, .2f}, .5f * bleed);
                        c = blend(c, {.125f, .093f, .062f, .18f}, .85f * mud);
                    }
                    s.vertex_albedo.push_back(c);
                    if (i == nu || j == nz) continue;
                    uint32_t q = j * (nu + 1) + i, b = q + 1, d = q + nu + 1, e = d + 1;
                    if (inside) s.indices.insert(s.indices.end(), {q, e, b, q, d, e});
                    else s.indices.insert(s.indices.end(), {q, b, e, q, e, d});
                }
            geom_ops::compute_tangents(s);
            out.meshes.push_back(std::move(s));
        }
        // Rolled rim over a split hose bumper, then six lapped, bolted seams.
        std::vector<Vec3> rim;
        for (int i = 0; i <= 144; ++i) {
            float a = i == 144 ? 0 : kTwoPi * i / 144;
            rim.push_back(radial(a) * (radius - dent(a)) + Z * (height + .008f));
        }
        f.hose(rim, .0195f, zinc, 12);
        for (int i = 0; i < 6; ++i) {
            float a = kTwoPi * i / 6 + .26f;
            for (int row : {0, 1})
                for (float z = .045f; z < height - .03f; z += .068f) {
                    float aa = a + (row - .5f) * .055f / radius;
                    f.bolt(radial(aa) * (radius + corrugation - dent(aa) + .001f) + Z * (z + .006f), radial(aa), .62f);
                }
            f.beam(radial(a + .034f / radius) * (radius + .0075f) + Z * -.03f, radial(a + .034f / radius) * (radius + .0075f - dent(a)) + Z * (height - .01f),
                   .0025f, .012f, zinc, cross(Z, radial(a)));
        }
        // Base angle seals the wall to a concrete floor.
        f.lathe({{radius + .05f, -.1f}, {radius + .05f, .008f}, {radius + .012f, .012f}, {radius + .008f, .05f}}, dull, 96);
        f.rod(radial(-.7f) * (radius - .05f) + Z * .07f, radial(-.7f) * (radius + .12f) + Z * .07f, .03f, rust, 14);
        f.facing(radial(-.7f) * (radius + .12f) + Z * .07f, radial(-.7f)).drum(.04f, .04f, 0, .04f, rust, 8);
    }

    void interior() {
        auto disc = [&](const char* name, PartId part, Mat mat, float r, int rings, auto point) {
            Mesh d = site.mesh(name, part, mat);
            constexpr int nu = 192;
            for (int j = 0; j <= rings; ++j)
                for (int i = 0; i <= nu; ++i) {
                    float rr = r * j / rings, a = i == nu ? 0 : kTwoPi * i / nu;
                    Vec3 p = radial(a) * rr;
                    auto [z, color] = point(p);
                    d.positions.push_back({p.x, p.y, z});
                    d.uvs.push_back({p.x, p.y});
                    d.vertex_albedo.push_back(color);
                    if (i == nu || j == rings) continue;
                    uint32_t q = j * (nu + 1) + i, b = q + 1, e = q + nu + 1, c = e + 1;
                    d.indices.insert(d.indices.end(), {q, e, c, q, c, b});
                }
            geom_ops::compute_tangents(d);
            out.meshes.push_back(std::move(d));
        };
        disc("Sediment", floorPart, sludge, radius - .003f, 60, [&](Vec3 p) {
            float n = site.noise(p, 1.4f, 4), fine = site.noise(p, 8), r = length(p) / radius;
            Vec4 c = blend({.12f, .103f, .064f, .17f}, {.05f, .056f, .024f, .12f}, saturate(.5f + 1.1f * n));
            return std::pair{.03f + .02f * n + .05f * smoothstep(.75f, 1, r) * (.5f + n), c * (1 + .5f * fine)};
        });
        // Wind draws fine cat's paws over the pool and packs scum downwind.
        disc("Water surface", pool, water, radius - .004f, 130, [&](Vec3 p) {
            float gust = smoothstep(-.25f, .4f, site.noise(p, .8f));
            float chop = gradient_noise(site.offset + p * Vec3{9, 15, 1}) + .5f * gradient_noise(site.offset + p * 27);
            Vec4 c = blend({.026f, .043f, .015f, .014f}, {.045f, .075f, .02f, .03f}, saturate(.4f + site.noise(p, 1.1f)));
            return std::pair{level + (.0008f + .0022f * gust) * chop, c};
        });
        Mesh mat = site.mesh("Floating algae", pool, scum);
        for (int i = 0; i < 2600; ++i) {
            Rng r(site.seed.child("scum", i));
            float a = 5.35f + .85f * r.normal(), d = radius - .012f - std::abs(.17f * r.normal());
            Vec3 p = radial(a) * d;
            if (site.noise(p, 2.4f) < .02f || d < radius * .5f) continue;
            float s = r.range(.004f, .02f), turn = r.uniform() * kTwoPi;
            uint32_t base = mat.positions.size();
            mat.positions.push_back(p + Z * (level + .0045f));
            for (int k = 0; k < 7; ++k) {
                Vec3 q = p + radial(turn + kTwoPi * k / 7) * (s * r.range(.55f, 1.2f));
                float reach = length(q);
                if (reach > radius - .009f) q *= (radius - .009f) / reach;
                q.z = level + .0035f;
                mat.positions.push_back(q);
                mat.indices.insert(mat.indices.end(), {base, base + 1 + k, base + 1 + (k + 1) % 7});
            }
        }
        geom_ops::compute_tangents(mat);
        geom_ops::ensure_attrs(mat);
        if (water != white) out.meshes.push_back(std::move(mat));
    }

    // Local X points outward across the rim, with Z up.
    void valveGuard(Mesh& m) {
        Fab f{m, box, site.bolts};
        float a = deg_to_rad(24);
        auto g = f.local(Mat4::rotation_z(a) * at({radius, 0, 0}));
        float lo = -.44f, hi = .1f, wide = .27f, base = height - .17f, top = height + .27f, t = .005f;
        for (float s : sides) {
            g.box({(lo + hi) * .5f, s * wide, (base + top) * .5f}, {hi - lo, t, top - base}, guard, .001f);
            g.angle({lo, s * (wide + .003f), top}, {hi, s * (wide + .003f), top}, .034f, guard, Z, s);
        }
        g.box({hi, 0, (base + top) * .5f}, {t, 2 * wide, top - base}, guard, .001f);
        // The pool side is barred so that water circulates past the float.
        for (int i = 0; i < 9; ++i) g.rod({lo, lerpf(-wide, wide, i / 8.f), base}, {lo, lerpf(-wide, wide, i / 8.f), top}, .0065f, guard, 8);
        for (float z : {base, top - .01f}) g.beam({lo, -wide, z}, {lo, wide, z}, .02f, .02f, guard);
        auto lid = g.local(at({hi, 0, top + .008f}) * Mat4::rotation_y(-.05f));
        lid.box({(lo - hi) * .5f - .01f, 0, 0}, {hi - lo + .06f, 2 * wide + .05f, .006f}, guard, .002f);
        // Diamond tread shows wherever the lid is polished by boots.
        for (int i = 0; i < 12; ++i)
            for (int j = 0; j < 12; ++j) {
                auto tread = lid.local(at({-.02f - .043f * i, -.255f + .046f * j, .0036f}) * Mat4::rotation_z((i + j) % 2 ? .8f : -.8f));
                tread.box({}, {.026f, .006f, .002f}, guard);
            }
        lid.pipe({{lo - hi + .06f, -.05f, .002f}, {lo - hi + .06f, -.05f, .04f}, {lo - hi + .06f, .05f, .04f}, {lo - hi + .06f, .05f, .002f}}, .006f, rust, .015f, 8);
        for (float s : sides) lid.rod({0, s * .19f - .04f, .002f}, {0, s * .19f + .04f, .002f}, .009f, rust, 10);
        // Rim hooks and an outside prop leg.
        for (float s : sides) {
            g.box({.032f, s * .2f, height - .05f}, {.006f, .05f, .17f}, guard, .001f);
            g.rod({hi - .01f, s * (wide - .02f), base}, {hi + .1f, s * (wide - .02f), -.25f}, .016f, guard, 10);
        }

        auto p = g.as(supply);
        p.pipe({{.19f, .1f, -.35f}, {.19f, .1f, height + .13f}, {-.12f, .1f, height + .13f}, {-.12f, .1f, height + .02f}}, .0215f, zinc, .05f, 14);
        p.facing({.19f, .1f, .24f}, Z).drum(.034f, .034f, -.035f, .035f, zinc, 8);
        p.box({.225f, .1f, .24f}, {.05f, .02f, .02f}, zinc, .003f);
        p.box({.25f, .1f, .27f}, {.012f, .13f, .02f}, floatRed, .004f);
        p.rod({-.12f, .1f, height + .035f}, {-.12f, .1f, height - .04f}, .03f, rust, 12);
        p.rod({-.12f, .1f, height - .01f}, {-.31f, -.05f, level + .045f}, .005f, zinc, 8);
        auto ball = p.local(at({-.33f, -.065f, level + .022f}));
        std::vector<Vec2> arc;
        for (int i = 0; i <= 18; ++i) {
            float t0 = kPi * i / 18 - kHalfPi;
            arc.push_back({std::max(0.f, .072f * std::cos(t0)), .06f * std::sin(t0)});
        }
        ball.lathe(arc, floatRed, 28);

        // Expanded-metal ramp lets birds and rodents climb out.
        auto e = f.as(ramp);
        Mat4 turn = Mat4::rotation_z(deg_to_rad(222));
        auto q = e.local(turn * at({radius, 0, 0}));
        Vec3 crest{-.03f, 0, height + .015f}, toe{-.92f, 0, .05f};
        for (float s : sides) q.beam(crest + Y * (s * .19f), toe + Y * (s * .19f), .022f, .022f, zinc);
        for (int i = 0; i <= 22; ++i)
            for (int k = 0; k < 9; ++k) {
                float u = i / 22.f, v = -.19f + .38f * k / 9, flip = (i + k) % 2 ? 1.f : -1.f;
                Vec3 c = lerp(crest, toe, u);
                q.rod(c + Y * v + Vec3{.02f * flip, 0, .013f * flip}, c + Y * (v + .0422f) - Vec3{.02f * flip, 0, .013f * flip}, .0024f, zinc, 5);
            }
        q.pipe({crest + Vec3{0, -.12f, 0}, crest + Vec3{.055f, -.12f, .03f}, crest + Vec3{.075f, -.12f, -.09f}}, .007f, zinc, .02f, 8);
        q.pipe({crest + Vec3{0, .12f, 0}, crest + Vec3{.055f, .12f, .03f}, crest + Vec3{.075f, .12f, -.09f}}, .007f, zinc, .02f, 8);
    }

    void solar(Mesh& m) {
        Vec3 foot{radius + 1.32f, .35f, 0};
        Fab f{m, post, site.bolts};
        float top = 1.78f;
        f.rod(foot - Z * .7f, foot + Z * top, .057f, zinc, 28);
        f.local(at(foot)).lathe({{.0f, -.5f}, {.2f, -.5f}, {.2f, .025f}, {.17f, .045f}, {0, .055f}}, mat_id(B::WeatheredConcrete), 30);
        // Module frame: local X across, Y up the slope, Z out of the glass.
        Vec3 n = radial(facing) * std::sin(tilt) + Z * std::cos(tilt), x = normalize(cross(Z, radial(facing))), y = cross(n, x);
        Vec3 hub = foot + Z * (top + .06f);
        auto a = f.local(Mat4::from_basis(x, y, n, hub));
        a.box({0, 0, -.02f}, {.16f, .2f, .012f}, zinc, .003f);
        f.rod(hub - x * .11f, hub + x * .11f, .03f, dull, 14);
        for (float s : sides) {
            a.beam({s * .045f, -.72f, .012f}, {s * .045f, .72f, .012f}, .045f, .06f, dull);
            a.beam({-1.02f, s * .46f, .058f}, {1.02f, s * .46f, .058f}, .042f, .032f, dull);
        }
        Vec3 low = hub - y * .5f, stay = foot + Z * 1.02f;
        f.rod(low, stay, .014f, dull, 10);
        f.local(at(stay)).lathe({{.057f, -.04f}, {.066f, -.04f}, {.066f, .04f}, {.057f, .04f}}, dull, 24);

        auto g = f.as(panel);
        auto s = g.local(Mat4::from_basis(x, y, n, hub));
        constexpr float w = 1.0f, h = 1.66f;
        for (float side : sides) {
            auto p = s.local(at({side * .515f, 0, .092f}));
            for (float e : sides) {
                p.box({e * (w * .5f - .006f), 0, 0}, {.012f, h, .036f}, frame, .001f);
                p.box({0, e * (h * .5f - .006f), 0}, {w, .012f, .036f}, frame, .001f);
            }
            p.box({0, 0, .008f}, {w - .02f, h - .02f, .006f}, white);
            // 6 x 10 monocrystalline cells with clipped corners and busbars.
            Mesh cells = site.mesh("Cells", panel, cell), bars = site.mesh("Busbars", panel, glassEdge);
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 10; ++j) {
                    float cx = (i - 2.5f) * .1595f, cy = (j - 4.5f) * .1595f, r = .078f, c = .012f, z = .0122f;
                    uint32_t b = cells.positions.size();
                    Vec2 rim[] = {{r - c, -r}, {r, -r + c}, {r, r - c}, {r - c, r}, {-r + c, r}, {-r, r - c}, {-r, -r + c}, {-r + c, -r}};
                    float tint = 1.6f * (hash_float(uint32_t(i * 37 + j * 101 + (side > 0) * 7)) - .5f);
                    for (auto q : rim) {
                        cells.positions.push_back({cx + q.x, cy + q.y, z});
                        SurfaceAttrs at0;
                        at0.color_jitter = tint;
                        cells.attrs.push_back(at0);
                    }
                    for (uint32_t k = 1; k < 7; ++k) cells.indices.insert(cells.indices.end(), {b, b + k, b + k + 1});
                    for (float d : {-.039f, 0.f, .039f})
                        append_mesh(bars, geom_ops::make_box({.0009f, r, .0003f}, glassEdge, panel), at({cx + d, cy, z + .0004f}));
                }
            geom_ops::compute_tangents(cells);
            p.add(cells);
            p.add(bars);
            p.box({0, .52f, -.018f}, {.13f, .1f, .025f}, pipe, .004f);
            // Clamps grip the module frames directly over the rails.
            for (float e : sides)
                for (float k : sides) {
                    p.box({e * .507f, k * .46f, .0195f}, {.036f, .045f, .004f}, frame, .001f);
                    p.bolt({e * .507f, k * .46f, .0215f}, Z, .55f);
                }
        }

        auto e = f.as(electric);
        Vec3 out0 = radial(facing), c = foot + out0 * .13f + Z * 1.02f;
        auto shell0 = e.local(Mat4::from_basis(x, Z * -1.f, out0, c));
        shell0.box({}, {.3f, .4f, .13f}, white, .012f);
        shell0.box({0, 0, .068f}, {.26f, .36f, .008f}, conduit, .003f);
        shell0.box({0, -.07f, .074f}, {.13f, .06f, .004f}, pipe, .001f);
        for (int k = 0; k < 3; ++k) shell0.rod({-.05f + .05f * k, .04f, .07f}, {-.05f + .05f * k, .04f, .08f}, .007f, k ? conduit : floatRed, 10);
        shell0.box({0, 0, -.075f}, {.12f, .46f, .02f}, dull, .002f);
        Vec3 side = x * .09f + out0 * .11f;
        e.pipe({c + side - Z * .2f, foot + side + Z * .2f, foot + side - Z * .45f}, .0165f, conduit, .06f, 12);
        // Flex conduit crosses to the riser and dips into the shallow trench.
        Vec3 tail = radial(deg_to_rad(24)) * (radius + .32f);
        e.pipe({c - side * .4f + out0 * .1f - Z * .2f, foot - x * .1f + out0 * .1f + Z * .1f, lerp(foot, tail, .3f) + Z * .028f,
                lerp(foot, tail, .84f) + Z * .04f, lerp(foot, tail, .84f) - Z * .35f}, .0165f, conduit, .12f, 12);
        for (float z : {.45f, .78f}) f.local(at(foot + Z * z)).lathe({{.0571f, -.012f}, {.0615f, -.012f}, {.0615f, .012f}, {.0571f, .012f}}, dull, 24);
        CurveSet lead;
        lead.name = "Module leads";
        lead.type = CurveSet::CurveType::RoundBSpline;
        lead.material = pipe;
        lead.part = electric;
        for (float q : sides) {
            Vec3 j = hub + x * (q * .515f) + y * .47f + n * .06f;
            lead.add_strand({j, j - y * .2f - n * .06f, hub + x * (q * .2f) - n * .09f, hub - Z * .15f + out0 * -.075f,
                             foot - out0 * .07f + Z * 1.45f, c + x * (q * .05f) - out0 * .05f + Z * .27f, c + x * (q * .05f) + Z * .2f},
                            std::vector<float>(7, .0042f));
        }
        out.curves.push_back(std::move(lead));

        // Sealed well casing on the far side of the post.
        Vec3 well = foot + Vec3{.62f, -.72f, 0};
        auto k = f.as(supply);
        k.rod(well - Z * .6f, well + Z * .42f, .078f, rust, 28);
        k.local(at(well)).lathe({{0, .42f}, {.105f, .42f}, {.105f, .46f}, {.09f, .485f}, {0, .485f}}, floatRed, 28);
        for (int i = 0; i < 6; ++i) k.bolt(well + radial(kTwoPi * i / 6) * .09f + Z * .476f, Z, .7f);
        k.pipe({well + Vec3{-.02f, .02f, .48f}, well + Vec3{-.02f, .02f, .64f}, well + Vec3{-.3f, .3f, .64f}, well + Vec3{-.3f, .3f, -.3f}}, .0205f, pipe, .07f, 14);
        e.pipe({well + Vec3{.04f, 0, .48f}, well + Vec3{.04f, 0, .56f}, well + Vec3{.17f, 0, .56f}, well + Vec3{.17f, 0, -.3f}}, .013f, conduit, .05f, 10);
    }

    // A pressed mineral block in a halved tire sits where cattle loiter.
    void feeder() {
        Mesh m = site.mesh("Tire feeder", lick, tire);
        Fab f{m, lick, site.bolts};
        auto t = f.local(at({-1.35f, 2.72f, 0}));
        std::vector<Vec2> section{{0, .025f}, {.25f, .025f}, {.33f, -.02f}, {.46f, -.02f}, {.53f, .05f}, {.545f, .13f}, {.5f, .2f}, {.43f, .235f}, {.38f, .22f}, {.44f, .17f}, {.46f, .11f}, {.4f, .045f}, {0, .035f}};
        t.lathe(section, tire, 64);
        t.local(at({.03f, -.02f, .13f}) * Mat4::rotation_z(.5f)).box({}, {.23f, .23f, .19f}, iron, .035f);
        site.weather(m, .7f, .12f);
        out.meshes.push_back(std::move(m));
    }

    Soil yard(float x, float y) const {
        Vec3 p{x, y, 0};
        float n = site.noise(p, .62f), mid = site.noise(p, 2.1f), fine = site.noise(p, 7.5f), r = length(p), rim = r - radius;
        float inside = smoothstep(7.6f, 4.4f, r + 2.4f * n);
        Vec3 leak = p - radial(.2f) * (radius + .9f);
        float mud = smoothstep(1.75f, .5f, rim + 1.5f * n) * (.68f + 1.1f * site.env.moisture + .9f * mid);
        mud = saturate(std::max(mud, smoothstep(1.5f, .3f, length(leak) + .9f * n)));
        float gravel = smoothstep(.95f, .4f, rim + .5f * mid) * (.95f - .6f * mud);
        // Hoof pocks: paired cells pressed deeper where the ground is soft.
        Vec2 cell = worley_noise(site.offset + p * 5.6f);
        float pock = smoothstep(.36f, .14f, cell.x) * smoothstep(3.1f, 1.0f, rim + n) * (.4f + .6f * mud);
        float lipRise = smoothstep(.1f, .0f, std::abs(cell.x - .4f)) * mud * smoothstep(3, 1, rim);
        Vec4 soil{.094f, .064f, .038f, .149f}, bare{.15f, .111f, .075f, .212f}, wet{.036f, .025f, .016f, .062f}, rock{.19f, .168f, .14f, .225f};
        Vec4 c = blend(bare * (1 + .3f * fine + .3f * mid), rock * (1 + .3f * fine), gravel);
        c = blend(c, wet * (1 + .5f * fine), .92f * mud) * (1 - .3f * pock);
        // Two cow paths converge on the water.
        for (float a : {2.62f, 4.45f}) {
            float along = dot(p, radial(a)), off = std::abs(dot(p, radial(a + kHalfPi)) + .35f * std::sin(along * .8f));
            if (along > 0) c = blend(c, bare * 1.08f, .7f * smoothstep(.42f, .16f, off + .1f * mid) * (1 - mud));
        }
        float z = .034f + .024f * mid + .018f * fine - .042f * pock + .016f * lipRise - .012f * mud;
        return feather(soil, {z, c, .72f * mud}, inside);
    }

    void surroundings() {
        auto& h = out.terrain_hint;
        h.patch_radius = 30;
        h.slope_deg = 0;
        h.relief_amplitude = .05f;
        h.scatter_grass = false;
        h.accent_radius = 0;
        h.accent_material = h.ground_material = mat_id(B::SierraSoil);
        h.preferred_target_z = .8f;
        h.preferred_camera_dist = 9.4f;
        site.grade({}, {7.8f, 7.8f}, 0, 8);
        site.ground("Trampled apron", apron, mat_id(B::SierraSoil), {-7.8f, -7.8f}, {7.8f, 7.8f}, 244, 244,
                    [&](float x, float y) { return yard(x, y); });
        auto rock = site.stones("Apron gravel", stone, mat_id(B::GravelRoad), 8, 1);
        for (int i = 0; i < 9000; ++i) {
            Rng r(site.seed.child("gravel", i));
            float reach = i < 6200 ? radius + .07f + std::abs(r.normal()) * .55f : radius + .1f + 5 * r.uniform();
            float a = r.uniform() * kTwoPi, t = r.uniform();
            Vec3 p = radial(a) * reach;
            Soil s = yard(p.x, p.y);
            if (r.chance(.75f * s.moisture)) continue;
            float size = .008f + .024f * t * t * t;
            site.stone(rock, 8, r, p + Z * (s.z - .2f * size), size, Vec3(1.02f), .4f * s.moisture);
        }
        constexpr int kinds = 12;
        auto tufts = site.tussocks(grass, kinds, .74f - .45f * site.env.moisture);
        for (int i = 0; i < 38000; ++i) {
            Rng r(site.seed.child("range", i));
            float reach = 48 * std::pow(r.uniform(), .82f), a = r.uniform() * kTwoPi;
            Vec3 p = radial(a) * reach;
            float n = site.noise(p, .5f), bare = smoothstep(4.2f, 7.8f, reach + 1.9f * n);
            float path = 1;
            for (float b : {2.62f, 4.45f}) {
                float along = dot(p, radial(b)), off = std::abs(dot(p, radial(b + kHalfPi)) + .35f * std::sin(along * .8f));
                if (along > 0) path = std::min(path, smoothstep(.2f, .75f, off));
            }
            if (reach < radius + .1f || length(p - Vec3{radius + 1.32f, .35f, 0}) < .24f) continue;
            if (!r.chance(path * (bare * (.66f + 1.1f * n) + .012f))) continue;
            // Grazing keeps the sward short toward the water.
            float size = r.range(.4f, 1.15f) * (.8f + .7f * n) * lerpf(.45f, 1.1f, smoothstep(5, 13, reach)) * (1 + .012f * reach);
            if (size < .15f) continue;
            p.z = reach < 7.6f ? std::max(0.f, yard(p.x, p.y).z) : 0;
            site.tuft(tufts, kinds, r, p, size, {.8f, .82f, .7f});
        }
        // Dried dung pats, trodden flat around the loafing area.
        Mesh pats = site.mesh("Dung pats", apron, mat_id(B::PineDuffLitter));
        for (int i = 0; i < 26; ++i) {
            Rng r(site.seed.child("pat", i));
            float reach = r.range(radius + .9f, 7), a = r.uniform() * kTwoPi, s = r.range(.07f, .14f);
            Vec3 p = radial(a) * reach;
            p.z = yard(p.x, p.y).z;
            auto d = geom_ops::make_displaced_rock(site.seed.child("dung", i), {s, s * .85f, .022f}, {.subdivisions = 2, .fracture_planes = 0, .fracture_strength = 0, .ridge_strength = .12f, .material = mat_id(B::PineDuffLitter), .part = apron});
            append_mesh(pats, d, at(p), r.range(-1, 0));
        }
        out.meshes.push_back(std::move(pats));
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "stock_watering_trough_tank";
    out.category = "structure.agricultural";
    StockTank t(out, seed, params, env);
    Mesh steel = t.site.mesh("Tank fittings and solar pump", t.box, t.zinc);
    t.shell(steel);
    t.valveGuard(steel);
    t.solar(steel);
    t.site.weather(steel, .28f, .22f);
    out.meshes.push_back(std::move(steel));
    t.interior();
    t.site.fasteners(t.dull, t.rust);
    // Frame the installation, leaving the pasture out of the bounds.
    out.bounds = geom_ops::compute_asset_bounds(out);
    out.bounds.min.z = std::max(out.bounds.min.z, -.1f);
    t.feeder();
    t.surroundings();
    geom_ops::populate_surface_attrs(out);
    float volume = kPi * t.radius * t.radius * t.level;
    out.estimated_mass_kg = 1000.0 * volume + 420;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("stock_watering_trough_tank", "structure.agricultural",
                    "Round corrugated steel stock tank with a guarded float valve, solar well pump and trampled apron",
                    generate)
