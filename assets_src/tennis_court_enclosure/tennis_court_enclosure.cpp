#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using M = MaterialId;
using geom_ops::append_mesh;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

struct Rect {
    float x0, y0, x1, y1;
    // Signed distance to the outline, positive inside.
    float inset(Vec3 p) const { return std::min({p.x - x0, x1 - p.x, p.y - y0, y1 - p.y}); }
};

template <class Point> Mesh grid(int nx, int ny, M id, PartId part, Point point) {
    Mesh m;
    m.default_part = part;
    m.default_material = id;
    for (int j = 0; j <= ny; j++)
        for (int i = 0; i <= nx; i++) {
            SurfaceAttrs a;
            m.positions.push_back(point(float(i) / nx, float(j) / ny, a));
            m.attrs.push_back(a);
            if (i == nx || j == ny) continue;
            uint32_t k = j * (nx + 1) + i, b = k + nx + 1;
            m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
        }
    m.uvs.resize(m.positions.size());
    geom_ops::compute_tangents(m);
    return m;
}

// A local drawing frame. Elevations face local +Y with Z up.
struct Frame {
    Mesh &m;
    PartId part;
    Mat4 xf{};
    Frame as(PartId id) const { return {m, id, xf}; }
    Frame local(const Mat4 &t) const { return {m, part, xf * t}; }

    void add(const Mesh &mesh, const Mat4 &t = {}, float tint = 0) const { append_mesh(m, mesh, xf * t, tint); }
    void box(Vec3 p, Vec3 size, M id, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, id, part), Mat4::translation(p), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, M id, int n = 10, float tint = 0) const {
        Basis f = Basis::from_normal(b - a);
        add(geom_ops::make_cylinder(r, r, length(b - a), n, 1, id, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a), tint);
    }
    // Rectangular member from a to b, w across and h deep.
    void bar(Vec3 a, Vec3 b, float w, float h, M id, float bevel = 0, float tint = 0) const {
        Vec3 dir = normalize(b - a);
        Vec3 side = normalize(cross(std::abs(dir.z) > .99f ? Y : Z, dir));
        add(geom_ops::make_beveled_box(Vec3{length(b - a), w, h} * .5f, bevel, id, part),
            Mat4::from_basis(dir, side, cross(dir, side), (a + b) * .5f), tint);
    }
};

struct Studio {
    AssetGeometry &out;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float wear = saturate(env.weathering);
    float dry = saturate(.18f + 1.5f * std::abs(env.season - .42f) - .35f * env.moisture + .8f * env.burn_severity);
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 31;

    Studio(AssetGeometry &o, Seed s, const EnvState &e, const AssetParams &p, const char *name, const char *category)
        : out(o), seed(s), env(e), params(p) {
        out = {};
        out.asset_name = name;
        out.category = category;
        out.meshes.reserve(128); // Frames keep references into this vector.
    }

    M paint(const char *name, B base, Vec3 rgb, float nir, float rough, D detail, float bump = .03f,
            float scale = 24) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.micro_detail = detail;
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.weathering_tint = lerp(rgb * .62f, {.105f, .088f, .066f}, .55f);
        return out.custom_materials.register_material(m);
    }
    M coated(const char *name, Vec3 rgb, float nir, float rough = .42f) {
        M id = paint(name, B::DarkPaintedWood, rgb, nir, rough, D::CorrugatedMetal, .012f, 21);
        auto m = out.custom_materials.get(id);
        m.density_kg_m3 = 7850;
        m.combustibility = 0;
        m.coat_weight = .22f;
        m.coat_roughness = .3f;
        return out.custom_materials.set_material(m);
    }
    PartId label(const char *name, const char *semantic) { return out.register_part(name, semantic); }
    Frame group(const char *name, PartId part, const Mat4 &xf = {}) {
        auto &m = out.meshes.emplace_back();
        m.name = name;
        m.default_part = part;
        return {m, part, xf};
    }
    size_t repeat(Prototype p) {
        auto &g = out.instances.emplace_back();
        g.prototype_index = out.add_prototype(std::move(p));
        return out.instances.size() - 1;
    }
    InstanceState vary(Rng &r, float spread) {
        InstanceState s;
        float v = 1 + r.range(-spread, spread);
        float warm = 1 + r.range(-spread, spread) * .25f;
        s.tint_scale = {v * warm, v, v / warm};
        s.nir_scale = v;
        return s;
    }

    // Site surfaces carry per-vertex reflectance so stains and worn paths
    // cross construction joints. point() edits the position and returns RGB+NIR.
    template <class Point> void ground(const char *name, PartId part, M id, Rect r, float step, Point point) {
        int nx = std::max(1, int(std::ceil((r.x1 - r.x0) / step)));
        int ny = std::max(1, int(std::ceil((r.y1 - r.y0) / step)));
        std::vector<Vec4> albedo;
        albedo.reserve((nx + 1) * (ny + 1));
        Mesh m = grid(nx, ny, id, part, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p{lerpf(r.x0, r.x1, u), lerpf(r.y0, r.y1, v), 0};
            albedo.push_back(point(p, a));
            return p;
        });
        m.name = name;
        m.vertex_albedo = std::move(albedo);
        // Feathered margins dive under the graded terrain. Drop what stays buried.
        std::vector<uint32_t> kept;
        for (size_t i = 0; i < m.indices.size(); i += 3)
            if (std::max({m.positions[m.indices[i]].z, m.positions[m.indices[i + 1]].z,
                          m.positions[m.indices[i + 2]].z}) > -.15f)
                kept.insert(kept.end(), m.indices.begin() + i, m.indices.begin() + i + 3);
        m.indices = std::move(kept);
        out.meshes.push_back(std::move(m));
    }
    Vec4 sod(Vec3 p) const {
        float patch = saturate(.5f + .9f * fbm(phase + p * .8f, 4));
        float straw = saturate(dry * .8f + .45f * (patch - .5f));
        return lerp4({.052f, .083f, .027f, .43f}, {.17f, .135f, .062f, .36f}, straw) * (.86f + .28f * patch);
    }
    static Vec4 lerp4(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }

    // keep() returns the chance that a tussock survives at p.
    template <class Keep> void turf(PartId part, Rect r, float density, float height, Keep keep) {
        size_t first = out.instances.size();
        for (int k = 0; k < 5; k++) {
            Prototype p;
            p.name = "Mown turf tussock";
            p.curves.resize(2);
            p.curves[0].material = mat_id(B::LiveGrass);
            p.curves[1].material = mat_id(B::DryGrass);
            for (auto &c : p.curves) c.part = part;
            for (int j = 0; j < 95; j++) {
                Rng q(seed.child("tussock", k).child(j));
                Vec2 d = q.disk();
                Vec2 bend = q.disk();
                float h = height * q.range(.45f, 1.2f), w = q.range(.0012f, .0027f);
                Vec3 root{d.x * .19f, d.y * .19f, -.012f}, tip{bend.x * .6f * h, bend.y * .6f * h, h};
                p.curves[q.chance(.75f * dry)].add_strand(
                    {root, root + tip * .55f + Z * (.1f * h), root + tip}, {w, .8f * w, .0002f}, q.range(-.8f, .8f));
            }
            std::erase_if(p.curves, [](const CurveSet &c) { return c.empty(); });
            repeat(std::move(p));
        }
        int n = int((r.x1 - r.x0) * (r.y1 - r.y0) * density);
        for (int i = 0; i < n; i++) {
            Rng q(seed.child("sod", i));
            float x = q.range(r.x0, r.x1), y = q.range(r.y0, r.y1), size = q.range(.7f, 1.3f);
            float yaw = q.range(0, kTwoPi);
            int kind = q.range_int(0, 4);
            if (!q.chance(keep(Vec3{x, y, 0}))) continue;
            out.instances[first + kind].add(at(x, y, .008f) * Mat4::rotation_z(yaw) *
                                                Mat4::scale({1, 1, size * (1 - .8f * env.burn_severity)}),
                                            vary(q, .2f));
        }
    }

    // Settled snow keeps to sheltered patches until the load covers them.
    void snow(PartId part, Rect r, float z) {
        if (env.snow_load < .05f) return;
        M id = paint("settled_snow", B::LimeMortar, {.82f, .85f, .89f}, .72f, .84f, D::SnowSparkle, .1f, 22);
        ground("Settled snow", part, id, r, .3f, [&](Vec3 &p, SurfaceAttrs &) {
            float edge = smoothstep(0, .35f, r.inset(p));
            p.z = z - .02f + edge * (.24f * (env.snow_load - .2f) + .06f * fbm(phase + p * .7f, 3));
            return Vec4{.82f, .85f, .89f, .72f};
        });
    }

    void pad(Rect r, float z, float blend) {
        CutoutVolume c;
        c.center = {(r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, 0};
        c.half_extents = {(r.x1 - r.x0) / 2, (r.y1 - r.y0) / 2, 1};
        c.target_z = z;
        c.blend_width = blend;
        out.cutouts.push_back(c);
    }
    void finish(float target_z, float distance, float patch, float mass) {
        auto &h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.slope_deg = .5f;
        h.relief_amplitude = .12f;
        h.grass_density = 4;
        h.patch_radius = patch;
        h.accent_radius = patch * .4f;
        h.preferred_target_z = target_z;
        h.preferred_camera_dist = distance;
        out.estimated_mass_kg = mass;
        std::erase_if(out.meshes, [](const Mesh &m) { return m.empty(); });
        std::erase_if(out.curves, [](const CurveSet &c) { return c.empty(); });
        AttrBakeOptions bake;
        bake.ao_radius = .7f;
        geom_ops::populate_surface_attrs(out, bake);
        auto trim = [](std::vector<Mesh> &meshes) {
            for (auto &m : meshes) {
                m.positions.shrink_to_fit();
                m.normals.shrink_to_fit();
                m.tangents.shrink_to_fit();
                m.uvs.shrink_to_fit();
                m.attrs.shrink_to_fit();
                m.indices.shrink_to_fit();
                m.vertex_albedo.shrink_to_fit();
                m.face_materials.shrink_to_fit();
                m.face_parts.shrink_to_fit();
            }
        };
        trim(out.meshes);
        for (auto &p : out.prototypes) trim(p.meshes);
        for (auto &g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

// Woven panel spanning local X and Z from the origin. Neighbouring wires turn in
// opposite phase and meet at the knuckles.
size_t chainlink(Studio &s, PartId part, M id, float w, float h) {
    constexpr float cell = .037f;
    Prototype p;
    p.name = "Chain-link fabric";
    auto &c = p.curves.emplace_back();
    c.type = CurveSet::CurveType::RoundBSpline;
    c.material = id;
    c.part = part;
    int wires = int(std::round(w / cell)), turns = int(std::round(h / cell));
    for (int i = 0; i <= wires; i++) {
        std::vector<Vec3> path;
        // The spline rounds each bend to 78% of its control amplitude.
        float amp = .5f * w / wires * (i % 2 ? 1.28f : -1.28f);
        for (int j = 0; j <= 3 * turns; j++) {
            float t = float(j) / 3, frac = t - std::floor(t);
            float zig = (int(t + .001f) % 2 ? -1.f : 1.f) * (1 - 2 * frac);
            path.push_back({w * float(i) / wires + amp * zig, .003f * zig, h * t / turns});
        }
        c.add_strand(path, std::vector<float>(path.size(), .0017f));
    }
    return s.repeat(std::move(p));
}

struct TennisCourt : Studio {
    static constexpr float hx = 17.4f, hy = 8.85f, fence_h = 3.05f, top = .03f;
    float pole_h = clampf(params.get_float("light_height", 9), 5, 14);
    Vec3 inner{params.get_float("court_r", .015f), params.get_float("court_g", .052f), params.get_float("court_b", .155f)};
    Vec3 outer{params.get_float("apron_r", .018f), params.get_float("apron_g", .066f), params.get_float("apron_b", .03f)};

    M acrylic = paint("acrylic_court_coating", B::AsphaltWeathered, {.02f, .055f, .06f}, .12f, .93f, D::LimeMortar, .1f, 70);
    M line = paint("edge_paint", B::LimeMortar, {.66f, .66f, .63f}, .67f, .76f, D::None);
    M flat = paint("mow_strip_concrete", B::CastConcrete, {.265f, .25f, .218f}, .31f, .87f, D::LimeMortar, .09f, 34);
    M galv = coated("galvanized_fence_pipe", {.32f, .335f, .34f}, .37f, .5f);
    M mesh_wire = coated("fence_fabric_wire", {.27f, .285f, .29f}, .33f, .55f);
    M post_green = coated("net_post_enamel", {.018f, .06f, .032f}, .14f, .38f);
    M bronze = coated("light_pole_bronze", {.05f, .043f, .036f}, .085f, .42f);
    M lens = coated("led_lens", {.55f, .56f, .54f}, .55f, .12f);
    M cord = paint("braided_net_cord", B::DarkInterior, {.022f, .023f, .022f}, .05f, .85f, D::None);
    M tape = paint("vinyl_headband", B::LimeMortar, {.62f, .62f, .59f}, .66f, .6f, D::None);
    M screen = paint("woven_windscreen", B::LimeMortar, {.012f, .04f, .021f}, .2f, .9f, D::None);
    M felt = paint("optic_yellow_felt", B::LimeMortar, {.47f, .62f, .045f}, .64f, .95f, D::None);
    M slat = paint("bench_slat", B::WeatheredTimber, {.21f, .135f, .075f}, .36f, .7f, D::WoodGrain, .08f, 40);
    M white = coated("umpire_chair_white", {.6f, .6f, .57f}, .62f, .42f);
    M leaf_mat = paint("dry_leaf", B::LimeMortar, {.19f, .1f, .035f}, .38f, .8f, D::None);
    M soil = mat_id(B::SierraSoil), black = mat_id(B::DarkInterior);

    PartId play = label("Playing surface", "ground.court_surface");
    PartId run = label("Run-off surface", "ground.court_apron");
    PartId marks = label("Court lines", "ground.marking");
    PartId net = label("Net and posts", "structure.net");
    PartId fence = label("Fence framework", "structure.fence");
    PartId wire = label("Chain-link fabric", "structure.fence_mesh");
    PartId cloth = label("Windscreens", "structure.windscreen");
    PartId poles = label("Floodlight poles", "structure.light_pole");
    PartId heads = label("Floodlight heads", "structure.light");
    PartId seats = label("Benches and umpire chair", "object.furniture");
    PartId kit = label("Balls and basket", "object.sports_equipment");
    PartId strip = label("Mow strip", "ground.concrete");
    PartId litter = label("Leaf litter", "vegetation.litter");
    PartId lawn = label("Surrounding turf", "vegetation.grass");

    TennisCourt(AssetGeometry &o, Seed s, const EnvState &e, const AssetParams &p)
        : Studio(o, s, e, p, "tennis_court_enclosure", "structure.recreation") {}

    // Standing water collects in shallow birdbaths and leaves a silt outline.
    float hollow(Vec3 p) const { return fbm(phase + p * Vec3{.21f, .27f, 1}, 3) + .1f * fbm(phase + p * 1.3f, 3); }

    void surface() {
        constexpr float px = 12, py = 6;
        auto coat = [&](Vec3 tone, float nir) {
            return [this, tone, nir](Vec3 &p, SurfaceAttrs &a) {
                float broad = fbm(phase + p * .33f, 4), fine = fbm(phase + p * 2.1f, 3), h = hollow(p);
                float ring = std::exp(-std::pow((h - .24f) / .022f, 2.f)), pool = smoothstep(.24f, .3f, h);
                // Foot traffic burnishes the baselines and the service T.
                float ax = std::abs(p.x), base = std::exp(-.9f * std::pow(ax - 12.2f, 2.f) - .1f * p.y * p.y);
                float tee = std::exp(-.5f * (std::pow(ax - 6.4f, 2.f) + p.y * p.y));
                float edge = std::exp(-2.6f * std::min(hx - ax, hy - std::abs(p.y)));
                float dust = saturate(wear * (.2f + .34f * base + .15f * tee + .42f * edge + .36f * broad + .55f * ring));
                p.z = top + .0015f * fine;
                a.color_jitter = clampf(.45f * broad + .35f * fine, -1, 1);
                a.moisture = env.moisture * pool * .8f;
                Vec4 dirt{.18f, .165f, .125f, .27f};
                return lerp4({tone.x, tone.y, tone.z, nir}, dirt, .42f * dust);
            };
        };
        ground("Blue playing surface", play, acrylic, {-px, -py, px, py}, .14f, coat(inner, .16f));
        auto apron = coat(outer, .2f);
        ground("Green run-off", run, acrylic, {-hx, py, hx, hy}, .16f, apron);
        ground("Green run-off", run, acrylic, {-hx, -hy, hx, -py}, .16f, apron);
        ground("Green run-off", run, acrylic, {-hx, -py, -px, py}, .16f, apron);
        ground("Green run-off", run, acrylic, {px, -py, hx, py}, .16f, apron);

        auto f = group("Court lines", marks);
        auto mark = [&](float x0, float y0, float x1, float y1) {
            int nx = std::max(1, int((x1 - x0) / .12f)), ny = std::max(1, int((y1 - y0) / .12f));
            f.add(grid(nx, ny, line, marks, [&](float u, float v, SurfaceAttrs &a) {
                Vec3 p{lerpf(x0, x1, u), lerpf(y0, y1, v), top + .0045f};
                float scuff = fbm(phase + p * 2.8f, 4) + .35f * std::exp(-.5f * std::pow(std::abs(p.x) - 11.9f, 2.f) - .08f * p.y * p.y);
                a.wear = saturate(wear * (.08f + .75f * scuff));
                a.color_jitter = -.5f * a.wear;
                return p;
            }));
        };
        // ITF dimensions, measured to the outside of each line.
        constexpr float L = 11.885f, W = 5.485f, S = 4.115f, T = 6.4f, w = .05f;
        for (float s : {-1.f, 1.f}) {
            float a = s > 0 ? L - .1f : -L;
            mark(a, -W, a + .1f, W);
            float c = s > 0 ? L - .2f : -L + .1f;
            mark(c, -w / 2, c + .1f, w / 2);
            mark(-L + .1f, s > 0 ? W - w : -W, L - .1f, s > 0 ? W : -W + w);
            mark(-L + .1f, s > 0 ? S - w : -S, L - .1f, s > 0 ? S : -S + w);
            float t = s > 0 ? T - w : -T;
            mark(t, -S + w, t + w, S - w);
        }
        mark(-T + w, -w / 2, T - w, w / 2);

        // Reflective cracks telegraph through from the asphalt below.
        CurveSet cracks;
        cracks.name = "Hairline cracks";
        cracks.material = black;
        cracks.part = run;
        for (int i = 0; i < int(2 + 6 * wear * env.age); i++) {
            Rng r(seed.child("crack", i));
            float x = r.range(-hx + 1, hx - 1), y = (i % 2 ? 1 : -1) * hy, dir = i % 2 ? -1.f : 1.f;
            Vec3 p{x, y, top + .003f};
            int steps = r.range_int(18, 60);
            for (int j = 0; j < steps; j++) {
                float dx = r.range(-.09f, .09f), dy = dir * r.range(.04f, .15f);
                Vec3 q = p + Vec3{dx, dy, 0};
                cracks.add_strand({p, q}, {.0035f * (1 - float(j) / steps) + .001f, .0035f * (1 - float(j + 1) / steps) + .001f});
                p = q;
            }
        }
        out.curves.push_back(std::move(cracks));
        auto c = group("Mow strip", strip);
        for (float s : {-1.f, 1.f}) {
            for (int i = 0; i < 12; i++) c.box({(i - 5.5f) * 2.95f, s * (hy + .12f), -.08f}, {2.94f, .36f, .24f}, flat, .012f, (i % 3 - 1) * .15f);
            for (int i = 0; i < 6; i++) c.box({s * (hx + .12f), (i - 2.5f) * 2.95f, -.08f}, {.36f, 2.94f, .24f}, flat, .012f, (i % 3 - 1) * .15f);
            for (float t : {-1.f, 1.f}) c.box({s * (hx + .12f), t * (hy + .12f), -.081f}, {.38f, .38f, .24f}, flat, .012f);
        }
        snow(run, {-hx + .2f, -hy + .2f, hx - .2f, hy - .2f}, top);
    }

    void centre_net() {
        constexpr float half = 6.4f;
        auto f = group("Net posts and band", net);
        // Cable tension leaves a catenary drawn down by the centre strap.
        auto crest = [](float y) { return top + .914f + .156f * std::pow(std::abs(y) / half, 1.25f); };
        for (float s : {-1.f, 1.f}) {
            f.rod({0, s * half, -.4f}, {0, s * half, top + 1.09f}, .044f, post_green, 24);
            f.rod({0, s * half, top + 1.09f}, {0, s * half, top + 1.11f}, .05f, post_green, 24);
            f.rod({0, s * half, top}, {0, s * half, top + .012f}, .1f, galv, 24);
            f.box({.055f, s * half, top + .78f}, {.07f, .06f, .16f}, galv, .008f);
            f.rod({.09f, s * half, top + .78f}, {.16f, s * half, top + .78f}, .012f, galv, 10);
            f.rod({.15f, s * half, top + .78f}, {.15f, s * half, top + .93f}, .009f, galv, 10);
        }
        f.add(grid(1, 90, tape, net, [&](float u, float v, SurfaceAttrs &a) {
            float y = lerpf(-half + .05f, half - .05f, v);
            a.wear = .25f * wear * saturate(.5f + fbm(Vec3{y * 3, 0, 0}, 2));
            return Vec3{.011f, y, crest(y) - .065f * (1 - u)};
        }));
        f.add(grid(1, 90, tape, net, [&](float u, float v, SurfaceAttrs &) {
            float y = lerpf(-half + .05f, half - .05f, v);
            return Vec3{-.011f, y, crest(y) - .065f * u};
        }));
        f.add(grid(1, 90, tape, net, [&](float u, float v, SurfaceAttrs &) {
            float y = lerpf(-half + .05f, half - .05f, v);
            return Vec3{-.011f + .022f * u, y, crest(y)};
        }));
        f.box({0, 0, top + .455f}, {.03f, .05f, .915f}, tape, .004f);
        f.box({0, 0, top + .012f}, {.09f, .07f, .02f}, galv, .004f);
        CurveSet c;
        c.name = "Net cord";
        c.material = cord;
        c.part = net;
        constexpr int nv = 280, nh = 20;
        auto hang = [&](float y, float t) {
            float swell = .035f * std::sin(t * kPi) * (std::sin(y * 1.1f + phase.x) + 3 * env.wind_damage);
            return Vec3{swell, y, lerpf(top + .025f, crest(y) - .05f, t)};
        };
        for (int i = 0; i <= nv; i++) {
            std::vector<Vec3> p;
            for (int j = 0; j <= 6; j++) p.push_back(hang(lerpf(-half + .06f, half - .06f, float(i) / nv), j / 6.f));
            c.add_strand(p, std::vector<float>(p.size(), .0017f));
        }
        for (int j = 0; j <= nh; j++) {
            std::vector<Vec3> p;
            for (int i = 0; i <= 70; i++) p.push_back(hang(lerpf(-half + .06f, half - .06f, i / 70.f), float(j) / nh));
            c.add_strand(p, std::vector<float>(p.size(), j ? .0017f : .004f));
        }
        out.curves.push_back(std::move(c));
    }

    void enclosure() {
        auto f = group("Fence pipework", fence);
        constexpr int nx = 12, ny = 6;
        constexpr float bx = 2 * hx / nx, by = 2 * hy / ny, gate = 1.15f;
        size_t fabric = chainlink(*this, wire, mesh_wire, 1.45f, fence_h - .08f);
        auto side = [&](Vec3 origin, Vec3 dir, int n, float bay, int opening) {
            Vec3 normal = cross(dir, Z);
            Mat4 frame = Mat4::from_basis(dir, -normal, Z, origin);
            for (int i = 0; i < n; i++) {
                Vec3 a = origin + dir * (i * bay), b = a + dir * bay;
                bool open = i == opening;
                float x0 = open ? gate : 0;
                for (int k = 0; k < 2; k++) {
                    float w = (bay - x0) / 2;
                    out.instances[fabric].add(frame * at(i * bay + x0 + k * w, .036f, top + .04f) * Mat4::scale({w / 1.45f, 1, 1}));
                }
                f.rod(a - Z * .5f, a + Z * (top + fence_h + .03f), i ? .03f : .045f, galv, 14);
                f.rod(a + Z * (top + fence_h + .03f), a + Z * (top + fence_h + .06f), i ? .034f : .05f, galv, 14);
                Vec3 lo = a + dir * x0;
                f.rod(a + Z * (top + fence_h), b + Z * (top + fence_h), .021f, galv, 12);
                f.rod(lo + Z * (top + 1.52f), b + Z * (top + 1.52f), .021f, galv, 12);
                f.rod(lo + Z * (top + .07f), b + Z * (top + .07f), .006f, galv, 6);
                if (open) f.rod(lo - Z * .4f, lo + Z * (top + fence_h), .035f, galv, 14);
                // Tension bands grip the fabric at each terminal.
                if (!i)
                    for (int k = 0; k < 8; k++) f.rod(a + Z * (.25f + .38f * k), a + Z * (.27f + .38f * k), .05f, galv, 14);
            }
        };
        side({-hx, hy, 0}, X, nx, bx, 7);
        side({hx, hy, 0}, -Y, ny, by, -1);
        side({hx, -hy, 0}, -X, nx, bx, -1);
        side({-hx, -hy, 0}, Y, ny, by, -1);
        // Pedestrian gate stands ajar with its latch and mesh.
        auto g = f.local(at(-hx + 7 * bx + .05f, hy, 0) * Mat4::rotation_z(.62f));
        for (float z : {.12f, 1.1f, 2.1f}) g.rod({0, 0, z}, {1.05f, 0, z}, .021f, galv, 12);
        for (float u : {0.f, 1.05f}) g.rod({u, 0, .12f}, {u, 0, 2.1f}, .021f, galv, 12);
        out.instances[fabric].add(g.xf * at(.02f, .02f, .12f) * Mat4::scale({1.02f / 1.45f, 1, 1.96f / (fence_h - .08f)}));
        g.box({1.02f, 0, 1.12f}, {.12f, .05f, .09f}, black, .01f);
        f.rod({-hx + 7 * bx, hy, 2.16f}, {-hx + 7 * bx + gate, hy, 2.16f}, .021f, galv, 12);

        // Laced screens behind each baseline billow slightly between ties.
        auto s = group("Windscreens", cloth);
        s.m.double_sided = true;
        for (float e : {-1.f, 1.f})
            s.add(grid(96, 12, screen, cloth, [&](float u, float v, SurfaceAttrs &a) {
                float y = lerpf(-hy + .12f, hy - .12f, u), pocket = std::abs(std::sin(u * ny * kPi));
                float belly = (.02f + .12f * env.wind_damage) * pocket * std::sin(v * kPi);
                a.color_jitter = clampf(.6f * fbm(phase + Vec3{y, v * 3, e}, 3), -1, 1);
                a.wear = .3f * wear * (1 - v);
                float scallop = .018f * std::abs(std::sin(u * 36 * kPi));
                return Vec3{e * (hx - .06f - belly), y, top + .1f + v * 1.86f - scallop * v};
            }));
    }

    void floodlights() {
        Prototype p;
        p.name = "Twin-head LED floodlight pole";
        Frame f{p.meshes.emplace_back(), poles};
        f.rod({0, 0, -1}, {0, 0, .48f}, .24f, flat, 32);
        f.box({0, 0, .495f}, {.32f, .32f, .03f}, bronze, .004f);
        for (float u : {-.12f, .12f})
            for (float v : {-.12f, .12f}) f.rod({u, v, .48f}, {u, v, .57f}, .014f, galv, 8);
        f.add(geom_ops::make_cylinder(.085f, .052f, pole_h - .5f, 24, 4, bronze, poles), at(0, 0, .5f));
        f.box({0, .082f, 1.05f}, {.09f, .02f, .17f}, bronze, .006f);
        f.box({0, 0, pole_h - .06f}, {1.9f, .07f, .07f}, bronze, .008f);
        f.rod({0, 0, pole_h - .02f}, {0, 0, pole_h + .03f}, .058f, bronze, 24);
        // Heads pitch down toward local +Y.
        for (float u : {-.72f, .72f}) {
            auto h = f.as(heads).local(at(u, .1f, pole_h) * Mat4::rotation_x(-.42f));
            h.box({0, .22f, 0}, {.42f, .56f, .075f}, bronze, .02f);
            h.box({0, .22f, -.041f}, {.37f, .5f, .012f}, lens, .003f);
            for (int i = 0; i < 9; i++) h.box({-.17f + .0425f * i, .2f, .055f}, {.008f, .42f, .045f}, bronze);
            h.box({0, -.06f, .01f}, {.09f, .16f, .06f}, bronze, .008f);
        }
        size_t id = repeat(std::move(p));
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f}) out.instances[id].add(at(s * 9.4f, t * (hy + .7f), 0) * Mat4::rotation_z(t > 0 ? kPi : 0));
        auto g = group("Lighting contactor", poles, at(10.6f, hy + .3f, 0));
        g.box({0, 0, 1.3f}, {.42f, .2f, .6f}, galv, .012f);
        for (float u : {-.12f, .12f}) g.rod({u, 0, -.2f}, {u, 0, 1.02f}, .02f, galv, 10);
    }

    void furniture() {
        Prototype p;
        p.name = "Slatted player bench";
        Frame f{p.meshes.emplace_back(), seats};
        for (int i = 0; i < 4; i++) f.box({0, -.16f + .11f * i, .44f}, {1.8f, .095f, .035f}, slat, .008f, .12f * (i % 2));
        for (int i = 0; i < 3; i++) f.box({0, -.25f - .025f * i, .58f + .12f * i}, {1.8f, .03f, .1f}, slat, .008f, -.1f * (i % 2));
        for (float u : {-.7f, .7f}) {
            f.bar({u, .17f, 0}, {u, .17f, .42f}, .045f, .045f, post_green, .005f);
            f.bar({u, -.2f, 0}, {u, -.33f, .88f}, .045f, .045f, post_green, .005f);
            f.box({u, 0, .405f}, {.045f, .42f, .04f}, post_green, .005f);
        }
        size_t id = repeat(std::move(p));
        for (float s : {-1.f, 1.f}) out.instances[id].add(at(s * 2.3f, -hy + .75f, top));

        // Umpire chair beside the net post.
        auto u = group("Umpire chair", seats, at(0, -hy + 1.35f, top));
        for (float a : {-1.f, 1.f})
            for (float b : {-1.f, 1.f}) u.bar({a * .42f, b * .52f, 0}, {a * .27f, b * .24f, 1.62f}, .045f, .045f, white, .006f);
        for (int i = 0; i < 5; i++) {
            float z = .28f + .28f * i, t = z / 1.62f, v = lerpf(.52f, .24f, t);
            u.box({0, v, z}, {2 * lerpf(.42f, .27f, t), .07f, .03f}, white, .005f);
        }
        u.box({0, 0, 1.64f}, {.6f, .54f, .04f}, slat, .01f);
        u.box({0, -.27f, 1.98f}, {.56f, .035f, .5f}, slat, .01f);
        for (float a : {-1.f, 1.f}) {
            u.box({a * .3f, 0, 1.88f}, {.05f, .5f, .035f}, slat, .008f);
            u.box({a * .3f, .22f, 1.76f}, {.03f, .03f, .24f}, white);
        }

        Prototype ball;
        ball.name = "Tennis ball";
        RockOptions o;
        o.subdivisions = 2;
        o.fracture_planes = 0;
        o.fracture_strength = o.ridge_strength = o.micro_roughness = o.flatten_bottom = 0;
        o.material = felt;
        o.part = kit;
        ball.meshes.push_back(geom_ops::make_displaced_rock(seed.child("ball"), Vec3(.034f), o));
        size_t balls = repeat(std::move(ball));
        auto h = group("Ball basket", kit, at(-9.6f, 3.1f, top));
        for (int i = 0; i < 9; i++)
            for (int s : {0, 1}) {
                float a = -.14f + .035f * i;
                h.rod(s ? Vec3{a, -.14f, .55f} : Vec3{-.14f, a, .55f}, s ? Vec3{a, -.14f, .85f} : Vec3{-.14f, a, .85f}, .003f, galv, 5);
                h.rod(s ? Vec3{a, .14f, .55f} : Vec3{.14f, a, .55f}, s ? Vec3{a, .14f, .85f} : Vec3{.14f, a, .85f}, .003f, galv, 5);
            }
        h.box({0, 0, .55f}, {.29f, .29f, .008f}, galv);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f}) {
                h.rod({s * .14f, t * .14f, 0}, {s * .14f, t * .14f, .86f}, .006f, galv, 8);
                h.rod({s * .14f, t * .14f, .86f}, {s * .14f, -t * .14f, .86f}, .006f, galv, 8);
            }
        for (int i = 0; i < 46; i++) {
            Rng r(seed.child("spent", i));
            float x = r.range(-.1f, .1f), y = r.range(-.1f, .1f), z = .59f + .004f * i;
            if (i < 32) {
                out.instances[balls].add(h.xf * at(x, y, z));
                continue;
            }
            // Loose balls roll until the fence or the net stops them.
            bool far_end = r.chance(.6f);
            float u = far_end ? r.range(12.5f, hx - .15f) : r.range(.1f, 4.5f), v = r.range(-6.5f, 6.5f);
            out.instances[balls].add(at(u, v, top + .034f), vary(r, .15f));
        }

        // Leaves drift against the fence line in autumn.
        Prototype leaf;
        leaf.name = "Curled leaf";
        Frame l{leaf.meshes.emplace_back(), litter};
        l.add(grid(4, 4, leaf_mat, litter, [](float u, float v, SurfaceAttrs &) {
            float a = 2 * u - 1, w = std::sin(kPi * (.08f + .84f * v));
            return Vec3{.024f * a * w, .034f * (2 * v - 1), .004f + .013f * a * a};
        }));
        l.m.double_sided = true;
        size_t leaves = repeat(std::move(leaf));
        int count = int(500 + 2600 * smoothstep(.5f, .8f, env.season));
        for (int i = 0; i < count; i++) {
            Rng r(seed.child("leaf", i));
            float along = r.range(-1, 1), drift = std::abs(r.normal(0, .55f)) + .06f, yaw = r.range(0, kTwoPi), roll = r.range(-.6f, .6f);
            int wall = r.range_int(0, 3);
            Vec3 p = wall < 2 ? Vec3{along * hx, (wall ? 1 : -1) * (hy - drift), 0} : Vec3{(wall == 2 ? 1 : -1) * (hx - drift), along * hy, 0};
            if (std::abs(p.x) > hx - .05f || std::abs(p.y) > hy - .05f) continue;
            out.instances[leaves].add(at(p.x, p.y, top + .004f) * Mat4::rotation_z(yaw) * Mat4::rotation_y(roll), vary(r, .45f));
        }
    }

    void surrounds() {
        pad({-hx - 1.6f, -hy - 1.6f, hx + 1.6f, hy + 1.6f}, 0, 4);
        Rect yard{-hx - 1.7f, -hy - 1.7f, hx + 1.7f, hy + 1.7f}, slab{-hx, -hy, hx, hy};
        ground("Verge", lawn, soil, yard, .2f, [&](Vec3 &p, SurfaceAttrs &a) {
            float rim = yard.inset(p) + .7f * fbm(phase + p * .9f, 4);
            p.z = slab.inset(p) > .1f ? -.2f : -.05f + .062f * smoothstep(0, .5f, rim);
            a.color_jitter = fbm(phase + p * 2, 3);
            // Mowers cannot reach the pole bases, players wear the gateway bare.
            float bare = std::exp(-.9f * (std::pow(p.x - 3.4f, 2.f) + std::pow(p.y - hy - .6f, 2.f)));
            return lerp4(sod(p), {.15f, .105f, .065f, .21f}, saturate(bare * 1.3f * (.7f + fbm(p * 3, 2))));
        });
        turf(lawn, yard, 20, .06f, [&](Vec3 p) {
            float bare = std::exp(-.9f * (std::pow(p.x - 3.4f, 2.f) + std::pow(p.y - hy - .6f, 2.f)));
            return slab.inset(p) > -.36f ? 0.f : saturate(yard.inset(p) * 1.5f) * (1 - bare);
        });
    }

    void build() {
        surface();
        centre_net();
        enclosure();
        floodlights();
        furniture();
        surrounds();
        finish(2, 44, 52, 148000);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    TennisCourt(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("tennis_court_enclosure", "structure.recreation",
                    "Regulation acrylic tennis court inside a chain-link enclosure with four floodlight poles",
                    generate_asset)
