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
    Frame offset(float x, float y, float z) const { return local(at(x, y, z)); }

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
    void tube(const std::vector<Vec3> &path, float r, M id, int n = 10, int steps = 4) const {
        std::vector<Vec2> ring;
        for (int i = 0; i < n; i++) ring.push_back({r * std::cos(kTwoPi * i / n), r * std::sin(kTwoPi * i / n)});
        std::vector<SweepKnot> knots;
        for (Vec3 p : path) knots.push_back({p, Vec2{1, 1}});
        SweepOptions o;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.material = id;
        o.part = part;
        add(geom_ops::sweep_profile(ring, knots, o));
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

struct Playground : Studio {
    static constexpr float hx = 4.5f, hy = 3.5f, mulch = .03f;
    static constexpr float ax = -2.35f, bx = .55f, cy = -1.1f, half = .62f, high = 1.55f, low = 1.2f;
    Vec3 slide_rgb{params.get_float("slide_r", .33f), params.get_float("slide_g", .016f), params.get_float("slide_b", .01f)};
    Vec3 steel_rgb{params.get_float("steel_r", .016f), params.get_float("steel_g", .085f), params.get_float("steel_b", .055f)};
    float fade = saturate(.65f * env.age * wear);

    M plastic(const char *name, Vec3 rgb, float nir) {
        // Ultraviolet chalks rotomoulded polyethylene toward a pale matte film.
        M id = paint(name, B::DarkPaintedWood, lerp(rgb, Vec3(.35f), .07f * fade), nir, .36f + .18f * fade, D::LimeMortar, .012f, 60);
        auto m = out.custom_materials.get(id);
        m.coat_weight = .2f;
        m.density_kg_m3 = 950;
        m.combustibility = .55f;
        return out.custom_materials.set_material(m);
    }
    M red = plastic("slide_polyethylene", slide_rgb, .56f);
    M yellow = plastic("panel_polyethylene", {.52f, .26f, .01f}, .6f);
    M blue = plastic("panel_blue_polyethylene", {.02f, .085f, .3f}, .4f);
    M steel = coated("play_steel_enamel", steel_rgb, .2f, .36f);
    M vinyl = paint("vinyl_dipped_deck", B::DarkInterior, {.105f, .085f, .068f}, .17f, .7f, D::LimeMortar, .05f, 60);
    M timber = paint("pressure_treated_post", B::WeatheredTimber, {.235f, .165f, .095f}, .4f, .78f, D::WoodGrain, .13f, 34);
    M border = paint("landscape_timber", B::WeatheredTimber, {.165f, .115f, .068f}, .33f, .84f, D::WoodGrain, .17f, 30);
    M fabric = paint("shade_cloth", B::LimeMortar, {.016f, .115f, .175f}, .34f, .85f, D::None);
    M galv = coated("galvanized_chain", {.3f, .31f, .315f}, .35f, .45f);
    M rubber = paint("molded_rubber", B::DarkInterior, {.026f, .026f, .027f}, .034f, .8f, D::LimeMortar, .03f, 50);
    M flat = paint("curb_concrete", B::CastConcrete, {.265f, .25f, .218f}, .31f, .87f, D::LimeMortar, .09f, 34);
    M chip_mat = paint("engineered_wood_fibre", B::WeatheredTimber, {.165f, .092f, .045f}, .37f, .88f, D::WoodGrain, .12f, 60);
    M bed = mat_id(B::PineDuffLitter), soil = mat_id(B::SierraSoil);

    PartId fibre = label("Woodchip safety surface", "ground.mulch");
    PartId curb = label("Timber border", "ground.curb");
    PartId decks = label("Play decks", "structure.platform");
    PartId posts = label("Structural posts", "structure.frame");
    PartId rails = label("Guardrails", "structure.railing");
    PartId panels = label("Activity panels", "structure.panel");
    PartId tube = label("Tube slide", "structure.slide");
    PartId climb = label("Climbers and bridge", "structure.climber");
    PartId shade = label("Canopy shade", "structure.canopy");
    PartId swing = label("Swing frame", "structure.swing");
    PartId seats = label("Swing seats and chain", "structure.swing_seat");
    PartId bench = label("Park bench", "object.furniture");
    PartId lawn = label("Park turf", "vegetation.grass");

    Playground(AssetGeometry &o, Seed s, const EnvState &e, const AssetParams &p)
        : Studio(o, s, e, p, "playground_structure", "structure.recreation") {}

    size_t bolts = 0;
    void deck(const Frame &f, float x, float z, float roof) {
        auto p = f.as(posts);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f}) {
                Vec3 c{x + s * half, cy + t * half, 0};
                p.box({c.x, c.y, (roof - .6f) / 2}, {.1f, .1f, roof + .6f}, timber, .01f, Rng(seed.child("post", int(8 * x + 2 * s + t) + 64)).range(-.3f, .3f));
                p.box({c.x, c.y, roof + .012f}, {.115f, .115f, .03f}, steel, .008f);
                for (float h : {z - .12f, z + .95f})
                    for (int k : {0, 1}) out.instances[bolts].add(at(c.x, c.y, h) * Mat4::rotation_z(k ? (s > 0 ? -kHalfPi : kHalfPi) : (t > 0 ? 0 : kPi)) * at(0, .05f, 0));
            }
        auto d = f.as(decks);
        // Perforated vinyl-dipped deck on a steel channel.
        d.box({x, cy, z - .015f}, {2 * half - .02f, 2 * half - .02f, .03f}, vinyl, .006f);
        for (int i = 0; i < 15; i++)
            for (int j = 0; j < 15; j++) {
                float u = x + (i - 7) * .075f, v = cy + (j - 7) * .075f;
                d.rod({u, v, z - .002f}, {u, v, z + .0012f}, .014f, rubber, 8);
            }
        for (float s : {-1.f, 1.f}) {
            d.box({x, cy + s * half, z - .09f}, {2 * half + .1f, .045f, .14f}, steel, .006f);
            d.box({x + s * half, cy, z - .09f}, {.045f, 2 * half + .1f, .14f}, steel, .006f);
        }
    }
    // Vertical-bar barrier spanning two posts at deck level.
    void barrier(const Frame &f, Vec3 a, Vec3 b, int bars) {
        for (float h : {.09f, .96f}) f.rod(a + Z * h, b + Z * h, .019f, steel, 12);
        for (int i = 0; i < bars; i++) {
            Vec3 p = lerp(a, b, (i + .7f) / (bars + .4f));
            f.rod(p + Z * .09f, p + Z * .96f, .0115f, steel, 10);
        }
    }

    void tower() {
        Prototype p;
        p.name = "Tamper-resistant dome bolt";
        Frame h{p.meshes.emplace_back(), posts};
        h.rod({0, 0, 0}, {0, .006f, 0}, .021f, galv, 16);
        h.rod({0, .005f, 0}, {0, .015f, 0}, .013f, galv, 10);
        bolts = repeat(std::move(p));
        auto f = group("Decks and posts", posts);
        deck(f, ax, high, 3.15f);
        deck(f, bx, low, 2.3f);
        auto r = f.as(rails);
        barrier(r, {ax - half, cy - half, high}, {ax + half, cy - half, high}, 9);
        barrier(r, {bx - half, cy - half, low}, {bx + half, cy - half, low}, 9);
        // Bubble panel on the outer face, noughts and crosses between posts.
        auto w = f.as(panels).local(at(ax - half, cy, high) * Mat4::rotation_z(kHalfPi));
        w.box({0, 0, .5f}, {1.1f, .022f, .84f}, blue, .008f);
        w.add(geom_ops::make_hollow_cylinder(.24f, .29f, .05f, 40, 1, yellow, panels), at(0, .035f, .54f) * Mat4::rotation_x(kHalfPi));
        w.rod({0, -.02f, .54f}, {0, .018f, .54f}, .24f, rubber, 36);
        auto g = f.as(panels).offset(ax + .02f, cy + half, .72f);
        for (int i = 0; i < 9; i++) {
            float u = -.26f + .26f * (i % 3), z = -.24f + .24f * (i / 3);
            g.rod({u - .095f, 0, z}, {u + .095f, 0, z}, .085f, i % 2 ? yellow : red, 20);
            g.box({u, .087f, z}, {.07f, .008f, .07f}, rubber, .002f);
        }
        for (float s : {-1.f, 0.f, 1.f}) g.rod({-.55f, 0, .36f * s}, {.55f, 0, .36f * s}, .016f, steel, 10);

        // Shade sails over the high deck, tensioned on a hipped pipe frame.
        auto c = group("Canopy", shade);
        c.m.double_sided = true;
        constexpr float reach = 1.08f;
        Vec3 apex{ax, cy, 4.02f};
        for (int k = 0; k < 4; k++) {
            auto q = c.local(at(ax, cy, 0) * Mat4::rotation_z(k * kHalfPi));
            float torn = env.wind_damage > .6f && k == 1 ? 1 : 0;
            q.add(grid(22, 16, fabric, shade, [&](float u, float v, SurfaceAttrs &a) {
                float s = 2 * u - 1, span = reach * (1 - v);
                float sag = .075f * (1 - s * s) * std::sin(kPi * std::min(1.f, v * .9f + .05f));
                float hem = .09f * (1 - s * s) * std::pow(1 - v, 6.f);
                a.color_jitter = clampf(.35f * fbm(phase + Vec3{s, v * 3, float(k)}, 3) + .2f * v, -1, 1);
                a.wear = .25f * wear * v;
                return Vec3{s * span, span - hem, lerpf(3.13f, apex.z, v) - sag - torn * .5f * (1 - v) * saturate(s)};
            }));
            Vec3 corner{reach, reach, 3.13f};
            q.as(posts).rod(corner, {0, 0, apex.z}, .02f, steel, 12);
            q.as(posts).rod({-reach, reach, 3.12f}, {reach, reach, 3.12f}, .016f, steel, 10);
            q.as(posts).rod({half, half, 3.1f}, {reach, reach, 3.13f}, .02f, steel, 12);
        }
        c.as(posts).rod(apex - Z * .06f, apex + Z * .05f, .05f, steel, 18);
    }

    void slide() {
        // Exits the high deck toward the street side and curls to a low run-out.
        const std::vector<Vec3> path{{ax - .0f, cy + half - .06f, high + .4f}, {ax, cy + half + .42f, high + .32f},
                                     {ax - .1f, cy + half + 1.05f, high - .06f}, {ax - .02f, cy + half + 1.75f, 1.02f},
                                     {ax + .42f, cy + half + 2.3f, .69f}, {ax + 1.08f, cy + half + 2.52f, .5f},
                                     {ax + 1.75f, cy + half + 2.45f, .45f}};
        auto f = group("Tube slide", tube);
        std::vector<SweepKnot> knots;
        for (Vec3 p : path) knots.push_back({p, Vec2{1, 1}});
        auto shell = [&](float r, bool inside) {
            std::vector<Vec2> ring;
            for (int i = 0; i < 40; i++) {
                float a = kTwoPi * i / 40 * (inside ? -1 : 1);
                ring.push_back({r * std::cos(a), r * std::sin(a)});
            }
            SweepOptions o;
            o.steps_per_span = 12;
            o.material = red;
            o.part = tube;
            f.add(geom_ops::sweep_profile(ring, knots, o));
        };
        shell(.39f, false);
        shell(.375f, true);
        auto collar = [&](Vec3 c, Vec3 dir, float r0, float r1, float w, M id) {
            Basis b = Basis::from_normal(dir);
            f.add(geom_ops::make_hollow_cylinder(r0, r1, w, 44, 1, id, tube), Mat4::from_basis(b.tangent, b.bitangent, b.normal, c - b.normal * (w / 2)));
        };
        for (size_t i = 0; i < path.size(); i++) {
            Vec3 dir = normalize(path[std::min(i + 1, path.size() - 1)] - path[i ? i - 1 : 0]);
            bool end = !i || i + 1 == path.size();
            collar(path[i], dir, .374f, end ? .43f : .425f, end ? .035f : .05f, red);
            if (end) continue;
            // Flanged joints are drawn together by a ring of bolts.
            Basis b = Basis::from_normal(dir);
            for (int k = 0; k < 10; k++) {
                float a = kTwoPi * k / 10;
                Vec3 q = path[i] + (b.tangent * std::cos(a) + b.bitangent * std::sin(a)) * .408f;
                f.rod(q - dir * .034f, q + dir * .034f, .008f, galv, 8);
            }
        }
        // Entry hood closes the deck opening around the tube.
        auto h = f.as(panels).offset(ax, cy + half, high);
        for (float s : {-1.f, 1.f}) h.box({s * .485f, 0, .5f}, {.14f, .035f, .98f}, yellow, .01f);
        h.box({0, 0, .9f}, {.86f, .035f, .18f}, yellow, .01f);
        for (size_t i : {3u, 5u}) {
            Vec3 p = path[i] - Z * .39f;
            f.as(posts).rod({p.x, p.y, -.5f}, p, .03f, steel, 14);
            f.as(posts).box(p + Z * .01f, {.24f, .12f, .02f}, steel, .004f);
        }
    }

    void climbers() {
        auto f = group("Bridge and climbers", climb);
        // Clatter bridge planks hang in a shallow catenary between the decks.
        Vec3 a{ax + half + .05f, cy, high}, b{bx - half - .05f, cy, low};
        constexpr int n = 11;
        auto sag = [&](float t) { return lerp(a, b, t) - Z * (.13f * 4 * t * (1 - t)); };
        for (int i = 0; i < n; i++) {
            float t = (i + .5f) / n;
            Rng r(seed.child("plank", i));
            Vec3 p = sag(t), d = normalize(sag(t + .04f) - sag(t - .04f));
            float tilt = r.range(-.03f, .03f), tint = r.range(-.4f, .4f);
            f.local(Mat4::from_basis(d, Y, cross(d, Y), p) * Mat4::rotation_x(tilt)).box({}, {.128f, 1, .038f}, timber, .008f, tint);
        }
        for (float s : {-1.f, 1.f}) {
            std::vector<Vec3> top, mid;
            for (int i = 0; i <= 5; i++) {
                float t = i / 5.f;
                top.push_back(sag(t) + Vec3{0, s * .55f, .92f});
                mid.push_back(sag(t) + Vec3{0, s * .55f, .03f});
            }
            f.as(rails).tube(top, .02f, steel, 12, 4);
            f.as(rails).tube(mid, .012f, galv, 8, 4);
            for (int i = 0; i < 9; i++) {
                float t = (i + .5f) / 9;
                f.as(rails).rod(sag(t) + Vec3{0, s * .55f, .03f}, sag(t) + Vec3{0, s * .55f, .92f}, .009f, galv, 8);
            }
        }
        // Arched ladder at the front of the low deck.
        auto arch = [&](float t) {
            float e = t * kHalfPi;
            return Vec3{0, cy + half + .04f + 1.05f * std::cos(e), -.3f + (low + .32f) * std::sin(e)};
        };
        for (float s : {-1.f, 1.f}) {
            std::vector<Vec3> path;
            for (int i = 0; i <= 8; i++) path.push_back(arch(i / 8.f) + X * (bx + s * .34f));
            f.tube(path, .024f, yellow, 14, 4);
            f.tube({{bx + s * .34f, cy + half + .5f, low - .06f}, {bx + s * .35f, cy + half + .42f, low + .42f}, {bx + s * .37f, cy + half + .2f, low + .8f}, {bx + s * .42f, cy + half, low + .92f}}, .019f, steel, 12, 4);
        }
        for (int i = 1; i < 7; i++) {
            Vec3 p = arch(.12f + i * .125f);
            f.rod(p + X * (bx - .34f), p + X * (bx + .34f), .019f, yellow, 14);
        }
        // Rock wall leans on the free side of the low deck.
        auto w = f.local(at(bx + half + .3f, cy, low / 2 - .06f) * Mat4::rotation_z(-kHalfPi) * Mat4::rotation_x(.42f));
        w.box({0, 0, 0}, {1.02f, .035f, 1.42f}, blue, .012f);
        for (int i = 0; i < 13; i++) {
            Rng r(seed.child("hold", i));
            float u = (i % 3 - 1) * .3f + r.range(-.07f, .07f), z = -.56f + .27f * (i / 3) + r.range(-.04f, .04f), yaw = r.range(0, kTwoPi);
            RockOptions o;
            o.subdivisions = 2;
            o.material = i % 2 ? yellow : red;
            o.part = climb;
            w.add(geom_ops::make_displaced_rock(seed.child("grip", i), {.062f, .046f, .042f}, o), at(u, .035f, z) * Mat4::rotation_y(yaw));
        }
        for (float s : {-1.f, 1.f}) f.as(rails).tube({{bx + half + .5f, cy + s * .55f, .5f}, {bx + half + .3f, cy + s * .55f, low + .45f}, {bx + half + .14f, cy + s * .56f, low + .84f}, {bx + half, cy + s * half, low + .92f}}, .019f, steel, 12, 4);
        // Kick plates and a shop counter below the high deck.
        f.as(panels).box({ax, cy - half, .72f}, {1.1f, .03f, .3f}, yellow, .01f);
        f.as(decks).box({ax, cy - half + .13f, .58f}, {1.1f, .26f, .03f}, blue, .01f);
    }

    void swings() {
        constexpr float x0 = 2.05f, x1 = 4.05f, y = 1.05f, top = 2.42f;
        auto f = group("Swing frame", swing);
        f.rod({x0 - .12f, y, top}, {x1 + .12f, y, top}, .044f, steel, 20);
        for (float u : {x0, x1}) {
            for (float s : {-1.f, 1.f}) {
                f.rod({u + (u < 3 ? -.12f : .12f), y + s * 1.12f, -.4f}, {u, y + s * .04f, top}, .037f, yellow, 18);
                f.as(curb).rod({u + (u < 3 ? -.125f : .125f), y + s * 1.13f, -.3f}, {u + (u < 3 ? -.125f : .125f), y + s * 1.13f, -.03f}, .13f, flat, 18);
            }
            f.rod({u, y - .53f, 1.3f}, {u, y + .53f, 1.3f}, .022f, yellow, 12);
            f.rod({u - .05f, y, top}, {u + .05f, y, top}, .06f, galv, 20);
        }
        // Chain links alternate a quarter turn. Each seat rests at its own angle.
        Prototype link;
        link.name = "Welded chain link";
        Frame l{link.meshes.emplace_back(), seats};
        std::vector<Vec3> loop;
        for (int i = 0; i < 12; i++) {
            float a = kTwoPi * i / 12;
            loop.push_back({.0095f * std::cos(a), 0, .0125f * std::sin(a) + (std::sin(a) >= 0 ? .008f : -.008f)});
        }
        for (int i = 0; i < 12; i++) l.rod(loop[i], loop[(i + 1) % 12], .0032f, galv, 5);
        size_t links = repeat(std::move(link));
        for (int k = 0; k < 2; k++) {
            Rng r(seed.child("swing", k));
            float phi = (k ? -.13f : .07f) + r.range(-.03f, .03f) + .5f * env.wind_damage, u = lerpf(x0, x1, k ? .74f : .27f), twist = r.range(-.12f, .12f);
            constexpr float len = 1.84f;
            Mat4 pend = at(u, y, top - .05f) * Mat4::rotation_x(phi);
            auto h = f.as(seats).local(pend);
            for (float s : {-1.f, 1.f}) {
                Vec3 a{s * .25f, 0, -.05f}, b{s * .225f, twist * s * .12f, -len};
                h.box({s * .25f, 0, -.01f}, {.03f, .05f, .09f}, galv, .006f);
                int n = int(length(b - a) / .0345f);
                Basis o = Basis::from_normal(b - a);
                for (int i = 0; i < n; i++)
                    out.instances[links].add(pend * Mat4::from_basis(o.tangent, o.bitangent, o.normal, lerp(a, b, (i + .5f) / n)) * Mat4::rotation_z(i % 2 * kHalfPi));
                h.rod(lerp(a, b, .56f), lerp(a, b, .86f), .0165f, s * (k ? 1.f : -1.f) > 0 ? yellow : blue, 14);
            }
            // Strap seat curves under its own chain anchors.
            for (int side : {0, 1})
                h.add(grid(20, 4, rubber, seats, [&](float q, float v, SurfaceAttrs &) {
                    float a = side ? 1 - 2 * q : 2 * q - 1;
                    return Vec3{.225f * a, (v - .5f) * .15f + twist * a * .12f, -len - .095f * (1 - a * a) - .011f * side};
                }));
        }
    }

    // Kicked hollows below the swings and at the slide exit.
    float hollow(Vec3 p) const {
        auto dip = [&](float x, float y, float rx, float ry, float d) { return d * std::exp(-std::pow((p.x - x) / rx, 2.f) - std::pow((p.y - y) / ry, 2.f)); };
        return dip(2.59f, 1.05f, .32f, .62f, .085f) + dip(3.53f, 1.05f, .32f, .62f, .085f) + dip(ax + 2.35f, 1.98f, .5f, .4f, .06f) + dip(bx, .9f, .5f, .3f, .035f);
    }
    float fill(Vec3 p) const {
        Rect pit{-hx, -hy, hx, hy};
        return mulch + .045f * fbm(phase + p * 1.3f, 4) - hollow(p) + .035f * std::exp(-4 * pit.inset(p));
    }

    void safety_surface() {
        CutoutVolume pit;
        pit.center = {0, 0, 0};
        pit.half_extents = {hx + .9f, hy + .9f, 1};
        pit.blend_width = 2.2f;
        out.cutouts.push_back(pit);
        pit.kind = CutoutVolume::Kind::ChannelTrough;
        pit.half_extents = {hx - .05f, hy - .05f, 1};
        pit.target_z = -.3f;
        pit.blend_width = .02f;
        out.cutouts.push_back(pit);
        ground("Woodchip bed", fibre, bed, {-hx, -hy, hx, hy}, .055f, [&](Vec3 &p, SurfaceAttrs &a) {
            float tone = fbm(phase + p * 1.7f, 4), dug = saturate(hollow(p) * 13);
            p.z = fill(p);
            a.color_jitter = clampf(1.3f * fbm(phase + p * 9, 3), -1, 1);
            a.moisture = env.moisture * dug;
            Vec4 fresh{.115f, .065f, .032f, .3f}, grey{.115f, .085f, .057f, .25f}, damp{.05f, .031f, .018f, .14f};
            return lerp4(lerp4(fresh, grey, saturate(wear + tone)), damp, .75f * dug);
        });
        // Shredded fibre lies in all directions over the darker bed.
        size_t first = out.instances.size();
        for (int k = 0; k < 5; k++) {
            Prototype p;
            p.name = "Wood chip";
            Rng r(seed.child("shred", k));
            Frame c{p.meshes.emplace_back(), fibre};
            float w = r.range(.007f, .016f), len = r.range(.025f, .062f), bow = r.range(-.006f, .009f);
            c.add(grid(4, 1, chip_mat, fibre, [&](float u, float v, SurfaceAttrs &) {
                float s = 2 * u - 1;
                return Vec3{s * len / 2, (v - .5f) * w * (1 - .4f * s * s), .003f + bow * (1 - s * s)};
            }));
            c.m.double_sided = true;
            repeat(std::move(p));
        }
        for (int i = 0; i < 34000; i++) {
            Rng r(seed.child("chip", i));
            bool spilled = i < 700;
            float x = r.range(-hx, hx), y = r.range(-hy, hy), yaw = r.range(0, kTwoPi), pitch = r.normal(0, .22f), roll = r.normal(0, .3f);
            if (spilled) {
                float side = r.chance(.5f) ? 1.f : -1.f, stray = std::abs(r.normal(0, .16f));
                (i % 2 ? x : y) = side * ((i % 2 ? hx : hy) + .16f + stray);
            }
            Vec3 p{x, y, 0};
            float dug = hollow(p);
            if (!spilled && r.chance(9 * dug)) continue;
            auto s = vary(r, .42f);
            s.tint_scale = s.tint_scale * lerp({1.15f, 1, .84f}, {.86f, .89f, .93f}, r.uniform() * (.4f + wear));
            out.instances[first + r.range_int(0, 4)].add(at(x, y, spilled ? .012f : fill(p) + .004f) * Mat4::rotation_z(yaw) * Mat4::rotation_y(pitch) * Mat4::rotation_x(roll), s);
        }
        snow(fibre, {-hx + .1f, -hy + .1f, hx - .1f, hy - .1f}, .05f);
    }

    void surround() {
        auto f = group("Border timbers", curb);
        Rng r(seed.child("border"));
        auto course = [&](Vec3 a, Vec3 b, int n) {
            for (int i = 0; i < n; i++) {
                Vec3 p = lerp(a, b, float(i) / n), q = lerp(a, b, float(i + 1) / n), d = normalize(b - a);
                float dz = r.range(-.006f, .006f), tint = r.range(-.4f, .35f);
                f.bar(p + d * .003f + Z * dz, q - d * .003f + Z * dz, .14f, .27f, border, .014f, tint);
                for (float t : {.12f, .88f}) {
                    Vec3 c = lerp(p, q, t);
                    f.rod({c.x, c.y, .1f + dz}, {c.x, c.y, .1395f + dz}, .011f, mat_id(B::RustedSteel), 8);
                }
            }
        };
        constexpr float u = hx + .07f, v = hy + .07f, z = .003f;
        course({-u - .07f, v, z}, {u + .07f, v, z}, 4);
        course({-u - .07f, -v, z}, {u + .07f, -v, z}, 4);
        course({-u, -v + .07f, z}, {-u, v - .07f, z}, 3);
        course({u, -v + .07f, z}, {u, v - .07f, z}, 3);
        // Slatted bench for whoever is minding the children.
        auto s = f.as(bench).local(at(3.35f, -2.75f, mulch));
        for (int i = 0; i < 4; i++) s.box({0, .14f - .11f * i, .44f}, {1.5f, .095f, .035f}, timber, .008f, .15f * (i % 2));
        for (int i = 0; i < 3; i++) s.box({0, -.26f - .025f * i, .58f + .12f * i}, {1.5f, .03f, .1f}, timber, .008f, -.15f * (i % 2));
        for (float t : {-.6f, .6f}) {
            s.bar({t, .13f, -.3f}, {t, .13f, .42f}, .05f, .05f, steel, .005f);
            s.bar({t, -.21f, -.3f}, {t, -.34f, .88f}, .05f, .05f, steel, .005f);
            s.box({t, -.03f, .405f}, {.05f, .4f, .04f}, steel, .005f);
        }
        // Transfer ramp breaches the border for level access.
        f.local(at(-.4f, hy + .5f, .0f) * Mat4::rotation_x(-.145f)).box({}, {1.25f, .8f, .16f}, flat, .012f);

        Rect yard{-hx - 1.35f, -hy - 1.35f, hx + 1.35f, hy + 1.35f}, pit{-hx - .1f, -hy - .1f, hx + .1f, hy + .1f};
        ground("Park lawn", lawn, soil, yard, .1f, [&](Vec3 &p, SurfaceAttrs &a) {
            float rim = yard.inset(p) + .8f * fbm(phase + p * 1.1f, 4);
            p.z = pit.inset(p) > .1f ? -.4f : -.05f + .068f * smoothstep(0, .5f, rim) + .008f * fbm(p * 3, 2);
            a.color_jitter = fbm(phase + p * 2.2f, 3);
            // Bare strip where feet cut in across the border.
            float path = std::exp(-1.1f * std::pow(p.x + .4f, 2.f)) * smoothstep(hy, hy + .1f, p.y) + .55f * std::exp(-9 * std::max(0.f, -pit.inset(p)));
            return lerp4(sod(p), {.135f, .092f, .055f, .2f}, saturate(path * (.75f + fbm(phase + p * 3, 3))));
        });
        turf(lawn, yard, 42, .062f, [&](Vec3 p) {
            float path = std::exp(-1.1f * std::pow(p.x + .4f, 2.f)) * float(p.y > hy);
            return pit.inset(p) > -.13f ? 0.f : saturate(yard.inset(p) * 1.8f) * (1 - .9f * path);
        });
    }

    void build() {
        tower();
        slide();
        climbers();
        swings();
        safety_surface();
        surround();
        finish(1.35f, 14, 22, 3900);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    Playground(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("playground_structure", "structure.recreation",
                    "Timber and steel park playground with tube slide, clatter bridge, swings and shade canopy",
                    generate_asset)
