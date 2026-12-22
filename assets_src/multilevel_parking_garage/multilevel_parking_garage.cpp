#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using geom_ops::append_mesh;
constexpr auto concrete = mat_id(B::WeatheredConcrete), cast = mat_id(B::CastConcrete);
constexpr auto zinc = mat_id(B::GalvanizedSteel), rust = mat_id(B::RustedSteel);
constexpr auto dark = mat_id(B::DarkInterior), clear = mat_id(B::ArchitecturalGlass);
constexpr Vec3 X{1, 0, 0}, Z{0, 0, 1};

Mat4 at(float x, float y, float z) {
    return Mat4::translation({x, y, z});
}

// Across the bay, out toward the street, then up.
struct Frame {
    Mesh &m;
    PartId part;
    Mat4 xf{};
    Frame as(PartId id) const { return {m, id, xf}; }
    Frame local(Mat4 t) const { return {m, part, xf * t}; }
    Frame offset(float x, float y, float z) const { return local(at(x, y, z)); }

    void box(Vec3 p, Vec3 size, MaterialId id, float bevel = 0, float tint = 0) const {
        append_mesh(m, geom_ops::make_beveled_box(size * .5f, bevel, id, part), xf * Mat4::translation(p),
                    tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId id, int n = 10) const {
        Basis f = Basis::from_normal(b - a);
        append_mesh(m, geom_ops::make_cylinder(r, r, length(b - a), n, 1, id, part),
                    xf * Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void cone(float z, float r0, float r1, float h, MaterialId id, int n = 32) const {
        append_mesh(m, geom_ops::make_cylinder(r0, r1, h, n, 1, id, part), xf * at(0, 0, z));
    }
    void rim(float z, float radius, float gauge, float h, MaterialId id, int n = 32) const {
        append_mesh(m, geom_ops::make_hollow_cylinder(radius - gauge, radius, h, n, 1, id, part),
                    xf * at(0, 0, z));
    }
    // Convex, counterclockwise from the visible side.
    void poly(std::span<const Vec3> p, MaterialId id, float tint = 0) const {
        Mesh f;
        f.default_material = id;
        f.default_part = part;
        f.positions.assign(p.begin(), p.end());
        for (uint32_t i = 2; i < p.size(); i++)
            f.indices.insert(f.indices.end(), {0, i - 1, i});
        append_mesh(m, f, xf, tint);
    }
    // ThinGlass evaluates the complete optical path through a single sheet.
    void pane(float w, float h, MaterialId id) const {
        Vec3 p[] = {{-w / 2, 0, 0}, {-w / 2, 0, h}, {w / 2, 0, h}, {w / 2, 0, 0}};
        poly(p, id);
    }
    // Star-shaped (out, up) section swept across the bay. Miters lengthen the
    // outer edge at the -x and +x ends so returns meet at exterior corners.
    void extrude(std::span<const Vec2> s, float len, MaterialId id, Vec2 miter = {}, float tint = 0) const {
        Mesh e;
        e.default_material = id;
        e.default_part = part;
        auto put = [&](Vec2 q, float side) {
            e.positions.push_back({side * (len / 2 + (side < 0 ? miter.x : miter.y) * q.x), q.x, q.y});
        };
        uint32_t n = s.size();
        for (uint32_t i = 0; i < n; i++) {
            Vec2 a = s[i], b = s[(i + 1) % n];
            uint32_t k = e.positions.size();
            put(a, 1), put(a, -1), put(b, -1), put(b, 1);
            e.indices.insert(e.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        }
        for (float side : {1.f, -1.f}) {
            uint32_t k = e.positions.size();
            for (auto q : s)
                put(q, side);
            for (uint32_t i = 2; i < n; i++)
                e.indices.insert(e.indices.end(),
                                 {k, k + (side > 0 ? i - 1 : i), k + (side > 0 ? i : i - 1)});
        }
        append_mesh(m, e, xf, tint);
    }
    // Rounded polyline, for bent pipe, rails and cable.
    void pipe(std::span<const Vec3> p, float r, MaterialId id, float bend = 0, int n = 10) const {
        std::vector<Vec3> path{p.front()};
        for (size_t i = 1; i + 1 < p.size(); i++) {
            Vec3 a = p[i] + normalize(p[i - 1] - p[i]) * bend, b = p[i] + normalize(p[i + 1] - p[i]) * bend;
            for (int k = 0; k <= 6; k++)
                path.push_back(lerp(lerp(a, p[i], k / 6.f), lerp(p[i], b, k / 6.f), k / 6.f));
        }
        path.push_back(p.back());
        Mesh t;
        t.default_material = id;
        t.default_part = part;
        Vec3 side = Basis::from_normal(path[1] - path[0]).tangent;
        for (size_t i = 0; i < path.size(); i++) {
            Vec3 dir = normalize(path[std::min(i + 1, path.size() - 1)] - path[i ? i - 1 : 0]);
            side = normalize(side - dir * dot(side, dir));
            Vec3 up = cross(dir, side);
            for (int j = 0; j <= n; j++) {
                float phi = kTwoPi * j / n;
                Vec3 out = side * std::cos(phi) + up * std::sin(phi);
                t.positions.push_back(path[i] + out * r);
                t.normals.push_back(out);
                if (j == n || i + 1 == path.size()) continue;
                uint32_t k = i * (n + 1) + j, b = k + n + 1;
                t.indices.insert(t.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
            }
        }
        append_mesh(m, t, xf);
    }
    void pipe(std::initializer_list<Vec3> p, float r, MaterialId id, float bend = 0, int n = 10) const {
        pipe(std::span(p.begin(), p.size()), r, id, bend, n);
    }
};

template <class Point> Mesh grid(int nx, int ny, MaterialId id, PartId part, Point point) {
    Mesh m;
    m.default_part = part;
    m.default_material = id;
    for (int j = 0; j <= ny; j++)
        for (int i = 0; i <= nx; i++) {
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

constexpr float rise = 3.05f, grade = .1f;

struct Garage {
    AssetGeometry &asset;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float wear = saturate(.65f * env.weathering + .35f * env.age);
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 31;

    MaterialId finish(MaterialId source, const char *name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(source);
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.weathering_tint = {.092f, .08f, .064f};
        return asset.custom_materials.register_material(m);
    }
    MaterialId glazing(const char *name, Vec3 through, float nir, float ior) {
        auto m = asset.custom_materials.get(clear);
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(through, nir);
        m.ior = ior;
        return asset.custom_materials.register_material(m);
    }
    Frame group(const char *name, PartId part, Mat4 xf = {}) {
        auto &m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part, xf};
    }
    size_t repeat(Prototype p) {
        auto &g = asset.instances.emplace_back();
        g.prototype_index = asset.add_prototype(std::move(p));
        return asset.instances.size() - 1;
    }
    void place(size_t id, const Mat4 &xf, float tint = 1) {
        InstanceState st;
        st.tint_scale = Vec3(tint);
        st.nir_scale = tint;
        asset.instances[id].add(xf, st);
    }

    std::vector<size_t> tufts{};
    void grasses(PartId part, float lo, float hi) {
        for (int i = 0; i < 4; i++) {
            Prototype g;
            g.name = "Grass clump";
            g.curves.resize(2);
            g.curves[0].material = mat_id(B::LiveGrass);
            g.curves[1].material = mat_id(B::DryGrass);
            g.curves[0].part = g.curves[1].part = part;
            float dormant = saturate(.06f + 1.5f * std::max(0.f, std::abs(env.season - .42f) - .08f));
            for (int j = 0; j < 150; j++) {
                Rng r(seed.child("tuft", i).child(j));
                Vec2 q = r.disk();
                float h = r.range(lo, hi), t = r.range(.0018f, .0046f), tint = r.range(-.8f, .8f);
                Vec3 root{.1f * q.x, .1f * q.y, -.02f}, bow{.5f * h * q.x, .5f * h * q.y, 0};
                g.curves[r.chance(dormant)].add_strand(
                    {root, root + Z * (.55f * h) + bow * .15f, root + Z * (.9f * h) + bow * .5f,
                     root + Z * (h * (1 - .35f * length(q))) + bow},
                    {t, t, .7f * t, .0002f}, tint);
            }
            tufts.push_back(repeat(std::move(g)));
        }
    }
    void sow(Rng &r, Vec3 p, float scale) {
        float yaw = r.uniform() * kTwoPi;
        place(tufts[r.range_int(0, 3)], Mat4::translation(p) * Mat4::rotation_z(yaw) *
                                            Mat4::scale(scale * (1 - .85f * env.burn_severity)));
    }

    float x = .5f * clampf(params.get_float("length", 34), 28, 60);
    float y = .5f * clampf(params.get_float("width", 20), 19, 26);
    int levels = int(clampf(params.get_float("levels", 4), 2, 8));
    float occupancy = saturate(params.get_float("occupancy", .7f));
    float roofZ = grade + (levels - 1) * rise;
    float top = roofZ + 3.65f; // Core parapet
    float cw = 5, cd = 4.2f;   // Stair and elevator core footprint
    float ry = -y + 4.3f;      // Kerb line between the parking bay and the ramp
    float r0 = -x + 6.5f, r1 = x - 8.5f;

    PartId base = asset.register_part("Footings and grade slab", "building.foundation");
    PartId decks = asset.register_part("Double-tee parking decks", "building.floor");
    PartId beams = asset.register_part("Precast spandrel beams", "building.facade");
    PartId posts = asset.register_part("Columns", "building.column");
    PartId ramps = asset.register_part("Speed ramps", "building.ramp");
    PartId core = asset.register_part("Stair and elevator cores", "building.stairwell");
    PartId sash = asset.register_part("Core glazing frames", "building.window_frame");
    PartId panes = asset.register_part("Core glass", "building.glass");
    PartId paint = asset.register_part("Stall markings", "ground.marking");
    PartId stops = asset.register_part("Wheel stops", "infrastructure.wheel_stop");
    PartId poles = asset.register_part("Deck lighting", "infrastructure.light_pole");
    PartId gates = asset.register_part("Entry gates and signs", "infrastructure.access_control");
    PartId cars = asset.register_part("Parked cars", "vehicle.car");
    PartId walk = asset.register_part("Sidewalk and driveway", "ground.sidewalk");
    PartId verge = asset.register_part("Planting strip", "vegetation.grass");

    MaterialId slab() {
        auto m = asset.custom_materials.get(finish(cast, "broomed_deck", {.232f, .222f, .196f}, .27f, .86f));
        m.bump_scale = 26;
        return asset.custom_materials.set_material(m);
    }
    MaterialId deckMat = slab();
    MaterialId precast = finish(cast, "sandblasted_precast", {.325f, .3f, .252f}, .365f, .82f);
    MaterialId band = finish(cast, "tinted_precast", {.235f, .172f, .125f}, .32f, .84f);
    MaterialId alum = finish(zinc, "clear_anodized", {.4f, .405f, .4f}, .43f, .36f);
    MaterialId frame = finish(zinc, "charcoal_frame", {.05f, .052f, .055f}, .085f, .42f);
    MaterialId white = finish(dark, "marking_white", {.5f, .49f, .45f}, .54f, .8f);
    MaterialId blue = finish(dark, "marking_blue", {.03f, .11f, .33f}, .3f, .7f);
    MaterialId yellow = finish(dark, "marking_yellow", {.56f, .32f, .03f}, .58f, .72f);
    MaterialId rubber = finish(dark, "vehicle_rubber", {.03f, .03f, .029f}, .04f, .85f);
    MaterialId oil = finish(dark, "joint_sealant", {.06f, .058f, .054f}, .075f, .8f);
    MaterialId steel = finish(mat_id(B::StandingSeamSteel), "pole_enamel", {.13f, .125f, .115f}, .16f, .5f);
    MaterialId coated(const char *name, Vec3 c, float nir, float rough) {
        auto m = asset.custom_materials.get(finish(dark, name, c, nir, rough));
        m.coat_weight = .75f;
        m.coat_roughness = .06f;
        return asset.custom_materials.set_material(m);
    }
    MaterialId lacquer = coated("car_lacquer", Vec3(.5f), .5f, .42f);
    MaterialId tint = coated("car_glass", {.012f, .015f, .016f}, .02f, .2f);
    MaterialId lens = coated("tail_lens", {.24f, .012f, .01f}, .3f, .3f);
    MaterialId lamp = coated("head_lamp", {.5f, .5f, .48f}, .5f, .25f);
    MaterialId glass = glazing("core_glazing", {.62f, .72f, .7f}, .4f, 1.75f);

    float deckZ(int k) const { return grade + k * rise; }

    static constexpr float stall = 2.65f, bay = 4.95f;
    float entryW() const {
        float l = 2 * x - cw;
        return l / std::max(1, int(std::round(l / 7.25f)));
    }
    struct Slot {
        Vec2 p; // Nose-in stop position
        float dir;
        bool accessible;
    };
    std::vector<Slot> slots() const {
        std::vector<Slot> s;
        int n = int((2 * x - cw - 1.2f) / stall);
        for (int i = 0; i < n; i++)
            s.push_back({{-x + .55f + (i + .5f) * stall, y - .5f}, 1, i == n - 1 || i == n - 3});
        int m = int((2 * x - 10.4f) / stall);
        for (int i = 0; i < m; i++)
            s.push_back({{(i + .5f - .5f * m) * stall, ry + .45f}, -1, false});
        return s;
    }

    // Rubber arcs, oil spots and wash-down marks accumulate where cars go.
    void surface(Frame a, float x0, float x1, float y0, float y1, float res, int level) {
        auto s = slots();
        auto m = grid(int((x1 - x0) * res), int((y1 - y0) * res), deckMat, decks, [&](float u, float v, SurfaceAttrs &t) {
            Vec3 p{lerpf(x0, x1, u), lerpf(y0, y1, v), 0};
            Vec3 q = p + phase + Z * (level * 7.f);
            float n = fbm(q * .8f, 4), stain = 0;
            for (auto &b : s) {
                float du = std::abs(p.x - b.p.x), dv = (b.p.y - p.y) * b.dir;
                if (du > 1.3f || dv < 0 || dv > 5) continue;
                float spot = std::hypot(du * 1.2f, (dv - 1.35f) * .8f) + .35f * fbm(q * 3.1f, 3);
                float heavy = hash_float(uint32_t((b.p.x + 40) * 31 + level * 977 + (b.dir > 0)));
                stain = std::max(stain, heavy * (1 - smoothstep(.1f, .62f, spot)));
                stain = std::max(stain, .28f * std::exp(-std::pow((du - .74f) / .16f, 2.f)));
            }
            float lane = p.y - (y - .5f - bay - 2.7f);
            float track = std::exp(-std::pow((std::abs(std::abs(lane) - 1.25f) - .72f) / .3f, 2.f));
            stain = std::max(stain, .5f * track * (.6f + n));
            float joint = std::abs(std::remainder(p.x, 3.02f));
            stain = std::max(stain, .5f * std::exp(-joint * 9) * (.5f + n));
            float dirt = saturate(wear * (1.5f * stain + .75f * n));
            t.wear = dirt;
            t.ao = 1 - .9f * dirt;
            t.moisture = saturate(env.moisture * (.8f * smoothstep(.1f, .5f, fbm(q * .31f, 3))));
            t.color_jitter = clampf(.3f + .6f * n - 1.5f * dirt, -1, 1);
            p.z = level == levels - 1 ? env.snow_load * .1f * (1 + n) : 0;
            return p;
        });
        append_mesh(a.m, m, a.xf);
    }

    void line(Frame a, Vec2 p, Vec2 q, float w, MaterialId id, bool worn) {
        Vec2 d = q - p;
        float len = length(d);
        Vec2 e = d / len, n{-e.y, e.x};
        int k = worn ? std::max(1, int(len / .11f)) : 1;
        for (int i = 0; i < k; i++) {
            Rng r(seed.child("line", uint64_t(std::abs(p.x * 131 + p.y * 17 + q.x * 7) * 100)).child(i));
            float tone = r.range(-.8f, .2f), l = w * r.range(.42f, .5f), g = w * r.range(.42f, .5f);
            if (worn && r.chance(.09f * wear)) continue;
            Vec2 a0 = p + d * (float(i) / k), a1 = p + d * (float(i + 1) / k);
            Vec3 c[] = {{a0.x - n.x * l, a0.y - n.y * l, 0}, {a1.x - n.x * l, a1.y - n.y * l, 0},
                        {a1.x + n.x * g, a1.y + n.y * g, 0}, {a0.x + n.x * g, a0.y + n.y * g, 0}};
            a.poly(c, id, worn ? tone : -.3f);
        }
    }
    void arrow(Frame a, bool turn) {
        Vec3 stem[] = {{-.09f, -1.1f, 0}, {.09f, -1.1f, 0}, {.09f, .45f, 0}, {-.09f, .45f, 0}};
        Vec3 head[] = {{-.34f, .42f, 0}, {.34f, .42f, 0}, {0, 1.2f, 0}};
        a.poly(stem, white, -.35f);
        a.poly(head, white, -.35f);
        if (!turn) return;
        Vec3 arm[] = {{.09f, -.5f, 0}, {.62f, -.5f, 0}, {.62f, -.3f, 0}, {.09f, -.3f, 0}};
        Vec3 tip[] = {{.6f, -.72f, 0}, {1.15f, -.4f, 0}, {.6f, -.08f, 0}};
        a.poly(arm, white, -.35f);
        a.poly(tip, white, -.35f);
    }

    std::vector<std::pair<size_t, size_t>> fleet{};
    // Body side sections run sill, rocker, shoulder and belt; plan taper and
    // the hood-to-deck height line set the class of the car.
    void carTypes() {
        struct Shape {
            float len, width, roof, belt, cowl, front, rear, tail, wheel;
        };
        Shape shapes[] = {{4.7f, 1.82f, 1.44f, .93f, .98f, .28f, -1.12f, -1.78f, .33f},
                          {4.6f, 1.88f, 1.69f, 1.05f, 1.05f, .5f, -1.95f, -2.2f, .37f},
                          {4.15f, 1.76f, 1.5f, .94f, 1.02f, .38f, -1.42f, -1.93f, .32f}};
        for (auto c : shapes) {
            Prototype body, fit;
            body.name = "Painted body";
            fit.name = "Glass, tires and trim";
            Frame b{body.meshes.emplace_back(), cars}, f{fit.meshes.emplace_back(), cars};
            float hl = c.len / 2, hw = c.width / 2;
            auto height = [&](float s) {
                float nose = .7f + (c.belt - .74f) * smoothstep(0, .5f, (hl - s) / 1.4f);
                float back = c.tail < -2 ? c.belt : lerpf(c.belt - .13f, c.belt + .02f, smoothstep(-hl, c.tail + .5f, s));
                return s > c.cowl ? nose + .05f * smoothstep(hl, c.cowl, s) : s < c.tail + .5f ? back : c.belt;
            };
            constexpr int ring = 16;
            auto hull = grid(ring, 40, lacquer, cars, [&](float u, float v, SurfaceAttrs &) {
                float s = hl * (1 - 2 * v), end = std::abs(s) / hl;
                float plan = hw * (1 - .16f * std::pow(end, 7.f) - .1f * smoothstep(.93f, 1, end));
                float zb = height(s) - .1f * smoothstep(.95f, 1, end), z0 = .2f + .12f * std::pow(end, 6.f);
                Vec2 half[] = {{.86f, z0}, {.965f, z0 + .1f}, {1, .5f * (z0 + zb)}, {.985f, zb - .16f},
                               {.95f, zb - .05f}, {.86f, zb}, {.55f, zb + .025f}, {.2f, zb + .035f}, {0, zb + .037f}};
                int i = int(std::round(u * ring)), k = i <= 8 ? i : 16 - i;
                float t = i <= 8 ? -1 : 1;
                return Vec3{t * half[k].x * plan, s, half[k].y};
            });
            append_mesh(b.m, hull, b.xf);
            for (float t : {-1.f, 1.f}) {
                auto cap = b.local(at(0, t * hl, .52f) * Mat4::rotation_z(t > 0 ? 0 : kPi));
                cap.box({0, -.045f, 0}, {1.5f * hw, .1f, .5f}, lacquer, .045f);
                f.local(cap.xf).box({0, .006f, -.2f}, {1.52f * hw, .05f, .17f}, rubber, .02f);
                for (float e : {-1.f, 1.f})
                    f.local(cap.xf).box({e * .59f * hw, .004f, .1f}, {.34f * hw, .035f, .13f}, t > 0 ? lamp : lens, .015f);
                f.local(cap.xf).box({0, .012f, t > 0 ? .02f : -.02f}, {.44f, .012f, .12f}, t > 0 ? rubber : lamp, .003f);
            }
            // Tumblehome cabin on a rounded plan. Paint covers the roof skin and
            // the four pillars that follow its corners.
            float zr = c.roof - .05f, zb = c.belt - .01f, wb = .87f * hw, wr = .69f * hw;
            auto cabin = [&](float phi, float v, float grow) {
                auto power = [](float q) { return std::copysign(std::pow(std::abs(q), .34f), q); };
                float e = v * (.72f + .28f * v), front = lerpf(c.cowl, c.front, v), back = lerpf(c.tail, c.rear, v);
                float w = lerpf(wb, wr, e) + grow, l = (front - back) / 2 + grow;
                float bow = .07f * std::cos(phi) * std::cos(phi);
                return Vec3{w * power(std::cos(phi)), (front + back) / 2 + (l - bow) * power(std::sin(phi)), lerpf(zb, zr, v)};
            };
            append_mesh(f.m, grid(56, 5, tint, cars, [&](float u, float v, SurfaceAttrs &) { return cabin(kTwoPi * u, v, 0); }), f.xf);
            auto lid = grid(56, 6, lacquer, cars, [&](float u, float v, SurfaceAttrs &) {
                Vec3 rim = cabin(kTwoPi * u, 1, .02f);
                float mid = (c.front + c.rear) / 2, k = 1 - v;
                return Vec3{rim.x * k, mid + (rim.y - mid) * k, zr - .02f + .07f * std::sqrt(1 - std::pow(k, 4.f))};
            });
            append_mesh(b.m, lid, b.xf);
            for (float phi : {.7f, kPi - .7f, kPi + .72f, kTwoPi - .72f}) {
                bool rear = phi > kPi;
                for (float d : {-.09f, 0.f, .09f}) {
                    if (!rear && d != 0) continue;
                    std::vector<Vec3> spine;
                    for (int i = 0; i <= 6; i++)
                        spine.push_back(cabin(phi + d, i / 6.f, -.008f));
                    b.pipe(spine, rear ? .05f : .036f, lacquer, 0, 8);
                }
            }
            for (float t : {-1.f, 1.f}) {
                float mid = (c.front + c.rear) / 2 + .05f;
                std::vector<Vec3> post;
                for (int i = 0; i <= 5; i++)
                    post.push_back(cabin(t > 0 ? .04f : kPi - .04f, i / 5.f, -.01f));
                f.pipe(post, .032f, rubber, 0, 6);
                b.box({t * (hw + .06f), c.cowl - .28f, zb + .07f}, {.17f, .1f, .13f}, lacquer, .03f);
                for (float s : {c.cowl - .12f, mid, c.rear + .1f})
                    f.box({t * hw * .985f, s, c.belt * .62f}, {.02f, .008f, c.belt * .56f}, rubber);
                f.box({t * hw * .97f, 0, .235f}, {.05f, c.len * .52f, .09f}, rubber, .01f);
                for (float s : {.295f * c.len, -.3f * c.len}) {
                    auto w = f.local(at(t * (hw - .2f), s, c.wheel) * Mat4::rotation_y(t * kHalfPi));
                    w.cone(-.02f, c.wheel + .07f, c.wheel + .07f, .226f, dark, 28);
                    w.cone(0, c.wheel, c.wheel, .222f, rubber, 28);
                    w.cone(.215f, .66f * c.wheel, .6f * c.wheel, .012f, alum, 24);
                    for (int i = 0; i < 5; i++)
                        w.local(Mat4::rotation_z(i * kTwoPi / 5)).box({.42f * c.wheel, .0f, .23f}, {.4f * c.wheel, .045f, .012f}, alum, .004f);
                    w.cone(.225f, .06f, .05f, .012f, frame, 12);
                }
            }
            size_t p0 = repeat(std::move(body));
            size_t p1 = repeat(std::move(fit));
            fleet.push_back({p0, p1});
        }
    }
    void park(Mat4 xf, Rng &r) {
        static constexpr Vec3 paints[] = {{1.3f, 1.3f, 1.27f}, {1.25f, 1.25f, 1.2f}, {.045f, .045f, .05f}, {.7f, .71f, .72f},
                                          {.2f, .205f, .215f}, {.09f, .1f, .115f}, {.05f, .105f, .26f},  {.42f, .035f, .03f},
                                          {.45f, .42f, .36f}, {.085f, .12f, .1f}};
        auto [body, fit] = fleet[r.range_int(0, 2)];
        InstanceState st;
        st.tint_scale = paints[r.range_int(0, 9)];
        st.nir_scale = .12f + .92f * max_component(st.tint_scale);
        asset.instances[body].add(xf, st);
        asset.instances[fit].add(xf);
    }

    void level(int k) {
        bool roof = k == levels - 1;
        float z = deckZ(k);
        auto a = group("Parking deck", decks, at(0, 0, z));
        float ix = x - .22f, iy = y - .22f;
        if (!k)
            a.as(base).box({0, 0, -.45f}, {2 * x - .3f, 2 * y - .3f, .88f}, concrete);
        else {
            a.box({0, (iy + ry) / 2, -.065f}, {2 * ix, iy - ry, .11f}, deckMat, 0, -.3f);
            a.box({(r1 + ix) / 2, (ry - iy) / 2, -.065f}, {ix - r1, ry + iy, .11f}, deckMat, 0, -.3f);
            a.box({(r0 - ix) / 2, (ry - iy) / 2, -.065f}, {ix + r0, ry + iy, .11f}, deckMat, 0, -.3f);
            // Paired stems of each double tee span the parking module.
            for (float u = -ix + .7f; u < ix; u += 1.51f)
                a.box({u, (iy + ry) / 2, -.4f}, {.17f, iy - ry, .58f}, precast, 0, -.4f);
            a.box({0, ry - .02f, -.45f}, {2 * ix, .42f, .72f}, precast, .01f, -.2f);
            for (float u = -ix + 2.4f; u < ix; u += 5.4f)
                a.box({u, y - .5f - bay - 2.7f, -.2f}, {1.25f, .16f, .09f}, white, .01f);
        }
        float res = roof ? 7.f : 3.f;
        surface(a.offset(0, 0, .002f), -ix, ix, ry, iy, res, k);
        if (k) {
            surface(a.offset(0, 0, .002f), r1, ix, -iy, ry, res, k);
            surface(a.offset(0, 0, .002f), -ix, r0, -iy, ry, res, k);
        } else
            surface(a.offset(0, 0, .002f), -ix, ix, -iy, ry, res, k);

        auto p = a.as(paint).offset(0, 0, .007f);
        auto list = slots();
        for (size_t i = 0; i < list.size(); i++) {
            auto &s = list[i];
            float back = s.p.y - s.dir * bay;
            bool first = !i || list[i - 1].dir != s.dir;
            if (first) line(p, {s.p.x - stall / 2, s.p.y}, {s.p.x - stall / 2, back}, .1f, white, roof);
            line(p, {s.p.x + stall / 2, s.p.y}, {s.p.x + stall / 2, back}, .1f, white, roof);
            bool hatch = s.dir > 0 && i + 1 < list.size() && list[i + 1].dir > 0 && list[i + 1].accessible && i > 0 && list[i - 1].accessible;
            if (hatch) {
                for (int j = 0; j < 8; j++)
                    line(p, {s.p.x - stall / 2 + .1f, back + j * .6f}, {s.p.x + stall / 2 - .1f, back + .55f + j * .6f}, .1f, blue, roof);
                continue;
            }
            if (s.accessible) {
                auto q = p.offset(s.p.x, s.p.y - 2.9f, .001f);
                Vec3 square[] = {{-.62f, -.62f, 0}, {.62f, -.62f, 0}, {.62f, .62f, 0}, {-.62f, .62f, 0}};
                q.poly(square, blue, -.1f);
                auto w = q.offset(0, 0, .002f);
                line(w, {-.1f, .36f}, {-.06f, -.02f}, .09f, white, false);
                line(w, {-.06f, -.02f}, {.22f, -.02f}, .09f, white, false);
                line(w, {.22f, -.02f}, {.34f, -.34f}, .09f, white, false);
                for (int j = 0; j < 9; j++) {
                    float t0 = 1.9f + j * .5f, t1 = t0 + .5f;
                    line(w, {-.04f + .3f * std::cos(t0), -.16f + .3f * std::sin(t0)}, {-.04f + .3f * std::cos(t1), -.16f + .3f * std::sin(t1)}, .07f, white, false);
                }
            }
            Rng r(seed.child("slot", k).child(i));
            float yaw = r.normal(0, .02f), jx = r.range(-.12f, .12f), jy = r.range(0, .5f);
            float skew = r.normal(0, .012f), soiled = r.range(.8f, 1.15f);
            place(stopId, a.xf * at(s.p.x, s.p.y - s.dir * .35f, .002f) * Mat4::rotation_z(skew), soiled);
            float full = roof ? occupancy * .72f : std::min(1.f, occupancy * 1.2f);
            if (s.accessible) full *= .5f;
            if (!r.chance(full)) continue;
            if (!k && s.dir > 0 && std::abs(s.p.x + x - 1.5f * entryW()) < entryW() / 2 + .4f) continue; // Entry lane
            bool nose = r.chance(.82f);
            float d = s.p.y - s.dir * (2.5f + jy * .5f);
            park(a.xf * at(s.p.x + jx, d, .004f) * Mat4::rotation_z(yaw + ((s.dir > 0) == nose ? 0 : kPi)), r);
        }
        float lane = y - .5f - bay - 2.7f;
        for (float u : {-.62f * x, 0.f, .5f * x}) {
            arrow(p.offset(u, lane - 1.3f, 0).local(Mat4::rotation_z(-kHalfPi)), u == 0);
            arrow(p.offset(u + 2, lane + 1.3f, 0).local(Mat4::rotation_z(kHalfPi)), false);
        }
        arrow(p.offset(r1 + 2.5f, ry - 2.1f, 0).local(Mat4::rotation_z(-kHalfPi)), false);
        for (float v : {ry - .05f, ry - 2.f})
            a.as(core).offset(r1 + 3.6f, v, 0).cone(0, .085f, .085f, 1.05f, yellow, 16);
        // Poured expansion joint and area drains.
        a.box({-.25f * x, (iy + ry) / 2, .005f}, {.05f, iy - ry, .008f}, oil);
        a.box({.25f * x, (iy + ry) / 2, .005f}, {.05f, iy - ry, .008f}, oil);
        for (float u : {-.62f * x, 0.f, .62f * x}) {
            a.box({u, lane, .006f}, {.42f, .42f, .01f}, frame, .002f);
            for (int i = -3; i <= 3; i++)
                a.box({u + i * .052f, lane, .012f}, {.018f, .36f, .006f}, zinc);
        }

        if (roof) return;
        // The ramp climbs one level along the rear bay between low walls.
        auto r = group("Ramp", ramps, at(0, 0, z));
        float len = r1 - r0, pitch = std::atan2(rise, len), run = std::hypot(rise, len);
        auto s = r.local(at((r0 + r1) / 2, (ry - iy) / 2, rise / 2) * Mat4::rotation_y(-pitch));
        float w = ry + iy - .3f;
        s.box({0, 0, -.13f}, {run, w, .25f}, deckMat, 0, -.25f);
        auto field = grid(int(run * 6), int(w * 7), deckMat, ramps, [&](float u, float v, SurfaceAttrs &t) {
            Vec3 p{(u - .5f) * run, (v - .5f) * w, .003f};
            float n = fbm(phase + p * 1.3f, 4), wheel = std::exp(-std::pow((std::abs(p.y) - .78f) / .24f, 2.f));
            float dirt = saturate(wear * (.9f * wheel + .6f * n));
            t.color_jitter = clampf(.2f + .5f * n - 1.3f * dirt, -1, 1);
            t.wear = dirt;
            t.ao = 1 - .8f * dirt;
            return p;
        });
        append_mesh(s.m, field, s.xf);
        for (float u = -run / 2 + .5f; u < run / 2; u += .42f)
            s.box({u, 0, .003f}, {.02f, w - .5f, .003f}, oil);
        arrow(s.as(paint).offset(-run * .22f, 0, .009f).local(Mat4::rotation_z(-kHalfPi)), false);
        for (float t : {-1.f, 1.f})
            s.box({0, t * (w / 2 + .06f), .36f}, {run, .14f, 1.f}, precast, .012f, -.1f);
    }

    size_t stopId = 0;
    void wheelStop() {
        Prototype p;
        p.name = "Precast wheel stop";
        Frame a{p.meshes.emplace_back(), stops};
        Vec2 s[] = {{-.085f, 0}, {.085f, 0}, {.06f, .13f}, {-.06f, .13f}};
        a.extrude(s, 1.75f, concrete);
        for (float u : {-.6f, .6f})
            a.rod({u, 0, .12f}, {u, 0, .134f}, .022f, rust, 8);
        for (float u : {-.8f, .8f})
            a.box({u, 0, .068f}, {.1f, .155f, .131f}, yellow, .004f);
        stopId = repeat(std::move(p));
    }

    // Sandblasted panel with cast reveals and water stains below every joint.
    void spandrel(Frame f, float w, float lo, float hi, Seed key) {
        float h = hi - lo;
        Vec2 s[] = {{-.2f, 0}, {0, 0}, {0, .3f}, {-.022f, .32f}, {-.022f, .36f}, {0, .38f},
                    {0, h - .24f}, {-.022f, h - .22f}, {-.022f, h - .18f}, {0, h - .16f}, {0, h - .02f}, {-.02f, h}, {-.2f, h}};
        Rng r(key);
        float tone = r.range(-.12f, .12f);
        auto p = f.offset(0, 0, lo);
        p.extrude(s, w - .024f, precast, {}, tone);
        auto wash = [&](float z0, float z1, MaterialId id) {
            auto m = grid(int(w * 6), std::max(2, int((z1 - z0) * 9)), id, beams, [&](float u, float v, SurfaceAttrs &a) {
                Vec3 q{(.5f - u) * (w - .03f), .0025f, lerpf(z0, z1, v)};
                Vec3 g = p.xf.transform_point(q) + phase;
                float end = w / 2 - std::abs(q.x), down = h - q.z;
                float drip = std::exp(-1.05f * down) * (.42f + 1.9f * fbm(g * Vec3{4.6f, 4.6f, .35f}, 4));
                float dirt = saturate(wear * (drip + .5f * std::exp(-end * 5) + .16f + .35f * gradient_noise(g * .6f)));
                a.wear = dirt;
                a.drip_factor = dirt;
                a.ao = 1 - .85f * dirt;
                a.color_jitter = clampf(tone + .34f - 1.5f * dirt, -1, 1);
                return q;
            });
            append_mesh(p.m, m, p.xf);
        };
        wash(.38f, h - .24f, precast);
        wash(.01f, .3f, precast);
        wash(h - .155f, h - .02f, band);
        for (float t : {-1.f, 1.f})
            for (float z : {.18f, h - .5f})
                p.box({t * (w / 2 - .34f), .001f, z}, {.11f, .01f, .11f}, concrete, .002f, -.5f);
    }
    void facade() {
        auto a = group("Facade", beams);
        for (int s = 0; s < 4; s++) {
            bool e = s % 2;
            float half = e ? y : x, out = e ? x : y;
            auto f = a.local(Mat4::rotation_z(-s * kHalfPi) * at(0, out, 0));
            // Each side meets one core at its clockwise end in local x.
            float cut = e ? cd : cw, l = 2 * half - cut;
            float lo = (s == 0 || s == 2) ? -half : -half + cut;
            int n = int(std::round(l / (e ? 7.9f : 7.25f)));
            for (int i = 0; i <= n; i++) {
                float u = lo + l * i / n;
                float inset = i == 0 ? .32f : i == n ? -.32f : 0;
                f.as(posts).box({u + inset, -.52f, roofZ / 2 - .4f}, {.6f, .6f, roofZ + 1.f}, precast, .025f, -.12f);
                f.as(posts).box({u + inset, -.36f, .25f}, {.75f, .75f, .5f}, concrete, .03f);
                if (i == n) break;
                for (int k = 0; k < levels; k++) {
                    float z = deckZ(k), w = l / n, c = u + w / 2;
                    if (!k && !s && i == 1) continue; // Vehicle entrance
                    spandrel(f.offset(c, 0, 0), w, k ? z - .62f : -.35f, z + 1.06f, seed.child("panel", s).child(k).child(i));
                    if (k == levels - 1)
                        f.box({c, -.1f, z + 1.075f}, {w - .02f, .27f, .035f}, alum, .005f);
                    // Pipe rail above the bumper wall.
                    else if (k)
                        f.rod({c - w / 2, -.12f, z + 1.2f}, {c + w / 2, -.12f, z + 1.2f}, .03f, zinc, 8);
                }
            }
        }
        for (float u : {-.5f * x, 0.f, .5f * x})
            a.as(posts).box({u, ry - .02f, roofZ / 2 - .5f}, {.62f, .56f, roofZ + .9f}, precast, .03f, -.15f);
        a.as(ramps).box({(r0 + r1) / 2, ry - .02f, roofZ + .5f}, {r1 - r0, .18f, 1.04f}, precast, .015f, -.05f);
        a.as(ramps).box({(r0 + r1) / 2, ry - .02f, roofZ + 1.035f}, {r1 - r0, .24f, .03f}, alum, .004f);
        a.as(ramps).box({r0 - .05f, (ry - y) / 2, roofZ + .5f}, {.18f, y + ry - .3f, 1.04f}, precast, .015f, -.05f);
        a.as(ramps).box({r0 - .05f, (ry - y) / 2, roofZ + 1.035f}, {.24f, y + ry - .3f, .03f}, alum, .004f);
    }

    // Glazed stair on the outer corner; the hoistway is a blind cast shaft.
    void tower(Mat4 xf, int id) {
        auto a = group("Stair and elevator core", core, xf);
        float w = cw, d = cd, sw = 2.9f; // Stair width along the front
        // Local origin at the outer corner; the building lies toward -x, -y.
        float hx = -sw - (w - sw) / 2, hw = w - sw;
        a.box({-w / 2, -d / 2, -.4f}, {w - .1f, d - .1f, .96f}, concrete, .02f);
        a.box({hx, -d / 2 - .02f, top / 2}, {hw, d - .04f, top}, precast, .02f);
        for (int j = 0; j < int(top / 1.55f); j++)
            for (float t : {0.f, 1.f}) {
                float z = (j + .5f) * 1.55f + .05f, v = t * d;
                Rng r(seed.child("cladding", id).child(j).child(int(t)));
                float tone = r.range(-.16f, .16f);
                auto f = a.local(at(hx, -v, z) * Mat4::rotation_z(t > 0 ? kPi : 0));
                auto m = grid(10, 8, j % 4 == 3 ? band : precast, core, [&](float u, float q, SurfaceAttrs &s) {
                    Vec3 p{(.5f - u) * (hw - .02f), .022f, (q - .5f) * 1.53f};
                    Vec3 g = f.xf.transform_point(p) + phase;
                    float dirt = saturate(wear * (.2f + .5f * fbm(g * Vec3{3.5f, 3.5f, .3f}, 4) + .5f * std::exp(-(top - z - p.z))));
                    s.wear = dirt;
                    s.ao = 1 - .8f * dirt;
                    s.color_jitter = clampf(tone + .25f - 1.4f * dirt, -1, 1);
                    return p;
                });
                append_mesh(f.m, m, f.xf);
            }
        a.box({-w + .1f, -d / 2, top / 2}, {.2f, d - .05f, top - .1f}, precast, .01f, -.1f);
        a.box({-sw / 2, -d + .1f, top / 2}, {sw - .05f, .2f, top - .1f}, precast, .01f, -.1f);
        // Curtain wall on the two street faces.
        for (int s = 0; s < 2; s++) {
            float l = s ? d : sw;
            auto f = a.as(sash).local(s ? at(-.06f, -l / 2, 0) * Mat4::rotation_z(-kHalfPi) : at(-l / 2, -.06f, 0));
            int n = s ? 3 : 2, rows = int((top - .5f) / 1.525f);
            float p = l / n, q = (top - .5f) / rows;
            for (int i = 0; i <= n; i++)
                f.box({(float(i) / n - .5f) * (l - .08f), 0, top / 2 + .1f}, {.075f, .17f, top - .3f}, alum, .006f);
            for (int j = 0; j <= rows; j++)
                f.box({0, .005f, .22f + j * q}, {l, .13f, .07f}, alum, .005f);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < rows; j++) {
                    Rng r(seed.child("lite", id * 2 + s).child(j).child(i));
                    float yaw = r.normal(0, .003f);
                    if (!s && !j && i == 0) {
                        auto g = f.as(gates).offset((i + .5f) * p - l / 2, 0, .2f);
                        for (float t : {-1.f, 1.f})
                            g.box({t * (p / 2 - .1f), .02f, .74f}, {.1f, .07f, 1.42f}, frame, .006f);
                        g.pipe({{.38f, .05f, .55f}, {.38f, .12f, .55f}, {.38f, .12f, 1.1f}, {.38f, .05f, 1.1f}}, .016f, zinc, .03f);
                    }
                    f.as(panes).offset((i + .5f) * p - l / 2, 0, .25f + j * q).local(Mat4::rotation_z(yaw)).pane(p - .07f, q - .06f, glass);
                }
        }
        a.box({-.06f, -.06f, top / 2 + .1f}, {.18f, .18f, top - .3f}, alum, .012f);
        // Switchback flights, half landings and painted guards.
        auto s = a.offset(-sw / 2, -d / 2, 0);
        for (int k = 0; k < levels; k++) {
            float z = deckZ(k);
            s.box({0, -d / 2 + .75f, z - .09f}, {sw - .3f, 1.2f, .18f}, deckMat, .006f);
            s.box({-sw / 2 + .12f, -d / 2 + .85f, z + 1.1f}, {.06f, .95f, 2.15f}, frame, .008f);
            if (k + 1 == levels) break;
            s.box({0, d / 2 - .68f, z + rise / 2 - .09f}, {sw - .35f, .95f, .18f}, deckMat, .006f);
            for (float t : {-1.f, 1.f}) {
                float z0 = t < 0 ? z : z + rise, z1 = z + rise / 2, v0 = -d / 2 + 1.35f, v1 = d / 2 - 1.15f;
                Vec3 lo{t * .66f, v0, z0}, hi{t * .66f, v1, z1};
                for (int i = 0; i < 9; i++)
                    s.box(lerp(lo, hi, (i + .5f) / 9), {1.12f, .27f, .1f}, deckMat);
                for (float e : {-.54f, .54f}) {
                    Vec3 o = X * e;
                    s.rod(lo + o + Z * .98f, hi + o + Z * .98f, .024f, yellow, 8);
                    s.rod(lo + o - Z * .12f, hi + o - Z * .12f, .07f, frame, 6);
                    for (int i = 0; i <= 5; i++) {
                        Vec3 p = lerp(lo, hi, i / 5.f) + o;
                        s.rod(p, p + Z * .98f, .011f, frame, 6);
                    }
                }
            }
        }
        // Low metal roof with a vented hoistway cap.
        a.box({-w / 2 + .1f, -d / 2 + .1f, top + .08f}, {w + .5f, d + .5f, .2f}, alum, .02f);
        a.box({-w / 2 + .1f, -d / 2 + .1f, top + .186f}, {w + .2f, d + .2f, .02f}, white, 0, -.5f);
        for (float u = -w + .5f; u < .2f; u += .5f)
            a.box({u, -d / 2 + .1f, top + .205f}, {.035f, d + .2f, .03f}, alum);
        a.box({hx, -d / 2, top + .5f}, {1.3f, 1.5f, .62f}, zinc, .012f);
        for (int i = 0; i < 4; i++)
            a.box({hx, -d / 2, top + .32f + i * .12f}, {1.36f, 1.56f, .025f}, zinc);
        a.offset(-1.1f, -2.6f, top + .19f).cone(0, .16f, .16f, .4f, zinc, 16);
        a.offset(-1.1f, -2.6f, top + .56f).cone(0, .25f, .06f, .14f, zinc, 16);
        // Wayfinding panel: white P in a bordered blue field.
        auto g = a.as(gates).offset(hx, .03f, top - 1.7f);
        g.box({0, .05f, 0}, {1.62f, .1f, 1.62f}, white, .02f);
        g.box({0, .104f, 0}, {1.5f, .012f, 1.5f}, blue, .01f);
        g.box({.27f, .118f, 0}, {.21f, .02f, 1.08f}, white);
        for (int i = 0; i < 12; i++) {
            float p0 = kHalfPi - kPi * i / 12, p1 = kHalfPi - kPi * (i + 1) / 12, r = .235f;
            Vec3 c{0, .118f, .235f};
            Vec3 u0{-std::cos(p0), 0, std::sin(p0)}, u1{-std::cos(p1), 0, std::sin(p1)};
            Vec3 q[] = {c + u0 * (r - .1f), c + u0 * (r + .1f + .065f), c + u1 * (r + .1f + .065f), c + u1 * (r - .1f)};
            g.poly(q, white);
            std::reverse(std::begin(q), std::end(q));
            g.poly(q, white);
        }
        for (float z : {.053f, .417f})
            g.box({.1f, .118f, z}, {.24f, .02f, .165f}, white);
    }

    void lighting() {
        auto a = group("Light standards", poles, at(0, 0, roofZ));
        for (Vec3 p : {Vec3{-.5f * x, ry - .02f, 1.05f}, Vec3{.42f * x, ry - .02f, 1.05f}, Vec3{-.5f * x, y - .32f, 1.06f}, Vec3{.28f * x, y - .32f, 1.06f}}) {
            // Gusts bend the standards over at their anchor bolts.
            float lean = .32f * env.wind_damage * Rng(seed.child("gust", uint64_t(p.x * 10 + 500))).range(-.4f, 1);
            auto l = a.offset(p.x, p.y, p.z).local(Mat4::rotation_y(lean));
            bool edge = p.y > 0;
            l.box({0, 0, .02f}, {.32f, .32f, .035f}, steel, .004f);
            for (float s : {-1.f, 1.f})
                for (float t : {-1.f, 1.f})
                    l.rod({s * .12f, t * .12f, .02f}, {s * .12f, t * .12f, .08f}, .013f, zinc, 6);
            l.cone(.03f, .075f, .05f, 4.5f, steel, 16);
            l.box({0, 0, .5f}, {.1f, .17f, .2f}, steel, .008f);
            for (float s : {-1.f, 1.f}) {
                if (edge && s > 0) continue;
                l.box({0, s * .34f, 4.5f}, {.06f, .62f, .06f}, steel, .006f);
                l.box({0, s * .82f, 4.5f}, {.34f, .58f, .085f}, steel, .025f);
                l.box({0, s * .82f, 4.452f}, {.27f, .46f, .012f}, white);
                for (int i = -4; i <= 4; i++)
                    l.box({i * .034f, s * .82f, 4.55f}, {.008f, .48f, .03f}, steel);
            }
        }
    }

    void entrance() {
        float w = entryW(), u = -x + 1.5f * w;
        auto a = group("Vehicle entrance", gates, at(u, y, grade));
        a.box({0, .16f, rise - .32f}, {w - .7f, .14f, .56f}, blue, .015f);
        for (float s : {-1.f, 1.f})
            a.box({s * w * .23f, .235f, rise - .32f}, {w * .34f, .012f, .2f}, white, 0, -.2f);
        for (float s : {-1.f, 1.f})
            a.rod({s * (w / 2 - .9f), .3f, rise - .62f}, {s * (w / 2 - .9f), .3f, rise - .9f}, .008f, zinc, 5);
        a.local(at(0, .3f, rise - .94f) * Mat4::rotation_y(kHalfPi)).cone(-w / 2 + .7f, .055f, .055f, w - 1.4f, yellow, 14);
        // Island with an attendant booth, ticket posts and barrier arms.
        a.box({0, -1.5f, .07f}, {1.25f, 5.6f, .17f}, concrete, .05f);
        for (float v : {1.1f, -4.2f})
            a.offset(0, v, .1f).cone(0, .1f, .1f, .98f, yellow, 18);
        auto b = a.offset(0, -1.f, .155f);
        b.box({0, 0, .5f}, {1.02f, 1.7f, 1.f}, alum, .02f);
        b.box({0, 0, 1.6f}, {.95f, 1.6f, 1.2f}, tint, .01f);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f})
                b.box({s * .49f, t * .83f, 1.1f}, {.06f, .06f, 2.2f}, alum, .006f);
        b.box({0, 0, 2.25f}, {1.3f, 2.f, .12f}, alum, .03f);
        for (float s : {-1.f, 1.f}) {
            auto g = a.offset(s * .42f, -3.1f, .155f);
            g.box({0, 0, .5f}, {.3f, .34f, 1.f}, yellow, .03f);
            g.box({0, .175f, .66f}, {.2f, .012f, .3f}, frame, .004f);
            auto arm = g.offset(0, -.22f, .84f).local(Mat4::rotation_y(s > 0 ? -1.2f : kPi + .02f));
            for (int i = 0; i < 6; i++)
                arm.box({.25f + i * .44f, 0, 0}, {.438f, .035f, .1f}, i % 2 ? lens : white, .004f);
            auto t = a.offset(s * .42f, 0.55f, .155f);
            t.box({0, 0, .58f}, {.26f, .26f, 1.16f}, frame, .03f);
            t.box({s * .132f, 0, .92f}, {.012f, .18f, .24f}, white, .003f);
        }
        for (float s : {-1.f, 1.f})
            arrow(a.as(paint).offset(s * w * .27f, 2.f, .02f).local(Mat4::rotation_z(s > 0 ? 0 : kPi)), false);
    }

    void site() {
        CutoutVolume pad;
        pad.center = {0, .8f, 0};
        pad.half_extents = {x + 2.2f, y + 3.f, 1};
        pad.blend_width = 3;
        asset.cutouts.push_back(pad);
        auto &hint = asset.terrain_hint;
        hint.patch_radius = 65;
        hint.slope_deg = .4f;
        hint.relief_amplitude = .1f;
        hint.ground_material = mat_id(B::AsphaltWeathered);
        hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.scatter_grass = false;
        hint.preferred_target_z = .5f * roofZ;
        hint.preferred_camera_dist = 42;

        auto a = group("Sidewalk, driveway and planting", walk);
        float w = entryW(), u0 = -x + w + .1f, u1 = u0 + w - .2f;
        float y1 = y + 3.7f, x0 = -x - 1.6f, x1 = x + 1.6f;
        a.box({0, (y1 - y - 1.6f) / 2, -.24f}, {x1 - x0, y1 + y + 1.6f, .56f}, concrete, .02f);
        int n = int((x1 - x0) / 1.7f);
        for (int i = 0; i < n; i++) {
            float u = x0 + (i + .5f) * (x1 - x0) / n;
            bool drive = u > u0 - .3f && u < u1 + .3f;
            Rng r(seed.child("flag", i));
            float tone = r.range(-.3f, .3f);
            a.box({u, y1 - .95f, drive ? .035f : .07f}, {(x1 - x0) / n - .012f, 1.7f, .13f}, cast, .008f, tone);
            a.box({u, y1 - .02f, drive ? 0 : .055f}, {(x1 - x0) / n - .008f, .17f, .2f}, cast, .02f, -.2f);
        }
        a.box({(u0 + u1) / 2, y + .95f, .04f}, {u1 - u0, 1.95f, .13f}, cast, .01f, -.3f);
        a.box({x - cw / 2, y + .95f, .075f}, {cw, 1.9f, .13f}, cast, .01f, .1f);
        for (auto [p, q] : {std::pair{x0 + .1f, u0 - .15f}, {u1 + .15f, x - cw - .1f}}) {
            a.box({(p + q) / 2, y + .92f, .07f}, {q - p, 1.75f, .14f}, mat_id(B::DampSoil));
            a.box({(p + q) / 2, y + 1.83f, .08f}, {q - p, .1f, .2f}, cast, .02f);
            for (int i = 0; i < int((q - p) * 7); i++) {
                Rng r(seed.child("bed", int(p * 10 + 900)).child(i));
                float u = r.range(p + .2f, q - .2f), v = y + r.range(.25f, 1.6f), k = r.range(.45f, 1.25f);
                sow(r, {u, v, .13f}, k);
            }
        }
        for (float s : {-1.f, 1.f})
            for (float v = -y + .4f; v < y; v += 1.9f)
                a.box({s * (x + .85f), v, .06f}, {1.45f, 1.885f, .1f}, cast, .01f, .25f * std::sin(v * 5 + s));
    }
    // Path tracing supplies contact shadows. These attributes only steer
    // splash, washes and the shelter inside the envelope.
    template <class Inside> void seal(Inside inside) {
        for (auto &m : asset.meshes) {
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 p = m.positions[i];
                auto &a = m.attrs[i];
                a.height_above_ground = m.normals[i].z > .7f ? std::max(p.z, .42f) : p.z;
                if (inside(p)) a.sky_exposure = .06f;
            }
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        for (auto &g : asset.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }

    void build() {
        asset.meshes.reserve(48);
        grasses(verge, .35f, .85f);
        carTypes();
        wheelStop();
        for (int k = 0; k < levels; k++)
            level(k);
        facade();
        tower(at(x, y, 0), 0);
        tower(at(-x, -y, 0) * Mat4::rotation_z(kPi), 1);
        lighting();
        entrance();
        site();
        seal([&](Vec3 p) {
            return p.z < roofZ - .1f && std::abs(p.x) < x - .25f && std::abs(p.y) < y - .25f;
        });
        asset.estimated_mass_kg = 4. * x * y * levels * 520;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "multilevel_parking_garage";
    asset.category = "building.infrastructure";
    Garage{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("multilevel_parking_garage", "building.infrastructure",
                    "Four-level precast open-deck parking structure with rear ramps and glazed stair cores",
                    generate)
